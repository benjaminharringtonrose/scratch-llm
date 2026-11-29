"""Train ScratchGPT on the packed rows from prepare.py.

Rows are sampled by source. PASSES is the expected number of times each row of
a source is seen; a row that mixes sources gets the token-weighted average.
Each packed row is trained as separate documents (positions restart and attention
stops at every bos), which is how the app runs the model.

What is supervised (`targets`): plain text always, bot replies always, and with
LOSS=all (the default, for pretraining) user turns too. LOSS=reply supervises only
replies and plain text; finetune.py uses that.

Learning rate: linear warmup, constant, then a linear decay to 10% over the last
DECAY share of steps (warmup-stable-decay). Validation loss is measured every
EVAL_EVERY steps. The best one is saved to checkpoints/best.pt, and training stops
early after PATIENCE evaluations without improvement. Export with
`npm run model:export`, which reads best.pt.

Environment: BATCH (default 32), LR (default 2e-3), LOSS (all or reply), PASSES (JSON
overrides, for example '{"web": 0}'), MAX_STEPS (cap, for smoke tests and sweeps),
EVAL_EVERY, COMPILE=0 (skip torch.compile on CUDA), SCRATCH_DATA and SCRATCH_CHECKPOINTS
(directories, default trainer/data and trainer/checkpoints).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import CONFIG, ScratchGPT, count_parameters
from text import BOS, BOT, EOS, FILM_CREDIT, PAD, USER, Tokenizer

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SCRATCH_DATA", ROOT / "data"))
CHECKPOINTS = Path(os.environ.get("SCRATCH_CHECKPOINTS", ROOT / "checkpoints"))
LATEST = CHECKPOINTS / "latest.pt"
BEST = CHECKPOINTS / "best.pt"
BATCH = int(os.environ.get("BATCH", 32))
MAX_STEPS = int(os.environ.get("MAX_STEPS", 0))
COMPILE = os.environ.get("COMPILE", "1") != "0"
LR = float(os.environ.get("LR", 2e-3))
LOSS = os.environ.get("LOSS", "all")
WARMUP = 300
DECAY = 0.2
EVAL_ROWS = 4096
PATIENCE = 6
# Long stories yield about as many continuation tokens as whole stories, so continuations are down-weighted.
PASSES = {
    "stories": 1,
    "continue": 0.3,
    "chat": 2,
    "assistant": 3,
    "qa": 3,
    "wiki": 2,
    "scratch": 20,
    "synthetic": 3,
    "web": 1,
    "textbook": 1,
    "wikitext": 2,
}
PASSES.update(json.loads(os.environ.get("PASSES", "{}")))
PROMPTS = [
    "hello",
    "how are you?",
    "what is your name?",
    "tell me a joke",
    "tell me a story about a cat",
    "what is the sun?",
]


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def learning_rate(step: int, steps_total: int, peak: float = LR, warmup: int = WARMUP) -> float:
    """Warmup-stable-decay: linear warmup, constant, then linear decay to 10% over the last DECAY of steps."""
    if step < warmup:
        return peak * (step + 1) / warmup
    decay_start = max(warmup, int(steps_total * (1 - DECAY)))
    if step < decay_start:
        return peak
    progress = (step - decay_start) / max(1, steps_total - decay_start)
    return peak * (1 - 0.9 * min(progress, 1))


def targets(batch: torch.Tensor, loss: str = LOSS) -> torch.Tensor:
    """Next-token targets, PAD where unsupervised.

    Always supervised: bot replies with their closing eos, and plain text (tokens after a bos
    with no user or bot marker since). With loss="all", user turns too. Never: predicting
    pad or bos, which only start or fill rows, and the token after a reply's eos in "reply" mode.
    """
    length = batch.shape[1]
    index = torch.arange(length, device=batch.device).view(1, -1).expand_as(batch)
    missing = torch.full_like(index, -1)
    last_bot = torch.cummax(torch.where(batch == BOT, index, missing), dim=1).values
    starts = (batch == USER) | (batch == BOS)
    last_user = torch.cummax(torch.where(starts, index, missing), dim=1).values
    last_bos = torch.cummax(torch.where(batch == BOS, index, missing), dim=1).values
    last_marker = torch.cummax(torch.where((batch == USER) | (batch == BOT), index, missing), dim=1).values
    supervised = ((last_bot > last_user) | (last_bos > last_marker)) & (batch != EOS)
    if loss == "all":
        supervised = torch.ones_like(supervised)
    following = batch[:, 1:].clone()
    skip = ~supervised[:, :-1] | (following == PAD) | (following == BOS)
    return following.masked_fill(skip, PAD)


class DocumentBatches:
    """Samples rows in proportion to `weights`, one document shape per batch.

    About 90% of packed rows hold a single document. A whole batch of those uses the causal
    kernel, which matches the document mask. Multi-document rows keep the mask. Each row is
    drawn as often as `torch.multinomial` over all rows would draw it.
    """

    def __init__(self, rows: np.ndarray, weights: np.ndarray, dev: torch.device) -> None:
        single = (rows[:, 0] == BOS) & ((rows == BOS).sum(axis=1) == 1)
        self.tokens = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.int32)).to(dev)
        self._pools: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
        masses: list[float] = []
        for mask, fast in ((single, True), (~single, False)):
            if not mask.any():
                continue
            chosen = torch.from_numpy(np.ascontiguousarray(weights[mask], dtype=np.float32)).to(dev)
            mass = float(chosen.sum())
            if mass <= 0:
                continue
            index = torch.from_numpy(np.flatnonzero(mask).astype(np.int64)).to(dev)
            self._pools.append((index, chosen, fast))
            masses.append(mass)
        if not self._pools:
            raise ValueError("no rows to sample")
        self._mass = torch.tensor(masses, device=dev)
        self.fast_share = masses[0] / sum(masses) if self._pools[0][2] else 0.0

    def batch(self, size: int) -> tuple[torch.Tensor, bool]:
        pick = int(torch.multinomial(self._mass, 1).item()) if len(self._pools) > 1 else 0
        index, chosen, fast = self._pools[pick]
        return self.tokens[index[torch.multinomial(chosen, size, replacement=True)]].long(), fast


def document_logits(model: torch.nn.Module, token_ids: torch.Tensor) -> torch.Tensor:
    """Logits of `forward(segmented=True)`, using the causal kernel for single-document rows.

    A single document starts at bos and is followed only by padding, so causal attention
    matches the document mask. Calls go through `model(...)` so a compiled module stays compiled.
    """
    single = (token_ids[:, 0] == BOS) & ((token_ids == BOS).sum(dim=1) == 1)
    if bool(single.all()):
        return model(token_ids, segmented=False)
    if not bool(single.any()):
        return model(token_ids, segmented=True)
    fast = model(token_ids[single], segmented=False)
    slow = model(token_ids[~single], segmented=True)
    logits = fast.new_empty(token_ids.shape[0], token_ids.shape[1], fast.shape[-1])
    logits[single] = fast
    logits[~single] = slow
    return logits


def loss_on(
    model: torch.nn.Module,
    batch: torch.Tensor,
    autocast: torch.autocast,
    loss: str = LOSS,
    fast: bool | None = None,
) -> torch.Tensor:
    with autocast:
        logits = model(batch, segmented=not fast) if fast is not None else document_logits(model, batch)
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), targets(batch, loss).reshape(-1), ignore_index=PAD
    )


@torch.no_grad()
def evaluate(model: torch.nn.Module, rows: torch.Tensor, autocast: torch.autocast) -> float:
    model.eval()
    total = 0.0
    count = 0
    for start in range(0, rows.shape[0], 64):
        batch = rows[start : start + 64].long()
        supervised = int((targets(batch) != PAD).sum())
        total += float(loss_on(model, batch, autocast)) * supervised
        count += supervised
    model.train()
    return total / max(1, count)


@torch.no_grad()
def sample(model: ScratchGPT, tokenizer: Tokenizer, prompt: str, dev: torch.device) -> str:
    ids = [BOS, USER, *tokenizer.encode(prompt), BOT]
    start = len(ids)
    model.eval()
    for _ in range(64):
        window = ids[-model.config["maxSeq"] :]
        window[0] = BOS
        logits = model(torch.tensor([window], dtype=torch.long, device=dev))[0, -1].float()
        logits[[PAD, BOS, USER, 5]] = -1e9
        nxt = int(torch.argmax(logits).item())
        if nxt == EOS:
            break
        ids.append(nxt)
    model.train()
    return tokenizer.decode(ids[start:]).strip()


def _wiki_turns(ids: list[int]) -> list[list[list[int]]]:
    """Documents in a packed wiki row, each a list of user/bot turns."""
    docs: list[list[list[int]]] = []
    turns: list[list[int]] = []
    current: list[int] = []
    for token in ids:
        if token == BOS:
            if current:
                turns.append(current)
            if turns:
                docs.append(turns)
            turns = []
            current = []
            continue
        if token == USER and current:
            turns.append(current)
            current = [token]
        else:
            current.append(token)
    if current:
        turns.append(current)
    if turns:
        docs.append(turns)
    return docs


def _sentence_ends(tokenizer: Tokenizer) -> np.ndarray:
    ends = np.zeros(len(tokenizer.pieces), dtype=bool)
    for index in range(6, len(tokenizer.pieces)):
        piece = tokenizer.decode([index]).rstrip().rstrip("\"'")
        ends[index] = bool(piece) and piece[-1] in ".!?"
    return ends


def _without_film_sentences(ids: list[int], ends: np.ndarray, tokenizer: Tokenizer) -> tuple[list[int], int]:
    """Drop film-credit sentences from plain-text documents. Other sentences in the row stay."""
    dropped = 0
    rebuilt: list[int] = []

    def emit(tokens: list[int]) -> None:
        nonlocal dropped
        if not tokens:
            return
        eos = tokens[-1] == EOS
        body = tokens[:-1] if eos else tokens
        kept: list[int] = []
        sentence: list[int] = []
        for token in body:
            sentence.append(token)
            if ends[token]:
                if FILM_CREDIT.search(tokenizer.decode(sentence)):
                    dropped += 1
                else:
                    kept.extend(sentence)
                sentence = []
        if sentence:
            if FILM_CREDIT.search(tokenizer.decode(sentence)):
                dropped += 1
            else:
                kept.extend(sentence)
        if kept:
            rebuilt.append(BOS)
            rebuilt.extend(kept)
            if eos:
                rebuilt.append(EOS)

    document: list[int] = []
    started = False
    for token in ids:
        if token == BOS:
            if started:
                emit(document)
            started = True
            document = []
        else:
            document.append(token)
    if started:
        emit(document)
    return rebuilt, dropped


def strip_film_credits(
    rows: np.ndarray, mix: np.ndarray, sources: list[str], tokenizer: Tokenizer
) -> tuple[np.ndarray, np.ndarray]:
    """Remove the film-credit sentence and leave the rest of the row.

    Wikipedia questions lose a film answer packed beside ordinary definitions. Plain text
    loses a film's opening credit and keeps the article's other sentences.
    """
    wiki = sources.index("wiki")
    plain = [sources.index(name) for name in ("web", "textbook", "wikitext") if name in sources]
    ends = _sentence_ends(tokenizer)
    answers = sentences = 0

    wiki_rows = (mix[:, wiki] > 0) & np.isclose(mix.sum(axis=1), mix[:, wiki])
    for index in np.flatnonzero(wiki_rows):
        ids = [int(token) for token in rows[index] if int(token) != PAD]
        kept_docs: list[list[int]] = []
        for turns in _wiki_turns(ids):
            kept: list[list[int]] = []
            for turn in turns:
                bot = turn.index(BOT) if BOT in turn else -1
                end = turn.index(EOS) if EOS in turn else len(turn)
                reply = tokenizer.decode(turn[bot + 1 : end]) if bot >= 0 else ""
                if bot >= 0 and FILM_CREDIT.search(reply):
                    answers += 1
                    continue
                kept.append(turn)
            if kept:
                kept_docs.append([BOS, *(token for turn in kept for token in turn)])
        rebuilt = [token for doc in kept_docs for token in doc]
        rows[index] = PAD
        rows[index, : len(rebuilt)] = rebuilt
        mix[index, wiki] = int((rows[index] != PAD).sum())

    for label in plain:
        chosen = (mix[:, label] > 0) & np.isclose(mix.sum(axis=1), mix[:, label])
        for index in np.flatnonzero(chosen):
            ids = [int(token) for token in rows[index] if int(token) != PAD]
            if not FILM_CREDIT.search(tokenizer.decode(ids)):
                continue
            rebuilt, dropped = _without_film_sentences(ids, ends, tokenizer)
            sentences += dropped
            rows[index] = PAD
            if len(rebuilt) > rows.shape[1]:
                rebuilt = rebuilt[: rows.shape[1]]
            rows[index, : len(rebuilt)] = rebuilt
            mix[index, label] = int((rows[index] != PAD).sum())

    keep = mix.sum(axis=1) > 0
    removed = int((~keep).sum())
    print(
        f"dropped {answers} film-credit wiki answers and {sentences} film-credit sentences"
        + (f", removing {removed} rows that had nothing else" if removed else ""),
        flush=True,
    )
    if removed:
        return rows[keep], mix[keep]
    return rows, mix


def main() -> None:
    info = json.loads((DATA / "info.json").read_text(encoding="utf-8"))
    tokenizer_text = (DATA / "tokenizer.json").read_text(encoding="utf-8")
    tokenizer = Tokenizer.from_payload(json.loads(tokenizer_text))
    sources: list[str] = info["sources"]
    dev = device()

    train_rows, train_mix = strip_film_credits(
        np.load(DATA / "train.npy"),
        np.load(DATA / "train_mix.npy").astype(np.float64),
        sources,
        tokenizer,
    )
    val_rows, _ = strip_film_credits(
        np.load(DATA / "val.npy"),
        np.load(DATA / "val_mix.npy").astype(np.float64),
        sources,
        tokenizer,
    )
    val_rows = val_rows[:EVAL_ROWS]
    passes = np.array([PASSES[source] for source in sources], dtype=np.float64)
    row_weights = (train_mix @ passes) / np.maximum(1, train_mix.sum(axis=1))
    steps_total = math.ceil(row_weights.sum() / BATCH)
    if MAX_STEPS:
        steps_total = min(steps_total, MAX_STEPS)
    eval_every = int(os.environ.get("EVAL_EVERY", max(1000, round(steps_total / 50, -3))))

    config = dict(CONFIG)
    config["vocabSize"] = len(tokenizer.pieces)
    raw_model = ScratchGPT(config).to(dev)
    raw_model.use_fast_attention(True)
    model: torch.nn.Module = torch.compile(raw_model) if dev.type == "cuda" and COMPILE else raw_model
    autocast = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    tokens_per_pass = int((train_rows != PAD).sum())
    print(
        f"{count_parameters(raw_model)} parameters on {dev}, {train_rows.shape[0]} rows "
        f"({tokens_per_pass} real tokens), {val_rows.shape[0]} val rows, {steps_total} steps",
        flush=True,
    )

    decay = [param for param in raw_model.parameters() if param.ndim >= 2]
    no_decay = [param for param in raw_model.parameters() if param.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=LR,
        betas=(0.9, 0.95),
        fused=dev.type == "cuda",
    )
    data_id = hashlib.sha1(tokenizer_text.encode() + str(train_rows.shape).encode()).hexdigest()[:12]
    fingerprint = {
        "config": config,
        "steps": steps_total,
        "data": data_id,
        "passes": PASSES,
        "lr": LR,
        "loss": LOSS,
        "schedule": "wsd",
    }
    start = 0
    best_val = math.inf
    stale_evals = 0
    if LATEST.exists():
        saved = torch.load(LATEST, map_location=dev, weights_only=False)
        if saved.get("fingerprint") == fingerprint:
            raw_model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            start = int(saved["step"])
            best_val = float(saved.get("best_val", math.inf))
            stale_evals = int(saved.get("stale_evals", 0))
            print(f"resuming at step {start}, best val {best_val:.3f}", flush=True)
        else:
            print("checkpoint is from another run, starting over", flush=True)

    batches = DocumentBatches(train_rows, row_weights, dev)
    print(f"fast causal batches: {batches.fast_share:.0%} of steps", flush=True)
    val = torch.from_numpy(val_rows.astype(np.int32)).to(dev)
    running = torch.zeros((), device=dev)
    step = start
    begun = time.time()
    model.train()
    while step < steps_total:
        batch, fast = batches.batch(BATCH)
        lr = learning_rate(step, steps_total)
        for group in opt.param_groups:
            group["lr"] = lr
        loss = loss_on(model, batch, autocast, fast=fast)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        running += loss.detach()
        step += 1
        if step % 100 == 0:
            rate = (step - start) * BATCH * config["maxSeq"] / (time.time() - begun)
            print(f"step {step} loss {float(running) / 100:.3f} lr {lr:.5f} {rate:.0f} tok/s", flush=True)
            running.zero_()
        if step % eval_every == 0 or step == steps_total:
            val_loss = evaluate(model, val, autocast)
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                stale_evals = 0
                CHECKPOINTS.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model": raw_model.state_dict(),
                        "config": config,
                        "tokenizer": tokenizer.payload(),
                        "step": step,
                        "val_loss": val_loss,
                    },
                    BEST,
                )
            else:
                stale_evals += 1
            print(f"step {step} val {val_loss:.3f}{' (best)' if improved else ''}", flush=True)
            for prompt in PROMPTS:
                print(f"  [{prompt}] {sample(raw_model, tokenizer, prompt, dev)}", flush=True)
            CHECKPOINTS.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": raw_model.state_dict(),
                    "opt": opt.state_dict(),
                    "step": step,
                    "fingerprint": fingerprint,
                    "best_val": best_val,
                    "stale_evals": stale_evals,
                },
                LATEST,
            )
            if stale_evals >= PATIENCE:
                print(f"no improvement in {PATIENCE} evaluations, stopping at step {step}", flush=True)
                break
    print(f"best val {best_val:.3f} saved to {BEST}. Run npm run model:export to ship it.", flush=True)


if __name__ == "__main__":
    main()
