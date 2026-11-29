"""Fine-tune a trained ScratchGPT on conversation data, and report validation loss per source.

Starts from checkpoints/best.pt (the main run) and trains a few thousand more steps at a low
learning rate on rows that are mostly chat, assistant, Q&A, wiki, scratch, synthetic,
or dialogue conversations. Only bot replies (and plain text) are supervised. REPLAY (default 0.15) of the
sampled rows come from stories and plain text, weighted like the main run, so the model keeps
what it learned there; without it, story loss rose about as much as chat loss fell.

Writes checkpoints/finetuned.pt in the same format as best.pt. It never touches best.pt or
latest.pt, so the main run and its resume state are unaffected. Export the result with
    npm run model:export -- --source trainer/checkpoints/finetuned.pt

Selection: with CHAT=1, the output checkpoint holds the step with the fewest misses on
the held-out nouns in evalset/definitions.json. A step is kept only when body.json and
memory.json have not gotten worse, the conversation probe has not gotten more than 0.10
worse, "what is the sun?" says star and not that it is shining or a song or a movie, and
the held-out name Harper is still recalled. When the definition score is tied with the
source, a step is still kept the first time the sun answer becomes acceptable. With PROBE=1 (the default when CHAT is off) it holds the step with the lowest
loss on held-out name replies. Conversation loss is still printed. PROBE=0 and CHAT=0 keep
the checkpoint with the lowest conversation loss. Story loss is printed beside it, so
forgetting is visible. Losses cover only supervised reply tokens.

Environment: FT_STEPS (cap), BATCH (default 32), MIN_SHARE (default 0.5, the smallest share of
a row's tokens that must come from the fine-tune sources), REPLAY (default 0.15), SOURCE
(checkpoint to start from), PASSES (JSON object merged over the conversation weights),
LR (default 2e-4), EVAL_EVERY (default 500), PATIENCE (default 3),
CHAT=1 (select by the held-out conversation probe instead of the name probe),
PROBE=0 (select by conversation loss instead of the name probe),
COMPILE=0 (skip torch.compile on CUDA), FORCE=1 (run even if train.py is running; do not do that).

Usage: finetune.py [--eval-only]   reports best.pt per source and exits
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import ScratchGPT, count_parameters
from conversation_score import grade_greedy, has_word, load_chats
from text import BOS, BOT, EOS, PAD, USER, Tokenizer
from train import (
    BATCH,
    CHECKPOINTS,
    COMPILE,
    DATA,
    PROMPTS,
    DocumentBatches,
    device,
    document_logits,
    learning_rate,
    strip_film_credits,
    targets,
)
from train import PASSES as MAIN_PASSES

SOURCE = Path(os.environ.get("SOURCE", CHECKPOINTS / "best.pt"))
OUTPUT = Path(os.environ["OUTPUT"]) if os.environ.get("OUTPUT") else CHECKPOINTS / "finetuned.pt"
MAX_STEPS = int(os.environ.get("FT_STEPS", 0))
MIN_SHARE = float(os.environ.get("MIN_SHARE", 0.5))
REPLAY = float(os.environ.get("REPLAY", 0.15))
LR = float(os.environ.get("LR", "2e-4"))  # a tenth of the main run's peak unless overridden
WARMUP = 100
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "500"))
PATIENCE = int(os.environ.get("PATIENCE", "3"))
# PROBE=1 keeps the step that best recalls a held-out name. These names are not in the
# synthetic follow-ups, and "sam" is the eval name, so the score is generalization.
PROBE = os.environ.get("PROBE", "1") == "1"
CHAT = os.environ.get("CHAT", "0") == "1"
NAME_PROBES = [
    (
        [("my name is harper.", "nice to meet you, harper.")],
        "what is my name?",
        "your name is harper.",
    ),
    (
        [
            ("my name is soren.", "nice to meet you, soren."),
            ("tell me a joke.", "why did the teddy bear skip dessert? he was already stuffed."),
            ("how are you feeling today?", "i am doing well, thanks for asking."),
            ("what is 3 plus 4?", "3 plus 4 is 7."),
        ],
        "what is my name?",
        "your name is soren.",
    ),
    (
        [("my name is sam.", "nice to meet you, sam!")],
        "what is my name?",
        "your name is sam.",
    ),
]
# Expected times each conversation row is seen.
PASSES = {"chat": 1, "assistant": 2, "qa": 3, "wiki": 1, "scratch": 10, "synthetic": 2, "dialogue": 0}
_passes_env = json.loads(os.environ.get("PASSES", "{}"))
PASSES.update(_passes_env)
# Dialogue is its own source. A chat run sees the other synthetic files once, and the
# repeated question pattern several times, unless the run names those weights itself.
if CHAT and "synthetic" not in _passes_env:
    PASSES["synthetic"] = 1
if CHAT and "dialogue" not in _passes_env:
    PASSES["dialogue"] = 12
CONVERSATION = tuple(PASSES)
TRAINED = tuple(source for source in CONVERSATION if PASSES.get(source, 0) > 0)
REPLAYED = ("stories", "continue", "web", "textbook", "wikitext")
STORY_ROWS = 1000  # story rows scored during training to watch for forgetting


@torch.no_grad()
def row_losses(model: torch.nn.Module, rows: torch.Tensor, autocast: torch.autocast) -> tuple[np.ndarray, np.ndarray]:
    """Summed loss and supervised token count for each row."""
    model.eval()
    sums: list[torch.Tensor] = []
    counts: list[torch.Tensor] = []
    for start in range(0, rows.shape[0], 64):
        batch = rows[start : start + 64].long()
        with autocast:
            logits = document_logits(model, batch)
        wanted = targets(batch, "reply")
        token_loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            wanted.reshape(-1),
            ignore_index=PAD,
            reduction="none",
        ).view(batch.shape[0], -1)
        sums.append(token_loss.sum(dim=1).cpu())
        counts.append((wanted != PAD).sum(dim=1).cpu())
    model.train()
    return torch.cat(sums).numpy().astype(np.float64), torch.cat(counts).numpy().astype(np.float64)


def group_report(
    model: torch.nn.Module,
    rows: torch.Tensor,
    labels: np.ndarray,
    sources: list[str],
    autocast: torch.autocast,
) -> dict[str, tuple[float, int]]:
    """Token-weighted loss for each group of rows, labeled by the source that supplies most of the row."""
    sums, counts = row_losses(model, rows, autocast)
    report: dict[str, tuple[float, int]] = {}
    for index, source in enumerate(sources):
        mask = labels == index
        tokens = counts[mask].sum()
        if mask.any() and tokens > 0:
            report[source] = (float(sums[mask].sum() / tokens), int(mask.sum()))
    conversation = np.isin(labels, [sources.index(s) for s in TRAINED])
    tokens = counts[conversation].sum()
    report["conversation"] = (float(sums[conversation].sum() / max(1, tokens)), int(conversation.sum()))
    return report


def print_report(title: str, report: dict[str, tuple[float, int]], before: dict[str, tuple[float, int]] | None) -> None:
    print(title, flush=True)
    for name, (loss, rows) in report.items():
        change = f"  ({loss - before[name][0]:+.3f})" if before and name in before else ""
        print(f"  {name:13s} {loss:.3f}{change}  [{rows} rows]", flush=True)


@torch.no_grad()
def sample(model: ScratchGPT, tokenizer: Tokenizer, prompt: str, dev: torch.device) -> str:
    """Greedy reply with the app's repetition penalty (1.2) and three-piece repeat ban."""
    ids = [BOS, USER, *tokenizer.encode(prompt), BOT]
    start = len(ids)
    model.eval()
    for _ in range(60):
        window = ids[-model.config["maxSeq"] :]
        window[0] = BOS
        logits = model(torch.tensor([window], dtype=torch.long, device=dev))[0, -1].float()
        for piece in set(ids[start:]):
            logits[piece] = logits[piece] / 1.2 if logits[piece] > 0 else logits[piece] * 1.2
        generated = ids[start:]
        if len(generated) >= 2:
            prefix = tuple(generated[-2:])
            for index in range(len(generated) - 2):
                if tuple(generated[index : index + 2]) == prefix:
                    logits[generated[index + 2]] = -1e9
        logits[[PAD, BOS, USER, 5]] = -1e9
        nxt = int(torch.argmax(logits).item())
        if nxt == EOS:
            break
        ids.append(nxt)
    model.train()
    return tokenizer.decode(ids[start:]).strip()


def chat_prefix(tokenizer: Tokenizer, history: list[tuple[str, str]], question: str) -> list[int]:
    ids = [BOS]
    for user, bot in history:
        ids.extend([USER, *tokenizer.encode(user), BOT, *tokenizer.encode(bot), EOS])
    ids.extend([USER, *tokenizer.encode(question), BOT])
    return ids


@torch.no_grad()
def name_probe(model: ScratchGPT, tokenizer: Tokenizer, dev: torch.device) -> tuple[float, list[str]]:
    """Mean loss of held-out name replies, and a greedy reply for each question."""
    total = 0.0
    count = 0
    replies: list[str] = []
    model.eval()
    for history, question, answer in NAME_PROBES:
        prefix = chat_prefix(tokenizer, history, question)
        reply = [*tokenizer.encode(answer), EOS]
        full = prefix + reply
        logits = model(torch.tensor([full], dtype=torch.long, device=dev))[0].float()
        predicted = logits[len(prefix) - 1 : len(full) - 1]
        target = torch.tensor(reply, dtype=torch.long, device=dev)
        item = float(F.cross_entropy(predicted, target, reduction="mean"))
        total += item
        count += 1
        replies.append(f"{item:.3f} {question} -> {sample_ids(model, tokenizer, list(prefix), dev)}")
    model.train()
    return total / max(1, count), replies


@torch.no_grad()
def sample_ids(model: ScratchGPT, tokenizer: Tokenizer, ids: list[int], dev: torch.device) -> str:
    start = len(ids)
    for _ in range(40):
        window = ids[-model.config["maxSeq"] :]
        window[0] = BOS
        logits = model(torch.tensor([window], dtype=torch.long, device=dev))[0, -1].float()
        logits[[PAD, BOS, USER, 5]] = -1e9
        nxt = int(torch.argmax(logits).item())
        if nxt == EOS:
            break
        ids.append(nxt)
    return tokenizer.decode(ids[start:]).strip()


@torch.no_grad()
def keeps_facts(model: ScratchGPT, tokenizer: Tokenizer, dev: torch.device) -> tuple[bool, list[str]]:
    """The sun reply says star, and Harper's name is still recalled."""
    sun = sample(model, tokenizer, "what is the sun?", dev).lower()
    sun_ok = has_word(sun, "star") and not any(
        has_word(sun, word) for word in ("shining", "song", "movie", "film", "album", "band", "series")
    )
    history, question, _answer = NAME_PROBES[0]
    model.eval()
    harper = sample_ids(model, tokenizer, chat_prefix(tokenizer, history, question), dev).lower()
    model.train()
    harper_ok = has_word(harper, "harper")
    return sun_ok and harper_ok, [
        f"sun {'ok' if sun_ok else 'miss'} -> {sun}",
        f"harper {'ok' if harper_ok else 'miss'} -> {harper}",
    ]


def training_running() -> bool:
    try:
        found = subprocess.run(["pgrep", "-f", r"train\.py"], capture_output=True, text=True)
    except FileNotFoundError:
        return False
    return found.returncode == 0 and bool(found.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true", help="report the source checkpoint per source and exit")
    eval_only = parser.parse_args().eval_only

    if not eval_only and training_running() and os.environ.get("FORCE") != "1":
        raise SystemExit("train.py is running. Let it finish first (two trainings fight over the GPU and memory).")
    if not SOURCE.exists():
        raise SystemExit(f"{SOURCE} does not exist. Run npm run model:train first.")

    info = json.loads((DATA / "info.json").read_text(encoding="utf-8"))
    sources: list[str] = info["sources"]
    dev = device()
    saved = torch.load(SOURCE, map_location="cpu", weights_only=False)
    tokenizer = Tokenizer.from_payload(saved["tokenizer"])
    config = {key: int(saved["config"][key]) for key in saved["config"]}
    raw_model = ScratchGPT(config)
    raw_model.load_state_dict(saved["model"])
    raw_model.to(dev)
    raw_model.use_fast_attention(True)
    model: torch.nn.Module = torch.compile(raw_model) if dev.type == "cuda" and COMPILE else raw_model
    autocast = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    print(
        f"{count_parameters(raw_model)} parameters from {SOURCE.name} "
        f"(step {saved.get('step')}, val {saved.get('val_loss')}) on {dev}",
        flush=True,
    )

    val_np, val_mix = strip_film_credits(
        np.load(DATA / "val.npy"),
        np.load(DATA / "val_mix.npy").astype(np.float64),
        sources,
        tokenizer,
    )
    val_rows = torch.from_numpy(val_np.astype(np.int32)).to(dev)
    val_labels = val_mix.argmax(axis=1)
    baseline = group_report(model, val_rows, val_labels, sources, autocast)
    print_report("source checkpoint, validation loss per source", baseline, None)
    if eval_only:
        return

    # Quick evaluation during training: every conversation row plus a fixed sample of the rest.
    conversation = np.isin(val_labels, [sources.index(s) for s in TRAINED])
    others = np.flatnonzero(~conversation)
    rng = np.random.default_rng(0)
    quick = np.sort(np.concatenate([np.flatnonzero(conversation), rng.choice(others, min(STORY_ROWS, len(others)), replace=False)]))
    quick_rows = val_rows[torch.from_numpy(quick).to(dev)]
    quick_labels = val_labels[quick]

    train_rows, train_mix = strip_film_credits(
        np.load(DATA / "train.npy"),
        np.load(DATA / "train_mix.npy").astype(np.float64),
        sources,
        tokenizer,
    )
    totals = np.maximum(1, train_mix.sum(axis=1))

    def share(names: tuple[str, ...]) -> np.ndarray:
        return train_mix[:, [sources.index(s) for s in names if s in sources]].sum(axis=1) / totals

    def weights_for(passes: dict[str, float]) -> np.ndarray:
        return (train_mix @ np.array([passes.get(source, 0.0) for source in sources])) / totals

    conversation_weights = np.where(share(CONVERSATION) >= MIN_SHARE, weights_for(PASSES), 0.0)
    replay_weights = np.where(share(REPLAYED) >= MIN_SHARE, weights_for({s: MAIN_PASSES[s] for s in REPLAYED}), 0.0)
    if REPLAY > 0 and replay_weights.sum() > 0:
        replay_weights *= REPLAY / (1 - REPLAY) * conversation_weights.sum() / replay_weights.sum()
    else:
        replay_weights[:] = 0
    row_weights = conversation_weights + replay_weights
    keep = row_weights > 0
    steps_total = math.ceil(row_weights.sum() / BATCH)
    if MAX_STEPS:
        steps_total = min(steps_total, MAX_STEPS)
    print(
        f"fine-tuning on {int((conversation_weights > 0).sum())} conversation rows plus {REPLAY:.0%} replay "
        f"from {int((replay_weights > 0).sum())} rows, {steps_total} steps of {BATCH} rows, lr {LR}",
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
    batches = DocumentBatches(train_rows[keep], row_weights[keep], dev)
    print(f"fast causal batches: {batches.fast_share:.0%} of steps", flush=True)
    running = torch.zeros((), device=dev)
    best = math.inf
    chat_ceiling = 1.0
    memory_ceiling = 1.0
    body_ceiling = 1.0
    had_sun = False
    if CHAT:
        chat_best, opening, summary = grade_greedy(raw_model, tokenizer, load_chats(True), dev)
        chat_ceiling = chat_best + 0.10
        print(
            f"source chat probe {chat_best:.3f}  answer {summary['answer']:.3f}  ask {summary['ask']:.3f}  plain {summary['plain']:.3f}",
            flush=True,
        )
        for line in opening:
            print(f"  [{line}]", flush=True)
        memory_ceiling, memory_lines, memory_summary = grade_greedy(raw_model, tokenizer, load_chats(memory=True), dev)
        print(
            f"source memory probe {memory_ceiling:.3f}  answer {memory_summary['answer']:.3f}  ask {memory_summary['ask']:.3f}  plain {memory_summary['plain']:.3f}",
            flush=True,
        )
        for line in memory_lines:
            print(f"  [{line}]", flush=True)
        body_ceiling, body_lines, body_summary = grade_greedy(raw_model, tokenizer, load_chats(body=True), dev)
        print(
            f"source body probe {body_ceiling:.3f}  answer {body_summary['answer']:.3f}  plain {body_summary['plain']:.3f}",
            flush=True,
        )
        for line in body_lines:
            print(f"  [{line}]", flush=True)
        held_out = [chat for chat in load_chats(definitions=True) if chat["id"] not in ("sun", "moon")]
        best, definition_lines, definition_summary = grade_greedy(raw_model, tokenizer, held_out, dev)
        print(
            f"source definition probe {best:.3f}  answer {definition_summary['answer']:.3f}  plain {definition_summary['plain']:.3f}",
            flush=True,
        )
        for line in definition_lines:
            print(f"  [{line}]", flush=True)
        had_sun, fact_lines = keeps_facts(raw_model, tokenizer, dev)
        for line in fact_lines:
            print(f"  [{line}]", flush=True)
    elif PROBE:
        best, opening = name_probe(raw_model, tokenizer, dev)
        print(f"source name probe {best:.3f}", flush=True)
        for line in opening:
            print(f"  [{line}]", flush=True)
    stale = 0
    saved_any = False
    begun = time.time()
    model.train()
    for step in range(1, steps_total + 1):
        batch, fast = batches.batch(BATCH)
        lr = learning_rate(step - 1, steps_total, LR, WARMUP)
        for group in opt.param_groups:
            group["lr"] = lr
        with autocast:
            logits = model(batch, segmented=not fast)
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            targets(batch, "reply").reshape(-1),
            ignore_index=PAD,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        running += loss.detach()
        if step % 100 == 0:
            rate = step * BATCH * config["maxSeq"] / (time.time() - begun)
            print(f"step {step} loss {float(running) / 100:.3f} lr {lr:.6f} {rate:.0f} tok/s", flush=True)
            running.zero_()
        if step % EVAL_EVERY == 0 or step == steps_total:
            report = group_report(model, quick_rows, quick_labels, sources, autocast)
            conversation_loss = report["conversation"][0]
            chat_loss, chat_lines, chat_summary = (
                grade_greedy(raw_model, tokenizer, load_chats(True), dev) if CHAT else (math.inf, [], {})
            )
            memory_loss, memory_lines, memory_summary = (
                grade_greedy(raw_model, tokenizer, load_chats(memory=True), dev) if CHAT else (math.inf, [], {})
            )
            body_loss, body_lines, body_summary = (
                grade_greedy(raw_model, tokenizer, load_chats(body=True), dev) if CHAT else (math.inf, [], {})
            )
            definition_loss, definition_lines, definition_summary = (
                grade_greedy(
                    raw_model,
                    tokenizer,
                    [chat for chat in load_chats(definitions=True) if chat["id"] not in ("sun", "moon")],
                    dev,
                )
                if CHAT
                else (math.inf, [], {})
            )
            probe_loss, probe_lines = (name_probe(raw_model, tokenizer, dev) if PROBE else (conversation_loss, []))
            if CHAT:
                score = definition_loss
            elif PROBE:
                score = probe_loss
            else:
                score = conversation_loss
            facts_ok, fact_lines = keeps_facts(raw_model, tokenizer, dev) if CHAT else (True, [])
            chat_ok = chat_loss <= chat_ceiling
            memory_ok = memory_loss <= memory_ceiling
            body_ok = body_loss <= body_ceiling
            if CHAT:
                gates = facts_ok and chat_ok and memory_ok and body_ok
                # Held-out nouns can already be perfect, so a tied score still counts once the
                # sun answer changes from a miss to star.
                sun_newly_ok = facts_ok and not had_sun
                improved = gates and (score < best or (sun_newly_ok and score <= best))
                blocked = (score < best or sun_newly_ok) and not improved
            else:
                improved = score < best
                blocked = False
            if improved:
                best = score
                had_sun = True
                stale = 0
                saved_any = True
                CHECKPOINTS.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model": raw_model.state_dict(),
                        "config": config,
                        "tokenizer": tokenizer.payload(),
                        "step": step,
                        "val_loss": score,
                        "finetuned_from": str(SOURCE.name),
                    },
                    OUTPUT,
                )
            else:
                stale += 1
            stories = report.get("stories", (math.nan, 0))[0]
            mark = " (best)" if improved else (" blocked" if blocked else "")
            if CHAT:
                print(
                    f"step {step} definitions {definition_loss:.3f}{mark}  answer {definition_summary['answer']:.3f}  body {body_loss:.3f}  memory {memory_loss:.3f}  chat {chat_loss:.3f}  conversation {conversation_loss:.3f}  stories {stories:.3f}",
                    flush=True,
                )
                for line in definition_lines:
                    print(f"  [{line}]", flush=True)
                if not memory_ok:
                    for line in memory_lines:
                        if line.startswith("miss"):
                            print(f"  [{line}]", flush=True)
                if not body_ok:
                    for line in body_lines:
                        if line.startswith("miss"):
                            print(f"  [{line}]", flush=True)
                for line in fact_lines:
                    print(f"  [{line}]", flush=True)
            if PROBE:
                print(f"step {step} name probe {probe_loss:.3f}{' (best)' if improved and not CHAT else ''}  conversation {conversation_loss:.3f}  stories {stories:.3f}", flush=True)
                for line in probe_lines:
                    print(f"  [{line}]", flush=True)
            if not CHAT and not PROBE:
                print(
                    f"step {step} conversation {conversation_loss:.3f}{mark}  stories {stories:.3f}",
                    flush=True,
                )
            for prompt in PROMPTS:
                print(f"  [{prompt}] {sample(raw_model, tokenizer, prompt, dev)}", flush=True)
            if stale >= PATIENCE:
                print(f"no improvement in {PATIENCE} evaluations, stopping at step {step}", flush=True)
                break

    if not saved_any:
        raise SystemExit("fine-tuning never beat the source checkpoint; nothing was saved.")
    final = torch.load(OUTPUT, map_location="cpu", weights_only=False)
    raw_model.load_state_dict(final["model"])
    after = group_report(model, val_rows, val_labels, sources, autocast)
    print_report(f"finetuned.pt (step {final['step']}), validation loss per source, change from {SOURCE.name}", after, baseline)
    print(f"saved {OUTPUT}. Export with: npm run model:export -- --source {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
