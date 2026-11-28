"""Fine-tune a trained ScratchGPT on conversation data, and report validation loss per source.

Starts from checkpoints/best.pt (the main run) and trains a few thousand more steps at a low
learning rate on rows that are mostly chat, assistant, Q&A, wiki or identity text. Stories are
left out, so the model keeps what it learned from them and shifts toward conversation.

Writes checkpoints/finetuned.pt in the same format as best.pt. It never touches best.pt or
latest.pt, so the main run and its resume state are unaffected. Export the result with
    npm run model:export -- --source trainer/checkpoints/finetuned.pt

Selection: finetuned.pt holds the step with the lowest loss on validation rows whose main
source is conversational ("conversation loss"). Loss on story rows is printed beside it, so
forgetting is visible. Both losses cover only supervised reply tokens, like train.py.

Environment: FT_STEPS (cap), BATCH (default 32), MIN_SHARE (default 0.5, the smallest share of
a row's tokens that must come from the fine-tune sources), SOURCE (checkpoint to start from), COMPILE=0 (skip torch.compile on CUDA),
FORCE=1 (run even if train.py is running; do not do that).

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

from model import CONFIG, ScratchGPT, count_parameters
from text import BOS, BOT, EOS, PAD, USER, Tokenizer
from train import BATCH, CHECKPOINTS, COMPILE, DATA, PROMPTS, device, reply_targets

SOURCE = Path(os.environ.get("SOURCE", CHECKPOINTS / "best.pt"))
OUTPUT = CHECKPOINTS / "finetuned.pt"
MAX_STEPS = int(os.environ.get("FT_STEPS", 0))
MIN_SHARE = float(os.environ.get("MIN_SHARE", 0.5))
LR = 2e-4  # a tenth of the main run's peak
WARMUP = 100
EVAL_EVERY = 500
PATIENCE = 3
# Expected times each row is seen. Stories are 0: they are the data the main run already used.
PASSES = {"stories": 0, "continue": 0, "chat": 1, "assistant": 2, "qa": 3, "wiki": 1, "identity": 30}
CONVERSATION = ("chat", "assistant", "qa", "wiki", "identity")
STORY_ROWS = 1000  # story rows scored during training to watch for forgetting


def learning_rate(step: int, steps_total: int) -> float:
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, steps_total - WARMUP)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1)))
    return LR * (0.1 + 0.9 * cosine)


@torch.no_grad()
def row_losses(model: torch.nn.Module, rows: torch.Tensor, autocast: torch.autocast) -> tuple[np.ndarray, np.ndarray]:
    """Summed loss and supervised token count for each row."""
    model.eval()
    sums: list[torch.Tensor] = []
    counts: list[torch.Tensor] = []
    for start in range(0, rows.shape[0], 64):
        batch = rows[start : start + 64].long()
        with autocast:
            logits = model(batch)
        targets = reply_targets(batch)
        token_loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=PAD,
            reduction="none",
        ).view(batch.shape[0], -1)
        sums.append(token_loss.sum(dim=1).cpu())
        counts.append((targets != PAD).sum(dim=1).cpu())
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
    conversation = np.isin(labels, [sources.index(s) for s in CONVERSATION])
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

    val_rows = torch.from_numpy(np.load(DATA / "val.npy").astype(np.int32)).to(dev)
    val_labels = np.load(DATA / "val_mix.npy").argmax(axis=1)
    baseline = group_report(model, val_rows, val_labels, sources, autocast)
    print_report("source checkpoint, validation loss per source", baseline, None)
    if eval_only:
        return

    # Quick evaluation during training: every conversation row plus a fixed sample of the rest.
    conversation = np.isin(val_labels, [sources.index(s) for s in CONVERSATION])
    others = np.flatnonzero(~conversation)
    rng = np.random.default_rng(0)
    quick = np.sort(np.concatenate([np.flatnonzero(conversation), rng.choice(others, min(STORY_ROWS, len(others)), replace=False)]))
    quick_rows = val_rows[torch.from_numpy(quick).to(dev)]
    quick_labels = val_labels[quick]

    train_rows = np.load(DATA / "train.npy")
    train_mix = np.load(DATA / "train_mix.npy").astype(np.float64)
    passes = np.array([PASSES[source] for source in sources], dtype=np.float64)
    totals = np.maximum(1, train_mix.sum(axis=1))
    keep = (train_mix[:, [sources.index(s) for s in CONVERSATION]].sum(axis=1) / totals) >= MIN_SHARE
    row_weights = np.where(keep, (train_mix @ passes) / totals, 0.0)
    steps_total = math.ceil(row_weights.sum() / BATCH)
    if MAX_STEPS:
        steps_total = min(steps_total, MAX_STEPS)
    print(
        f"fine-tuning on {int(keep.sum())} of {train_rows.shape[0]} rows "
        f"({MIN_SHARE:.0%}+ conversation), {steps_total} steps of {BATCH} rows, lr {LR}",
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
    tokens = torch.from_numpy(train_rows[keep].astype(np.int32)).to(dev)
    weights = torch.from_numpy(row_weights[keep]).float().to(dev)
    running = torch.zeros((), device=dev)
    best = math.inf
    stale = 0
    begun = time.time()
    model.train()
    for step in range(1, steps_total + 1):
        batch = tokens[torch.multinomial(weights, BATCH, replacement=True)].long()
        lr = learning_rate(step - 1, steps_total)
        for group in opt.param_groups:
            group["lr"] = lr
        with autocast:
            logits = model(batch)
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            reply_targets(batch).reshape(-1),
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
            improved = conversation_loss < best
            if improved:
                best = conversation_loss
                stale = 0
                CHECKPOINTS.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model": raw_model.state_dict(),
                        "config": config,
                        "tokenizer": tokenizer.payload(),
                        "step": step,
                        "val_loss": conversation_loss,
                        "finetuned_from": str(SOURCE.name),
                    },
                    OUTPUT,
                )
            else:
                stale += 1
            stories = report.get("stories", (math.nan, 0))[0]
            print(
                f"step {step} conversation {conversation_loss:.3f}{' (best)' if improved else ''}  stories {stories:.3f}",
                flush=True,
            )
            for prompt in PROMPTS:
                print(f"  [{prompt}] {sample(raw_model, tokenizer, prompt, dev)}", flush=True)
            if stale >= PATIENCE:
                print(f"no improvement in {PATIENCE} evaluations, stopping at step {step}", flush=True)
                break

    if not OUTPUT.exists():
        raise SystemExit("fine-tuning never improved on the first evaluation; nothing was saved.")
    final = torch.load(OUTPUT, map_location="cpu", weights_only=False)
    raw_model.load_state_dict(final["model"])
    after = group_report(model, val_rows, val_labels, sources, autocast)
    print_report(f"finetuned.pt (step {final['step']}), validation loss per source, change from {SOURCE.name}", after, baseline)
    print(f"saved {OUTPUT}. Export with: npm run model:export -- --source trainer/checkpoints/finetuned.pt", flush=True)


if __name__ == "__main__":
    main()
