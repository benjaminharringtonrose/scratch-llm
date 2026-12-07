"""Supervised fine-tuning on conversations, from a pretrained checkpoint.

    python sft.py runs/sft.json
    torchrun --nproc_per_node=4 sft.py runs/sft.json

Whole conversations from the chat sources (each starts with bos) are packed into rows of seqLen + 1
tokens. A conversation never spans two rows; one longer than a row is cut. Loss counts only bot
replies and their closing eos. `replay` mixes in plain pretraining windows, with loss on every token,
so the model keeps what it learned. Writes checkpoints/<run>/final.pt and best.pt.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import calculator
from model import load_checkpoint
from text import BOS, BOT, EOS, PAD, SEEN_BOT, USER, Tokenizer
from train import CHECKPOINTS, DATA, Mixture, Probe, autocast, env_int, probe, save

# What the app needs from a chat model, checked at every eval during SFT: small talk, keeping
# names straight, recovering from an odd reply, opinions and feelings, and a little knowledge and code.
CHAT_PROBES: list[Probe] = [
    "Hey! How's it going?",
    ["My name is Ben.", "Nice to meet you, Ben!", "What's your name?"],
    ["My name is Ben.", "Nice to meet you, Ben!", "What's your name?", "My name is Scratch.", "And what's mine?"],
    ["Just seeing how you are doing", "Your name is Jamie.", "I never said that"],
    "What's your favorite animal?",
    "How do you feel about being a chatbot?",
    "Which is better, summer or winter?",
    "Why is the sky blue?",
    "Write a TypeScript function that returns the largest number in an array.",
]


class Conversations:
    """Every conversation in one source and split, as (shard, start, end)."""

    def __init__(self, name: str, split: str) -> None:
        self.maps: list[np.memmap] = []
        spans = []
        for shard, path in enumerate(sorted((DATA / name).glob(f"{split}_*.bin"))):
            tokens = np.memmap(path, dtype=np.uint16, mode="r")
            starts = np.fromfile(path.with_suffix(".idx"), dtype=np.uint64).astype(np.int64)
            ends = np.append(starts[1:], len(tokens))
            self.maps.append(tokens)
            spans.append(np.stack([np.full(len(starts), shard), starts, ends], axis=1))
        if not spans:
            raise SystemExit(f"no {split} conversations for {name}; run data.py build")
        self.spans = np.concatenate(spans)

    def get(self, index: int) -> np.ndarray:
        shard, start, end = self.spans[index]
        return np.asarray(self.maps[shard][start:end], dtype=np.int64)


# Set in main() from the run's tokenizer: hides calculator results (" = 445" after >>) from the loss.
RESULT_MASK: calculator.ResultMask | None = None


def bot_targets(row: np.ndarray) -> np.ndarray:
    """Targets for row[:-1]: the next token where it belongs to a bot reply, else -1. A calculator's
    inserted result is not a target either: the runtime writes it, not the model."""
    inputs, targets = row[:-1], row[1:].copy()
    marker = np.where(np.isin(inputs, (BOS, USER, BOT, SEEN_BOT)), inputs, -1)
    index = np.where(marker >= 0, np.arange(len(inputs)), 0)
    last = marker[np.maximum.accumulate(index)]
    # A reply after SEEN_BOT is context only (text.CONTEXT_ONLY): read, not trained on.
    keep = (last == BOT) & ~np.isin(targets, (BOS, USER, BOT, SEEN_BOT, PAD))
    targets[~keep] = -1
    if RESULT_MASK is not None:
        RESULT_MASK.apply(inputs, targets)
    return targets


def pack(pool: list[np.ndarray], width: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows of width tokens from whole conversations, padded with pad (no loss). First-fit decreasing:
    each conversation, longest first, goes in the first row with room, so short ones fill the gaps the
    long ones leave instead of collecting in the last rows."""
    rows: list[list[np.ndarray]] = []
    room: list[int] = []
    for conversation in sorted(pool, key=len, reverse=True):
        conversation = conversation[:width]
        for i, free in enumerate(room):
            if len(conversation) <= free:
                rows[i].append(conversation)
                room[i] -= len(conversation)
                break
        else:
            rows.append([conversation])
            room.append(width - len(conversation))
    rows = [np.concatenate(row) for row in rows]
    inputs = np.full((len(rows), width - 1), PAD, dtype=np.int64)
    targets = np.full((len(rows), width - 1), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        row = np.pad(row, (0, width - len(row)), constant_values=PAD)
        targets[i] = bot_targets(row)
        inputs[i] = np.where(row[:-1] == SEEN_BOT, BOT, row[:-1])  # the model sees an ordinary reply
    return inputs, targets


def sample_rows(
    sources: dict[str, Conversations], mix: dict[str, float], rows: int, width: int, rng: np.random.Generator,
    stitch: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """About `rows` packed rows: draws conversations until their tokens fill that many rows.

    A `stitch` share of the draws become one conversation made of 2 or 3 unrelated ones, each from a
    source picked by the mix: the user changes the subject, and the bot must answer the new question
    instead of continuing the old topic. The real follow-ups in the data teach the opposite case."""
    names = list(mix)
    weights = np.array([mix[name] for name in names])
    weights = weights / weights.sum()

    def draw() -> np.ndarray:
        source = sources[names[rng.choice(len(names), p=weights)]]
        return source.get(int(rng.integers(len(source.spans))))

    pool, tokens = [], 0
    while tokens < rows * width * 0.97:
        conversation = draw()
        if rng.random() < stitch:
            for _ in range(int(rng.integers(1, 3))):
                more = draw()
                if len(conversation) + len(more) - 1 > width:
                    pool.append(more)
                    tokens += min(len(more), width)
                    continue
                conversation = np.concatenate([conversation, more[1:]])  # drop its bos
        pool.append(conversation)
        tokens += min(len(conversation), width)
    inputs, targets = pack(pool, width)
    # Packing can give a row or two more than asked for; drop rows at random, so no kind of
    # conversation (short ones, say) is the one that gets dropped.
    keep = np.sort(rng.permutation(len(inputs))[:rows])
    return torch.from_numpy(inputs[keep]), torch.from_numpy(targets[keep])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    run = json.loads(args.config.read_text())
    name = run.get("name", args.config.stem)
    out = CHECKPOINTS / name
    out.mkdir(parents=True, exist_ok=True)

    rank, world, local = env_int("RANK", 0), env_int("WORLD_SIZE", 1), env_int("LOCAL_RANK", 0)
    if world > 1:
        dist.init_process_group("nccl")
    if torch.cuda.is_available():
        device = f"cuda:{local}"
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    main_process = rank == 0

    model, saved = load_checkpoint(str(CHECKPOINTS / run["init"]), device)
    tokenizer = Tokenizer.from_payload(saved["tokenizer"])
    global RESULT_MASK
    RESULT_MASK = calculator.ResultMask(tokenizer)
    built_with = DATA / "tokenizer.json"
    if built_with.exists() and json.loads(built_with.read_text()) != saved["tokenizer"]:
        raise SystemExit(f"{built_with} is not the tokenizer of {run['init']}, so the shards hold the wrong ids; "
                         "write the checkpoint's tokenizer there and rebuild the data")
    width =run.get("seqLen", model.config["maxSeq"]) + 1
    train_sources = {source: Conversations(source, "train") for source in run["mix"]}
    val_sources = {source: Conversations(source, "val") for source in run["mix"]}
    replay = run.get("replay", {})
    replay_data = Mixture("train", width - 1, list(replay)) if replay else None
    replay_rows = round(run["microBatch"] * run.get("replayFraction", 0.0)) if replay else 0

    per_step = run["microBatch"] * world
    accum = max(1, round(run["batchRows"] / per_step))
    total_steps = int(run["tokens"] // (accum * per_step * (width - 1)))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=run["lr"], betas=(0.9, 0.95), weight_decay=run.get("weightDecay", 0.0),
        fused=device.startswith("cuda"),
    )
    trained: torch.nn.Module = model
    if run.get("compile", True) and device.startswith("cuda"):
        trained = torch.compile(model)
    if world > 1:
        trained = DistributedDataParallel(trained, device_ids=[local])
    if main_process:
        tokens_per_step = accum * per_step * (width - 1)
        (out / "run.json").write_text(json.dumps({**run, "world": world, "tokensPerStep": tokens_per_step, "steps": total_steps}, indent=1))
        counts = ", ".join(f"{k} {len(v.spans):,}" for k, v in train_sources.items())
        print(f"{name}: from {run['init']} (step {saved.get('step')}), {total_steps} steps of {accum * per_step} rows; {counts}", flush=True)

    def loss_of(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with autocast(device):
            logits = trained(inputs)
        return torch.nn.functional.cross_entropy(
            logits.float().flatten(0, 1), targets.flatten(), ignore_index=-1, reduction="sum"
        )

    @torch.no_grad()
    def validate() -> float:
        trained.eval()
        rng = np.random.default_rng([99, rank])
        total = torch.zeros(2, device=device)
        for _ in range(max(1, run.get("evalBatches", 8) // world)):
            inputs, targets = sample_rows(val_sources, run["mix"], run["microBatch"], width, rng)
            total[0] += loss_of(inputs.to(device), targets.to(device))
            total[1] += (targets >= 0).sum().to(device)
        if world > 1:
            dist.all_reduce(total)
        trained.train()
        return (total[0] / total[1]).item()

    best = math.inf
    last = time.time()
    limit = min(total_steps, args.max_steps or total_steps)
    log = open(out / "log.jsonl", "a") if main_process else None
    for step in range(1, limit + 1):
        warm = min(1.0, step / run.get("warmupSteps", 20))
        lr = run["lr"] * warm * (0.5 * (1 + math.cos(math.pi * step / total_steps)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        rng = np.random.default_rng([run.get("seed", 0), rank, step])
        batches = []
        for _ in range(accum):
            inputs, targets = sample_rows(
                train_sources, run["mix"], run["microBatch"] - replay_rows, width, rng, run.get("stitch", 0.0)
            )
            if replay_rows:
                windows = replay_data.batch(replay, replay_rows, rng)
                inputs = torch.cat([inputs, windows[:, :-1]])
                targets = torch.cat([targets, windows[:, 1:]])
            batches.append((inputs, targets))
        count = sum(int((t >= 0).sum()) for _, t in batches)
        counted = torch.tensor(float(count), device=device)
        if world > 1:
            dist.all_reduce(counted)
        loss_total = torch.zeros((), device=device)
        for micro, (inputs, targets) in enumerate(batches):
            sync = contextlib.nullcontext() if world == 1 or micro == accum - 1 else trained.no_sync()
            with sync:
                loss = loss_of(inputs.to(device), targets.to(device)) * world / counted
                loss.backward()
            loss_total += loss.detach() / world
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if world > 1:
            dist.all_reduce(loss_total)
        if main_process and (step % run.get("logEvery", 10) == 0 or step == limit):
            now = time.time()
            print(f"step {step}/{total_steps} loss {loss_total.item():.4f} lr {lr:.2e} grad {grad.item():.2f} {now - last:.1f}s", flush=True)
            log.write(json.dumps({"step": step, "loss": loss_total.item(), "lr": lr}) + "\n")
            log.flush()
            last = now
        if step % run["evalEvery"] == 0 or step == limit:
            val = validate()
            if main_process:
                print(f"val step {step}: {val:.4f}", flush=True)
                answers = probe(model, tokenizer, device, max_new=60, prompts=CHAT_PROBES)
                for question, answer in answers:
                    print(f"  {question} -> {answer!r}", flush=True)
                log.write(json.dumps({"step": step, "val": {"sft": val}, "probes": answers}) + "\n")
                log.flush()
                payload = {"model": model.state_dict(), "config": model.config, "tokenizer": tokenizer.payload(),
                           "step": step, "val": {"sft": val}, "run": run, "init": run["init"]}
                if val < best:
                    best = val
                    save(out / "best.pt", payload)
                if step == limit:
                    save(out / "final.pt", payload)
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
