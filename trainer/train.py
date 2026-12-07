"""Pretrain Scratch from a run config.

    python train.py runs/base.json                      one GPU, the Mac (MPS), or CPU
    torchrun --nproc_per_node=4 train.py runs/base.json  several GPUs on one machine

The run config (see runs/*.json) names a model preset, a token budget, a batch size in tokens, the
learning-rate schedule, and the data mix per source. Gradient accumulation keeps the batch the same
on any number of GPUs. Checkpoints go to checkpoints/<run>/: latest.pt (resume), best.pt (lowest
validation loss), final.pt (end of the schedule), and log.jsonl.

The schedule is warmup, stable, decay (WSD). The token budget can be lowered while a run is still in
the stable phase: resume with the edited config and the decay starts at the new point. The last
`decayFraction` of steps also switches to `decayMix`, which adds chat data so the model already knows
the user and bot layout before SFT.

Hidden weight matrices train with Muon, embeddings and norms with AdamW.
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

from model import Scratch, count_parameters, make_config
from text import BOS, BOT, EOS, USER, Tokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CHECKPOINTS = ROOT / "checkpoints"
PROBES = [
    "What is the capital of France?",
    "Why is the sky blue?",
    "Who wrote Romeo and Juliet?",
    "What is photosynthesis?",
    "Tell me a short story about a fox.",
    "Write a TypeScript function that returns the largest number in an array.",
]


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


class Mixture:
    """Random windows of seq_len + 1 tokens from each source's shards, chosen by mix weight."""

    def __init__(self, split: str, seq_len: int, sources: list[str]) -> None:
        self.seq_len = seq_len
        self.shards: dict[str, tuple[list[np.memmap], np.ndarray]] = {}
        for name in sources:
            files = sorted((DATA / name).glob(f"{split}_*.bin"))
            maps = [np.memmap(path, dtype=np.uint16, mode="r") for path in files]
            maps = [m for m in maps if len(m) > seq_len + 1]
            if not maps:
                raise SystemExit(f"no {split} data for {name}; run data.py build")
            ends = np.cumsum([len(m) - seq_len - 1 for m in maps])
            self.shards[name] = (maps, ends)

    def tokens(self, name: str) -> int:
        return sum(len(m) for m in self.shards[name][0])

    def window(self, name: str, rng: np.random.Generator) -> np.ndarray:
        maps, ends = self.shards[name]
        offset = int(rng.integers(0, ends[-1]))
        file = int(np.searchsorted(ends, offset, side="right"))
        start = offset - (int(ends[file - 1]) if file else 0)
        return np.asarray(maps[file][start : start + self.seq_len + 1], dtype=np.int64)

    def batch(self, mix: dict[str, float], size: int, rng: np.random.Generator) -> torch.Tensor:
        names = list(mix)
        weights = np.array([mix[name] for name in names], dtype=np.float64)
        picks = rng.choice(len(names), size=size, p=weights / weights.sum())
        return torch.from_numpy(np.stack([self.window(names[i], rng) for i in picks]))


def learning_rate_scale(step: int, total: int, warmup: int, decay_fraction: float) -> float:
    decay_start = int(total * (1 - decay_fraction))
    if step < warmup:
        return (step + 1) / warmup
    if step < decay_start:
        return 1.0
    return max(0.0, (total - step) / max(1, total - decay_start))


def make_optimizers(model: Scratch, run: dict[str, Any]) -> list[torch.optim.Optimizer]:
    hidden = [p for name, p in model.named_parameters() if p.ndim == 2 and name.startswith("layers.")]
    other = [p for name, p in model.named_parameters() if not (p.ndim == 2 and name.startswith("layers."))]
    fused = next(model.parameters()).is_cuda
    adamw = torch.optim.AdamW(
        other, lr=run["lr"], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, fused=fused
    )
    if run.get("optimizer", "muon") == "adamw":
        adamw.add_param_group({"params": hidden, "weight_decay": run["weightDecay"]})
        return [adamw]
    muon = torch.optim.Muon(
        hidden, lr=run["lr"], weight_decay=run["weightDecay"], momentum=0.95, adjust_lr_fn="match_rms_adamw"
    )
    return [adamw, muon]


@torch.no_grad()
def evaluate(model: torch.nn.Module, mixture: Mixture, run: dict[str, Any], device: str, rank: int, world: int) -> dict[str, float]:
    model.eval()
    losses = {}
    per_rank = max(1, run["evalSequences"] // world)
    for name in mixture.shards:
        rng = np.random.default_rng([1234, rank, list(mixture.shards).index(name)])
        total = torch.zeros(2, device=device)
        for start in range(0, per_rank, run["microBatch"]):
            size = min(run["microBatch"], per_rank - start)
            rows = mixture.batch({name: 1.0}, size, rng).to(device)
            with autocast(device):
                loss = model(rows[:, :-1], rows[:, 1:])
            total += torch.stack([loss.float() * size, torch.tensor(float(size), device=device)])
        if world > 1:
            dist.all_reduce(total)
        losses[name] = (total[0] / total[1]).item()
    model.train()
    return losses


Probe = str | list[str]
"""A question, or a conversation: user, bot, user, ... ending on the user turn to answer."""


@torch.no_grad()
def probe(
    model: Scratch, tokenizer: Tokenizer, device: str, max_new: int = 40, prompts: list[Probe] | None = None
) -> list[list[str]]:
    """[question, greedy answer] for a few fixed prompts, to watch knowledge appear during training."""
    model.eval()
    answers = []
    for prompt in prompts or PROBES:
        turns = [prompt] if isinstance(prompt, str) else prompt
        ids = [BOS]
        for index, text in enumerate(turns):
            if index % 2 == 0:
                ids += [USER, *tokenizer.encode(text), BOT]
            else:
                ids += [*tokenizer.encode(text), EOS]
        question = " / ".join(turns)
        cache = model.new_cache(device)
        logits = model.step(torch.tensor([ids], device=device), cache, 0)
        out: list[int] = []
        for position in range(len(ids), min(len(ids) + max_new, model.config["maxSeq"])):
            token = int(logits.argmax())
            if token == EOS:
                break
            out.append(token)
            logits = model.step(torch.tensor([[token]], device=device), cache, position)
        answers.append([question, tokenizer.decode(out)])
    model.train()
    return answers


def autocast(device: str) -> contextlib.AbstractContextManager:
    if device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def save(path: Path, payload: dict[str, Any]) -> None:
    staged = path.with_suffix(".tmp")
    torch.save(payload, staged)
    os.replace(staged, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    args = parser.parse_args()
    run = json.loads(args.config.read_text())
    name = run.get("name", args.config.stem)
    out = CHECKPOINTS / name

    rank, world, local = env_int("RANK", 0), env_int("WORLD_SIZE", 1), env_int("LOCAL_RANK", 0)
    if world > 1:
        dist.init_process_group("nccl")
    if torch.cuda.is_available():
        device = f"cuda:{local}"
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    main_process = rank == 0

    tokenizer = Tokenizer.from_payload(json.loads((DATA / "tokenizer.json").read_text()))
    config = make_config(run["preset"], **run.get("model", {}))
    if len(tokenizer) > config["vocabSize"]:
        raise SystemExit(f"tokenizer has {len(tokenizer)} pieces, the model has {config['vocabSize']}")
    seq_len = run.get("seqLen", config["maxSeq"])
    sources = sorted(set(run["mix"]) | set(run.get("decayMix", {})))
    train_data = Mixture("train", seq_len, sources)
    val_data = Mixture("val", seq_len, sources)

    per_step = run["microBatch"] * seq_len * world
    accum = max(1, round(run["batchTokens"] / per_step))
    batch_tokens = accum * per_step
    total_steps = int(run["tokens"] // batch_tokens)

    torch.manual_seed(run.get("seed", 0))
    model = Scratch(config).to(device)
    optimizers = make_optimizers(model, run)
    step = 0
    best = math.inf
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        for optimizer, state in zip(optimizers, saved["optimizers"]):
            optimizer.load_state_dict(state)
        step, best = saved["step"], saved.get("best", math.inf)
        if main_process:
            print(f"resumed {latest} at step {step}", flush=True)
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["initial_lr"] = run["lr"]

    trained = model
    if run.get("compile", True) and device.startswith("cuda"):
        trained = torch.compile(model)
    if world > 1:
        trained = DistributedDataParallel(trained, device_ids=[local])

    if main_process:
        params = count_parameters(model)
        print(
            f"{name}: {params / 1e6:.1f}M parameters, {world} x {device.split(':')[0]}, "
            f"{batch_tokens:,} tokens per step ({accum} micro-steps), {total_steps:,} steps, "
            f"{total_steps * batch_tokens / 1e9:.2f}B tokens",
            flush=True,
        )
        for source in sources:
            print(f"  {source}: {train_data.tokens(source) / 1e6:,.0f}M train tokens", flush=True)
        (out / "run.json").write_text(
            json.dumps({**run, "config": config, "world": world, "tokensPerStep": batch_tokens, "steps": total_steps}, indent=1)
        )

    log = open(out / "log.jsonl", "a") if main_process else None
    last_time = time.time()
    tokens_since = 0
    limit = min(total_steps, args.max_steps or total_steps)
    while step < limit:
        decaying = step >= int(total_steps * (1 - run["decayFraction"]))
        mix = run.get("decayMix", run["mix"]) if decaying else run["mix"]
        scale = learning_rate_scale(step, total_steps, run["warmupSteps"], run["decayFraction"])
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * scale

        rng = np.random.default_rng([run.get("seed", 0), rank, step])
        loss_sum = torch.zeros((), device=device)
        for micro in range(accum):
            rows = train_data.batch(mix, run["microBatch"], rng)
            rows = rows.pin_memory().to(device, non_blocking=True) if device.startswith("cuda") else rows.to(device)
            sync = contextlib.nullcontext() if world == 1 or micro == accum - 1 else trained.no_sync()
            with sync, autocast(device):
                loss = trained(rows[:, :-1], rows[:, 1:]) / accum
            loss.backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), run.get("gradClip", 1.0))
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        step += 1
        tokens_since += batch_tokens

        if step % run.get("logEvery", 10) == 0 or step == limit:
            if world > 1:
                dist.all_reduce(loss_sum, op=dist.ReduceOp.AVG)
            now = time.time()
            rate = tokens_since / (now - last_time)
            last_time, tokens_since = now, 0
            if main_process:
                eta = (total_steps - step) * batch_tokens / rate / 3600
                record = {"step": step, "loss": loss_sum.item(), "lr": run["lr"] * scale, "grad": grad_norm.item(), "tokS": rate}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(
                    f"step {step}/{total_steps} loss {record['loss']:.4f} lr {record['lr']:.2e} grad {record['grad']:.2f} "
                    f"{rate:,.0f} tok/s eta {eta:.2f}h{' decay' if decaying else ''}",
                    flush=True,
                )

        if step % run["evalEvery"] == 0 or step == limit:
            losses = evaluate(trained, val_data, run, device, rank, world)
            mean = sum(losses.values()) / len(losses)
            if main_process:
                print(f"val step {step}: mean {mean:.4f} " + " ".join(f"{k} {v:.4f}" for k, v in losses.items()), flush=True)
                answers = probe(model, tokenizer, device)
                for question, answer in answers:
                    print(f"  {question} -> {answer!r}", flush=True)
                log.write(json.dumps({"step": step, "val": losses, "probes": answers}) + "\n")
                log.flush()
                payload = {
                    "model": model.state_dict(),
                    "config": config,
                    "tokenizer": tokenizer.payload(),
                    "step": step,
                    "best": min(best, mean),
                    "val": losses,
                    "run": run,
                }
                if mean < best:
                    best = mean
                    save(out / "best.pt", payload)
                save(latest, {**payload, "optimizers": [optimizer.state_dict() for optimizer in optimizers]})
                if step == total_steps:
                    save(out / "final.pt", payload)
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
