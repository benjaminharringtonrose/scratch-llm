"""Train the from-scratch transformer on packed TinyStories blocks."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model import CONFIG, ScratchGPT, count_parameters, export_weights
from text import BOS, BOT, EOS, PAD, USER, decode_tokens

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CHECKPOINT = ROOT / "checkpoints" / "latest.pt"
EXPORT = ROOT.parent / "src" / "llm" / "weights.json"
BATCH = 32
LR = 3e-3
PROMPTS = [
    "hello",
    "how are you?",
    "what is your name?",
    "tell me a joke",
    "tell me a story about a cat",
]


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def learning_rate(step: int, steps_total: int) -> float:
    warmup = 200
    if step < warmup:
        return LR * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps_total - warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1)))
    return LR * (0.1 + 0.9 * cosine)


@torch.no_grad()
def sample(model: ScratchGPT, vocab: list[str], prompt: str, dev: torch.device) -> str:
    from text import encode_words

    lookup = {token: index for index, token in enumerate(vocab)}
    ids = [BOS, USER, *encode_words(prompt, lookup), BOT]
    model.eval()
    for _ in range(48):
        window = ids[-model.config["maxSeq"] :]
        if window[0] != BOS:
            window[0] = BOS
        tokens = torch.tensor([window], dtype=torch.long, device=dev)
        logits = model(tokens)[0, -1]
        logits[PAD] = -1e9
        logits[BOS] = -1e9
        logits[USER] = -1e9
        logits[5] = -1e9
        nxt = int(torch.argmax(logits).item())
        if nxt == EOS:
            break
        ids.append(nxt)
        if len(ids) >= 12 and ids[-4:] == ids[-8:-4]:
            break
    reply = ids[ids.index(BOT) + 1 :]
    model.train()
    return decode_tokens(reply, vocab)


def reply_targets(batch: torch.Tensor) -> torch.Tensor:
    """Supervise bot replies, including the closing eos, and ignore the user's words."""
    length = batch.shape[1]
    index = torch.arange(length, device=batch.device).view(1, -1).expand_as(batch)
    missing = torch.full_like(index, -1)
    last_bot = torch.cummax(torch.where(batch == BOT, index, missing), dim=1).values
    last_user = torch.cummax(torch.where(batch == USER, index, missing), dim=1).values
    in_reply = last_bot > last_user
    targets = batch[:, 1:].clone()
    return targets.masked_fill(~in_reply[:, :-1], PAD)


def main() -> None:
    vocab = json.loads((DATA / "vocab.json").read_text(encoding="utf-8"))
    blocks = np.load(DATA / "blocks.npy")
    dev = device()
    config = dict(CONFIG)
    config["vocabSize"] = len(vocab)
    steps_total = max(24_000, min(48_000, 3 * blocks.shape[0] // BATCH))
    model = ScratchGPT(config).to(dev)
    print(
        f"{count_parameters(model)} parameters on {dev}, {blocks.shape[0]} blocks, {steps_total} steps",
        flush=True,
    )
    decay = [param for name, param in model.named_parameters() if param.ndim >= 2]
    no_decay = [param for name, param in model.named_parameters() if param.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=LR,
        betas=(0.9, 0.95),
    )
    fingerprint = {"config": config, "steps": steps_total}
    start = 0
    if CHECKPOINT.exists():
        saved = torch.load(CHECKPOINT, map_location=dev, weights_only=False)
        if saved.get("fingerprint") == fingerprint:
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            start = int(saved["step"])
            print(f"resuming at step {start}", flush=True)
        else:
            print("checkpoint is from another run, starting over", flush=True)

    tokens = torch.from_numpy(blocks.astype(np.int64))
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    step = start
    running = 0.0
    begun = time.time()
    model.train()
    while step < steps_total:
        batch_index = torch.randint(0, tokens.shape[0], (BATCH,))
        batch = tokens[batch_index].to(dev)
        lr = learning_rate(step, steps_total)
        for group in opt.param_groups:
            group["lr"] = lr
        logits = model(batch)
        targets = reply_targets(batch)
        loss = loss_fn(logits[:, :-1].reshape(-1, logits.shape[-1]), targets.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.item())
        step += 1
        if step % 100 == 0:
            elapsed = time.time() - begun
            rate = (step - start) * BATCH * model.config["maxSeq"] / elapsed
            print(
                f"step {step} loss {running / 100:.3f} lr {lr:.5f} {rate:.0f} tok/s",
                flush=True,
            )
            running = 0.0
        if step % 2000 == 0 or step == steps_total:
            CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "fingerprint": fingerprint},
                CHECKPOINT,
            )
            for prompt in PROMPTS:
                print(f"  [{prompt}] {sample(model, vocab, prompt, dev)}", flush=True)
            if step == steps_total:
                export_weights(model, vocab, str(EXPORT))
                print(f"exported {EXPORT}", flush=True)


if __name__ == "__main__":
    main()
