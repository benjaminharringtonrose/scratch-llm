"""Evaluate a checkpoint on fixed prompts and fixed held-out text, so runs can be compared.

Replies are sampled the way src/llm/generate.ts does it (temperature 0.7, top-k 40, top-p 0.9,
repetition penalty 1.2, no repeated 3-grams, 80 new pieces, the same stop and trim rules),
SAMPLES times per prompt with fixed seeds. For each group of prompts in evalset/prompts.json
it reports:

- correct: share of replies containing an expected word (prompts with `expect` only)
- story: share of replies that open with "once upon a time" (bad outside story prompts)
- words: mean reply length; ends: share ending in . ! or ?; repeats: repeated word 3-grams

Loss per byte: nats per UTF-8 byte of bot reply text in evalset/heldout.json, by group. Unlike
validation loss per token, it stays comparable across tokenizers and data builds.

Results go to trainer/evals/<name>.json with every reply.

Usage:
    eval.py CHECKPOINT [--name NAME] [--judge]
    eval.py --compare A.json B.json [...]

--judge asks a large hosted model to rate each reply from 1 to 5 (needs OPENAI_API_KEY or
ANTHROPIC_API_KEY, and JUDGE_MODEL set to a model name that provider serves; see llm_api.py).
Environment: SAMPLES (default 3).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from context import fit_context
from model import ScratchGPT
from text import BOS, BOT, EOS, PAD, UNK, USER, Tokenizer

ROOT = Path(__file__).resolve().parent
EVALSET = ROOT / "evalset"
RESULTS = ROOT / "evals"
SAMPLES = int(os.environ.get("SAMPLES", 3))
MAX_NEW = 80
TEMPERATURE = 0.7
TOP_K = 40
TOP_P = 0.9
PENALTY = 1.2
NGRAM = 3
BANNED = [PAD, BOS, USER, UNK]
STOP = {EOS, PAD, BOS, USER}


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(path: Path, dev: torch.device) -> tuple[ScratchGPT, Tokenizer, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = ScratchGPT({key: int(value) for key, value in saved["config"].items()})
    model.load_state_dict(saved["model"])
    model.to(dev).eval()
    model.use_fast_attention(True)
    info = {key: saved.get(key) for key in ("step", "val_loss", "finetuned_from")}
    return model, Tokenizer.from_payload(saved["tokenizer"]), info


def encode_chat(tokenizer: Tokenizer, turns: list[str]) -> list[int]:
    """Same layout as encodePrompt in src/llm/tokenizer.ts: bot turns close with eos."""
    ids = [BOS]
    for index, text in enumerate(turns):
        if index % 2 == 0:
            ids += [USER, *tokenizer.encode(text)]
        else:
            ids += [BOT, *tokenizer.encode(text), EOS]
    return ids + [BOT]


def fit(ids: list[int], max_seq: int) -> list[int]:
    """Same turn-aware fit as src/llm/context.ts. Drops oldest whole turns first."""
    return fit_context(ids, max_seq)["ids"]


def pick(logits: np.ndarray, rng: np.random.Generator) -> int:
    finite = np.flatnonzero(np.isfinite(logits))
    order = finite[np.argsort(-logits[finite], kind="stable")][:TOP_K]
    weights = np.exp((logits[order] - logits[order[0]]) / TEMPERATURE)
    shares = weights / weights.sum()
    kept = 0
    mass = 0.0
    while kept < len(order) and (kept == 0 or mass < TOP_P):
        mass += shares[kept]
        kept += 1
    chosen = weights[:kept] / weights[:kept].sum()
    return int(order[rng.choice(kept, p=chosen)])


def last_full_sentence(text: str) -> str:
    end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    return text[: end + 1] if end > 0 else text


@torch.no_grad()
def generate(model: ScratchGPT, tokenizer: Tokenizer, prompts: list[list[str]], dev: torch.device) -> list[str]:
    """All prompts at once: right-padded rows, each reading the logits at its own last position."""
    max_seq = model.config["maxSeq"]
    rows = [fit(encode_chat(tokenizer, turns), max_seq) for turns in prompts]
    generated: list[list[int]] = [[] for _ in rows]
    finished = [False] * len(rows)
    rngs = [np.random.default_rng(1000 + index) for index in range(len(rows))]
    for _ in range(MAX_NEW):
        active = [index for index, done in enumerate(finished) if not done]
        if not active:
            break
        for index in active:
            rows[index] = fit(rows[index], max_seq)
        width = max(len(rows[index]) for index in active)
        batch = torch.full((len(active), width), PAD, dtype=torch.long)
        for slot, index in enumerate(active):
            batch[slot, : len(rows[index])] = torch.tensor(rows[index])
        logits = model(batch.to(dev)).float()
        lengths = torch.tensor([len(rows[index]) - 1 for index in active], device=dev)
        last = logits[torch.arange(len(active), device=dev), lengths].cpu().numpy().astype(np.float64)
        for slot, index in enumerate(active):
            scores = last[slot]
            scores[BANNED] = -np.inf
            reply = generated[index]
            for piece in set(reply):
                scores[piece] = scores[piece] / PENALTY if scores[piece] > 0 else scores[piece] * PENALTY
            if len(reply) >= NGRAM - 1:
                prefix = reply[len(reply) - (NGRAM - 1) :]
                for start in range(len(reply) - NGRAM + 1):
                    if reply[start : start + NGRAM - 1] == prefix:
                        scores[reply[start + NGRAM - 1]] = -np.inf
            nxt = pick(scores, rngs[index])
            if nxt in STOP:
                finished[index] = True
                continue
            rows[index].append(nxt)
            reply.append(nxt)
            if len(reply) >= 8 and reply[-4:] == reply[-8:-4]:
                del reply[-4:]
                finished[index] = True
    texts = []
    for index, reply in enumerate(generated):
        raw = tokenizer.decode(reply).strip()
        texts.append(raw if finished[index] else last_full_sentence(raw))
    return texts


def repeated_trigrams(text: str) -> float:
    words = text.split()
    grams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def contains(text: str, words: list[str]) -> bool:
    return any(re.search(r"(?<![a-z0-9])" + re.escape(word.lower()), text) for word in words)


def score_prompts(model: ScratchGPT, tokenizer: Tokenizer, dev: torch.device) -> tuple[list[dict], dict]:
    groups = json.loads((EVALSET / "prompts.json").read_text(encoding="utf-8"))["groups"]
    items = []
    for group, entries in groups.items():
        for entry in entries:
            turns = entry["prompt"] if isinstance(entry["prompt"], list) else [entry["prompt"]]
            items.append({"group": group, "turns": turns, "expect": entry.get("expect")})
    prompts = [item["turns"] for item in items for _ in range(SAMPLES)]
    texts = iter(generate(model, tokenizer, prompts, dev))
    for item in items:
        item["replies"] = [next(texts) for _ in range(SAMPLES)]

    summary: dict[str, dict[str, float]] = {}
    for group in groups:
        replies = [(item, reply) for item in items if item["group"] == group for reply in item["replies"]]
        expected = [contains(reply, item["expect"]) for item, reply in replies if item["expect"]]
        summary[group] = {
            "correct": float(np.mean(expected)) if expected else math.nan,
            "story": float(np.mean([reply.startswith("once upon a time") for _, reply in replies])),
            "words": float(np.mean([len(reply.split()) for _, reply in replies])),
            "ends": float(np.mean([reply.rstrip("\"' ").endswith((".", "!", "?")) for _, reply in replies])),
            "repeats": float(np.mean([repeated_trigrams(reply) for _, reply in replies])),
        }
    all_expected = [contains(r, i["expect"]) for i in items if i["expect"] for r in i["replies"]]
    off_topic = [r.startswith("once upon a time") for i in items if i["group"] not in ("story", "followup") for r in i["replies"]]
    summary["overall"] = {
        "correct": float(np.mean(all_expected)),
        "story": float(np.mean(off_topic)),
        "words": float(np.mean([len(r.split()) for i in items for r in i["replies"]])),
        "ends": float(np.mean([r.rstrip("\"' ").endswith((".", "!", "?")) for i in items for r in i["replies"]])),
        "repeats": float(np.mean([repeated_trigrams(r) for i in items for r in i["replies"]])),
    }
    return items, summary


@torch.no_grad()
def loss_per_byte(model: ScratchGPT, tokenizer: Tokenizer, dev: torch.device) -> dict[str, float]:
    heldout = json.loads((EVALSET / "heldout.json").read_text(encoding="utf-8"))
    max_seq = model.config["maxSeq"]
    report: dict[str, float] = {}
    for group, docs in heldout.items():
        rows: list[list[int]] = []
        masks: list[list[bool]] = []
        total_bytes = 0
        for turns in docs:
            ids, mask = [BOS], [False]
            for user, bot in turns:
                user_ids, bot_ids = tokenizer.encode(user), tokenizer.encode(bot)
                room = max_seq - len(ids) - len(user_ids) - 3
                if room < 8:
                    break
                bot_ids = bot_ids[:room]
                ids += [USER, *user_ids, BOT]
                mask += [False] * (len(user_ids) + 2)
                ids += [*bot_ids, EOS]
                mask += [True] * (len(bot_ids) + 1)
                total_bytes += len(tokenizer.decode(bot_ids).encode("utf-8"))
            rows.append(ids)
            masks.append(mask)
        nats = 0.0
        for start in range(0, len(rows), 64):
            chunk = rows[start : start + 64]
            width = max(len(row) for row in chunk)
            batch = torch.full((len(chunk), width), PAD, dtype=torch.long)
            target_mask = torch.zeros((len(chunk), width), dtype=torch.bool)
            for slot, row in enumerate(chunk):
                batch[slot, : len(row)] = torch.tensor(row)
                target_mask[slot, : len(row)] = torch.tensor(masks[start + slot])
            batch = batch.to(dev)
            logits = model(batch).float()[:, :-1]
            losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), reduction="none")
            nats += float((losses.view(len(chunk), -1) * target_mask[:, 1:].to(dev)).sum())
        report[group] = nats / max(1, total_bytes)
    report["overall"] = float(np.mean([report[group] for group in heldout]))
    return report


def judge(items: list[dict]) -> dict[str, float]:
    """Ask a hosted model to rate replies 1-5 (JUDGE_MODEL, see llm_api.py). Returns the mean per group."""
    import llm_api

    rubric = (
        "You rate replies from Scratch, a tiny chatbot for children that runs on a phone. "
        "Score 1 to 5: 5 = relevant, correct, and natural; 3 = on topic but flawed; 1 = off topic or nonsense. "
        "Reply with only the number."
    )
    scores: dict[str, list[float]] = {}
    for item in items:
        conversation = "\n".join(f"{'User' if i % 2 == 0 else 'Scratch'}: {t}" for i, t in enumerate(item["turns"]))
        for reply in item["replies"]:
            text = llm_api.complete("JUDGE_MODEL", rubric, f"{conversation}\nScratch: {reply}", 5, temperature=0)
            found = re.search(r"[1-5]", text)
            if found:
                scores.setdefault(item["group"], []).append(float(found.group()))
    report = {group: float(np.mean(values)) for group, values in scores.items()}
    report["overall"] = float(np.mean([v for values in scores.values() for v in values]))
    return report


def print_summary(result: dict) -> None:
    print(f"{result['name']}  (step {result['info'].get('step')})")
    print(f"  {'group':12s} {'correct':>8s} {'story':>6s} {'words':>6s} {'ends':>5s} {'repeat':>7s}")
    for group, row in result["prompts"].items():
        correct = "-" if math.isnan(row["correct"]) else f"{row['correct']:.0%}"
        print(f"  {group:12s} {correct:>8s} {row['story']:>6.0%} {row['words']:>6.1f} {row['ends']:>5.0%} {row['repeats']:>7.1%}")
    print("  loss per byte: " + "  ".join(f"{k} {v:.3f}" for k, v in result["lossPerByte"].items()))
    if result.get("judge"):
        print("  judge (1-5): " + "  ".join(f"{k} {v:.2f}" for k, v in result["judge"].items()))


def compare(paths: list[Path]) -> None:
    results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    names = [result["name"][-18:] for result in results]
    print(f"{'':22s}" + "".join(f"{name:>20s}" for name in names))
    for group in results[0]["prompts"]:
        for metric in ("correct", "story"):
            values = [result["prompts"].get(group, {}).get(metric, math.nan) for result in results]
            if all(math.isnan(v) for v in values):
                continue
            print(f"{group + ' ' + metric:22s}" + "".join(f"{'-' if math.isnan(v) else f'{v:.0%}':>20s}" for v in values))
    for group in results[0]["lossPerByte"]:
        values = [result["lossPerByte"].get(group, math.nan) for result in results]
        print(f"{'loss/byte ' + group:22s}" + "".join(f"{v:>20.3f}" for v in values))
    if all(result.get("judge") for result in results):
        values = [result["judge"]["overall"] for result in results]
        print(f"{'judge overall':22s}" + "".join(f"{v:>20.2f}" for v in values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--compare", nargs="+", type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
        return
    if not args.checkpoint:
        parser.error("pass a checkpoint or --compare")
    dev = device()
    model, tokenizer, info = load(args.checkpoint, dev)
    name = args.name or f"{args.checkpoint.parent.name}-{args.checkpoint.stem}"
    items, summary = score_prompts(model, tokenizer, dev)
    result = {
        "name": name,
        "checkpoint": str(args.checkpoint),
        "info": info,
        "samples": SAMPLES,
        "prompts": summary,
        "lossPerByte": loss_per_byte(model, tokenizer, dev),
        "replies": items,
    }
    if args.judge:
        result["judge"] = judge(items)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print_summary(result)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
