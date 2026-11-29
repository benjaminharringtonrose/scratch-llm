"""Cheap multi-turn diagnosis on the shipped weights.

No GPU and no training. Loads assets/weights.bin (float16 storage, float32 math),
greedy-decodes synthetic fixtures, and writes trainer/evals/context-diagnosis.json.

Lengths above maxSeq are reported as unsupported. There is no KV cache; every
call recomputes the full row. Run from the repo root:

    trainer/.venv/bin/python trainer/diagnose_context.py
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from context import fit_context
from model import read_binary
from text import BOS, BOT, EOS, PAD, UNK, USER, Tokenizer

ROOT = Path(__file__).resolve().parents[1]
STORY = ROOT / "src" / "llm" / "story.json"
VOCAB = ROOT / "src" / "llm" / "vocab.json"
WEIGHTS = ROOT / "assets" / "weights.bin"
HELDOUT = Path(__file__).resolve().parent / "evalset" / "heldout.json"
OUT = Path(__file__).resolve().parent / "evals" / "context-diagnosis.json"

MAX_NEW = 24
BUCKET = 32
HELDOUT_CAP = 40
BANNED = [PAD, BOS, USER, UNK]
STOP = {EOS, PAD, BOS, USER}
CODE = "kq7m"
OTHER_CODE = "bxt4"
DISTRACTORS = [
    "the cat sat beside the river and watched the clouds.",
    "a red boat crossed the lake in the morning.",
    "the baker counted the loaves and closed the shop.",
    "wind moved the tall grass behind the school.",
    "a child drew a circle on the dusty path.",
    "the lamp stayed on until the street was quiet.",
]
COLORS = ("red", "blue", "green", "yellow", "purple", "orange", "pink", "black", "white", "brown", "teal")
UNSUPPORTED = [256, 512, 1024, 2048, 4096]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def legacy_fit(ids: list[int], max_seq: int) -> list[int]:
    if len(ids) <= max_seq:
        return ids
    tail = ids[-max_seq:]
    tail[0] = BOS
    if ids[-1] == BOT:
        tail[-1] = BOT
    return tail


def encode_chat(tokenizer: Tokenizer, turns: list[tuple[str, str | None]]) -> list[int]:
    """bos, user text, and bot text closed by eos. The row ends on the bot cue."""
    ids = [BOS]
    for user, bot in turns:
        ids += [USER, *tokenizer.encode(user)]
        if bot is not None:
            ids += [BOT, *tokenizer.encode(bot), EOS]
    ids.append(BOT)
    return ids


def contains(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def repeated_trigrams(text: str) -> float:
    words = text.split()
    grams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    if not grams:
        return 0.0
    return 1 - len(set(grams)) / len(grams)


def flags(text: str, expected: str | None) -> dict[str, bool | float]:
    lowered = text.lower()
    other_colors = [color for color in COLORS if color in lowered and color != expected]
    return {
        "exact": bool(expected) and contains(text, expected or ""),
        "story": lowered.startswith("once upon a time"),
        "role": lowered.startswith("user") or "<user>" in lowered,
        "repeats": repeated_trigrams(lowered),
        "contradiction": bool(expected) and expected not in lowered and bool(other_colors),
    }


@torch.inference_mode()
def generate(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    ids: list[int],
    *,
    greedy: bool,
    seed: int,
) -> dict:
    max_seq = model.config["maxSeq"]
    fitted = fit_context(ids, max_seq)
    row = list(fitted["ids"])
    generated: list[int] = []
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    stopped = "length"
    for _ in range(MAX_NEW):
        if len(row) > max_seq:
            row = list(fit_context(row, max_seq)["ids"])
        if len(row) > max_seq or row[0] != BOS:
            raise RuntimeError("context fit broke the row")
        logits = model(torch.tensor([row]))[0, -1].float()
        if not torch.isfinite(logits).all():
            stopped = "nonfinite"
            break
        scores = logits.numpy().astype(np.float64)
        scores[BANNED] = -np.inf
        if greedy or not np.isfinite(scores).any():
            nxt = int(np.argmax(scores))
        else:
            reply = generated
            for piece in set(reply):
                scores[piece] = scores[piece] / 1.2 if scores[piece] > 0 else scores[piece] * 1.2
            finite = np.flatnonzero(np.isfinite(scores))
            order = finite[np.argsort(-scores[finite], kind="stable")][:40]
            weights = np.exp((scores[order] - scores[order[0]]) / 0.7)
            shares = weights / weights.sum()
            kept = 0
            mass = 0.0
            while kept < len(order) and (kept == 0 or mass < 0.9):
                mass += float(shares[kept])
                kept += 1
            chosen = weights[:kept] / weights[:kept].sum()
            nxt = int(order[rng.choice(kept, p=chosen)])
        if nxt in STOP:
            stopped = "eos" if nxt == EOS else "banned"
            break
        row.append(nxt)
        generated.append(nxt)
        if len(generated) >= 8 and generated[-4:] == generated[-8:-4]:
            del generated[-4:]
            stopped = "repeat"
            break
    text = tokenizer.decode(generated).strip()
    return {
        "text": text,
        "tokens": len(generated),
        "promptTokens": len(fitted["ids"]),
        "dropped": int(fitted["dropped"]),
        "stopped": stopped,
        "seconds": time.perf_counter() - started,
    }


def filler_ids(tokenizer: Tokenizer, count: int, salt: int) -> list[int]:
    ids: list[int] = []
    n = 0
    while len(ids) < count:
        line = DISTRACTORS[(n + salt) % len(DISTRACTORS)]
        piece = tokenizer.encode(f"note {n + salt} {line}")
        room = count - len(ids)
        ids.extend(piece[:room])
        n += 1
        if n > count + 8:
            break
    return ids[:count]


def needle_prompt(tokenizer: Tokenizer, length: int, fraction: float, seed: int, code: str, present: bool) -> list[int]:
    question = tokenizer.encode("what is the inventory code?")
    needle = tokenizer.encode(f"the inventory code is {code}.") if present else []
    overhead = 3 + len(question) + len(needle)
    body = filler_ids(tokenizer, max(0, length - overhead), seed)
    at = int(round(fraction * len(body)))
    user = body[:at] + needle + body[at:] + question
    return [BOS, USER, *user, BOT]


def recall_turns(filler: int, answers: list[str] | None) -> list[tuple[str, str | None]]:
    turns: list[tuple[str, str | None]] = [("my favorite color is teal.", None if answers is None else answers[0])]
    for index in range(filler):
        bot = None if answers is None else answers[index + 1]
        turns.append((f"tell me something about number {index}.", bot))
    turns.append(("what is my favorite color?", None))
    return turns


def oracle_answers(filler: int) -> list[str]:
    return ["your favorite color is teal.", *[f"number {index} is just a number." for index in range(filler)]]


@torch.inference_mode()
def positional_loss(model: torch.nn.Module, tokenizer: Tokenizer) -> dict:
    heldout = json.loads(HELDOUT.read_text(encoding="utf-8"))
    max_seq = model.config["maxSeq"]
    buckets = max_seq // BUCKET + 1
    all_loss = np.zeros(buckets)
    all_count = np.zeros(buckets)
    bot_loss = np.zeros(buckets)
    bot_count = np.zeros(buckets)
    used = 0
    for docs in heldout.values():
        for turns in docs[:HELDOUT_CAP]:
            ids = encode_chat(tokenizer, [(user, bot) for user, bot in turns])
            # A finished transcript has no open bot cue. Drop the trailing bot that encode_chat adds.
            if ids[-1] == BOT:
                ids = ids[:-1]
            ids = list(fit_context(ids, max_seq)["ids"])
            if len(ids) < 2:
                continue
            logits = model(torch.tensor([ids]))[0, :-1].float()
            target = torch.tensor(ids[1:])
            losses = torch.nn.functional.cross_entropy(logits, target, reduction="none").cpu().numpy()
            in_bot = False
            for index, loss in enumerate(losses):
                if not np.isfinite(loss):
                    continue
                token = ids[index]
                nxt = ids[index + 1]
                if token == BOT:
                    in_bot = True
                elif token in (USER, BOS):
                    in_bot = False
                assistant = in_bot and nxt not in (USER, BOS, PAD)
                if nxt == EOS:
                    in_bot = False
                if nxt in (PAD, BOS):
                    continue
                bucket = min((index + 1) // BUCKET, buckets - 1)
                all_loss[bucket] += float(loss)
                all_count[bucket] += 1
                if assistant:
                    bot_loss[bucket] += float(loss)
                    bot_count[bucket] += 1
            used += 1
    def pack(loss: np.ndarray, count: np.ndarray) -> list[dict]:
        rows = []
        for index, (total, n) in enumerate(zip(loss, count)):
            if n == 0:
                continue
            mean = float(total / n)
            rows.append({
                "from": index * BUCKET,
                "to": index * BUCKET + BUCKET - 1,
                "count": int(n),
                "loss": mean,
                "perplexity": float(np.exp(min(mean, 20))),
            })
        return rows
    return {"documents": used, "capPerGroup": HELDOUT_CAP, "allTokens": pack(all_loss, all_count), "assistant": pack(bot_loss, bot_count)}


def main() -> None:
    started = time.perf_counter()
    story = json.loads(STORY.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_payload(json.loads(VOCAB.read_text(encoding="utf-8")))
    model = read_binary(story, str(WEIGHTS)).eval()
    max_seq = model.config["maxSeq"]
    if tokenizer.pieces and len(tokenizer.pieces) != model.config["vocabSize"]:
        raise SystemExit("tokenizer and story.json disagree on vocab size")

    def run(ids: list[int], greedy: bool = True, seed: int = 0) -> dict:
        return generate(model, tokenizer, ids, greedy=greedy, seed=seed)

    # Show the old tail cut dropping the user marker on a real long question.
    long_question = "please remember the following request and answer it. " + ("the river is wide. " * 40) + "what is two plus two?"
    long_ids = encode_chat(tokenizer, [(long_question, None)])
    legacy_ids = legacy_fit(long_ids, max_seq)
    fitted_ids = list(fit_context(long_ids, max_seq)["ids"])
    truncation = {
        "promptTokens": len(long_ids),
        "legacyStartsWithUser": len(legacy_ids) > 1 and legacy_ids[1] == USER,
        "fittedStartsWithUser": len(fitted_ids) > 1 and fitted_ids[1] == USER,
        "legacyHasUser": USER in legacy_ids,
        "fittedHasUser": USER in fitted_ids,
        "legacyHasBot": BOT in legacy_ids,
        "fittedHasBot": fitted_ids[-1] == BOT,
        "legacyReply": run(legacy_ids)["text"],
        "fittedReply": run(fitted_ids)["text"],
    }

    needles = []
    for length in (48, 96, 160):
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            for seed in (1, 2):
                ids = needle_prompt(tokenizer, length, fraction, seed, CODE, True)
                decoded = tokenizer.decode(ids)
                reply = run(ids)
                scored = flags(reply["text"], CODE)
                needles.append({
                    "length": length,
                    "fraction": fraction,
                    "seed": seed,
                    "needleSurvived": CODE in decoded,
                    "promptTokens": reply["promptTokens"],
                    "reply": reply["text"],
                    "stopped": reply["stopped"],
                    **scored,
                })
        absent = needle_prompt(tokenizer, length, 0.5, 3, CODE, False)
        absent_reply = run(absent)
        needles.append({
            "length": length,
            "fraction": None,
            "seed": 3,
            "control": "absent",
            "needleSurvived": False,
            "promptTokens": absent_reply["promptTokens"],
            "reply": absent_reply["text"],
            "exact": contains(absent_reply["text"], CODE),
        })
    short_ids = encode_chat(tokenizer, [(f"the inventory code is {CODE}. what is the inventory code?", None)])
    short_reply = run(short_ids)
    both = encode_chat(tokenizer, [(
        f"note a. the inventory code is {CODE}. " + "the cat sat beside the river. " * 12
        + f"the second inventory code is {OTHER_CODE}. what is the second inventory code?",
        None,
    )])
    both_reply = run(both)

    recalls = []
    for filler in (0, 2, 6):
        answers = oracle_answers(filler)
        oracle_ids = encode_chat(tokenizer, recall_turns(filler, answers))
        oracle = run(oracle_ids)
        # Generated history: each earlier bot reply is the model's own greedy reply.
        generated_turns: list[tuple[str, str | None]] = []
        history_replies = []
        prefix: list[tuple[str, str | None]] = []
        script = recall_turns(filler, None)
        for user, _bot in script[:-1]:
            prefix.append((user, None))
            earlier = run(encode_chat(tokenizer, prefix))
            history_replies.append(earlier["text"])
            prefix[-1] = (user, earlier["text"])
        prefix.append(script[-1])
        generated = run(encode_chat(tokenizer, prefix))
        single_text = " ".join(turn[0] for turn in script)
        single = run(encode_chat(tokenizer, [(single_text, None)]))
        sampled = run(oracle_ids, greedy=False, seed=7)
        recalls.append({
            "fillerTurns": filler,
            "oracle": {"reply": oracle["text"], "promptTokens": oracle["promptTokens"], **flags(oracle["text"], "teal")},
            "generatedHistory": {
                "reply": generated["text"],
                "promptTokens": generated["promptTokens"],
                "earlier": history_replies,
                **flags(generated["text"], "teal"),
            },
            "singleTurn": {"reply": single["text"], "promptTokens": single["promptTokens"], **flags(single["text"], "teal")},
            "sampled": {"reply": sampled["text"], **flags(sampled["text"], "teal")},
        })

    failing = None
    for filler in range(0, 8):
        ids = encode_chat(tokenizer, recall_turns(filler, oracle_answers(filler)))
        if len(ids) > max_seq:
            fitted = fit_context(ids, max_seq)
            reply = run(ids)
            failing = {
                "fillerTurns": filler,
                "promptTokens": len(ids),
                "fittedTokens": reply["promptTokens"],
                "dropped": int(fitted["dropped"]),
                "reply": reply["text"],
                **flags(reply["text"], "teal"),
            }
            if not flags(reply["text"], "teal")["exact"]:
                break
        else:
            reply = run(ids)
            if not contains(reply["text"], "teal"):
                failing = {
                    "fillerTurns": filler,
                    "promptTokens": reply["promptTokens"],
                    "dropped": reply["dropped"],
                    "reply": reply["text"],
                    **flags(reply["text"], "teal"),
                }
                break
    else:
        failing = {"fillerTurns": None, "note": "teal survived every oracle transcript that was tried"}

    # One causal check on the shipped weights, at a short length.
    probe = encode_chat(tokenizer, [("hello", None)])
    with torch.inference_mode():
        full = model(torch.tensor([probe]))[0]
        prefix = model(torch.tensor([probe[:-1]]))[0]
        causal_ok = bool((full[-2] - prefix[-1]).abs().max() < 1e-4)
        padded = probe + [PAD, PAD]
        pad_logits = model(torch.tensor([padded]))[0]
        pad_ok = bool((full[-1] - pad_logits[len(probe) - 1]).abs().max() < 1e-4)

    matrix: dict[str, dict[str, float]] = {}
    for length in (48, 96, 160):
        matrix[str(length)] = {}
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            cells = [item for item in needles if item.get("length") == length and item.get("fraction") == fraction and item.get("control") is None]
            hits = [item for item in cells if item.get("needleSurvived") and item.get("exact")]
            matrix[str(length)][str(fraction)] = len(hits) / len(cells) if cells else float("nan")

    loss = positional_loss(model, tokenizer)
    elapsed = time.perf_counter() - started
    present_needles = [item for item in needles if item.get("control") is None and item.get("needleSurvived")]
    result = {
        "commit": git_commit(),
        "checkpoint": "assets/weights.bin",
        "checkpointNote": "trainer/checkpoints is not in this checkout. The shipped float16 weights are the deployed model.",
        "story": story["config"],
        "paramCount": story.get("paramCount"),
        "tokenizer": "bpe",
        "vocabSize": len(tokenizer.pieces),
        "dtype": "float16 weights, float32 compute",
        "attention": "explicit causal mask, score -1e9 above the diagonal, no KV cache",
        "positions": "learned absolute table of maxSeq, indexed from the start of the current row",
        "decoding": {
            "diagnostic": "greedy, temperature 0, banned pad bos user unk, maxNew 24",
            "productionComparison": "temperature 0.7, topK 40, topP 0.9, repetition penalty 1.2, on the oracle recall prompts only",
        },
        "device": "cpu",
        "cuda": torch.cuda.is_available(),
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "elapsedSeconds": elapsed,
        "costUsd": 0,
        "unsupportedLengths": {str(length): "learned position table and the forward pass reject rows above maxSeq" for length in UNSUPPORTED},
        "causalProbe": causal_ok,
        "paddingProbe": pad_ok,
        "truncation": truncation,
        "needle": {
            "code": CODE,
            "exactMatch": sum(1 for item in present_needles if item["exact"]) / max(1, len(present_needles)),
            "samples": len(present_needles),
            "byLengthAndPosition": matrix,
            "shortControl": {"reply": short_reply["text"], **flags(short_reply["text"], CODE)},
            "absentControls": [item for item in needles if item.get("control") == "absent"],
            "twoNeedles": {"reply": both_reply["text"], "asked": OTHER_CODE, **flags(both_reply["text"], OTHER_CODE)},
            "rows": needles,
        },
        "recall": recalls,
        "firstMiss": failing,
        "positionalLoss": loss,
        "trainingAudit": {
            "dataPresent": (ROOT / "trainer" / "data" / "train.npy").exists(),
            "maxSeq": max_seq,
            "note": (
                "prepare.py packs every document into rows of maxSeq and cuts plain text to that length. "
                "Multi-turn chat windows overlap by one turn and also stop at maxSeq. "
                "Training positions restart at each bos inside a packed row. "
                "The deployed row is one conversation starting at position 0. "
                "A length histogram needs trainer/data, which is gitignored and not in this checkout."
            ),
        },
        "kvCache": "not implemented; full prefix is recomputed for every token. Cache parity is unsupported.",
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"needle exact {result['needle']['exactMatch']:.0%} over {result['needle']['samples']} prompts")
    print(f"causal {causal_ok} padding {pad_ok}")
    print(f"truncation legacy user {truncation['legacyHasUser']} fitted user {truncation['fittedHasUser']}")
    print(f"wrote {OUT} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
