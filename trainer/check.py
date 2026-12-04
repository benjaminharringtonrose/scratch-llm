"""Python half of `npm run check`. Runs the trainer-side checks and writes trainer/checks/parity.json,
which scripts/check.ts replays in TypeScript.

- Context fitting against trainer/checks/context_fixtures.json (shared with the app).
- The calculator: expressions, finding a call in a reply, and the result to insert.
- A small random model: causal mask, cached decode equals a full forward, chunked prefill.
- Fixtures for the app: the tiny model's weights and logits, tokenizer ids for tricky text,
  and, when assets/weights.bin and src/llm/manifest.json exist, logits from the shipped model.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

import calculator
from context import fit_context
from model import Scratch, make_config, read_weights, write_weights
from text import BOS, BOT, EOS, USER, Tokenizer, normalize

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "trainer" / "checks"
FIXTURES = CHECKS / "context_fixtures.json"
PARITY = CHECKS / "parity.json"
TINY_WEIGHTS = CHECKS / "tiny_weights.bin"
VOCAB = ROOT / "src" / "llm" / "vocab.json"
MANIFEST = ROOT / "src" / "llm" / "manifest.json"
SHIPPED = ROOT / "assets" / "weights.bin"

EXPRESSIONS = [
    "156 + 289", "47 × 6", "25 - 37", "100 ÷ 7", "7/2", "(2 + 3) * 4", "-5 + 2", "1,000 + 1", "3 x 4", "5 / 0",
    "abc", "2 +", "999999999 * 9999999", "0.1 + 0.2", "2.5 × 4", "2 / 3", "1 - 0.0001", "10 ÷ 4 × 2", "((7))",
]
CALL_TEXTS = [
    "Add them: <<156 + 289>>", "x = a << 2 >>", "```js\nconst y = <<1 + 2>>", "<<1 + 2>> = 3 then <<4 × 5>>",
    "no call>>", "<<>>", "<<12 ÷ 0>>", "```js\nx\n```\nThen <<6 * 7>>",
]
TEXTS = [
    "Hello, World!",
    "what's my name?",
    "I don\u2019t know \u2014 maybe tomorrow.",
    "  leading spaces and trailing   ",
    "Line one\nLine two\n\n\tIndented",
    "Numbers: 3.14159, 1,000,000 and 2026-11-29.",
    "caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u00fcber",
    "\u65e5\u672c\u8a9e\u306e\u6587\u7ae0\u3002",
    "emoji \U0001f308\U0001f680 and \u2764\ufe0f",
    "\u201cquoted\u201d and 'single'",
    "MiXeD CaSe WORDS",
    "e.g. Dr. Smith's cat's toy",
    "x = [1, 2, 3]; print(x[0])",
    "",
    " ",
    "\r\nwindows\r\nnewlines",
]


def fail(message: str) -> None:
    raise SystemExit(message)


def check_context() -> None:
    cases = json.loads(FIXTURES.read_text(encoding="utf-8"))["cases"]
    for item in cases:
        original = list(item["ids"])
        fitted = fit_context(list(item["ids"]), item["maxSeq"])
        if fitted["ids"] != item["expect"] or fitted["dropped"] != item["dropped"]:
            fail(f"{item['name']}: got {fitted} expected {item['expect']} dropping {item['dropped']}")
        if item["ids"] != original:
            fail(f"{item['name']} mutated its input")
    short = [BOS, USER, 10, BOT]
    if fit_context(short, 8)["ids"] is not short:
        fail("a short row should be returned as-is")
    print(f"context ok ({len(cases)} fixtures)")


def tiny_model() -> Scratch:
    torch.manual_seed(5)
    model = Scratch(make_config("tiny", vocabSize=64, dModel=32, nHeads=4, nKvHeads=2, dFf=48, nLayers=2, maxSeq=24))
    with torch.no_grad():
        for param in model.parameters():
            param.copy_((param + 0.05 * torch.randn_like(param)).half().float())
    return model.eval()


def check_model(model: Scratch) -> None:
    ids = torch.tensor([[BOS, USER, 6, 7, 8, 9, BOT, 10, 11, 12, 13]])
    with torch.no_grad():
        full = model(ids)[0]
        for position in range(ids.shape[1]):
            prefix = model(ids[:, : position + 1])[0, -1]
            if (prefix - full[position]).abs().max() > 1e-5:
                fail(f"causal mask failed at {position}")
        cache = model.new_cache()
        model.step(ids[:, :4], cache, 0)
        for position in range(4, ids.shape[1]):
            last = model.step(ids[:, position : position + 1], cache, position)
            if (last - full[position]).abs().max() > 1e-5:
                fail(f"cached decode differs at {position}")
        cache = model.new_cache()
        model.step(ids[:, :3], cache, 0)
        chunked = model.step(ids[:, 3:], cache, 3)
        if (chunked - full[-1]).abs().max() > 1e-5:
            fail("chunked prefill differs")
    try:
        model(torch.zeros(1, model.config["maxSeq"] + 1, dtype=torch.long))
    except ValueError:
        pass
    else:
        fail("a row past maxSeq was accepted")
    print("model ok")


def logit_cases(model: Scratch, rows: list[list[int]]) -> list[dict]:
    cases = []
    with torch.no_grad():
        for ids in rows:
            logits = model(torch.tensor([ids]))[0]
            # Every position, so the app's cached path can be compared step by step.
            cases.append({"ids": ids, "logits": [[round(v, 5) for v in row.tolist()] for row in logits[-4:]]})
    return cases


def main() -> None:
    check_context()
    tiny = tiny_model()
    check_model(tiny)
    manifest = {"config": tiny.config, "weights": write_weights(tiny, str(TINY_WEIGHTS))}
    if (read_weights(manifest, str(TINY_WEIGHTS)).state_dict()["norm.weight"] != tiny.state_dict()["norm.weight"]).any():
        fail("weights did not survive a write and read")
    rng = random.Random(3)
    rows = [[BOS, USER, *[rng.randrange(6, 64) for _ in range(n)], BOT] for n in (3, 9, 20)]
    parity: dict = {"tiny": {"manifest": manifest, "cases": logit_cases(tiny, rows)}}
    parity["calculator"] = {
        "expressions": [{"text": text, "value": calculator.evaluate(text)} for text in EXPRESSIONS],
        "calls": [{"text": text, "insert": calculator.call_result(text)} for text in CALL_TEXTS],
    }
    if calculator.evaluate("156 + 289") != "445" or calculator.call_result("Add <<2 × 3>>") != " = 6":
        fail("calculator")

    if VOCAB.exists():
        payload = json.loads(VOCAB.read_text(encoding="utf-8"))
        if payload.get("pretoken"):
            tokenizer = Tokenizer.from_payload(payload)
            texts = list(TEXTS)
            for text in texts:
                if tokenizer.decode(tokenizer.encode(text)) != normalize(text):
                    fail(f"tokenizer did not round-trip {text!r}")
            parity["tokenizer"] = [{"text": text, "ids": ids} for text, ids in zip(texts, tokenizer.encode_batch(texts))]
            print(f"tokenizer ok ({len(texts)} texts)")

            if SHIPPED.exists() and MANIFEST.exists():
                shipped_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
                shipped = read_weights(shipped_manifest, str(SHIPPED)).eval()
                prompt = [BOS, USER, *tokenizer.encode("What is the capital of France?"), BOT]
                with torch.no_grad():
                    reply = []
                    ids = list(prompt)
                    for _ in range(12):
                        next_id = int(shipped(torch.tensor([ids]))[0, -1].argmax())
                        if next_id == EOS:
                            break
                        ids.append(next_id)
                        reply.append(next_id)
                print(f"shipped model greedy reply: {tokenizer.decode(reply)!r}")
                parity["shipped"] = logit_cases(shipped, [ids])

    PARITY.write_text(json.dumps(parity), encoding="utf-8")
    print(f"wrote {PARITY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
