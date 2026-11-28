"""Write BPE fixtures so scripts/match_tokenizer.ts can check the TypeScript tokenizer against Python."""

from __future__ import annotations

import json
from pathlib import Path

from text import Tokenizer

DATA = Path(__file__).resolve().parent / "data"
SAMPLES = [
    "hello",
    "Hello there! How are you today?",
    "i'm fine, thanks. what's your name?",
    "  lots   of\tspaces\nand lines  ",
    "Numbers: 3.14, 42, 2026 and 1,000,000!",
    "Curly \u2019quotes\u2019 and \u201cdouble\u201d quotes",
    "Caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u00fcber \u4f60\u597d \U0001f600 emoji",
    "<user> typed a special token <bot> <eos>",
    "once upon a time, there was a little cat named tom. he liked to play.",
    "e-mail me at a@b.c -- ok?? ...",
    "don't won't can't shouldn't",
]


def main() -> None:
    tokenizer_path = DATA / "tokenizer.json"
    if tokenizer_path.exists():
        tokenizer = Tokenizer.from_payload(json.loads(tokenizer_path.read_text(encoding="utf-8")))
    else:
        corpus = SAMPLES * 50 + ["the quick brown fox jumps over the lazy dog. " * 3] * 50
        tokenizer = Tokenizer.train_bpe(corpus, 600)
    if tokenizer.kind != "bpe":
        raise SystemExit("trainer/data/tokenizer.json is not a BPE tokenizer")
    ids = tokenizer.encode_batch(SAMPLES)
    fixture = {
        "vocab": tokenizer.payload(),
        "samples": [
            {"text": text, "ids": row, "decoded": tokenizer.decode(row)} for text, row in zip(SAMPLES, ids)
        ],
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "tokenizer_match.json").write_text(json.dumps(fixture), encoding="utf-8")
    print(DATA / "tokenizer_match.json")


if __name__ == "__main__":
    main()
