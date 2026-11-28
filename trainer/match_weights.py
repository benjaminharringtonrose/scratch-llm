"""Write PyTorch logits for the shipped weights so scripts/match_weights.ts can check the web runtime.

Reads the committed assets/weights.bin, src/llm/story.json, and src/llm/vocab.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from model import read_binary
from text import BOS, BOT, EOS, USER, Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "trainer" / "data" / "weights_match.json"


def main() -> None:
    story = json.loads((ROOT / "src" / "llm" / "story.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_payload(json.loads((ROOT / "src" / "llm" / "vocab.json").read_text(encoding="utf-8")))
    model = read_binary(story, str(ROOT / "assets" / "weights.bin")).eval()
    cases = []
    turns = [
        [("hello", None)],
        [("what is your name?", "my name is scratch."), ("tell me a story about a cat", None)],
    ]
    for conversation in turns:
        ids = [BOS]
        for user, bot in conversation:
            ids += [USER, *tokenizer.encode(user)]
            ids += [BOT, *tokenizer.encode(bot), EOS] if bot else [BOT]
        with torch.no_grad():
            logits = model(torch.tensor([ids]))[0, -1]
        cases.append({"ids": ids, "logits": logits.tolist()})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
