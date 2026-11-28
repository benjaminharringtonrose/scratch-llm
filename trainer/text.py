"""Word tokenizer shared with the app. Keep the rules in sync with src/llm/tokenizer.ts."""

from __future__ import annotations

import re

PAD, BOS, EOS, USER, BOT, UNK = 0, 1, 2, 3, 4, 5
SPECIALS = ["<pad>", "<bos>", "<eos>", "<user>", "<bot>", "<unk>"]
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\s]")


def tokenize(text: str) -> list[str]:
    normalized = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    return WORD.findall(normalized)


def encode_words(text: str, lookup: dict[str, int]) -> list[int]:
    return [lookup.get(token, UNK) for token in tokenize(text)]


def decode_tokens(ids: list[int], vocab: list[str]) -> str:
    parts: list[str] = []
    for token_id in ids:
        if token_id <= UNK or token_id >= len(vocab):
            continue
        piece = vocab[token_id]
        if not parts:
            parts.append(piece)
        elif piece[:1] in ",.!?;:'\"" or piece.startswith("'"):
            parts.append(piece)
        else:
            parts.append(" " + piece)
    return "".join(parts)
