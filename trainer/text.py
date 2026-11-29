"""Tokenizers shared with the app. Keep the rules in sync with src/llm/tokenizer.ts.

`bpe` is byte-level BPE, so every input encodes without <unk>. `word` is the
older word vocab, kept so a model trained with it can still be exported.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from typing import Any

PAD, BOS, EOS, USER, BOT, UNK = 0, 1, 2, 3, 4, 5
SPECIALS = ["<pad>", "<bos>", "<eos>", "<user>", "<bot>", "<unk>"]
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\s]")
# Must match PRETOKEN in src/llm/tokenizer.ts.
PRETOKEN = r" ?[a-z]+| ?[0-9]| ?[^\sa-z0-9]+|\s+"
SPACE = re.compile(r"\s+")
# Lead of a film article, for example "Jaws is a 1975 movie directed by...".
FILM_CREDIT = re.compile(r"\b(?:19|20)\d\d\b.{0,80}\b(?:movie|film)\b|\bdirected by\b", re.IGNORECASE)


def _byte_chars() -> list[str]:
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    chars: list[str] = []
    extra = 0
    for byte in range(256):
        if byte in printable:
            chars.append(chr(byte))
        else:
            chars.append(chr(256 + extra))
            extra += 1
    return chars


BYTE_TO_CHAR = _byte_chars()
CHAR_TO_BYTE = {char: byte for byte, char in enumerate(BYTE_TO_CHAR)}


def normalize(text: str) -> str:
    return SPACE.sub(" ", text.lower().replace("\u2019", "'").replace("\u2018", "'")).strip()


def tokenize(text: str) -> list[str]:
    """Word pieces for the legacy word vocab."""
    normalized = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    return WORD.findall(normalized)


def _hf_pipeline(model: Any) -> Any:
    from tokenizers import Regex, Tokenizer as HFTokenizer, normalizers, pre_tokenizers

    hf = HFTokenizer(model)
    hf.normalizer = normalizers.Sequence(
        [
            normalizers.Lowercase(),
            normalizers.Replace("\u2019", "'"),
            normalizers.Replace("\u2018", "'"),
            normalizers.Replace(Regex(r"\s+"), " "),
            normalizers.Strip(),
        ]
    )
    hf.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKEN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    return hf


class Tokenizer:
    def __init__(self, pieces: list[str], merges: list[str] | None = None) -> None:
        self.pieces = pieces
        self.merges = merges
        self.lookup = {piece: index for index, piece in enumerate(pieces)}
        self._hf = None
        if merges is not None:
            from tokenizers import models

            vocab = {piece: index for index, piece in enumerate(pieces[len(SPECIALS) :])}
            pairs = [tuple(merge.split(" ")) for merge in merges]
            self._hf = _hf_pipeline(models.BPE(vocab=vocab, merges=pairs))

    @property
    def kind(self) -> str:
        return "bpe" if self.merges is not None else "word"

    @classmethod
    def train_bpe(cls, texts: Iterable[str], vocab_size: int) -> Tokenizer:
        from tokenizers import models, pre_tokenizers, trainers

        hf = _hf_pipeline(models.BPE())
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size - len(SPECIALS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        hf.train_from_iterator(texts, trainer)
        model = json.loads(hf.to_str())["model"]
        ordered = sorted(model["vocab"].items(), key=lambda item: item[1])
        merges = [merge if isinstance(merge, str) else " ".join(merge) for merge in model["merges"]]
        return cls(SPECIALS + [piece for piece, _ in ordered], merges)

    @classmethod
    def from_payload(cls, payload: list[str] | dict[str, Any]) -> Tokenizer:
        if isinstance(payload, list):
            return cls(payload)
        return cls(list(payload["pieces"]), list(payload["merges"]))

    def payload(self) -> list[str] | dict[str, Any]:
        if self.merges is None:
            return self.pieces
        return {"kind": "bpe", "pieces": self.pieces, "merges": self.merges}

    def encode(self, text: str) -> list[int]:
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        if self._hf is None:
            return [[self.lookup.get(token, UNK) for token in tokenize(text)] for text in texts]
        offset = len(SPECIALS)
        return [[index + offset for index in encoding.ids] for encoding in self._hf.encode_batch(texts)]

    def decode(self, ids: Iterable[int]) -> str:
        kept = [index for index in ids if UNK < index < len(self.pieces)]
        if self.merges is not None:
            data = bytes(CHAR_TO_BYTE.get(char, 63) for index in kept for char in self.pieces[index])
            return data.decode("utf-8", errors="ignore")
        parts: list[str] = []
        for index in kept:
            piece = self.pieces[index]
            if not parts or piece[:1] in ",.!?;:'\"":
                parts.append(piece)
            else:
                parts.append(" " + piece)
        return "".join(parts)


def batched(items: Iterable[str], size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
