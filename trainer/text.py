"""Byte-level BPE tokenizer shared with the app (src/llm/tokenizer.ts).

Case and newlines are kept. The pretokenizer pattern is stored in vocab.json, so the app always
splits text the same way the tokenizer was trained, and every input encodes without <unk>.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

PAD, BOS, EOS, USER, BOT, UNK = 0, 1, 2, 3, 4, 5
SPECIALS = ["<pad>", "<bos>", "<eos>", "<user>", "<bot>", "<unk>"]
# A bot reply in SFT data that starts with this is context only: the model reads it but is not trained
# to write it (a wrong answer the user then corrects, say). Stored with SEEN_BOT, which the encoder never
# emits for text, as its marker; sft.py shows the model BOT there and takes no loss on the reply.
CONTEXT_ONLY = "\x00context\x00"
SEEN_BOT = UNK
# Words (with one inner apostrophe), single digits, punctuation runs, and whitespace. A run of spaces
# before a word leaves its last space to the word. The app builds this with the `gu` flags.
PRETOKEN = r" ?\p{L}+(?:'\p{L}+)?| ?\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
QUOTES = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\r\n": "\n"}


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
    for old, new in QUOTES.items():
        text = text.replace(old, new)
    return text


def _hf_pipeline(model: Any, pretoken: str) -> Any:
    from tokenizers import Regex, Tokenizer as HFTokenizer, normalizers, pre_tokenizers

    hf = HFTokenizer(model)
    hf.normalizer = normalizers.Sequence([normalizers.Replace(old, new) for old, new in QUOTES.items()])
    hf.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pretoken), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    return hf


class Tokenizer:
    def __init__(self, pieces: list[str], merges: list[str], pretoken: str = PRETOKEN) -> None:
        from tokenizers import models

        self.pieces = pieces
        self.merges = merges
        self.pretoken = pretoken
        vocab = {piece: index for index, piece in enumerate(pieces[len(SPECIALS) :])}
        pairs = [tuple(merge.split(" ")) for merge in merges]
        self._hf = _hf_pipeline(models.BPE(vocab=vocab, merges=pairs), pretoken)

    def __len__(self) -> int:
        return len(self.pieces)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> Tokenizer:
        from tokenizers import models, pre_tokenizers, trainers
        import json

        hf = _hf_pipeline(models.BPE(), PRETOKEN)
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size - len(SPECIALS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            min_frequency=2,
            show_progress=False,
        )
        hf.train_from_iterator(texts, trainer)
        model = json.loads(hf.to_str())["model"]
        ordered = sorted(model["vocab"].items(), key=lambda item: item[1])
        merges = [merge if isinstance(merge, str) else " ".join(merge) for merge in model["merges"]]
        return cls(SPECIALS + [piece for piece, _ in ordered], merges)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Tokenizer:
        if payload.get("kind") != "bpe" or "pretoken" not in payload:
            raise ValueError("vocab is not a case-preserving byte-level BPE; rebuild it with data.py")
        return cls(list(payload["pieces"]), list(payload["merges"]), payload["pretoken"])

    def payload(self) -> dict[str, Any]:
        return {"kind": "bpe", "pretoken": self.pretoken, "pieces": self.pieces, "merges": self.merges}

    def encode(self, text: str) -> list[int]:
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        offset = len(SPECIALS)
        return [[index + offset for index in encoding.ids] for encoding in self._hf.encode_batch(texts)]

    def decode(self, ids: Iterable[int]) -> str:
        data = bytes(
            CHAR_TO_BYTE.get(char, 63) for index in ids if UNK < index < len(self.pieces) for char in self.pieces[index]
        )
        return data.decode("utf-8", errors="replace")


def encode_chat(tokenizer: Tokenizer, turns: list[tuple[str, str]]) -> list[int]:
    """bos, then user text, bot reply, eos for each turn. The app builds prompts the same way."""
    ids = [BOS]
    texts = [text for turn in turns for text in turn]
    encoded = tokenizer.encode_batch(texts)
    for index in range(0, len(encoded), 2):
        ids += [USER, *encoded[index], BOT, *encoded[index + 1], EOS]
    return ids


def batched(items: Iterable[Any], size: int) -> Iterator[list[Any]]:
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
