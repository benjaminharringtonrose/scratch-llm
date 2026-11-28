"""Download TinyStories and pack chat-formatted training blocks."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset

from text import BOS, BOT, EOS, SPECIALS, USER, encode_words, tokenize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VOCAB_SIZE = 4096
MAX_SEQ = 128
DEFAULT_STORIES = 500_000
STOPWORDS = {
    "about",
    "after",
    "again",
    "could",
    "first",
    "from",
    "have",
    "little",
    "once",
    "said",
    "that",
    "their",
    "there",
    "they",
    "this",
    "upon",
    "were",
    "when",
    "with",
    "would",
    "your",
}


def story_text(row: dict) -> str:
    text = row.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    for value in row.values():
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def split_prompt(words: list[str]) -> tuple[list[str], list[str]] | None:
    if len(words) < 12:
        return None
    for index, word in enumerate(words[:40]):
        if word in ".!?" and index >= 3:
            rest = words[index + 1 :]
            if len(rest) >= 8:
                return words[: index + 1], rest
            break
    return None


def topic_word(words: list[str]) -> str | None:
    for word in words[:24]:
        if len(word) > 4 and word.isalpha() and word not in STOPWORDS:
            return word
    return None


def build_vocab(stories: list[str]) -> list[str]:
    counts: Counter[str] = Counter()
    for story in stories:
        counts.update(tokenize(story))
    words = [word for word, _ in counts.most_common(VOCAB_SIZE - len(SPECIALS))]
    return SPECIALS + words


def pack_example(prompt: list[str], reply: list[str], lookup: dict[str, int]) -> list[int] | None:
    ids = [BOS, USER, *encode_words(" ".join(prompt), lookup), BOT, *encode_words(" ".join(reply), lookup), EOS]
    if len(ids) < 8:
        return None
    if len(ids) > MAX_SEQ:
        ids = ids[: MAX_SEQ - 1] + [EOS]
    if len(ids) < MAX_SEQ:
        ids = ids + [0] * (MAX_SEQ - len(ids))
    return ids


def examples_for(story: str, index: int, lookup: dict[str, int]) -> list[list[int]]:
    words = tokenize(story)
    split = split_prompt(words)
    packed: list[list[int]] = []
    if split:
        prompt, reply = split
        example = pack_example(prompt, reply, lookup)
        if example:
            packed.append(example)
    full = pack_example(["tell", "me", "a", "story"], words, lookup)
    if full and index % 4 == 0:
        packed.append(full)
    topic = topic_word(words)
    if topic and index % 5 == 0:
        themed = pack_example(["tell", "me", "a", "story", "about", "a", topic], words, lookup)
        if themed:
            packed.append(themed)
    return packed


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    print("downloading TinyStories", flush=True)
    dataset = load_dataset("roneneldan/TinyStories", split="train")
    stories: list[str] = []
    for row in dataset:
        text = story_text(row)
        if text:
            stories.append(text)
        if len(stories) >= DEFAULT_STORIES:
            break
    print(f"collected {len(stories)} stories", flush=True)
    vocab = build_vocab(stories)
    lookup = {token: index for index, token in enumerate(vocab)}
    blocks: list[list[int]] = []
    for index, story in enumerate(stories):
        blocks.extend(examples_for(story, index, lookup))
    array = np.asarray(blocks, dtype=np.uint16)
    np.save(DATA / "blocks.npy", array)
    (DATA / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    meta = {"stories": len(stories), "blocks": int(array.shape[0]), "seq": MAX_SEQ, "vocab": len(vocab)}
    (DATA / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(meta, flush=True)


if __name__ == "__main__":
    main()
