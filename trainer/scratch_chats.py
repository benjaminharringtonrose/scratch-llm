"""Scratch's own conversations: who it is, remembering what the user said, jokes, and saying when it
does not know. They come from scratch_data.json and synthetic/*.jsonl, which were written in
lowercase for the old tokenizer, and are recased here.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
Turns = list[tuple[str, str]]

# Toddler-level noun facts and formula stories; the pretraining data covers both far better.
SKIP_FILES = {"facts.jsonl", "stories.jsonl"}
SENTENCE_START = re.compile(r"(^|[.!?]\s+|\n)([a-z])")
PRONOUN = re.compile(r"\bi(?=\b|')")
NAMED = re.compile(r"\b(?:my name is|named|call me)\s+([a-z]+)\b|\b(?:i am|i'm)\s+([a-z]+)(?=[,.!])")
NOT_NAMES = {
    "a", "an", "the", "not", "so", "very", "sorry", "happy", "sad", "here", "fine", "good", "glad", "just",
    "scratch", "called", "going", "tired", "excited", "back", "ready", "done", "sure", "always", "still",
    "small", "learning", "trying", "really", "feeling", "proud", "bored", "hungry", "okay", "ok", "on", "in",
    "doing", "well", "great", "busy", "home", "here", "sick", "cold", "hot", "late", "lost", "scared",
}


def recase(text: str, names: set[str]) -> str:
    text = PRONOUN.sub("I", text)
    for name in names | {"scratch"}:
        text = re.sub(rf"\b{name}\b", name.capitalize(), text)
    return SENTENCE_START.sub(lambda match: match.group(1) + match.group(2).upper(), text)


def recase_turns(turns: Turns) -> Turns:
    names = set()
    for user, bot in turns:
        for match in NAMED.finditer(user.lower() + " " + bot.lower()):
            name = match.group(1) or match.group(2)
            if name not in NOT_NAMES:
                names.add(name)
    return [(recase(user, names), recase(bot, names)) for user, bot in turns]


def _hand_written() -> list[Turns]:
    data = json.loads((ROOT / "scratch_data.json").read_text(encoding="utf-8"))
    rows: list[Turns] = []
    for group in data["identity"]:
        rows += [[(question, answer)] for question in group["questions"] for answer in group["answers"]]
    jokes = data["jokes"] + data["knockKnock"]
    rows += [[(prompt, joke)] for prompt in data["jokePrompts"] for joke in jokes[:8]]
    rows += [[(prompt, f"{riddle} {answer}")] for prompt in data["riddlePrompts"] for riddle, answer in data["riddles"]]
    return rows


def scratch_conversations(seed: int = 0) -> list[Turns]:
    rows = _hand_written()
    for path in sorted((ROOT / "synthetic").glob("*.jsonl")):
        if path.name in SKIP_FILES:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append([(user, bot) for user, bot in json.loads(line)["turns"]])
    rows = [recase_turns(turns) for turns in rows]
    random.Random(seed).shuffle(rows)
    return rows


if __name__ == "__main__":
    for turns in scratch_conversations()[:12]:
        print(turns)
