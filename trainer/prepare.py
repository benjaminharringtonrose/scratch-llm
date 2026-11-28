"""Pack TinyStories plus everyday dialogues into chat-formatted blocks.

Stories stay in the mix so the bot can still tell them. DailyDialog,
EmpatheticDialogues, PersonaChat, and BlendedSkillTalk teach short
back-and-forth conversation. A repeated identity set keeps the name Scratch.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset

from model import CONFIG
from text import BOS, BOT, EOS, PAD, SPECIALS, USER, encode_words, tokenize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VOCAB_SIZE = CONFIG["vocabSize"]
MAX_SEQ = CONFIG["maxSeq"]
DEFAULT_STORIES = 120_000
CHAT_WEIGHT = 4
TURN_WINDOW = 3
IDENTITY_REPEATS = 80
SPACE = re.compile(r"\s+")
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
IDENTITY = [
    [("hello", "hi. i am scratch."), ("how are you?", "i am doing well. how are you?")],
    [("hi", "hi. what is on your mind?")],
    [("hey", "hey. want to talk, or hear a story?")],
    [("what is your name?", "my name is scratch.")],
    [("who are you?", "i am scratch, a small language model on your phone.")],
    [("what are you?", "i am a tiny transformer. i can chat and tell short stories.")],
    [("what can you do?", "i can talk with you and tell short stories.")],
    [("how do you work?", "i read the words so far and predict the next one, using attention.")],
    [("tell me a joke", "why did the cat sit on the computer? it wanted to keep an eye on the mouse.")],
    [("thanks", "you are welcome.")],
    [("thank you", "you are welcome.")],
    [("goodbye", "bye. talk to you later.")],
    [("good morning", "good morning. how are you today?")],
    [("i am sad", "i am sorry. do you want to tell me what happened?")],
    [("i am happy", "that is wonderful. what made you happy?")],
    [("what should we talk about?", "we can talk about your day, or i can tell you a story.")],
]


def clean(text: str) -> str:
    text = text.replace("_comma_", ",").replace("_period_", ".").replace("_exclamation_", "!")
    text = text.replace("_question_", "?").replace("_apostrophe_", "'")
    return SPACE.sub(" ", text).strip()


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


def build_vocab(stories: list[str], dialogues: list[list[str]]) -> list[str]:
    counts: Counter[str] = Counter()
    for story in stories:
        counts.update(tokenize(story))
    for lines in dialogues:
        for line in lines:
            counts.update(tokenize(line) * CHAT_WEIGHT)
    for turns in IDENTITY:
        for user, bot in turns:
            counts.update(tokenize(user) * 2000)
            counts.update(tokenize(bot) * 2000)
    words = [word for word, _ in counts.most_common(VOCAB_SIZE - len(SPECIALS))]
    return SPECIALS + words


def fit_ids(ids: list[int], keep_tail: bool) -> list[int] | None:
    if ids.count(BOT) < 1 or len(ids) < 8:
        return None
    if len(ids) > MAX_SEQ:
        if keep_tail:
            ids = ids[-(MAX_SEQ - 1) :]
            ids[0] = BOS
        else:
            ids = ids[: MAX_SEQ - 1]
        if BOT not in ids:
            return None
        ids[-1] = EOS
    if len(ids) < MAX_SEQ:
        ids = ids + [PAD] * (MAX_SEQ - len(ids))
    return ids


def pack_turns(turns: list[tuple[str, str]], lookup: dict[str, int], keep_tail: bool) -> list[int] | None:
    ids = [BOS]
    for user, bot in turns:
        user_ids = encode_words(user, lookup)
        bot_ids = encode_words(bot, lookup)
        if not user_ids or not bot_ids:
            continue
        ids.extend([USER, *user_ids, BOT, *bot_ids, EOS])
    return fit_ids(ids, keep_tail)


def windows(turns: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    if len(turns) <= TURN_WINDOW:
        return [turns]
    return [turns[start : start + TURN_WINDOW] for start in range(0, len(turns), TURN_WINDOW)]


def pairs_from_lines(lines: list[str]) -> list[tuple[str, str]]:
    cleaned = [clean(line) for line in lines]
    cleaned = [line for line in cleaned if line]
    return [(cleaned[index], cleaned[index + 1]) for index in range(0, len(cleaned) - 1, 2)]


def complete_dialogs(dialogs: list[list[str]]) -> list[list[str]]:
    """DailyDialog is stored as every prefix of a conversation. Keep the full one."""
    kept: list[list[str]] = []
    for index, dialog in enumerate(dialogs):
        nxt = dialogs[index + 1] if index + 1 < len(dialogs) else None
        if nxt is not None and nxt[: len(dialog)] == dialog:
            continue
        if len(dialog) >= 2:
            kept.append(dialog)
    return kept


def load_daily() -> list[list[str]]:
    dataset = load_dataset("DeepPavlov/daily_dialog", split="train")
    dialogs = [[clean(line) for line in row["dialog"]] for row in dataset]
    return complete_dialogs(dialogs)


def load_empathetic() -> list[list[str]]:
    dataset = load_dataset("brianist/empathetic_dialogues", split="train")
    groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in dataset:
        groups[str(row["conv_id"])].append((int(row["utterance_idx"]), clean(str(row["utterance"]))))
    dialogs: list[list[str]] = []
    for items in groups.values():
        items.sort()
        lines = [line for _, line in items if line]
        if len(lines) >= 2:
            dialogs.append(lines)
    return dialogs


def load_persona() -> list[list[str]]:
    dataset = load_dataset("Cynaptics/persona-chat", split="train")
    dialogs: list[list[str]] = []
    for row in dataset:
        lines: list[str] = []
        for line in row["dialogue"]:
            text = str(line)
            if ":" in text[:16]:
                text = text.split(":", 1)[1]
            text = clean(text)
            if text:
                lines.append(text)
        if len(lines) >= 2:
            dialogs.append(lines)
    return dialogs


def load_blended() -> list[list[str]]:
    dataset = load_dataset("ParlAI/blended_skill_talk", split="train")
    dialogs: list[list[str]] = []
    for row in dataset:
        lines = [clean(str(line)) for line in row["previous_utterance"]]
        free = [clean(str(line)) for line in row["free_messages"]]
        guided = [clean(str(line)) for line in row["guided_messages"]]
        for index, user in enumerate(free):
            lines.append(user)
            if index < len(guided):
                lines.append(guided[index])
        lines = [line for line in lines if line]
        if len(lines) >= 2:
            dialogs.append(lines)
    return dialogs


def load_source(name: str, loader) -> list[list[str]]:
    try:
        dialogs = loader()
    except Exception as exc:
        print(f"skipping {name}: {exc}", flush=True)
        return []
    print(f"{name}: {len(dialogs)} dialogues", flush=True)
    return dialogs


def story_blocks(story: str, index: int, lookup: dict[str, int]) -> list[list[int]]:
    words = tokenize(story)
    packed: list[list[int]] = []
    split = split_prompt(words)
    if split:
        prompt, reply = split
        example = pack_turns([(" ".join(prompt), " ".join(reply))], lookup, keep_tail=False)
        if example:
            packed.append(example)
    if index % 4 == 0:
        full = pack_turns([("tell me a story", " ".join(words))], lookup, keep_tail=False)
        if full:
            packed.append(full)
    topic = topic_word(words)
    if topic and index % 5 == 0:
        themed = pack_turns([("tell me a story about a " + topic, " ".join(words))], lookup, keep_tail=False)
        if themed:
            packed.append(themed)
    return packed


def chat_blocks(dialogues: list[list[str]], lookup: dict[str, int]) -> list[list[int]]:
    packed: list[list[int]] = []
    for lines in dialogues:
        turns = pairs_from_lines(lines)
        for window in windows(turns):
            example = pack_turns(window, lookup, keep_tail=True)
            if example:
                packed.append(example)
    return packed


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    print("downloading TinyStories", flush=True)
    stories: list[str] = []
    for row in load_dataset("roneneldan/TinyStories", split="train"):
        text = story_text(row)
        if text:
            stories.append(text)
        if len(stories) >= DEFAULT_STORIES:
            break
    print(f"collected {len(stories)} stories", flush=True)

    dialogues: list[list[str]] = []
    for name, loader in (
        ("daily_dialog", load_daily),
        ("empathetic_dialogues", load_empathetic),
        ("persona_chat", load_persona),
        ("blended_skill_talk", load_blended),
    ):
        dialogues.extend(load_source(name, loader))
    identity = []
    for turns in IDENTITY:
        lines: list[str] = []
        for user, bot in turns:
            lines.extend([user, bot])
        identity.append(lines)
    dialogues.extend(identity * IDENTITY_REPEATS)
    if len(dialogues) < 1000:
        raise SystemExit(f"only {len(dialogues)} dialogues loaded")

    vocab = build_vocab(stories, dialogues)
    lookup = {token: index for index, token in enumerate(vocab)}
    story_rows = [block for index, story in enumerate(stories) for block in story_blocks(story, index, lookup)]
    chat_rows = chat_blocks(dialogues, lookup)
    if story_rows and chat_rows:
        copies = min(4, max(1, round(len(story_rows) / len(chat_rows))))
        chat_rows = chat_rows * copies
    else:
        copies = 1
    blocks = story_rows + chat_rows
    array = np.asarray(blocks, dtype=np.uint16)
    np.random.default_rng(0).shuffle(array)
    np.save(DATA / "blocks.npy", array)
    (DATA / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    meta = {
        "stories": len(stories),
        "dialogues": len(dialogues),
        "storyBlocks": len(story_rows),
        "chatBlocks": len(chat_rows),
        "chatCopies": copies,
        "blocks": int(array.shape[0]),
        "seq": MAX_SEQ,
        "vocab": len(vocab),
    }
    (DATA / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(meta, flush=True)


if __name__ == "__main__":
    main()
