"""Build packed chat-format training rows from stories, dialogue, Q&A, and facts.

Sources, each kept as its own label so train.py can weight them without copying rows:
- stories: TinyStories that fit in one reply, prompted with "tell me a story".
- continue: long stories split at sentence boundaries, prompted with
  "continue this story: <previous sentences>".
- chat: human dialogue (DailyDialog, EmpatheticDialogues, PersonaChat,
  BlendedSkillTalk), from both speakers' side, in overlapping multi-turn windows.
- assistant: short assistant chats (everyday-conversations, smol-smoltalk, oasst1).
- qa: Dolly open, general, and closed question answering.
- wiki: the lead sentences of Simple English Wikipedia articles.
- identity: the fixed Scratch persona.

About 1% of documents (by source document, before windows are cut) go to the
validation split. Exact duplicate documents are dropped. Documents from every
source except identity are packed together into rows of maxSeq, each document
starting with bos, so few positions are padding.

Outputs in trainer/data/: train.npy and val.npy (uint16 rows), train_mix.npy and
val_mix.npy (per row, tokens from each source in SOURCES order), tokenizer.json, info.json.

Environment: STORIES (default 600000), WIKI (default 120000), SMOLTALK (rows to
scan, default 500000, which is all of it).
"""

from __future__ import annotations

import json
import os
import re
import zlib
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from datasets import load_dataset

from model import CONFIG
from text import BOS, BOT, EOS, PAD, USER, Tokenizer, tokenize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VOCAB_SIZE = CONFIG["vocabSize"]
MAX_SEQ = CONFIG["maxSeq"]
STORIES = int(os.environ.get("STORIES", 600_000))
WIKI = int(os.environ.get("WIKI", 120_000))
SMOLTALK = int(os.environ.get("SMOLTALK", 500_000))
SOURCES = ["stories", "continue", "chat", "assistant", "qa", "wiki", "identity"]
VAL_PERCENT = 1
STORY_PROMPT_ROOM = 16
CHUNK = 80
REPLY_WORDS = 70
TOKENIZER_SAMPLE = 200_000
SPACE = re.compile(r"\s+")
PARENS = re.compile(r"\s*\([^()]*\)")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
LOOSE_PUNCT = re.compile(r"\s+([,.!?;:])")
LOOSE_APOSTROPHE = re.compile(r"(\w) ' ?(s|t|m|re|ve|ll|d)\b")
MARKUP = ("```", "**", "##", "\n-", "\n*", "\n1.", "|", "http", "\\(", "$$")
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
    [("what can you do?", "i can talk with you, answer simple questions, and tell short stories.")],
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

Turn = tuple[str, str]
Doc = np.ndarray


def clean(text: str) -> str:
    text = text.replace("_comma_", ",").replace("_period_", ".").replace("_exclamation_", "!")
    text = text.replace("_question_", "?").replace("_apostrophe_", "'")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = LOOSE_PUNCT.sub(r"\1", text)
    text = LOOSE_APOSTROPHE.sub(r"\1'\2", text)
    return SPACE.sub(" ", text).strip()


def mostly_ascii(text: str) -> bool:
    return sum(ord(char) < 128 for char in text) >= 0.97 * len(text)


def is_val(source: str, key: str) -> bool:
    return source != "identity" and zlib.crc32(f"{source}:{key}".encode()) % 100 < VAL_PERCENT


def short_reply(text: str) -> bool:
    words = len(text.split())
    return 0 < words <= REPLY_WORDS and mostly_ascii(text) and not any(mark in text for mark in MARKUP)


def short_prompt(text: str, limit: int = REPLY_WORDS) -> bool:
    return 0 < len(text.split()) <= limit and mostly_ascii(text)


def topic_word(text: str) -> str | None:
    for word in tokenize(text)[:24]:
        if len(word) > 4 and word.isalpha() and word not in STOPWORDS:
            return word
    return None


def pairs(lines: list[str], offset: int) -> list[Turn]:
    lines = [line for line in lines if line]
    return [(lines[index], lines[index + 1]) for index in range(offset, len(lines) - 1, 2)]


# ---------------------------------------------------------------- loading


def load_stories() -> list[str]:
    print(f"loading {STORIES} TinyStories", flush=True)
    stories: list[str] = []
    for row in load_dataset("roneneldan/TinyStories", split="train"):
        text = clean(str(row.get("text") or ""))
        if text:
            stories.append(text)
        if len(stories) >= STORIES:
            break
    return stories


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
    return complete_dialogs([[clean(line) for line in row["dialog"]] for row in dataset])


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


def assistant_turns(messages: Iterable[dict]) -> list[Turn]:
    """User/assistant pairs, stopping at the first reply that is long or uses markup."""
    turns: list[Turn] = []
    pending: str | None = None
    for message in messages:
        role = message.get("role")
        text = str(message.get("content") or "")
        if role == "system":
            continue
        if role == "user":
            pending = clean(text)
        elif role == "assistant" and pending is not None:
            if not short_reply(text) or not short_prompt(pending):
                break
            turns.append((pending, clean(text)))
            pending = None
    return turns


def load_everyday() -> list[list[Turn]]:
    dataset = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
    return [turns for row in dataset if (turns := assistant_turns(row["messages"]))]


def load_smoltalk() -> list[list[Turn]]:
    # Streams are read to the end with take(). Breaking out of one leaves threads that block exit.
    dataset = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True).take(SMOLTALK)
    conversations: list[list[Turn]] = []
    for row in dataset:
        if turns := assistant_turns(row["messages"]):
            conversations.append(turns)
    return conversations


def load_oasst() -> list[list[Turn]]:
    dataset = load_dataset("OpenAssistant/oasst1", split="train")
    prompts = {row["message_id"]: row["text"] for row in dataset if row["role"] == "prompter" and row["lang"] == "en"}
    conversations: list[list[Turn]] = []
    for row in dataset:
        if row["role"] != "assistant" or row["lang"] != "en" or row["rank"] != 0:
            continue
        prompt = prompts.get(row["parent_id"])
        if prompt and short_prompt(prompt) and short_reply(row["text"]):
            conversations.append([(clean(prompt), clean(row["text"]))])
    return conversations


def load_dolly() -> list[list[Turn]]:
    dataset = load_dataset("databricks/databricks-dolly-15k", split="train")
    conversations: list[list[Turn]] = []
    for row in dataset:
        if row["category"] not in ("open_qa", "general_qa", "closed_qa"):
            continue
        question = clean(row["instruction"])
        if row["category"] == "closed_qa":
            question = f"{clean(row['context'])} {question}"
        if short_prompt(question, 90) and short_reply(row["response"]):
            conversations.append([(question, clean(row["response"]))])
    return conversations


def load_wiki() -> list[list[Turn]]:
    dataset = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True).take(WIKI * 2)
    conversations: list[list[Turn]] = []
    for row in dataset:
        if len(conversations) >= WIKI:
            continue
        title = str(row["title"])
        if title.startswith("List of") or "disambiguation" in title.lower() or len(title) > 60:
            continue
        lead = str(row["text"]).split("\n", 1)[0]
        lead = clean(PARENS.sub("", lead))
        sentences = SENTENCE.split(lead)
        reply = " ".join(sentences[:2])
        if len(reply.split()) < 6 or not short_reply(reply):
            continue
        prompt = f"what is {title}?" if len(conversations) % 2 == 0 else f"tell me about {title}."
        conversations.append([(prompt, reply)])
    return conversations


def load_source(name: str, loader) -> list:
    try:
        items = loader()
    except Exception as exc:
        print(f"skipping {name}: {exc}", flush=True)
        return []
    print(f"{name}: {len(items)}", flush=True)
    return items


# ---------------------------------------------------------------- encoding


def encode_all(tokenizer: Tokenizer, texts: list[str]) -> list[np.ndarray]:
    encoded: list[np.ndarray] = []
    for start in range(0, len(texts), 20_000):
        rows = tokenizer.encode_batch(texts[start : start + 20_000])
        encoded.extend(np.asarray(row, dtype=np.uint16) for row in rows)
    return encoded


def doc_from_turns(turns: list[tuple[np.ndarray, np.ndarray]]) -> Doc:
    parts: list[np.ndarray] = [np.array([BOS], dtype=np.uint16)]
    for user, bot in turns:
        parts.extend([np.array([USER], dtype=np.uint16), user, np.array([BOT], dtype=np.uint16), bot])
        parts.append(np.array([EOS], dtype=np.uint16))
    return np.concatenate(parts)


def turn_length(user: np.ndarray, bot: np.ndarray) -> int:
    return len(user) + len(bot) + 3


def windows(turns: list[tuple[np.ndarray, np.ndarray]]) -> list[Doc]:
    """Consecutive turns filling up to maxSeq, overlapping the previous window by one turn."""
    docs: list[Doc] = []
    start = 0
    while start < len(turns):
        length = 1
        taken: list[tuple[np.ndarray, np.ndarray]] = []
        for user, bot in turns[start:]:
            size = turn_length(user, bot)
            if length + size > MAX_SEQ:
                break
            taken.append((user, bot))
            length += size
        if not taken:
            start += 1
            continue
        docs.append(doc_from_turns(taken))
        if start + len(taken) >= len(turns):
            break
        start += max(1, len(taken) - 1)
    return docs


def conversation_docs(
    tokenizer: Tokenizer, conversations: list[list[Turn]], keys: list[str]
) -> list[tuple[str, Doc]]:
    texts = [text for turns in conversations for turn in turns for text in turn]
    encoded = iter(encode_all(tokenizer, texts))
    docs: list[tuple[str, Doc]] = []
    for key, turns in zip(keys, conversations):
        ids = [(next(encoded), next(encoded)) for _ in turns]
        ids = [(user, bot) for user, bot in ids if len(user) and len(bot)]
        docs.extend((key, doc) for doc in windows(ids))
    return docs


def sentence_ends(tokenizer: Tokenizer) -> np.ndarray:
    ends = np.zeros(len(tokenizer.pieces), dtype=bool)
    for index in range(6, len(tokenizer.pieces)):
        piece = tokenizer.decode([index]).rstrip().rstrip("\"'")
        ends[index] = piece.endswith((".", "!", "?"))
    return ends


def split_sentences(ids: np.ndarray, ends: np.ndarray) -> list[np.ndarray]:
    cuts = np.flatnonzero(ends[ids]) + 1
    return [part for part in np.split(ids, cuts) if len(part)]


def story_docs(tokenizer: Tokenizer, stories: list[str]) -> tuple[list[tuple[str, Doc]], list[tuple[str, Doc]]]:
    ends = sentence_ends(tokenizer)
    budget = MAX_SEQ - STORY_PROMPT_ROOM
    prompts: dict[str, np.ndarray] = {}
    opening: list[tuple[str, Doc]] = []
    continued: list[tuple[str, Doc]] = []
    for start in range(0, len(stories), 20_000):
        batch = stories[start : start + 20_000]
        pending: list[tuple[str, str, str]] = []
        for offset, (story, ids) in enumerate(zip(batch, encode_all(tokenizer, batch))):
            index = start + offset
            topic = topic_word(story)
            prompt = f"tell me a story about a {topic}" if topic and index % 3 == 0 else "tell me a story"
            if prompt not in prompts:
                prompts[prompt] = np.asarray(tokenizer.encode(prompt), dtype=np.uint16)
            sentences = split_sentences(ids, ends)
            head: list[np.ndarray] = []
            used = 0
            for sentence in sentences:
                if used + len(sentence) > budget - len(prompts[prompt]):
                    break
                head.append(sentence)
                used += len(sentence)
            if not head:
                continue
            opening.append((str(index), doc_from_turns([(prompts[prompt], np.concatenate(head))])))
            rest = sentences[len(head) :]
            context = head
            while rest:
                chunk: list[np.ndarray] = []
                size = 0
                for sentence in rest:
                    if size + len(sentence) > CHUNK:
                        break
                    chunk.append(sentence)
                    size += len(sentence)
                if not chunk:
                    break
                tail: list[np.ndarray] = []
                tail_size = 0
                for sentence in reversed(context):
                    if tail_size + len(sentence) > CHUNK:
                        break
                    tail.insert(0, sentence)
                    tail_size += len(sentence)
                if tail:
                    previous = tokenizer.decode(np.concatenate(tail).tolist()).strip()
                    reply = tokenizer.decode(np.concatenate(chunk).tolist()).strip()
                    pending.append((str(index), f"continue this story: {previous}", reply))
                context = chunk
                rest = rest[len(chunk) :]
        encoded = encode_all(tokenizer, [text for _, user, bot in pending for text in (user, bot)])
        for number, (key, _, _) in enumerate(pending):
            user, bot = encoded[2 * number], encoded[2 * number + 1]
            if turn_length(user, bot) + 1 <= MAX_SEQ:
                continued.append((key, doc_from_turns([(user, bot)])))
        print(f"  stories {min(start + 20_000, len(stories))}/{len(stories)}", flush=True)
    return opening, continued


# ---------------------------------------------------------------- packing


def pack(docs: list[tuple[int, Doc]], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Best-fit decreasing. Returns rows and, per row, the token count from each source."""
    order = sorted(range(len(docs)), key=lambda index: -len(docs[index][1]))
    members: list[list[int]] = []
    by_room: list[list[int]] = [[] for _ in range(MAX_SEQ + 1)]
    for index in order:
        length = len(docs[index][1])
        row = -1
        for room in range(length, MAX_SEQ):
            if by_room[room]:
                row = by_room[room].pop()
                break
        if row < 0:
            row = len(members)
            members.append([])
            room = MAX_SEQ
        members[row].append(index)
        by_room[room - length].append(row)
    rows = np.full((len(members), MAX_SEQ), PAD, dtype=np.uint16)
    mix = np.zeros((len(members), len(SOURCES)), dtype=np.uint16)
    for row, packed in enumerate(rng.permutation(len(members))):
        used = 0
        for index in rng.permutation(members[packed]):
            label, doc = docs[index]
            rows[row, used : used + len(doc)] = doc
            mix[row, label] += len(doc)
            used += len(doc)
    return rows, mix


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    stories = load_stories()
    human: list[list[str]] = []
    for name, loader in (
        ("daily_dialog", load_daily),
        ("empathetic_dialogues", load_empathetic),
        ("persona_chat", load_persona),
        ("blended_skill_talk", load_blended),
    ):
        human.extend(load_source(name, loader))
    assistant: list[list[Turn]] = []
    for name, loader in (("everyday", load_everyday), ("smoltalk", load_smoltalk), ("oasst1", load_oasst)):
        assistant.extend(load_source(name, loader))
    qa = load_source("dolly", load_dolly)
    wiki = load_source("simple_wikipedia", load_wiki)
    if len(human) + len(assistant) < 1000:
        raise SystemExit("too few dialogues loaded")

    sample = stories[:TOKENIZER_SAMPLE]
    sample += [line for lines in human for line in lines]
    sample += [text for source in (assistant, qa, wiki) for turns in source for turn in turns for text in turn]
    sample += [text for turns in IDENTITY for turn in turns for text in turn] * 50
    print(f"training a {VOCAB_SIZE}-piece BPE tokenizer on {len(sample)} texts", flush=True)
    tokenizer = Tokenizer.train_bpe(sample, VOCAB_SIZE)
    del sample

    docs: dict[str, list[tuple[str, Doc]]] = {}
    docs["stories"], docs["continue"] = story_docs(tokenizer, stories)
    human_turns = [pairs(lines, offset) for lines in human for offset in (0, 1)]
    human_keys = [str(index) for index in range(len(human)) for _ in (0, 1)]
    docs["chat"] = conversation_docs(tokenizer, human_turns, human_keys)
    docs["assistant"] = conversation_docs(tokenizer, assistant, [str(i) for i in range(len(assistant))])
    docs["qa"] = conversation_docs(tokenizer, qa, [str(i) for i in range(len(qa))])
    docs["wiki"] = conversation_docs(tokenizer, wiki, [str(i) for i in range(len(wiki))])
    docs["identity"] = conversation_docs(tokenizer, IDENTITY, [str(i) for i in range(len(IDENTITY))])

    rng = np.random.default_rng(0)
    shared_train: list[tuple[int, Doc]] = []
    shared_val: list[tuple[int, Doc]] = []
    identity_train: list[tuple[int, Doc]] = []
    summary: dict[str, dict[str, int]] = {}
    for label, source in enumerate(SOURCES):
        val_docs: dict[bytes, Doc] = {}
        train_docs: dict[bytes, Doc] = {}
        group = "stories" if source == "continue" else source
        for key, doc in docs[source]:
            (val_docs if is_val(group, key) else train_docs).setdefault(doc.tobytes(), doc)
        for digest in val_docs.keys() & train_docs.keys():
            del train_docs[digest]
        # Identity rows are weighted far above the rest, so they are packed on their own.
        (identity_train if source == "identity" else shared_train).extend((label, doc) for doc in train_docs.values())
        shared_val.extend((label, doc) for doc in val_docs.values())
        total = len(docs[source])
        summary[source] = {
            "docs": total,
            "duplicates": total - len(train_docs) - len(val_docs),
            "trainDocs": len(train_docs),
            "valDocs": len(val_docs),
            "trainTokens": int(sum(len(doc) for doc in train_docs.values())),
        }
        print(f"{source}: {summary[source]}", flush=True)
    del docs

    print("packing", flush=True)
    shared_rows, shared_mix = pack(shared_train, rng)
    identity_rows, identity_mix = pack(identity_train, rng)
    train_array = np.concatenate([shared_rows, identity_rows])
    val_array, val_mix = pack(shared_val, rng)
    np.save(DATA / "train.npy", train_array)
    np.save(DATA / "train_mix.npy", np.concatenate([shared_mix, identity_mix]))
    np.save(DATA / "val.npy", val_array)
    np.save(DATA / "val_mix.npy", val_mix)
    (DATA / "tokenizer.json").write_text(json.dumps(tokenizer.payload()), encoding="utf-8")
    for stale in ("blocks.npy", "vocab.json", "meta.json"):
        (DATA / stale).unlink(missing_ok=True)
    meta = {
        "sources": SOURCES,
        "summary": summary,
        "trainRows": int(train_array.shape[0]),
        "valRows": int(val_array.shape[0]),
        "padFraction": round(float((train_array == PAD).mean()), 4),
        "seq": MAX_SEQ,
        "vocab": len(tokenizer.pieces),
        "tokenizer": tokenizer.kind,
    }
    (DATA / "info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
