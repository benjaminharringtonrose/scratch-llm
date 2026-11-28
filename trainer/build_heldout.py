"""Write trainer/evalset/heldout.json: fixed text for loss per byte in eval.py.

Everything comes from splits prepare.py never reads (TinyStories validation, the dialogue
test splits) or from Simple Wikipedia articles that prepare.py skips (`heldout_title`). The
file is committed and should not change, so evaluations stay comparable across data builds,
tokenizers, and model sizes. Rerunning this script rewrites it; only do that on purpose.
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

from prepare import (
    PARENS,
    SENTENCE,
    assistant_turns,
    clean,
    complete_dialogs,
    heldout_title,
    pairs,
    short_reply,
)

OUT = Path(__file__).resolve().parent / "evalset" / "heldout.json"
PER_GROUP = 200


def stories() -> list[list[list[str]]]:
    docs = []
    for row in load_dataset("roneneldan/TinyStories", split="validation"):
        text = clean(str(row["text"]))
        if 40 <= len(text.split()) <= 110:
            docs.append([["tell me a story", text]])
        if len(docs) >= PER_GROUP:
            break
    return docs


def chat() -> list[list[list[str]]]:
    docs = []
    daily = load_dataset("DeepPavlov/daily_dialog", split="test")
    for lines in complete_dialogs([[clean(line) for line in row["dialog"]] for row in daily]):
        turns = [list(turn) for turn in pairs(lines, 0)[:3] if short_reply(turn[1])]
        if turns:
            docs.append(turns)
        if len(docs) >= PER_GROUP // 2:
            break
    empathetic: dict[str, list[tuple[int, str]]] = {}
    for row in load_dataset("brianist/empathetic_dialogues", split="test"):
        empathetic.setdefault(str(row["conv_id"]), []).append((int(row["utterance_idx"]), clean(str(row["utterance"]))))
    for items in empathetic.values():
        lines = [line for _, line in sorted(items) if line]
        turns = [list(turn) for turn in pairs(lines, 0)[:3] if short_reply(turn[1])]
        if turns:
            docs.append(turns)
        if len(docs) >= PER_GROUP:
            break
    return docs


def assistant() -> list[list[list[str]]]:
    docs = []
    for name, split in (("HuggingFaceTB/everyday-conversations-llama3.1-2k", "test_sft"), ("HuggingFaceTB/smol-smoltalk", "test")):
        for row in load_dataset(name, split=split):
            turns = [list(turn) for turn in assistant_turns(row["messages"])[:3]]
            if turns:
                docs.append(turns)
            if len(docs) >= PER_GROUP * (1 if name.startswith("HuggingFaceTB/smol") else 0.5):
                break
    return docs


def wiki() -> list[list[list[str]]]:
    docs = []
    stream = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    for row in stream.take(250_000):
        title = str(row["title"])
        if len(docs) >= PER_GROUP or not heldout_title(title) or title.startswith("List of"):
            continue
        lead = clean(PARENS.sub("", str(row["text"]).split("\n", 1)[0]))
        reply = " ".join(SENTENCE.split(lead)[:2])
        if len(reply.split()) >= 6 and short_reply(reply):
            docs.append([[f"what is {title}?", reply]])
    return docs


def main() -> None:
    groups = {"stories": stories(), "chat": chat(), "assistant": assistant(), "wiki": wiki()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(groups, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print({name: len(docs) for name, docs in groups.items()}, f"-> {OUT}")


if __name__ == "__main__":
    main()
