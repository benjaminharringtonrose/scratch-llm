"""Open multi-turn chat data, for conversation skills the generated sets don't teach: small talk, vague
or annoyed follow-ups ("what?", "that's not what I asked"), and changes of subject.

    oasst      OpenAssistant oasst2: assistant replies written by people. English trees, best-ranked
               reply at every step, so one conversation per tree.
    wildchat   WildChat-1M: real people talking to ChatGPT. English, non-toxic, not redacted, user
               messages of at most 400 characters (longer ones are mostly writing tasks), short enough
               to fit a row, no message over 0.1 on any OpenAI moderation category, and without the
               prompt templates that make up much of it. data.py keeps
               one conversation per opening (first 60 characters) in each file.

`python open_chats.py --show N {oasst,wildchat} FILE` prints N conversations from a local file.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections.abc import Iterator
from typing import Any

MAX_USER_CHARS = 1500
MAX_WILDCHAT_USER_CHARS = 400  # WildChat's long requests are mostly writing tasks; short ones are conversation
MAX_REPLY_CHARS = 2500
MAX_MODERATION_SCORE = 0.1  # WildChat: drop a conversation if any message scores above this in any category
MAX_CHARS = 6000  # about 1,500 tokens: the conversation fits a 2,048-token row with room to pack
# Assistant boilerplate that a small on-device model should not copy, and requests that are templates
# pasted by the thousand (image-prompt generators, jailbreaks) rather than conversation.
BOILERPLATE = re.compile(
    r"as an AI(?: language)? model|as a language model|I(?:'m| am) an AI language model|my knowledge cutoff|"
    r"my training data (?:only )?goes up to|September 2021|OpenAI",
    re.IGNORECASE,
)
TEMPLATE_PROMPTS = re.compile(
    r"Midjourney|prompt generator|\bDAN\b|jailbreak|ignore (?:all |your )?(?:previous|prior) instructions|"
    r"from now on,? you|stay in character|developer mode|\[INSERT|/imagine prompt|"
    r"I want you to act as|pretend (?:to be|you are)|roleplay|role-play|fanfic|freedom planet|naruto",
    re.IGNORECASE,
)


def usable(turns: list[tuple[str, str]]) -> bool:
    total = 0
    for user, reply in turns:
        if not user or not reply or len(user) > MAX_USER_CHARS or len(reply) > MAX_REPLY_CHARS:
            return False
        if TEMPLATE_PROMPTS.search(user) or BOILERPLATE.search(reply):
            return False
        total += len(user) + len(reply)
    return total <= MAX_CHARS


def wildchat_turns(row: dict[str, Any]) -> list[tuple[str, str]] | None:
    if row["language"] != "English" or row["toxic"] or row["redacted"]:
        return None
    for scores in row.get("openai_moderation") or []:
        values = [v for v in ((scores or {}).get("category_scores") or {}).values() if v is not None]
        if not scores or scores.get("flagged") or not values or max(values) > MAX_MODERATION_SCORE:
            return None
    turns: list[tuple[str, str]] = []
    pending: str | None = None
    for message in row["conversation"]:
        role, content = message["role"], (message["content"] or "").strip()
        if role == "user" and pending is None:
            pending = content
        elif role == "assistant" and pending is not None:
            turns.append((pending, content))
            pending = None
        else:
            return None
    if not turns or any(len(user) > MAX_WILDCHAT_USER_CHARS for user, _ in turns):
        return None
    return turns if usable(turns) else None


def oasst_conversations(path: str) -> Iterator[list[tuple[str, str]]]:
    """One conversation per English tree: from the prompt, follow the best-ranked assistant reply, then
    the user follow-up with the most replies of its own, until the thread ends."""

    def ok(node: dict[str, Any]) -> bool:
        return node.get("lang") == "en" and not node.get("deleted") and node.get("review_result") is not False

    def best(children: list[dict[str, Any]], role: str) -> dict[str, Any] | None:
        options = [c for c in children if c["role"] == role and ok(c)]
        if not options:
            return None
        if role == "assistant":
            return min(options, key=lambda c: c["rank"] if c.get("rank") is not None else 99)
        return max(options, key=lambda c: len(c.get("replies") or []))

    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            tree = json.loads(line)
            prompt = tree["prompt"]
            if prompt["role"] != "prompter" or not ok(prompt):
                continue
            turns, user = [], prompt
            while user is not None:
                reply = best(user.get("replies") or [], "assistant")
                if reply is None:
                    break
                turns.append((user["text"].strip(), reply["text"].strip()))
                user = best(reply.get("replies") or [], "prompter")
            # The thread may run past the size limit: keep the longest opening that fits.
            while turns and not usable(turns):
                turns.pop()
            if turns:
                yield turns


if __name__ == "__main__":
    count, kind, path = int(sys.argv[2]), sys.argv[3], sys.argv[4]
    if kind == "oasst":
        conversations = oasst_conversations(path)
    else:
        import pyarrow.parquet as pq

        rows = pq.read_table(path, columns=["conversation", "language", "toxic", "redacted", "openai_moderation"]).to_pylist()
        conversations = (t for t in map(wildchat_turns, rows) if t)
    for _, turns in zip(range(count), conversations):
        print("=" * 60)
        for user, reply in turns:
            print(f"USER: {user[:300]}\nBOT:  {reply[:300]}\n")
