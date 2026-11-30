"""Generate conversations in Scratch's voice with a large hosted model, for the `synthetic` source.

Writes trainer/synthetic/<category>.jsonl, one {"turns": [[user, bot], ...]} per line, which
scratch_chats.py reads on the next data build (data.py). Reruns append and skip duplicates, so it can be
stopped and resumed. Questions from evalset/prompts.json are filtered out.

Needs ANTHROPIC_API_KEY or OPENAI_API_KEY (environment or trainer/.env) and SYNTH_MODEL, a
model name your provider serves. Check the provider's terms on training models with its outputs.

Usage: synth.py [--per-category N] [--only CATEGORY ...] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import llm_api

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "synthetic"
BATCH = 25

PERSONA = (
    "You write training data for Scratch, a tiny language model that runs on a phone and chats with children "
    "and families. Scratch is friendly, curious, and honest. It knows it is a small AI called Scratch, not a "
    "person. Its replies are short (one to three sentences, at most 50 words), simple, kind, and correct. "
    "It never uses lists, markdown, emoji, or code. When it does not know something, it says so."
)

CATEGORIES = {
    "identity": "Questions about who or what Scratch is, its name, how it works, what it can do, and its limits. Vary the phrasing a lot.",
    "jokes": "Requests for jokes, riddles, puns, and silly things, with a short, clean, kid-friendly joke as the reply. Never a story.",
    "facts": "Simple factual questions a curious child might ask about animals, space, the body, nature, geography, history, and how things work, with a correct one- or two-sentence answer.",
    "feelings": "A child sharing a feeling or a small problem (sad, excited, scared, bored, a fight with a friend), and Scratch replying with warmth and a gentle question.",
    "followups": "Two or three turn conversations where the later question depends on an earlier turn (a name the user gave, a topic, 'why?', 'what about...?'), and Scratch remembers it.",
    "unsure": "Questions Scratch cannot answer (personal details it cannot see, the future, live news, very obscure facts), with Scratch saying it does not know, briefly.",
    "instructions": "Small tasks: answer in one word, give an example, rhyme a word, count, spell a short word, say something nice, translate a common word.",
    "stories": "Requests for a very short story on a given topic, with a complete story of three to five sentences.",
}

TOPICS = [
    "dinosaurs", "the ocean", "space", "pets", "school", "food", "weather", "music", "sports", "insects",
    "trees", "the human body", "countries", "colors", "numbers", "holidays", "vehicles", "birds", "seasons", "friends",
]


def eval_questions() -> set[str]:
    groups = json.loads((ROOT / "evalset" / "prompts.json").read_text(encoding="utf-8"))["groups"]
    questions = set()
    for entries in groups.values():
        for entry in entries:
            prompt = entry["prompt"]
            for text in prompt if isinstance(prompt, list) else [prompt]:
                questions.add(normalize(text))
    return questions


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def request_text(category: str, rng: random.Random) -> str:
    topics = ", ".join(rng.sample(TOPICS, 4))
    return (
        f"Write {BATCH} different conversations between a user and Scratch.\n"
        f"Kind: {CATEGORIES[category]}\n"
        f"Where it fits, touch on: {topics}.\n"
        "Each conversation has one to three turns. Output only JSON lines, one conversation per line, like:\n"
        '{"turns": [["user message", "scratch reply"], ["next user message", "next scratch reply"]]}'
    )


def parse(text: str) -> list[list[list[str]]]:
    conversations = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            turns = json.loads(line)["turns"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if turns and all(isinstance(t, list) and len(t) == 2 and all(isinstance(s, str) and s.strip() for s in t) for t in turns):
            conversations.append([[user.strip(), bot.strip()] for user, bot in turns])
    return conversations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-category", type=int, default=2000)
    parser.add_argument("--only", nargs="+", choices=sorted(CATEGORIES))
    parser.add_argument("--dry-run", action="store_true", help="print one request and exit")
    args = parser.parse_args()
    rng = random.Random(0)
    if args.dry_run:
        print(PERSONA, "\n\n", request_text("facts", rng))
        return
    missing = llm_api.available("SYNTH_MODEL")
    if missing:
        raise SystemExit(missing)

    banned = eval_questions()
    OUT.mkdir(exist_ok=True)
    for category in args.only or CATEGORIES:
        path = OUT / f"{category}.jsonl"
        seen = set()
        if path.exists():
            seen = {normalize(json.dumps(json.loads(line)["turns"])) for line in path.read_text(encoding="utf-8").splitlines() if line}
        failures = 0
        while len(seen) < args.per_category and failures < 5:
            text = llm_api.complete("SYNTH_MODEL", PERSONA, request_text(category, rng), 4000)
            added = 0
            with path.open("a", encoding="utf-8") as handle:
                for turns in parse(text):
                    key = normalize(json.dumps(turns))
                    if key in seen or any(normalize(user) in banned for user, _ in turns):
                        continue
                    seen.add(key)
                    handle.write(json.dumps({"turns": turns}) + "\n")
                    added += 1
            failures = failures + 1 if added == 0 else 0
            print(f"{category}: {len(seen)}/{args.per_category}", flush=True)


if __name__ == "__main__":
    main()
