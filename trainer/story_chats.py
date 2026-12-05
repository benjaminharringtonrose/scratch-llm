"""Story requests answered with a whole short story, for SFT (the `story_chat` source).

    python story_chats.py --show 5     print a few conversations

The chat data has few story requests, and the model answered "Tell me a short story about a fox"
with a single sentence. These come from TinyStoriesInstruct's validation file (21,000 children's
stories, written by another model, each with its summary, three words it must use, and features such
as dialogue or a twist). The pretraining `stories` source is TinyStories' train split, a different
set. Each story becomes one request phrased from what's known about it: its main character, its
summary, its words, or its features. Stories are 80 to 260 words, so a reply fits the app's limit.
"""

from __future__ import annotations

import argparse
import random
import re
from collections.abc import Iterator
from pathlib import Path

REPO = "roneneldan/TinyStoriesInstruct"
FILE = "TinyStories-Instruct-valid.txt"
FIELDS = re.compile(r"^(Features|Summary|Words|Random sentence|Story):\s*(.*)$")
MIN_WORDS, MAX_WORDS = 80, 260

FEATURE_PHRASES = {
    "Dialogue": "with some dialogue",
    "BadEnding": "with a sad ending",
    "MoralValue": "that teaches a lesson",
    "Twist": "with a twist at the end",
    "Foreshadowing": "with some foreshadowing",
    "Conflict": "with a problem the characters have to solve",
}

# A summary's first word, lowercased after "Tell me a story where"; a name keeps its capital.
LOWERCASE_STARTS = {"A", "An", "The", "Two", "Three", "Some", "In", "On", "One", "After", "When", "While", "During"}

# "Once upon a time, there was a little fox named Finn." -> "a little fox"
CHARACTER = re.compile(r"\bthere (?:was|lived|were) (an? (?:[a-z]+ ){0,3}?[a-z]+?)(?: named [A-Z][a-z]+)?(?: who\b|[.,!])")


def entries(text: str) -> Iterator[dict[str, str]]:
    for chunk in text.split("<|endoftext|>"):
        fields: dict[str, list[str]] = {}
        current = None
        for line in chunk.strip().splitlines():
            match = FIELDS.match(line)
            if match:
                current = match.group(1)
                fields[current] = [match.group(2)] if match.group(2) else []
            elif current:
                fields[current].append(line)
        entry = {key: "\n".join(lines).strip() for key, lines in fields.items()}
        if entry.get("Story"):
            yield entry


GENERIC = ["Tell me a story.", "Tell me a short story.", "Can you tell me a bedtime story?", "tell me a story", "Write a short story for a child."]


def request(entry: dict[str, str], rng: random.Random) -> str:
    """A way to ask for this story that the story actually answers (a tenth of them just ask for a story)."""
    if rng.random() < 0.1:
        return rng.choice(GENERIC)
    story, summary = entry["Story"], entry.get("Summary", "")
    character = CHARACTER.search(story)
    words = [w.strip() for w in entry.get("Words", "").split(",") if w.strip()]
    features = [FEATURE_PHRASES[f.strip()] for f in entry.get("Features", "").split(",") if f.strip() in FEATURE_PHRASES]
    options: list[str] = []
    if character:
        who = character.group(1)
        options += [
            f"Tell me a short story about {who}.",
            f"Can you write a story about {who}?",
            f"Write a children's story about {who}.",
            f"tell me a story about {who}",
        ]
    if summary:
        first, _, rest = summary.partition(" ")
        lowered = f"{first.lower()} {rest}" if first in LOWERCASE_STARTS else summary
        options += [f"Write a short story about this: {summary}", f"Tell me a story where {lowered.rstrip('.')}."]
    if len(words) == 3:
        options += [f"Write a short story that uses the words \"{words[0]}\", \"{words[1]}\" and \"{words[2]}\"."]
    if features:
        about = f" about {character.group(1)}" if character else ""
        options += [f"Write a short story{about} {features[0]}."]
    return rng.choice(options or GENERIC)


def story_conversations(path: Path, limit: int | None = None, seed: int = 0) -> Iterator[list[tuple[str, str]]]:
    rng = random.Random(seed)
    count = 0
    for entry in entries(path.read_text(encoding="utf-8")):
        story = re.sub(r"\n{2,}", "\n\n", entry["Story"]).strip()
        if not MIN_WORDS <= len(story.split()) <= MAX_WORDS or "Summary:" in story:
            continue
        yield [(request(entry, rng), story)]
        count += 1
        if limit is not None and count >= limit:
            return


def download(folder: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, FILE, repo_type="dataset", local_dir=folder))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", type=int, default=5)
    parser.add_argument("--file", type=Path, help="a local copy of the validation file")
    args = parser.parse_args()
    path = args.file or download(Path(__file__).resolve().parent / "data" / "downloads" / "story_chat")
    conversations = list(story_conversations(path))
    print(f"{len(conversations)} conversations")
    for turns in random.Random(1).sample(conversations, args.show):
        for ask, answer in turns:
            print(f"USER: {ask}\nBOT: {answer}\n")


if __name__ == "__main__":
    main()
