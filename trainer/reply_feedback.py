"""Collects the replies flagged with the app's thumbs-down (Playground > Replies you flagged > Export).

    python reply_feedback.py scratch-feedback-2026-12-06.jsonl [more.jsonl ...]

Merges the exports into evals/feedback/flagged.jsonl (deduplicated by message, so re-exporting is safe),
prints how many were flagged per model and reason, and writes evals/feedback/review.md: each flagged
reply with the conversation before it, to turn into dialogue test cases (evalset/dialogue.json) and,
later, into requests for a better reply to train on.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "evals" / "feedback"
FLAGGED = OUT / "flagged.jsonl"
REVIEW = OUT / "review.md"
REASONS = {
    "wrong": "Wrong fact",
    "nonsense": "Made no sense",
    "forgot": "Forgot what I said",
    "repeated": "Repeated itself",
    "code": "Bad code",
    "other": "Other",
}


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    # Message ids restart in every chat, so a reply is its chat and its id together.
    entries = {(entry.get("chatId"), entry["messageId"]): entry for entry in load(FLAGGED)}
    added = 0
    for name in sys.argv[1:]:
        for entry in load(Path(name)):
            thread = entry.get("thread") or []
            if not thread or thread[-1].get("role") != "bot":
                continue
            key = (entry.get("chatId"), entry["messageId"])
            added += key not in entries
            entries[key] = entry  # a later export may carry a reason picked afterwards
    flagged = sorted(entries.values(), key=lambda entry: entry["at"])
    OUT.mkdir(parents=True, exist_ok=True)
    FLAGGED.write_text("".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in flagged), encoding="utf-8")

    counts = collections.Counter((entry["model"], REASONS.get(entry.get("reason"), "No reason")) for entry in flagged)
    print(f"{FLAGGED}: {len(flagged)} flagged replies ({added} new)")
    for (model, reason), count in sorted(counts.items()):
        print(f"  {model:12} {reason:20} {count}")

    lines = ["# Flagged replies", ""]
    for number, entry in enumerate(flagged, 1):
        reason = REASONS.get(entry.get("reason"), "no reason given")
        lines += [f"## {number}. {entry['model']}: {reason}", ""]
        for turn in entry["thread"][:-1]:
            speaker = "User" if turn["role"] == "user" else "Scratch"
            lines += [f"**{speaker}:** {turn['text']}", ""]
        lines += [f"**Scratch (flagged):** {entry['thread'][-1]['text']}", ""]
    REVIEW.write_text("\n".join(lines), encoding="utf-8")
    print(f"{REVIEW}: one section per flagged reply")


if __name__ == "__main__":
    main()
