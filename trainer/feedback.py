"""Turns the playground's exported training log into TypeScript chat tasks for SFT.

    python feedback.py scratch-training.jsonl          writes typescript/feedback.md and feedback-prompts.txt
    python ts_chats.py                                 then checks every task, these included

The app's playground keeps code from Scratch that failed its check, and the working version when one
turned up (Settings > Save failed code for training > Export). Each kind of record becomes:

- retry-fix: the user's question, answered by the retry whose code ran (the model's own good answer).
- playground-fix: a fix request ("This TypeScript code threw an error: ... Can you fix it?") answered
  with the user's working version, which teaches the "Ask Scratch to fix it" flow.
- chat-failure: only the question, appended to typescript/feedback-prompts.txt, for the next round of
  self-distillation (sample many answers, keep the ones that pass).

ts_chats.py runs every answer's code with Node and type-checks it, so a record that only ran in the
playground's browser sandbox, and not under Node and tsc --strict, shows up there as a failing task to
fix or delete. Records are deduplicated by content; running this again with a newer export adds only
new ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

TASKS = Path(__file__).resolve().parent / "typescript"
FEEDBACK = TASKS / "feedback.md"
PROMPTS = TASKS / "feedback-prompts.txt"

FAILURE_WORDS = {"typeError": "has a type error", "timeout": "doesn't finish", "error": "throws an error"}
LANGUAGE_NAMES = {"typescript": "TypeScript", "javascript": "JavaScript"}


def safe(text: str) -> bool:
    """Task files use lines starting with '=== ' and '--- ' as separators."""
    return not any(line.startswith(("=== ", "--- ")) for line in text.splitlines())


def block_ask(text: str) -> str:
    return "ask: |\n" + "\n".join(f"  {line}" if line else "" for line in text.splitlines())


def name_for(kind: str, record: dict) -> str:
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:10]
    return f"feedback-{kind}-{digest}"


def task_for(record: dict) -> tuple[str, str] | None:
    """(name, task text) for a record that makes a conversation, else None."""
    kind = record.get("kind")
    language = record.get("language", "typescript")
    if kind == "retry-fix" and record.get("prompt") and record.get("fixedReply"):
        ask, answer = record["prompt"], record["fixedReply"]
    elif kind == "playground-fix" and record.get("fixedCode"):
        problem = record.get("problem") or ""
        ask = (
            f"This {LANGUAGE_NAMES.get(language, language)} code {FAILURE_WORDS.get(record.get('status', 'error'), 'throws an error')}:\n\n"
            f"```{language}\n{record['code'].rstrip()}\n```\n\n{problem}\n\nCan you fix it?"
        ).replace("\n\n\n", "\n\n")
        answer = f"Here's a version that runs:\n\n```{language}\n{record['fixedCode'].rstrip()}\n```"
    else:
        return None
    if language != "typescript":
        answer = answer.replace("```javascript", "```typescript").replace("```js\n", "```typescript\n")
    if not (safe(ask) and safe(answer)):
        return None
    name = name_for(kind, record)
    asks = block_ask(ask) if "\n" in ask else f"ask: {ask.strip()}"
    return name, f"=== {name}\n{asks}\n--- answer\n{answer.strip()}\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path, help="the JSON Lines file the playground's Export shared")
    args = parser.parse_args()

    records = [json.loads(line) for line in args.export.read_text().splitlines() if line.strip()]
    existing = FEEDBACK.read_text() if FEEDBACK.exists() else ""
    added = []
    for record in records:
        made = task_for(record)
        if made and f"=== {made[0]}\n" not in existing and made not in added:
            added.append(made)
    if added:
        FEEDBACK.write_text(existing + ("\n" if existing else "") + "\n".join(text for _, text in added))

    prompts = PROMPTS.read_text().splitlines() if PROMPTS.exists() else []
    new_prompts = []
    for record in records:
        prompt = (record.get("prompt") or "").strip()
        if record.get("kind") == "chat-failure" and prompt and "\n" not in prompt and prompt not in prompts and prompt not in new_prompts:
            new_prompts.append(prompt)
    if new_prompts:
        PROMPTS.write_text("\n".join(prompts + new_prompts) + "\n")

    print(f"{len(records)} records: {len(added)} new tasks in {FEEDBACK.name}, {len(new_prompts)} new prompts in {PROMPTS.name}")
    if added:
        print("Next: python ts_chats.py (checks them with Node and tsc), then rebuild the SFT data.")


if __name__ == "__main__":
    main()
