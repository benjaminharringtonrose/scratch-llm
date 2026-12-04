"""TypeScript conversations for SFT, from the hand-written tasks in typescript/*.md.

    python ts_chats.py            check every task: its answer's code, run with its tests, must pass
    python ts_chats.py --show     also print each conversation

A task file holds tasks like this:

    === reverse-words
    ask: Write a TypeScript function that reverses the order of words in a sentence.
    ask: how do i reverse the words in a string in typescript
    --- answer
    Split on spaces, reverse the array, and join it back:

    ```typescript
    function reverseWords(sentence: string): string { ... }
    ```
    --- test
    assert.equal(reverseWords("one two"), "two one");

Each `ask` line is one way to ask (`ask: |` takes the indented lines after it, for a question that
includes code); every one becomes a conversation with the same answer. A
`--- follow-up` section, then its own `--- answer`, makes a second turn (its code joins the first
answer's code in the check). The check runs every ```typescript block of the answers, then the tests,
with Node (`assert` is node:assert), and type-checks the same program with `tsc --strict` (the repo's
TypeScript). A task with no tests only has to run without an error; one with `run: no` (a React
component, a program that needs a server) is only type-checked, and one with `check: no` (examples
spread over several files) is not checked at all.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "typescript"
TSC = ROOT.parent / "node_modules" / ".bin" / "tsc"
CODE = re.compile(r"```(typescript|ts|tsx)\n(.*?)```", re.DOTALL)
PRELUDE = 'import assert = require("node:assert");\n'
ESM_PRELUDE = 'import assert from "node:assert";\n'
ESM_IMPORT = re.compile(r"^import .* from ", re.MULTILINE)
TSC_FLAGS = ["--ignoreConfig", "--noEmit", "--strict", "--target", "es2023", "--lib", "es2023,dom", "--module", "nodenext",
             "--types", "node", "--skipLibCheck", "--jsx", "react-jsx"]


@dataclass
class Task:
    name: str
    source: str
    asks: list[str] = field(default_factory=list)
    turns: list[tuple[str, str]] = field(default_factory=list)  # follow-up turns after the first answer
    answer: str = ""
    test: str = ""
    run: bool = True
    check: bool = True

    def program(self) -> str:
        answers = [self.answer, *(answer for _, answer in self.turns)]
        code = "\n\n".join(block for answer in answers for _, block in CODE.findall(answer))
        prelude = "" if re.search(r"^import .*\bassert\b.* from \"node:assert", code, re.MULTILINE) else \
            ESM_PRELUDE if self.is_esm() else PRELUDE
        return prelude + code + "\n\n" + self.test + "\n"

    def is_esm(self) -> bool:
        """Code with `import ... from` runs as an ES module (.mts); the rest as CommonJS (.cts)."""
        answers = [self.answer, *(answer for _, answer in self.turns)]
        return any(ESM_IMPORT.search(block) for answer in answers for _, block in CODE.findall(answer))

    def extension(self) -> str:
        return "tsx" if self.uses_jsx() else "mts" if self.is_esm() else "cts"

    def uses_jsx(self) -> bool:
        answers = [self.answer, *(answer for _, answer in self.turns)]
        return any(language == "tsx" for answer in answers for language, _ in CODE.findall(answer))


def parse(path: Path) -> list[Task]:
    tasks: list[Task] = []
    section = ""
    lines: list[str] = []
    follow_up = ""
    block_ask: list[str] | None = None

    def close() -> None:
        nonlocal follow_up
        if not tasks or not section:
            return
        text = "\n".join(lines).strip()
        task = tasks[-1]
        if section == "answer" and follow_up:
            task.turns.append((follow_up, text))
            follow_up = ""
        elif section == "answer":
            task.answer = text
        elif section == "follow-up":
            follow_up = text
        elif section == "test":
            task.test = text

    for line in path.read_text().splitlines():
        if block_ask is not None:
            if line.startswith("  ") or line == "":
                block_ask.append(line[2:])
                continue
            tasks[-1].asks.append("\n".join(block_ask).strip())
            block_ask = None
        if line.startswith("=== "):
            close()
            tasks.append(Task(line[4:].strip(), path.name))
            section, lines = "", []
        elif line.startswith("--- "):
            close()
            section, lines = line[4:].strip(), []
        elif not section and line.strip() == "ask: |":
            block_ask = []
        elif not section and line.startswith("ask: "):
            tasks[-1].asks.append(line[5:].strip())
        elif not section and line.strip() == "run: no":
            tasks[-1].run = False
        elif not section and line.strip() == "check: no":
            tasks[-1].run = tasks[-1].check = False
        elif section:
            lines.append(line)
    close()
    for task in tasks:
        if not task.asks or not task.answer:
            raise SystemExit(f"{path.name}: task {task.name} needs at least one ask and an answer")
    return tasks


def load() -> list[Task]:
    tasks = [task for path in sorted(TASKS.glob("*.md")) for task in parse(path)]
    names = [task.name for task in tasks]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise SystemExit(f"duplicate task names: {', '.join(sorted(duplicates))}")
    return tasks


def check(task: Task, timeout: float = 20.0) -> str | None:
    """None when the task's code passes its tests, else Node's error."""
    if not task.run:
        return None
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"main.{task.extension()}"
        path.write_text(task.program())
        try:
            done = subprocess.run(["node", "--no-warnings", "--experimental-transform-types", str(path)],
                                  cwd=folder, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "timed out"
    if done.returncode == 0:
        return None
    return (done.stderr or done.stdout).strip()[-1500:]


def typecheck(tasks: list[Task]) -> dict[str, str]:
    """tsc errors per task name, for every task (each is its own module, so names don't clash)."""
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        files = {}
        for task in tasks:
            if not task.check:
                continue
            path = Path(folder) / f"{task.name}.{task.extension()}"
            path.write_text(task.program())
            files[path.name] = task.name
        done = subprocess.run([str(TSC), *TSC_FLAGS, *files], cwd=folder, capture_output=True, text=True)
    errors: dict[str, str] = {}
    for line in done.stdout.splitlines():
        file = line.split("(", 1)[0]
        if file in files:
            errors[files[file]] = errors.get(files[file], "") + line + "\n"
    if done.returncode and not errors:
        raise SystemExit(f"tsc failed: {done.stdout[-2000:]}{done.stderr[-2000:]}")
    return errors


def conversations(tasks: list[Task] | None = None) -> Iterator[list[tuple[str, str]]]:
    """One conversation per ask: [(user, bot), ...]."""
    for task in tasks if tasks is not None else load():
        for ask in task.asks:
            yield [(ask, task.answer), *task.turns]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true")
    parser.add_argument("names", nargs="*", help="check only these tasks")
    args = parser.parse_args()
    tasks = [task for task in load() if not args.names or task.name in args.names]
    with ThreadPoolExecutor(8) as pool:
        errors = list(pool.map(check, tasks))
    type_errors = typecheck(tasks)
    errors = [(error or "") + type_errors.get(task.name, "") for task, error in zip(tasks, errors)]
    failed = 0
    for task, error in zip(tasks, errors):
        if error:
            failed += 1
            print(f"FAIL {task.source} {task.name}\n{error}\n", file=sys.stderr)
    if args.show:
        for conversation in conversations(tasks):
            for user, bot in conversation:
                print(f"USER: {user}\nBOT: {bot}\n")
            print("-" * 60)
    count = sum(len(task.asks) for task in tasks)
    print(f"{len(tasks) - failed}/{len(tasks)} tasks pass, {count} conversations, "
          f"{sum(not task.run for task in tasks)} not run")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
