"""Score a model on knowledge questions, multi-turn checks, arithmetic, and Python tasks.

    python eval.py checkpoints/sft/final.pt              a checkpoint
    python eval.py ../assets/weights.bin                 what the app ships
    python eval.py checkpoints/sft/final.pt --out evals/sft.json --show

Answers are greedy, so two runs of the same model give the same score. A knowledge answer passes when
it contains one of the question's keywords as a whole word (a keyword ending in a letter also matches
longer words that start with it, so "butterfl" matches "butterfly"). Conversation cases generate the
bot's earlier replies too, so a case also tests that the model can read its own output. A math answer
passes when its last number is the expected one. A code answer passes when its first ```python block,
run in a separate isolated Python process with a time limit, passes the task's asserts.

TypeScript uses MultiPL-E's HumanEval and MBPP translations (evalset/typescript.json), run by Node 24 or
later, which runs .ts files directly. `ts_complete` scores a pretrained model: it continues the function
from its signature and doc comment, as code. `typescript` scores a chat model: the task is asked as a
question, and the first code block in the reply is run with the tests.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

import calculator
from export import load_source
from model import Scratch
from text import BOS, BOT, EOS, USER, Tokenizer

EVALSET = Path(__file__).resolve().parent / "evalset"


def device_name() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def reply(model: Scratch, tokenizer: Tokenizer, ids: list[int], device: str, max_new: int) -> list[int]:
    """Greedy reply. A calculator call (<<156 + 289>>) gets its result inserted, as in the app."""
    limit = model.config["maxSeq"]
    ids = ids[-(limit - max_new) :]
    cache = model.new_cache(device)
    logits = model.step(torch.tensor([ids], device=device), cache, 0)
    out: list[int] = []
    position = len(ids)
    while len(out) < max_new:
        token = int(logits.argmax())
        if token == EOS:
            break
        out.append(token)
        feed = [token]
        if tokenizer.decode([token]).endswith(calculator.CLOSE):
            inserted = calculator.call_result(tokenizer.decode(out))
            if inserted is not None:
                feed += tokenizer.encode(inserted)
                out += feed[1:]
        if position + len(feed) > limit:
            break
        logits = model.step(torch.tensor([feed], device=device), cache, position)
        position += len(feed)
    return out


def matches(answer: str, keywords: list[str]) -> bool:
    for keyword in keywords:
        tail = r"\w*" if keyword[-1].isalpha() and len(keyword) > 4 else r"\b"
        if re.search(r"(?<!\w)" + re.escape(keyword) + tail, answer, re.IGNORECASE):
            return True
    return False


NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
TS_BLOCK = re.compile(r"```(?:typescript|ts|javascript|js)?[ \t]*\n(.*?)(?:```|$)", re.DOTALL)
SECTIONS = ("knowledge", "conversation", "dialogue", "math", "code", "typescript", "ts_complete")
DEFAULT_SECTIONS = ("knowledge", "conversation", "dialogue", "math", "code", "typescript")
# section -> (results key, label)
RESULT_KEYS = {"knowledge": "answers", "conversation": "conversations", "dialogue": "dialogues", "math": "math_answers",
               "code": "code_answers", "typescript": "ts_answers", "ts_complete": "ts_completions"}
LONG_ANSWER = 320  # math working and code need more room than a short answer


def last_number(answer: str) -> float | None:
    found = NUMBER.findall(answer)
    return float(found[-1].replace(",", "")) if found else None


def runs_tests(answer: str, tests: list[str], timeout: float = 5.0) -> bool:
    """Run the answer's first Python block and then the asserts, in a fresh isolated interpreter."""
    match = CODE_BLOCK.search(answer)
    code = match.group(1) if match else answer
    program = code + "\n\n" + "\n".join(tests) + "\n"
    with tempfile.TemporaryDirectory() as folder:
        try:
            done = subprocess.run([sys.executable, "-I", "-c", program], cwd=folder, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0


def runs_typescript(program: str, timeout: float = 10.0) -> bool:
    """Run a TypeScript program (code and tests) with Node, which strips the types; .cts so require works."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "main.cts"
        path.write_text(program)
        try:
            done = subprocess.run(["node", "--no-warnings", "--experimental-transform-types", str(path)], cwd=folder,
                                  capture_output=True, timeout=timeout, env={"PATH": os.environ.get("PATH", "")})
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0


def complete(model: Scratch, tokenizer: Tokenizer, device: str, prompt: str, stops: list[str], max_new: int) -> str:
    """Greedy continuation of plain text (no chat markers), cut at the first stop string."""
    ids = [BOS, *tokenizer.encode(prompt)]
    limit = min(model.config["maxSeq"], len(ids) + max_new)
    cache = model.new_cache(device)
    with torch.no_grad():
        logits = model.step(torch.tensor([ids], device=device), cache, 0)
        out: list[int] = []
        for position in range(len(ids), limit):
            token = int(logits.argmax())
            if token in (EOS, BOS, USER, BOT):
                break
            out.append(token)
            if len(out) % 8 == 0 and any(stop in tokenizer.decode(out) for stop in stops):
                break
            logits = model.step(torch.tensor([[token]], device=device), cache, position)
    text = tokenizer.decode(out)
    cut = min([text.find(stop) for stop in stops if stop in text], default=len(text))
    return text[:cut]


def run_ts_complete(model: Scratch, tokenizer: Tokenizer, device: str, show: bool) -> list[dict]:
    evalset = json.loads((EVALSET / "typescript.json").read_text())
    results = []
    for task in evalset["tasks"]:
        body = complete(model, tokenizer, device, task["prompt"], evalset["stop"], 384)
        passed = runs_typescript(task["prompt"] + body + "\n\n" + task["tests"])
        results.append({"question": task["name"], "answer": body, "pass": passed})
        if show:
            print(f"{'✓' if passed else '✗'} {task['name']} -> {body!r}", flush=True)
    return results


def ts_question(prompt: str) -> str:
    return "Write this TypeScript function:\n\n```typescript\n" + prompt.rstrip() + "\n```"


def run_typescript(model: Scratch, tokenizer: Tokenizer, device: str, show: bool) -> list[dict]:
    results = []
    for task in json.loads((EVALSET / "typescript.json").read_text())["tasks"]:
        answer = ask(model, tokenizer, device, ts_question(task["prompt"]), 512)
        match = TS_BLOCK.search(answer)
        passed = match is not None and runs_typescript(match.group(1) + "\n\n" + task["tests"])
        results.append({"question": task["name"], "answer": answer, "pass": passed})
        if show:
            print(f"{'✓' if passed else '✗'} {task['name']} -> {answer!r}", flush=True)
    return results


def ask(model: Scratch, tokenizer: Tokenizer, device: str, question: str, max_new: int) -> str:
    ids = [BOS, USER, *tokenizer.encode(question), BOT]
    return tokenizer.decode(reply(model, tokenizer, ids, device, max_new))


def run_math(model: Scratch, tokenizer: Tokenizer, device: str, show: bool) -> list[dict]:
    results = []
    for case in json.loads((EVALSET / "math.json").read_text())["questions"]:
        answer = ask(model, tokenizer, device, case["question"], LONG_ANSWER)
        results.append({"question": case["question"], "answer": answer, "pass": last_number(answer) == case["answer"]})
        if show:
            print(f"{'✓' if results[-1]['pass'] else '✗'} {case['question']} -> {answer!r}", flush=True)
    return results


def run_code(model: Scratch, tokenizer: Tokenizer, device: str, show: bool) -> list[dict]:
    results = []
    for task in json.loads((EVALSET / "code.json").read_text())["tasks"]:
        answer = ask(model, tokenizer, device, task["prompt"], LONG_ANSWER)
        results.append({"question": task["prompt"], "answer": answer, "pass": runs_tests(answer, task["tests"])})
        if show:
            print(f"{'✓' if results[-1]['pass'] else '✗'} {task['prompt']} -> {answer!r}", flush=True)
    return results


def run(model: Scratch, tokenizer: Tokenizer, device: str, max_new: int, show: bool,
        sections: tuple[str, ...] = DEFAULT_SECTIONS) -> dict:
    scores: dict = {}
    if "ts_complete" in sections:
        scores["ts_completions"] = run_ts_complete(model, tokenizer, device, show)
    if "typescript" in sections:
        scores["ts_answers"] = run_typescript(model, tokenizer, device, show)
    if "math" in sections:
        scores["math_answers"] = run_math(model, tokenizer, device, show)
    if "code" in sections:
        scores["code_answers"] = run_code(model, tokenizer, device, show)
    if "knowledge" in sections:
        answers = []
        for question, keywords in json.loads((EVALSET / "knowledge.json").read_text())["questions"]:
            answer = ask(model, tokenizer, device, question, max_new)
            answers.append({"question": question, "answer": answer, "pass": matches(answer, keywords)})
            if show:
                print(f"{'✓' if answers[-1]['pass'] else '✗'} {question} -> {answer!r}", flush=True)
        scores["answers"] = answers

    if "conversation" in sections:
        conversations = []
        for case in json.loads((EVALSET / "conversation.json").read_text())["cases"]:
            ids = [BOS]
            transcript = []
            for turn in case["turns"]:
                ids += [USER, *tokenizer.encode(turn), BOT]
                out = reply(model, tokenizer, ids, device, max_new)
                ids += [*out, EOS]
                transcript.append([turn, tokenizer.decode(out)])
            last = transcript[-1][1]
            passed = matches(last, case["expect"]) and not matches(last, case.get("avoid", []))
            conversations.append({"name": case["name"], "transcript": transcript, "pass": passed})
            if show:
                print(f"{'✓' if passed else '✗'} {case['name']}: {transcript}", flush=True)
        scores["conversations"] = conversations
    if "dialogue" in sections:
        scores["dialogues"] = run_dialogue(model, tokenizer, device, show)
    return finish(scores)


def dialogue_passes(case: dict, last: str, previous: str | None) -> bool:
    """The checks evalset/dialogue.json describes, on the last reply."""
    if "expect" in case and not matches(last, case["expect"]):
        return False
    if any(not matches(last, group) for group in case.get("all", [])):
        return False
    if matches(last, case.get("avoid", [])):
        return False
    if "max_words" in case and len(re.findall(r"[\w'$.%-]+", last)) > case["max_words"]:
        return False
    if case.get("no_repeat") and previous is not None:
        similar = difflib.SequenceMatcher(None, previous.strip().lower(), last.strip().lower()).ratio()
        if similar > 0.8:
            return False
    return True


def run_dialogue(model: Scratch, tokenizer: Tokenizer, device: str, show: bool) -> list[dict]:
    """evalset/dialogue.json: corrections, holding ground, two-part questions, repetition, memory, format
    requests, and questions it can't know. A turn given as {"user", "bot"} has its bot reply fixed."""
    results = []
    for case in json.loads((EVALSET / "dialogue.json").read_text())["cases"]:
        ids = [BOS]
        transcript = []
        for turn in case["turns"]:
            user, fixed = (turn["user"], turn["bot"]) if isinstance(turn, dict) else (turn, None)
            ids += [USER, *tokenizer.encode(user), BOT]
            out = tokenizer.encode(fixed) if fixed is not None else reply(model, tokenizer, ids, device, LONG_ANSWER // 2)
            ids += [*out, EOS]
            transcript.append([user, tokenizer.decode(out)])
        previous = transcript[-2][1] if len(transcript) > 1 else None
        passed = dialogue_passes(case, transcript[-1][1], previous)
        results.append({"name": case["name"], "group": case["group"], "transcript": transcript, "pass": passed})
        if show:
            print(f"{'✓' if passed else '✗'} {case['name']}: {transcript[-1][1]!r}", flush=True)
    return results


def finish(scores: dict) -> dict:
    """Adds a fraction for each section that ran."""
    for name, key in RESULT_KEYS.items():
        if scores.get(key):
            scores[name] = sum(item["pass"] for item in scores[key]) / len(scores[key])
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="checkpoint .pt, or assets/weights.bin")
    parser.add_argument("--out", type=Path, help="write the full results here")
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--show", action="store_true", help="print every answer")
    parser.add_argument("--only", default=",".join(DEFAULT_SECTIONS), help="comma-separated sections: " + ", ".join(SECTIONS))
    args = parser.parse_args()
    sections = tuple(filter(None, args.only.split(",")))

    device = device_name()
    model, tokenizer, trained = load_source(argparse.Namespace(source=args.source, random=None))
    model.to(device).eval()
    started = time.time()
    results = run(model, tokenizer, device, args.max_new, args.show, sections)
    parts = []
    for name, key in RESULT_KEYS.items():
        if name in results:
            items = results[key]
            parts.append(f"{name} {results[name]:.0%} ({sum(i['pass'] for i in items)}/{len(items)})")
    print(f"{args.source}: {', '.join(parts)} in {time.time() - started:.0f}s", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"source": args.source, "trained": trained, **results}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
