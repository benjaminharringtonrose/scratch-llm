"""Score whether a reply answers, asks one question, and stays out of a story.

The eval chats in evalset/conversation.json are never used to train or to pick a checkpoint.
evalset/conversation_probe.json is the checkpoint score for the trained question frames.
evalset/memory.json is the web-app failure chats and stays out of the synthetic data.
evalset/body.json asks whether Scratch claims a body or a day out. Those lines stay out too.
evalset/definitions.json holds definition questions. Four nouns stay out of training.

Usage:
    trainer/.venv/bin/python trainer/conversation_score.py CHECKPOINT
    trainer/.venv/bin/python trainer/conversation_score.py CHECKPOINT --probe
    trainer/.venv/bin/python trainer/conversation_score.py CHECKPOINT --body
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from eval import device, generate, load
from text import BOS, BOT, EOS, PAD, UNK, USER, Tokenizer

ROOT = Path(__file__).resolve().parent
EVALSET = ROOT / "evalset"
RESULTS = ROOT / "evals"


def has_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def question_sentence(text: str) -> str:
    if "?" not in text:
        return text
    head = text[: text.find("?") + 1]
    cut = max(head.rfind("."), head.rfind("!"))
    return head[cut + 1 :]


def checks(reply: str, turn: dict) -> list[bool]:
    text = reply.lower().strip()
    words = turn.get("answer") or []
    forbid = turn.get("forbid") or []
    if words or forbid:
        if words and turn.get("all"):
            ok = all(has_word(text, word) for word in words)
        elif words:
            ok = any(has_word(text, word) for word in words)
        else:
            ok = True
        ok = ok and not any(has_word(text, word) for word in forbid)
        result = [ok]
    else:
        result = []
    if turn.get("ask"):
        asked = "?" in text
        wanted = turn.get("question") or []
        if wanted:
            sentence = question_sentence(text)
            asked = asked and all(has_word(sentence, word) for word in wanted)
        result.append(asked)
    result.append(not text.startswith("once upon a time"))
    return result


def fail_rate(rows: list[list[bool]]) -> float:
    flat = [item for row in rows for item in row]
    if not flat:
        return 1.0
    return 1.0 - sum(flat) / len(flat)


def rates(rows: list[list[bool]], turns: list[dict]) -> dict[str, float]:
    answer = [row[0] for row, turn in zip(rows, turns) if turn.get("answer")]
    ask = [row[1] for row, turn in zip(rows, turns) if turn.get("ask")]
    plain = [row[-1] for row in rows]
    def mean(values: list[bool]) -> float:
        return sum(values) / len(values) if values else 1.0
    return {"answer": mean(answer), "ask": mean(ask), "plain": mean(plain), "fail": fail_rate(rows)}


def load_chats(probe: bool = False, memory: bool = False, body: bool = False, definitions: bool = False) -> list[dict]:
    if sum((probe, memory, body, definitions)) > 1:
        raise ValueError("pick one of probe, memory, body, or definitions")
    if definitions:
        name = "definitions.json"
    elif body:
        name = "body.json"
    elif memory:
        name = "memory.json"
    elif probe:
        name = "conversation_probe.json"
    else:
        name = "conversation.json"
    return json.loads((EVALSET / name).read_text(encoding="utf-8"))["chats"]


def scripted_prompts(chats: list[dict]) -> tuple[list[list[str]], list[dict]]:
    prompts: list[list[str]] = []
    turns: list[dict] = []
    for chat in chats:
        history: list[str] = []
        for turn in chat["turns"]:
            prompts.append([*history, turn["user"]])
            turns.append(turn)
            history.extend([turn["user"], turn["bot"]])
    return prompts, turns


def reference_rows(chats: list[dict]) -> list[list[bool]]:
    return [checks(turn["bot"], turn) for chat in chats for turn in chat["turns"]]


@torch.no_grad()
def greedy(model, tokenizer: Tokenizer, turns: list[str], dev: torch.device) -> str:
    ids = [BOS]
    for index, text in enumerate(turns):
        if index % 2 == 0:
            ids.extend([USER, *tokenizer.encode(text)])
        else:
            ids.extend([BOT, *tokenizer.encode(text), EOS])
    ids.append(BOT)
    start = len(ids)
    for _ in range(40):
        window = ids[-model.config["maxSeq"] :]
        window[0] = BOS
        logits = model(torch.tensor([window], dtype=torch.long, device=dev))[0, -1].float()
        logits[[PAD, BOS, USER, UNK]] = -1e9
        nxt = int(torch.argmax(logits).item())
        if nxt == EOS:
            break
        ids.append(nxt)
    return tokenizer.decode(ids[start:]).strip()


def grade_greedy(model, tokenizer: Tokenizer, chats: list[dict], dev: torch.device) -> tuple[float, list[str], dict[str, float]]:
    lines: list[str] = []
    rows: list[list[bool]] = []
    turns: list[dict] = []
    model.eval()
    for chat in chats:
        history: list[tuple[str, str]] = []
        for turn in chat["turns"]:
            spoken = [text for pair in history for text in pair]
            reply = greedy(model, tokenizer, [*spoken, turn["user"]], dev)
            rows.append(checks(reply, turn))
            turns.append(turn)
            mark = "ok" if all(rows[-1]) else "miss"
            lines.append(f"{mark} {turn['user']} -> {reply}")
            history.append((turn["user"], turn["bot"]))
    model.train()
    return fail_rate(rows), lines, rates(rows, turns)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--body", action="store_true")
    parser.add_argument("--definitions", action="store_true")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--name", default="")
    args = parser.parse_args()
    if sum((args.probe, args.memory, args.body, args.definitions)) > 1:
        raise SystemExit("pick one of --probe, --memory, --body, or --definitions")
    chats = load_chats(args.probe, args.memory, args.body, args.definitions)
    reference = rates(reference_rows(chats), [turn for chat in chats for turn in chat["turns"]])
    if reference["fail"] != 0:
        raise SystemExit(f"scripted replies fail their own checks: {reference}")
    dev = device()
    model, tokenizer, info = load(args.checkpoint, dev)
    if args.greedy:
        summary_fail, lines, summary = grade_greedy(model, tokenizer, chats, dev)
        summary = {**summary, "fail": summary_fail}
    else:
        prompts, turns = scripted_prompts(chats)
        replies = generate(model, tokenizer, prompts, dev)
        rows = [checks(reply, turn) for reply, turn in zip(replies, turns)]
        summary = rates(rows, turns)
        lines = [f"{'ok' if all(row) else 'miss'} {turn['user']} -> {reply}" for row, turn, reply in zip(rows, turns, replies)]
    name = args.name or ("definitions" if args.definitions else "body" if args.body else "memory" if args.memory else "probe" if args.probe else "conversation")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(
        json.dumps({"checkpoint": str(args.checkpoint), "info": info, "summary": summary, "lines": lines}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    kind = "definitions" if args.definitions else "body" if args.body else "memory" if args.memory else "probe" if args.probe else "eval"
    mode = "greedy" if args.greedy else "sampled"
    print(f"{kind} {mode} fail {summary['fail']:.3f}  answer {summary['answer']:.3f}  ask {summary['ask']:.3f}  plain {summary['plain']:.3f}")
    for line in lines:
        print(f"  {line}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
