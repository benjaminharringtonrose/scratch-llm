"""Score a model on the knowledge questions and the multi-turn checks.

    python eval.py checkpoints/sft/final.pt              a checkpoint
    python eval.py ../assets/weights.bin                 what the app ships
    python eval.py checkpoints/sft/final.pt --out evals/sft.json --show

Answers are greedy, so two runs of the same model give the same score. A knowledge answer passes when
it contains one of the question's keywords as a whole word (a keyword ending in a letter also matches
longer words that start with it, so "butterfl" matches "butterfly"). Conversation cases generate the
bot's earlier replies too, so a case also tests that the model can read its own output.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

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
    limit = model.config["maxSeq"]
    ids = ids[-(limit - max_new) :]
    cache = model.new_cache(device)
    logits = model.step(torch.tensor([ids], device=device), cache, 0)
    out: list[int] = []
    for position in range(len(ids), min(len(ids) + max_new, limit)):
        token = int(logits.argmax())
        if token == EOS:
            break
        out.append(token)
        logits = model.step(torch.tensor([[token]], device=device), cache, position)
    return out


def matches(answer: str, keywords: list[str]) -> bool:
    for keyword in keywords:
        tail = r"\w*" if keyword[-1].isalpha() and len(keyword) > 4 else r"\b"
        if re.search(r"(?<!\w)" + re.escape(keyword) + tail, answer, re.IGNORECASE):
            return True
    return False


def run(model: Scratch, tokenizer: Tokenizer, device: str, max_new: int, show: bool) -> dict:
    knowledge = json.loads((EVALSET / "knowledge.json").read_text())["questions"]
    answers = []
    for question, keywords in knowledge:
        ids = [BOS, USER, *tokenizer.encode(question), BOT]
        answer = tokenizer.decode(reply(model, tokenizer, ids, device, max_new))
        answers.append({"question": question, "answer": answer, "pass": matches(answer, keywords)})
        if show:
            print(f"{'✓' if answers[-1]['pass'] else '✗'} {question} -> {answer!r}", flush=True)

    cases = json.loads((EVALSET / "conversation.json").read_text())["cases"]
    conversations = []
    for case in cases:
        ids = [BOS]
        transcript = []
        for turn in case["turns"]:
            ids += [USER, *tokenizer.encode(turn), BOT]
            out = reply(model, tokenizer, ids, device, max_new)
            ids += [*out, EOS]
            transcript.append([turn, tokenizer.decode(out)])
        passed = matches(transcript[-1][1], case["expect"])
        conversations.append({"name": case["name"], "transcript": transcript, "pass": passed})
        if show:
            print(f"{'✓' if passed else '✗'} {case['name']}: {transcript}", flush=True)

    return {
        "knowledge": sum(a["pass"] for a in answers) / len(answers),
        "conversation": sum(c["pass"] for c in conversations) / len(conversations),
        "answers": answers,
        "conversations": conversations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="checkpoint .pt, or assets/weights.bin")
    parser.add_argument("--out", type=Path, help="write the full results here")
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--show", action="store_true", help="print every answer")
    args = parser.parse_args()

    device = device_name()
    model, tokenizer, trained = load_source(argparse.Namespace(source=args.source, random=None))
    model.to(device).eval()
    started = time.time()
    results = run(model, tokenizer, device, args.max_new, args.show)
    print(
        f"{args.source}: knowledge {results['knowledge']:.0%} ({sum(a['pass'] for a in results['answers'])}/"
        f"{len(results['answers'])}), conversation {results['conversation']:.0%} "
        f"({sum(c['pass'] for c in results['conversations'])}/{len(results['conversations'])}) in {time.time() - started:.0f}s",
        flush=True,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"source": args.source, "trained": trained, **results}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
