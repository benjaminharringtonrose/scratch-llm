"""Write src/llm/timeline.json, the data behind the app's "Watch it learn" screen.

    python timeline.py medium sft

Each run is a directory under checkpoints/ with log.jsonl and run.json, in training order (pretraining,
then fine-tuning). Every evaluation in a log becomes a point: tokens seen so far, held-out loss, and
the greedy answers to train.py's probe questions. Logs written before the answers were stored in
log.jsonl fall back to the printed training log (--text RUN=PATH, for example the pod's logs/medium.log).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

from train import CHECKPOINTS, PROBES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "llm" / "timeline.json"
CURVE_POINTS = 200


def tokens_per_step(info: dict[str, Any]) -> int:
    if "tokensPerStep" in info:
        return int(info["tokensPerStep"])
    per_step = info["microBatch"] * info["seqLen"] * info.get("world", 1)
    return max(1, round(info["batchTokens"] / per_step)) * per_step


def printed_probes(path: Path) -> dict[int, list[list[str]]]:
    """Probe answers by step, from lines like `val step 250: ...` followed by `  question -> 'answer'`."""
    answers: dict[int, list[list[str]]] = {}
    step = None
    for line in path.read_text(errors="replace").splitlines():
        if match := re.match(r"val step (\d+):", line):
            step = int(match.group(1))
            answers[step] = []
        elif step is not None and line.startswith("  ") and " -> " in line:
            question, _, answer = line.strip().partition(" -> ")
            if question in PROBES:
                answers[step].append([question, ast.literal_eval(answer)])
    return answers


def held_out(val: dict[str, float]) -> float:
    """Mean validation loss, leaving out Scratch's own conversations, which are nearly memorized."""
    losses = [loss for source, loss in val.items() if source != "scratch"]
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="run names under checkpoints/, in training order")
    parser.add_argument("--text", action="append", default=[], help="RUN=PATH of a printed training log")
    args = parser.parse_args()
    texts = dict(item.split("=", 1) for item in args.text)

    phases, points, curve = [], [], []
    offset = 0
    for run in args.runs:
        folder = CHECKPOINTS / run
        info = json.loads((folder / "run.json").read_text())
        per_step = tokens_per_step(info)
        records = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines() if line.strip()]
        fallback = printed_probes(Path(texts[run])) if run in texts else {}
        kind = "finetune" if "init" in info else "pretrain"
        last_step = 0
        for record in records:
            step = record["step"]
            last_step = max(last_step, step)
            if "loss" in record:
                curve.append([offset + step * per_step, round(record["loss"], 4)])
            if "val" in record:
                probes = record.get("probes") or fallback.get(step, [])
                points.append({
                    "phase": kind,
                    "step": step,
                    "tokens": offset + step * per_step,
                    "loss": round(held_out(record["val"]), 4),
                    "answers": [answer for _, answer in probes],
                })
        phases.append({
            "run": run,
            "kind": kind,
            "preset": info.get("preset") or info.get("config", {}).get("preset"),
            "startTokens": offset,
            "steps": int(info.get("steps", info["tokens"] // per_step)),
            "tokensPerStep": per_step,
        })
        offset += last_step * per_step

    stride = max(1, len(curve) // CURVE_POINTS)
    payload = {
        "questions": PROBES,
        "phases": phases,
        "points": [point for point in points if len(point["answers"]) == len(PROBES)],
        "trainLoss": curve[::stride],
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(payload['points'])} points, {offset / 1e9:.2f}B tokens", flush=True)


if __name__ == "__main__":
    main()
