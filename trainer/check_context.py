"""Turn-aware context tests. The fixture file is shared with scripts/check_context.ts.

With PyTorch installed, also checks causal attention, right-padding, and the
length limit on a tiny ScratchGPT. The shipped weights are not loaded here.
"""

from __future__ import annotations

import json
from pathlib import Path

from context import fit_context
from text import BOS, BOT, USER

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "evalset" / "context_fixtures.json"


def legacy_fit(ids: list[int], max_seq: int) -> list[int]:
    tail = ids[-max_seq:]
    tail[0] = BOS
    if ids[-1] == BOT:
        tail[-1] = BOT
    return tail


def check_fixtures() -> None:
    cases = json.loads(FIXTURES.read_text(encoding="utf-8"))["cases"]
    for item in cases:
        original = list(item["ids"])
        fitted = fit_context(list(item["ids"]), item["maxSeq"])
        if fitted["ids"] != item["expect"]:
            raise SystemExit(f"{item['name']}: got {fitted['ids']} expected {item['expect']}")
        if fitted["dropped"] != item["dropped"]:
            raise SystemExit(f"{item['name']}: dropped {fitted['dropped']} expected {item['dropped']}")
        if item["ids"] != original:
            raise SystemExit(f"{item['name']} mutated its input")
        if len(item["ids"]) > item["maxSeq"] and (len(fitted["ids"]) > item["maxSeq"] or fitted["ids"][0] != BOS):
            raise SystemExit(f"{item['name']} broke the window")
    short = [BOS, USER, 10, BOT]
    if fit_context(short, 8)["ids"] is not short:
        raise SystemExit("a short row should be returned as-is")
    long_user = next(item for item in cases if item["name"].startswith("long user"))
    if legacy_fit(long_user["ids"], long_user["maxSeq"])[1] == USER:
        raise SystemExit("legacy fit unexpectedly kept the user marker")
    if long_user["expect"][1] != USER:
        raise SystemExit("new fit lost the user marker on a long turn")
    print(f"fixtures ok ({len(cases)})")


def check_model() -> None:
    try:
        import torch
    except ImportError:
        print("attention skipped (torch is not installed)")
        return
    from model import ScratchGPT

    torch.manual_seed(5)
    config = {"vocabSize": 32, "dModel": 16, "nLayers": 2, "nHeads": 2, "dFf": 32, "maxSeq": 16}
    model = ScratchGPT(config).eval()
    ids = [BOS, USER, 6, 7, 8, 9, BOT, 10, 11]

    def logits(row: list[int]) -> torch.Tensor:
        with torch.inference_mode():
            return model(torch.tensor([row]))[0]

    full = logits(ids)
    if not torch.isfinite(full).all():
        raise SystemExit("non-finite logits")
    for position in range(6):
        prefix = logits(ids[: position + 1])
        if (full[position] - prefix[position]).abs().max() > 1e-5:
            raise SystemExit(f"causal mask failed at {position}")
    changed = ids[:-1] + [12]
    edited = logits(changed)
    for position in range(len(ids) - 1):
        if (full[position] - edited[position]).abs().max() > 1e-5:
            raise SystemExit(f"a future token changed position {position}")
    padded = logits(ids + [0, 0])
    if (full[-1] - padded[len(ids) - 1]).abs().max() > 1e-5:
        raise SystemExit("right padding changed the last real position")
    again = logits(ids)
    other = logits([BOS, USER, 6, BOT])
    if (again[-1] - logits(ids)[-1]).abs().max() > 1e-5 or other.shape[0] != 4:
        raise SystemExit("interleaved forwards disagreed")
    try:
        logits([6] * (config["maxSeq"] + 1))
    except ValueError:
        pass
    else:
        raise SystemExit("a row past maxSeq was accepted")
    logits([6] * config["maxSeq"])
    print("attention ok")


if __name__ == "__main__":
    check_fixtures()
    check_model()
    print("context checks passed")
