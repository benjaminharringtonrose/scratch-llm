"""Export a tiny fixed-weight model so the TypeScript runtime can be checked against PyTorch."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from model import ScratchGPT

CONFIG = {
    "vocabSize": 32,
    "dModel": 16,
    "nLayers": 1,
    "nHeads": 2,
    "dFf": 32,
    "maxSeq": 16,
}


def main() -> None:
    torch.manual_seed(0)
    model = ScratchGPT(CONFIG)
    model.eval()
    ids = [1, 3, 7, 8, 9, 4, 10, 11, 12]
    with torch.no_grad():
        logits = model(torch.tensor([ids], dtype=torch.long))[0, -1]
    out = Path(__file__).resolve().parent / "data"
    out.mkdir(parents=True, exist_ok=True)
    params = {}
    for name, tensor in model.export_params().items():
        params[name] = tensor.detach().float().cpu().reshape(-1).tolist()
    payload = {"version": 2, "config": CONFIG, "vocab": ["<pad>"] * CONFIG["vocabSize"], "params": params}
    (out / "match.json").write_text(json.dumps({"ids": ids, "logits": logits.tolist(), "weights": payload}))
    print(out / "match.json")


if __name__ == "__main__":
    main()
