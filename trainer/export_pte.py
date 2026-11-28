"""Export a trained ScratchGPT checkpoint to every file the app loads.

Writes, together, so web and native always run the same weights:
- assets/scratch.pte    ExecuTorch program for iOS and Android
- assets/weights.bin    float16 weights for the web runtime
- src/llm/vocab.json    tokenizer
- src/llm/story.json    config, parameter count, and the weights.bin layout

The program takes a right-padded token row of length maxSeq and the index of the
last real token, and returns that position's logits. Padding after the index
does not affect it, because attention is causal.

Usage: export_pte.py [--source trainer/checkpoints/best.pt | assets/weights.bin | legacy/weights.json]
A .bin source reads the committed story.json and vocab.json, so it works without a checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime
from torch import nn

from model import CONFIG, ScratchGPT, count_parameters, read_binary, round_to_half, write_binary
from text import BOS, BOT, USER, Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "trainer" / "checkpoints" / "best.pt"
LEGACY_VOCAB = ROOT / "trainer" / "data" / "vocab.json"
VOCAB_PATH = ROOT / "src" / "llm" / "vocab.json"
STORY_PATH = ROOT / "src" / "llm" / "story.json"
PTE_PATH = ROOT / "assets" / "scratch.pte"
BIN_PATH = ROOT / "assets" / "weights.bin"


class LastLogits(nn.Module):
    def __init__(self, model: ScratchGPT) -> None:
        super().__init__()
        self.model = model
        self.vocab = model.config["vocabSize"]

    def forward(self, token_ids: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        logits = self.model(token_ids)
        pick = index.reshape(1, 1, 1).expand(1, 1, self.vocab)
        return logits.gather(1, pick).reshape(self.vocab)


def load_json_weights(path: Path) -> tuple[ScratchGPT, Tokenizer]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = {key: int(payload["config"][key]) for key in CONFIG}
    model = ScratchGPT(config)
    with torch.no_grad():
        for name, tensor in model.export_params().items():
            values = torch.tensor(payload["params"][name], dtype=torch.float32)
            if values.numel() != tensor.numel():
                raise ValueError(f"{name} has {values.numel()} values, expected {tensor.numel()}")
            tensor.copy_(values.view_as(tensor))
    return model, Tokenizer.from_payload(payload["vocab"])


def load_shipped(path: Path) -> tuple[ScratchGPT, Tokenizer]:
    """The committed weights.bin with its story.json and vocab.json. Works on a fresh clone."""
    story = json.loads(STORY_PATH.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_payload(json.loads(VOCAB_PATH.read_text(encoding="utf-8")))
    return read_binary(story, str(path)), tokenizer


def load_checkpoint(path: Path) -> tuple[ScratchGPT, Tokenizer]:
    saved: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    config = saved.get("config") or saved["fingerprint"]["config"]
    model = ScratchGPT({key: int(config[key]) for key in CONFIG})
    model.load_state_dict(saved["model"])
    if "tokenizer" in saved:
        tokenizer = Tokenizer.from_payload(saved["tokenizer"])
    else:
        tokenizer = Tokenizer.from_payload(json.loads(LEGACY_VOCAB.read_text(encoding="utf-8")))
    if len(tokenizer.pieces) != model.config["vocabSize"]:
        raise SystemExit(f"tokenizer has {len(tokenizer.pieces)} pieces, model expects {model.config['vocabSize']}")
    step = saved.get("step")
    val = saved.get("val_loss")
    print(f"loaded {path} (step {step}, val loss {val})", flush=True)
    return model, tokenizer


def pad(ids: list[int], length: int) -> tuple[torch.Tensor, torch.Tensor]:
    if len(ids) > length:
        raise ValueError(f"sequence length {len(ids)} exceeds {length}")
    row = torch.zeros(1, length, dtype=torch.long)
    row[0, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    index = torch.tensor([len(ids) - 1], dtype=torch.long)
    return row, index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=CHECKPOINT)
    source = parser.parse_args().source
    if not source.exists():
        raise SystemExit(f"{source} does not exist. Train first, or pass --source.")
    loaders = {".json": load_json_weights, ".bin": load_shipped}
    model, tokenizer = loaders.get(source.suffix, load_checkpoint)(source)
    model.eval()
    round_to_half(model)
    wrapper = LastLogits(model).eval()
    length = model.config["maxSeq"]
    sample_ids, sample_index = pad([BOS, USER, 6, BOT], length)

    with torch.no_grad():
        exported = torch.export.export(wrapper, (sample_ids, sample_index))
        # Portable kernels only. The iOS XNNPACK delegate SIGSEGVs inside
        # xnn_invoke_runtime on this graph (null memmove on the worklet thread).
        program = to_edge_transform_and_lower(exported).to_executorch()

    payload = program.buffer
    if b"Xnnpack" in payload:
        raise SystemExit("export still contains an XNNPACK delegate")

    runtime = Runtime.get()
    prompts = [
        [BOS, USER, *tokenizer.encode("tell me a story"), BOT],
        [BOS, USER, *tokenizer.encode("how are you?"), BOT],
    ]
    PTE_PATH.parent.mkdir(parents=True, exist_ok=True)
    staged = PTE_PATH.with_suffix(".staged.pte")
    staged.write_bytes(payload)
    method = runtime.load_program(str(staged)).load_method("forward")
    worst = 0.0
    with torch.no_grad():
        for ids in prompts:
            tokens, index = pad(ids, length)
            reference = wrapper(tokens, index)
            exported_logits = method.execute((tokens, index))[0]
            worst = max(worst, float((reference - exported_logits).abs().max()))
    if worst > 1e-3:
        staged.unlink()
        raise SystemExit(f"exported logits diverged, max abs diff {worst}")

    staged.replace(PTE_PATH)
    layout = write_binary(model, str(BIN_PATH))
    VOCAB_PATH.write_text(json.dumps(tokenizer.payload(), separators=(",", ":")), encoding="utf-8")
    story = {
        "config": model.config,
        "paramCount": count_parameters(model),
        "dtype": "float16",
        "params": layout,
    }
    STORY_PATH.write_text(json.dumps(story, separators=(",", ":")), encoding="utf-8")
    print(
        f"exported {PTE_PATH} ({PTE_PATH.stat().st_size} bytes), {BIN_PATH} ({BIN_PATH.stat().st_size} bytes), "
        f"{tokenizer.kind} tokenizer, max abs diff {worst:.3e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
