"""Export the TinyStories ScratchGPT to an ExecuTorch .pte for on-device inference.

The program takes a right-padded token row of length maxSeq and the index of the
last real token, and returns that position's logits. Padding after the index
does not affect it, because attention is causal.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime
from torch import nn

from model import CONFIG, ScratchGPT, count_parameters
from text import BOS, BOT, USER, encode_words

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "src" / "llm" / "weights.json"
VOCAB_PATH = ROOT / "src" / "llm" / "vocab.json"
STORY_PATH = ROOT / "src" / "llm" / "story.json"
PTE_PATH = ROOT / "assets" / "scratch.pte"


class LastLogits(nn.Module):
    def __init__(self, model: ScratchGPT) -> None:
        super().__init__()
        self.model = model
        self.vocab = model.config["vocabSize"]

    def forward(self, token_ids: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        logits = self.model(token_ids)
        pick = index.reshape(1, 1, 1).expand(1, 1, self.vocab)
        return logits.gather(1, pick).reshape(self.vocab)


def load_model() -> tuple[ScratchGPT, list[str]]:
    with WEIGHTS.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    config = {key: int(payload["config"][key]) for key in CONFIG}
    model = ScratchGPT(config)
    with torch.no_grad():
        for name, tensor in model.export_params().items():
            values = torch.tensor(payload["params"][name], dtype=torch.float32)
            if values.numel() != tensor.numel():
                raise ValueError(f"{name} has {values.numel()} values, expected {tensor.numel()}")
            tensor.copy_(values.view_as(tensor))
    return model, list(payload["vocab"])


def pad(ids: list[int], length: int) -> tuple[torch.Tensor, torch.Tensor]:
    if len(ids) > length:
        raise ValueError(f"sequence length {len(ids)} exceeds {length}")
    row = torch.zeros(1, length, dtype=torch.long)
    row[0, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    index = torch.tensor([len(ids) - 1], dtype=torch.long)
    return row, index


def main() -> None:
    model, vocab = load_model()
    model.eval()
    wrapper = LastLogits(model).eval()
    length = model.config["maxSeq"]
    sample_ids, sample_index = pad([BOS, USER, 6, BOT], length)

    with torch.no_grad():
        exported = torch.export.export(wrapper, (sample_ids, sample_index))
        # Portable kernels only. The iOS XNNPACK delegate SIGSEGVs inside
        # xnn_invoke_runtime on this graph (null memmove on the worklet thread).
        program = to_edge_transform_and_lower(exported).to_executorch()

    PTE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = program.buffer
    if b"Xnnpack" in payload:
        raise SystemExit("export still contains an XNNPACK delegate")
    PTE_PATH.write_bytes(payload)
    VOCAB_PATH.write_text(json.dumps(vocab, separators=(",", ":")), encoding="utf-8")
    story = {"config": model.config, "paramCount": count_parameters(model)}
    STORY_PATH.write_text(json.dumps(story, separators=(",", ":")), encoding="utf-8")

    runtime = Runtime.get()
    method = runtime.load_program(str(PTE_PATH)).load_method("forward")
    lookup = {piece: index for index, piece in enumerate(vocab)}
    prompts = [
        [BOS, USER, *encode_words("tell me a story", lookup), BOT],
        [BOS, USER, *encode_words("tell me a story about a cat", lookup), BOT],
    ]
    worst = 0.0
    with torch.no_grad():
        for ids in prompts:
            tokens, index = pad(ids, length)
            reference = wrapper(tokens, index)
            exported_logits = method.execute((tokens, index))[0]
            worst = max(worst, float((reference - exported_logits).abs().max()))
    if worst > 1e-3:
        raise SystemExit(f"exported logits diverged, max abs diff {worst}")
    print(f"exported {PTE_PATH} ({PTE_PATH.stat().st_size} bytes), max abs diff {worst:.3e}")


if __name__ == "__main__":
    main()
