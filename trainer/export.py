"""Export a checkpoint to every file the app loads, after checking the phone program against PyTorch.

    export.py checkpoints/<run>/final.pt       a trained or fine-tuned checkpoint
    export.py assets/weights.bin               rebuild the .pte from the current weights and manifest
    export.py --random base                    an untrained model of a preset (phone speed tests)

Writes together, so web and native always run the same weights:
- assets/scratch.pte      ExecuTorch program with the KV cache inside (see kv_program.py)
- assets/weights.bin      float16 weights for the web runtime, in state_dict order
- src/llm/vocab.json      tokenizer
- src/llm/manifest.json   config, parameter count, weight layout, file sizes and sha256

Weights are rounded to float16 first, so the .pte and weights.bin hold identical values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.export import Dim, export

from kv_program import KVProgram
from model import Scratch, count_parameters, load_checkpoint, make_config, read_weights, round_to_half, write_weights
from text import BOS, BOT, USER, Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PTE = ROOT / "assets" / "scratch.pte"
WEIGHTS = ROOT / "assets" / "weights.bin"
VOCAB = ROOT / "src" / "llm" / "vocab.json"
MANIFEST = ROOT / "src" / "llm" / "manifest.json"
DATA_TOKENIZER = ROOT / "trainer" / "data" / "tokenizer.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_schema(c: dict[str, Any]) -> dict[str, Any]:
    """react-native-executorch reads every dimension as fixed unless this method says otherwise."""

    def constant(value: int) -> dict[str, Any]:
        return {"kind": "constant", "value": value}

    tokens = {"kind": "range", "range": {"min": 1, "max": c["maxSeq"] - 1, "step": 1}}
    return {
        "forward": {
            "inputs": [
                {"kind": "Tensor", "dtype": "int64", "shape": [constant(1), tokens]},
                {"kind": "Tensor", "dtype": "int64", "shape": [constant(1)]},
            ],
            "outputs": [{"kind": "Tensor", "dtype": "float32", "shape": [constant(1), constant(c["vocabSize"])]}],
            "runtimeConstraints": [],
        }
    }


def lower(model: Scratch, xnnpack: bool, half_weights: bool = False) -> bytes:
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass

    c = model.config
    program = KVProgram(model, half_weights).eval()
    example = (torch.tensor([[BOS, USER, 10, BOT]]), torch.tensor([0]))
    # torch.export cannot bound a dimension at its full size here, so one call takes maxSeq - 1 tokens.
    tokens = Dim("tokens", min=1, max=c["maxSeq"] - 1)
    with torch.no_grad():
        exported = export(program, example, dynamic_shapes=({1: tokens}, {0: 1}), strict=True).run_decompositions({})
        partitioners = []
        if xnnpack:
            from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

            partitioners = [XnnpackPartitioner()]
        edge = to_edge_transform_and_lower(
            exported,
            partitioner=partitioners,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
            constant_methods={
                "get_max_seq_len": c["maxSeq"] - 1,
                "get_max_context_len": c["maxSeq"],
                "get_vocab_size": c["vocabSize"],
                "get_bos_id": BOS,
                "get_eos_ids": [2],
                "use_kv_cache": True,
                "enable_dynamic_shape": True,
                "get_model_schema": json.dumps(model_schema(c)),
            },
        )
        # Keeps linear layers as aten.linear (one optimized kernel) instead of a weight transpose
        # copied on every call followed by a matmul.
        from executorch.backends.xnnpack._passes.convert_to_linear import ConvertToLinearPass

        edge = edge.transform([ConvertToLinearPass()])
        lowered = edge.to_executorch(
            ExecutorchBackendConfig(
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
                sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(),
            )
        )
    return lowered.buffer


def verify(model: Scratch, path: Path, prompts: list[list[int]]) -> float:
    """Largest logit difference between the program and model.step on prefill, decode, and a reused prefix."""
    from executorch.runtime import Runtime

    method = Runtime.get().load_program(str(path)).load_method("forward")
    worst = 0.0
    with torch.no_grad():
        for ids in prompts:
            cache = model.new_cache()
            row = torch.tensor([ids])
            split = max(1, len(ids) - 3)
            # Prefill, single-token decode, then a rewind that reuses the cached prefix.
            steps = [(0, split), *[(i, i + 1) for i in range(split, len(ids))], (split - 1, len(ids))]
            for start, end in steps:
                expected = model.step(row[:, start:end], cache, start)
                actual = method.execute((row[:, start:end], torch.tensor([start])))[0][0]
                worst = max(worst, float((expected - actual).abs().max()))
    return worst


def load_source(args: argparse.Namespace) -> tuple[Scratch, Tokenizer, dict[str, Any]]:
    if args.random:
        tokenizer = Tokenizer.from_payload(json.loads(DATA_TOKENIZER.read_text()))
        torch.manual_seed(0)
        return Scratch(make_config(args.random)), tokenizer, {"random": args.random}
    source = Path(args.source)
    if source.suffix == ".bin":
        manifest = json.loads(MANIFEST.read_text())
        tokenizer = Tokenizer.from_payload(json.loads(VOCAB.read_text()))
        return read_weights(manifest, str(source)), tokenizer, manifest.get("trained", {})
    model, saved = load_checkpoint(str(source))
    trained = {"checkpoint": str(source.relative_to(ROOT) if source.is_absolute() else source), "step": saved.get("step"),
               "val": saved.get("val")}
    return model, Tokenizer.from_payload(saved["tokenizer"]), trained


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", help="checkpoint .pt, or assets/weights.bin")
    parser.add_argument("--random", help="export an untrained model of this preset")
    parser.add_argument("--xnnpack", action="store_true", help="delegate to XNNPACK (crashed on iOS before)")
    parser.add_argument("--half-weights", action="store_true",
                        help="store float16 weights in the .pte (half the size, same outputs, much slower on portable kernels)")
    args = parser.parse_args()
    if not args.source and not args.random:
        parser.error("pass a checkpoint, assets/weights.bin, or --random PRESET")

    model, tokenizer, trained = load_source(args)
    model.eval()
    round_to_half(model)
    started = time.time()
    payload = lower(model, args.xnnpack, args.half_weights)
    if not args.xnnpack and b"Xnnpack" in payload:
        raise SystemExit("export contains an XNNPACK delegate")
    staged = PTE.with_suffix(".staged.pte")
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(payload)
    prompts = [
        [BOS, USER, *tokenizer.encode("Tell me a story about a fox."), BOT],
        [BOS, USER, *tokenizer.encode("Hi! My name is Ada."), BOT, *tokenizer.encode("Nice to meet you, Ada."), 2, USER,
         *tokenizer.encode("What is my name?"), BOT],
    ]
    worst = verify(model, staged, prompts)
    if worst > 2e-3:
        staged.unlink()
        raise SystemExit(f"the program's logits differ from PyTorch by {worst}")
    staged.replace(PTE)

    layout = write_weights(model, str(WEIGHTS))
    VOCAB.write_text(json.dumps(tokenizer.payload(), separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    manifest = {
        "config": model.config,
        "paramCount": count_parameters(model),
        "dtype": "float16",
        "weights": layout,
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in (PTE, WEIGHTS)
        },
        "trained": trained,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(
        f"exported {count_parameters(model) / 1e6:.1f}M parameters in {time.time() - started:.0f}s: "
        f"{PTE.name} {PTE.stat().st_size / 1e6:.0f} MB, {WEIGHTS.name} {WEIGHTS.stat().st_size / 1e6:.0f} MB, "
        f"max logit diff {worst:.1e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
