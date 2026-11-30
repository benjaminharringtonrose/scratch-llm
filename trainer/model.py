"""Llama-style decoder shared by training, evaluation, and export.

RMSNorm, rotary positions (rotate-half convention), SwiGLU, grouped-query attention, and tied
embeddings, with Llama parameter names so open Llama-family weights can load into it. The math
must match src/llm/model.ts, which runs the same weights on the web.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {"dModel": 256, "nLayers": 4, "nHeads": 4, "nKvHeads": 2, "dFf": 704, "maxSeq": 512},
    "small": {"dModel": 512, "nLayers": 8, "nHeads": 8, "nKvHeads": 4, "dFf": 1408, "maxSeq": 1024},
    "base": {"dModel": 768, "nLayers": 12, "nHeads": 12, "nKvHeads": 4, "dFf": 2048, "maxSeq": 1024},
    "medium": {"dModel": 1024, "nLayers": 12, "nHeads": 16, "nKvHeads": 4, "dFf": 2816, "maxSeq": 1024},
    "large": {"dModel": 1024, "nLayers": 24, "nHeads": 16, "nKvHeads": 4, "dFf": 2816, "maxSeq": 2048},
    "xl": {"dModel": 1536, "nLayers": 24, "nHeads": 16, "nKvHeads": 4, "dFf": 4096, "maxSeq": 2048},
}
DEFAULTS: dict[str, Any] = {"vocabSize": 32768, "ropeTheta": 10000.0, "normEps": 1e-5}
CONFIG_KEYS = ("vocabSize", "dModel", "nLayers", "nHeads", "nKvHeads", "dFf", "maxSeq", "ropeTheta", "normEps")


def make_config(preset: str, **overrides: Any) -> dict[str, Any]:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
    config = {**DEFAULTS, **PRESETS[preset], **overrides}
    return normalize_config(config)


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    out = {key: config[key] for key in CONFIG_KEYS}
    for key in CONFIG_KEYS:
        out[key] = float(out[key]) if key in ("ropeTheta", "normEps") else int(out[key])
    if out["dModel"] % out["nHeads"] or out["nHeads"] % out["nKvHeads"]:
        raise ValueError("dModel must divide by nHeads, and nHeads by nKvHeads")
    if (out["dModel"] // out["nHeads"]) % 2:
        raise ValueError("head size must be even for rotary positions")
    return out


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def rope_tables(head_dim: int, length: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin, [length, head_dim], for the rotate-half convention."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    angles = torch.outer(torch.arange(length, dtype=torch.float64), inv)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos().float(), angles.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x is [..., time, head_dim]; cos and sin broadcast to [time, head_dim]."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        width = config["dModel"]
        self.n_heads = config["nHeads"]
        self.n_kv_heads = config["nKvHeads"]
        self.head_dim = width // self.n_heads
        self.wq = nn.Linear(width, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(width, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(width, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, width, bias=False)

    def project(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """q [B, H, T, D], k and v [B, Hkv, T, D], with rotary positions applied to q and k."""
        batch, time, _ = x.shape
        q = self.wq(x).view(batch, time, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(batch, time, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(batch, time, self.n_kv_heads, self.head_dim).transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, time, _ = x.shape
        q, k, v = self.project(x, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.n_kv_heads != self.n_heads)
        return self.wo(out.transpose(1, 2).reshape(batch, time, -1))


class FeedForward(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.w1 = nn.Linear(config["dModel"], config["dFf"], bias=False)
        self.w3 = nn.Linear(config["dModel"], config["dFf"], bias=False)
        self.w2 = nn.Linear(config["dFf"], config["dModel"], bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config["dModel"], config["normEps"])
        self.attention = Attention(config)
        self.ffn_norm = RMSNorm(config["dModel"], config["normEps"])
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), cos, sin)
        return x + self.feed_forward(self.ffn_norm(x))


class Scratch(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = normalize_config(config)
        c = self.config
        self.tok_embeddings = nn.Embedding(c["vocabSize"], c["dModel"])
        self.layers = nn.ModuleList(Block(c) for _ in range(c["nLayers"]))
        self.norm = RMSNorm(c["dModel"], c["normEps"])
        cos, sin = rope_tables(c["dModel"] // c["nHeads"], c["maxSeq"], c["ropeTheta"])
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        residual = 0.02 / math.sqrt(2 * self.config["nLayers"])
        for name, param in self.named_parameters():
            if param.ndim < 2:
                nn.init.ones_(param)
            elif name.endswith(("wo.weight", "w2.weight")):
                nn.init.normal_(param, std=residual)
            else:
                nn.init.normal_(param, std=0.02)

    def hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        time = tokens.shape[1]
        if time > self.config["maxSeq"]:
            raise ValueError(f"sequence length {time} is over {self.config['maxSeq']}")
        cos, sin = self.rope_cos[:time], self.rope_sin[:time]
        x = self.tok_embeddings(tokens)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [B, T, vocab], or the mean cross-entropy when targets are given (-1 is ignored)."""
        logits = F.linear(self.hidden(tokens), self.tok_embeddings.weight)
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=-1)

    @torch.no_grad()
    def step(self, tokens: torch.Tensor, cache: list[torch.Tensor], start: int) -> torch.Tensor:
        """Feeds tokens [1, T] at positions start..start+T-1 and returns the last position's logits.

        `cache` comes from new_cache() and holds [k, v] per layer, each [1, Hkv, maxSeq, D].
        """
        time = tokens.shape[1]
        end = start + time
        if end > self.config["maxSeq"]:
            raise ValueError(f"position {end} is over {self.config['maxSeq']}")
        cos, sin = self.rope_cos[start:end], self.rope_sin[start:end]
        x = self.tok_embeddings(tokens)
        for index, layer in enumerate(self.layers):
            attn = layer.attention
            q, k, v = attn.project(layer.attention_norm(x), cos, sin)
            k_cache, v_cache = cache[2 * index], cache[2 * index + 1]
            k_cache[:, :, start:end] = k
            v_cache[:, :, start:end] = v
            keys, values = k_cache[:, :, :end], v_cache[:, :, :end]
            mask = torch.ones(time, end, dtype=torch.bool, device=tokens.device).tril(diagonal=start)
            out = F.scaled_dot_product_attention(
                q, keys, values, attn_mask=mask, enable_gqa=attn.n_kv_heads != attn.n_heads
            )
            x = x + attn.wo(out.transpose(1, 2).reshape(1, time, -1))
            x = x + layer.feed_forward(layer.ffn_norm(x))
        return F.linear(self.norm(x[:, -1]), self.tok_embeddings.weight)[0]

    def new_cache(self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> list[torch.Tensor]:
        c = self.config
        shape = (1, c["nKvHeads"], c["maxSeq"], c["dModel"] // c["nHeads"])
        return [torch.zeros(shape, device=device, dtype=dtype) for _ in range(2 * c["nLayers"])]


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def round_to_half(model: nn.Module) -> None:
    """Round weights to float16 values so PyTorch, the .pte, and weights.bin agree exactly."""
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(param.half().float())


def write_weights(model: Scratch, path: str) -> list[list[Any]]:
    """Little-endian float16 values in state_dict order. Returns [name, shape] pairs for the manifest."""
    import numpy as np

    layout: list[list[Any]] = []
    with open(path, "wb") as handle:
        for name, tensor in model.state_dict().items():
            array = tensor.detach().float().cpu().numpy().astype("<f2")
            layout.append([name, list(array.shape)])
            handle.write(array.tobytes())
    return layout


def read_weights(manifest: dict[str, Any], path: str) -> Scratch:
    """Inverse of write_weights, using the config and layout in manifest.json."""
    import numpy as np

    values = np.fromfile(path, dtype="<f2")
    model = Scratch(manifest["config"])
    state = model.state_dict()
    offset = 0
    with torch.no_grad():
        for name, shape in manifest["weights"]:
            size = math.prod(shape)
            if list(state[name].shape) != shape:
                raise ValueError(f"{name} is {shape} in the manifest and {list(state[name].shape)} in the model")
            chunk = torch.from_numpy(values[offset : offset + size].astype(np.float32))
            state[name].copy_(chunk.view(shape))
            offset += size
    if offset != values.size:
        raise ValueError(f"{path} has {values.size} values, the layout covers {offset}")
    return model


def load_checkpoint(path: str, device: str = "cpu") -> tuple[Scratch, dict[str, Any]]:
    """A model from a train.py or sft.py checkpoint, and the rest of the checkpoint."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = Scratch(saved["config"])
    state = {key.removeprefix("_orig_mod."): value for key, value in saved["model"].items()}
    model.load_state_dict(state)
    return model.to(device), saved
