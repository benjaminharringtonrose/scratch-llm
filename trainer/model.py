"""Decoder transformer with the same op layout as src/llm/model.ts."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from text import BOS

CONFIG = {
    "vocabSize": 8192,
    "dModel": 384,
    "nLayers": 8,
    "nHeads": 8,
    "dFf": 1536,
    "maxSeq": 192,
}


class Block(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        # Same math as _attention, through the fused kernel. Training only; export keeps _attention.
        self.fast_attention = False
        self.ln1_g = nn.Parameter(torch.ones(d_model))
        self.ln1_b = nn.Parameter(torch.zeros(d_model))
        self.wq = nn.Parameter(torch.empty(d_model, d_model))
        self.bq = nn.Parameter(torch.zeros(d_model))
        self.wk = nn.Parameter(torch.empty(d_model, d_model))
        self.bk = nn.Parameter(torch.zeros(d_model))
        self.wv = nn.Parameter(torch.empty(d_model, d_model))
        self.bv = nn.Parameter(torch.zeros(d_model))
        self.wo = nn.Parameter(torch.empty(d_model, d_model))
        self.bo = nn.Parameter(torch.zeros(d_model))
        self.ln2_g = nn.Parameter(torch.ones(d_model))
        self.ln2_b = nn.Parameter(torch.zeros(d_model))
        self.w1 = nn.Parameter(torch.empty(d_model, d_ff))
        self.b1 = nn.Parameter(torch.zeros(d_ff))
        self.w2 = nn.Parameter(torch.empty(d_ff, d_model))
        self.b2 = nn.Parameter(torch.zeros(d_model))

    def forward(self, hidden: torch.Tensor, allowed: torch.Tensor | None = None) -> torch.Tensor:
        """`allowed` ([batch, 1, time, time], True where attention is allowed) replaces the causal mask."""
        batch, time, width = hidden.shape
        heads = self.n_heads
        head_dim = width // heads
        normed = F.layer_norm(hidden, (width,), self.ln1_g, self.ln1_b, 1e-5)
        query = self._heads(normed @ self.wq + self.bq, batch, time, heads, head_dim)
        key = self._heads(normed @ self.wk + self.bk, batch, time, heads, head_dim)
        value = self._heads(normed @ self.wv + self.bv, batch, time, heads, head_dim)
        if self.fast_attention and allowed is not None:
            attended = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
        elif self.fast_attention:
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        else:
            attended = self._attention(query, key, value, allowed)
        mixed = self._merge(attended, batch, time, heads, head_dim)
        hidden = hidden + mixed @ self.wo + self.bo
        mid = F.layer_norm(hidden, (width,), self.ln2_g, self.ln2_b, 1e-5)
        hidden = hidden + F.gelu(mid @ self.w1 + self.b1, approximate="tanh") @ self.w2 + self.b2
        return hidden

    @staticmethod
    def _heads(tensor: torch.Tensor, batch: int, time: int, heads: int, head_dim: int) -> torch.Tensor:
        return tensor.view(batch, time, heads, head_dim).permute(0, 2, 1, 3)

    @staticmethod
    def _merge(tensor: torch.Tensor, batch: int, time: int, heads: int, head_dim: int) -> torch.Tensor:
        return tensor.permute(0, 2, 1, 3).contiguous().view(batch, time, heads * head_dim)

    @staticmethod
    def _attention(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, allowed: torch.Tensor | None = None
    ) -> torch.Tensor:
        head_dim = query.shape[-1]
        time = query.shape[-2]
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(head_dim)
        if allowed is None:
            causal = torch.triu(torch.ones(time, time, device=query.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, -1e9)
        else:
            scores = scores.masked_fill(~allowed, -1e9)
        return torch.softmax(scores, dim=-1) @ value


class ScratchGPT(nn.Module):
    def __init__(self, config: dict[str, int]) -> None:
        super().__init__()
        if config["dModel"] % config["nHeads"] != 0:
            raise ValueError("dModel must divide into nHeads")
        self.config = config
        width = config["dModel"]
        self.tok = nn.Parameter(torch.empty(config["vocabSize"], width))
        self.pos = nn.Parameter(torch.empty(config["maxSeq"], width))
        self.blocks = nn.ModuleList(
            Block(width, config["dFf"], config["nHeads"]) for _ in range(config["nLayers"])
        )
        self.ln_f_g = nn.Parameter(torch.ones(width))
        self.ln_f_b = nn.Parameter(torch.zeros(width))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        layers = self.config["nLayers"]
        residual = 0.02 / math.sqrt(2 * layers)
        for name, param in self.named_parameters():
            if param.ndim < 2:
                if name.endswith("_g"):
                    nn.init.ones_(param)
                else:
                    nn.init.zeros_(param)
            elif name.endswith("wo") or name.endswith("w2"):
                nn.init.normal_(param, std=residual)
            else:
                nn.init.normal_(param, std=0.02)

    def use_fast_attention(self, enabled: bool) -> None:
        for block in self.blocks:
            block.fast_attention = enabled

    def forward(self, token_ids: torch.Tensor, segmented: bool = False) -> torch.Tensor:
        """With `segmented`, a packed row is treated as separate documents, each starting at a bos:
        positions restart at 0 and attention stays inside the document. That matches the app, where
        every conversation starts at position 0 with nothing before it. Training only."""
        time = token_ids.shape[1]
        if time > self.config["maxSeq"]:
            raise ValueError(f"sequence length {time}")
        allowed = None
        if segmented:
            index = torch.arange(time, device=token_ids.device).expand_as(token_ids)
            is_bos = token_ids == BOS
            start = torch.cummax(torch.where(is_bos, index, torch.zeros_like(index)), dim=1).values
            hidden = self.tok[token_ids] + self.pos[index - start]
            document = torch.cumsum(is_bos.int(), dim=1)
            causal = torch.ones(time, time, device=token_ids.device, dtype=torch.bool).tril()
            allowed = ((document[:, :, None] == document[:, None, :]) & causal).unsqueeze(1)
        else:
            hidden = self.tok[token_ids] + self.pos[:time]
        for block in self.blocks:
            hidden = block(hidden, allowed)
        hidden = F.layer_norm(hidden, (hidden.shape[-1],), self.ln_f_g, self.ln_f_b, 1e-5)
        return hidden @ self.tok.T

    def export_params(self) -> dict[str, torch.Tensor]:
        exported = {
            "tok": self.tok,
            "pos": self.pos,
            "ln_f_g": self.ln_f_g,
            "ln_f_b": self.ln_f_b,
        }
        fields = [
            "ln1_g",
            "ln1_b",
            "wq",
            "bq",
            "wk",
            "bk",
            "wv",
            "bv",
            "wo",
            "bo",
            "ln2_g",
            "ln2_b",
            "w1",
            "b1",
            "w2",
            "b2",
        ]
        for index, block in enumerate(self.blocks):
            for field in fields:
                exported[f"L{index}_{field}"] = getattr(block, field)
        return exported


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def round_to_half(model: ScratchGPT) -> None:
    """Round weights to float16 values so PyTorch, the .pte, and weights.bin agree exactly."""
    with torch.no_grad():
        for tensor in model.export_params().values():
            tensor.copy_(tensor.half().float())


def write_binary(model: ScratchGPT, path: str) -> list[list[Any]]:
    """Little-endian float16 values in export_params order. Returns [name, length] pairs for story.json."""
    import numpy as np

    layout: list[list[Any]] = []
    chunks = []
    for name, tensor in model.export_params().items():
        array = tensor.detach().float().cpu().numpy().reshape(-1).astype("<f2")
        layout.append([name, int(array.size)])
        chunks.append(array)
    with open(path, "wb") as handle:
        handle.write(np.concatenate(chunks).tobytes())
    return layout


def read_binary(story: dict[str, Any], path: str) -> ScratchGPT:
    """Inverse of write_binary, using the config and layout export wrote to story.json."""
    import numpy as np

    if story.get("dtype") != "float16" or "params" not in story:
        raise ValueError("story.json does not describe a weights.bin")
    values = np.fromfile(path, dtype="<f2").astype(np.float32)
    model = ScratchGPT({key: int(story["config"][key]) for key in CONFIG})
    params = model.export_params()
    offset = 0
    with torch.no_grad():
        for name, length in story["params"]:
            tensor = params[name]
            if tensor.numel() != length:
                raise ValueError(f"{name} has {length} values, expected {tensor.numel()}")
            tensor.copy_(torch.from_numpy(values[offset : offset + length]).view_as(tensor))
            offset += length
    if offset != values.size:
        raise ValueError(f"weights.bin has {values.size} values, layout covers {offset}")
    return model
