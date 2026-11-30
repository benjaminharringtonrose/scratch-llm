"""The on-device program: Scratch with its KV cache inside, built on ExecuTorch's LLM kernels.

forward(tokens [1, T], input_pos [1]) -> logits [1, vocab] for the last of the T tokens, which sit
at positions input_pos .. input_pos + T - 1. The cache is a mutable buffer of the program, so a
caller feeds a prompt once and then one token per step. This is the signature react-native-executorch
uses for its own LLMs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from model import Scratch, apply_rope


class KVProgram(nn.Module):
    def __init__(self, model: Scratch) -> None:
        super().__init__()
        from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401  registers torch.ops.llama

        self.model = model
        c = model.config
        self.max_seq = c["maxSeq"]
        self.head_dim = c["dModel"] // c["nHeads"]
        shape = (1, c["maxSeq"], c["nKvHeads"], self.head_dim)
        for index in range(c["nLayers"]):
            self.register_buffer(f"k_cache_{index}", torch.zeros(shape), persistent=False)
            self.register_buffer(f"v_cache_{index}", torch.zeros(shape), persistent=False)

    def forward(self, tokens: torch.Tensor, input_pos: torch.Tensor) -> torch.Tensor:
        model = self.model
        time = tokens.shape[1]
        start = input_pos[0].item()
        torch._check_is_size(start)
        torch._check(start + time <= self.max_seq)
        cos = model.rope_cos.narrow(0, start, time)
        sin = model.rope_sin.narrow(0, start, time)
        x = model.tok_embeddings(tokens)
        for index, layer in enumerate(model.layers):
            attn = layer.attention
            h = layer.attention_norm(x)
            q = attn.wq(h).view(1, time, attn.n_heads, self.head_dim)
            k = attn.wk(h).view(1, time, attn.n_kv_heads, self.head_dim)
            v = attn.wv(h).view(1, time, attn.n_kv_heads, self.head_dim)
            # [1, T, H, D] here; rotary tables broadcast over the head axis.
            q = apply_rope(q, cos.unsqueeze(1), sin.unsqueeze(1))
            k = apply_rope(k, cos.unsqueeze(1), sin.unsqueeze(1))
            k_cache = getattr(self, f"k_cache_{index}")
            v_cache = getattr(self, f"v_cache_{index}")
            torch.ops.llama.update_cache(k, k_cache, start)
            torch.ops.llama.update_cache(v, v_cache, start)
            out = torch.ops.llama.custom_sdpa(q, k_cache, v_cache, start, None, 0, True)
            x = x + attn.wo(out.reshape(1, time, -1))
            x = x + layer.feed_forward(layer.ffn_norm(x))
        last = model.norm(x[:, -1, :])
        return F.linear(last, model.tok_embeddings.weight)
