"""A DFlash2 block draft in plain PyTorch: the reference for Engine/BlockDraft*.swift.

A small model that guesses a whole block of tokens in one pass, from rows it
reads out of the main model. transformers has no class for it; this was written from the published
config.json and tensor shapes, and from Splash's description of the format, and
checked by how often the published Qwen4-35B-A3B draft is right.

Context (every token the main model has run): x = hidden_norm(fc(rows read at
target_layer_ids, side by side)); each layer's keys and values are k_norm(k_proj x)
with rope, and v_proj x. Block (the last token, then mask tokens, embedded by the
main model): layers of [norm, convolution, attention or SwiGLU, convolution, add].
The attention sees the context within the window and the block (only rows before
it if is_causal). The main model's head scores rows 1...; the selector then
corrects the best few of each row by the token chosen for the row before.
"""
import json
import math
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open


class BlockDraft:
    def __init__(self, directory, device="cpu", dtype=torch.float32):
        self.c = c = json.load(open(os.path.join(directory, "config.json")))
        self.f = c["dflash_config"]
        self.device, self.w = device, {}
        with safe_open(os.path.join(directory, "model.safetensors"), "pt") as f:
            for k in f.keys():
                self.w[k] = f.get_tensor(k).to(device, dtype)
        self.layers, self.heads, self.kv = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.dim, self.eps, self.window = c["head_dim"], c["rms_norm_eps"], c.get("sliding_window") or 1 << 40
        self.block, self.group, self.taps = self.f.get("block_size", c.get("block_size")), self.f.get("conv_group_size", 0), self.f.get("conv_kernel_size", 0)
        self.causal, self.top_k = c.get("is_causal", False), self.f.get("selector_top_k", 0)
        self.inv, self.stretch = c["rope_theta"] ** (-torch.arange(0, self.dim, 2, device=device, dtype=dtype) / self.dim), 1.0
        if (c.get("rope_scaling") or {}).get("rope_type", "default") != "default":     # YaRN: transformers' own frequencies and factor
            from transformers import Qwen3Config
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
            k = Qwen3Config(**{k: v for k, v in c.items() if k not in ("architectures", "auto_map", "model_type", "quantization_config")})
            self.inv, self.stretch = ROPE_INIT_FUNCTIONS[c["rope_scaling"]["rope_type"]](k, device)
            self.inv = self.inv.to(device, dtype)

    def norm(self, x, name):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w[name + ".weight"]

    def linear(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def rope(self, x, pos):
        a = pos[..., None] * self.inv
        u, v = x.chunk(2, -1)
        return torch.cat([u * a.cos() - v * a.sin(), v * a.cos() + u * a.sin()], -1) * self.stretch

    def keys_values(self, x, layer, pos):
        a = f"layers.{layer}.self_attn."
        k = self.linear(x, a + "k_proj").view(*x.shape[:-1], self.kv, self.dim)
        v = self.linear(x, a + "v_proj").view(*x.shape[:-1], self.kv, self.dim)
        return self.rope(self.norm(k, a + "k_norm"), pos[..., None]), v

    def context(self, rows):
        """rows [tokens, reads * hidden] -> per layer (keys, values) [tokens, kv, dim]."""
        x = self.norm(self.linear(rows, "fc"), "hidden_norm")
        pos = torch.arange(len(x), device=self.device).to(x.dtype)
        return [self.keys_values(x, l, pos) for l in range(self.layers)]

    def conv(self, x, dyn, name, stage):
        """x [block, hidden]: each value from this row and the taps - 1 before it."""
        if not self.taps:
            return x
        k = self.w[name + ".base_kernel"][stage] + dyn.view(len(x), 2, self.taps, -1)[:, stage].repeat_interleave(self.group, -1)
        return sum(k[:, t] * F.pad(x, (0, 0, t, 0))[: len(x)] for t in range(self.taps))

    def hidden(self, embedded, anchor, ctx):
        """The block's rows [block, hidden] after the last norm; the context is tokens 0 ..< anchor."""
        x, n = embedded, self.block
        pos = anchor + torch.arange(n, device=self.device)
        old = torch.arange(anchor, device=self.device)
        # A causal row sees the window that ends at itself; else all rows that of the last.
        end = pos if self.causal else torch.full_like(pos, anchor + n - 1)
        every = torch.cat([old, pos])
        see = (every[None] <= end[:, None]) & (every[None] > end[:, None] - self.window)
        pos = pos.to(x.dtype)
        for l in range(self.layers):
            p = f"layers.{l}."
            y = self.norm(x, p + "input_layernorm")
            dyn = self.linear(y, p + "attention_conv.kernel_projection") if self.taps else None
            z, a = self.conv(y, dyn, p + "attention_conv", 0), p + "self_attn."
            q = self.rope(self.norm(self.linear(z, a + "q_proj").view(n, self.heads, self.dim), a + "q_norm"), pos[:, None])
            k, v = self.keys_values(z, l, pos)
            k, v = torch.cat([ctx[l][0][:anchor], k]), torch.cat([ctx[l][1][:anchor], v])
            r = self.heads // self.kv
            k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
            s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(self.dim)
            o = torch.einsum("hqk,khd->qhd", s.masked_fill(~see[None], -torch.inf).softmax(-1), v).reshape(n, -1)
            x = x + self.conv(self.linear(o, a + "o_proj"), dyn, p + "attention_conv", 1)
            y = self.norm(x, p + "post_attention_layernorm")
            dyn = self.linear(y, p + "mlp_conv.kernel_projection") if self.taps else None
            z, m = self.conv(y, dyn, p + "mlp_conv", 0), p + "mlp."
            o = self.linear(F.silu(self.linear(z, m + "gate_proj")) * self.linear(z, m + "up_proj"), m + "down_proj")
            x = x + self.conv(o, dyn, p + "mlp_conv", 1)
        return self.norm(x, "norm")

    def select(self, hidden, logits, anchor_token):
        """hidden, logits of rows 1...: the tokens guessed, and each one's share among its row's best few."""
        k = self.top_k or 16
        best, ids = logits.topk(k, -1)
        tokens, sure, before = [], [], anchor_token
        for j in range(len(hidden)):
            s = best[j]
            if self.top_k:
                h = self.linear(hidden[j], "candidate_selector.hidden_projection") * self.w["candidate_selector.predecessor_codebook"][before]
                s = s + self.w["candidate_selector.successor_codebook"][ids[j]] @ h
            i = int(s.argmax())
            before = int(ids[j, i])
            tokens.append(before)
            sure.append(float(s.softmax(-1)[i]))
        return tokens, sure
