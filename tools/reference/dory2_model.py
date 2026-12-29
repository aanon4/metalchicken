"""Nemotron-Labs-Dory2.0 (model type dory2) in plain float32 PyTorch: the
reference for the engine, as transformers has no class for it. Written from
NVIDIA's vLLM implementation (vllm-project/vllm#69214, vllm/model_executor/
models/dory2.py, read, not run), kept simple rather than fast: whole sequences,
one DeltaNet update at a time.

  h = input layers(embedding)                 14 layers, unconditioned
  state = h
  for k in 0 ..< loops:                       the same 24 layers each time
      x = state + h
      y = x                                   (k = 0)
      y = (1 + g) * norm(x) + b + mix * h     (k > 0; g, b, mix from cond_k)
      y = recurrent layers(y, cond_k)
      new = state + sigmoid(W x + b) * softplus(alpha) * (y - state)
      state += ((1 if k == 0 else 0) + exit(cond_k)) * (new - state)
  logits = head(norm(output layers(state, cond_last)))

A conditioned layer: u = (1 + gamma) * norm(x) + beta; u += up(a * down(u));
x += (1 + gate) * mixer(u). Attention and DeltaNet state are per loop (over
whole sequences simply: each pass attends to its own pass).
"""
import math

import torch
import torch.nn.functional as F


def rms_norm(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def l2_norm(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


class Dory2:
    def __init__(self, config, tensors):
        """`tensors`: name -> tensor (any float type; used as float32)."""
        self.c = config
        self.w = {k: v.to(torch.float32) for k, v in tensors.items()}
        self.captures = None

    def linear(self, name, x):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def capture(self, name, x):
        if self.captures is not None:
            self.captures[name] = x.detach().clone()

    def condition(self, k, loops):
        n, most = self.c["loop_conditioning_hidden_size"], self.c["loop_conditioning_max_loops"]

        def embed(value):
            half = n // 2
            f = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float32) / half)
            return torch.cat([torch.cos(value * f * 100.0), torch.sin(value * f * 100.0)])

        x = torch.cat([embed((k + 1) / loops), embed(min(loops, most) / most)])
        return self.linear("model.loop_conditioner.mlp.2", F.silu(self.linear("model.loop_conditioner.mlp.0", x)))

    def attention(self, p, x):
        c, t = self.c, x.shape[0]
        n, kv, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q = self.linear(p + "q_proj", x).view(t, n, d).transpose(0, 1)
        k = self.linear(p + "k_proj", x).view(t, kv, d).transpose(0, 1).repeat_interleave(n // kv, 0)
        v = self.linear(p + "v_proj", x).view(t, kv, d).transpose(0, 1).repeat_interleave(n // kv, 0)
        s = q @ k.transpose(1, 2) / math.sqrt(d)
        s = s.masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), float("-inf"))
        return self.linear(p + "o_proj", (s.softmax(-1) @ v).transpose(0, 1).reshape(t, n * d))

    def delta_product(self, p, x):
        c, t = self.c, x.shape[0]
        hv, dv, hk, dk = (c[k] for k in ("linear_num_value_heads", "linear_value_head_dim",
                                         "linear_num_key_heads", "linear_key_head_dim"))
        m, r = c["linear_num_householder"], c["linear_conv_kernel_dim"]
        # Channels v_0 .. v_{m-1}, k_0 .. k_{m-1}, q through one causal depthwise convolution.
        mixed = torch.cat([self.linear(p + n, x) for n in ("v_proj", "k_proj", "q_proj")], 1)
        conv = F.silu(F.conv1d(F.pad(mixed.T[None], (r - 1, 0)), self.w[p + "conv1d.weight"],
                               groups=mixed.shape[1])[0].T)
        v, k, q = conv.split([m * hv * dv, m * hk * dk, hk * dk], 1)
        v = v.reshape(t, m, hv, dv)
        k = l2_norm(k.reshape(t, m, hk, dk)).repeat_interleave(hv // hk, 2)
        q = l2_norm(q.reshape(t, hk, dk)).repeat_interleave(hv // hk, 1) / math.sqrt(dk)
        beta = torch.sigmoid(self.linear(p + "b_proj", x)).view(t, m, hv)
        decay = torch.exp(-torch.exp(self.w[p + "A_log"]) * F.softplus(self.linear(p + "a_proj", x) + self.w[p + "dt_bias"]))
        state, out = torch.zeros(hv, dv, dk), []
        for i in range(t):
            state = state * decay[i, :, None, None]           # once per token
            for j in range(m):                                # m updates
                error = v[i, j] - torch.einsum("hvk,hk->hv", state, k[i, j])
                state = state + torch.einsum("h,hv,hk->hvk", beta[i, j], error, k[i, j])
            out.append(torch.einsum("hvk,hk->hv", state, q[i]))   # read once
        y = torch.stack(out).reshape(t, hv * dv) * F.silu(self.linear(p + "z_proj", x))
        y = y.view(t, hk, hv * dv // hk)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + c["rms_norm_eps"])
        return self.linear(p + "out_proj", y.reshape(t, hv * dv) * self.w[p + "norm.weight"])

    def layer(self, i, x, cond):
        p, kind = f"model.layers.{i}.", self.c["layer_types"][i]
        u, gate = rms_norm(x, self.w[p + "norm.weight"], self.c["rms_norm_eps"]), 1.0
        if cond is not None:
            l = p + "loop_conditioning."
            u = (1 + self.linear(l + "gamma_head", cond)) * u + self.linear(l + "beta_head", cond)
            gate = 1 + self.linear(l + "gate_head", cond)
            if self.c["loop_adapter_rank"]:
                u = u + self.linear(l + "up_proj", self.linear(l + "adapter_gate", cond) * self.linear(l + "down_proj", u))
        if kind == "mlp":
            y = self.linear(p + "mixer.down_proj", F.relu(self.linear(p + "mixer.up_proj", u)) ** 2)
        elif kind == "full_attention":
            y = self.attention(p + "mixer.", u)
        else:
            y = self.delta_product(p + "mixer.", u)
        return x + gate * y

    @torch.no_grad()
    def __call__(self, ids, loops=None, last=False):
        """Logits [tokens, vocab] ([1, vocab] with `last`)."""
        c = self.c
        loops = loops or c["n_recurrent_loops"]
        a, r = c["n_input_layers"], c["n_recurrent_layers"]
        h = self.w["model.embed_tokens.weight"][torch.as_tensor(ids)]
        for i in range(a):
            h = self.layer(i, h, None)
        self.capture("input", h)
        state = h
        for k in range(loops):
            cond = self.condition(k, loops)
            x = state + h
            y = x
            if k > 0:
                s = "model.loop_seam."
                y = (1 + self.linear(s + "entry_gamma", cond)) * rms_norm(x, self.w[s + "entry_norm.weight"], c["rms_norm_eps"])
                y = y + self.linear(s + "entry_beta", cond)
                if c["loop_input_mixing"]:
                    y = y + self.linear(s + "input_mix", cond) * h
            for i in range(a, a + r):
                y = self.layer(i, y, cond)
            u = torch.sigmoid(self.linear("model.state_update.proj", x)) * F.softplus(self.w["model.state_update.base_alpha_raw"])
            new = state + u * (y - state)
            state = state + ((1.0 if k == 0 else 0.0) + self.linear("model.loop_seam.exit_gate", cond)) * (new - state)
            self.capture(f"loop{k}", state)
        for i in range(a + r, c["num_hidden_layers"]):
            state = self.layer(i, state, cond)
        x = rms_norm(state[-1:] if last else state, self.w["model.norm_f.weight"], c["rms_norm_eps"])
        return self.linear("lm_head" if "lm_head.weight" in self.w else "model.embed_tokens", x)
