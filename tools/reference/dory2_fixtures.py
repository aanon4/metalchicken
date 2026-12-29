#!/usr/bin/env python3
"""The committed random Dory2 model `Fixtures/models/synthetic-dory2` and its
reference from dory2_model.py (transformers has no class for it).

Usage (from the repo root): .venv/bin/python tools/reference/dory2_fixtures.py

8 layers (2 before the loop, 3 in it, 3 after), 3 loops of at most 4; every
block kind in and out of the loop; value width 128 != hidden 64, so the
grouped norm and the projections cannot be mixed up. forward.safetensors has
the logits at the config's loop count and, as `logits.loopsK`, at 1, 2 and 4.
`synthetic-dory2-int4` is the same model with int4 linears (fitted scales).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from dory2_reference import load

NAME = "synthetic-dory2"
FIXTURES = Path("Tests/MetalChickenTests/Fixtures")
CONFIG = {
    "architectures": ["Dory2ForCausalLM"], "model_type": "dory2", "dtype": "bfloat16", "vocab_size": 256,
    "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 8,
    "layer_types": ["linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
                    "linear_attention", "full_attention", "mlp"],
    "hidden_act": "relu2", "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 24, "rms_norm_eps": 1e-5,
    "linear_num_value_heads": 4, "linear_value_head_dim": 32, "linear_num_key_heads": 2, "linear_key_head_dim": 16,
    "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
    "n_input_layers": 2, "n_recurrent_layers": 3, "n_output_layers": 3, "n_recurrent_loops": 3,
    "loop_conditioning_hidden_size": 16, "loop_conditioning_max_loops": 4, "loop_adapter_rank": 12,
    "loop_input_mixing": True, "max_position_embeddings": 256, "tie_word_embeddings": False,
    "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 0,
}


def tensors(c, seed):
    torch.manual_seed(seed)
    w, h, n, r = {}, c["hidden_size"], c["loop_conditioning_hidden_size"], c["loop_adapter_rank"]

    def linear(name, out, inn, bias=False, scale=1.0):
        w[name + ".weight"] = scale * torch.randn(out, inn) / inn ** 0.5
        if bias:
            w[name + ".bias"] = 0.1 * torch.randn(out)

    def norm(name, dim):
        w[name] = 1 + 0.2 * torch.randn(dim)

    w["model.embed_tokens.weight"] = torch.randn(c["vocab_size"], h)
    linear("lm_head", c["vocab_size"], h, scale=3)
    norm("model.norm_f.weight", h)
    linear("model.loop_conditioner.mlp.0", n, 2 * n, True, 2)
    linear("model.loop_conditioner.mlp.2", n, n, True, 2)
    norm("model.loop_seam.entry_norm.weight", h)
    for k in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
        linear("model.loop_seam." + k, h, n, True)
    w["model.state_update.base_alpha_raw"] = torch.randn(h)
    linear("model.state_update.proj", h, h, True)
    hv, dv, hk, dk, m = (c["linear_" + k] for k in ("num_value_heads", "value_head_dim", "num_key_heads", "key_head_dim",
                                                    "num_householder"))
    for i, kind in enumerate(c["layer_types"]):
        p = f"model.layers.{i}."
        norm(p + "norm.weight", h)
        if i >= c["n_input_layers"]:
            l = p + "loop_conditioning."
            for k in ("gamma_head", "beta_head", "gate_head"):
                linear(l + k, h, n, True)
            linear(l + "adapter_gate", r, n, True)
            linear(l + "down_proj", r, h)
            linear(l + "up_proj", h, r)
        p += "mixer."
        if kind == "mlp":
            linear(p + "up_proj", c["intermediate_size"], h)
            linear(p + "down_proj", h, c["intermediate_size"], scale=0.2)   # relu2 grows over the passes
        elif kind == "full_attention":
            d = c["head_dim"]
            linear(p + "q_proj", c["num_attention_heads"] * d, h)
            linear(p + "k_proj", c["num_key_value_heads"] * d, h)
            linear(p + "v_proj", c["num_key_value_heads"] * d, h)
            linear(p + "o_proj", h, c["num_attention_heads"] * d)
        else:
            linear(p + "z_proj", hv * dv, h)
            linear(p + "v_proj", m * hv * dv, h)
            linear(p + "k_proj", m * hk * dk, h)
            linear(p + "q_proj", hk * dk, h)
            linear(p + "b_proj", m * hv, h)
            linear(p + "a_proj", hv, h)
            w[p + "conv1d.weight"] = 0.6 * torch.randn(m * hv * dv + (m + 1) * hk * dk, 1, c["linear_conv_kernel_dim"])
            w[p + "A_log"] = torch.log(torch.rand(hv) * 2 + 0.5)
            w[p + "dt_bias"] = torch.randn(hv) - 2
            norm(p + "norm.weight", hv * dv)
            linear(p + "out_proj", h, hv * dv)
    return {k: v.to(torch.bfloat16).contiguous() for k, v in w.items()}


def greedy(model, prompt, steps):
    ids, margins = list(prompt), []
    for _ in range(steps):
        top = torch.topk(model(ids, last=True)[0], 2)
        ids.append(int(top.indices[0]))
        margins.append(float(top.values[0] - top.values[1]))
    return ids[len(prompt):], margins


def main(seed):
    dst = FIXTURES / "models" / NAME
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    (dst / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
    save_file(tensors(CONFIG, seed), str(dst / "model.safetensors"), metadata={"format": "pt"})
    return reference(NAME, "bf16 -> float32")


def int4():
    """The same model converted by quantize_int4.py, run on its decoded weights."""
    dst = FIXTURES / "models" / (NAME + "-int4")
    if dst.exists():
        shutil.rmtree(dst)
    subprocess.run([sys.executable, "-I", "tools/quantize_int4.py", "--linears", "--fitted", str(FIXTURES / "models" / NAME), str(dst)],
                   check=True)
    return reference(NAME + "-int4", "int4 linears decoded, the rest bf16 -> float32")


def reference(name, weights):
    dst, out = FIXTURES / "models" / name, FIXTURES / "reference" / name
    out.mkdir(parents=True, exist_ok=True)
    model = load(dst)
    ids = torch.randint(2, CONFIG["vocab_size"], (12,), generator=torch.Generator().manual_seed(77)).tolist()
    model.captures = {}
    caps = {"input_ids": torch.tensor(ids, dtype=torch.int32), "logits": model(ids)}
    caps |= {k: v.contiguous() for k, v in model.captures.items()}
    model.captures = None
    for k in (1, 2, 4):
        caps[f"logits.loops{k}"] = model(ids, k)
    save_file({k: v.contiguous() for k, v in caps.items()}, str(out / "forward.safetensors"),
              metadata={"generator": "dory2_fixtures.py"})
    (out / "manifest.json").write_text(json.dumps({
        "model": name, "transformers_version": transformers.__version__, "torch_version": torch.__version__,
        "compute_dtype": "float32", "input_ids": ids, "rope_attention_scaling": None,
        "attention_scaling": CONFIG["head_dim"] ** -0.5,
        "tensors": {k: list(v.shape) for k, v in sorted(caps.items())},
        "notes": ["From tools/reference/dory2_model.py, not transformers.", "loopK: the state after pass K."],
        "prompt": None, "prompt_prefixed_with_bos": False, "weights": weights}, indent=1) + "\n")
    gen, margins = greedy(model, ids[:6], 32)
    (out / "greedy.json").write_text(json.dumps({"prompt_ids": ids[:6], "generated": gen, "margins": margins}, indent=1) + "\n")
    return gen, min(margins), {k: float(v.abs().max()) for k, v in caps.items()}


if __name__ == "__main__":
    print(main(int(sys.argv[1]) if len(sys.argv) > 1 else 4604))
    print(int4())
