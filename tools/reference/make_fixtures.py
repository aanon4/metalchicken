#!/usr/bin/env python3
"""Generate reference fixtures for MetalChicken tests with HF transformers.

Writes to Tests/MetalChickenTests/Fixtures/reference/<name>/:
  manifest.json        what was run (versions, prompt, tensor list, notes)
  forward.safetensors  input ids and every captured activation (float32)
  tokenizer_cases.json (real tokenizers only) text -> ids -> decoded

Usage (from the repo root, after tools/fetch_models.sh):
  .venv/bin/python tools/reference/make_fixtures.py

Models:
  tinydeepseekv3-3m  the real tiny model in Models/ (trained, F32)
  synthetic-mla      a random DeepseekV3 generated here with dims chosen to
                     cover paths the tiny model does not: no q_lora, YaRN rope,
                     grouped top-2 routing, BF16 weights. Its weights are
                     written to Fixtures/models/synthetic-mla/ and committed.
"""
import json
import math
import sys
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, DeepseekV3Config, DeepseekV3ForCausalLM

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "Tests" / "MetalChickenTests" / "Fixtures"
MODELS = ROOT / "Models"

TOKENIZER_CASES = [
    "Once upon a time, there was a little girl named Lily.",
    "Hello world",
    " leading space",
    "trailing space ",
    "double  space and   triple",
    "line one\nline two\n\nline four",
    "tabs\tand\r\nwindows newlines",
    "don't you'll we're I'm they've he'd it's",
    "Numbers: 0 7 42 3.14159 1,000,000 2026-12-22",
    "Punctuation!!! ??? ... --- (parens) [brackets] {braces} \"quotes\"",
    "Caf\u00e9 na\u00efve \u00fcber se\u00f1or",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8 and \u4e2d\u6587",
    "emoji \U0001F600\U0001F680 and \u2764\ufe0f",
    "<s>special tokens</s> inline<|im_start|>user",
    "<s><s></s>",
    "",
    "   ",
    "\n",
    "a",
    "The quick brown fox jumps over the lazy dog. " * 3,
]


def capture_forward(model, input_ids):
    """Runs a forward pass, returning {name: float32 tensor} of activations."""
    caps = {}
    hooks = []

    def save(name, t):
        caps[name] = t.detach().to(torch.float32).reshape(-1, t.shape[-1]).contiguous().clone()

    def hook_out(name):
        def fn(_m, _inp, out):
            save(name, out[0] if isinstance(out, tuple) else out)
        return fn

    def hook_in_out(name):
        def fn(_m, inp, out):
            save(name + ".input", inp[0])
            save(name + ".output", out[0] if isinstance(out, tuple) else out)
        return fn

    m = model.model
    hooks.append(m.embed_tokens.register_forward_hook(hook_out("embed")))
    for i, layer in enumerate(m.layers):
        p = f"layers.{i}"
        hooks.append(layer.register_forward_hook(hook_in_out(p)))
        hooks.append(layer.input_layernorm.register_forward_hook(hook_out(p + ".attn_norm")))
        hooks.append(layer.self_attn.register_forward_hook(hook_out(p + ".attn_out")))
        hooks.append(layer.post_attention_layernorm.register_forward_hook(hook_out(p + ".ffn_norm")))
        hooks.append(layer.mlp.register_forward_hook(hook_out(p + ".ffn_out")))
        # Leaf projections and norms inside attention (MLA internals).
        for name, sub in layer.self_attn.named_children():
            if isinstance(sub, torch.nn.Linear) or "norm" in name:
                hooks.append(sub.register_forward_hook(hook_out(f"{p}.self_attn.{name}")))
        gate = getattr(layer.mlp, "gate", None)
        if gate is not None:
            def gate_hook(_m, _inp, out, p=p):
                logits, weights, indices = out
                save(p + ".router.logits", logits)
                # topk is unsorted in transformers; sort by expert index so the
                # fixture is canonical (our router may order differently).
                order = indices.argsort(dim=-1)
                save(p + ".router.indices", indices.gather(-1, order).to(torch.float32))
                save(p + ".router.weights", weights.gather(-1, order))
            hooks.append(gate.register_forward_hook(gate_hook))
        if hasattr(layer.mlp, "shared_experts"):
            hooks.append(layer.mlp.shared_experts.register_forward_hook(hook_out(p + ".shared_out")))
    hooks.append(m.norm.register_forward_hook(hook_out("final_norm")))

    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False)
    for h in hooks:
        h.remove()
    caps["logits"] = out.logits[0].to(torch.float32).contiguous()
    caps["rope.inv_freq"] = m.rotary_emb.inv_freq.detach().to(torch.float32).reshape(1, -1).contiguous()
    return caps


def write_reference(name, model, input_ids, extra_manifest):
    out_dir = FIXTURES / "reference" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    caps = capture_forward(model, input_ids)
    tensors = {"input_ids": input_ids[0].to(torch.int32).contiguous()}
    tensors.update(caps)
    save_file(tensors, str(out_dir / "forward.safetensors"), metadata={"generator": "make_fixtures.py"})
    m = model.model
    manifest = {
        "model": name,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "compute_dtype": "float32",
        "input_ids": input_ids[0].tolist(),
        "rope_attention_scaling": float(m.rotary_emb.attention_scaling),
        "attention_scaling": float(m.layers[0].self_attn.scaling),
        "tensors": {k: list(v.shape) for k, v in sorted(tensors.items())},
        "notes": [
            "Activations are reshaped to [tokens, features] (batch 1).",
            "router.indices/weights are sorted by expert index per token.",
            "self_attn.* entries are outputs of the named Linear/RMSNorm submodules.",
            "Interleaved rope: transformers outputs rotated pairs de-interleaved "
            "(evens then odds); q.k is unaffected.",
        ],
    }
    manifest.update(extra_manifest)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out_dir} ({len(tensors)} tensors)")


def tiny_model():
    path = MODELS / "tinydeepseekv3-3m" / "hf"
    if not path.exists():
        sys.exit(f"missing {path}: run tools/fetch_models.sh tiny")
    tok = AutoTokenizer.from_pretrained(path)
    cases = []
    for text in TOKENIZER_CASES:
        ids = tok.encode(text, add_special_tokens=False)
        cases.append({
            "text": text,
            "ids": ids,
            "decoded": tok.decode(ids, skip_special_tokens=False),
            "decoded_skip_special": tok.decode(ids, skip_special_tokens=True),
        })
    out_dir = FIXTURES / "reference" / "tinydeepseekv3-3m"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer_cases.json").write_text(
        json.dumps({"bos_token_id": tok.bos_token_id, "eos_token_id": tok.eos_token_id, "cases": cases},
                   indent=1, ensure_ascii=False) + "\n")

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.eval()
    prompt = "Once upon a time, there was a little"
    ids = [tok.bos_token_id] + tok.encode(prompt, add_special_tokens=False)
    write_reference("tinydeepseekv3-3m", model, torch.tensor([ids]),
                    {"prompt": prompt, "prompt_prefixed_with_bos": True})


def synthetic_model():
    cfg = DeepseekV3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.0,
        q_lora_rank=None,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        max_position_embeddings=256,
        rope_interleave=True,
        rope_parameters={
            "rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0,
            "original_max_position_embeddings": 64, "beta_fast": 32.0, "beta_slow": 1.0,
            "mscale": 1.0, "mscale_all_dim": 1.0,
        },
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    torch.manual_seed(1234)
    model = DeepseekV3ForCausalLM(cfg).to(torch.float32)
    # Re-initialise so activations have useful magnitude and router scores are
    # well separated (default init gives near-ties). Round to bf16 so the
    # stored BF16 weights and the float32 reference agree exactly.
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() == 1:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
        for layer in model.model.layers:
            gate = getattr(layer.mlp, "gate", None)
            if gate is not None:
                b = 0.05 * torch.randn_like(gate.e_score_correction_bias)
                gate.e_score_correction_bias.copy_(b.to(torch.bfloat16).to(torch.float32))
    model.eval()

    out = FIXTURES / "models" / "synthetic-mla"
    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    model.to(torch.float32)
    # Reload from disk so the reference reflects exactly what was saved.
    model = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(2, cfg.vocab_size, (1, 12), generator=g)
    write_reference("synthetic-mla", model, ids, {"prompt": None, "prompt_prefixed_with_bos": False})


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    tiny_model()
    synthetic_model()
