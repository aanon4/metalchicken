"""Tiny random block drafts for the test models: Tests/.../Fixtures/drafts/<name>/
{config.json, model.safetensors (BF16)} and Fixtures/reference/<name>-draft/{draft.safetensors, draft.json}.

.venv/bin/python -I tools/reference/dflash2_fixtures.py
The rows they read come from the test models' recorded activations (transformers).
"""
import importlib.util
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("dflash2_model", os.path.join(HERE, "dflash2_model.py"))
dflash2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dflash2)
FIXTURES = os.path.join(HERE, "../../Tests/MetalChickenTests/Fixtures")

# name: main model, activations read, how (dflash_config.target_hidden_reduction), ids, causal,
# window, block, convolution taps, selector rank, heads, KV heads, head dim
CASES = {
    # Qwen4's way: the normed mix that enters the next layer's mixer.
    "qwen4": ("synthetic-qwen4", "layers.{next}.attn_in", "next_layer_mix", [0, 2, 3], True, 2048, 8, 2, 8, 4, 2, 32),
    # The mean of the streams; a window shorter than the text.
    "qwen4-mean": ("synthetic-qwen4", "streams.{next}", "stream_mean", [1, 3], True, 20, 8, 2, 8, 4, 2, 32),
    # One residual stream, every row of the block sees all of it.
    "llama": ("synthetic-llama", "layers.{id}.output", "none", [0, 1], False, 2048, 6, 2, 8, 4, 1, 16),
    # Neither convolutions nor a selector.
    "llama-plain": ("synthetic-llama", "layers.{id}.output", "none", [0, 1], True, 2048, 4, 0, 0, 2, 2, 32),
    # Heads as wide as real drafts', for the attention kernels on the neural accelerators.
    "qwen4-wide": ("synthetic-qwen4", "layers.{next}.attn_in", "next_layer_mix", [0, 2, 3], True, 20, 8, 2, 8, 8, 1, 64),
    "llama-wide": ("synthetic-llama", "layers.{id}.output", "none", [0, 1], False, 2048, 6, 2, 8, 16, 2, 64),
    # As the first DFlash drafts (gpt-oss-20b's): biases, YaRN, no window, neither convolutions nor a selector.
    "llama-first-wide": ("synthetic-llama", "layers.{id}.output", "none", [0, 1], None, None, 8, 0, 0, 16, 2, 64),
}


def make(name, seed):
    main, activation, reduction, ids, causal, window, block, taps, rank, heads, kv, dim = CASES[name]
    out = os.path.join(FIXTURES, "drafts", name)
    os.makedirs(out, exist_ok=True)
    mc = json.load(open(os.path.join(FIXTURES, "models", main, "config.json")))
    h, vocab, inter, layers, group = mc["hidden_size"], mc["vocab_size"], 96, 2, 16
    g = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=None):
        return (torch.randn(*shape, generator=g) * (scale or shape[-1] ** -0.5)).to(torch.bfloat16)

    def ones(n):
        return (1 + 0.2 * torch.randn(n, generator=g)).to(torch.bfloat16)

    w = {"fc.weight": rand(h, len(ids) * h), "hidden_norm.weight": ones(h), "norm.weight": ones(h)}
    for l in range(layers):
        p = f"layers.{l}."
        for n in ("input_layernorm", "post_attention_layernorm"):
            w[p + n + ".weight"] = ones(h)
        for n, rows in (("q", heads), ("k", kv), ("v", kv)):
            w[f"{p}self_attn.{n}_proj.weight"] = rand(rows * dim, h, scale=1.5 * h ** -0.5)
        w[p + "self_attn.o_proj.weight"] = rand(h, heads * dim)
        if window is None:
            for n, size in (("q", heads * dim), ("k", kv * dim), ("v", kv * dim), ("o", h)):
                w[f"{p}self_attn.{n}_proj.bias"] = rand(size, scale=0.3)
        w[p + "self_attn.q_norm.weight"], w[p + "self_attn.k_norm.weight"] = ones(dim), ones(dim)
        w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"] = rand(inter, h), rand(inter, h)
        w[p + "mlp.down_proj.weight"] = rand(h, inter)
        for n in ("attention_conv", "mlp_conv") if taps else ():
            base = 0.3 * torch.randn(2, taps, h, generator=g)
            base[:, 0] += 1
            w[f"{p}{n}.base_kernel"] = base.to(torch.bfloat16)
            w[f"{p}{n}.kernel_projection.weight"] = rand(2 * taps * (h // group), h, scale=0.3 * h ** -0.5)
    if rank:
        s = "candidate_selector."
        w[s + "hidden_projection.weight"] = rand(rank, h)
        w[s + "predecessor_codebook"], w[s + "successor_codebook"] = rand(vocab, rank, scale=1), rand(vocab, rank, scale=0.5)
    save_file(w, os.path.join(out, "model.safetensors"))
    config = {
        "architectures": ["DFlash2DraftModel"], "hidden_size": h, "vocab_size": vocab, "num_hidden_layers": layers,
        "intermediate_size": inter, "hidden_act": "silu", "rms_norm_eps": 1e-6, "num_attention_heads": heads,
        "num_key_value_heads": kv, "head_dim": dim, "attention_bias": False, "is_causal": causal, "sliding_window": window,
        "rope_theta": 10000, "torch_dtype": "bfloat16",
        "dflash_config": {"block_size": block, "target_layer_ids": ids, "mask_token_id": vocab - 1, "conv_kernel_size": taps,
                          "conv_group_size": group, "selector_rank": rank, "selector_top_k": 6 if rank else 0,
                          "target_hidden_reduction": reduction},
    }
    if window is None:
        config.update(architectures=["DFlashDraftModel"], attention_bias=True, sliding_window=None, use_sliding_window=False, block_size=block,
                      layer_types=["full_attention"] * layers, max_position_embeddings=512,
                      rope_scaling={"rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0, "beta_slow": 1.0,
                                    "original_max_position_embeddings": 16, "truncate": False},
                      dflash_config={"target_layer_ids": ids, "mask_token_id": vocab - 1})
        del config["is_causal"]
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=1)

    with safe_open(os.path.join(FIXTURES, "reference", main, "forward.safetensors"), "pt") as f:
        def rows(i):
            if activation.startswith("streams"):
                x = f.get_tensor(f"layers.{i}.output").float()
                return x.view(len(x), -1, h).mean(1)
            return f.get_tensor(activation.format(id=i, next=i + 1)).float()
        read = torch.cat([rows(i) for i in ids], -1)
        text = f.get_tensor("input_ids").tolist()
    d = dflash2.BlockDraft(out)
    names = {}
    mdir = os.path.join(FIXTURES, "models", main)
    for file in sorted(os.listdir(mdir)):
        if file.endswith(".safetensors"):
            with safe_open(os.path.join(mdir, file), "pt") as f:
                for k in f.keys():
                    if k.endswith("embed_tokens.weight") or k == "lm_head.weight":
                        names[k.split(".")[-2]] = f.get_tensor(k).float()
    ctx = d.context(read)
    ref, anchors = {"read": read, "input_ids": torch.tensor(text)}, []
    for a in range(1, len(text)):                      # the draft made when text[a] was just sampled
        e = names["embed_tokens"][torch.tensor([text[a]] + [vocab - 1] * (block - 1))]
        x = d.hidden(e, a, ctx)[1:]
        logits = x @ names["lm_head"].T
        tokens, sure = d.select(x, logits, text[a])
        ref[f"hidden.{a}"] = x.contiguous()
        anchors.append({"anchor": a, "tokens": tokens, "sure": sure})
    ref_dir = os.path.join(FIXTURES, "reference", name + "-draft")
    os.makedirs(ref_dir, exist_ok=True)
    save_file(ref, os.path.join(ref_dir, "draft.safetensors"))
    json.dump({"model": main, "drafts": anchors}, open(os.path.join(ref_dir, "draft.json"), "w"))
    print(name, os.path.getsize(os.path.join(out, "model.safetensors")), anchors[len(anchors) // 2],
          "distinct", len({t for x in anchors for t in x["tokens"]}))


for i, n in enumerate(CASES):       # names: only these
    if len(sys.argv) == 1 or n in sys.argv[1:]:
        make(n, 7001 + i)
