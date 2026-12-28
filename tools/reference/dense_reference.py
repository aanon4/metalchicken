#!/usr/bin/env python3
"""Reference outputs for a real dense model (Llama-shaped family) from
transformers' built-in classes in float32 (no remote code).

Usage (from the repo root; run with -I, paths as arguments):
  .venv/bin/python -I tools/reference/dense_reference.py MODEL_DIR OUT_DIR [--int4 CONVERTED_DIR] [--bos] [--long] [--cross N]
  .venv/bin/python -I tools/reference/dense_reference.py --layerwise CONVERTED_DIR OUT_DIR [--bos] [--long]

With --int4, every Linear that quantize_int4.py stored int4 in
CONVERTED_DIR (`<p>.weight_packed` / `weight_scale`) replaces MODEL_DIR's
weight, dequantised exactly to float32 (decoded here, independently of the
converter); an int4 lm_head unties a tied head.

Writes OUT_DIR/reference.json: the prompt's token ids, the last token's
logits (full vocabulary), 16 greedy tokens by full recomputation with the
top-1 / top-2 margins, and tokenizer cases (text -> ids without special
tokens, from transformers' AutoTokenizer).

--layerwise is for models too big for float32 in memory (Qwen3-30B-A3B):
the model is built on the meta device and each decoder layer's weights
are loaded just before it runs and dropped after it (as
moonlight_reference.py), BF16 -> float32 and int4 dequantised exactly;
per-expert weights (`experts.J.gate_proj` / `up_proj` / `down_proj`, or
Mixtral's `block_sparse_moe.experts.J.w1` / `w3` / `w2`) are stacked into
transformers' fused `experts.gate_up_proj` / `down_proj`.
gpt-oss: interleaved gate / up columns, transposed, with biases; MXFP4
experts (our FP4 layout) decoded exactly. The tokenizer
comes from CONVERTED_DIR.

--bos starts the prompts with the BOS token (Gemma expects it). --long
adds `long_prompt_ids` (a prompt of ~700 tokens, past a 512-token sliding
window) and `long_last_logits`. --cross N adds `cross_prompt_ids` (N - 8
tokens), `cross_generated` (16 greedy tokens decoded one at a time with the
KV cache: positions N - 8 .. N + 7, past longrope's switch at N) and
`cross_last_logits` (the step that chose the last one), with longrope's
long factors at every position (the engine's rule for a session whose
context passes the switch; transformers alone would mix the sets).
"""
import json
import sys
from pathlib import Path

import os
os.environ["USE_HUB_KERNELS"] = "NO"   # never fetch compiled kernels from the Hub
import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

TOKENIZER_CASES = [
    "Hello world",
    " leading space and trailing ",
    "double  space,\ttab\nnewline\n\n\nmore",
    "第１０章と第２０章 MenuItem DateTime.Now",
    "Cafe\u0301 vs Café, ﬁne ligature, Å (A + ring) and Å (angstrom)",
    "Numbers 1234567 and 3.14159, emoji 👍🏽 and code: def f(x): return x**2",
    "<|im_start|>user\nHi<|im_end|>",
]
PROMPT = "The three primary colors of light are"


def dequantize_int4(packed, scale, out, inn):
    """compressed-tensors pack-quantized: value k of each int32 word at bits 4k, q + 8."""
    words = packed.to(torch.int64) & 0xFFFFFFFF
    q = torch.stack([((words >> (4 * k)) & 0xF) - 8 for k in range(8)], dim=2).reshape(out, inn)
    group = inn // scale.shape[1]
    return q.to(torch.float32) * scale.to(torch.float32).repeat_interleave(group, dim=1)


def dequantize_fp4(packed, scale, out, inn):
    """Our MXFP4 experts: e2m1 code k of each int32 word at bits 4k, times the BF16 scale."""
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    words = packed.to(torch.int64) & 0xFFFFFFFF
    codes = torch.stack([(words >> (4 * k)) & 0xF for k in range(8)], dim=2).reshape(out, inn)
    group = inn // scale.shape[1]
    return lut[codes] * scale.to(torch.float32).repeat_interleave(group, dim=1)


def load_int4(model, converted):
    tensors = {}
    for f in sorted(Path(converted).glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as fh:
            for n in fh.keys():
                if n.endswith((".weight_packed", ".weight_scale")):
                    tensors[n] = fh.get_tensor(n)
    params = dict(model.named_parameters())
    replaced = 0
    for n in [k for k in tensors if k.endswith(".weight_packed")]:
        base = n[: -len("_packed")]
        if base == "lm_head.weight":
            w = model.lm_head.weight
            model.lm_head.weight = torch.nn.Parameter(
                dequantize_int4(tensors[n], tensors[base + "_scale"], *w.shape))   # unties a tied head
        else:
            p = params[base]
            with torch.no_grad():
                p.copy_(dequantize_int4(tensors[n], tensors[base + "_scale"], *p.shape))
        replaced += 1
    print(f"replaced {replaced} weights with their int4 values")


class LazyWeights:
    """Tensors of a (converted) checkpoint by name, read on demand."""

    def __init__(self, directory):
        self.dir = Path(directory)
        index = self.dir / "model.safetensors.index.json"
        if index.exists():
            self.map = json.loads(index.read_text())["weight_map"]
        else:
            self.map = {}
            for f in sorted(self.dir.glob("*.safetensors")):
                with safe_open(str(f), framework="pt") as fh:
                    self.map.update({k: f.name for k in fh.keys()})
        self.files = {}
        # MXFP4 experts (quantize_int4.py, gpt-oss): every packed tensor is e2m1 codes.
        q = json.loads((self.dir / "config.json").read_text()).get("quantization_config") or {}
        self.fp4 = any(g.get("format") == "mxfp4-bf16-pack-quantized" for g in (q.get("config_groups") or {}).values())

    def _stored(self, name):
        """The checkpoint's name: Nemotron-H stores `model.` as `backbone.`
        (transformers renames it on load)."""
        if name.startswith("model.") and name not in self.map and name + "_packed" not in self.map:
            alt = "backbone." + name[len("model."):]
            if alt in self.map or alt + "_packed" in self.map:
                return alt
        return name

    def has(self, name):
        name = self._stored(name)
        return name in self.map or name + "_packed" in self.map

    def float(self, name):
        """name's weight in float32: stored float, or int4 decoded."""
        name = self._stored(name)
        if name in self.map:
            return self._get(name).to(torch.float32)
        packed = self._get(name + "_packed")
        out, inn = self._get(name + "_shape").tolist()
        if self.fp4:
            return dequantize_fp4(packed, self._get(name + "_scale"), out, inn)
        return dequantize_int4(packed, self._get(name + "_scale"), out, inn)

    def _get(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(str(self.dir / f), framework="pt")
        return self.files[f].get_tensor(name)


EXPERT_NAMES = [("mlp.experts.{}.", "gate_proj", "up_proj", "down_proj"),
                ("block_sparse_moe.experts.{}.", "w1", "w3", "w2"),
                ("block_sparse_moe.experts.{}.", "gate_proj", "up_proj", "down_proj")]   # Granite, converted
# Checkpoint names transformers renames on load (Granite MoE: conversion_mapping.py).
RENAMED = [("block_sparse_moe.experts.gate_up_proj", "block_sparse_moe.input_linear.weight"),
           ("block_sparse_moe.experts.down_proj", "block_sparse_moe.output_linear.weight"),
           ("block_sparse_moe.router.weight", "block_sparse_moe.router.layer.weight")]


def gpt_oss_expert(w, base, key, e):
    """gpt-oss's fused expert tensor `key` (experts.gate_up_proj [E, H, 2I] with
    gate / up columns interleaved, its bias [E, 2I], down_proj [E, I, H], its
    bias [E, H]) from quantize_int4.py's per-expert tensors under base."""
    def one(j, m, part):
        return w.float(f"{base}mlp.experts.{j}.{m}.{part}")
    if key.endswith("gate_up_proj") or key.endswith("gate_up_proj_bias"):
        part = "bias" if key.endswith("_bias") else "weight"
        out = []
        for j in range(e):
            g, u = one(j, "gate_proj", part), one(j, "up_proj", part)
            t = torch.empty(g.shape[0] * 2, *g.shape[1:])
            t[0::2], t[1::2] = g, u                       # rows: [2I, H] or [2I]
            out.append(t.T if part == "weight" else t)
        return torch.stack(out)
    part = "bias" if key.endswith("_bias") else "weight"
    return torch.stack([one(j, "down_proj", part).T if part == "weight" else one(j, "down_proj", part)
                        for j in range(e)])


def module_state(w, prefix, module):
    """The weights module (on the meta device) expects, from checkpoint names under prefix."""
    sd = {}
    gpt_oss = type(module).__name__.startswith("GptOss")
    for key, ref in module.state_dict().items():
        name = prefix + key
        if gpt_oss and ".experts." in name and not w.has(name):
            sd[key] = gpt_oss_expert(w, prefix, key, ref.shape[0])
        elif w.has(name):
            sd[key] = w.float(name)
        elif w.has(name.replace(".mlp.", ".block_sparse_moe.")):
            sd[key] = w.float(name.replace(".mlp.", ".block_sparse_moe."))
        elif (key.endswith("experts.up_proj") or key.endswith("experts.down_proj")) \
                and w.has(prefix + key[: -len("up_proj" if key.endswith("up_proj") else "down_proj")] + "0.up_proj.weight"):
            # Nemotron-H: ungated experts, per expert in the checkpoint
            # (<p>.experts.J.{up,down}_proj), [E, out, in] in transformers.
            part = "up_proj" if key.endswith("up_proj") else "down_proj"
            base = prefix + key[: -len(part)]
            sd[key] = torch.stack([w.float(f"{base}{j}.{part}.weight") for j in range(ref.shape[0])])
        elif any(key == a and w.has(prefix + b) for a, b in RENAMED):
            sd[key] = w.float(prefix + next(b for a, b in RENAMED if key == a))
        elif key.endswith("experts.gate_up_proj") or key.endswith("experts.down_proj"):
            base = prefix + key[: -len("experts.gate_up_proj" if "gate_up" in key else "experts.down_proj")]
            base = base[: -len("block_sparse_moe." if base.endswith("block_sparse_moe.") else "mlp.")]
            for pat, g, u, d in EXPERT_NAMES:
                if w.has(base + pat.format(0) + g + ".weight"):
                    break
            else:
                raise KeyError(f"no experts for {prefix + key}")
            e = ref.shape[0]
            if "gate_up" in key:
                sd[key] = torch.stack([torch.cat([w.float(base + pat.format(j) + g + ".weight"),
                                                  w.float(base + pat.format(j) + u + ".weight")]) for j in range(e)])
            else:
                sd[key] = torch.stack([w.float(base + pat.format(j) + d + ".weight") for j in range(e)])
        else:
            raise KeyError(f"{name} not in the checkpoint")
        assert sd[key].shape == ref.shape, (name, sd[key].shape, ref.shape)
    return sd


def model_class(cfg):
    """transformers' causal LM class for the config, or (a multimodal
    checkpoint whose text decoder has none: Muse Glimmer) its image-text
    class, run on text only."""
    from transformers import AutoModelForImageTextToText
    if type(cfg) in AutoModelForCausalLM._model_mapping:
        return AutoModelForCausalLM
    return AutoModelForImageTextToText


def decoder(model):
    """The module holding the decoder layers, and their weight prefix."""
    lm = getattr(model.model, "language_model", None)
    return (lm, "model.language_model.") if lm is not None else (model.model, "model.")


# A wrapper's other sub-models (vision): never run on text, not converted.
OTHER = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")


def layerwise_model(directory):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(directory, trust_remote_code=False)
    cfg.quantization_config = None
    if hasattr(cfg, "__dict__"):
        cfg.__dict__.pop("quantization_config", None)
    with torch.device("meta"):
        model = model_class(cfg).from_config(cfg, trust_remote_code=False)
    model.eval()
    w = LazyWeights(directory)
    dec, root = decoder(model)
    layers = dec.layers
    top = {}
    for key, ref in model.state_dict().items():
        if key.startswith(root + "layers.") or key.startswith(OTHER):
            continue
        if key == "lm_head.weight" and not w.has(key):
            continue   # tied: set below
        top[key] = w.float(key)
    missing, unexpected = model.load_state_dict(top, strict=False, assign=True)
    assert not unexpected, unexpected
    assert all(k.startswith(root + "layers.") or k.startswith(OTHER) or k == "lm_head.weight" for k in missing), missing
    if "lm_head.weight" not in top:
        model.lm_head.weight = dec.embed_tokens.weight
    text_cfg = getattr(cfg, "text_config", None) or cfg
    for name, mod in list(dec.named_children()):
        if "rotary" in name:   # computed buffers, not stored
            setattr(dec, name, type(mod)(config=text_cfg))

    def load(layer, _args, i):
        layer.load_state_dict(module_state(w, f"{root}layers.{i}.", layer), strict=True, assign=True)

    def unload(layer, _args, _out):
        layer.to("meta")   # returns None: a hook's return value replaces the output

    for i, layer in enumerate(layers):
        layer.register_forward_pre_hook(lambda m, a, i=i: load(m, a, i))
        layer.register_forward_hook(unload)
    return model


LONG_TEXT = ("In the village by the river, every morning began with the miller opening the sluice gate, "
             "and the wheel turning slowly as the water found its way through. ")


def main(model_dir, out_dir, int4=None, bos=False, long=False, layerwise=False, cross=None):
    torch.set_grad_enabled(False)
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    if layerwise:
        model = layerwise_model(model_dir)
    else:
        from transformers import AutoConfig
        auto = model_class(AutoConfig.from_pretrained(model_dir, trust_remote_code=False))
        model = auto.from_pretrained(model_dir, dtype=torch.float32, trust_remote_code=False)
    if int4:
        load_int4(model, int4)
    model.eval()
    lead = [tok.bos_token_id] if bos else []
    ids = lead + tok.encode(PROMPT, add_special_tokens=False)
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].to(torch.float32)
    seq, gen, margins = list(ids), [], []
    with torch.inference_mode():
        for _ in range(16):
            last = model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].to(torch.float32)
            top = torch.topk(last, 2)
            gen.append(int(top.indices[0]))
            margins.append(float(top.values[0] - top.values[1]))
            seq.append(gen[-1])
    extra = {}
    if long:
        long_ids = lead + tok.encode(LONG_TEXT * 24 + PROMPT, add_special_tokens=False)
        with torch.inference_mode():
            extra["long_last_logits"] = model(input_ids=torch.tensor([long_ids]),
                                              use_cache=False).logits[0, -1].to(torch.float32).tolist()
        extra["long_prompt_ids"] = long_ids
        print(f"long prompt: {len(long_ids)} tokens")
    if cross:
        from transformers import DynamicCache
        if model.config.rope_parameters.get("rope_type") == "longrope":
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
            rot = model.model.rotary_emb
            orig = model.config.rope_parameters["original_max_position_embeddings"]
            long_freq, _ = ROPE_INIT_FUNCTIONS["longrope"](model.config, None, seq_len=orig + 1)
            rot.original_inv_freq = long_freq.clone()
            rot.inv_freq.copy_(long_freq)
        text = LONG_TEXT
        while len(tok.encode(text, add_special_tokens=False)) < cross:
            text += LONG_TEXT
        cross_ids = (lead + tok.encode(text, add_special_tokens=False))[:cross - 8]
        cache, x, pos, gen_c, margins_c = DynamicCache(config=model.config), torch.tensor([cross_ids]), 0, [], []
        with torch.inference_mode():
            for _ in range(16):
                last = model(input_ids=x, past_key_values=cache, use_cache=True,
                             position_ids=torch.arange(pos, pos + x.shape[1])[None]).logits[0, -1].to(torch.float32)
                pos += x.shape[1]
                top = torch.topk(last, 2)
                gen_c.append(int(top.indices[0]))
                margins_c.append(float(top.values[0] - top.values[1]))
                x = torch.tensor([[gen_c[-1]]])
        extra.update(cross_prompt_ids=cross_ids, cross_generated=gen_c, cross_margins=margins_c,
                     cross_last_logits=last.tolist())
        print(f"cross: {len(cross_ids)} prompt tokens, {tok.decode(gen_c)!r} (min margin {min(margins_c):.4g})")
    cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False)} for t in TOKENIZER_CASES]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reference.json").write_text(json.dumps({
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "prompt": PROMPT,
        "prompt_ids": ids,
        "last_logits": logits.tolist(),
        "generated": gen,
        "margins": margins,
        "text": tok.decode(gen),
        "tokenizer_cases": cases,
        **extra,
    }, ensure_ascii=False) + "\n")
    print(f"wrote {out_dir / 'reference.json'}: {tok.decode(gen)!r} (min margin {min(margins):.4g})")


if __name__ == "__main__":
    a = sys.argv[1:]
    flags = {f for f in ("--bos", "--long", "--layerwise") if f in a}
    a = [x for x in a if x not in flags]
    cross = None
    if "--cross" in a:
        i = a.index("--cross")
        cross = int(a[i + 1])
        del a[i:i + 2]
    kw = {"bos": "--bos" in flags, "long": "--long" in flags, "layerwise": "--layerwise" in flags, "cross": cross}
    if kw["layerwise"] and len(a) != 2:
        sys.exit(__doc__)
    if len(a) == 4 and a[2] == "--int4":
        main(a[0], a[1], a[3], **kw)
    elif len(a) == 2:
        main(a[0], a[1], **kw)
    else:
        sys.exit(__doc__)
