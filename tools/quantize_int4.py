#!/usr/bin/env python3
"""Quantise a checkpoint's routed experts to INT4 in the format Kimi K2 /
K2.6 ship natively (compressed-tensors "pack-quantized", symmetric int4,
group 32, BF16 scales), and a hashed n-gram embedding table (Qwen4) to
symmetric int8 per row. Vision tensors are dropped; every other tensor is
copied as is.

Usage: quantize_int4.py SRC_DIR DST_DIR             whole checkpoint
       quantize_int4.py --shard SRC_FILE DST_DIR    one source file (so a
                                                    huge download can be
                                                    converted file by file)
       quantize_int4.py --finish SRC_DIR DST_DIR    index + config afterwards
       quantize_int4.py --selftest
Every form also takes --bf16: F16 tensors that stay float are written as
BF16 (the engine reads BF16 / F32 / int4, not F16; Bamba-9B ships F16).
Whole conversions and --finish take --source ORG/NAME@REVISION (the hub
repo converted): written to metalchicken.json for MetalChicken's catalog.
--fitted chooses each group's scale for the least squared error (fitted_scales)
instead of max|w| / 7.5.

Every form takes --linears (also quantise the Linears the engine reads as
plain linears: attention q/k/v/o outside MLA models, dense MLP and shared
expert gate/up/down, Gated DeltaNet's in_proj_qkv / in_proj_z / out_proj,
MTP head likewise) and --head (also lm_head; a tied head is written as its
own int4 lm_head and the config untied, the BF16 embedding kept for
lookups). Routers, gates, DeltaNet's b / a projections, indexer, hyper-
connection and MLA projections stay float (hyper-connections int4 broke
Qwen4-35B-A3B: KL 2.3 nats from the float-linear model).

Routed experts come per expert (`<p>.experts.E.{gate,up,down}_proj.weight`,
DeepSeek) or fused (`<p>.experts.gate_up_proj` [E, 2I, H], gate rows first,
and `<p>.experts.down_proj` [E, H, I], Qwen4 as published; Granite MoE's
`<p>.block_sparse_moe.input_linear.weight` / `output_linear.weight`, the
same layout); all are written per expert (Granite's as
`<p>.block_sparse_moe.experts.E.{gate,up,down}_proj`). Per quantised Linear `<p>.weight` [out, in] the output holds
  <p>.weight_packed  I32  [out, in/8]   8 values per word, value k of a word
                                        at bits 4k..4k+3 (low nibble first),
                                        each stored as q+8 (q in -8..7)
  <p>.weight_scale   BF16 [out, in/32]  scale = max|w| / 7.5 over the group
  <p>.weight_shape   I32  [2]           [out, in]
and dequantises as w = q * scale (= (nibble - 8) * scale). This mirrors
compressed_tensors' pack_to_int32 and symmetric min-max scale (checked
against compressed-tensors 0.21.0 source and K2.6's shard headers).
By default which tensors are quantised follows K2.6's `ignore` list: only
routed experts (attention, shared experts, dense MLPs, router, head stay
float); --linears / --head widen it (above).

gpt-oss (model_type gpt_oss) stores its experts fused and transposed:
`<p>.experts.gate_up_proj` [E, H, 2I] (gate and up columns interleaved,
gate first), `down_proj` [E, I, H], each with a `_bias` ([E, 2I] / [E, H]);
they are written per expert like the others (int4), with the biases split
to `<p>.experts.J.{gate,up,down}_proj.bias` (kept float). OpenAI's MXFP4
checkpoints store instead `<p>.experts.gate_up_proj_blocks` [E, 2I, in/32,
16] U8 (e2m1 codes, the low nibble first: element 2b of a group in byte b's
low nibble) and `_scales` [E, 2I, in/32] U8 (e8m0: 2^(s - 127)), rows in
[out, in] order, gate and up rows interleaved; those are rewritten exactly,
not requantised: the code bytes become `weight_packed` I32 [out, in/8] (the
same nibble order as int4), the scales BF16 2^(s - 127) (exact), under a
config group of format "mxfp4-bf16-pack-quantized" (weights type "float").
--linears / --head are refused for MXFP4 sources (one 4-bit format per
model).

N-gram table shards `...ngram_embedding.shard_K.weight` [rows, d] become
  ...shard_K.weight  I8 [rows, d + 4]  d values q = round(w / scale), |q| <= 127,
                                       then the bytes of the row's scale, F32
                                       little endian: max|w| / 127
(a lookup reads one place on the SSD; conversions before 2026-12-28 kept the
scales in ...shard_K.weight_scale F32 [rows] beside I8 [rows, d]: the engine
reads both, and `metalchicken convert` rewrites the old layout)
written to separate `ngram-*.safetensors` files: the engine reads the
table on the CPU, and a file holding only table rows is never wrapped
as a GPU buffer. Likewise MTP weights (`mtp.*`) go to `mtp-*` files and the
token embedding to `embed-*` files, so each can stay unmapped when unused
or be read on the CPU, without converting again.
"""
import json
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP = 32
# Per-expert names: <p>.mlp.experts.N.{gate,up,down}_proj, Mixtral's
# <p>.block_sparse_moe.experts.N.{w1,w3,w2}, or Nemotron-H's ungated
# <p>.mixer.experts.N.{up,down}_proj.
ROUTED = re.compile(r"(^|\.)(mlp\.experts\.\d+\.(gate|up|down)_proj|block_sparse_moe\.experts\.\d+\.w[123]"
                    r"|mixer\.experts\.\d+\.(up|down)_proj)\.weight$")
FUSED = re.compile(r"(^|\.)mlp\.experts\.(gate_up_proj|down_proj)$")
GRANITE_FUSED = re.compile(r"(^|\.)block_sparse_moe\.(input_linear|output_linear)\.weight$")
TABLE = re.compile(r"\.ngram_embedding\.shard_\d+\.weight$")
# Vision encoders (text only): Qwen's visual., Muse Glimmer's tower and adapter.
VISION = re.compile(r"(^|\.)(visual|vision_tower|vision_adapter|vision_projection|multi_modal_projector|mm_projector)\.")
MTP = re.compile(r"^mtp\.")
EMBED = re.compile(r"(^|\.)embed_tokens\.weight$")
# q / k / v / o, and an output gate's own projection (Muse Glimmer).
ATTENTION = re.compile(r"(^|\.)self_attn\.(q|k|v|o|gate)_proj\.weight$")
MLP = re.compile(r"(^|\.)mlp\.(shared_experts?\.)?(gate|up|down)_proj\.weight$")
# Gated DeltaNet's large projections (its b / a projections stay float).
DELTANET = re.compile(r"(^|\.)linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$")
# Dory2's blocks: DeltaProduct, attention and MLP; b / a projections and the
# loop's conditioning stay float.
MIXER = re.compile(r"(^|\.)mixer\.(q|k|v|o|z|out|up|down)_proj\.weight$")
MIXER_TYPES = {"dory2"}
HEAD = re.compile(r"^(language_model\.)?lm_head\.weight$")
DELTANET_PACKED = re.compile(r"(^|\.)linear_attn\.[a-z_]+\.weight_packed$")
DELTANET_FLOAT = "re:.*linear_attn\\.in_proj_(a|b)$"   # ignored when the rest of DeltaNet is int4
MLA_TYPES = {"deepseek_v3", "kimi_k2", "kimi_k25", "deepseek_v2"}
# --linears / --head, and what the source config says (set_options).
OPTIONS = {"linears": False, "head": False, "attention": True, "mixer": False, "fitted": False, "tied": False, "gpt_oss": False, "mxfp4": False,
           "bf16": False}
GPT_OSS = re.compile(r"(^|\.)mlp\.experts\.(gate_up_proj|down_proj)(_bias|_blocks|_scales)?$")
FP4_FORMAT = "mxfp4-bf16-pack-quantized"
COPY_FILES = ["generation_config.json", "tiktoken.model", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
              "special_tokens_map.json"]
# Chat templates we keep for models whose chat format is code, not a template
# (Qwen4: encoding_qwen4.py, translated in Sources/MetalChicken/ChatTemplates/qwen4.jinja).
# Written as chat_template.jinja when the source has no template of its own.
CHAT_TEMPLATES = {"qwen4_moe": "qwen4.jinja", "qwen4_moe_text": "qwen4.jinja"}
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "Sources" / "MetalChicken" / "ChatTemplates"
INT8_ROWS_GROUP = {
    "format": "int-quantized-inline-scale",
    "input_activations": None,
    "output_activations": None,
    "targets": ["re:.*\\.ngram_embedding\\.shard_\\d+$"],
    "weights": {
        "actorder": None, "block_structure": None, "dynamic": False,
        "group_size": None, "num_bits": 8, "observer": "minmax",
        "observer_kwargs": {}, "strategy": "channel", "symmetric": True,
        "type": "int", "scale_dtype": "float32",
    },
}
QUANT_CONFIG = {
    "config_groups": {
        "group_0": {
            "input_activations": None,
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": None, "block_structure": None, "dynamic": False,
                "group_size": GROUP, "num_bits": 4, "observer": "minmax",
                "observer_kwargs": {}, "strategy": "group", "symmetric": True,
                "type": "int",
            },
        }
    },
    "format": "pack-quantized",
    "ignore": [
        "re:.*self_attn.*",
        "re:.*shared_experts.*",
        "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
        "re:.*lm_head.*",
    ],
    "kv_cache_scheme": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}


def tied_head(text: dict, cfg: dict, model_type) -> bool:
    """tie_word_embeddings as written, else the model type's config class
    default (transformers' built-in classes only; Cohere and StarCoder2
    default to tied and older configs omit the key)."""
    for c in (text, cfg):
        if "tie_word_embeddings" in c:
            return bool(c["tie_word_embeddings"])
    try:
        from transformers import CONFIG_MAPPING
        return bool(CONFIG_MAPPING[model_type]().tie_word_embeddings)
    except Exception:
        return False


def set_options(config_dir: Path, linears: bool, head: bool):
    """Records the flags and the source config's facts they depend on."""
    cfg_path = config_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    text = cfg.get("text_config", cfg)
    model_type = text.get("model_type", cfg.get("model_type"))
    mxfp4 = (cfg.get("quantization_config") or {}).get("quant_method") == "mxfp4"
    if mxfp4 and (linears or head):
        sys.exit("--linears / --head: not for MXFP4 checkpoints (their experts stay FP4)")
    OPTIONS.update(linears=linears, head=head,
                   attention=model_type not in MLA_TYPES, mixer=model_type in MIXER_TYPES,
                   tied=tied_head(text, cfg, model_type),
                   gpt_oss=model_type == "gpt_oss", mxfp4=mxfp4)


def fitted_scales(g: torch.Tensor):
    """The scale of each group [..., 32] with the least squared error (--fitted):
    BF16(+-max|w| / d), d = 6.75, 7, ... 12.5; positive first, smaller d first,
    the first of equals. Float64 sums in a fixed order (the Swift converter's)."""
    m, exact = g.abs().amax(dim=2), g.double()
    best, least = torch.zeros_like(m), torch.full_like(m, float("inf"), dtype=torch.float64)
    for sign in (1, -1):
        for i in range(27, 51):
            scale = (sign * m / (i * 0.25)).to(torch.bfloat16).float()
            s = scale.unsqueeze(2)
            q = torch.where(s != 0, torch.round(g / torch.where(s != 0, s, 1)), 0).clamp(-8, 7)
            e = (q.double() * s.double() - exact) ** 2
            while e.shape[2] > 1:
                e = e[..., :e.shape[2] // 2] + e[..., e.shape[2] // 2:]
            better = e[..., 0] < least
            best, least = torch.where(better, scale, best), torch.where(better, e[..., 0], least)
    return best.to(torch.bfloat16)


def quantize(w: torch.Tensor):
    """w [out, in] -> (packed int32 [out, in/8], scale bf16 [out, in/32])."""
    out, inn = w.shape
    assert inn % GROUP == 0, f"in={inn} not a multiple of {GROUP}"
    g = w.float().reshape(out, inn // GROUP, GROUP)
    scale = fitted_scales(g) if OPTIONS["fitted"] else (g.abs().amax(dim=2) / 7.5).to(torch.bfloat16)
    s = scale.float().unsqueeze(2)
    q = torch.where(s != 0, torch.round(g / torch.where(s != 0, s, 1)), 0).clamp(-8, 7)
    nib = (q.to(torch.int64) + 8).reshape(out, inn // 8, 8)
    shifts = torch.arange(8, dtype=torch.int64) * 4
    words = (nib << shifts).sum(dim=2)                       # 0 .. 2^32-1
    packed = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    return packed.contiguous(), scale.contiguous()


def dequantize(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out, words = packed.shape
    p = packed.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(8, dtype=torch.int64) * 4
    q = ((p.unsqueeze(2) >> shifts) & 0xF) - 8               # [out, words, 8]
    q = q.reshape(out, words * 8).float()
    return q * scale.float().repeat_interleave(GROUP, dim=1)


def selftest():
    # Nibble order: value k of each word at bits 4k (compressed-tensors).
    w = torch.zeros(1, 32)
    w[0, :8] = torch.tensor([-7, -6, 0, 1, 2, 3, 6, 7], dtype=torch.float)
    w[0, 8] = 7.5                                    # group max -> scale 1
    packed, scale = quantize(w)
    assert scale.float()[0, 0].item() == 1.0
    nibbles = [1, 2, 8, 9, 10, 11, 14, 15]
    word0 = sum(n << (4 * k) for k, n in enumerate(nibbles))
    assert (packed[0, 0].item() & 0xFFFFFFFF) == word0, hex(packed[0, 0].item() & 0xFFFFFFFF)
    # 7.5 rounds to 8 (half to even) and clamps to 7; all-zero groups stay 0.
    assert (packed[0, 1].item() & 0xF) == 15
    assert dequantize(*quantize(torch.zeros(2, 64))).abs().max().item() == 0
    assert dequantize(packed, scale)[0, :9].tolist() == [-7, -6, 0, 1, 2, 3, 6, 7, 7]
    # Round trip error is about half a step per group (BF16 scale rounding
    # and the clamp at +7 add at most a few percent of a step).
    torch.manual_seed(0)
    w = torch.randn(64, 256)
    p, s = quantize(w)
    err = (dequantize(p, s) - w).abs().reshape(64, 8, 32).amax(dim=2)
    assert (err <= s.float() * 0.55).all(), (err / s.float()).max()
    # MXFP4 rewrite: codes kept, element 2b in byte b's low nibble; scales exact.
    blocks = torch.zeros(1, 1, 16, dtype=torch.uint8)
    blocks[0, 0, 0] = 0x91          # element 0: code 1 (+0.5); element 1: code 9 (-0.5)
    blocks[0, 0, 1] = 0x7F          # element 2: code 15 (-6); element 3: code 7 (+6)
    o = fp4_outputs("x.", blocks, torch.tensor([[130]], dtype=torch.uint8), new_stats())
    w = dequantize_fp4(o[0][1], o[1][1])[0, :4].tolist()
    assert w == [4.0, -4.0, -48.0, 48.0], w   # 2^(130 - 127) = 8
    print("selftest ok")


def quantize_rows_int8(w: torch.Tensor):
    """w [rows, d] -> (int8 [rows, d], float32 scale [rows])."""
    w = w.float()
    scale = w.abs().amax(dim=1) / 127
    s = torch.where(scale > 0, scale, 1).unsqueeze(1)
    q = torch.round(w / s).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def inline_scales(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """int8 [rows, d + 4]: each row's values, then its float32 scale's bytes."""
    return torch.cat([q, scale.unsqueeze(1).view(torch.int8)], dim=1).contiguous()


def dequantize_rows_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale.unsqueeze(1)


def selftest_int8():
    w = torch.tensor([[0.0, 1.27, -2.54, 0.005], [0.0, 0.0, 0.0, 0.0]])
    q, s = quantize_rows_int8(w)
    assert q[0].tolist() == [0, 64, -127, 0] and q[1].tolist() == [0, 0, 0, 0], q
    assert abs(s[0].item() - 0.02) < 1e-7 and s[1].item() == 0
    torch.manual_seed(1)
    w = torch.randn(100, 128)
    q, s = quantize_rows_int8(w)
    assert ((dequantize_rows_int8(q, s) - w).abs() <= s.unsqueeze(1) * 0.5 + 1e-6).all()


def int4_outputs(base: str, w: torch.Tensor, stats):
    """`base` + weight_{packed,scale,shape} for one Linear weight."""
    packed, scale = quantize(w)
    if stats["quantized"] % 997 == 0:     # spot-check the round trip
        wf = w.float()
        rel = ((dequantize(packed, scale) - wf).norm() / wf.norm()).item()
        stats["max_rel_err"] = max(stats["max_rel_err"], rel)
    stats["quantized"] += 1
    return [(base + "weight_packed", packed), (base + "weight_scale", scale),
            (base + "weight_shape", torch.tensor(list(w.shape), dtype=torch.int32))]


def file_group(name: str) -> str:
    """Output file prefix for a written tensor ("" = the main files)."""
    if TABLE.search(name):
        return "ngram-"
    if MTP.search(name):
        return "mtp-"
    if EMBED.search(name):
        return "embed-"
    return ""


def fp4_outputs(base: str, blocks: torch.Tensor, scales: torch.Tensor, stats):
    """`base` + weight_{packed,scale,shape} for one MXFP4 matrix: blocks
    [out, in/32, 16] U8, scales [out, in/32] U8 (e8m0)."""
    out, groups, nb = blocks.shape
    assert nb == 16 and tuple(scales.shape) == (out, groups), (base, blocks.shape, scales.shape)
    e = scales.to(torch.int32)
    # 2^(e - 127) is exact in BF16 for every finite e; the engine halves the
    # scale and needs every product normal and finite: 2 <= e <= 252.
    assert int(e.min()) >= 2 and int(e.max()) <= 252, (base, int(e.min()), int(e.max()))
    packed = blocks.to(torch.uint8).contiguous().reshape(out, groups * 16).view(torch.int32)
    scale = torch.ldexp(torch.ones(out, groups), e - 127).to(torch.bfloat16)
    stats["fp4"] += 1
    return [(base + "weight_packed", packed.contiguous()), (base + "weight_scale", scale.contiguous()),
            (base + "weight_shape", torch.tensor([out, groups * 32], dtype=torch.int32))]


def dequantize_fp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """packed I32 [out, in/8] + BF16 scale [out, in/32] -> float [out, in] (as the engine reads them)."""
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    out, words = packed.shape
    p = packed.to(torch.int64) & 0xFFFFFFFF
    codes = (p.unsqueeze(2) >> (torch.arange(8, dtype=torch.int64) * 4)) & 0xF
    return lut[codes.reshape(out, words * 8)] * scale.float().repeat_interleave(GROUP, dim=1)


def gpt_oss_experts(name: str, kind: str, suffix: str, t: torch.Tensor, get, stats):
    """Per-expert tensors from one fused gpt-oss expert tensor (see the docstring)."""
    prefix = name[: -len(kind + suffix)]                 # "...mlp.experts."
    out = []
    if suffix == "_scales":
        return out                                       # written with the blocks
    for e in range(t.shape[0]):
        q = f"{prefix}{e}."
        if suffix == "_bias":
            if kind == "gate_up_proj":
                out += [(q + "gate_proj.bias", t[e, 0::2].contiguous()), (q + "up_proj.bias", t[e, 1::2].contiguous())]
            else:
                out.append((q + "down_proj.bias", t[e].contiguous()))
            stats["copied"] += 1
        elif suffix == "_blocks":
            scales = get(name[: -len("_blocks")] + "_scales")
            if kind == "gate_up_proj":
                out += fp4_outputs(q + "gate_proj.", t[e, 0::2], scales[e, 0::2], stats)
                out += fp4_outputs(q + "up_proj.", t[e, 1::2], scales[e, 1::2], stats)
            else:
                out += fp4_outputs(q + "down_proj.", t[e], scales[e], stats)
        elif kind == "gate_up_proj":                     # float [E, H, 2I]
            out += int4_outputs(q + "gate_proj.", t[e][:, 0::2].T.contiguous(), stats)
            out += int4_outputs(q + "up_proj.", t[e][:, 1::2].T.contiguous(), stats)
        else:                                            # float [E, I, H]
            out += int4_outputs(q + "down_proj.", t[e].T.contiguous(), stats)
    return out


def transform(name: str, t: torch.Tensor, stats, get=None):
    """-> (main tensors, table tensors) to write for source tensor `name`
    (`get` reads another tensor of the same source file)."""
    if VISION.search(name):
        stats["dropped"] += 1
        return [], []
    g = GPT_OSS.search(name) if OPTIONS["gpt_oss"] else None
    if g:
        return gpt_oss_experts(name, g.group(2), g.group(3) or "", t, get, stats), []
    if ROUTED.search(name):
        assert t.ndim == 2, name
        return int4_outputs(name[: -len("weight")], t, stats), []
    m = FUSED.search(name)
    gm = GRANITE_FUSED.search(name)
    if m or gm:
        assert t.ndim == 3, name
        if gm:                                     # "...block_sparse_moe." + "experts."
            prefix = name[: -len(gm.group(2) + ".weight")] + "experts."
            kind = "gate_up_proj" if gm.group(2) == "input_linear" else "down_proj"
        else:
            prefix = name[: -len(m.group(2))]      # "...mlp.experts."
            kind = m.group(2)
        out = []
        for e in range(t.shape[0]):
            if kind == "gate_up_proj":
                inter = t.shape[1] // 2
                out += int4_outputs(f"{prefix}{e}.gate_proj.", t[e, :inter], stats)
                out += int4_outputs(f"{prefix}{e}.up_proj.", t[e, inter:], stats)
            else:
                out += int4_outputs(f"{prefix}{e}.down_proj.", t[e], stats)
        return out, []
    if OPTIONS["linears"] and ((OPTIONS["attention"] and ATTENTION.search(name)) or MLP.search(name) or DELTANET.search(name)
                               or (OPTIONS["mixer"] and MIXER.search(name))):
        assert t.ndim == 2, name
        return int4_outputs(name[: -len("weight")], t, stats), []
    if OPTIONS["head"] and HEAD.search(name):
        if OPTIONS["tied"]:
            # Some tied checkpoints also store lm_head; tied means the
            # embedding is the head (transformers ignores this copy), and
            # the int4 head is made from the embedding below.
            stats["dropped"] += 1
            return [], []
        return int4_outputs(name[: -len("weight")], t, stats), []
    if OPTIONS["head"] and OPTIONS["tied"] and EMBED.search(name) and not name.startswith("mtp."):
        # A tied head becomes its own int4 lm_head; the embedding stays.
        stats["copied"] += 1
        return [(name, t.contiguous())] + int4_outputs(("language_model." if name.startswith("language_model.") else "") + "lm_head.", t, stats), []
    if TABLE.search(name):
        assert t.ndim == 2, name
        q, scale = quantize_rows_int8(t)
        stats["table_rows"] += t.shape[0]
        return [], [(name, inline_scales(q, scale))]
    stats["copied"] += 1
    if OPTIONS["bf16"] and t.dtype == torch.float16:
        t = t.to(torch.bfloat16)
    return [(name, t.contiguous())], []


def new_stats():
    return {"quantized": 0, "copied": 0, "dropped": 0, "table_rows": 0, "max_rel_err": 0.0, "fp4": 0}


def convert_shard(src_file: Path, dst: Path, stats=None):
    """Converts one source file into dst/<name> and dst/{ngram,mtp,embed}-<name>."""
    stats = stats if stats is not None else new_stats()
    dst.mkdir(parents=True, exist_ok=True)
    groups = {}
    with safe_open(str(src_file), framework="pt") as fh:
        for name in fh.keys():
            a, b = transform(name, fh.get_tensor(name), stats, get=fh.get_tensor)
            for n, t in a + b:
                groups.setdefault(file_group(n), {})[n] = t
    for prefix, tensors in sorted(groups.items()):
        out_name = prefix + src_file.name
        if tensors:
            tmp = dst / (out_name + ".tmp")
            save_file(tensors, str(tmp), metadata={"format": "pt"})
            tmp.rename(dst / out_name)
    return stats


SOURCE = None   # "org/name@revision" from --source


def finish(src: Path, dst: Path):
    """Writes the index (from the converted files' headers) and the config."""
    config = json.loads((src / "config.json").read_text())
    config.pop("auto_map", None)
    weight_map, total, has_table = {}, 0, False
    for f in sorted(dst.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as fh:
            for k in fh.keys():
                weight_map[k] = f.name
                has_table |= bool(TABLE.search(k))
        total += f.stat().st_size
    quant = json.loads(json.dumps(QUANT_CONFIG))
    if OPTIONS["mxfp4"]:
        g0 = quant["config_groups"]["group_0"]
        g0["format"] = FP4_FORMAT
        g0["weights"]["type"] = "float"
    if OPTIONS["linears"] or OPTIONS["head"]:
        # The Linears left float.
        ignore = ["re:.*mlp\\.gate$", "re:.*block_sparse_moe\\.gate$", "re:.*shared_expert_gate.*", "re:.*linear_attn.*", "re:.*indexer.*",
                  "re:.*hyper_connection.*", "re:.*ple.*"]
        if not OPTIONS["linears"]:
            ignore += QUANT_CONFIG["ignore"][:3]
        elif not OPTIONS["attention"]:
            ignore.append("re:.*self_attn.*")
        if not OPTIONS["head"]:
            ignore.append("re:.*lm_head.*")
        if OPTIONS["mixer"] and OPTIONS["linears"]:
            ignore += ["re:.*mixer\\.(a|b)_proj$", "re:.*loop_.*", "re:.*state_update.*"]
        if any(DELTANET_PACKED.search(k) for k in weight_map):
            ignore[ignore.index("re:.*linear_attn.*")] = DELTANET_FLOAT
        quant["ignore"] = ignore
    if OPTIONS["head"] and OPTIONS["tied"]:
        if "text_config" in config:
            config["text_config"]["tie_word_embeddings"] = False
        config["tie_word_embeddings"] = False
    if has_table:
        quant["config_groups"]["group_1"] = INT8_ROWS_GROUP
    quantized = any(k.endswith(".weight_packed") for k in weight_map) or has_table
    if quantized:
        config["quantization_config"] = quant
    else:
        config.pop("quantization_config", None)   # nothing quantised (a --bf16 copy)
    if OPTIONS["bf16"]:
        for c in [config] + ([config["text_config"]] if "text_config" in config else []):
            for k in ("torch_dtype", "dtype"):
                if c.get(k) == "float16":
                    c[k] = "bfloat16"
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for f in COPY_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    install_chat_template(src, dst, config)
    if SOURCE:
        repo, _, rev = SOURCE.partition("@")
        scope = "+".join(["experts"] + (["linears"] if OPTIONS["linears"] else []) + (["head"] if OPTIONS["head"] else [])
                         + (["fitted"] if OPTIONS["fitted"] else []))
        info = {"source": repo, "revision": rev or None, "format": "mxfp4" if OPTIONS["mxfp4"] else "int4",
                "int4": "experts-mxfp4" if OPTIONS["mxfp4"] else scope}
        if not quantized:
            info = {"source": repo, "revision": rev or None, "format": "bf16" if OPTIONS["bf16"] else "float"}
        (dst / "metalchicken.json").write_text(json.dumps(info, indent=2) + "\n")
    return total


def install_chat_template(src: Path, dst: Path, config: dict):
    """Writes our chat_template.jinja for a model type that has one, unless
    the source has a template (chat_template.jinja or tokenizer_config's)."""
    name = CHAT_TEMPLATES.get(config.get("model_type"))
    if name is None or (src / "chat_template.jinja").exists():
        return
    tok = src / "tokenizer_config.json"
    if tok.exists() and json.loads(tok.read_text()).get("chat_template"):
        return
    shutil.copy2(TEMPLATE_DIR / name, dst / "chat_template.jinja")


def source_files(src: Path):
    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        names = set(json.loads(index_path.read_text())["weight_map"].values())
    else:
        names = {p.name for p in src.glob("*.safetensors")}
    return sorted(names, key=lambda f: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", f)])


def main(src: Path, dst: Path):
    stats = new_stats()
    src_bytes = 0
    t0 = time.time()
    files = source_files(src)
    for i, f in enumerate(files):
        convert_shard(src / f, dst, stats)
        src_bytes += (src / f).stat().st_size
        print(f"[{i + 1}/{len(files)}] {f}  ({time.time() - t0:.0f}s)", flush=True)
    total = finish(src, dst)
    print(f"quantised {stats["quantized"]} matrices, rewrote {stats["fp4"]} MXFP4, {stats["table_rows"]} table rows; "
          f"copied {stats['copied']} tensors, dropped {stats['dropped']}; "
          f"{src_bytes / 1e9:.2f} GB -> {total / 1e9:.2f} GB; "
          f"spot-check max relative error {stats['max_rel_err']:.4f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--source" in a:
        i = a.index("--source")
        if i + 1 >= len(a) or "/" not in a[i + 1]:
            sys.exit("--source takes ORG/NAME[@REVISION]")
        SOURCE = a[i + 1]
        del a[i:i + 2]
    linears, head = "--linears" in a, "--head" in a
    OPTIONS["bf16"] = "--bf16" in a
    OPTIONS["fitted"] = "--fitted" in a
    a = [x for x in a if x not in ("--linears", "--head", "--bf16", "--fitted")]
    if len(a) == 3 and a[0] == "--shard":
        set_options(Path(a[1]).parent, linears, head)
    elif len(a) == 3 and a[0] == "--finish" or len(a) == 2:
        set_options(Path(a[-2]), linears, head)
    if a == ["--selftest"]:
        selftest()
        selftest_int8()
        print("int8 selftest ok")
    elif len(a) == 3 and a[0] == "--shard":
        st = convert_shard(Path(a[1]), Path(a[2]))
        print(f"{Path(a[1]).name}: {st['quantized']} matrices, {st['table_rows']} table rows, "
              f"{st['copied']} copied, {st['dropped']} dropped")
    elif len(a) == 3 and a[0] == "--finish":
        print(f"index written ({finish(Path(a[1]), Path(a[2])) / 1e9:.2f} GB)")
    elif len(a) == 2:
        main(Path(a[0]), Path(a[1]))
    else:
        sys.exit(__doc__)
