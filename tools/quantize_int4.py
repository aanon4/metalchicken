#!/usr/bin/env python3
"""Quantise a DeepseekV3-style checkpoint's routed experts to INT4 in the
format Kimi K2 / K2.6 ship natively (compressed-tensors "pack-quantized",
symmetric int4, group 32, BF16 scales). Every other tensor is copied as is.

Usage: quantize_int4.py SRC_DIR DST_DIR
       quantize_int4.py --selftest

Per quantised Linear `<p>.weight` [out, in] the output holds
  <p>.weight_packed  I32  [out, in/8]   8 values per word, value k of a word
                                        at bits 4k..4k+3 (low nibble first),
                                        each stored as q+8 (q in -8..7)
  <p>.weight_scale   BF16 [out, in/32]  scale = max|w| / 7.5 over the group
  <p>.weight_shape   I32  [2]           [out, in]
and dequantises as w = q * scale (= (nibble - 8) * scale). This mirrors
compressed_tensors' pack_to_int32 and symmetric min-max scale (checked
against compressed-tensors 0.21.0 source and K2.6's shard headers).
Which tensors are quantised follows K2.6's `ignore` list: only routed
experts (attention, shared experts, dense MLPs, router, head stay BF16).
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
ROUTED = re.compile(r"(^|\.)mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$")
SHARD_BYTES = 2 << 30
COPY_FILES = ["generation_config.json", "tiktoken.model", "tokenizer_config.json"]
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


def quantize(w: torch.Tensor):
    """w [out, in] -> (packed int32 [out, in/8], scale bf16 [out, in/32])."""
    out, inn = w.shape
    assert inn % GROUP == 0, f"in={inn} not a multiple of {GROUP}"
    g = w.float().reshape(out, inn // GROUP, GROUP)
    scale = (g.abs().amax(dim=2) / 7.5).to(torch.bfloat16)
    s = scale.float().unsqueeze(2)
    q = torch.where(s > 0, torch.round(g / torch.where(s > 0, s, 1)), 0).clamp(-8, 7)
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
    print("selftest ok")


def main(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    config = json.loads((src / "config.json").read_text())
    config["quantization_config"] = QUANT_CONFIG
    for k in ["auto_map"]:
        config.pop(k, None)
    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        names = set(json.loads(index_path.read_text())["weight_map"].values())
    else:
        names = {p.name for p in src.glob("*.safetensors")}
    files = sorted(names, key=lambda f: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", f)])

    out_map, shard, shard_bytes, shard_names = {}, {}, 0, []
    stats = {"quantized": 0, "copied": 0, "src_bytes": 0, "dst_bytes": 0, "max_rel_err": 0.0}

    def flush():
        nonlocal shard, shard_bytes
        if not shard:
            return
        name = f"model-{len(shard_names) + 1:05d}.safetensors"
        save_file(shard, str(dst / name), metadata={"format": "pt"})
        for k in shard:
            out_map[k] = name
        shard_names.append(name)
        shard, shard_bytes = {}, 0

    def add(name, t):
        nonlocal shard_bytes
        shard[name] = t
        shard_bytes += t.numel() * t.element_size()
        stats["dst_bytes"] += t.numel() * t.element_size()
        if shard_bytes >= SHARD_BYTES:
            flush()

    t0 = time.time()
    for i, f in enumerate(files):
        with safe_open(str(src / f), framework="pt") as fh:
            for name in fh.keys():
                t = fh.get_tensor(name)
                stats["src_bytes"] += t.numel() * t.element_size()
                if ROUTED.search(name):
                    assert t.ndim == 2, name
                    packed, scale = quantize(t)
                    if stats["quantized"] % 997 == 0:     # spot-check the round trip
                        w = t.float()
                        rel = ((dequantize(packed, scale) - w).norm() / w.norm()).item()
                        stats["max_rel_err"] = max(stats["max_rel_err"], rel)
                    base = name[: -len("weight")]
                    add(base + "weight_packed", packed)
                    add(base + "weight_scale", scale)
                    add(base + "weight_shape", torch.tensor(list(t.shape), dtype=torch.int32))
                    stats["quantized"] += 1
                else:
                    add(name, t.contiguous())
                    stats["copied"] += 1
        print(f"[{i + 1}/{len(files)}] {f}  ({time.time() - t0:.0f}s)", flush=True)
    flush()

    total = sum((dst / n).stat().st_size for n in shard_names)
    renamed = {f"model-{i + 1:05d}.safetensors": f"model-{i + 1:05d}-of-{len(shard_names):05d}.safetensors"
               for i in range(len(shard_names))}
    for a, b in renamed.items():
        (dst / a).rename(dst / b)
    index = {"metadata": {"total_size": total}, "weight_map": {k: renamed[v] for k, v in sorted(out_map.items())}}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for f in COPY_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    print(f"quantised {stats['quantized']} expert matrices, copied {stats['copied']} tensors; "
          f"{stats['src_bytes'] / 1e9:.2f} GB -> {total / 1e9:.2f} GB; "
          f"spot-check max relative error {stats['max_rel_err']:.4f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    elif len(sys.argv) == 3:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        sys.exit(__doc__)
