#!/usr/bin/env python3
"""Converter fixtures (Tests/MetalChickenTests/Fixtures/convert): sources
the model fixtures do not keep, each with tools/quantize_int4.py's output,
so ConverterTests can hold the Swift converter to the Python tool's bytes.

  gpt-oss-float       synthetic-gpt-oss's tensors with transformers' fused
                      float experts ([E, H, 2I] gate / up interleaved,
                      [E, I, H], biases), random BF16
  gpt-oss-float-int4  its conversion (int4 experts)
  gpt-oss-mxfp4-src   the same with OpenAI's MXFP4 experts (_blocks /
                      _scales, random codes and scales)
  gpt-oss-mxfp4       its conversion (rewritten, not requantised)
  llama-f16           synthetic-llama stored F16
  llama-f16-bf16      its --bf16 copy (no quantisation)
  llama-f16-int4      --linears --head --bf16 (as Aya Expanse)

Usage: .venv/bin/python -I tools/reference/converter_fixtures.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "Tests" / "MetalChickenTests" / "Fixtures" / "models"
OUT = ROOT / "Tests" / "MetalChickenTests" / "Fixtures" / "convert"
CONVERTER = ROOT / "tools" / "quantize_int4.py"


def load(d: Path):
    t = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as fh:
            t.update({k: fh.get_tensor(k) for k in fh.keys()})
    return t


def fresh(d: Path):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def convert(src: Path, dst: Path, *flags):
    if dst.exists():
        shutil.rmtree(dst)
    subprocess.run([sys.executable, "-I", str(CONVERTER), *flags, str(src), str(dst)], check=True, capture_output=True)


def gpt_oss():
    fx = MODELS / "synthetic-gpt-oss"
    cfg = json.loads((fx / "config.json").read_text())
    cfg.pop("quantization_config", None)
    E, H, I, L = cfg["num_local_experts"], cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    base = {k: v for k, v in load(fx).items() if ".mlp.experts." not in k}
    g = torch.Generator().manual_seed(7)
    floats, fp4 = dict(base), dict(base)
    for i in range(L):
        p = f"model.layers.{i}.mlp.experts."
        floats[p + "gate_up_proj"] = (torch.randn(E, H, 2 * I, generator=g) * 0.05).to(torch.bfloat16)
        floats[p + "down_proj"] = (torch.randn(E, I, H, generator=g) * 0.05).to(torch.bfloat16)
        for d in (floats, fp4):
            d[p + "gate_up_proj_bias"] = (torch.randn(E, 2 * I, generator=g) * 0.1).to(torch.bfloat16)
            d[p + "down_proj_bias"] = (torch.randn(E, H, generator=g) * 0.1).to(torch.bfloat16)
        for k, out, inn in (("gate_up_proj", 2 * I, H), ("down_proj", H, I)):
            fp4[p + k + "_blocks"] = torch.randint(0, 256, (E, out, inn // 32, 16), generator=g, dtype=torch.uint8)
            fp4[p + k + "_scales"] = torch.randint(118, 136, (E, out, inn // 32), generator=g, dtype=torch.uint8)
    src = fresh(OUT / "gpt-oss-float")
    save_file({k: v.contiguous() for k, v in floats.items()}, str(src / "model.safetensors"), metadata={"format": "pt"})
    (src / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    convert(src, OUT / "gpt-oss-float-int4")
    src = fresh(OUT / "gpt-oss-mxfp4-src")
    save_file({k: v.contiguous() for k, v in fp4.items()}, str(src / "model.safetensors"), metadata={"format": "pt"})
    cfg["quantization_config"] = {"quant_method": "mxfp4",
                                  "modules_to_not_convert": ["model.layers.*.self_attn", "model.layers.*.mlp.router",
                                                             "model.embed_tokens", "lm_head"]}
    (src / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    convert(src, OUT / "gpt-oss-mxfp4")


def llama_f16():
    fx = MODELS / "synthetic-llama"
    src = fresh(OUT / "llama-f16")
    save_file({k: v.to(torch.float16).contiguous() for k, v in load(fx).items()}, str(src / "model.safetensors"),
              metadata={"format": "pt"})
    cfg = json.loads((fx / "config.json").read_text())
    for k in ("torch_dtype", "dtype"):
        if k in cfg:
            cfg[k] = "float16"
    (src / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    shutil.copy2(fx / "generation_config.json", src / "generation_config.json")
    convert(src, OUT / "llama-f16-bf16", "--bf16")
    convert(src, OUT / "llama-f16-int4", "--linears", "--head", "--bf16")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    gpt_oss()
    llama_f16()
    for d in sorted(OUT.iterdir()):
        print(d.name, sum(f.stat().st_size for f in d.iterdir()))
