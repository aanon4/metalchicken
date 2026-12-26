#!/usr/bin/env python3
"""Reference outputs for a real dense model (Llama-shaped family) from
transformers' built-in classes in float32 (no remote code).

Usage (from the repo root; run with -I, paths as arguments):
  .venv/bin/python -I tools/reference/dense_reference.py MODEL_DIR OUT_DIR [--int4 CONVERTED_DIR] [--bos] [--long]

With --int4, every Linear that quantize_int4.py stored int4 in
CONVERTED_DIR (`<p>.weight_packed` / `weight_scale`) replaces MODEL_DIR's
weight, dequantised exactly to float32 (decoded here, independently of the
converter); an int4 lm_head unties a tied head.

Writes OUT_DIR/reference.json: the prompt's token ids, the last token's
logits (full vocabulary), 16 greedy tokens by full recomputation with the
top-1 / top-2 margins, and tokenizer cases (text -> ids without special
tokens, from transformers' AutoTokenizer).

--bos starts the prompts with the BOS token (Gemma expects it). --long
adds `long_prompt_ids` (a prompt of ~700 tokens, past a 512-token sliding
window) and `long_last_logits`.
"""
import json
import sys
from pathlib import Path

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


LONG_TEXT = ("In the village by the river, every morning began with the miller opening the sluice gate, "
             "and the wheel turning slowly as the water found its way through. ")


def main(model_dir, out_dir, int4=None, bos=False, long=False):
    torch.set_grad_enabled(False)
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, trust_remote_code=False)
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
    flags = {f for f in ("--bos", "--long") if f in a}
    a = [x for x in a if x not in flags]
    kw = {"bos": "--bos" in flags, "long": "--long" in flags}
    if len(a) == 4 and a[2] == "--int4":
        main(a[0], a[1], a[3], **kw)
    elif len(a) == 2:
        main(a[0], a[1], **kw)
    else:
        sys.exit(__doc__)
