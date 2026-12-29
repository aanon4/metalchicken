#!/usr/bin/env python3
"""Reference outputs for Nemotron-Labs-Dory2.0 from dory2_model.py (float32).

Usage (from the repo root):
  .venv/bin/python tools/reference/dory2_reference.py MODEL_DIR OUT_DIR [--loops K] [--long]

Writes OUT_DIR/reference.json in dense_reference.py's form (prompt ids, last
logits, 16 greedy tokens by full recomputation, tokenizer cases; --long: a
prompt of ~800 tokens), plus "loops".
"""
import json
import sys
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).parent))
from dense_reference import LONG_TEXT, PROMPT, TOKENIZER_CASES, dequantize_int4
from dory2_model import Dory2


def load(directory):
    tensors = {}
    for f in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(f, "pt") as s:
            tensors.update({k: s.get_tensor(k) for k in s.keys()})
    for k in [k for k in tensors if k.endswith(".weight_packed")]:   # int4 (quantize_int4.py), decoded exactly
        base = k[:-len("_packed")]
        tensors[base] = dequantize_int4(tensors.pop(k), tensors.pop(base + "_scale"), *tensors.pop(base + "_shape").tolist())
    return Dory2(json.loads((Path(directory) / "config.json").read_text()), tensors)


def main(model_dir, out_dir, loops, long):
    model, out_dir = load(model_dir), Path(out_dir)
    loops = loops or model.c["n_recurrent_loops"]
    tok = PreTrainedTokenizerFast(tokenizer_file=str(Path(model_dir) / "tokenizer.json"))
    ids = tok.encode(PROMPT, add_special_tokens=False)
    seq, gen, margins, first = list(ids), [], [], None
    for _ in range(16):
        last = model(seq, loops, last=True)[0]
        first = last if first is None else first
        top = torch.topk(last, 2)
        gen.append(int(top.indices[0]))
        margins.append(float(top.values[0] - top.values[1]))
        seq.append(gen[-1])
    extra = {}
    if long:
        extra["long_prompt_ids"] = tok.encode(LONG_TEXT * 24 + PROMPT, add_special_tokens=False)
        extra["long_last_logits"] = model(extra["long_prompt_ids"], loops, last=True)[0].tolist()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reference.json").write_text(json.dumps({
        "transformers_version": transformers.__version__, "torch_version": torch.__version__, "loops": loops,
        "prompt": PROMPT, "prompt_ids": ids, "last_logits": first.tolist(), "generated": gen, "margins": margins,
        "text": tok.decode(gen),
        "tokenizer_cases": [{"text": t, "ids": tok.encode(t, add_special_tokens=False)} for t in TOKENIZER_CASES],
        **extra}, ensure_ascii=False) + "\n")
    print(f"loops {loops}: {tok.decode(gen)!r} (min margin {min(margins):.4g})")


if __name__ == "__main__":
    a = sys.argv[1:]
    long = "--long" in a
    a = [x for x in a if x != "--long"]
    loops = None
    if "--loops" in a:
        i = a.index("--loops")
        loops = int(a[i + 1])
        del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    main(a[0], a[1], loops, long)
