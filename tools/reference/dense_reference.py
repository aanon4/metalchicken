#!/usr/bin/env python3
"""Reference outputs for a real dense model (Llama-shaped family) from
transformers' built-in classes in float32 (no remote code).

Usage (from the repo root; run with -I, paths as arguments):
  .venv/bin/python -I tools/reference/dense_reference.py MODEL_DIR OUT_DIR

Writes OUT_DIR/reference.json: the prompt's token ids, the last token's
logits (full vocabulary), 16 greedy tokens by full recomputation with the
top-1 / top-2 margins, and tokenizer cases (text -> ids without special
tokens, from tokenizer.json via the tokenizers library).
"""
import json
import sys
from pathlib import Path

import torch
import transformers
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


def main(model_dir, out_dir):
    torch.set_grad_enabled(False)
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, trust_remote_code=False)
    model.eval()
    ids = tok.encode(PROMPT, add_special_tokens=False)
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
    }, ensure_ascii=False) + "\n")
    print(f"wrote {out_dir / 'reference.json'}: {tok.decode(gen)!r} (min margin {min(margins):.4g})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
