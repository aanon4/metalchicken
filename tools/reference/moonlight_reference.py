#!/usr/bin/env python3
"""Reference activations for Moonlight-16B-A3B with int4 experts.

The float32 model (~64 GB) does not fit on the dev Mac, so transformers'
DeepseekV3ForCausalLM is built on the meta device and each decoder layer's
weights are loaded just before it runs and dropped right after: attention,
norms, router, dense and shared MLPs from BF16 (exact in float32), routed
experts dequantised exactly from the int4 checkpoint (q * scale, decoded
independently of tools/quantize_int4.py). Everything else - masks, rope,
attention, routing, the forward loop and the activation hooks - is
transformers' own code, as for the other fixtures.

Writes to Models/moonlight-16b-a3b/reference/ (git-ignored, like the weights):
  forward.safetensors + manifest.json   prompt activations (make_fixtures
                                        conventions; logits of the last token)
  greedy.json                           greedy continuation with margins

Usage: .venv/bin/python -I tools/reference/moonlight_reference.py [--steps N]
"""
import json
import sys
import time
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3RotaryEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fixtures as mf  # noqa: E402  (our own helpers: capture hooks, Kimi encoding)

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "Models" / "moonlight-16b-a3b"
INT4 = MODEL / "int4"
OUT = MODEL / "reference"
PROMPT = "The capital of France is Paris. The capital of Germany is"


class LazyWeights:
    def __init__(self, directory):
        self.dir = directory
        self.map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}
        cfg = json.loads((directory / "config.json").read_text())
        self.group = cfg["quantization_config"]["config_groups"]["group_0"]["weights"]["group_size"]

    def get(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(str(self.dir / f), framework="pt")
        return self.files[f].get_tensor(name)

    def float(self, name):
        if name in self.map:
            return self.get(name).to(torch.float32)
        packed = self.get(name + "_packed")
        out, inn = self.get(name + "_shape").tolist()
        return mf.dequantize_int4(packed, self.get(name + "_scale"), (out, inn), self.group)


def layer_state(w, cfg, i):
    """State dict (module-relative names) for decoder layer i."""
    p = f"model.layers.{i}."
    sd = {}
    for name in w.map:
        # rotary_emb.inv_freq: stored by Moonshot's old remote code; computed here.
        if not name.startswith(p) or ".mlp.experts." in name or name.endswith("rotary_emb.inv_freq"):
            continue
        sd[name[len(p):]] = w.get(name).to(torch.float32)
    if i >= cfg.first_k_dense_replace:
        e, inter, h = cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size
        gate_up = torch.empty(e, 2 * inter, h)
        down = torch.empty(e, h, inter)
        for j in range(e):
            q = f"{p}mlp.experts.{j}."
            gate_up[j, :inter] = w.float(q + "gate_proj.weight")
            gate_up[j, inter:] = w.float(q + "up_proj.weight")
            down[j] = w.float(q + "down_proj.weight")
        sd["mlp.experts.gate_up_proj"] = gate_up
        sd["mlp.experts.down_proj"] = down
    return sd


def build_model(w):
    raw = json.loads((INT4 / "config.json").read_text())
    for k in ["quantization_config", "auto_map"]:
        raw.pop(k, None)
    cfg = DeepseekV3Config(**raw)
    with torch.device("meta"):
        model = DeepseekV3ForCausalLM(cfg)
    model.eval()
    top = {
        "model.embed_tokens.weight": w.get("model.embed_tokens.weight").to(torch.float32),
        "model.norm.weight": w.get("model.norm.weight").to(torch.float32),
        "lm_head.weight": w.get("lm_head.weight").to(torch.float32),
    }
    model.load_state_dict(top, strict=False, assign=True)
    model.model.rotary_emb = DeepseekV3RotaryEmbedding(cfg)   # computed buffers, not stored

    def load(layer, _args, i):
        layer.load_state_dict(layer_state(w, cfg, i), strict=True, assign=True)

    def unload(layer, _args, _out):
        layer.to("meta")

    for i, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(lambda m, a, i=i: load(m, a, i))
        layer.register_forward_hook(unload)
    return model, cfg


def main():
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 16
    torch.set_grad_enabled(False)
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
    tok_cfg = json.loads((INT4 / "tokenizer_config.json").read_text())
    ranks = load_tiktoken_bpe(str(INT4 / "tiktoken.model"))
    n = len(ranks)
    names = {int(k): v["content"] for k, v in tok_cfg["added_tokens_decoder"].items()}
    special = {names.get(i, f"<|reserved_token_{i}|>"): i for i in range(n, n + 256)}
    enc = tiktoken.Encoding(name="moonlight", pat_str=mf.KIMI_PATTERN, mergeable_ranks=ranks,
                            special_tokens=special)
    bos = special[tok_cfg["bos_token"]]
    ids = [bos] + mf.kimi_encode(enc, PROMPT)

    w = LazyWeights(INT4)
    model, cfg = build_model(w)
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    caps = mf.capture_forward(model, torch.tensor([ids]))
    caps["logits"] = caps["logits"][-1:].contiguous()   # last token only (vocab 163840)
    tensors = {"input_ids": torch.tensor(ids, dtype=torch.int32)}
    tensors.update(caps)
    save_file(tensors, str(OUT / "forward.safetensors"), metadata={"generator": "moonlight_reference.py"})
    manifest = {
        "model": "moonlight-16b-a3b-int4",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "compute_dtype": "float32",
        "prompt": PROMPT,
        "prompt_prefixed_with_bos": True,
        "input_ids": ids,
        "tensors": {k: list(v.shape) for k, v in sorted(tensors.items())},
        "notes": ["Conventions as make_fixtures.py; logits only for the last token.",
                  "Routed experts dequantised exactly from int4; other weights BF16 -> float32."],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"forward: {time.time() - t0:.0f}s, {len(tensors)} tensors; top token "
          f"{int(caps['logits'][0].argmax())} {enc.decode([int(caps['logits'][0].argmax())])!r}", flush=True)

    # Greedy continuation by full recomputation (no cache), as make_fixtures.
    seq, gen, margins = list(ids), [], []
    for s in range(steps):
        logits = model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].float()
        top = torch.topk(logits, 2)
        nxt = int(top.indices[0])
        gen.append(nxt)
        margins.append(float(top.values[0] - top.values[1]))
        seq.append(nxt)
        print(f"step {s + 1}/{steps} ({time.time() - t0:.0f}s): {enc.decode(gen)!r}", flush=True)
    (OUT / "greedy.json").write_text(json.dumps(
        {"prompt_ids": ids, "generated": gen, "margins": margins, "text": enc.decode(gen)}, indent=1,
        ensure_ascii=False) + "\n")
    print(f"wrote {OUT} (min margin {min(margins):.4g})")


if __name__ == "__main__":
    main()
