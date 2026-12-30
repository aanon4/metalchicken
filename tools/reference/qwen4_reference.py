#!/usr/bin/env python3
"""Reference activations for Qwen4-35B-A3B (text) from the converted
checkpoint: int4 routed experts (with --linears / --head conversions also
int4 attention, shared experts, DeltaNet projections and head) and the
int8-per-row n-gram table.

The float32 model does not fit on the dev Mac (the n-gram table alone is
82 GB in float32), so transformers' Qwen4MoeForCausalLM is built on the meta
device and each decoder layer's weights are loaded just before it runs and
dropped right after, as in moonlight_reference.py: BF16 weights -> float32
(exact), int4 matrices dequantised exactly (q * scale, decoded
independently of tools/quantize_int4.py) into transformers' fused layout.
The n-gram embedding table is replaced by a module that reads only the
looked-up rows from the int8 shards (q * scale per row, exact in float32);
transformers' own code computes the hashed n-gram ids. Everything else -
hyper-connections, DeltaNet, the indexer (deterministic tie rule, see
make_fixtures.deterministic_indexer), attention, routing and the activation
hooks - is transformers' code, as for the synthetic fixture.

Writes to Models/qwen4-35b-a3b/reference/ (git-ignored, like the weights;
--out DIR elsewhere) from Models/qwen4-35b-a3b/int4 (--model DIR):
  forward.safetensors + manifest.json   prompt activations (capture_qwen4
                                        conventions; logits of the last token)
  greedy.json                           greedy continuation with margins

Usage: .venv/bin/python -I tools/reference/qwen4_reference.py [--steps N] [--model DIR] [--out DIR] [--guess GREEDY_JSON]
         [--prompt TEXT]
  --guess: another copy's greedy.json; its tokens are checked in one pass, and only what follows the first
  wrong one is computed again (the same tokens as without it)
  --steps 0: no greedy.json
The manifest's smallest_router_gap is how far apart the last chosen and the first refused expert's scores are where
they are closest: below ~5e-5 rounding decides the choice, and with it the logits (by ~0.01), so take another --prompt.
"""
import json
import re
import sys
import time
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fixtures as mf  # noqa: E402  (our own helpers: capture hooks, encoding, int4 decode)

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "Models" / "qwen4-35b-a3b"
INT4 = Path(sys.argv[sys.argv.index("--model") + 1]) if "--model" in sys.argv else MODEL / "int4"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else MODEL / "reference"
PROMPT = (sys.argv[sys.argv.index("--prompt") + 1] if "--prompt" in sys.argv
          else "The capital of France is Paris. The capital of Germany is")
PREFIX = "model.language_model."


class LazyWeights:
    def __init__(self, directory):
        self.dir = directory
        self.map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}
        cfg = json.loads((directory / "config.json").read_text())
        self.group = cfg["quantization_config"]["config_groups"]["group_0"]["weights"]["group_size"]

    def handle(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(str(self.dir / f), framework="pt")
        return self.files[f]

    def get(self, name):
        return self.handle(name).get_tensor(name)

    def float(self, name):
        if name in self.map:
            return self.get(name).to(torch.float32)
        packed = self.get(name + "_packed")
        out, inn = self.get(name + "_shape").tolist()
        return mf.dequantize_int4(packed, self.get(name + "_scale"), (out, inn), self.group)


class LazyNGramTable(torch.nn.Module):
    """Stands in for ngram_embedding (nn.Embedding over the concatenated
    shards): gathers only the requested rows, dequantised from int8."""

    def __init__(self, w, prefix):
        super().__init__()
        self.w = w
        pat = re.compile(re.escape(prefix) + r"shard_(\d+)\.weight$")
        shards = sorted((int(m.group(1)), n) for n in w.map if (m := pat.match(n)))
        assert [k for k, _ in shards] == list(range(len(shards))), "shards must be 0..N-1"
        self.names = [n for _, n in shards]
        self.starts = [0]
        for n in self.names:
            rows = w.handle(n).get_slice(n).get_shape()[0]
            self.starts.append(self.starts[-1] + rows)
        # Rows hold their F32 scale after the values; older copies keep
        # the scales in `shard_K.weight_scale`.
        self.inline = self.names[0] + "_scale" not in w.map
        self.dim = w.handle(self.names[0]).get_slice(self.names[0]).get_shape()[1] - (4 if self.inline else 0)
        self.register_buffer("weight", torch.empty(0), persistent=False)   # device probe in transformers' forward
        self.rows_read = 0

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        out = torch.empty(len(flat), self.dim)
        import bisect
        for i, r in enumerate(flat):
            k = bisect.bisect_right(self.starts, r) - 1
            assert 0 <= k < len(self.names) and r < self.starts[-1], f"row {r} out of range"
            n = self.names[k]
            local = r - self.starts[k]
            q = self.w.handle(n).get_slice(n)[local:local + 1]
            if self.inline:
                s = q[0, self.dim:].contiguous().view(torch.float32)
            else:
                s = self.w.handle(n + "_scale").get_slice(n + "_scale")[local:local + 1]
            out[i] = q[0, :self.dim].to(torch.float32) * s.to(torch.float32)[0]
        self.rows_read += len(flat)
        return out.reshape(*ids.shape, self.dim)


def layer_state(w, cfg, i):
    """State dict (module-relative names) for decoder layer i."""
    p = f"{PREFIX}layers.{i}."
    sd = {}
    for name in w.map:
        if not name.startswith(p) or ".mlp.experts." in name or ".ngram_embedding." in name:
            continue
        if name.endswith((".weight_scale", ".weight_shape")):
            continue   # read with their weight_packed
        if name.endswith(".weight_packed"):
            base = name[: -len("_packed")]
            sd[base[len(p):]] = w.float(base)
            continue
        t = w.get(name)
        sd[name[len(p):]] = t if t.dtype == torch.int64 else t.to(torch.float32)
    e, inter, h = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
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
    raw = json.loads((INT4 / "config.json").read_text())["text_config"]
    cfg = Qwen4MoeTextConfig(**raw)
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(cfg)
    model.eval()
    top = {"lm_head.weight": w.float("lm_head.weight")}
    for name in w.map:
        if name.startswith(PREFIX) and not name.startswith(PREFIX + "layers.") and not name.endswith((".weight_packed", ".weight_scale", ".weight_shape")):
            top["model." + name[len(PREFIX):]] = w.get(name).to(torch.float32)
    missing, unexpected = model.load_state_dict(top, strict=False, assign=True)
    assert not unexpected, unexpected
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg)   # computed buffers, not stored

    tables = {}
    for i, layer in enumerate(model.model.layers):
        if layer.ple is not None:
            t = LazyNGramTable(w, f"{PREFIX}layers.{i}.ple.ple_embedding.ngram_embedding.")
            emb = layer.ple.ple_embedding
            assert t.dim == emb.ngram_embedding.embedding_dim
            assert t.starts[-1] == emb.ngram_embedding.num_embeddings, (t.starts[-1], emb.ngram_embedding.num_embeddings)
            emb.ngram_embedding = t
            tables[i] = t

    def load(layer, _args, i):
        missing, unexpected = layer.load_state_dict(layer_state(w, cfg, i), strict=False, assign=True)
        assert not missing and not unexpected, (i, missing, unexpected)

    def unload(layer, _args, _out):
        layer.to("meta")

    for i, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(lambda m, a, i=i: load(m, a, i))
        layer.register_forward_hook(unload)
    return model, cfg, tables


def main():
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 16
    torch.set_grad_enabled(False)
    mf.deterministic_indexer()
    enc, _tok_cfg, _n, _special, _vocab = mf.qwen4_encoding(INT4)
    ids = enc.encode(PROMPT, allowed_special="all")   # Qwen4 adds no BOS

    w = LazyWeights(INT4)
    model, cfg, tables = build_model(w)
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    caps = mf.capture_qwen4(model, torch.tensor([ids]))
    caps["logits"] = caps["logits"][-1:].contiguous()   # last token only (vocab 248320)
    tensors = {"input_ids": torch.tensor(ids, dtype=torch.int32)}
    tensors.update(caps)
    save_file(tensors, str(OUT / "forward.safetensors"), metadata={"generator": "qwen4_reference.py"})
    top_k = caps["layers.0.router.indices"].shape[-1]
    gaps = {}
    for k, v in caps.items():
        if k.endswith(".router.logits"):
            best = v.sort(dim=-1, descending=True).values
            gap, token = (best[:, top_k - 1] - best[:, top_k]).min(dim=0)
            gaps[float(gap)] = (k.removesuffix(".router.logits"), int(token))
    closest = min(gaps)
    print(f"closest expert choice: {closest:.2g} at {gaps[closest]}", flush=True)
    manifest = {
        "model": "qwen4-35b-a3b-" + INT4.name,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "compute_dtype": "float32",
        "prompt": PROMPT,
        "prompt_prefixed_with_bos": False,
        "input_ids": ids,
        "smallest_router_gap": closest,
        "tensors": {k: list(v.shape) for k, v in sorted(tensors.items())},
        "notes": ["Conventions as make_fixtures.capture_qwen4; logits only for the last token.",
                  "int4 matrices dequantised exactly, n-gram rows from int8 per row;"
                  " other weights BF16 -> float32. Deterministic indexer selection."],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    top1 = int(caps["logits"][0].argmax())
    print(f"forward: {time.time() - t0:.0f}s, {len(tensors)} tensors, n-gram rows read "
          f"{sum(t.rows_read for t in tables.values())}; top token {top1} {enc.decode([top1])!r}", flush=True)

    if steps == 0:
        return
    # Greedy continuation by full recomputation (no cache), as make_fixtures.
    gen, margins = mf.greedy_continuation(model, ids, steps, enc.decode, mf.greedy_guess())
    (OUT / "greedy.json").write_text(json.dumps(
        {"prompt_ids": ids, "generated": gen, "margins": margins, "text": enc.decode(gen)}, indent=1,
        ensure_ascii=False) + "\n")
    print(f"wrote {OUT} (min margin {min(margins):.4g})")


if __name__ == "__main__":
    main()
