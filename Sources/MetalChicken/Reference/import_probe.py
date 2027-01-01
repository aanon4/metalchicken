"""Probe a model family for `metalchicken import`: what transformers' own classes
say a checkpoint's config means, and a tiny random model of the same class
with reference logits.

    python -I import_probe.py MODEL_DIR OUT_DIR [--seed N] [--layers N] [--repo ORG/NAME --revision REV]

`metalchicken import` runs it in its own Python (Import/ReferencePython.swift).
Exit status 3: this transformers has no class for the model.

MODEL_DIR is a checkpoint folder (only its config.json is read). A
multimodal checkpoint whose decoder has no causal LM class of its own is
probed through its wrapper class (other sub-models one narrow layer). Only
transformers' built-in classes are used (no trust_remote_code). Writes:

    OUT_DIR/tiny/          a random model of the same causal-LM class with
                           small dims (config.json as the class writes it,
                           BF16 weights)
    OUT_DIR/probe.json     model type, class, tokens, layer count; the real
                           config (raw, resolved by the class, the class's
                           defaults); `derived`: recipe expressions for the
                           per-layer lists the class derives when config.json
                           leaves them out (checked against the class)
    OUT_DIR/probe.safetensors
                           logits.K [tokens, vocab]: the tiny model with its
                           first K layers (K = 1 .. layers), float32

The tiny model keeps the real config's switches (biases, norms, rope
settings, multipliers, layer patterns) and shrinks its sizes. Its seed is
one where weight noise of 1e-7 (relative, float32 rounding) moves no logit by more than a
quarter of the comparison tolerance, so near-tie expert choices do not
pass for mismatches.
"""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"   # never fetch compiled kernels from the Hub
import torch
import transformers
from safetensors.torch import save_file
from transformers import CONFIG_MAPPING, AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

ATOL, RTOL = 1e-4, 1e-3   # the Swift side's comparison


def unsupported(why):
    print(f"unsupported: {why}")
    sys.exit(3)


def text_config(cfg):
    """The decoder's config (a multimodal wrapper's text_config)."""
    sub = getattr(cfg, "text_config", None)
    return sub if sub is not None else cfg


class Family:
    """How to build the checkpoint's class around a text config: its own
    causal LM class, or (a multimodal checkpoint whose decoder has none) the
    wrapper class with the other sub-models shrunk to almost nothing; the
    wrapper's own logit processing (multipliers, softcaps) is then part of
    what is probed. Text-only inputs never reach the other sub-models."""

    def __init__(self, cfg):
        self.top = cfg
        real = text_config(cfg)
        self.wrapped = False
        try:
            self.cls = AutoModelForCausalLM._model_mapping[type(real)]
            self.auto = AutoModelForCausalLM
            return
        except KeyError:
            pass
        if real is cfg:
            unsupported(f"transformers has no built-in causal LM class for {type(real).__name__}")
        for auto in (AutoModelForCausalLM, AutoModelForImageTextToText):
            try:
                self.cls = auto._model_mapping[type(cfg)]
                self.auto, self.wrapped = auto, True
                return
            except KeyError:
                continue
        unsupported(f"transformers has no built-in causal LM class for {type(real).__name__} "
                 f"nor a text-capable class for {type(cfg).__name__}")

    def config(self, text):
        """The class's config around text config `text`."""
        if not self.wrapped:
            return text
        d = self.top.to_dict()
        d["text_config"] = text.to_dict()
        hidden = text_config(self.top).hidden_size
        for k, v in list(d.items()):
            if isinstance(v, dict) and k.endswith("_config") and k != "text_config":
                d[k] = shrink_sub_config(v)
            elif isinstance(v, int) and not isinstance(v, bool) and v >= 256 and not k.endswith(("_id", "_index")):
                d[k] = text.hidden_size if v == hidden else 32
        for k in ("auto_map", "_name_or_path", "transformers_version", "architectures"):
            d.pop(k, None)
        return type(self.top).from_dict(d)

    def build(self, text):
        return self.cls(self.config(text))

    def decoder(self, model):
        """(the decoder module holding `layers`, its config)."""
        inner = model.model
        if self.wrapped:
            inner = getattr(inner, "language_model", inner)
        return inner, inner.config


def shrink_sub_config(c):
    """A non-text sub-config (vision, audio) at a token size: one layer,
    narrow, its per-layer lists cut to that layer."""
    d = copy.deepcopy(c)
    n = d.get("num_hidden_layers") or d.get("depth")
    small = {"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 2,
             "out_hidden_size": 32, "embed_dim": 32, "num_heads": 2, "head_dim": 16}
    for k, v in small.items():
        if k in d and isinstance(d[k], int):
            d[k] = v
    for k in ("num_hidden_layers", "depth"):
        if isinstance(d.get(k), int):
            d[k] = 1
    if n:
        for k, v in list(d.items()):
            if isinstance(v, list) and len(v) == n:
                d[k] = v[-1:]
    return d


# Sizes to shrink, by config key: a value, or a function of the resolved
# config giving one. Keys not listed keep their value (switches, multipliers,
# epsilons, thetas, ids, intervals).
def shrink_rules(c):
    heads = c.get("num_attention_heads") or 4
    kv = c.get("num_key_value_heads") or heads
    hd = c.get("head_dim")
    hidden = c.get("hidden_size") or 64
    explicit_hd = hd is not None and hd != hidden // max(heads, 1)
    k_heads = c.get("linear_num_key_heads") or 1
    v_heads = c.get("linear_num_value_heads") or k_heads
    experts = c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts") or 8
    groups = c.get("n_group")
    rules = {
        "vocab_size": 256, "hidden_size": 64, "intermediate_size": 96, "max_position_embeddings": 256,
        "num_attention_heads": 4, "num_key_value_heads": 4 if kv == heads else (1 if kv == 1 else 2),
        "head_dim": (32 if explicit_hd else 16) if hd is not None else None,
        "moe_intermediate_size": 32, "expert_intermediate_size": 32, "shared_expert_intermediate_size": 96,
        "moe_shared_expert_intermediate_size": 96,
        "num_experts": 8, "num_local_experts": 8, "n_routed_experts": 8,
        "num_experts_per_tok": min(2, c.get("num_experts_per_tok") or 2),
        "n_group": 2 if groups and groups > 1 else groups, "topk_group": 1 if groups and groups > 1 else c.get("topk_group"),
        "linear_num_key_heads": 2, "linear_num_value_heads": 2 * (v_heads // k_heads) if v_heads > k_heads else 2,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "q_lora_rank": 32 if c.get("q_lora_rank") else c.get("q_lora_rank"), "kv_lora_rank": 32,
        "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
        "mamba_n_heads": 8, "mamba_d_head": 16, "mamba_d_state": 16,
        "mamba_n_groups": 2 if (c.get("mamba_n_groups") or 1) > 1 else 1,
        "mamba_d_ssm": 128 if c.get("mamba_d_ssm") else c.get("mamba_d_ssm"),
        "mamba_chunk_size": 8, "chunk_size": 8,
        # Nemotron-H
        "mamba_num_heads": 8, "mamba_head_dim": 16, "ssm_state_size": 16,
        "n_groups": 2 if (c.get("n_groups") or 1) > 1 else 1,
        "moe_latent_size": 24 if c.get("moe_latent_size") else c.get("moe_latent_size"),
        # Qwen4: hyper-connections, indexer (its budget stays: all keys taken, no ties), n-gram table
        "hc_lowrank": 16, "indexer_n_heads": 2, "indexer_head_dim": 16,
        "ple_embed_dim": 32, "heads_per_ngram": 2, "ngram_vocab_size_base": 1000,
        "make_ngram_vocab_size_divisible_by": 64, "split_ngram_parts": 1,
        "sliding_window": 4 if c.get("sliding_window") else c.get("sliding_window"),
    }
    if "num_experts" not in c and "num_local_experts" not in c and "n_routed_experts" not in c:
        rules = {k: v for k, v in rules.items() if k not in ("num_experts_per_tok",)}
    return {k: v for k, v in rules.items() if k in c}


def per_layer_keys(c, n):
    """Keys holding one entry per layer (lists of length num_hidden_layers)."""
    return [k for k, v in c.items() if isinstance(v, list) and len(v) == n and n > 1]


def layer_count(cfg):
    """num_hidden_layers, or what the class derives it from (Nemotron-H: its list of blocks)."""
    n = getattr(cfg, "num_hidden_layers", None)
    if not isinstance(n, int):
        unsupported(f"{type(cfg).__name__} has no num_hidden_layers")
    return n


def check_tiny(family, cfg, most=50_000_000):
    """Refuses a "tiny" model that is not: a size nobody listed in
    shrink_rules. Counted on the meta device, before any memory is used."""
    with torch.device("meta"):
        model = family.build(cfg)
    sizes = sorted(((p.numel(), n, list(p.shape)) for n, p in model.named_parameters()), reverse=True)
    total = sum(x[0] for x in sizes)
    if total > most:
        unsupported(f"the probe cannot shrink this model ({total:,} parameters left; largest: "
                    + ", ".join(f"{n} {shape}" for _, n, shape in sizes[:3]) + ")")


def tiny_layer_count(c, n, requested):
    if requested:
        return min(requested, n)
    lists = [c[k] for k in per_layer_keys(c, n)]
    for m in range(min(4, n), min(n, 8) + 1):
        if all(set(map(json.dumps, l[:m])) == set(map(json.dumps, l)) for l in lists):
            return m
    return min(n, 8)


def tiny_config(real, layers):
    c = real.to_dict()
    n = layer_count(real)
    m = tiny_layer_count(c, n, layers)
    d = copy.deepcopy(c)
    d.update(shrink_rules(c))
    for k in per_layer_keys(c, n):
        d[k] = c[k][:m]
    for k in ("mlp_only_layers", "attn_layer_indices"):
        if isinstance(d.get(k), list):
            d[k] = [i for i in d[k] if i < m]
    if "num_hidden_layers" in d:
        d["num_hidden_layers"] = m
    for k in ("bos_token_id", "pad_token_id"):
        if isinstance(d.get(k), int):
            d[k] = 0
    if d.get("eos_token_id") is not None:
        d["eos_token_id"] = 1
    for k in ("auto_map", "_name_or_path", "transformers_version", "architectures"):
        d.pop(k, None)
    d.pop("quantization_config", None)
    return type(real).from_dict(d)


def randomize(model, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.dim() == 1:
                p.add_(0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))


def truncated_logits(family, model, ids, k):
    """Logits of the model with only its first k layers."""
    inner, config = family.decoder(model)
    layers = inner.layers
    saved = config.num_hidden_layers
    inner.layers = torch.nn.ModuleList(list(layers)[:k])
    config.num_hidden_layers = k
    try:
        with torch.inference_mode():
            return model(input_ids=ids, use_cache=False).logits[0].to(torch.float32)
    finally:
        inner.layers = layers
        config.num_hidden_layers = saved


def sensitive(model, ids, base):
    """Whether 1e-7 relative weight noise (float32 rounding) moves a logit by a quarter of the tolerance."""
    noisy = copy.deepcopy(model)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in noisy.parameters():
            p.mul_(1 + 1e-7 * torch.randn(p.shape, generator=g))
    with torch.inference_mode():
        other = noisy(input_ids=ids, use_cache=False).logits[0].to(torch.float32)
    tol = ATOL + RTOL * base.abs()
    return bool(((other - base).abs() > tol / 4).any())


# Derived per-layer lists: when config.json leaves a list out, the class
# computes it. Candidate rules (value at layer i), each over an int config
# key p: periodic "every p-th layer is A, the rest B" in both phases.
def derivation(cls, raw, key):
    """A recipe expression giving `key` as the class derives it, or None."""
    n = raw.get("num_hidden_layers")
    # Other per-layer lists go too: the class derives them together.
    base = {k: v for k, v in raw.items() if k != key and not (isinstance(v, list) and len(v) == n and n > 1)}
    def derive(over):
        d = dict(base, **over)
        d.pop(key, None)
        try:
            return getattr(cls.from_dict(d), key, None)
        except Exception:
            return None
    sample = derive({})
    if not isinstance(sample, list) or not sample:
        return None
    values = sorted(set(map(json.dumps, sample)))
    layers = {"$config": "num_hidden_layers", "type": "int", "required": True}
    if len(values) == 1:
        a = json.loads(values[0])
        if all(derive({"num_hidden_layers": n}) == [a] * n for n in (4, 7, 12)):
            return {"$repeat": [a, layers]}
        return None
    if len(values) > 2:
        return None
    ints = [k for k, v in raw.items() if isinstance(v, int) and not isinstance(v, bool) and 1 < v <= 64
            and k not in ("num_hidden_layers",)]
    defaults = cls().to_dict()
    ints += [k for k, v in defaults.items() if isinstance(v, int) and not isinstance(v, bool) and 1 < v <= 64
             and k not in ints and k not in ("num_hidden_layers",)]
    for p in ints:
        for phase in ("last", "first"):
            for a_json in values:
                a = json.loads(a_json)
                others = [json.loads(v) for v in values if v != a_json]
                b = others[0] if others else a
                def rule(n, period):
                    return [a if ((i + 1) % period == 0 if phase == "last" else i % period == 0) else b
                            for i in range(n)]
                ok = True
                for n in (4, 7, 12):
                    for period in (2, 3, raw.get(p) or defaults.get(p)):
                        if not period or period < 2:
                            continue
                        if derive({"num_hidden_layers": n, p: period}) != rule(n, period):
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    continue
                default_p = defaults.get(p)
                period_expr = {"$config": p, "type": "int", "default": default_p} if default_p is not None \
                    else {"$config": p, "type": "int", "required": True}
                index = {"$add": ["$layer", 1]} if phase == "last" else "$layer"
                return {"$map": {"$range": layers},
                        "as": "layer",
                        "to": {"$if": {"$eq": [{"$mod": [index, period_expr]}, 0]}, "then": a, "else": b}}
    return None


# Keys whose value is never a switch of the computation.
NOT_SWITCHES = {"model_type", "architectures", "dtype", "torch_dtype", "transformers_version", "use_cache",
                "initializer_range", "num_hidden_layers", "vocab_size", "output_hidden_states",
                "output_attentions", "return_dict", "tie_word_embeddings", "max_position_embeddings"}


def perturbed(d, key):
    """`d` with `key` changed to another plausible value (None: no rule)."""
    v = d[key]
    out = dict(d)
    if isinstance(v, bool):
        out[key] = not v
        rest = key[4:] if key.startswith("use_") else None
        if rest and rest in d and d[rest] is None and rest.endswith("window"):
            out[rest] = 4     # a use_X switch with X unset does nothing alone
    elif isinstance(v, int):
        out[key] = v + 1
    elif isinstance(v, float):
        out[key] = v * 1.5 if v != 0 else 0.5
    elif v is None and key.endswith("window"):
        out[key] = 4
    else:
        return None
    return out


def sensitive_keys(family, tiny_cfg, model, ids, base):
    """Scalar config keys (bools, numbers, unset windows) that change the
    tiny model's logits when changed alone: what a recipe must read, or
    refuse other values of."""
    d = tiny_cfg.to_dict()
    sizes = set(shrink_rules(d))
    state = model.state_dict()
    tol = ATOL + RTOL * base.abs()
    found = []
    for key in sorted(d):
        if key in NOT_SWITCHES or key in sizes or key.endswith("_token_id") or key.endswith("_id"):
            continue
        over = perturbed(d, key)
        if over is None:
            continue
        try:
            other_cfg = type(tiny_cfg).from_dict(over)
            other = family.build(other_cfg).to(torch.float32)
            other.load_state_dict(state, strict=False)
            other.eval()
            with torch.inference_mode():
                logits = other(input_ids=ids, use_cache=False).logits[0].to(torch.float32)
        except Exception:
            found.append(key)       # the class refuses or reshapes: it matters
            continue
        if logits.shape != base.shape or bool(((logits - base).abs() > tol / 4).any()):
            found.append(key)
    return found


def model_source(d):
    """(repo, revision) as ModelSource.of finds them: the hub cache's
    models--ORG--NAME/snapshots/REV, or a converted model's
    metalchicken.json; (None, None) otherwise. Paths are not recorded."""
    parts = d.absolute().parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return "/".join(parts[-3][len("models--"):].split("--")), parts[-1]
    info = d / "metalchicken.json"
    if info.exists():
        c = json.loads(info.read_text())
        return c.get("source"), c.get("revision")
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--seed", type=int, default=5101)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--repo")
    ap.add_argument("--revision")
    a = ap.parse_args()
    torch.set_grad_enabled(False)

    raw_top = json.loads((a.model_dir / "config.json").read_text())
    raw = raw_top.get("text_config", raw_top)
    kind = raw_top.get("model_type")
    if kind not in CONFIG_MAPPING:
        unsupported(f"transformers {transformers.__version__} does not know model type {kind!r}")
    cfg = AutoConfig.from_pretrained(a.model_dir, trust_remote_code=False)
    real = text_config(cfg)
    for c in {id(x): x for x in (cfg, real)}.values():   # how the weights are stored: not part of the maths
        if getattr(c, "quantization_config", None) is not None:
            del c.quantization_config
    family = Family(cfg)
    cls = family.cls
    resolved = real.to_dict()
    defaults = type(real)().to_dict()
    n = layer_count(real)
    derived = {}
    for k in per_layer_keys(resolved, n):
        e = derivation(type(real), raw, k)
        if e is not None:
            derived[k] = e

    tiny_cfg = tiny_config(real, a.layers)
    m = tiny_cfg.num_hidden_layers
    check_tiny(family, tiny_cfg)
    g = torch.Generator().manual_seed(77)
    ids = torch.randint(2, tiny_cfg.vocab_size, (1, a.tokens), generator=g)
    tiny = a.out_dir / "tiny"
    for attempt in range(12):
        seed = a.seed + attempt
        model = family.build(tiny_cfg).to(torch.float32)
        randomize(model, seed)
        model.eval()
        if tiny.exists():
            for f in tiny.iterdir():
                f.unlink()
        tiny.mkdir(parents=True, exist_ok=True)
        model.to(torch.bfloat16).save_pretrained(tiny, safe_serialization=True)
        model = family.auto.from_pretrained(tiny, dtype=torch.float32)
        model.eval()
        logits = {k: truncated_logits(family, model, ids, k) for k in range(1, m + 1)}
        if not sensitive(model, ids, logits[m]):
            break
        print(f"seed {seed}: logits sensitive to weight noise (near-tie choices); trying another")
    else:
        sys.exit("no seed found whose logits are stable under weight noise")

    save_file({f"logits.{k}": v.contiguous() for k, v in logits.items()}, str(a.out_dir / "probe.safetensors"))
    repo, revision = (a.repo, a.revision) if a.repo else model_source(a.model_dir)
    keys = sensitive_keys(family, tiny_cfg, model, ids, logits[m])
    resolved_json = {k: v for k, v in json.loads(real.to_json_string(use_diff=False)).items()
                     if k != "_name_or_path"}     # a local path, not a setting
    if raw.get("quantization_config") is not None:
        resolved_json["quantization_config"] = raw["quantization_config"]
    probe = {
        "probe": 1,
        "modelType": real.model_type,
        "wrapperModelType": raw_top.get("model_type") if "text_config" in raw_top else None,
        "class": cls.__name__,
        "transformers": transformers.__version__,
        "tokens": ids[0].tolist(),
        "layers": m,
        "seed": seed,
        "repo": repo,
        "revision": revision,
        "rawConfig": raw_top,
        "resolvedConfig": resolved_json,
        "defaults": json.loads(type(real)().to_json_string(use_diff=False)),
        "derived": derived,
        "sensitive": keys,
    }
    (a.out_dir / "probe.json").write_text(json.dumps(probe, indent=1) + "\n")
    print(f"{cls.__name__}: tiny model of {m} layers (seed {seed}), {len(ids[0])} tokens; "
          f"derived lists: {sorted(derived) or 'none'}; keys that change the logits: {', '.join(keys) or 'none'}; "
          f"wrote {a.out_dir}")


if __name__ == "__main__":
    main()
