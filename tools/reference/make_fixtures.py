#!/usr/bin/env python3
"""Generate reference fixtures for MetalChicken tests with HF transformers.

Writes to Tests/MetalChickenTests/Fixtures/reference/<name>/:
  manifest.json        what was run (versions, prompt, tensor list, notes)
  forward.safetensors  input ids and every captured activation (float32)
  tokenizer_cases.json (real tokenizers only) text -> ids -> decoded

Usage (from the repo root, after tools/fetch_models.sh tiny tokenizers):
  .venv/bin/python tools/reference/make_fixtures.py [tiny] [synthetic] [synthetic-int4] [tokenizers]
  (no arguments: all of them)

Models:
  tinydeepseekv3-3m  the real tiny model in Models/ (trained, F32)
  synthetic-mla      a random DeepseekV3 generated here with dims chosen to
                     cover paths the tiny model does not: no q_lora, YaRN rope,
                     grouped top-2 routing, BF16 weights. Its weights are
                     written to Fixtures/models/synthetic-mla/ and committed.
  synthetic-int4     synthetic-mla with routed experts quantised by
                     tools/quantize_int4.py (K2.6's int4 format), committed to
                     Fixtures/models/synthetic-int4/. The reference runs
                     transformers in float32 on weights dequantised here
                     (independently of the quantiser), which are exact.
  synthetic-qwen4    a random Qwen4-MoE text model (transformers' Qwen4MoeForCausalLM):
                     Gated DeltaNet and indexed sparse attention layers,
                     hyper-connections (3 streams, so 4 is not assumed), the
                     n-gram embedding at layer 2, softmax router and gated
                     shared expert. The indexer budget (8 tokens) is far below
                     the prompt length so sparse selection is exercised; the
                     prompt contains EOS so the n-gram history reset is too.
                     Committed to Fixtures/models/synthetic-qwen4/ (BF16).
  synthetic-qwen4-wide  the same with 16 heads of 64 and a budget of 16 keys.
  synthetic-llama    random dense models of the Llama-shaped family, built with
  synthetic-qwen2    transformers' own classes (committed, BF16): Llama with
  synthetic-qwen3    llama3 rope scaling, GQA and untied head; Qwen2 with q/k/v
                     biases and a tied head; Qwen3 with q/k norms, an explicit
                     head_dim unequal to hidden / heads and attention biases on
                     q/k/v/o (attention_bias, off in the published models),
                     untied (tied random models tend to repeat one token,
                     which starves the chat tests).
  synthetic-mistral  Mistral with a window of 5 on every layer (80 greedy tokens,
                     past a 64-key block)
  synthetic-qwen2-window
                     Qwen2 with use_sliding_window, window 4 on layers 1-2
  synthetic-muse-glimmer  Muse Glimmer (MuseGlimmerForConditionalGeneration, text
                     only): weightless embedding and q / k norms, gate_proj
                     output gate, two norm epsilons, NoPE full layers, softcap.
  synthetic-gemma3   Gemma 3 text: sandwich (1 + w) norms, scaled embeddings,
                     GELU-tanh, sliding / full layers with their own rope
  synthetic-mixtral, synthetic-qwen3-moe, synthetic-qwen2-moe
                     the Llama family's MoE members
  synthetic-llama-int4, synthetic-qwen2-int4
                     those converted with quantize_int4.py --linears --head
                     (every Linear and the head int4; Qwen2's tied head
                     becomes its own int4 lm_head); reference as
                     synthetic-int4 (exactly dequantised weights).
  synthetic-gpt-oss, synthetic-gpt-oss-mxfp4
                     a random gpt-oss (sinks, YaRN, sliding / full layers,
                     biased router and experts, clamped GLU with a limit
                     that bites), its experts converted by quantize_int4.py
                     from transformers' fused float layout to int4, and from
                     an MXFP4 checkpoint in OpenAI's layout (quantised here)
                     to our FP4; references: transformers with the experts
                     dequantised (int4 by dequantize_int4; MXFP4 by
                     transformers' own MXFP4 decoder).
  tokenizers         Kimi K2.6 and Moonlight tiktoken tokenizers, TinyLlama and
                     Mistral v0.3 byte-fallback tokenizers (cases only;
                     the rank file is not committed). Reference IDs come from
                     tiktoken.Encoding built exactly as Moonshot's
                     tokenization_kimi.py / tokenization_moonshot.py do, without
                     executing that downloaded code.
"""
import json
import shutil
import math
import base64
import sys
import time
from pathlib import Path

import os
os.environ["USE_HUB_KERNELS"] = "NO"   # never fetch compiled kernels from the Hub: plain torch paths only
import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, DeepseekV3Config, DeepseekV3ForCausalLM
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers import MistralConfig, MistralForCausalLM, Gemma3TextConfig, Gemma3ForCausalLM
from transformers import MixtralConfig, MixtralForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM, GptOssConfig, GptOssForCausalLM
from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "Tests" / "MetalChickenTests" / "Fixtures"
MODELS = ROOT / "Models"

TOKENIZER_CASES = [
    "Once upon a time, there was a little girl named Lily.",
    "Hello world",
    " leading space",
    "trailing space ",
    "double  space and   triple",
    "line one\nline two\n\nline four",
    "tabs\tand\r\nwindows newlines",
    "don't you'll we're I'm they've he'd it's",
    "Numbers: 0 7 42 3.14159 1,000,000 2026-12-22",
    "Punctuation!!! ??? ... --- (parens) [brackets] {braces} \"quotes\"",
    "Caf\u00e9 na\u00efve \u00fcber se\u00f1or",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8 and \u4e2d\u6587",
    "emoji \U0001F600\U0001F680 and \u2764\ufe0f",
    "<s>special tokens</s> inline<|im_start|>user",
    "<s><s></s>",
    "",
    "   ",
    "\n",
    "a",
    "The quick brown fox jumps over the lazy dog. " * 3,
    # Whitespace that regex engines classify differently.
    "vt\x0bff\x0cnel\x85nbsp\u00a0ideo\u3000ls\u2028ps\u2029end",
    "  \n  \n\n   x  ",
    # Scripts and marks.
    "e\u0301 combining and \u00e9 precomposed",
    "\ud55c\uad6d\uc5b4 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0939\u093f\u0928\u094d\u0926\u0940",
    "\u6c49\u5b57\u548cEnglish\u6df7\u5408, \u304b\u306a\u3068\u6f22\u5b57\u30ab\u30bf\u30ab\u30ca",
    "DON'T SHOUT I'LL Can't We'VE",
    "1234567 12 123 1234 3.14 \u0661\u0662\u0663",
    "def f(x):\n    return x**2  # comment\n\tif a != b: pass",
    "\U0001F468\u200d\U0001F469\u200d\U0001F467 zero\u200bwidth",
]

BPE_LONG_CASES = [
    "a" * 8000,
    " " + "thequickbrownfox" * 500,
    "\u00e9" * 3000 + "x" * 3000,
    "!?" * 4000,
]

# Special tokens written in text for tiktoken tokenizers.
TIKTOKEN_EXTRA_CASES = [
    "[BOS]hello[EOS]",
    "<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|><|im_user|>user<|im_middle|>hi<|im_end|>",
    "<|reserved_token_163700|> and <|reserved_token_9|>",
    "<think>reasoning</think>answer",
]

# Long runs exercise Moonshot's 25k consecutive (non)whitespace split.
TIKTOKEN_LONG_CASES = ["a" * 30000, " " * 30000 + "x", ("ab " * 9000) + "c" * 26000]

KIMI_PATTERN = "|".join([
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])


# Qwen4Tokenizer.pat_str in Qwen's tokenization_qwen4.py (revision c93e56b8),
# copied by reading the file; its tokenizer_config.json carries the same
# string as "pretokenize_regex", which is what the engine reads.
QWEN4_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

QWEN4_EXTRA_CASES = [
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>",
    "<|reserved_token_248300|> and <|reserved_token_9|> <|endoftext|>",
    "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
    "Numbers 1234567 and 3.14159, CAPS LOCK, it's they'll WE'RE",
    # Vocabulary tokens that span a split of Kimi's pattern (case change,
    # full-width digit runs): these encode differently under the two patterns.
    "document.getElementById(id).className = x; list.forEach(onClick); ToString()",
    "第１０章と第２０章 MenuItem DateTime.Now",
]


def capture_forward(model, input_ids):
    """Runs a forward pass, returning {name: float32 tensor} of activations."""
    caps = {}
    hooks = []

    def save(name, t):
        caps[name] = t.detach().to(torch.float32).reshape(-1, t.shape[-1]).contiguous().clone()

    def hook_out(name):
        def fn(_m, _inp, out):
            save(name, out[0] if isinstance(out, tuple) else out)
        return fn

    def hook_in_out(name):
        def fn(_m, inp, out):
            save(name + ".input", inp[0])
            save(name + ".output", out[0] if isinstance(out, tuple) else out)
        return fn

    m = model.model
    m = getattr(m, "language_model", None) or m   # a multimodal wrapper's decoder (Muse Glimmer)
    embed = getattr(m, "embed_tokens", None) or m.embeddings   # Nemotron-H: embeddings
    hooks.append(embed.register_forward_hook(hook_out("embed")))
    for i, layer in enumerate(m.layers):
        p = f"layers.{i}"
        hooks.append(layer.register_forward_hook(hook_in_out(p)))
        if hasattr(layer, "block_type") and hasattr(layer, "mixer"):
            # Nemotron-H: one block per layer, `norm` then `mixer`; an MLP
            # block's are the FFN's, the others' the mixer's.
            ffn_block = layer.block_type in ("mlp", "moe")
            hooks.append(layer.norm.register_forward_hook(hook_out(p + (".ffn_norm" if ffn_block else ".attn_norm"))))
            hooks.append(layer.mixer.register_forward_hook(hook_out(p + (".ffn_out" if ffn_block else ".attn_out"))))
            if layer.block_type == "moe":   # Nemotron 3: the router's choices and the shared expert
                def nemotron_gate(_m, _inp, out, p=p):
                    logits, weights, indices = out
                    save(p + ".router.logits", logits)
                    order = indices.argsort(dim=-1)
                    save(p + ".router.indices", indices.gather(-1, order).to(torch.float32))
                    save(p + ".router.weights", weights.gather(-1, order))
                hooks.append(layer.mixer.gate.register_forward_hook(nemotron_gate))
                hooks.append(layer.mixer.shared_experts.register_forward_hook(hook_out(p + ".shared_out")))
            continue
        # Post-norm layers (OLMo 2) have no norms before their blocks.
        post_norm = not hasattr(layer, "input_layernorm")
        if not post_norm:
            hooks.append(layer.input_layernorm.register_forward_hook(hook_out(p + ".attn_norm")))
        # The token mixer: attention, Granite's Mamba2 (`mamba`; self_attn is None there)
        # or Qwen3.5's Gated DeltaNet (`linear_attn`).
        mixer = getattr(layer, "self_attn", None) or getattr(layer, "mamba", None) or getattr(layer, "linear_attn", None)
        hooks.append(mixer.register_forward_hook(hook_out(p + ".attn_out")))
        # Parallel blocks (Cohere) have no FFN norm either.
        ffn_norm = getattr(layer, "post_attention_layernorm", None) or getattr(layer, "pre_ff_layernorm", None)  # Bamba
        if not post_norm and ffn_norm is not None:
            hooks.append(ffn_norm.register_forward_hook(hook_out(p + ".ffn_norm")))
        # Granite computes its FFN inline (shared_mlp [+ block_sparse_moe]): no ffn_out there.
        mlp = getattr(layer, "mlp", None) or getattr(layer, "block_sparse_moe", None)
        if hasattr(layer, "mlp"):
            hooks.append(layer.mlp.register_forward_hook(hook_out(p + ".ffn_out")))
        if hasattr(layer, "shared_mlp"):
            hooks.append(layer.shared_mlp.register_forward_hook(hook_out(p + ".shared_out")))
        if hasattr(layer, "feed_forward"):   # Bamba
            hooks.append(layer.feed_forward.register_forward_hook(hook_out(p + ".ffn_out")))
        if getattr(layer, "block_sparse_moe", None) is not None:
            # Granite MoE: the FFN output is block_sparse_moe + shared_mlp (run in that order).
            hooks.append(layer.block_sparse_moe.register_forward_hook(hook_out(p + ".moe_out")))

            def ffn_hook(_m, _inp, out, p=p):
                save(p + ".ffn_out", caps[p + ".moe_out"] + out.reshape(-1, out.shape[-1]).to(torch.float32))
            hooks.append(layer.shared_mlp.register_forward_hook(ffn_hook))
        # Leaf projections and norms inside the mixer (MLA internals).
        for name, sub in mixer.named_children():
            if isinstance(sub, torch.nn.Linear) or "norm" in name:
                hooks.append(sub.register_forward_hook(hook_out(f"{p}.self_attn.{name}")))
        gate = None if mlp is None else getattr(mlp, "gate", None) or getattr(mlp, "router", None)   # gpt-oss: router
        if gate is not None:
            def gate_hook(_m, _inp, out, p=p):
                logits, weights, indices = out
                save(p + ".router.logits", logits)
                # topk is unsorted in transformers; sort by expert index so the
                # fixture is canonical (our router may order differently).
                order = indices.argsort(dim=-1)
                save(p + ".router.indices", indices.gather(-1, order).to(torch.float32))
                save(p + ".router.weights", weights.gather(-1, order))
            hooks.append(gate.register_forward_hook(gate_hook))
        if mlp is not None and hasattr(mlp, "shared_experts"):
            hooks.append(layer.mlp.shared_experts.register_forward_hook(hook_out(p + ".shared_out")))
    final = getattr(m, "norm", None) or getattr(m, "norm_f", None) or m.final_layernorm   # Bamba / Nemotron-H
    hooks.append(final.register_forward_hook(hook_out("final_norm")))

    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False)
    for h in hooks:
        h.remove()
    caps["logits"] = out.logits[0].to(torch.float32).contiguous()
    # Gemma 3 keeps one table per layer type: the full-attention one here.
    if getattr(m, "rotary_emb", None) is not None:   # None: no rope (Granite 4.0-H NoPE)
        inv = getattr(m.rotary_emb, "inv_freq", None)
        if inv is None:
            inv = m.rotary_emb.full_attention_inv_freq
        caps["rope.inv_freq"] = inv.detach().to(torch.float32).reshape(1, -1).contiguous()
    return caps


def write_reference(name, model, input_ids, extra_manifest):
    out_dir = FIXTURES / "reference" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    caps = capture_forward(model, input_ids)
    tensors = {"input_ids": input_ids[0].to(torch.int32).contiguous()}
    tensors.update(caps)
    save_file(tensors, str(out_dir / "forward.safetensors"), metadata={"generator": "make_fixtures.py"})
    m = model.model
    m = getattr(m, "language_model", None) or m
    manifest = {
        "model": name,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "compute_dtype": "float32",
        "input_ids": input_ids[0].tolist(),
        "rope_attention_scaling": None if getattr(m, "rotary_emb", None) is None   # NoPE (Granite 4.0-H)
        else float(getattr(m.rotary_emb, "attention_scaling", None) or m.rotary_emb.full_attention_attention_scaling),
        "attention_scaling": next(float((getattr(l, "self_attn", None) or l.mixer).scaling) for l in m.layers
                                  if getattr(l, "self_attn", None) is not None
                                  or getattr(l, "block_type", None) == "full_attention"),   # Nemotron-H: mixer
        "tensors": {k: list(v.shape) for k, v in sorted(tensors.items())},
        "notes": [
            "Activations are reshaped to [tokens, features] (batch 1).",
            "router.indices/weights are sorted by expert index per token.",
            "self_attn.* entries are outputs of the named Linear/RMSNorm submodules.",
            "Interleaved rope: transformers outputs rotated pairs de-interleaved "
            "(evens then odds); q.k is unaffected.",
        ],
    }
    manifest.update(extra_manifest)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out_dir} ({len(tensors)} tensors)")


def write_greedy(name, model, prompt_ids, steps):
    """Greedy continuation by full recomputation each step (no cache, no EOS
    stop). Records the top-1/top-2 logit margin so near-ties are visible."""
    ids = list(prompt_ids)
    out, margins = [], []
    with torch.inference_mode():
        for _ in range(steps):
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].to(torch.float32)
            top = torch.topk(logits, 2)
            nxt = int(top.indices[0])
            out.append(nxt)
            margins.append(float(top.values[0] - top.values[1]))
            ids.append(nxt)
    path = FIXTURES / "reference" / name / "greedy.json"
    path.write_text(json.dumps({"prompt_ids": list(prompt_ids), "generated": out, "margins": margins},
                               indent=1) + "\n")
    print(f"wrote {path} (min margin {min(margins):.4g})")


def force_long_rope(model):
    """Longrope's long factors at every position (the engine's rule for a
    session whose context passes the switch): the rotary module's short set
    replaced by the long one, so its per-call choice no longer matters."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    rot = model.model.rotary_emb
    orig = model.config.rope_parameters["original_max_position_embeddings"]
    long, _ = ROPE_INIT_FUNCTIONS["longrope"](model.config, None, seq_len=orig + 1)
    rot.original_inv_freq = long.clone()
    rot.inv_freq.copy_(long)


# Cases for sentencepiece-style (byte fallback) tokenizers: spaces at the
# start and after added tokens (Metaspace "first" vs legacy prepending), "▁"
# written in text, scalars missing from the vocabulary (byte fallback),
# control characters.
SENTENCEPIECE_CASES = [
    "  two leading", " ", "\u2581already \u2581 marks", "<s>Hello</s> there<s>  x", "Hi<unk>x",
    "[INST] hi [/INST] ok", "[INST]hi[/INST]", "ctrl \x01\x02 del \x7f bell\x07",
    "rare \U0001F9EC\U0001FAE0 \u2603 \U00010348 \u0b85", "x" + "\U0001F414" * 9,
    "</s>", "<s> ", " <s>", "Hello there",
]


def sentencepiece_tokenizer(name, variant="", **kwargs):
    """Cases from transformers' AutoTokenizer (what transformers users get:
    for LlamaTokenizer files it is not the tokenizer.json pipeline).
    `kwargs` override tokenizer_config.json (legacy, add_prefix_space)."""
    path = MODELS / f"{name}-tokenizer"
    if not path.exists():
        sys.exit(f"missing {path}: run tools/fetch_models.sh tokenizers")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False, **kwargs)
    cases = []
    for text in TOKENIZER_CASES + SENTENCEPIECE_CASES:
        ids = tok.encode(text, add_special_tokens=False)
        cases.append({
            "text": text, "ids": ids,
            "ids_with_bos": tok.encode(text, add_special_tokens=True),
            "decoded": tok.decode(ids, skip_special_tokens=False),
            "decoded_skip_special": tok.decode(ids, skip_special_tokens=True),
        })
    long_cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False)} for t in BPE_LONG_CASES]
    out_dir = FIXTURES / "reference" / f"{name}-tokenizer"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"tokenizer_cases{variant}.json").write_text(json.dumps({
        "tokenizer_class": type(tok).__name__, "overrides": kwargs, "transformers_version": transformers.__version__,
        "bos_token_id": tok.bos_token_id, "eos_token_id": tok.eos_token_id, "vocab_size": len(tok),
        "cases": cases, "long_cases": long_cases}, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out_dir} ({type(tok).__name__}, {len(cases)} cases)")


def tiny_model():
    path = MODELS / "tinydeepseekv3-3m" / "hf"
    if not path.exists():
        sys.exit(f"missing {path}: run tools/fetch_models.sh tiny")
    tok = AutoTokenizer.from_pretrained(path)
    cases = []
    for text in TOKENIZER_CASES:
        ids = tok.encode(text, add_special_tokens=False)
        cases.append({
            "text": text,
            "ids": ids,
            "decoded": tok.decode(ids, skip_special_tokens=False),
            "decoded_skip_special": tok.decode(ids, skip_special_tokens=True),
        })
    # Single pre-tokenizer words thousands of characters long (no splitting
    # in this tokenizer): guards against quadratic merging.
    long_cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False)} for t in BPE_LONG_CASES]
    out_dir = FIXTURES / "reference" / "tinydeepseekv3-3m"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer_cases.json").write_text(
        json.dumps({"bos_token_id": tok.bos_token_id, "eos_token_id": tok.eos_token_id, "cases": cases,
                    "long_cases": long_cases},
                   indent=1, ensure_ascii=False) + "\n")

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.eval()
    prompt = "Once upon a time, there was a little"
    ids = [tok.bos_token_id] + tok.encode(prompt, add_special_tokens=False)
    write_reference("tinydeepseekv3-3m", model, torch.tensor([ids]),
                    {"prompt": prompt, "prompt_prefixed_with_bos": True})
    greedy_prompt = [tok.bos_token_id] + tok.encode("Once upon a time", add_special_tokens=False)
    write_greedy("tinydeepseekv3-3m", model, greedy_prompt, 64)


def synthetic_model():
    cfg = DeepseekV3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.0,
        q_lora_rank=None,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        max_position_embeddings=256,
        rope_interleave=True,
        rope_parameters={
            "rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0,
            "original_max_position_embeddings": 64, "beta_fast": 32.0, "beta_slow": 1.0,
            "mscale": 1.0, "mscale_all_dim": 1.0,
        },
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    torch.manual_seed(1234)
    model = DeepseekV3ForCausalLM(cfg).to(torch.float32)
    # Re-initialise so activations have useful magnitude and router scores are
    # well separated (default init gives near-ties). Round to bf16 so the
    # stored BF16 weights and the float32 reference agree exactly.
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() == 1:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
        for layer in model.model.layers:
            gate = getattr(layer.mlp, "gate", None)
            if gate is not None:
                b = 0.05 * torch.randn_like(gate.e_score_correction_bias)
                gate.e_score_correction_bias.copy_(b.to(torch.bfloat16).to(torch.float32))
    model.eval()

    out = FIXTURES / "models" / "synthetic-mla"
    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    model.to(torch.float32)
    # Reload from disk so the reference reflects exactly what was saved.
    model = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(2, cfg.vocab_size, (1, 12), generator=g)
    write_reference("synthetic-mla", model, ids, {"prompt": None, "prompt_prefixed_with_bos": False})
    write_greedy("synthetic-mla", model, ids[0, :6].tolist(), 32)


def deepseek_v2_model(name):
    """A random DeepseekV2: synthetic-deepseek-v2 routes group_limited_greedy
    (8 experts in 4 groups, 2 groups chosen, top-3) with a q LoRA;
    synthetic-deepseek-v2-lite routes greedy (as V2-Lite) with YaRN and no q
    LoRA, its n_group / topk_group / norm_topk_prob set but unread by V2."""
    from transformers import DeepseekV2Config, DeepseekV2ForCausalLM
    grouped = name == "synthetic-deepseek-v2"
    cfg = DeepseekV2Config(
        vocab_size=256, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        n_shared_experts=1 if grouped else 2, n_routed_experts=8, num_experts_per_tok=3,
        n_group=4 if grouped else 2, topk_group=2 if grouped else 1,
        topk_method="group_limited_greedy" if grouped else "greedy",
        first_k_dense_replace=1, norm_topk_prob=not grouped, routed_scaling_factor=1.5,
        q_lora_rank=24 if grouped else None, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=8,
        v_head_dim=16, max_position_embeddings=256,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0} if grouped else {
            "rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "original_max_position_embeddings": 64,
            "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 0.707, "mscale_all_dim": 0.707},
        rms_norm_eps=1e-6, tie_word_embeddings=False, bos_token_id=0, eos_token_id=1, pad_token_id=0)
    torch.manual_seed(4800 if grouped else 4802)
    model = DeepseekV2ForCausalLM(cfg).to(torch.float32)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() == 1:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    model.eval()
    out = FIXTURES / "models" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    model = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(2, cfg.vocab_size, (1, 12), generator=g)
    write_reference(name, model, ids, {"prompt": None, "prompt_prefixed_with_bos": False})
    write_greedy(name, model, ids[0, :6].tolist(), 32)


def dense_family_model(name):
    """A random Llama-shaped dense model (see the module docstring)."""
    common = dict(vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                  rms_norm_eps=1e-5, bos_token_id=0, eos_token_id=1, pad_token_id=0)
    if name == "synthetic-llama":
        cfg = LlamaConfig(**common, tie_word_embeddings=False, rope_parameters={
            "rope_type": "llama3", "rope_theta": 10000.0, "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 32})
        cls = LlamaForCausalLM
    elif name == "synthetic-qwen2":
        cfg = Qwen2Config(**common, tie_word_embeddings=True, rope_parameters={"rope_type": "default",
                                                                              "rope_theta": 1000000.0})
        cls = Qwen2ForCausalLM
    elif name == "synthetic-mistral":
        # Window 5 on every layer: the 12-token prompt and 80 greedy tokens
        # (past a 64-key block) see only their last 5 positions.
        cfg = MistralConfig(**common, sliding_window=5, tie_word_embeddings=False,
                            rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
        cls = MistralForCausalLM
    elif name == "synthetic-qwen2-window":
        # Window 4 on layers 1 and 2 (max_window_layers 1), full attention on 0.
        cfg = Qwen2Config(**common, use_sliding_window=True, sliding_window=4, max_window_layers=1,
                          tie_word_embeddings=False, rope_parameters={"rope_type": "default",
                                                                      "rope_theta": 1000000.0})
        cls = Qwen2ForCausalLM
    elif name == "synthetic-gemma3":
        # Gemma 3: sandwich (1 + w) norms, scaled embeddings, GELU-tanh,
        # q/k norms; layers sliding (window 4, theta 1e4) / full (theta 1e6,
        # linear factor 2) / sliding; head_dim 32 != hidden / heads, and
        # query_pre_attn_scalar 24 != head_dim; untied head (random tied
        # models tend to repeat one token, which starves the chat tests;
        # synthetic-qwen2 covers a tied head).
        cfg = Gemma3TextConfig(**common, head_dim=32, query_pre_attn_scalar=24, sliding_window=4,
                               layer_types=["sliding_attention", "full_attention", "sliding_attention"],
                               rope_parameters={
                                   "full_attention": {"rope_type": "linear", "factor": 2.0, "rope_theta": 1000000.0},
                                   "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}},
                               tie_word_embeddings=False)
        cls = Gemma3ForCausalLM
    elif name == "synthetic-mixtral":
        # Mixtral: 6 experts top-2 on every layer (softmax, renormalized).
        cfg = MixtralConfig(**{**common, "intermediate_size": 32}, num_local_experts=6, num_experts_per_tok=2,
                            sliding_window=None, tie_word_embeddings=False,
                            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
        cls = MixtralForCausalLM
    elif name == "synthetic-qwen3-moe":
        # Qwen3-MoE: layer 0 dense (mlp_only_layers), 8 experts top-3
        # renormalized, q/k norms, head_dim 32 != hidden / heads.
        cfg = Qwen3MoeConfig(**common, head_dim=32, num_experts=8, num_experts_per_tok=3, moe_intermediate_size=32,
                             decoder_sparse_step=1, mlp_only_layers=[0], norm_topk_prob=True,
                             tie_word_embeddings=False,
                             rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
        cls = Qwen3MoeForCausalLM
    elif name == "synthetic-qwen2-moe":
        # Qwen2-MoE: MoE on layer 1 only (decoder_sparse_step 2), 6 experts
        # top-2 not renormalized, a gated shared expert, q/k/v biases.
        cfg = Qwen2MoeConfig(**common, num_experts=6, num_experts_per_tok=2, moe_intermediate_size=32,
                             shared_expert_intermediate_size=96, decoder_sparse_step=2, norm_topk_prob=False,
                             tie_word_embeddings=False,
                             rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
        cls = Qwen2MoeForCausalLM
    elif name == "synthetic-olmo2":
        # OLMo 2: post norms on the block outputs, q / k norms over the whole
        # projections, attention biases, head_dim 32 != hidden / heads.
        from transformers import Olmo2Config, Olmo2ForCausalLM
        cfg = Olmo2Config(**common, head_dim=32, attention_bias=True, tie_word_embeddings=False,
                          rope_parameters={"rope_type": "default", "rope_theta": 500000.0})
        cls = Olmo2ForCausalLM
    elif name == "synthetic-phi3":
        # Phi-3: fused qkv_proj and gate_up_proj, rope on half of each head,
        # a sliding window of 5 on every layer.
        from transformers import Phi3Config, Phi3ForCausalLM
        cfg = Phi3Config(**common, sliding_window=5, tie_word_embeddings=False,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5})
        cls = Phi3ForCausalLM
    elif name == "synthetic-phi3-longrope":
        # Phi-3.5 / Phi-4-mini rope: longrope on 3/4 of each head (6 pairs),
        # switch at 16. The engine takes the long factors at every position
        # for sessions whose context passes it (the tests' do), so the
        # reference is transformers with the long set forced; `short.json`
        # holds the prompt's last logits with the short set (context <= 16).
        from transformers import Phi3Config, Phi3ForCausalLM
        g = torch.Generator().manual_seed(7)
        short = (1 + 0.5 * torch.rand(6, generator=g)).tolist()
        long = (1 + 7 * torch.rand(6, generator=g)).tolist()
        cfg = Phi3Config(**common, head_dim=16, original_max_position_embeddings=16, tie_word_embeddings=True,
                         rope_parameters={"rope_type": "longrope", "rope_theta": 10000.0,
                                          "partial_rotary_factor": 0.75, "short_factor": short, "long_factor": long})
        cls = Phi3ForCausalLM
    elif name == "synthetic-starcoder2":
        # StarCoder2: LayerNorms with biases, ungated GELU-tanh MLP with
        # biases, q / k / v / o biases, a sliding window of 6, tied head.
        from transformers import Starcoder2Config, Starcoder2ForCausalLM
        cfg = Starcoder2Config(**common, sliding_window=6, use_bias=True, norm_epsilon=1e-5,
                               rope_parameters={"rope_type": "default", "rope_theta": 100000.0})
        cls = Starcoder2ForCausalLM
    elif name in ("synthetic-glm4", "synthetic-glm"):
        # GLM(-4): fused gate_up_proj, interleaved rope on half of each head
        # (the classes' default), q / k / v biases; GLM-4 adds norms on the
        # block outputs. head_dim 24 != hidden / heads.
        from transformers import Glm4Config, Glm4ForCausalLM, GlmConfig, GlmForCausalLM
        C, cls = (Glm4Config, Glm4ForCausalLM) if name == "synthetic-glm4" else (GlmConfig, GlmForCausalLM)
        cfg = C(**common, head_dim=24, attention_bias=True, tie_word_embeddings=False,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
    elif name == "synthetic-llama-mlp-bias":
        # Llama with mlp_bias (gate / up / down biases on a gated MLP) and
        # attention_bias.
        cfg = LlamaConfig(**common, mlp_bias=True, attention_bias=True, tie_word_embeddings=False,
                          rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
        cls = LlamaForCausalLM
    elif name == "synthetic-cohere":
        # Cohere: parallel attention + MLP from one LayerNorm (no bias),
        # interleaved rope, q / k / v / o biases, logits times 0.5, tied.
        from transformers import CohereConfig, CohereForCausalLM
        cfg = CohereConfig(**{k: v for k, v in common.items() if k != "rms_norm_eps"}, layer_norm_eps=1e-5,
                           logit_scale=0.5, attention_bias=True, use_qk_norm=False,
                           rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
        cls = CohereForCausalLM
    elif name == "synthetic-qwen3":
        cfg = Qwen3Config(**common, head_dim=32, attention_bias=True, tie_word_embeddings=False,
                          rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
        cls = Qwen3ForCausalLM
    else:
        raise ValueError(name)
    # Other seeds where 4321 gives a chat answer of one repeated token.
    torch.manual_seed({"synthetic-olmo2": 4601, "synthetic-cohere": 4705}.get(name, 4321))
    model = cls(cfg).to(torch.float32)
    # As synthetic_model: useful magnitudes, weights exact in BF16. Norm
    # weights near 1, biases small.
    # Gemma's norms store w for (1 + w): near 0 there.
    norm_base = 0.0 if name == "synthetic-gemma3" else 1.0
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif p.dim() == 1:
                p.copy_(norm_base + 0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    model.eval()
    out = FIXTURES / "models" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    model = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(2, cfg.vocab_size, (1, 12), generator=g)
    if name == "synthetic-phi3-longrope":
        with torch.inference_mode():
            short = model(input_ids=ids, use_cache=False).logits[0, -1].to(torch.float32)
        force_long_rope(model)
        (FIXTURES / "reference" / name).mkdir(parents=True, exist_ok=True)
    write_reference(name, model, ids, {"prompt": None, "prompt_prefixed_with_bos": False})
    if name == "synthetic-phi3-longrope":
        with torch.inference_mode():
            long = model(input_ids=ids, use_cache=False).logits[0, -1].to(torch.float32)
        print(f"short vs long logits differ by {float((short - long).abs().max()):.3g}")
        (FIXTURES / "reference" / name / "short.json").write_text(json.dumps(
            {"prompt_ids": ids[0].tolist(), "last_logits": short.tolist()}) + "\n")
    write_greedy(name, model, ids[0, :6].tolist(), 80 if name == "synthetic-mistral" else 32)


def capture_qwen4(model, input_ids):
    """Activations of a Qwen4-MoE text model, as {name: float32 [rows, features]}.
    Streams are [tokens, hc_count * hidden]."""
    caps = {}
    hooks = []

    def save(name, t):
        caps[name] = t.detach().to(torch.float32).reshape(-1, t.shape[-1]).contiguous().clone()

    def hook_out(name):
        def fn(_m, _inp, out):
            save(name, out[0] if isinstance(out, tuple) else out)
        return fn

    def hook_residual(name):
        def fn(_m, _inp, out):
            mixed, _streams, inject = out
            save(name + "_in", mixed)
            save(name + "_inject", inject)
        return fn

    m = model.model
    hooks.append(m.embed_tokens.register_forward_hook(hook_out("embed")))
    for i, layer in enumerate(m.layers):
        p = f"layers.{i}"

        def io(_m, inp, out, p=p):
            save(p + ".input", inp[0])
            save(p + ".output", out[0] if isinstance(out, tuple) else out)
        hooks.append(layer.register_forward_hook(io))
        if layer.ple is not None:
            hooks.append(layer.ple.register_forward_hook(hook_out(p + ".ple_out")))
            hooks.append(layer.ple.ple_embedding.register_forward_hook(hook_out(p + ".ple.ngram")))
            for name in ("key_proj", "value_proj"):
                hooks.append(getattr(layer.ple, name).register_forward_hook(hook_out(f"{p}.ple.{name}")))
        hooks.append(layer.attn_hyper_connection.register_forward_hook(hook_residual(p + ".attn")))
        hooks.append(layer.mlp_hyper_connection.register_forward_hook(hook_residual(p + ".ffn")))
        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        prefix = p + (".linear_attn" if layer.layer_type == "linear_attention" else ".self_attn")
        hooks.append(mixer.register_forward_hook(hook_out(p + ".attn_out")))
        for name, sub in mixer.named_children():
            if isinstance(sub, torch.nn.Linear) or "norm" in name:
                hooks.append(sub.register_forward_hook(hook_out(f"{prefix}.{name}")))
        if layer.layer_type != "linear_attention":
            def idx_hook(_m, _inp, out, p=p):
                save(p + ".indexer.indices", out.to(torch.float32))
            hooks.append(mixer.indexer.register_forward_hook(idx_hook))
            hooks.append(mixer.indexer.index_qk_proj.register_forward_hook(hook_out(p + ".indexer.index_qk_proj")))
        hooks.append(layer.mlp.register_forward_hook(hook_out(p + ".ffn_out")))

        def gate_hook(_m, _inp, out, p=p):
            logits, weights, indices = out
            save(p + ".router.logits", logits)
            order = indices.argsort(dim=-1)
            save(p + ".router.indices", indices.gather(-1, order).to(torch.float32))
            save(p + ".router.weights", weights.gather(-1, order))
        hooks.append(layer.mlp.gate.register_forward_hook(gate_hook))
        hooks.append(layer.mlp.shared_expert.register_forward_hook(hook_out(p + ".shared_out")))
        hooks.append(layer.mlp.shared_expert_gate.register_forward_hook(hook_out(p + ".shared_gate")))
    hooks.append(m.hyper_connection_mixer.register_forward_hook(hook_out("final_mix")))

    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False)
    for h in hooks:
        h.remove()
    caps["logits"] = out.logits[0].to(torch.float32).contiguous()
    caps["rope.inv_freq"] = m.rotary_emb.inv_freq.detach().to(torch.float32).reshape(1, -1).contiguous()
    return caps


def greedy_continuation(model, ids, steps, decode, guess=()):
    """Greedy tokens and their margins by full recomputation (no cache).
    `guess` (another copy's tokens) is checked in one pass; only what follows
    the first wrong token is computed again, so the result is the same."""
    seq, gen, margins, t0 = list(ids), [], [], time.time()
    while len(gen) < steps:
        ahead = list(guess[len(gen):steps - 1])
        logits = model(input_ids=torch.tensor([seq + ahead]), use_cache=False).logits[0, len(seq) - 1:].float()
        for k in range(len(ahead) + 1):
            top = torch.topk(logits[k], 2)
            gen.append(int(top.indices[0]))
            margins.append(float(top.values[0] - top.values[1]))
            seq.append(gen[-1])
            if k < len(ahead) and gen[-1] != ahead[k]:
                guess = ()
                break
        print(f"step {len(gen)}/{steps} ({time.time() - t0:.0f}s): {decode(gen)!r}", flush=True)
    return gen, margins


def greedy_guess():
    """The tokens of --guess GREEDY_JSON, if given."""
    if "--guess" not in sys.argv:
        return ()
    return json.loads(Path(sys.argv[sys.argv.index("--guess") + 1]).read_text())["generated"]


def deterministic_indexer():
    """Qwen4's indexer scores are sums of ReLUs, so groups often tie exactly
    (all heads negative: score 0). transformers' default selection uses
    torch.topk, whose order among ties is unspecified; its deterministic
    mode (a stable descending sort: the lowest index wins) is the rule the
    engine follows, so references are generated with it."""
    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4
    if getattr(q4.select_topk_indices, "_deterministic", False):
        return
    original = q4.select_topk_indices

    def select(scores, budget, deterministic=False):
        return original(scores, budget, deterministic=True)
    select._deterministic = True
    q4.select_topk_indices = select


def synthetic_qwen4_model(name="synthetic-qwen4", **shape):
    deterministic_indexer()
    cfg = Qwen4MoeTextConfig(**{**dict(
        vocab_size=256, hidden_size=64, num_hidden_layers=5,
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention",
                     "full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=96,
        hc_count=3, hc_lowrank=16,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_compress_ratio=4, indexer_budget=8,
        ple_layer_ids=[2], ple_embed_dim=32, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=64, ple_conv_kernel_size=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
        max_position_embeddings=512, rms_norm_eps=1e-6, tie_word_embeddings=False,
        bos_token_id=1, eos_token_id=1, pad_token_id=None, output_gate_type="sigmoid",
    ), **shape})
    torch.manual_seed(4321)
    model = Qwen4MoeForCausalLM(cfg).to(torch.float32)
    # Re-initialise with useful magnitudes, rounded to bf16 (as synthetic-mla).
    # (1 + w) RMSNorms get small weights; the gated norm multiplies by w.
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("A_log"):
                p.copy_(torch.empty_like(p).uniform_(0.5, 4.0).log())
            elif n.endswith("dt_bias"):
                p.copy_(0.5 * torch.randn_like(p))
            elif p.dim() == 1:
                plain = n.endswith("linear_attn.norm.weight")
                p.copy_((1.0 if plain else 0.0) + 0.1 * torch.randn_like(p))
            elif n.endswith("ngram_embedding.weight"):
                p.copy_(torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    model.eval()

    out = FIXTURES / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():
        f.unlink()
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    model = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(77)
    ids = torch.randint(2, cfg.vocab_size, (1, 40), generator=g)
    ids[0, 0] = cfg.bos_token_id
    ids[0, 21] = cfg.eos_token_id   # resets the n-gram history mid-prompt

    out_dir = FIXTURES / "reference" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    caps = capture_qwen4(model, ids)
    tensors = {"input_ids": ids[0].to(torch.int32).contiguous()}
    tensors.update(caps)
    save_file(tensors, str(out_dir / "forward.safetensors"), metadata={"generator": "make_fixtures.py"})
    manifest = {
        "model": name,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "compute_dtype": "float32",
        "input_ids": ids[0].tolist(),
        "prompt": None,
        "prompt_prefixed_with_bos": True,
        "tensors": {k: list(v.shape) for k, v in sorted(tensors.items())},
        "notes": [
            "Activations are reshaped to [tokens, features] (batch 1); streams are [tokens, hc_count*hidden].",
            "layers.N.input/output are the hyper-connection streams; attn_in/ffn_in the mixed block inputs;"
            " attn_inject/ffn_inject the per-stream injection weights.",
            "router.indices/weights are sorted by expert index per token (softmax router, top-k renormalised).",
            "indexer.indices: selected KV positions per token (-1 = none), in transformers' order;"
            " ties between groups go to the lowest index (deterministic selection).",
            "shared_out is before the sigmoid gate; shared_gate is the gate's logit.",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out_dir} ({len(tensors)} tensors)")
    write_greedy(name, model, ids[0, :10].tolist(), 24)
    add_mtp_head(out, attention_layer=2, hidden=cfg.hidden_size, streams=cfg.hc_count)


def add_mtp_head(out, attention_layer, hidden, streams):
    """A random MTP head (transformers ignores mtp.*, so the references above
    do not see it): one layer shaped as the main model's indexed-attention +
    MoE layer `attention_layer`, the final mixer's shape, fc_embedding /
    fc_hidden and their norms, as Qwen4-35B-A3B's mtp.* tensors. Written to
    mtp.safetensors with num_mtp_layers = 1 in config.json; it tests the
    engine's MTP head wiring and speculative decoding, not its numerics."""
    from safetensors import safe_open
    g = torch.Generator().manual_seed(9001)
    def init(name, like):
        if not like.is_floating_point():
            return like.clone()
        if like.dim() == 1:
            t = 0.1 * torch.randn(like.shape, generator=g)
        else:
            t = torch.randn(like.shape, generator=g) / math.sqrt(like.shape[-1])
        return t.to(torch.bfloat16)
    head = {}
    with safe_open(str(out / "model.safetensors"), framework="pt") as fh:
        for n in sorted(fh.keys()):
            if n.startswith(f"model.layers.{attention_layer}."):
                head["mtp.layers.0." + n[len(f"model.layers.{attention_layer}."):]] = init(n, fh.get_tensor(n))
            elif n.startswith("model.hyper_connection_mixer."):
                head["mtp." + n[len("model."):]] = init(n, fh.get_tensor(n))
    for n in ("fc_embedding", "fc_hidden"):
        head[f"mtp.{n}.weight"] = init(n, torch.empty(hidden, hidden))
    head["mtp.pre_fc_norm_embedding.weight"] = init("", torch.empty(hidden))
    head["mtp.pre_fc_norm_hidden.weight"] = init("", torch.empty(streams * hidden))
    save_file({k: v.contiguous() for k, v in head.items()}, str(out / "mtp.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((out / "config.json").read_text())
    cfg["num_mtp_layers"] = 1
    cfg["mtp_layer_types"] = ["indexed_attention"]
    (out / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out / 'mtp.safetensors'} ({len(head)} tensors)")


def dequantize_int4(packed, scale, shape, group):
    """Decode compressed-tensors pack-quantized int4 (written independently
    of tools/quantize_int4.py): value k of each int32 word at bits 4k, q+8."""
    out, inn = shape
    words = packed.to(torch.int64) & 0xFFFFFFFF
    q = torch.stack([((words >> (4 * k)) & 0xF) - 8 for k in range(8)], dim=2).reshape(out, inn)
    return q.to(torch.float32) * scale.to(torch.float32).repeat_interleave(group, dim=1)


def synthetic_int4_model():
    int4_fixture("synthetic-mla", "synthetic-int4", [], "routed experts")


def int4_fixture(src_name, dst_name, flags, what):
    """`src_name` converted by quantize_int4.py with `flags`; the reference
    is transformers on the converted weights dequantised exactly to float32
    (by dequantize_int4, independent of the converter)."""
    import subprocess
    from safetensors import safe_open
    src = FIXTURES / "models" / src_name
    dst = FIXTURES / "models" / dst_name
    if dst.exists():
        for f in dst.iterdir():
            f.unlink()
    subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "quantize_int4.py"), *flags, str(src), str(dst)],
                   check=True)
    cfg = json.loads((dst / "config.json").read_text())
    group = cfg["quantization_config"]["config_groups"]["group_0"]["weights"]["group_size"]

    # Float32 checkpoint with the dequantised experts, for transformers.
    tensors = {}
    for f in sorted(dst.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as fh:
            for n in fh.keys():
                tensors[n] = fh.get_tensor(n)
    deq = {}
    for n, t in tensors.items():
        if n.endswith(".weight_packed"):
            base = n[: -len("_packed")]
            shape = tensors[base + "_shape"].tolist()
            deq[base] = dequantize_int4(t, tensors[base + "_scale"], shape, group)
        elif not n.endswith((".weight_scale", ".weight_shape")):
            deq[n] = t.to(torch.float32)
    if cfg.get("model_type") == "granitemoehybrid":
        # transformers reads Granite's experts fused: [E, 2I, H] gate rows first, [E, H, I].
        import re
        per = re.compile(r"^(.*\.block_sparse_moe\.)experts\.(\d+)\.(gate|up|down)_proj\.weight$")
        parts = {}
        for n in list(deq):
            m = per.match(n)
            if m:
                parts.setdefault(m.group(1), {})[(int(m.group(2)), m.group(3))] = deq.pop(n)
        for p, d in parts.items():
            experts = range(1 + max(e for e, _ in d))
            deq[p + "input_linear.weight"] = torch.stack([torch.cat([d[(e, "gate")], d[(e, "up")]]) for e in experts])
            deq[p + "output_linear.weight"] = torch.stack([d[(e, "down")] for e in experts])
        # The converter's split is the source's layout: each re-fused tensor is
        # the source's within int4 rounding (a gate / up swap or a wrong expert
        # would be off by about the weights' own size).
        from safetensors.torch import load_file
        source = {}
        for f in sorted(src.glob("*.safetensors")):
            source.update(load_file(str(f)))
        for p in parts:
            for n in ("input_linear.weight", "output_linear.weight"):
                ref, got = source[p + n].float(), deq[p + n]
                rel = ((got - ref).norm(dim=-1) / ref.norm(dim=-1)).max().item()
                assert rel < 0.2, (p + n, rel)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        plain = {k: v for k, v in cfg.items() if k != "quantization_config"}
        (Path(tmp) / "config.json").write_text(json.dumps(plain))
        save_file({k: v.contiguous() for k, v in deq.items()}, str(Path(tmp) / "model.safetensors"),
                  metadata={"format": "pt"})
        # A multimodal wrapper (Muse Glimmer) loads through its own class; the
        # converter dropped its vision tower, which text never reaches.
        auto = AutoModelForCausalLM
        if "text_config" in cfg:
            from transformers import AutoModelForImageTextToText as auto
        model = auto.from_pretrained(tmp, dtype=torch.float32)
    model.eval()
    ref = json.loads((FIXTURES / "reference" / src_name / "manifest.json").read_text())
    ids = torch.tensor([ref["input_ids"]])
    write_reference(dst_name, model, ids,
                    {"prompt": None, "prompt_prefixed_with_bos": False,
                     "weights": "%s int4 (group %d), dequantised exactly to float32" % (what, group)})
    write_greedy(dst_name, model, ids[0, :6].tolist(), 32)


FP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def quantize_mxfp4(w):
    """w [E, out, in] -> (blocks [E, out, in/32, 16] U8, scales [E, out, in/32] U8)
    in OpenAI's gpt-oss layout: group exponent e8m0 with 2^(e - 127) * 6 >=
    the group's max |w|, codes the nearest e2m1 value (ties to the lower
    code), element 2b of a group in byte b's low nibble."""
    E, out, inn = w.shape
    g = w.float().reshape(E, out, inn // 32, 32)
    amax = g.abs().amax(dim=3).clamp(min=1e-30)
    e = torch.ceil(torch.log2(amax / 6)).clamp(-125, 125).to(torch.int32) + 127
    scaled = g / torch.ldexp(torch.ones_like(amax), e - 127).unsqueeze(3)
    lut = torch.tensor(FP4_VALUES)
    codes = (scaled.unsqueeze(4) - lut).abs().argmin(dim=4)          # [E, out, G, 32]
    lo, hi = codes[..., 0::2], codes[..., 1::2]
    blocks = (lo | (hi << 4)).to(torch.uint8)
    return blocks.contiguous(), e.to(torch.uint8).contiguous()


def gpt_oss_fixtures():
    """synthetic-gpt-oss (int4 experts) and synthetic-gpt-oss-mxfp4 (FP4
    experts) from one random gpt-oss; see the module docstring."""
    import subprocess
    import tempfile
    from safetensors import safe_open
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
    cfg = GptOssConfig(vocab_size=256, hidden_size=64, intermediate_size=64, num_hidden_layers=3,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=32, num_local_experts=6,
                       num_experts_per_tok=2, sliding_window=4,
                       layer_types=["sliding_attention", "full_attention", "sliding_attention"],
                       swiglu_limit=1.0, max_position_embeddings=256, rms_norm_eps=1e-5,
                       bos_token_id=0, eos_token_id=1, pad_token_id=0, tie_word_embeddings=False,
                       rope_parameters={"rope_type": "yarn", "rope_theta": 150000.0, "factor": 32.0,
                                        "beta_fast": 32.0, "beta_slow": 1.0, "truncate": False,
                                        "original_max_position_embeddings": 4096})
    torch.manual_seed(2472)
    model = GptOssForCausalLM(cfg).to(torch.float32)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("sinks"):
                p.copy_(torch.randn_like(p))                       # around the scores, so they matter
            elif n.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif p.dim() == 1:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif p.dim() == 3:                                     # experts: [E, in, out]
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[1]))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    model.eval()
    g = torch.Generator().manual_seed(99)
    ids = torch.randint(2, cfg.vocab_size, (1, 12), generator=g)
    state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
    expert_keys = [k for k in state if ".mlp.experts." in k and not k.endswith("_bias")]

    def convert(src, dst):
        if dst.exists():
            shutil.rmtree(dst)
        subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "quantize_int4.py"), str(src), str(dst)],
                       check=True)

    def finish(name, experts, what):
        ref = GptOssForCausalLM(cfg).to(torch.float32)
        sd = {k: v.to(torch.float32) for k, v in state.items()}
        sd.update(experts)
        ref.load_state_dict(sd, strict=True)
        ref.eval()
        write_reference(name, ref, ids, {"prompt": None, "prompt_prefixed_with_bos": False, "weights": what})
        write_greedy(name, ref, ids[0, :6].tolist(), 32)

    with tempfile.TemporaryDirectory() as tmp:
        # int4: transformers' fused float layout through the converter.
        src = Path(tmp) / "float"
        src.mkdir()
        model.to(torch.bfloat16).save_pretrained(src, safe_serialization=True)
        model.to(torch.float32)
        dst = FIXTURES / "models" / "synthetic-gpt-oss"
        convert(src, dst)
        t = {}
        for f in sorted(dst.glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as fh:
                t.update({n: fh.get_tensor(n) for n in fh.keys()})
        experts = {}
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}.mlp.experts."
            def deq(e, m):
                b = f"{p}{e}.{m}.weight"
                return dequantize_int4(t[b + "_packed"], t[b + "_scale"], t[b + "_shape"].tolist(), 32)
            gu = torch.empty(cfg.num_local_experts, cfg.hidden_size, 2 * cfg.intermediate_size)
            for e in range(cfg.num_local_experts):
                gu[e][:, 0::2] = deq(e, "gate_proj").T
                gu[e][:, 1::2] = deq(e, "up_proj").T
            experts[p + "gate_up_proj"] = gu
            experts[p + "down_proj"] = torch.stack([deq(e, "down_proj").T for e in range(cfg.num_local_experts)])
        finish("synthetic-gpt-oss", experts, "routed experts int4 (group 32), dequantised exactly to float32")

        # MXFP4: an OpenAI-layout checkpoint (blocks [E, out, in/32, 16]).
        src = Path(tmp) / "mxfp4"
        src.mkdir()
        tensors = {k: v for k, v in state.items() if k not in expert_keys}
        experts = {}
        for k in expert_keys:
            w = state[k].to(torch.float32).transpose(1, 2)            # [E, out, in]
            blocks, scales = quantize_mxfp4(w)
            tensors[k + "_blocks"], tensors[k + "_scales"] = blocks, scales
            experts[k] = convert_moe_packed_tensors(blocks, scales, dtype=torch.float32)
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(src / "model.safetensors"),
                  metadata={"format": "pt"})
        c = json.loads((Path(tmp) / "float" / "config.json").read_text())
        c["quantization_config"] = {"quant_method": "mxfp4",
                                    "modules_to_not_convert": ["model.layers.*.self_attn", "model.layers.*.mlp.router",
                                                               "model.embed_tokens", "lm_head"]}
        (src / "config.json").write_text(json.dumps(c, indent=2) + "\n")
        convert(src, FIXTURES / "models" / "synthetic-gpt-oss-mxfp4")
        finish("synthetic-gpt-oss-mxfp4", experts,
               "routed experts MXFP4, dequantised by transformers' convert_moe_packed_tensors")


def qwen3_5_fixture(name="synthetic-qwen3_5", moe=False, seed=4356):
    """A random Qwen3.5 text model (transformers' Qwen3_5ForCausalLM /
    Qwen3_5MoeForCausalLM): Gated DeltaNet and output-gated attention layers
    (L L F L F), per-head (1 + w) q / k norms, partial half-split rope (a
    quarter of each head; M-RoPE sections, which reduce to plain rope for
    text), (1 + w) RMSNorms; dense SwiGLU, or softmax top-2 of 8 experts
    plus a sigmoid-gated shared expert. A 40-token prompt so prefill runs
    the chunked DeltaNet kernels over more than one group."""
    common = dict(
        vocab_size=256, hidden_size=64, num_hidden_layers=5,
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
        max_position_embeddings=512, rms_norm_eps=1e-6, tie_word_embeddings=False,
        bos_token_id=1, eos_token_id=1, pad_token_id=None)
    if moe:
        from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM
        cfg = Qwen3_5MoeTextConfig(**common, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
                                   shared_expert_intermediate_size=96)
        cls = Qwen3_5MoeForCausalLM
    else:
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        cfg = Qwen3_5TextConfig(**common, intermediate_size=96)
        cls = Qwen3_5ForCausalLM
    torch.manual_seed(seed)
    model = cls(cfg).to(torch.float32)
    # As synthetic-qwen4: (1 + w) RMSNorms small weights, the gated norm w near 1.
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("A_log"):
                p.copy_(torch.empty_like(p).uniform_(0.5, 4.0).log())
            elif n.endswith("dt_bias"):
                p.copy_(0.5 * torch.randn_like(p))
            elif p.dim() == 1:
                plain = n.endswith("linear_attn.norm.weight")
                p.copy_((1.0 if plain else 0.0) + 0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    model.eval()
    dst = FIXTURES / "models" / name
    if dst.exists():
        shutil.rmtree(dst)
    model.to(torch.bfloat16).save_pretrained(dst, safe_serialization=True)
    # As the published checkpoints: A_log and the gated norm's weight F32
    # beside BF16 dt_bias (same values: they were rounded to BF16 above).
    from safetensors.torch import load_file, save_file
    for f in dst.glob("*.safetensors"):
        t = load_file(f)
        t = {k: (v.to(torch.float32) if k.endswith("linear_attn.A_log") or k.endswith("linear_attn.norm.weight") else v)
             for k, v in t.items()}
        save_file(t, f, metadata={"format": "pt"})
    model = AutoModelForCausalLM.from_pretrained(dst, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(77)
    ids = torch.randint(2, cfg.vocab_size, (1, 40), generator=g)
    write_reference(name, model, ids, {"prompt": None, "prompt_prefixed_with_bos": False, "weights": "bf16 -> float32"})
    write_greedy(name, model, ids[0, :10].tolist(), 32)


def muse_glimmer_fixture(name="synthetic-muse-glimmer", seed=4810, cap=4.0):
    """A random Muse Glimmer (transformers' MuseGlimmerForConditionalGeneration,
    text only; the vision tower one narrow layer, never run): sandwich
    (1 + w) norms with eps 0.05 before blocks and 1e-6 after (far apart so
    mixing them up shows), a plain final norm, the weightless embedding and
    q / k norms, queries times qk_scale_factor, the gate_proj output gate,
    sliding (window 4) and full NoPE layers (S S S F S F), logits times
    output_multiplier then capped at 4 so the cap acts (seed: greedy margins
    0.015 here, 0.0075 in its int4 copy)."""
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration, AutoModelForImageTextToText
    types = ["sliding_attention"] * 3 + ["full_attention"] + ["sliding_attention", "full_attention"]
    text = dict(vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, hidden_activation="silu", max_position_embeddings=512,
                rms_norm_eps=0.05, post_norm_eps=1e-6, sliding_window=4, layer_types=types,
                layer_rope_theta=[0 if t == "full_attention" else 10000.0 for t in types],
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
                qk_scale_factor=3.87, output_multiplier=1.7, final_logit_softcapping=cap,
                tie_word_embeddings=False, bos_token_id=1, eos_token_id=1, pad_token_id=0)
    vision = dict(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=1,
                  layer_types=["full_attention"])
    cfg = MuseGlimmerConfig(text_config=text, vision_config=vision, out_hidden_size=32, projector_hidden_size=32)
    torch.manual_seed(seed)
    model = MuseGlimmerForConditionalGeneration(cfg).to(torch.float32)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.dim() == 1:
                # (1 + w) layer norms store w near 0; the final norm w near 1.
                base = 1.0 if n.endswith("language_model.norm.weight") or "vision" in n else 0.0
                p.copy_(base + 0.1 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    model.eval()
    dst = FIXTURES / "models" / name
    if dst.exists():
        shutil.rmtree(dst)
    model.to(torch.bfloat16).save_pretrained(dst, safe_serialization=True)
    model = AutoModelForImageTextToText.from_pretrained(dst, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(77)
    ids = torch.randint(2, 256, (1, 12), generator=g)
    write_reference(name, model, ids, {"prompt": None, "prompt_prefixed_with_bos": False, "weights": "bf16 -> float32"})
    write_greedy(name, model, ids[0, :6].tolist(), 32)


def init_mamba_model(model):
    """Random weights for a Mamba2 hybrid, A_log / dt_bias / D / norms in their
    usual ranges, rounded to BF16."""
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("A_log"):
                p.copy_(torch.log(torch.rand_like(p) * 8 + 0.5))
            elif n.endswith("dt_bias"):
                p.copy_(0.5 * torch.randn_like(p) - 1.0)
            elif n.endswith(".D") or n.endswith("norm.weight") or n.endswith("layernorm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif n.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif "conv1d.weight" in n:
                p.copy_(0.5 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))


def bamba_fixture(name="synthetic-bamba", seed=4300, attn=(2,), rope=None):
    """A random Bamba (transformers' BambaForCausalLM): Mamba2 layers (2
    groups, chunk 8) around one attention layer with rope on half of each
    head (BambaConfig's partial_rotary_factor 0.5), plain pre-norm SwiGLU."""
    from transformers import BambaConfig, BambaForCausalLM
    cfg = BambaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, attn_layer_indices=list(attn),
        mamba_n_heads=8, mamba_d_head=16, mamba_d_state=16, mamba_n_groups=2, mamba_d_conv=4, mamba_expand=2,
        mamba_chunk_size=8, mamba_conv_bias=True, mamba_proj_bias=False,
        max_position_embeddings=256, rms_norm_eps=1e-5, bos_token_id=0, eos_token_id=1, pad_token_id=0,
        rope_parameters={"rope_type": "default", "rope_theta": 500.0, **(rope or {})},
        tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = BambaForCausalLM(cfg).to(torch.float32)
    init_mamba_model(model)
    model.eval()
    dst = FIXTURES / "models" / name
    if dst.exists():
        shutil.rmtree(dst)
    model.to(torch.bfloat16).save_pretrained(dst, safe_serialization=True)
    # Reload from disk so the reference reflects exactly what was saved (a
    # BF16 round trip in memory would also round the rope's inv_freq buffer).
    model = AutoModelForCausalLM.from_pretrained(dst, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(77)
    ids = torch.randint(2, cfg.vocab_size, (1, 12), generator=g)
    write_reference(name, model, ids, {"prompt": None, "prompt_prefixed_with_bos": False, "weights": "bf16 -> float32"})
    write_greedy(name, model, ids[0, :6].tolist(), 32)


def falcon_h1_fixture(name="synthetic-falcon-h1", seed=4403, rms_norm=True):
    """A random Falcon-H1 (transformers' FalconH1ForCausalLM): every layer
    Mamba2 and attention side by side, every multiplier away from 1 (the
    muP vector's five sections differ), head_dim != hidden / heads,
    mamba_d_ssm != expand * hidden, 2 Mamba groups, chunk 8. `rms_norm`:
    the gated output norm (norm before the gate, the class default), else
    the gate alone (Falcon-H1-0.5B's setting)."""
    from transformers import FalconH1Config, FalconH1ForCausalLM
    cfg = FalconH1Config(
        vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=24,
        mamba_d_ssm=96, mamba_n_heads=6, mamba_d_head=16, mamba_d_state=16, mamba_n_groups=2, mamba_d_conv=4,
        mamba_expand=2, mamba_chunk_size=8, mamba_conv_bias=True, mamba_proj_bias=False,
        mamba_rms_norm=rms_norm, mamba_norm_before_gate=True,
        embedding_multiplier=2.5, lm_head_multiplier=0.5, mlp_multipliers=[0.75, 0.6], key_multiplier=0.4,
        attention_in_multiplier=1.3, attention_out_multiplier=0.8, ssm_in_multiplier=1.25,
        ssm_out_multiplier=0.7, ssm_multipliers=[0.35, 0.25, 0.6, 0.5, 0.9],
        max_position_embeddings=256, rms_norm_eps=1e-5, bos_token_id=0, eos_token_id=1, pad_token_id=0,
        rope_parameters={"rope_type": "default", "rope_theta": 500.0},
        tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = FalconH1ForCausalLM(cfg).to(torch.float32)
    init_mamba_model(model)
    model.eval()
    dst = FIXTURES / "models" / name
    if dst.exists():
        shutil.rmtree(dst)
    model.to(torch.bfloat16).save_pretrained(dst, safe_serialization=True)
    model = AutoModelForCausalLM.from_pretrained(dst, dtype=torch.float32)   # as saved (see bamba_fixture)
    model.eval()
    g = torch.Generator().manual_seed(77)
    ids = torch.randint(2, cfg.vocab_size, (1, 12), generator=g)
    write_reference(name, model, ids, {"prompt": None, "prompt_prefixed_with_bos": False, "weights": "bf16 -> float32"})
    write_greedy(name, model, ids[0, :6].tolist(), 32)


def nemotron_h_fixture(name="synthetic-nemotron-h", seed=4504, moe=False, latent=None, expert_inter=32):
    """A random dense Nemotron-H (transformers' NemotronHForCausalLM): one
    block per layer (Mamba2, NoPE attention or an ungated relu2 MLP, each
    after its own norm), 2 Mamba groups, chunk 8, head_dim != hidden / heads.
    `moe`: MoE blocks too (Nemotron 3): 8 ungated relu2 experts top 2 in 2
    groups (1 kept), a random correction bias, scaling 2.5, the shared
    expert; `latent`: moe_latent_size (fc1 / fc2 around the experts);
    `expert_inter`: expert width (160: whole and partial thin tiles of the
    up-only kernels, 128 outputs each)."""
    from transformers import NemotronHConfig, NemotronHForCausalLM
    types = (["linear_attention", "moe", "full_attention", "moe", "mlp", "moe"] if moe else
             ["linear_attention", "mlp", "full_attention", "mlp", "linear_attention", "mlp"])
    extra = dict(n_routed_experts=8, num_experts_per_tok=2, n_group=2, topk_group=1, moe_intermediate_size=expert_inter,
                 moe_shared_expert_intermediate_size=48, routed_scaling_factor=2.5, norm_topk_prob=True,
                 moe_latent_size=latent) if moe else {}
    cfg = NemotronHConfig(
        vocab_size=256, hidden_size=64, intermediate_size=96, **extra,
        layers_block_type=types,
        num_attention_heads=4, num_key_value_heads=2, head_dim=24,
        mamba_num_heads=8, mamba_head_dim=16, ssm_state_size=16, n_groups=2, conv_kernel=4, chunk_size=8,
        use_conv_bias=True, use_bias=False, mlp_hidden_act="relu2",
        max_position_embeddings=256, layer_norm_epsilon=1e-5, bos_token_id=0, eos_token_id=1, pad_token_id=0,
        tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = NemotronHForCausalLM(cfg).to(torch.float32)
    init_mamba_model(model)
    with torch.no_grad():   # the block norms are named `norm`: usual ranges for them too
        for n, prm in model.named_parameters():
            if n.endswith(".norm.weight") or n.endswith("norm_f.weight"):
                prm.copy_(1.0 + 0.2 * torch.randn_like(prm))
        for n, buf in model.named_buffers():   # selection-only: big enough to move choices
            if n.endswith("e_score_correction_bias"):
                buf.copy_(0.3 * torch.randn_like(buf))
    model.eval()
    dst = FIXTURES / "models" / name
    if dst.exists():
        shutil.rmtree(dst)
    model.to(torch.bfloat16).save_pretrained(dst, safe_serialization=True)
    model = AutoModelForCausalLM.from_pretrained(dst, dtype=torch.float32)   # as saved (see bamba_fixture)
    model.eval()
    g = torch.Generator().manual_seed(77)
    ids = torch.randint(2, cfg.vocab_size, (1, 12), generator=g)
    write_reference(name, model, ids, {"prompt": None, "prompt_prefixed_with_bos": False, "weights": "bf16 -> float32"})
    write_greedy(name, model, ids[0, :6].tolist(), 32)


def granite_hybrid_fixture(name="synthetic-granite", experts=0, seed=4244):
    """A random Granite 4.0-H (transformers' GraniteMoeHybridForCausalLM):
    Mamba2 layers around one NoPE attention layer, 2 Mamba groups (so heads
    map to groups), the multipliers away from 1, and a Mamba chunk of 8 so
    transformers' chunked scan spans chunks (padding included). `experts`:
    routed experts (top 2, intermediate 32) beside the shared MLP (Granite
    Tiny's shape); 0: dense."""
    cfg = GraniteMoeHybridConfig(
        vocab_size=256, hidden_size=64, intermediate_size=32 if experts else 96, shared_intermediate_size=96,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, num_local_experts=experts,
        num_experts_per_tok=2 if experts else 0,
        layer_types=["mamba", "mamba", "attention", "mamba"], position_embedding_type="nope",
        mamba_n_heads=8, mamba_d_head=16, mamba_d_state=16, mamba_n_groups=2, mamba_d_conv=4, mamba_expand=2,
        mamba_chunk_size=8, mamba_conv_bias=True, mamba_proj_bias=False,
        embedding_multiplier=3.0, residual_multiplier=0.5, attention_multiplier=0.125, logits_scaling=2.5,
        max_position_embeddings=256, rms_norm_eps=1e-5, bos_token_id=0, eos_token_id=1, pad_token_id=0,
        tie_word_embeddings=False)   # a random tied model repeats one token (chat tests need text)
    torch.manual_seed(seed)
    model = GraniteMoeHybridForCausalLM(cfg).to(torch.float32)
    init_mamba_model(model)
    model.eval()
    dst = FIXTURES / "models" / name
    if dst.exists():
        shutil.rmtree(dst)
    model.to(torch.bfloat16).save_pretrained(dst, safe_serialization=True)
    # Reload from disk so the reference reflects exactly what was saved (a
    # BF16 round trip in memory would also round the rope's inv_freq buffer).
    model = AutoModelForCausalLM.from_pretrained(dst, dtype=torch.float32)
    model.eval()
    g = torch.Generator().manual_seed(77)
    ids = torch.randint(2, cfg.vocab_size, (1, 12), generator=g)
    write_reference(name, model, ids, {"prompt": None, "prompt_prefixed_with_bos": False, "weights": "bf16 -> float32"})
    write_greedy(name, model, ids[0, :6].tolist(), 32)


def check_fused_experts(src, converted, flags=()):
    """The published Qwen4 checkpoint fuses experts (gate_up_proj [E, 2I, H],
    down_proj [E, H, I]); save_pretrained writes them per expert. Builds the
    fused layout from `src`, checks transformers loads it to the same logits
    (so the converter's gate-rows-first split is transformers' reading), and
    that converting it gives exactly the tensors in `converted`."""
    import re
    import subprocess
    import tempfile
    from safetensors.torch import load_file
    per = re.compile(r"^(.*\.mlp\.experts\.)(\d+)\.(gate|up|down)_proj\.weight$")
    files = {}   # source file -> its tensors with experts fused
    for f in sorted(src.glob("*.safetensors")):
        groups = {}
        fused = {}
        for n, v in load_file(str(f)).items():
            m = per.match(n)
            if m:
                groups.setdefault(m.group(1), {})[(int(m.group(2)), m.group(3))] = v
            else:
                fused[n] = v
        for prefix, g in groups.items():
            e = 1 + max(i for i, _ in g)
            fused[prefix + "gate_up_proj"] = torch.stack([torch.cat([g[(i, "gate")], g[(i, "up")]]) for i in range(e)])
            fused[prefix + "down_proj"] = torch.stack([g[(i, "down")] for i in range(e)])
        files[f.name] = fused
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "fused", Path(tmp) / "fused-int4"
        a.mkdir()
        for f in ["config.json", "generation_config.json"]:
            shutil.copy2(src / f, a / f)
        for name, fused in files.items():
            save_file({k: v.contiguous() for k, v in fused.items()}, str(a / name), metadata={"format": "pt"})
        ids = torch.tensor([[1, 5, 9, 200, 31, 77, 1, 3]])
        with torch.inference_mode():
            l1 = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32).eval()(input_ids=ids).logits
            l2 = AutoModelForCausalLM.from_pretrained(a, dtype=torch.float32).eval()(input_ids=ids).logits
        assert torch.equal(l1, l2), "fused layout loads differently"
        subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "quantize_int4.py"), *flags, str(a), str(b)],
                       check=True, capture_output=True)
        names = sorted(f.name for f in b.glob("*.safetensors"))
        assert names == sorted(f.name for f in converted.glob("*.safetensors")), names
        for f in names:
            x, y = load_file(str(b / f)), load_file(str(converted / f))
            assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x), f"fused conversion differs: {f}"
    print("fused experts: transformers logits identical, conversion identical")


def synthetic_qwen4_int4_model(name="synthetic-qwen4-int4", flags=()):
    """synthetic-qwen4 through tools/quantize_int4.py `flags`: int4 routed
    experts (with --linears / --head also attention, shared experts,
    DeltaNet's qkv / z / out and the head) and the int8-per-row n-gram table
    in its own file. The reference is transformers on the exactly
    dequantised weights."""
    import subprocess
    import tempfile
    from safetensors import safe_open
    deterministic_indexer()
    src = FIXTURES / "models" / "synthetic-qwen4"
    dst = FIXTURES / "models" / name
    if dst.exists():
        for f in dst.iterdir():
            f.unlink()
    subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "quantize_int4.py"), *flags, str(src), str(dst)], check=True)
    cfg = json.loads((dst / "config.json").read_text())
    group = cfg["quantization_config"]["config_groups"]["group_0"]["weights"]["group_size"]
    assert (dst / "ngram-model.safetensors").exists()
    check_fused_experts(src, dst, flags)

    tensors = {}
    for f in sorted(dst.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as fh:
            for n in fh.keys():
                tensors[n] = fh.get_tensor(n)
    deq = {}
    for n, t in tensors.items():
        if n.endswith(".weight_packed"):
            base = n[: -len("_packed")]
            deq[base] = dequantize_int4(t, tensors[base + "_scale"], tensors[base + "_shape"].tolist(), group)
        elif t.dtype == torch.int8:   # n-gram rows (written independently of the converter)
            deq[n] = t[:, :-4].to(torch.float32) * t[:, -4:].contiguous().view(torch.float32)
        elif n.endswith((".weight_scale", ".weight_shape")):
            continue
        else:
            deq[n] = t if t.dtype == torch.int64 else t.to(torch.float32)
    with tempfile.TemporaryDirectory() as tmp:
        plain = {k: v for k, v in cfg.items() if k != "quantization_config"}
        (Path(tmp) / "config.json").write_text(json.dumps(plain))
        save_file({k: v.contiguous() for k, v in deq.items()}, str(Path(tmp) / "model.safetensors"),
                  metadata={"format": "pt"})
        model = AutoModelForCausalLM.from_pretrained(tmp, dtype=torch.float32)
    model.eval()
    ref = json.loads((FIXTURES / "reference" / "synthetic-qwen4" / "manifest.json").read_text())
    ids = torch.tensor([ref["input_ids"]])
    out_dir = FIXTURES / "reference" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False).logits[0].to(torch.float32).contiguous()
    save_file({"input_ids": ids[0].to(torch.int32).contiguous(), "logits": logits},
              str(out_dir / "forward.safetensors"), metadata={"generator": "make_fixtures.py"})
    (out_dir / "manifest.json").write_text(json.dumps({
        "model": name,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "compute_dtype": "float32",
        "input_ids": ids[0].tolist(),
        "prompt": None,
        "prompt_prefixed_with_bos": True,
        "tensors": {"input_ids": list(ids[0].shape), "logits": list(logits.shape)},
        "notes": ["%s int4 (group %d) and n-gram table int8 per row, dequantised exactly to"
                  " float32; deterministic indexer selection."
                  % ("every Linear and the head" if flags else "routed experts", group)],
    }, indent=1) + "\n")
    print(f"wrote {out_dir}")
    write_greedy(name, model, ids[0, :10].tolist(), 24)


def split_whitespaces_or_nonwhitespaces(s, max_len):
    """Copy of Moonshot's _split_whitespaces_or_nonwhitespaces."""
    cur_len = 0
    cur_space = s[0].isspace() if len(s) > 0 else False
    start = 0
    for i in range(len(s)):
        now_space = s[i].isspace()
        if cur_space ^ now_space:
            cur_len = 1
            cur_space = now_space
        else:
            cur_len += 1
            if cur_len > max_len:
                yield s[start:i]
                start = i
                cur_len = 1
    yield s[start:]


def kimi_encode(enc, text, allow_special=True):
    """Moonshot's TikTokenTokenizer.encode with default arguments; without
    allow_special, special-token text is ordinary (disallowed_special=())."""
    ids = []
    for i in range(0, len(text), 400_000):
        for sub in split_whitespaces_or_nonwhitespaces(text[i:i + 400_000], 25_000):
            ids.extend(enc.encode(sub, allowed_special="all") if allow_special
                       else enc.encode(sub, disallowed_special=()))
    return ids


def kimi_encoding(name, num_reserved=256):
    """tiktoken.Encoding as Moonshot's tokenization_kimi.py builds it.
    Returns (encoding, tokenizer config, base vocabulary size, specials)."""
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    path = MODELS / f"{name}-tokenizer"
    if not (path / "tiktoken.model").exists():
        sys.exit(f"missing {path}: run tools/fetch_models.sh tokenizers")
    cfg = json.loads((path / "tokenizer_config.json").read_text())
    names = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
    ranks = load_tiktoken_bpe(str(path / "tiktoken.model"))
    n = len(ranks)
    special = {names.get(i, f"<|reserved_token_{i}|>"): i for i in range(n, n + num_reserved)}
    enc = tiktoken.Encoding(name=name, pat_str=KIMI_PATTERN, mergeable_ranks=ranks, special_tokens=special)
    return enc, cfg, n, special


def tiktoken_tokenizer(name, num_reserved=256):
    import tiktoken

    enc, cfg, n, special = kimi_encoding(name, num_reserved)

    cases = []
    for text in TOKENIZER_CASES + TIKTOKEN_EXTRA_CASES:
        ids = kimi_encode(enc, text)
        cases.append({
            "text": text,
            "ids": ids,
            "ids_ordinary": kimi_encode(enc, text, allow_special=False),
            "decoded": enc.decode(ids),
            "decoded_skip_special": enc.decode([i for i in ids if i < n]),
        })
    long_cases = []
    for text in TIKTOKEN_LONG_CASES:
        ids = kimi_encode(enc, text)
        long_cases.append({"text": text, "ids": ids})
    out_dir = FIXTURES / "reference" / f"{name}-tokenizer"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer_cases.json").write_text(json.dumps({
        "bos_token_id": special[cfg["bos_token"]],
        "eos_token_id": special[cfg["eos_token"]],
        "num_base_tokens": n,
        "tiktoken_version": tiktoken.__version__,
        "cases": cases,
        "long_cases": long_cases,
    }, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out_dir} ({len(cases)} + {len(long_cases)} cases)")


def qwen4_encoding(path, name="qwen4-35b-a3b"):
    """tiktoken.Encoding as Qwen4Tokenizer builds it from a directory holding
    tiktoken.model, tokenizer_config.json and config.json.
    Returns (encoding, tokenizer config, base vocabulary size, specials, vocab size)."""
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    cfg = json.loads((path / "tokenizer_config.json").read_text())
    if cfg["pretokenize_regex"] != QWEN4_PATTERN:
        sys.exit("tokenizer_config.json pretokenize_regex differs from tokenization_qwen4.py")
    vocab = json.loads((path / "config.json").read_text())["text_config"]["vocab_size"]
    names = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
    ranks = load_tiktoken_bpe(str(path / "tiktoken.model"))
    n = len(ranks)
    special = {names.get(i, f"<|reserved_token_{i}|>"): i for i in range(n, vocab)}
    enc = tiktoken.Encoding(name=name, pat_str=QWEN4_PATTERN, mergeable_ranks=ranks, special_tokens=special)
    assert enc.n_vocab == vocab == 248320
    return enc, cfg, n, special, vocab


def qwen4_tokenizer(name="qwen4-35b-a3b"):
    """As Qwen4Tokenizer builds it: tiktoken.Encoding over the rank file with
    its pattern; IDs from the base size up to the config vocab size are
    special, named from added_tokens_decoder or <|reserved_token_N|>; encode
    is a plain encode(allowed_special="all") (no run chunking)."""
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    path = MODELS / f"{name}-tokenizer"
    if not (path / "tiktoken.model").exists():
        sys.exit(f"missing {path}: run tools/fetch_models.sh tokenizers")
    enc, cfg, n, special, vocab = qwen4_encoding(path, name)

    def encode(text):
        return enc.encode(text, allowed_special="all")
    cases = []
    for text in TOKENIZER_CASES + QWEN4_EXTRA_CASES:
        ids = encode(text)
        cases.append({
            "text": text,
            "ids": ids,
            "ids_ordinary": enc.encode(text, disallowed_special=()),
            "decoded": enc.decode(ids),
            "decoded_skip_special": enc.decode([i for i in ids if i < n]),
        })
    long_cases = [{"text": t, "ids": encode(t)} for t in TIKTOKEN_LONG_CASES]
    out_dir = FIXTURES / "reference" / f"{name}-tokenizer"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer_cases.json").write_text(json.dumps({
        "bos_token_id": None,
        "eos_token_id": special[cfg["eos_token"]],
        "num_base_tokens": n,
        "vocab_size": vocab,
        "tiktoken_version": tiktoken.__version__,
        "cases": cases,
        "long_cases": long_cases,
    }, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out_dir} ({len(cases)} + {len(long_cases)} cases)")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    parts = sys.argv[1:] or ["tiny", "synthetic", "synthetic-int4", "synthetic-qwen4", "synthetic-qwen4-wide", "synthetic-qwen4-int4",
                             "synthetic-llama", "synthetic-qwen2", "synthetic-qwen3", "synthetic-mistral", "synthetic-olmo2", "synthetic-phi3", "synthetic-phi3-longrope", "synthetic-starcoder2",
                             "synthetic-glm", "synthetic-glm4", "synthetic-llama-mlp-bias", "synthetic-cohere",
                             "synthetic-deepseek-v2", "synthetic-deepseek-v2-lite",
                             "synthetic-qwen2-window", "synthetic-gemma3", "synthetic-mixtral",
                 "synthetic-qwen3-moe", "synthetic-qwen2-moe", "synthetic-llama-int4",
                             "synthetic-qwen2-int4", "synthetic-gpt-oss", "synthetic-granite", "synthetic-granite-moe",
                             "synthetic-granite-moe-int4", "synthetic-bamba", "synthetic-falcon-h1",
                             "synthetic-falcon-h1-gate", "synthetic-nemotron-h", "synthetic-nemotron-h-moe",
                             "synthetic-nemotron-h-latent", "synthetic-nemotron-h-moe-int4", "tokenizers"]
    if "tiny" in parts:
        tiny_model()
    if "synthetic" in parts:
        synthetic_model()
    if "synthetic-int4" in parts:
        synthetic_int4_model()
    if "synthetic-qwen4" in parts:
        synthetic_qwen4_model()
    if "synthetic-qwen4-wide" in parts:
        # Heads as wide as the kernels of attention/attend_step need; 4 groups picked.
        synthetic_qwen4_model("synthetic-qwen4-wide", num_attention_heads=16, head_dim=64, indexer_n_heads=4, indexer_head_dim=32,
                              indexer_budget=16)
    if "synthetic-qwen4-int4" in parts:
        synthetic_qwen4_int4_model()
    if "synthetic-qwen4-linears-int4" in parts:
        synthetic_qwen4_int4_model("synthetic-qwen4-linears-int4", ["--linears", "--head"])
    for name in ["synthetic-llama", "synthetic-qwen2", "synthetic-qwen3", "synthetic-mistral",
                 "synthetic-qwen2-window", "synthetic-gemma3", "synthetic-mixtral", "synthetic-qwen3-moe",
                 "synthetic-qwen2-moe", "synthetic-olmo2", "synthetic-phi3", "synthetic-phi3-longrope", "synthetic-starcoder2",
                 "synthetic-glm", "synthetic-glm4", "synthetic-llama-mlp-bias",
                 "synthetic-cohere"]:
        if name in parts:
            dense_family_model(name)
    for name in ["synthetic-deepseek-v2", "synthetic-deepseek-v2-lite"]:
        if name in parts:
            deepseek_v2_model(name)
    if "synthetic-granite" in parts:
        granite_hybrid_fixture()
    if "synthetic-granite-moe" in parts:
        granite_hybrid_fixture("synthetic-granite-moe", experts=8, seed=4253)
    if "synthetic-nemotron-h" in parts:
        nemotron_h_fixture()
    if "synthetic-nemotron-h-moe" in parts:
        nemotron_h_fixture("synthetic-nemotron-h-moe", seed=4922, moe=True, expert_inter=160)
    if "synthetic-nemotron-h-latent" in parts:
        nemotron_h_fixture("synthetic-nemotron-h-latent", seed=4912, moe=True, latent=24)
    if "synthetic-falcon-h1" in parts:
        falcon_h1_fixture()
    if "synthetic-falcon-h1-gate" in parts:
        falcon_h1_fixture("synthetic-falcon-h1-gate", seed=4416, rms_norm=False)
    if "synthetic-bamba" in parts:
        bamba_fixture()
    if "synthetic-muse-glimmer" in parts:
        muse_glimmer_fixture()
    if "synthetic-muse-glimmer-int4" in parts:
        # Every linear and the head int4 (gate_proj too); the vision tower dropped.
        int4_fixture("synthetic-muse-glimmer", "synthetic-muse-glimmer-int4", ["--linears", "--head"],
                     "attention (gate_proj too), MLP and head")
    if "synthetic-qwen3_5" in parts:
        qwen3_5_fixture()
    if "synthetic-qwen3_5-moe" in parts:
        qwen3_5_fixture("synthetic-qwen3_5-moe", moe=True, seed=4375)
    for name in ["synthetic-llama", "synthetic-qwen2", "synthetic-mixtral", "synthetic-qwen2-moe", "synthetic-granite-moe"]:
        if name + "-int4" in parts:
            int4_fixture(name, name + "-int4", ["--linears", "--head"], "every Linear and the head")
    if "synthetic-qwen3_5-int4" in parts:
        int4_fixture("synthetic-qwen3_5", "synthetic-qwen3_5-int4", ["--linears", "--head"],
                     "every Linear (DeltaNet's qkv / z / out too) and the head")
    if "synthetic-nemotron-h-moe-int4" in parts:
        # Experts only, as the real Nemotron 3 conversion (fetch_models.sh nemotron3-nano).
        int4_fixture("synthetic-nemotron-h-moe", "synthetic-nemotron-h-moe-int4", [], "the routed experts")
    if "synthetic-gpt-oss" in parts:
        gpt_oss_fixtures()
    if "tokenizers" in parts:
        tiktoken_tokenizer("kimi-k2.6")
        tiktoken_tokenizer("moonlight-16b-a3b")
        qwen4_tokenizer()
        sentencepiece_tokenizer("tinyllama-1.1b-chat")
        sentencepiece_tokenizer("tinyllama-1.1b-chat", "-legacy", legacy=True)
        sentencepiece_tokenizer("tinyllama-1.1b-chat", "-no-prefix-space", add_prefix_space=False)
        sentencepiece_tokenizer("mistral-7b-instruct-v0.3")
