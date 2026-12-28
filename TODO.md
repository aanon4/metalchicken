# TODO

Open work, gathered from `CLAUDE.md` (which has the design context and the
measurements) on 2026-12-27. Remove an item when it is done.

## Speed

- [ ] Whole-key attention with key selection on the real Qwen4 on M5 Max:
      checked on fixtures and random inputs only; needs its weights here
      (~114 GB download). (Sliding windows and sinks: Gemma 3 1B and
      gpt-oss-20b done.)
- [ ] Measure `numerics.attentionWholeFrom` on an M1 Pro (off there; no
      neural accelerators needed).
- [ ] More TensorOps kernels for the M5's GPU neural accelerators (done:
      routed experts, linears): BF16 routed experts, then MLA's per-head
      products (`linear_mm_batched`, 0.24 ms per Moonlight layer at 512
      tokens).
- [ ] `chicken generate` ignores flags it does not know (`--max-tokens`; it
      takes `-n`): refuse them.
- [ ] Int4 in the MLA kernels (Moonlight, DeepSeek, Kimi) and for the token
      embedding.
- [ ] Batched generation: queue steps ahead, as single-sequence decode does.
- [ ] Tuning for other chips (`KernelTuning.measured(for:)`), each measured on
      its own hardware. Done: M1 Pro, M5 Max with 32 GPU cores.

## Models

- [ ] Kimi K2.6: the `language_model.` prefix of its weight names.
- [ ] F16 weights read directly (now converted to BF16 first).
- [ ] Sliding window checked on a real Mistral-style checkpoint (Gemma 3 and
      gpt-oss are checked past theirs).
- [ ] SmolLM3's `use_sliding_window` (refused until checked).

## Cluster

- [ ] Thunderbolt 5 RDMA transport behind `Collective`, with a handshake that
      compares `MetalContext.numericsFingerprint` across nodes.
- [ ] Qwen4 and the other general-path models on several nodes (single node
      only now).
- [ ] 2x2 hybrid partitioning (postponed, decision 2026-12-22).

## App

- [ ] Remote access to the server (local only now).

## Tests

- [ ] Run the slow real-model tests on the M5 Max for the remaining models
      (done: Moonlight, Qwen3.5-0.8B); each needs its weights downloaded.
- [ ] `METALCHICKEN_HUB_CASES`: fail when a named model or its reference is
      missing (now it passes without checking anything).
