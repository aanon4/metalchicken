# TODO

Open work, gathered from `CLAUDE.md` (which has the design context and the
measurements) on 2026-12-27. Remove an item when it is done.

## Speed

- [ ] Expert and linear kernels that split activations once and let the M5's
      matrix units read 4-bit and BF16 weights directly (measured outside the
      engine 2026-12-28, see "Formats of the matrix units" in `CLAUDE.md`):
      gpt-oss's expert products 2.37 -> 1.64 ms, Moonlight's 1.33 -> 1.11, not
      Qwen4's (16 rows per expert). Int4 weights are stored q + 8, int4b wants
      q: try uint4b with a correction by the activations' sums.
- [ ] Qwen4 decode on M5 Max after MoE and DeltaNet (step 9.7 ms GPU):
      lanes for the attention indexer (~9 us per layer, independent of
      q / k / v), hyper reads (2.4 ms), ~1.3 ms per token outside the GPU.
- [ ] M5 Max, one-core or M1 choices not checked yet: `token_logprobs` (one
      threadgroup per row, as the sampler was), the Mamba2 kernels.
- [ ] Measure `performance.overlappingLaunches` and `router_select_flat` on
      the M1 Pro.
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

- [ ] Mistral Small 4: FP8 weights in the converter, and queries scaled by
      position past 8192 tokens (llama_4_scaling_beta; the context stops there now).
- [ ] Mistral 5 Nano (NemoChonk 95B-A7B): Mistral's params.json, no transformers
      class yet; new maths (three residual streams, shortcut experts, its own
      DeltaNet and shared indexer), FP8 weights, 63 GB.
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
      (done: Moonlight, Qwen3.5-0.8B, Gemma 3 1B, gpt-oss-20b, Qwen4 int4);
      each needs its weights downloaded.
- [ ] `METALCHICKEN_HUB_CASES`: fail when a named model or its reference is
      missing (now it passes without checking anything).
