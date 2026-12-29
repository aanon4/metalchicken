# TODO

Open work, gathered from `CLAUDE.md` (which has the design context and the
measurements) on 2026-12-27. Remove an item when it is done.

## Speed

- [ ] Linear kernels that split activations once and let the M5's matrix units
      read the weights in place (done for gpt-oss's experts; no gain for int4
      experts). BF16 alone: Moonlight's shared experts 0.32 -> 0.27 ms, dense
      MLP 1.20 -> 1.00. Int4 needs a correction for q + 8 by the activations'
      sums; without it, int4 experts gained 9% at 192 rows per expert.
- [ ] Qwen4 decode on M5 Max after MoE and DeltaNet (step 9.7 ms GPU):
      lanes for the attention indexer (~9 us per layer, independent of
      q / k / v), hyper reads (2.4 ms). (Time outside the GPU: steps are
      encoded ahead since 2026-12-28.)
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
- [ ] Fitted int4 scales (`--fitted`; done: Dory2, Qwen4 int4-linears,
      Moonlight) for the other int4 models and Qwen4's int4 (KL 0.078 -> 0.068): compare quality,
      then convert and check each again.
- [ ] Qwen4 with DeltaNet qkv and shared experts in BF16 (KL 0.167 -> 0.123, 92
      -> 76 tok/s): needs a converter option for which linears; or int8 there.
- [ ] Int4 in the MLA kernels (Moonlight, DeepSeek, Kimi) and for the token
      embedding.
- [ ] Sessions "as fit" count only our own GPU memory, not what the Mac has
      wired: 8 requests at once passed 31.5 GB with Qwen4 at context 4096, and
      with gpt-oss from 16384 (M5 Max, 36 GB). `StepRunner.reserve` should ask
      `SystemMemory.shortage` before another session. Then a larger default
      context (32768, at most the model's own; nothing checks that now): one
      chat is as fast, Qwen4 +1.6 GB, gpt-oss +3.0.
- [ ] Reading long prompts (32k tokens of code: Qwen4 37 s, gpt-oss 54 s, most of
      it attention): leave out keys that no token of a tile chose (Qwen4, about
      two thirds at 32k); 16-bit keys and values on the matrix units (every
      model, changes results slightly); more prefix snapshots per prompt, so
      that a changed file or a second task does not read everything again.
- [ ] Copied drafts (done: models without a head, M5 Max): up to 7 for models
      with recurrent state (Qwen3.5, Dory2: replayed, edits 2.2 -> 3.7 and 2.3
      -> 4.0 times as fast as without; needs more state copies or replaying the
      kept tokens), and beside Qwen4's own drafts.
- [ ] Batched generation: queue steps on the GPU ahead, as single-sequence
      decode does (the server encodes likely ones ahead, but commits each only
      once the one before is read).
- [ ] Tuning for other chips (`KernelTuning.measured(for:)`), each measured on
      its own hardware. Done: M1 Pro, M5 Max with 32 GPU cores.

## Models

- [ ] Mistral Small 4: FP8 weights in the converter (Metal 4.1 can
      multiply e4m3 weights as stored, see "Metal 4.1" in `CLAUDE.md`), and queries scaled by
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
