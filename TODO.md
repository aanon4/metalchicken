# TODO

Open work, gathered from `CLAUDE.md` (which has the design context and the
measurements) on 2026-12-27. Remove an item when it is done.

## Speed

- [ ] Read prompts as fast as Splash (github.com/incoai/splash 1.9.2, Apache-2.0).
      Measured side by side 2026-12-29 with its speed.py on this M5 Max (Qwen4;
      its UD-Q4_K_M, our int4-linears), tok/s, Splash / ours: reading 2K 7115 /
      1801, 8K 7488 / 1654, 33K 7646 / 1259; its 8-bit activations are only 20% of
      that (off: 5901, 6077, 6158; then rounded to BF16, as ours
      nearly are since the same day). Writing code 320 / 175, 4 requests 423 / 237.
      33K prompt again: first token 28 / 937 ms. Its 512 tokens take ~84 ms
      without 8-bit activations, ours 249, now 183 (one product per activation,
      experts in registers): MoE 71, DeltaNet 52, hyper reads 32, attention 15.
      Splash profiled by kernel (its own dev/benchmarks/decode_profile.mm, 16-bit
      activations), ms per chunk of 512 / 2048 tokens, Splash : ours: large linears
      28 : 41 / 104 : 170; experts, router, sums 39 : 71 / 109 : 226; hyper-connections
      15 : 37 / 60 : 219; DeltaNet's rest 5 : 20 / 19 : 88; attention's rest 2 : 5 / 11
      : 47; all 92 : 183 / 309 : 756. It gains only 15% from chunks of 2048; ours get
      slower. Its linears and hyper-connections are 8-bit (Q8_0), experts 4 to 6 bits.
      Residual streams stay float32; block inputs and outputs are BF16.
      Hyper-connections: done (2026-12-29, `hyper/hyper_tensor`): 37 -> 19 / 219 -> 90 ms.
      `moe_combine` with four values per load: nothing gained (alone 123 : 120 us;
      moving the experts' float32 outputs through memory is the cost: 34 MB written
      and read per layer).
      DeltaNet: done (2026-12-29, `recurrent/deltanet_tensor`): the layers 52 -> 39 /
      220 -> 153 ms, a chunk now 148 / 558.
      Experts: done (2026-12-29, 16-bit rows in `moe/experts_lanes`): MoE 71 -> 58 /
      226 -> 171 ms, a chunk now 136 / 509.
      Attention: done (2026-12-29, `attention/attend_tensor`): 14.7 -> 12.7 / 86 -> 62 ms,
      a chunk now 134 / 488; at 32k tokens of context 217 -> ~40 ms per 512 tokens; the 33K
      prompt 18.5 -> 10.5 s (Splash 4.3).
      Large linears: done (2026-12-30, `core/linear_lanes`, int4): a chunk now 127 / 456 ms, the 33K
      prompt 10.0 s.
      Experts in fewer passes, shared expert among them: done (2026-12-30): MoE 58 -> 49 / 168 -> 138 ms (Splash
      39 / 109), a chunk now 118 / 426, the 33K prompt 9.6 s.
      Rows in 16 bits from one step to the next: done (2026-12-30): a chunk now 115 / 409 ms, the 33K prompt
      9.5 s. Linears in tiles of 64 rows: done (2026-12-30, `core/linear_tall`): 114 / 399 ms, 9.3 s.
      Relaxed maths and less memory traffic in the hyper-connections: done (2026-12-30): 109 / 368 ms, 8K prompt 2.22 s
      (1.76 in chunks of 2048).
      Server chunks of 2048: done (2026-12-30, Tim's decision; CLAUDE.md has the figures): 8K prompt 1.76 s, 33K 7.5.
      Blocks share their scratch: done (2026-12-30): 1.72 -> 0.92 GB at 2048 tokens. Left: MLA attention's scratch.
      Attention caches of split rows: done (2026-12-31, same bits): chunks of 2048 after 0 / 2K / 16K tokens 368 / 382 / 411 ms (372 / 398 / 444), the 33K prompt
      6.9 s. Splash's profiler, ms: 318 / 326 / 320 with 16-bit activations, 252 / 256 / 267 with 8-bit ones (its default). By part, 2048 tokens from an
      empty context, ours : Splash 16-bit : 8-bit: large linears 109 : 108 : 71 (at 95% of the matrix units' limit: only 8-bit activations go further),
      expert products 116 : 102 : 94, router, choice, lists and sum ~22 : 12.5, hyper-connections 73 : 60 : 45, DeltaNet's rest 26 : 19, attention's rest 19 : 10.5
      (after 2K / 16K tokens 33 / 65 : 23.5 / 30), n-gram 4 : 1.
      8-bit activations and attention: done (2026-12-31, the default; CLAUDE.md): 326 / 338 / 360 ms; of 2048 tokens linears 86, expert products 100, the steps around them 23,
      hyper-connections 73, DeltaNet's rest 25, attention's rest 15, n-gram 4.
      Hyper-connections in 8 bits: done (2026-12-31, CLAUDE.md): 298 / 310 / 332 ms, of 2048 tokens 43 (Splash 45).
      Steps around the experts: done (2026-12-31, CLAUDE.md): 282 / 293 / 315 ms, of 2048 tokens 8 (Splash 12.5).
      Large linears: done (2026-12-31, CLAUDE.md): 255 / 267 / 289 ms, of 2048 tokens 59 (Splash 71), with their weights in 8 bits too (1.3 GB more memory, Tim's decision).
      DeltaNet's rest: done (2026-12-31, CLAUDE.md): 249 / 261 / 282 ms, of 2048 tokens 19.4 (Splash 19.1). Next by size against its 8-bit mode: attention's rest (14.5 : 10.5), n-gram (5 : 1), expert
      products (98 : 94).
      Attention's rest: done (2026-12-31, CLAUDE.md): 245 / 254 / 264 ms after 0 / 2K / 16K tokens (Splash 252 / 256 / 267), of 2048 tokens 10.0 (10.5). Next by size against its 8-bit mode: n-gram
      (5 : 1), expert products (98 : 94). Small: the indexer's query projection in 8 bits (1.0 -> ~0.5 ms, only past 2048 tokens of context).
      N-gram injection: done (2026-12-31, CLAUDE.md): 240 / 251 / 259 ms, of 2048 tokens 1.5 (Splash ~3, its two BF16 projections included: they were counted among its large linears before, ~69 without them).
      Expert products: done (2027-01-01, CLAUDE.md): 232 / 246 / 252 ms, of 2048 tokens 94 (Splash 94). Further: one scale per 64 weights, ~0.25 ms per layer at most, for 2 GB more memory or other files. Nothing in prompt chunks is clearly behind Splash now.
      Small: other blocks' outputs in BF16 into the streams (~1.6 ms by an estimate, not measured).
      The BF16 hyper-connections are no longer held in memory (2027-01-01, CLAUDE.md "Weights nothing reads any more"); a converter that stores the 8-bit ones would only save 0.5 s of loading and disk space.
      Memory that could still go: the token embedding (1.0 GB, wired whenever the GPU works: the CPU would have to fetch its rows; it knows a step's ids, but not the draft pass's first token, which the GPU picks: waiting for it costs some of the 0.3 ms per
      step that sending the pass early gained; not measured); two of a chat's four copies of the recurrent state (~130 MB per chat: partly kept steps of 2 and 3 tokens would be redone as longer ones are, ~0.9 ms each).
      Guess trees (replayed 2027-01-01 on 30 replies, 11,341 tokens, the draft's best 16 candidates per position): with today's step times +1% on code, +3% on other tasks at best; always checking 16 rows would lose 22-24%. They would pay (+3 to 5%) once a cycle of 16 rows
      took 18 ms (Splash 19.8); it takes 22.0 (2027-01-01, was 22.9; the "24" used for the replay was a single step). Cheaper 16-row steps come first.
      The MTP head over prompt rows (~4% of a served prompt; not with a draft model).
      Not run yet since: real models other than Qwen4 (Tim's decision, for now), and what the
      last layer's shortcut gains there.
      Next: the indexer's scores and selection (0.8 ms per layer at 32k); tiles split by
      keys for short chunks in long contexts. Int4 experts stored in tile order: ~4% of a 512-token chunk,
      ~1% of 2048, nothing for generation (measured alone; copies would have to be
      converted again).
      Not done: writing the streams only every
      second block, as Splash does (3-4 ms of 368 at 2048 tokens, 0.2 of 109 at 512). What it does (docs/internals.md): chunks of 2048; experts
      16 rows x 32 columns a simdgroup reading rows in place, only live tiles
      launched; DeltaNet in blocks of 16 rows on the neural accelerators; int8 KV
      and scores.
      Side by side again 2026-12-30 (same files and speed.py; Splash / ours): new prompts of
      2K / 8K / 33K tokens, first token 0.30 / 1.11 / 4.31 s : 0.60 / 2.20 / 9.05; the same again 32 /
      27 / 24 ms : 88-110 / 60 / 235 (626-2349 with memory full of saved states); writing code 325 :
      175 tok/s, 4 requests 595 : 237; follow-up turns 41-63 ms (one 103) : 106-285, 298-366 after
      a pause of 1.5 s.
      Again after the 31 copied guesses (fe17d9a): first token of 2K / 8K / 33K 0.30 / 1.13 / 4.36 s : 0.57 / 2.21 /
      9.03; short coding prompts 327 : 200 tok/s, 4 requests 605 : 338. 25 tasks of our own (greedy, no thinking; tok/s of
      generation): new code 302 : 193, editing 648 : 456, fixes 283 : 197, tests 365 : 210, porting 349 : 220, chat 172 :
      140, summaries 233 : 151, JSON 383 : 220; all with prompts 61 : 93 s, four at once 33 : 65 s. (With a 6K context
      and no prefix cache our editing is 495, not 456: not looked into.) Follow-up turns not run again.
      With the draft model (2026-12-30, both run again): first token of 2K / 8K / 33K 0.30 / 1.13 / 4.36 : 0.58 / 2.15 /
      8.79 s; short coding prompts 323 : 247 tok/s, 4 requests 586 : 377; follow-up turns 43-48 ms : 91-371; the 25 tasks:
      new code 300 : 222, editing 639 : 495, fixes 306 : 227, tests 382 : 269, porting 335 : 268, chat 178 : 143, summaries
      238 : 162, JSON 381 : 304; all 59 : 82 s, four at once 33 : 53 s (58 in a run before). Again with chunks of 2048 and shared scratch (f5a982b; same evening, macOS holding ~1 GB more): 2K / 8K / 33K 0.30 / 1.13 /
      4.33 : 0.48 / 1.76 / 7.48 s; the 25 tasks 61 : 81 s, four at once 42 : 54 (Splash short of memory; 33 with more free);
      four short requests 308 : 383 tok/s (Splash ran them in turn; 586 with more free). What is left: its steps of 8 rows take 17 ms, ours ~20 (experts, DeltaNet's
      recurrence); it checks trees of guesses (Tim: not now); prompts.
- [ ] The first GPU step after a pause takes ~200 ms longer (Qwen4: 21 tokens 245 ms
      after 1.5 s, 65-80 after 0.15 s; a 512-token chunk 408 for 105). Splash shows none of
      it. Probably the weights' GPU mapping, which macOS gives up when idle (not
      confirmed); to try: a residency set, renewed while a chat is likely to go on.
      Tim, 2026-12-30: come back to this later.
- [ ] Generation against Splash, by block (2026-12-30, Qwen4, one chat, both on the same coding
      prompts; its decode_profile.mm built from its 1.9.3 source, ours `profileItems` on real
      draft-checking steps). GPU ms per step at 1 / 2 / 3 / 8 rows (Splash also 16), Splash : ours:
      experts 3.3 / 4.3 / 5.0 / 8.0 (10.4) : 2.9 / 4.1 / 5.2 / 9.9; DeltaNet 3.2 / 3.3 / 3.4 / 3.4 (3.5) :
      2.3 / 2.5 / 2.8 / 5.0; hyper reads 2.1 / 2.3 / 2.2 / 2.2 (2.4) : 2.6 / 2.7 / 3.0 / 4.6; attention 1.1 /
      1.1 / 1.2 / 1.2 (1.2) : 1.1 / 1.2 / 1.3 / 1.8; head 0.8 / 0.8 / 0.8 / 0.8 (0.9) : 0.8 / 0.8 / 0.8 / 1.5;
      drafting ~1.2 at any size : 0.6 (second drafts not counted). Sums 12.0 / 13.3 / 14.0 / 17.1 (19.8) :
      9.8 / 12.0 / 14.1 / 23.0. So steps of up to 3 rows cost the same or less here; Splash checks 8 to
      16 and keeps 6.25 tokens of a step of 17.2 ms, ours 2.94 of 15.9 (2.7 : 5.4 ms per token over
      four prompts x 300 tokens). Needs both: a drafter that guesses further ahead (DFlash2, 0.8 GB) and
      steps of 8 to 16 rows that cost little more than one. The steps: done but for the experts
      (2026-12-30, `numerics.decodeKernels`): 8 rows 24.7 -> 20.4 ms, 16 rows 40.2 -> 29.3. Left there: routed
      experts, half of an 8-row step (11.1 ms, Splash 8.0; to try: rows by expert with the decode tile),
      and DeltaNet's recurrence, still once per row. One row costs 0.8 ms more than with the
      kernels before (hyper reads 0.5, DeltaNet 0.2). The drafter: done (2026-12-30, `BlockDraft`).
      Our own head now guesses up to four ahead (2026-12-30): code 181 -> 204 tok/s, prose the same.
      Copied guesses up to 31 ahead, experts read once per 4 rows from 10 rows on (2026-12-30): 16 rows 17.4 ->
      16.0 ms of experts, 32 rows 31 -> 24 (reading each expert once would take ~15). DeltaNet's recurrence
      (0.2 ms per row) is next.
      Again with today's kernels and the draft model (2026-12-30, f5a982b; Splash's figures above; the same prompt; parts
      timed one by one), ours at 1 / 2 / 3 / 8 / 16 / 32 rows: experts 2.9 / 4.0 / 5.2 / 9.6 / 14.1 / 22.1; DeltaNet 2.5 / 2.7 / 2.8 /
      3.3 / 5.0 / 8.9; hyper reads 3.1 / 3.2 / 3.2 / 3.2 / 3.3 / 3.9; attention 1.2 / 1.2 / 1.3 / 1.3 / 1.7 / 2.6; head 0.7 up to 8,
      1.3 / 2.5; the draft's pass 1.14. With it 8 rows 19.6 (Splash 17.1), 16 rows 26.6 (19.8). Four prompts x 300 tokens:
      5.72 tokens a step of 21.2 ms, 3.70 ms a token (was 5.40; Splash 6.25, 17.2, 2.7). Real steps of 8 rows take 21.2 ms,
      Splash's 16.2: experts 1.6 of the 5, hyper reads 1.0, and about half is outside the parts: Splash runs step, choice of
      tokens and next guesses in one command buffer (wall = GPU time); here the CPU chooses, redoes the state after partly right
      guesses and starts the pass. Taken apart (timestamps on the GPU's clock, 486 steps of 8 rows, mean ms): step 18.64 on the
      GPU (the parts: 18.4), pass 1.14, and 1.6 between: finding or encoding the next step 0.83, waking the CPU twice 0.17,
      keeping tokens and encoding the pass 0.18, pass sent to started 0.12, choosing guesses 0.08, scheduler 0.05, step sent to started
      0.17 (0.5 when it waits for the redo, whose own 0.8 otherwise hide behind the CPU). Splash's 17.1 of parts run in 16.2 as
      one command buffer: 0.9 more. Encoding a step takes 1.8 ms and only 40-60% are ready: `stepsAhead` 4, `leastLikely` 0.05
      are from before seven guesses. With 8 and 0.01: 91% ready, cycle 19.8 -> 18.9 ms, 3.99 -> 3.83 ms a token (8 prompts, 3
      rounds), CPU time and texts the same; 12 or 16 no better.
      With 1 / 2 / 4 / 8 chats (4 ahead) 44 / 23 / 4 / 3% are ready and the GPU waits 0.95 / 0.75 / 1.05 / 1.27 ms a step for encoding, of
      19.8 / 24.7 / 33.5 / 44.2.
      Since then steps are sent in pieces and the draft's pass right behind the step (CLAUDE.md, "The GPU waits less between
      steps"): 0.6 ms idle per cycle of one chat, 0.9 with four. What is left, one chat, ms: CPU awake 0.09, guesses and
      scheduler 0.09, up to the next step's first piece 0.26 (0.2 of it building the whole step's list of work: could be
      built layer by layer), piece to GPU 0.10. After half of the steps the GPU is not idle then but redoes the states of partly
      right guesses, 0.7 ms (Splash works the kept tokens into the next step instead).
      Not built: guesses chosen on the GPU, so that the next step is sent before the pass has ended. At most ~0.3 of 18.7 ms, as
      the redo and the n-gram lookup (the CPU needs the ids) stay; and how many guesses to check must then be fixed
      before anyone knows how sure they are (or 8 rows encoded always and the experts of unwanted ones skipped).
      Experts again (2026-12-30, CLAUDE.md "measured from the limit"): 2.8 / 3.9 / 4.9 / 8.5 / 12.9 / 20.9 ms; 8 rows are 0.5 behind Splash,
      1 to 3 ahead. Reading alone is ~6.4 ms of the 8.5, so at most ~1 ms is left: the wait between the two products
      (Splash: one launch, down pieces wait on a counter for theirs, for a bounded time), router and choice 0.7.
      Hyper reads (2026-12-31, CLAUDE.md "Hyper-connection reads ... from the limit"): 2.7 / 2.8 / 2.85 / 2.95 / 3.0 / 3.8 ms, 0.75 behind Splash at 8 rows;
      reading our 16-bit weights alone is 1.7, Splash's 8-bit ones 0.9. In 8 bits (2026-12-31): 1.9 / 2.0 / 2.1 / 2.25 / 2.35 / 3.1 ms, level with Splash.
      DeltaNet (2026-12-31, CLAUDE.md "DeltaNet in generation steps"): 2.5 / 2.5 / 2.55 / 2.7 / 3.8 / 6.5 ms, 0.7 ahead of Splash at 8 rows, 0.3 behind at 16;
      reading weights and state alone 1.64. Not done: the redo after partly kept guesses (0.5 ms of GPU time per cycle, of which 0.3 moves the state)
      could be the next step's first tokens instead. Next by size: experts 0.3 at 8 rows, 2.3 at 16
      (2026-12-31: 8.3 / 12.75 / 20.3 ms at 8 / 16 / 32 rows; half of the 2.3 is other text, the rest needs a row's bits to depend on its step; at most ~1 ms per
      16-row step and ~4 per 32 above reading each expert once, CLAUDE.md "Experts at 16 rows").
      Attention (2026-12-31, CLAUDE.md "Attention in generation steps"): 0.83 / 0.84 / 0.86 / 0.89 / 1.25 / 2.02 ms, 0.3 ahead of Splash at 8 rows, level at
      16. In long chats 1.9 to 2.0 ms at 8 rows (reading alone 0.8 at 4,000 tokens, 1.5 at 12,000). Left there: the indexer's choice, 12 to 17 us per layer.
- [ ] Saved states are 0.6 GB at 8K tokens and 1.8 GB at 33K: beside Qwen4 memory soon fills,
      and then storing one holds up the stepping thread (every running reply) for up to ~2 s
      while older ones are written (`PrefixCache.spill` waits, so that no more than one
      write's bytes are held uncounted). Smaller states (int8), not keeping every turn,
      or counting the queued bytes and waiting only when they are too many.
- [ ] Then from Splash too: saved states of 19 MiB (int8; ours are 0.5 GB and
      more: disk writes, agents' turns), decode steps of 16 rows (16 ms; ours
      29).
- [ ] Draft models, small gains not tried: confidence judged by how deep a guess is (now first, second, later); no
      pass while a long copy is being checked; the pass committed with the step (at most 0.25 ms).
- [ ] Mamba2 on M5 Max with a real model (switch points and the chunked scan
      were timed on synthetic weights; none is downloaded here).
- [ ] Measure `performance.overlappingLaunches` and `router_select_lanes` and the
      expert lists on the M1 Pro.
- [ ] Measure `numerics.attentionWholeFrom` on an M1 Pro (off there; no
      neural accelerators needed).
- [ ] More TensorOps kernels for the M5's GPU neural accelerators (done:
      routed experts, linears): BF16 routed experts, then MLA's per-head
      products (`linear_mm_batched`, 0.24 ms per Moonlight layer at 512
      tokens).
- [ ] Fitted int4 scales (`--fitted`; done: Dory2, both of Qwen4's, Moonlight) for the int4 models not on this Mac (Aya, DeepSeek-V2-Lite,
      Granite Tiny, Muse Glimmer, Nemotron 3 Nano, Qwen3 1.7B and 30B: 249 GB to download): compare quality, convert and check each again.
- [ ] `numerics.decodeKernels` per model: one-token steps are 11-19% slower with `.tensor` where nothing is guessed (Moonlight 7% on the 25 tasks).
- [ ] Qwen4 with DeltaNet qkv and shared experts in BF16 (KL 0.167 -> 0.123, 92
      -> 76 tok/s): needs a converter option for which linears; or int8 there.
- [ ] Int4 in the MLA kernels (Moonlight, DeepSeek, Kimi) and for the token
      embedding.
- [ ] Reading long prompts (32k tokens of code: Qwen4 10.5 s): more prefix snapshots per prompt, so
      that a changed file or a second task does not read everything again.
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
