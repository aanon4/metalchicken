# MetalChicken

A custom LLM inference engine for Apple Silicon, written in Swift + Metal.
Owner: Tim. This file carries the design context from the planning discussion;
read it before making structural decisions.

## Goals

- **Library first.** All engine logic lives in the `MetalChicken` library target.
  The `metalchicken` CLI is a thin front end (arg parsing, streaming output). A GUI
  will be added later as another front end without changing the library.
- **General, not model-specific.** Started from Kimi K2.6 (DeepSeek-V3-style
  architecture), but the engine must not hard-code any model. Config parsing
  produces an architecture description (attention type, FFN type per layer,
  router style, dimensions); the engine builds its kernel chain from that.
- **Single machine first, cluster later.** Nothing done for one Mac may preclude
  the eventual target: a 4x Mac Studio M5 Ultra 256 GB cluster over
  Thunderbolt 5 RDMA.

## Package layout

- `Package.swift` — Swift package `MetalChicken`. Decision 2026-12-28: macOS 27
  and Metal 4.1 always (package, app, every kernel library).
- `Sources/MetalChicken/` — library (Swift) + `Kernels/` (Metal sources,
  compiled at runtime) as resources: `core/` (embedding, norms, per-row
  (1 + w) norms and gates `rows`, linear decode / prefill tiles,
  element-wise, `linear_decode` (decode linears on the matrix units), `linear_int8` (8-bit activations), `linear_codes` (and 8-bit weights), `sample` (samplers), `sample_split` and `argmax_split` (over many cores), `logprobs`), `attention/` (the
  general path's attention: `rope` (every model, MLA too), `indexer`
  (Qwen4's group scores and selection; `indexer_matrix`: scores of chunks; `indexer_chunk`: both on the matrix units), `attend_tensor` and `attend_int8` (prompt chunks), `codes` (rows stored in 8 bits), `attend_step`, `merge_step` and `indexer_step` (generation steps), `attention_ref`, `decode` and `merge`
  (split-key generation steps), `matrix`, `whole` and `whole_picked` (prefill)), `mla/`, `moe/`
  (router and experts, `_ref` / `_fast`, `router_lanes`, `experts_shared` (decode, shared reads), `worklist`, `experts_mm`
  default tiles, `experts_thin`, `experts_lanes` and `experts_int8` (M5 Max prompt chunks)), `recurrent/` (causal conv, DeltaNet
  reference / fast / fused / chunked / tensor, Mamba2, Mamba2 chunked), `hyper/` (hyper-
  connections, `hyper_tensor` for prompt chunks, `hyper_decode` for decode steps, `hyper_int8` for chunks in 8 bits, `ngram` and, for those chunks, `ngram_int8`), `include/` (shared headers: `common.h` bf16 / sigmoid / silu /
  softplus; `load.h` element loaders `LoadF32/BF16/Int4` (int4: plain
  decode, the reference); `load8.h` 8-wide loaders `Load8F32/BF16/Int4`
  (int4: bit-built values); `select.h` the tie rule `better` and the
  sampler's `better_skip_nan`; `moe.h` / `mla.h` params shared by
  reference and fast kernels; `rows.h` (row_sum, also LayerNorm's),
  `recurrent.h`, `hyper.h`, `attention.h` (split / matrix block size and
  params), `fragment.h` / `whole.h` (8 x 8 cache fragments, whole-key
  attention tiles), `tensor.h` (TensorOps staging), `deltanet_tensor.h` (what prep leaves for the scan), `linear_tensor.h` (tiles read in place), `lanes.h` / `moe_lanes.h` (operands in registers), `int8.h` (8-bit products), `hyper_codes.h` (8-bit hyper-connection weights), `expert_sum.h` (experts' 8-bit outputs and their sum), `attend_tensor.h` / `attend_codes.h`, `decode.h` (decode tiles in registers), `sample.h`; per-group `core.h`, `moe_ref.h`, `moe_fast.h`),
  `blockdraft/` (what only draft models need), `basic.metal` (selftest). Each `.metal` file is
  one library; `#include "../include/x.h"` is pasted in by
  `MetalContext.kernelSource` (each file once). Kernels are looked up by
  function name (`MetalContext.kernelIndex`, scanned from the sources
  including instantiation macros; KernelIndexTests checks it against the
  compiled libraries and that no kernel or helper name is in two files). Reorganised
  2026-12-23 from six large files, then duplicated helpers merged into
  the shared headers (each helper name is defined once; MoE decode's
  `Dot8*` are dot products, distinct from `Load8*`), both with logits
  byte-identical on every model and kernel setting. Regrouped
  2026-12-26 (`hybrid/` was the general path's attention and recurrent
  kernels by then): folders by what the kernels are
  (`MetalContext.engineKernelDirectories`), files kept to one kind of
  kernel (worklist / default / thin tiles, samplers / logprobs, split /
  matrix attention), shared pieces in headers (KernelIndexTests: no
  file or header over 400 lines); 117 snapshots
  bit-identical. Keep it so: a new kernel family gets its own file, its
  shared parameters a header.
- `Archive/` (2026-12-31) — kernels nothing runs any more, neither compiled, bundled nor
  tested: `Archive/README.md` says what each was and how to bring it back.
- `Sources/MetalChicken/Serving/` — request scheduler (`Scheduler`) and
  the HTTP completions front end (`CompletionServer`, `HTTP.swift`).
  Front ends and generation meet in `Generation.swift` (2026-12-25):
  `GenerationBackend` (submit / cancel / counts / step, vocabulary size,
  context, EOS ids; `Scheduler` conforms), `GenerationRequest` and
  `GenerationEvent` / `FinishReason` in token ids, and `TokenConstraint`
  (mask / mask(after:) / allows / accept; `GrammarMatcher` conforms) for
  constrained decoding. The server is made with a backend (a factory
  given its event handler; a convenience init builds a local Scheduler)
  and never sees a Model: text, templates, stop strings, reasoning, tool
  calls, grammars and the byte vocabulary stay on its side. A
  constraint is never used concurrently with itself (one mask job per
  request; a test wrapper checks).
- `Sources/MetalChicken/Catalog/` — `ModelCatalog` (2026-12-25, for the
  menu bar front end; decisions: background agent + menu app, unlock
  weights after 5 idle minutes, local only for now (remote access later),
  one model at a time; 2026-12-27: driven by instances only, the Hugging
  Face cache no longer read): one `Entry` per instance (bundled and user
  files: repo, revision, licence, gated, offered formats) with its
  `Copy`s here: folders up to two levels deep under ~/Library/Application
  Support/MetalChicken/Models whose `metalchicken.json` names the
  instance's repo (any case) and revision (as `ModelFetcher` writes them
  in <instance>/<format>, or older conversions by `quantize_int4.py
  --source`); other folders and `.partial` work are not listed; of two
  copies of one format the fetcher's place wins. Copy ids
  "instance:format". Each copy: disk and GPU bytes (n-gram tables
  excluded), verified, and supported or the reasons (architecture,
  weight scheme, F16, missing weight files, no tokenizer, GPU working set
  minus a 1 GB session reserve). Reads only small files. `metalchicken models
  [--all] [--dir D]` (also `instances`: --all lists instances without a
  copy; missing formats with their `metalchicken get` lines); model arguments
  take a copy id or an instance name (its first runnable copy) as well
  as a folder. Tests find real checkpoints with `TestPaths.checkpoint`:
  the instance's published-float copy in the models folder (`metalchicken
  get NAME`). 2026-12-27: the Hugging Face cache was deleted after every
  model the tests read from it was cloned into the models folder; the
  converted copies under the repo's Models/ (fetch_models.sh,
  quantize_int4.py) moved there too as <instance>/<format>, and
  Models/<name>/<format> are links to them, so tests and the app share
  one copy.
  `ModelService` (`Serving/ModelService.swift`, 2026-12-25): one served
  model at a time for long-running front ends (`metalchicken serve`, the
  coming helper): load (by folder; model, locked weights, scheduler and
  HTTP server, stepped on its own thread), switch (the old model is
  freed, open requests failed), unload, status (phase stopped / loading
  / ready / busy / warming / unlocked / failed, counts, locked bytes,
  tokens, idle time) and `onChange`. `CompletionServer.onActivity` tells
  it when work starts and stops: after `idleUnlockAfter` (default 300 s)
  without requests it munlocks the weights (`ModelWeights.unlockGPUFiles`;
  locking is idempotent, Darwin counts mlock calls); the next request's
  first step waits for them to be locked again ("warming"; Qwen4 with
  pages still resident ~1.6 s). `freeMemory()` does it now, never while a
  request runs. `metalchicken serve --idle-unlock MIN` (0: never); catalog
  names are served under that name.
  `ModelHost` (`Serving/ModelHost.swift`): what the helper runs: saved
  settings (~/Library/Application Support/MetalChicken/settings.json,
  lenient decoding), the catalog, one ModelService; `select(id)` (loads on
  a queue, `Snapshot.pending` until it starts), unload (not reloaded at
  start), freeMemory, `update(settings)` (serving settings reload the
  model), `start()` reloads the saved model. Downloads (2026-12-27):
  `download(id)` queues a verified format of an instance (refused when
  the copy is here; one at a time on a queue; `Snapshot.downloads` with
  state queued / running / failed, `ModelFetcher.Progress` and the
  error; a failed one stays until retried, resuming, or forgotten),
  `cancelDownload` (its partial files removed), `delete(id)` (a copy's
  folder; not the served one). `ModelHostTests.downloadsAndDeletes` on
  the fake hub. `watchCatalog()` (the helper calls it): `DirectoryWatcher`
  (Common/, FSEvents over sub-folders, `.partial` work ignored, missing
  folders created) on the models folder and the user's Instances and
  Recipes; changes, finished downloads and deletes bump
  `Snapshot.catalogVersion`, and the menu fetches the catalog when it
  differs (or while it has none: the helper may not answer at launch).
  `onChange` (2026-12-27) is called after anything the snapshot shows
  changes (service status, re-attached when the service is replaced;
  select, unload, the load queue, settings, downloads and progress,
  catalog version; token counts and idle time alone do not:
  `ModelHostTests.onChangeReportsEveryChange` checks the snapshot at
  the last notification right after each call and once settled, 11 of
  11 mutations caught).
- `App/` (2026-12-25): menu bar app + background helper, generated by
  xcodegen from `App/project.yml` (the .xcodeproj and `App/build` are
  git-ignored); `App/install.sh` builds Release and installs to
  ~/Applications. `MetalChicken.app` (SwiftUI MenuBarExtra window,
  LSUIElement; module MetalChickenMenu) registers `chickend` (embedded in
  Contents/MacOS) as an SMAppService launch agent
  (`dev.metalchicken.helper`, RunAtLoad, mach service
  `dev.metalchicken.helper.xpc`); XPC protocol in `App/Shared/Control.swift`
  with JSON payloads of the library's Codable types; the helper accepts
  only the menu app and logs to ~/Library/Logs/MetalChicken/helper.log.
  Signed by Tim's Personal Team (2026-12-27, `DEVELOPMENT_TEAM`
  JAQ8839UNZ in project.yml; install.sh `DEVELOPMENT_TEAM=` builds ad
  hoc): the helper reads its own team from its signature and requires
  clients to be `anchor apple generic`, the app's identifier and that
  team (an ad hoc copy of the app gets no answer); ad hoc it can only
  name the identifier. Needs Apple's WWDR G3 intermediate in the
  keychain (this Mac had only the expired G1: the identity was invalid).
  A replaced build can hit a launch constraint violation: Background
  Task Management keeps the app's record from its first registration
  (going ad hoc -> team, the parent record had no team), so install.sh
  re-registers the app with LaunchServices (`lsregister -f`), then
  unregisters and registers the helper with growing waits, launching the
  app (which registers it) if it still does not answer. The menu (2026-12-27): one
  row per instance, a format picker (offered formats and copies here, ✓
  marking copies), the chosen format's copy (serve, delete with
  confirmation) or its download (the row's cloud icon starts it;
  progress, cancel, retry);
  clicking the selected model's circle again unloads it; rows divided by
  light lines, the picker small and clear of the scroll bar; settings
  in a window of their own (a `Window` scene, opened by Settings… in the
  panel's bottom row, which closes the panel first: it floats above
  normal windows; Apply / Undo, lit while the window differs from the
  settings in effect (the login item included, applied with the rest);
  Open
  Log, Models Folder, Quit); the panel's bottom row is Settings… and
  Free Memory; a full-width filter field above the list (every word,
  any case, in the name, repo, description, licence or a format; kept
  while the panel is closed); the
  list has a fixed height (a ScrollView in a menu bar window shrinks to
  one row otherwise).
  Model options (2026-12-28; Tim: driven by the config, not by code for one
  model): a recipe's "options" declare what the user may choose before a model
  is loaded, by the config key each sets (int with min / max, bool, choice;
  limits and default are expressions over the config: `ModelOption.swift`).
  `ModelCatalog.Copy.options` carries them; `ModelHost.setOptions` checks and
  saves the choices per instance (`Settings.modelOptions`, defaults left out)
  and reloads the model if it is served; `ModelArchitecture.load(options:)`
  merges them over the config before the recipe reads it (after the
  instance's `config`); the prefix cache's identity has them. The cog beside
  the served model's name (`App/MenuApp/ModelOptions.swift`; grey without a
  model or options) opens a popover with a control per option. First use:
  Dory2's loops. `RecipeTests.recordedOptionsRead` lists every option there
  is: add new ones to it. Headless: `--options ID [KEY=VALUE ...]`.
  Chat window (2026-12-29, `App/MenuApp/Chat.swift`; the speech bubbles beside
  the cog, grey without a model): a plain client of the helper's HTTP server
  through the library's `ChatClient` (`Serving/ChatClient.swift`: streams
  /v1/chat/completions, temperature 0.7 and top-p 0.95; leaving the stream
  cancels the request) and `ChatTurn` (turns without an answer are left out of
  the next request). Conversations live in memory only; closing the window
  stops the reply. Thinking is folded (its whole line opens it) with a running
  clock and token count: `stream_options` {"continuous_usage_stats": true}
  (vLLM's name) puts `usage` into every chat chunk; without it streams are as
  before. `FollowingScroll`: the view stays at the end until the user scrolls
  up, and a new question returns there (`defaultScrollAnchor(.bottom)` stops
  for good after any scroll). Thinking modes: an instance's "thinking" lists
  what its chat template offers, by template variable, least first; the one
  without "set" is the default. Labels (Tim): Off, Low, Medium, High whatever
  the template calls them (Qwen4's "high" is Medium, "xhigh" High), Off / On
  for a switch. `metalchicken import` always looks for them (`Import/ThinkingImport.swift`;
  `--thinking-only`: nothing else, for an instance already here): it renders the
  template with each variable named like thinking or effort set to true, false
  and the usual level names, and what changes the prompt is a mode; what it
  cannot settle it says (a template that prints any word, gpt-oss; names that
  are a guess, Dory2's medium_effort). It gives the four lists first written by
  hand exactly; Qwen3, SmolLM3 and Muse Glimmer (four levels, the top one the
  default: Extra High) are its own.
  `ChatClientTests`; the window itself has no tests. Headless: `--chat TEXT
  [MODE]`. The circle beside the served model's name unloads it; without a
  model it is empty and grey but still there.
  The helper pushes changes, nothing polls (2026-12-27): the app's
  connection exports `ChickenClient` and calls `subscribe`; the helper's
  `Pusher` sends the snapshot to every subscriber on each host change,
  at most every 0.2 s (the latest state), and drops a subscriber with its
  connection. When the connection breaks (the helper exited or was
  replaced) the app subscribes again, which makes launchd start the
  helper; while it does not answer it retries after 1 s to 10 s. Each
  side requires the other's identifier and, when signed by a team, that
  team (`Control.peerRequirement`). Headless flags for checks:
  `--snapshot --catalog --select ID --download ID --cancel ID --delete
  ID --unload --free --register --unregister --watch SECONDS` (IDs
  instance:format; --watch prints each pushed snapshot and subscribes
  again after the helper restarts).
- `Sources/MetalChicken/Convert/` (2026-12-27; decision: the menu app is
  driven by instances only, downloading and converting in Swift, no
  Hugging Face cache): `Converter` is tools/quantize_int4.py in Swift
  (`ConversionOptions` experts / linears / head; F16 kept float is
  always written BF16): the same rules, int4 / int8-row / MXFP4
  arithmetic (`Quantize.swift`: float32, round half to even, BF16 by
  round to nearest even), file groups (`embed-` / `mtp-` / `ngram-`),
  quantization_config, config edits (written by `JSONText.pretty`,
  Python's json.dumps indent 2, key order kept), side files, a bundled
  chat template (`ChatTemplates/qwen4.jinja`, moved from tools/) and
  metalchicken.json (now also format, int4 scope, instance).
  `SafeTensorsWriter` streams tensors (header first, each tensor
  produced as written) in the safetensors library's layout (dtype rank
  descending, then name), so outputs are byte-identical to the Python
  tool's: `ConverterTests` compare every file on 10 fixture conversions
  (and tensors on 2 fixtures older than the tool's last change; sources
  the model fixtures lack are in `Fixtures/convert`, made by
  `tools/reference/converter_fixtures.py`: gpt-oss float and MXFP4, an
  F16 llama); 8 of 9 mutations caught (the survivor: an int8 clamp that
  cannot trigger). Real: Qwen3-1.7B --linears --head (4 s) and Granite
  4.0-H Tiny (13.9 GB, 23 s) weights byte-identical to the Python
  conversions. `metalchicken convert SRC DST [--linears] [--head] [--fitted] [--floats]
  [--source ORG/NAME@REV] [--chat-template NAME]`.
  Fitted scales (2026-12-28; `ConversionOptions.fitted`, `--fitted`, an int4
  format's "fitted": true; Tim: per model; Dory2 and, since 2026-12-29, Qwen4's int4-linears and Moonlight, so other copies
  stay as they are): each group's scale is the one of BF16(+-max|w| / d), d =
  6.75, 7, ... 12.5, with the least squared error (`Quantize.fittedScale`), not
  max|w| / 7.5: about a quarter less squared error at the same size and speed.
  Scales may be negative (kernels only take magnitudes where they need ranges).
  metalchicken.json's scope ends in "+fitted"; a copy with the other kind of
  scales cannot be converted further. Byte-identical in both converters (float64
  sums in a fixed order).
- `Sources/MetalChicken/Download/` (2026-12-27): `HubClient` (the
  Hugging Face API's file list at a revision, paged; resumable ranged
  downloads; User-Agent metalchicken/1; the hf client's token ($HF_TOKEN,
  $HF_TOKEN_PATH, $HF_HOME/token, ~/.cache/huggingface/token) sent to the
  hub's host only and dropped on redirects elsewhere; 401 / 403 say how
  to get access to a gated repo) behind `HubSource`; `ModelFetcher`
  makes one format of an instance in <Models>/<instance>/<format>:
  config, index and side files, then the weights shard by shard (never
  .py or other files), every file checked (LFS SHA-256, else git's blob
  id); a file the Hugging Face cache holds (blobs named by hash, links
  followed) is cloned (APFS clonefile: no extra space; the cache is only
  read) and checked instead of downloaded; published floats are copied,
  other formats converted per shard with the source shard deleted at
  once; work in <format>.partial (done.json, .part files) resumes; the
  destination appears whole. `metalchicken get NAME [--format F]`.
  `ModelFetcherTests` on a fake hub (converted and plain formats byte
  for byte against the Python outputs, F16, bundled template, cache
  clone with a linked blob and a damaged one, resume, cancel, hash
  mismatch, shard deletion, token handling; 7 of 7 mutations caught).
  Real: Qwen3.5-0.8B over the network (1.6 GB, 20 s) and cloned from the
  cache (1.4 s, ~0 disk), Qwen3-1.7B int4 from the cache (4 s, weights
  identical to the Python conversion); fetched folders generate the
  same text as the originals. A converted folder (with metalchicken.json)
  converts further (`Converter.convert(file:)`): int4 / int8 tensors pass
  through, group files (embed- / mtp- / ngram-) keep their names, a file
  whose tensors all pass through is cloned when its header is what the
  writer would write (`Stats.clonedFiles`), else rewritten; refused: an
  int4 tensor the options would not make, a tensor leaving its file's
  group (tied head from the embedding), linears beside rewritten MXFP4
  experts (a copy's FP4 group counts as MXFP4). ConverterTests:
  experts-only copies of four fixtures converted with --linears --head
  equal the direct conversions; 7 of 7 mutations caught.
- `Sources/MetalChicken/Common/` — order-keeping JSON (`JSONObject`,
  parser, `JSONText.quoted`) shared by chat, server and grammars
  (`JinjaObject` is an alias)
- `Sources/MetalChicken/Chat/` — Jinja renderer (`Jinja.swift` lexer /
  parser, `JinjaRuntime.swift` values, filters, tests) and `ChatTemplate`
- `Sources/MetalChicken/Grammar/` — constrained decoding: grammars
  (`Grammar.swift`), parse state and token masks (`GrammarMatcher.swift`),
  JSON / JSON schema (`JSONGrammar.swift`), chat responses and tool
  calls (`ChatGrammar.swift`)
- `Sources/CLI/` — the `metalchicken` command (called `chicken` until
  2026-12-28; target `MetalChickenCLI`, as module and folder names must differ
  from the library's by more than case); `Options.swift` lists each command's
  options and refuses others, bad values and extra words before it runs (add
  a new option there too; `generate`: words after "--" are text)
- `Tests/MetalChickenTests/` — correctness tests against reference outputs
- Build/test via `swift build`, `swift test`, `xcodebuild`; Xcode is the
  editor/debugger (Metal debugger, Instruments Metal System Trace).

## Dev machine and test models

Dev Mac has 32 GB unified memory. Test models, in tiers:

1. **Tiny random DeepSeek-V3-shaped model** (MBs, random weights) — unit tests,
   shapes and code paths. Can generate our own with chosen dims.
2. **shibatch/tinydeepseekv3-3m** (MIT, safetensors, ~2.8M params, trained on
   TinyStories) — first end-to-end "it talks" milestone. hidden 216, 5 layers
   (layer 0 dense, 4 MoE), 8 heads, q_lora 64, kv_lora 64, qk_nope 16,
   qk_rope 16, v 32, 4 routed experts top-1 + 1 shared, expert inter 128,
   sigmoid routing, normalized, routed_scaling 2.5, correction bias, custom
   1k-token BPE tokenizer.
3. **moonshotai/Moonlight-16B-A3B, quantized to 4-bit (~9-10 GB)** — real dev
   target. DeepseekV3 arch, 27 layers, hidden 2048, 16 heads, 64 routed + 2
   shared experts, top-6, kv_lora 512, **no q_lora** (q compression must be
   optional), vocab 163840 (Kimi tokenizer), rope theta 50000, 8k context.
   BF16 (~32 GB) does not fit on the dev Mac.
4. **Kimi K2.6** on the cluster: ~1.04T params, 32B active, 61 layers, hidden
   7168, 64 heads, MLA (kv_lora 512 + rope 64 = 576-wide cache entry, q_lora
   1536, qk_nope 128, v 128), 384 routed experts top-8 + 1 shared, expert
   inter 2048, layer 0 dense, native INT4 (group 32, BF16 scale) experts.

5. **Qwen/Qwen4-35B-A3B** (in progress, revision c93e56b8, Apache-2.0):
   40 layers = 10 x (3 Gated DeltaNet + 1 Qwen Sparse Attention), hidden
   2048, 4 hyper-connection streams (rank 256), (1 + w) RMSNorms, GQA 16/2
   heads x 256 with sigmoid output gate, per-head q/k norm, partial rope
   (64 dims, half-split, theta 1e7; M-RoPE reduces to plain rope for text),
   indexer (4 heads x 128, groups of 4, budget 2048 tokens), DeltaNet qk
   16 x 128 / v 32 x 128 with conv 4, 256 experts top-8 softmax +
   sigmoid-gated shared expert (inter 512), hashed n-gram embedding
   ("PLE", 20B params, 2/3-grams reset at EOS) before layer 1, MTP head,
   vision encoder (not used). BF16 is 113.6 GB; this Mac has ~56 GB free.
   Decisions 2026-12-23: n-gram table stored int8 per row (lookup on the
   CPU: a GPU buffer would be made resident, too big for 32 GB); download
   and convert shard by shard; MTP in scope (transformers has no MTP
   reference: check it by draft acceptance on the real model); text only;
   multi-node may refuse Qwen4 layers for now (2 KV heads).

Always read dims from config.json; never hard-code them. Kernels are templated
/ function-constant-parameterized over dims and instantiated per model.

## Test data and reference harness

- `tools/fetch_models.sh tiny tokenizers` downloads the tiny model and the
  Kimi K2.6 / Moonlight tokenizer files to `Models/` (git-ignored,
  checksum-verified). Tests needing them skip when absent;
  `METALCHICKEN_MODELS` overrides the location.
- Tokenizers: `BPETokenizer` (tokenizer.json) and `TiktokenTokenizer`
  (tiktoken.model + Kimi regex; K2.6 and Moonlight share the rank file but
  not special-token names). `loadTokenizer(directory:)` picks one. Kimi
  reference IDs come from `tiktoken.Encoding` built like Moonshot's
  tokenization_kimi.py; their remote code is never executed. Other
  tiktoken tokenizers (Qwen4) give the regex as `pretokenize_regex` in
  tokenizer_config.json; IDs from the base vocabulary up to config.json's
  vocab_size are special; plain encoding (no Moonshot run splitting).
  `fetch_models.sh tokenizers` also fetches Qwen4's (pinned revision);
  its reference is built as tokenization_qwen4.py does (read, not run).
  Sentencepiece-style BPE (2026-12-26, `TokenizerPipeline.swift`; Llama
  2, Mistral, TinyLlama): symbols are Unicode scalars, byte fallback to
  `<0xXX>` tokens, unk (fuse_unk), normalizers NFC / Prepend / Replace,
  pre-tokenizers none / Metaspace (prepend always / first / never, split),
  decoders Replace / ByteFallback / Fuse / Strip / Metaspace (added tokens
  go through the chain too). The reference is transformers' AutoTokenizer,
  not the file: for tokenizer_class LlamaTokenizer[Fast] on a non-byte-
  level file it ignores the file's normalizer / pre-tokenizer / decoder
  and uses Metaspace ("first" unless `legacy` true, "never" with
  add_prefix_space false; decoder strips one leading space when it
  prepends) — TinyLlama's file says legacy Prepend. `decode(_:
  continuation:)` keeps that leading space for generated text after a
  prompt (CLI, /v1/completions; chat content and reasoning decode as
  texts of their own). `fetch_models.sh tokenizers` fetches TinyLlama's
  and Mistral v0.3's files (pinned, SHA-256); cases in
  `Fixtures/reference/<name>-tokenizer` (plus TinyLlama with legacy and
  without prefix space). Grammar masks use `tokenBytes` (a "▁{" token is
  " {"), so a JSON answer cannot start with a ▁-prefixed token.
- Stop tokens: config.json's eos_token_id plus generation_config.json's
  (`ModelArchitecture.load(directory:)`; Qwen4 ends turns with <|im_end|>,
  listed only there).
- `tools/fetch_models.sh moonlight` downloads Moonlight-16B-A3B BF16 at a
  pinned revision (~32 GB, LFS SHA-256 checked, resumable, no .py files) to
  `Models/moonlight-16b-a3b/bf16`, then `tools/quantize_int4.py` writes
  `.../int4` (~11 GB): routed experts in Kimi K2.6's native format
  (compressed-tensors pack-quantized: `weight_packed` I32 [out, in/8], value
  k of a word at bits 4k, stored q+8; `weight_scale` BF16 [out, in/32] =
  max|w|/7.5; `weight_shape` I32 [2]); everything else stays BF16, matching
  K2.6's `ignore` list. K2.6 tensor names carry a `language_model.` prefix.
- `.venv/bin/python -I tools/reference/moonlight_reference.py` writes the
  Moonlight reference to `Models/moonlight-16b-a3b/reference` (git-ignored;
  ~8 min, ~14 GB peak): transformers on a meta-device model whose layers are
  loaded one at a time (BF16 -> fp32, int4 experts dequantised exactly).
  `MoonlightTests` (opt-in, METALCHICKEN_SLOW_TESTS=1, use -c release) check
  last-token logits (max abs err 2.5e-4) and 16 greedy tokens.
- `.venv/bin/python -I tools/reference/qwen4_reference.py` does the same for
  Qwen4-35B-A3B from the converted `Models/qwen4-35b-a3b/int4` (~35 min,
  ~20 GB peak RSS): experts dequantised from int4, and the n-gram table
  replaced by a module that reads only the looked-up rows from the int8
  shards (transformers still computes the hashes); deterministic indexer.
  `Qwen4ModelTests` (opt-in, as above) check last-token logits (measured
  max abs err 2.9e-5) and 16 greedy tokens.
- `.venv/` (git-ignored, Homebrew python3.14) holds torch + transformers 5.x
  from `tools/reference/requirements.txt`.
- `.venv/bin/python tools/reference/make_fixtures.py` regenerates
  `Tests/MetalChickenTests/Fixtures/reference/*` (manifest.json +
  forward.safetensors of every activation, tokenizer cases) and the committed
  random model `Fixtures/models/synthetic-mla` (BF16; no q_lora, YaRN, grouped
  top-2 routing — the paths the tiny model doesn't cover).
- `make_fixtures.py synthetic-qwen4` writes the committed random
  Qwen4-MoE text model `Fixtures/models/synthetic-qwen4` (transformers'
  Qwen4MoeForCausalLM; 3 streams so 4 is not assumed; indexer budget 8
  so selection is sparse; EOS mid-prompt) and its reference.
  `Qwen4ReferenceTests` is a plain CPU implementation of every Qwen4 block
  checked against it (the oracle for the GPU kernels). save_pretrained
  writes experts one tensor per expert; the published checkpoint has fused
  `experts.gate_up_proj` [E, 2I, H] / `down_proj` [E, H, I]. The n-gram
  table is `shard_K` tensors concatenated in K order.
- Reference conventions: activations are [tokens, features]; router
  indices/weights sorted by expert index; transformers' interleaved rope
  outputs de-interleaved (evens then odds).
- Rope/router semantics follow transformers 5.x DeepseekV3 (router always
  sigmoid + correction bias; group score = sum of top-2 per group).

## Engine status (reference path)

- `Engine/` + the `_ref` kernels (`core/`, `mla/attention_ref`, `moe/*_ref`) form a complete,
  unoptimised forward pass that matches transformers (logits within ~2e-5,
  greedy text token-identical on tiny + synthetic). These "reference
  kernels" are the oracle for optimised TensorOps kernels: keep them.
- Weights stay in the mmap'd files (`ModelWeights`, no-copy views); routed
  experts are reached via a per-layer GPU-address table.
  `ModelWeights.lockGPUFiles()` mlocks the GPU files (not `embed-*`, not
  the n-gram table): without it macOS drops pages of a model that barely
  fits and re-reads routed experts from the SSD every token (Qwen4 on
  32 GB: 24 GB read per 48 tokens, 2.2 tok/s; locked 22.8 GB: ~11 tok/s;
  user wire limit ~27 GB here). `metalchicken generate` and `profile` lock by
  default (`--no-lock` for generate) and warn about bytes the limit
  refuses; tests do not lock.
- Absorbed MLA with latent cache rows `[kv_lora | rope]` (fp32 for now);
  chunks must be consecutive positions of one sequence.
- Router: selections sorted by expert index, summed in that order, then
  shared experts. Results are bit-identical for the same manifest
  and chunking on every run and node. Decision 2026-12-23: different
  chunkings may round differently (prefill chunks use matrix kernels, decode
  uses per-row kernels; `Ops.matmulMinRows`) and are tested within tolerance.
- Partitioning (`Cluster/`): `PartitionPlan(rank, worldSize)` splits heads
  and dense/shared-FFN intermediate units N ways; routed experts stay whole,
  divided into contiguous ranges. The forward pass is segmented at 2 sync
  points per layer; `Collective` all-reduces partials (`LocalCollective` is a
  no-op, `InProcessGroup` simulates N ranks on threads in tests).
  Decision 2026-12-22: no 2x2 hybrid and no splitting of experts for now.
- Work arrives as a `StepManifest`; the engine rejects a manifest that
  disagrees with its state. Multi-node steps
  run as pre-queued command buffers chained by a `MTLSharedEvent`: segment k
  signals done, the session's sync queue all-reduces and signals ready, and
  segment k+1 waits on it. Single node: one command buffer.
- Decoding (`generateGreedy`) samples on the GPU (`argmax_sample`, lowest
  index wins ties) straight into the next step's input slot, keeping up to
  `window` (default 2, max `maxWindow`) steps queued; the CPU reads tokens
  back for streaming and discards steps queued past a stop token.
- Quantisation: `quantization_config` parses to `WeightQuantization`
  (`.int4Grouped` for compressed-tensors pack-quantized int4; anything else
  `.unsupported`, rejected at model load). Routed experts may be F32, BF16 or
  int4 (`ExpertFormat`); the expert table holds (values, scales) addresses
  for gate/up/down and `LoadInt4` decodes in the reference kernels. Other
  Linears are float only (as in K2.6's ignore list).
- Fixture `synthetic-int4` (committed): synthetic-mla with int4 experts; its
  reference is transformers on the exactly dequantised weights. It is in the
  shared test model list, so every model-level test covers int4.
- Fast kernels (`moe/experts_fast`, `mla/attention_split`, `linear_fast` in core/linear):
  decode-oriented, one simdgroup per output row, fixed reduction order;
  default wherever shapes allow, each with a switch back to the reference
  (`KernelFamily`: `Ops.linearKernels`, `MoEFFN.expertKernels/routerKernels`,
  `MLAAttention.kernels`) and tests against the reference kernels. The
  fast router (sigmoid and softmax) is bit-identical to the reference; the others are close.
  Attention is split-key (64-key blocks at absolute positions, fixed-order
  merge, partials capped at 64 MB); with heads % 8 == 0 one threadgroup
  per block computes all heads of up to 64 / heads tokens on simdgroup
  matrices (KV cache padded to whole blocks; bit-identical for any tokens
  per group). Prefill chunks (>= 16 rows: `Ops.matmulMinRows`,
  `MoEFFN.batchMinTokens`) use tiled simdgroup-matrix kernels: `linear_mm`,
  `linear_mm_batched` (MLA q absorb / v expand, one batch per head), and
  routed experts batched by expert (`moe_worklist_slots` / `_tiles` + `moe_*_mm`); these
  stage 16-wide k slices with the next slice prefetched into registers
  (tile shapes swept on M1 Pro: register pressure, not reuse, limits them).
  `linear_mm64` (2026-12-24): 64 x 64 tile, 32 x 32 per simdgroup, same
  k slices and order (bit-identical, tested) for chunks of at least
  `performance.linearLargeTileFrom` (64) tiles: 2.3 -> 2.8 TFLOPS on
  Qwen4's large shapes (MPS fp32: 3.3-3.9); fewer tiles underfill the GPU.
  Its loops need `clang loop unroll(full)`: without it 0.25 TFLOPS
  (forcing it in linear_mm and the expert tiles changed nothing).
  32-wide k slices: 2.5. Narrow linears in matrix-sized chunks (at most
  `numerics.matmulWideMaxOutputs` (8) outputs, wide by linearWideRatio:
  Qwen4's hyper inject, shared-expert gate) run `linear_wide`, as in
  decode (4 x 8192, 512 rows: 0.47 -> 0.12 ms). Qwen4 prefill GPU per
  chunk: DeltaNet 586 -> 508 ms, hyper reads 231 -> 191, attention 166 ->
  144; Moonlight ~ -60 ms.
  Its staged lines are padded to 20 floats (bank spread): -3%. Swept
  2026-12-24 (~40 variants, all bit-identical): 64 x 128 / 128 x 64 /
  128 x 128 tiles with 4 simdgroups spill (8x slower); with 8 or 16
  simdgroups of 32 x 32, double-buffered staging, k slices of 8 or 32,
  float4 staging with raw bf16 words, no register prefetch, fragments
  straight from device memory (bfloat weight fragments): none beats
  2.95 TFLOPS. The products alone (no loads or staging) run at 5.2
  TFLOPS and bf16 conversion costs ~2%, so staging into threadgroup
  memory (not overlapped) is the limit; MPS fp32 reaches 3.75. The same
  padding slowed the thin expert tiles (20.3 -> 22.4 ms per layer).
  MPS measured (2026-12-24, 1024 rows; encoder calls intercepted to read
  its launches): MPSMatrixMultiplication fp32 3.6-3.8 TFLOPS (64 x 64
  tile, 256 threads, 2 x 4 KB threadgroup memory); MPSGraph (fp32 x,
  bf16 weights cast to an fp32 temporary first) 3.9-4.2, its multiply
  alone 4.1-4.5 with our tile, 128 threads and 16-wide k slices. Both
  gave our exact bits in 28 of 30 shape / row cases (2048 x 4096 at
  16-17 rows differed by ~2e-6: it switches algorithm), identical run
  to run; fp16 inputs ~2e-4 off. So the gap was code, not configuration:
  linear_mm64 rewritten (same bits, tested; all snapshots unchanged):
  each thread stages one X word and one W word per slice (the old
  per-thread word arrays with a runtime X / W branch: -8%), no register
  prefetch of the next slice (now slower: 3.38 vs 3.18), whole tiles
  (`inDim % 16`) run an unchecked loop and store results from the
  accumulators (threadgroup memory 16 -> 11 KB). 2.91 -> 3.63 TFLOPS;
  512-token prefill Qwen4 259 -> 295 tok/s, Moonlight 360 -> 377. No
  help: 4-element vector loads (-8%), weights staged [k][out] (-1%),
  unpadded lines (-2%), 32-wide k slices (-10%).
  Same lesson in the expert tiles (default and thin, gate / up and
  down): no register prefetch of the next slice (bit-identical, all
  snapshots unchanged): MoE prefill per layer Qwen4 20.1 -> 18.6 ms,
  Moonlight routed experts 30.1 -> 28.0. Staging each kind (activations,
  gate, up) in its own rounds to make the matrix a compile-time choice
  unbalanced the default tile (64 words of each kind, 128 threads: 28.0
  -> 28.9), so its stager keeps one round-robin; the thin stager picks
  the matrix at compile time where words divide evenly (~2%, noise).
  512-token prefill after both changes: Qwen4 259 -> 311 tok/s,
  Moonlight 360 -> 396.
  Fused kernels (`Ops.fusedDecode`, default on; bit-identical to the
  dispatches they replace, tested): `add_rms_norm` (residual add + next
  norm), `linear_swiglu_fast` (decode gate + up + SwiGLU), `mla_prepare`
  (latent norm + key and query rope), `hc_down_inject` / `hc_up_mix`
  (Qwen4 hyper reads), `deltanet_ba_gates` / `deltanet_conv_norm` /
  `norm_rows_gate` (Qwen4 DeltaNet). A dependent dispatch costs ~3 us on
  M1 Pro; these remove ~135 of ~620 per Moonlight decode step (-0.4 ms).
  Int4 expert kernels were ALU-bound, not memory-bound (M1 Pro decode:
  102 GB/s, 179 with the int4 decode skipped): values are built from bits
  (`int4_value`, exact) and scales indexed by shift (int4 groups must be
  powers of two for the fast paths), giving 145 GB/s with identical
  results. Wider loads and several rows per simdgroup did not help.
  Decode attention (2026-12-23): `mla_absorb_q_fast` replaced the reference
  absorb (47 -> ~130 GB/s); the merge splits columns over threadgroups and
  computes block weights once; the head-batched split kernel picks its
  shape by threadgroup count (unpaired row tiles x 512 threads when few,
  paired x 256 when many; identical bits for every shape, tested). It is
  latency-bound (one block = one threadgroup at short context); at 8k
  context it reads the fp32 cache at ~65 GB/s.
  Decode linears with few outputs for their row length (outputs x
  `numerics.linearWideRatio` (8) <= inputs) use `linear_wide`: one
  threadgroup per output, fixed-order sum (linear_fast leaves the GPU
  idle there: 4 x 8192 43 -> 7 us); fused SwiGLU steps aside for those
  shapes so it stays bit-identical to what it replaces. Qwen4 hyper reads
  8.0 -> 6.1 ms per token (decode 47.7 -> 44.0), Moonlight 22.8 -> 22.3.
  The decode loops live in `include/linear.h` (`lin_partials`,
  `lin_wide_reduce`), shared with the fused hyper reads `hc_down_inject`
  (down + SiLU and inject in one wide dispatch) and `hc_up_mix` (up +
  mix): bit-identical (tested; all model snapshots unchanged), hyper
  reads 6.1 -> 5.65 ms per token.
  MoE prefill (2026-12-24, Qwen4 512-token chunk, per layer): routed
  experts 20.8 of 24.0 ms at ~1.25 TFLOPS useful work. Not the int4
  decode alone (removing it: -4 ms) nor weight bandwidth (< 30 GB/s);
  latency per 16-wide k step dominates (8-wide steps: 34 ms). Thin tiles
  (`moe_*_thin`: 16 slots x 64 / 128 outputs, 4 simdgroups of 16 x 32,
  raw weight words in flight and decoded at store) for
  `performance.expertThinBelow` (24) slots per expert or fewer: Qwen4 has
  ~16 (32-row tiles half empty). With float staging 24.0 -> 22.1; int4
  experts stage weights as half (`moe_*_thinh_int4`, k slices of 32,
  float x half products into float) when every scale makes q * s exact
  in half (`ExpertMatrix.scalesExactInHalf`: s = 0 or 2^-17 <= |s| <
  2^13, tested over all BF16 patterns): 20.6. Bit-identical to the
  default tiles (tested; all snapshots unchanged). The scale scan reads
  ~2 GB of scale pages on Qwen4 (11 s at load), so the first thin chunk
  of a layer starts it in the background and float staging runs until
  it is known. Raw-word staging slowed the default tile (Moonlight 30.2
  -> 32.7), so it keeps its stager. 1024-token chunks: experts ~20%
  less per token; 2048 exceeded the GPU watchdog as one command buffer
  (now split, below).
  Tried 2026-12-24 and dropped: thin tiles with the slots' rows gathered
  (contiguous) and activation fragments loaded from device memory, each
  simdgroup staging only its own 32 weight lines (lane = line) with
  simdgroup barriers only: 35.4 ms per layer (vs 20.6); with activations
  from threadgroup memory instead (timing only) 26.3, so device-memory
  fragment loads cost ~9 ms and lane-per-line staging ~6; prefetching the
  next slice's fragments into registers: 46 (spills).
  Metal shader validation doubles threadgroup memory, so kernels keep it
  at or below half the device limit (`KernelLimitsTests`).
  Tried 2026-12-23 and dropped: half staging in the prefill matrix kernels
  (float accumulation) gave only +8% prefill on M1 Pro (staging-bound, not
  ALU-bound) for max logit error 1.25 and 2/218 top-1 changes on Moonlight
  (near-tie router flips); float staging matches decode within 1e-4.
  `metalchicken profile <dir> [context]` gives the per-block GPU breakdown for a
  decode step and a 512-token prefill chunk.
- Memory check (2026-12-28, `Device/SystemMemory.swift`): the Mac panicked
  twice (watchdogd timeout, 37 of 38.7 GB wired): once with Qwen4 in a CLI
  beside the app's locked copy, once with one test process at 31.7 GB. mlock's
  and Metal's limits did not prevent it. `SystemMemory.shortage` compares all wired memory plus
  the request with physical memory less 6 GB (1/16 on large machines); under
  100 MB is never refused. Asked by `Model.init(directory:)` (weights + 1 GB,
  waits 5 s for memory to be released; not the arch / store init that drafting
  uses), by `lockGPUFiles` before each file (`LockResult.shortage`: callers
  must not run the model then), so also when an idle server locks again: open
  requests get a 503, the model stays loaded and unlocked, the status shows
  the error until a request succeeds.
  Sessions (2026-12-29): `StepRunner.reserve` asks before each further session
  (else the request waits its turn), and the first is made while loading, so no
  room for it fails the load. Its own tally, not just the reading: macOS's wired
  count is a second or so late, and buffers are wired at first use. Wired when
  the first session is made (or the most seen beside our sessions in the last
  minute) + our sessions' bytes + the new ones. 8 requests at once, peak wired
  GB at context 4096 / 32768: Qwen4 31.9 / 32.1, gpt-oss 23.8 / 24.3 (the line is
  32.7; before, stopped by a guard at 31.5 to 33).
- Sessions grow (2026-12-29; `Session.capacity`, `resize`; the runner's only:
  solo sessions hold maxContext at once): the positional caches start at the
  prompt + `growBy` (4096) positions and grow by that or a quarter
  (`StepRunner.grow`), a layer at a time, rows copied by the CPU. Same bits for
  every size (whole key blocks; longrope and the prefix cache's identity go by
  maxContext). Growing drops the steps encoded ahead (they hold the old
  buffers), and none is encoded past the capacity. Free sessions keep their
  size until memory is needed; macOS shows memory let go up to 2 s late, so
  `fits` waits for it. No room while running (`Scheduler.growSessions`): worse
  requests (priority, then later ones) are paused; without pausing the request
  waits for others to end; if nothing can run, the worst ends with
  `FinishReason.outOfMemory` (server: 503, or an error event in a stream).
  Context 32768, M5 Max: one chat's wired GB Qwen4 30.1 -> 29.0, gpt-oss 24.0 ->
  21.4; the pause when growing at ~4000 tokens 92 / 63 ms. The rest of a larger
  context's cost is the batch's scratch. `GrowingSessionsTests` (5 of 5 mutations
  caught); the whole suite also passes with growBy 1.
  Default context 32768 (`Scheduler.Config.defaultContext`: serve and the app;
  was 4096), cut to the model's max_position_embeddings by `ModelService`.
- Overlapping launches (2026-12-28, `Engine/Overlap.swift`,
  `performance.overlappingLaunches`: M5 Max on, off elsewhere (not
  measured)): decode steps (`Model.stepEncoder`: every session below
  matmulMinRows and batchMinTokens) use a concurrent encoder; chunks stay
  serial. Engine code launches only through `launchThreadgroups` /
  `launchThreads` (a barrier before every launch; OverlapTests refuses raw
  dispatches), and `launchLanes` runs independent chains side by side,
  aligned at their ends, one launch per step (a second one traps). MoE:
  router + routed experts, shared expert (`Ops.swiGLUSteps`), its gate;
  the short lanes are encoded first, or they start behind the routed
  experts and end last. Same bits (`OverlapTests.sameBits`: every
  end-to-end fixture and kernel setting).
  `router_select_flat` (replaced 2026-12-31 by `router_lanes`; routers without groups, every chip; bit-identical;
  not timed on M1 Pro): only the picked expert's lane rescans, and the
  softmax total loads 32 values at a time: added one by one in index
  order, each add waited for its load (selection alone 22.7 us per layer
  on Qwen4, 17 after the rescan change only).
  Qwen4 int4-linears, M5 Max: MoE 4.1 -> 2.9 ms per token, step 11.5 ->
  10.5 ms GPU, 80 -> 85 tok/s, generate 76 (92 with drafts), same text.
  Overlap alone (no kernel change, shared expert beside the router
  product) gained nothing: most launches depend on the one before.
  A step is 985 launches; a dependent one costs ~1.4 us (barrier or serial
  encoder alike). Running them with no waits at all (6.4 ms) is not a
  bound: kernels then run before their inputs exist. This Mac (32 GPU
  cores) reads at most 442 GB/s, not the 40-core chip's 614.
  How to find slow spots: run the first k launches of every layer and
  take differences (costs in context add up to the block). Per layer, us:
  MoE routed gate + up 28, down 14 (~340 GB/s); DeltaNet qkv 30, z 16
  (~300 GB/s), out 23 (~200), recurrence 13; hyper read 3.7 + 13 + 11.5.
  Wall minus GPU time went from ~1.0 to ~1.3 ms per token (not explained).
  DeltaNet (2026-12-28, one-token steps with the fused kernels): after qkv,
  z and the gates run beside each sequence's convolution, then the
  recurrence. Per layer 89 us without lanes, 80 so; z beside the recurrence
  83, beside qkv 81, one `linear_fast_multi` for qkv and z 82. Only models
  with DeltaNet layers overlap (`Model.overlappingLaunches`): gpt-oss and
  Moonlight lost 1-2% to the barriers with little to run side by side.
  Outputs per simdgroup of the decode linears (`performance.linearFastOuts`
  for linear_fast(_multi), `linearSwigluOuts` for linear_swiglu_fast;
  macros LIN_FAST_OUTS / LIN_GLU_OUTS; 1, 2 or 4, same bits:
  `OverlapTests.linearOutsKeepTheBits`, `partialOutputGroups`): 4 was
  chosen on M1 Pro and stays there; M5 Max 2 and 1. Alone, int4, one row,
  us at 4 / 2 / 1 outputs: 2048 x 4096 (DeltaNet out) 23.0 / 16.9 / 19.0,
  attention o 21.6 / 15.2 / 14.5, 8192 x 2048 43.5 / 41.1 / 45.4, 512 x 2048
  8.9 / 5.3 / 3.5; 8 outputs twice as slow; simdgroups per threadgroup
  (1-8) matter little.
  Qwen4 int4-linears, both changes: DeltaNet 2.9 -> 2.4 ms per token, MoE
  2.9 -> 2.7, step 10.5 -> 9.7 ms GPU, 85 -> 91 tok/s, same text (int4 copy
  16.4 -> 15.7 since before overlap). Generate runs vary by 15-30%: compare
  with the profiler.
- M1 choices rechecked on M5 Max (2026-12-28; all in the M5 Max entry of
  `KernelTuning`, every other chip keeps its values: pinned by tests, and 45
  fixture models under the M1 settings gave the same bits before and
  after; row counts set again on 2026-12-29, see the next entry). Row counts
  (numerics): per-row kernels up to `matmulMinRows` 40
  (was 16), experts batched from 24 (16), TensorOps linears from 80 (128).
  Qwen4 int4-linears, ms per prompt of 16 / 32 / 90 tokens: 81 / 91 / 130 ->
  42 / 78 / 118; Moonlight 41.6 / 46.9 / 72.5 -> 30.4 / 49.5 / 63.2; gpt-oss
  56 / 63 / 86 -> 54 / 59 / 80. The best switch differs by model (all per-row
  against all matrix: Qwen4 ~40, Moonlight ~24, gpt-oss ~16): these are a
  compromise. `numerics.normThreads` 512 (256; ROW_THREADS, all row-wise
  norms): 0.1-0.2 ms per token. `numerics.prefillChunk` 2048 (1024;
  `makeSession` without maxChunk): 1-2% on 8192 tokens, more scratch.
  `speculativeMaxDecoding` 6 (2; later 12, see drafts at 3 to 10 sessions): 4 requests 199 -> 207 tok/s, 6 206 -> 210.
  Sampler over all cores (`core/sample_split.metal`,
  `performance.sampleSplitFrom` vocabulary size, 0 = never; M5 Max 16384):
  `sample_tokens` runs a row in one threadgroup, so on one core. Here each
  of its 32 lane groups is a threadgroup and each scan a launch (largest,
  8 passes per cut-off, draw, pick), state in two alternating slots; same
  lanes and order, so the same tokens (`SamplingTests.
  splitGivesTheSameTokens`). Loading 4 logits at a time per lane mattered
  as much as the cores (top-p 2.47 ms one core, 1.12 split, 0.44 with it; 8
  or 16 ahead slower). Vocabulary 248k, ms: top-k 1.41 -> 0.43, top-p 2.47 ->
  0.44, both 1.76 -> 0.78; generation with top-p +6-7% on three models.
  No gain (Qwen4, in a real step): simdgroups per threadgroup of the fast
  expert, hyper up and DeltaNet recurrence kernels (1/4 to 4 times), threads
  of the wide linears (64-512), linearWideRatio, linearLargeTileFrom,
  matmulWideMaxOutputs, tensorLinearMinOutputs, DeltaNet chunk columns,
  command buffer size; a BF16 KV cache (0.254 -> 0.240 ms per attention
  layer at context 8000).
  Server chunks (`numerics.serveChunk`, for `Scheduler.Config`,
  `metalchicken serve` and the app when none is given: M5 Max 512 (2048 since 2026-12-30, below), others 256;
  a chunk saved in the app's settings.json stays). Qwen4 int4-linears, ms at
  chunks 256 / 512 / 1024 / 2048: first token of a 3500-token prompt 2950 /
  2411 / 2287 / 2175 (Moonlight 2003 / 1797 / 1721 / 1682), 300 tokens 300 /
  225 / 225 / 225; longest stall of another reply meanwhile 272 / 412 / 703 /
  1246; next chat turn after 1500 tokens 404 / 568 / 443 / 1017 (the prefix
  cache saves chunk boundaries only); memory with 6 sessions 3.2 / 3.4 /
  3.8 / 4.7 GB.
  Tests of kernels picked by row count must set the counts themselves,
  not take this Mac's.
- Kernels reviewed for M5 Max (2026-12-29; every tuning value and hard-coded
  size, by timing each launch of real steps). Changed:
  Linears read in place (`core/linear_tensor.metal`, `Engine/TensorLinear.swift`):
  `linear_split_rows` writes each activation row once as hi / lo halves, then
  one threadgroup per 32 x 32 tile lets the accelerators read activations and
  weights from device memory (int4 as `uint4b_format`, stored q + 8: minus 8
  times each row's sum per scale group, scaled as float products). Alone,
  512 rows: int4 12-15 -> 20-22 TFLOPS, BF16 15-19 -> 18-24, about half the
  error. A tile's 4 simdgroups each take a run of k (few tiles: 256 outputs
  from 8192 inputs 350 -> 155 us). When: rows (power of two below, at least
  `tensorLinearMinRows` 9) x outputs >= `tensorLinearMinWork` 20480, or
  `tensorLinearMinWorkWide` 6144 where `linear_wide` is the alternative; else
  per-row kernels: `linear_mm` wins at no size where TensorOps can run
  (`Ops.linearKernel` decides). `LinearClass` is therefore {matrix,
  tensorRows}, still by each session's own tokens. The split buffer is one per
  model (`Ops.tensorScratch`).
  Expert lists on every core (`moe/worklist.metal`, every chip, same lists):
  one core did it all, 380 us per layer for Qwen4's 512 tokens.
  Indexer scores as matrix tiles (`attention/indexer_matrix.metal`,
  `Engine/IndexerScores.swift`) wherever chunks attend to whole keys.
  DeltaNet chunks (`recurrent/deltanet_chunked.metal`, every chip, same bits):
  the state kernel scales Q and K in registers instead of reading scaled
  copies per value head; logs in parallel. 460 -> 371 us (Qwen4's shape, 512
  tokens), 1319 -> 1039 (Dory2's). Swept again: 32 tokens and 16 columns stay.
  No help: right-looking substitution, skipping T's zero blocks.
  Same bits, every chip: `mamba2_chunk_cb` 8 loads ahead (3 times faster;
  Granite 1B's scan of 512 tokens 254 -> 219 us, synthetic weights only: no
  Mamba2 model is here), `token_logprobs` (a thread looks again only when its
  own id was listed; 20 alternatives of 248k 1.05 -> 0.29 ms; the drafts'
  confidence uses it every step).
  Row counts, M5 Max (chunks of 10 to 200 tokens, six models):
  `matmulMinRows` 24 (only F32 weights, MLA's per-head products and the fused
  decode kernels still go by it), `batchedExpertMinTokens` 24 but
  `batchedExpertMinTokensFP4` 13 (read in place; gpt-oss at 18 tokens 58 -> 49
  ms), `deltaNetChunkFrom` 96 (16 again since `.tensor`), `mamba2ChunkFrom` 40 (were 16). Step times are
  measured with decode kernels whatever these say (`Batch.decodeKernels`).
  Prompt chunks before -> after, ms at 16 / 32 / 64 / 128 / 512 tokens, same top
  token: Qwen4 int4-linears 41 / 71 / 105 / 134 / 322 -> 35 / 51 / 69 / 95 / 255
  (512 at context 24576: 554 -> 448); Dory2 int4 41 / 81 / 92 / 127 / 427 -> 27 /
  31 / 47 / 76 / 291; Moonlight 29 / 45 / 54 / 70 / 192 -> 29 / 36 / 45 / 59 / 167;
  gpt-oss 52 / 60 / 76 / 95 / 227 -> 47 / 57 / 67 / 84 / 208; Gemma 3 1B 8.9 / 15 /
  20 / 24 / 59 -> 8.2 / 9.4 / 10 / 14 / 43; Qwen3.5-0.8B 8.3 / 12 / 15 / 19 / 47 ->
  6.9 / 8.5 / 9.6 / 12 / 36. References met on all six (Qwen3.5, 799 tokens:
  6.8e-5 -> 4.4e-5). `serveChunk` stays 512 (4096 tokens of Qwen4 at 256 / 512 /
  1024: 2.51 / 2.19 / 2.10 s, longest step 167 / 293 / 558 ms).
  Generated text (1,600-token prompts, 128 tokens) is the same on five; Qwen4's
  parts at a near-tie (0.15 to 0.25 of 21) where the new kernels agree with a
  token-by-token run and the old ones did not.
  Left as they are: int4 expert tiles (reading in place gains nothing at 16-48
  rows per expert), hyper reads and element-wise kernels (at the memory limit),
  decode attention (8000 tokens of context cost 1 ms per token), sharing one
  split between linears of the same x (< 1%).
  A test comparing one kernel on two weight formats must name the kernel:
  `.tensor` takes int4 and BF16 but not F32.
- Int4 experts with operands in registers (2026-12-29, `moe/experts_lanes.metal`,
  `include/lanes.h`; M5 Max; learnt from Splash 1.9.2, github.com/incoai/splash,
  whose prompts are 4 to 6 times faster: `TODO.md`): each lane loads its part of
  activations and weights straight into matmul2d's cooperative tensors: no
  staging in threadgroup memory, no barriers, rows read where they are. Same
  accuracy as the staged tiles (hi + lo halves, 6e-7). Alone, Qwen4's shape, ms at
  512 / 2048 tokens 2.44 / 6.69 -> 1.84 / 5.11; in the model MoE 2.69 -> 2.17 ms per
  layer, 512-token chunk 249 -> 228 ms; Moonlight 167 -> 145. References met as before.
  Which lane holds what is not documented: `MetalContext.hasLaneLayout` asks the
  GPU once, and without it, or for shapes not in whole 32s or scale groups under
  32, the staged `.tensor` kernels run. Apple's documented `linear` layout is 2-3
  times slower here. Trap: store four neighbouring results as one float4; whether
  the compiler joins four stores depends on trifles (3.6 or 4.1 ms for the same
  kernel). Not tried on the other kernels yet.
  Larger chunks (`metalchicken profile DIR --chunk N`), Qwen4, ms per 512 tokens at
  chunks of 512 / 1024 / 2048: MoE 87 / 76 / 72, but hyper reads 39 / 48 / 60,
  attention 20 / 22 / 28, DeltaNet 70 / 72 / 76: no gain overall until those are
  fixed, and 2048 does not fit beside Qwen4 at context 40000 here.
- One product per activation (2026-12-29, Tim's decision; `numerics.tensorHalves`,
  macro XT_HALVES: 2 default, M5 Max 1; every tensor kernel: linears, int4 and
  FP4 experts). Two products (rounded half + what rounding left) give float32
  accuracy and were at 90% of what the matrix units can do (of a Qwen4 DeltaNet
  layer's 2.3 ms per 512 tokens the int4 linears were 1.5); one rounds each
  activation to 11 bits (error ~4e-4 of a product). Prompts, tok/s (512-token
  chunks): Qwen4 int4-linears 2238 -> 2797, Moonlight 3522 -> 4425, gpt-oss 2547 ->
  3370, Dory2 int4 1749 -> 2482, Qwen3.5-0.8B 14040 -> 18247, Gemma 3 1B 11861 ->
  16491. Int4 linears must take the offset (q + 8) off with the sums of the
  rounded activations.
  Quality, one against two products (10 texts x 1024 tokens, every 4th position;
  KL in nats, same top token, change of loss +- its error over the texts): Qwen4
  0.0118, 96.5%, -0.0007 +- 0.003; gpt-oss 0.0028, 98.6%, +0.003 +- 0.003 (worse on
  8 of 10); Moonlight 0.0001, 99.7%, 0; models without experts under 1e-5. So it
  is near-tied expert choices that move. (Qwen4's 4-bit weights: 0.167.)
  Full accuracy: {"numerics": {"tensorHalves": 2}} in the machine's tuning file.
  Tests compare with transformers at 2: use `MetalContext.accurate()`, not
  `MetalContext()`. `oneProductRoundsActivations`: the bits of two products on
  activations rounded beforehand; 4 of 4 mutations caught.
  Tried instead: activations as 16-bit integers with a scale per 32 values, two
  int8 x int4 products: 11% faster than two halves (applying the group scales
  costs what is saved), error 5e-5.
- Hyper-connection reads in fewer passes (2026-12-29; `numerics.hyperKernels`
  `.tensor`, M5 Max; `hyper/hyper_tensor.metal`, `Engine/TensorHyper.swift`; learnt
  from Splash, whose own profiler, dev/benchmarks/decode_profile.mm, was run beside
  ours: `TODO.md` has both by kernel). `hc_norm_split` writes the last block's
  output into the streams, norms them, works out the inject logits and writes the
  16-bit rows for the down product; `hc_up_mix_tensor` does the up product and the
  mix, working the normed values out again from the streams (nothing normed is
  stored in float32). So a hyper write waits for the next read (`pending` in
  `buildHybridSegments`, `hyperRead(write:)`); `flushStreams` writes it before the
  n-gram injection and the head. Where both projections take TensorOps, up to 4
  streams, hidden a multiple of 32; else as before. Qwen4 int4-linears, reads and
  writes, ms per chunk of 512 / 2048 tokens 37 / 219 -> 19 / 90, whole chunk 183 /
  756 -> 162 / 624 (2798 / 2710 -> 3162 / 3283 tok/s): larger chunks now pay a little.
  Served, first token of 2K / 8K / 33K tokens 0.89 / 3.95 / 21.6 -> 0.80 / 3.59 / 20.3 s
  (chunks of 1024: 0.74 / 3.36 / 19.3). Predictions as with the separate kernels (10
  texts, two products: KL 0.00000, every top token the same).
  The fixture's rank (16) is too small for these kernels: `TensorHyperTests` widens
  it with zeros. 8 of 10 mutations caught, the others change no result.
  Timing the first k launches of a block and taking differences can put one
  launch's cost on the next: `moe_combine` looked like 316 us, alone it takes 123.
- DeltaNet layers of prompt chunks on the neural accelerators (2026-12-29;
  `numerics.deltaNetKernels` `.tensor`, M5 Max; `recurrent/deltanet_tensor.metal`,
  `recurrent/deltanet_gate_tensor.metal`, `Engine/TensorDeltaNet.swift`; the idea from
  Splash). `deltanet_tensor_prep` does the q / k convolution and norms, writes keys and
  queries as 16-bit rows and solves each block of 16 tokens; `deltanet_tensor_scan`
  convolves v and walks the blocks, the state in float32 in the registers;
  `deltanet_gate_split` writes the gated norm as the split rows the output projection
  reads. kDim 64 or 128, vDim a multiple of 16 (the gate: 128), convolutions of 4
  taps for the merged form; else the earlier kernels. DeltaProduct uses the
  recurrence only. One operand half (M5 Max): the exact recurrence of keys rounded to
  11 bits; two: errors of 5e-7. Used from 16 tokens (`deltaNetChunkFrom`, was 96).
  Trap: a whole state row per simdgroup (four accumulators) was 2 to 3 times slower at
  2048 tokens (spills, presumably); two simdgroups with half of the key columns each,
  exchanging sums, are not.
  Recurrence alone, Qwen4's shape, us at 512 / 2048 tokens 367 / 2016 -> 136 / 503.
  DeltaNet, ms per chunk of 512 / 2048 tokens 52.5 / 220 -> 38.9 / 153; chunk 162 / 624
  -> 148 / 558 (3162 / 3283 -> 3464 / 3669 tok/s). Served, first token of 2K / 8K / 33K
  tokens 0.80 / 3.59 / 20.3 -> 0.74 / 3.36 / 19.3 s. Qwen3.5-0.8B 18250 -> 21390 tok/s, Dory2
  int4 2478 -> 2763. Against the earlier kernels (10 texts, 2,560 positions): two halves
  KL 0.0013, all but 0.0001 of it from one text; one half, from full accuracy, 0.0110 ->
  0.0126, loss change +0.0025 -> 0.0000 (+- 0.005): no measurable difference.
  References met as before (Qwen4, Qwen3.5, Dory2). `TensorDeltaNetTests`: 12 of 12
  mutations caught.
- Int4 experts' rows in 16 bits (2026-12-29, M5 Max; `moe/experts_lanes.metal`,
  `Engine/LaneExperts.swift`; the idea from Splash): a tile reads its rows once per 32
  outputs, so float32 rows were 4 times the bytes of the weights. Now x is read as
  `linear_split_rows` writes it (split once: the router and shared expert read the
  same rows, `Ops.linear(split:)`), h and y are halves with a power of two per 32
  values and lie by expert (`slotRow` from `moe_worklist_slots`: where a slot's row
  is), and `moe_combine_lanes` adds them up. Worklist reads 4 slots per load (every
  chip, same lists: 54 -> 13 us). Formats without lanes keep their kernels.
  Whole chunks of 32 / 128 / 512 / 2048 tokens, ms: Qwen4 int4-linears 40 / 63 / 148 / 556 ->
  38 / 60 / 136 / 509 (3464 / 3669 -> 3766 / 4023 tok/s; MoE 71 -> 58 of 512), Moonlight
  29 / 41 / 116 / 558 -> 28 / 38 / 103 / 518. Served, first token of 2K / 8K / 33K tokens
  0.74 / 3.36 / 19.3 -> 0.69 / 3.16 / 18.5 s (chunks of 1024: 0.62 / 2.88 / 17.8).
  Quality, one product from full accuracy (10 texts): KL 0.0126 -> 0.0115, loss
  change +0.0017 +- 0.004: as before. References met on six models. With two products
  the experts alone are 3% slower than before.
  Traps: powers of two laid out by row had 16 threadgroups writing one cache line
  (+0.3 ms per layer at 2048 tokens): by segment first; a segment of zeros must not
  set the row's scale (`LaneExpertTests`). Time experts with real choices (invented
  ones pad too little or too much): at 512 tokens ~170 of 256 are used, 40 of them
  by 1-2 tokens.
  Weights in tile order (measured alone, not built: the files would change): blocks
  of 32 rows x 32 values in the lanes' order, one block loaded ahead, 1.23 -> 1.08 ms
  per layer at 512 tokens, 3.33 -> 3.17 at 2048, which is all there is to gain
  (weights in the cache: 0.99 / 3.17): ~4% of a 512-token chunk, ~1% of 2048. One-token
  steps: the same (364 -> 376 GB/s, 0-3%). No help in the published order: staging whole
  lines, larger threadgroups, gate and up in one simdgroup, prefetching.
  14 of 15 mutations caught (the other leaves registers unset that happen to be 0).
- Int4 experts in fewer passes (2026-12-30, M5 Max; `moe/experts_lanes.metal`, `Engine/LaneExperts.swift`; learnt
  from Splash; replaces the number formats of the entry above). (1) h's power of two is per row and guaranteed, not
  measured: `moe_lane_bounds` works out once per layer each expert's largest row sum of |scale|, which with x's
  row scale bounds |h| (`lane_h_scale`). Weights take one power of two per matrix (per row only where a product
  would lose bits in half). y keeps a measured power per 32 values: one per row or none was 0.07 to 0.12 ms per
  layer faster at 2048 tokens, but output dimensions differ too much in size. (2) A shared expert of the routed
  ones' width (int4, no biases, single node: `MoEWeights.laneShared`) is table entry E and every token's last
  slot (`WorklistParams.topK`), added by `moe_combine_lanes` with its sigmoid gate. Experts with biases or the
  clamped activation run the staged kernels.
  Last layer (every chip, single node; `Batch.headRuns`): from its FFN on, only the rows whose logits are asked for,
  with the kernels their whole chunk takes, so the same bits (`LastLayerTests`, every end-to-end fixture). Never with an
  MTP cache in the step (the head reads every row): no gain for Qwen4 with drafts, and none measured on other models
  yet.
  Qwen4 int4-linears, MoE ms per chunk of 512 / 2048 tokens 57.9 / 168.2 -> 49.4 / 137.7; whole chunk 127 / 456 ->
  118 / 426 (4035 / 4489 -> 4322 / 4809 tok/s). Served, first token of 2K / 8K / 33K tokens 0.65 / 2.48 / 10.16 -> 0.63 /
  2.36 / 9.60 s. References met (2.9e-5 to 5.1e-5). Quality from full accuracy (10 texts, one product): KL 0.0116 ->
  0.0116, loss change -0.0055 both; with two products new against old 0.0013, nearly all from one text.
  Only Qwen4 was run (Tim, 2026-12-30: no other real models until said otherwise): Moonlight's experts, gpt-oss, Dory2,
  Qwen3.5 and Gemma are checked on fixtures only. 18 of 18 mutations caught.
  `ops.view(batchedExperts:)` nil: by row count; true / false: as said.
- Rows in 16 bits from one step to the next (2026-12-30, M5 Max): a prompt chunk's rows are written once as split
  rows by the kernel that makes them, not in float32 for `linear_split_rows` to read again. `Ops.InputRows`: a
  block's input, shared by all its linears (`ready`: `hc_up_mix_tensor` wrote it; else the first linear that needs
  it does). `attention/prep_tensor` (`Engine/AttentionPrep.swift`): `qsa_prep` norms and ropes q and k in one pass, q
  as split rows; `qsa_gate_split` the output gate and split (same bits as before). `linear_one_split`: one-output
  gates from split rows. `xl_store_split` is the one writer. The float32 result of a hyper read is written only if
  something reads it (`readsOnlySplit`).
  These kernels see a row in parts, so its power of two comes from a bound, not its largest value: sqrt(dim) x
  the largest norm weight (`Ops.boundScale`). Trap: the experts' h took its power from x's squared, and with a
  bound ~50 times too large h lost its bits (KL 0.019 against the kernels before even with two products; every
  test here passed). The bound also holds for a row's length (root of the sum of squares), so
  `lane_h_scale` uses the lengths of the weights' rows then (`ExpertParams.xLength`, `LaneBounds.gateLength`): 0.0017,
  nearly all of it two texts. A new number format needs the quality comparison with `tensorHalves` 2, not only 1.
  Qwen4 int4-linears, ms per chunk of 512 / 2048 tokens 118 / 426 -> 115 / 409 (4452 / 5001 tok/s): attention 56 -> 49
  of 2048, DeltaNet 132 -> 126, MoE 138 -> 134. Served, first token of 2K / 8K / 33K tokens 0.63 / 2.36 / 9.60 -> 0.64 /
  2.29 / 9.46 s. References met (2.9e-5 to 5.1e-5). Quality from full accuracy (10 texts, one product): KL 0.0114 ->
  0.0107, loss change -0.0060 -> -0.0045 (+- 0.005): as before. Only Qwen4 was run, as above. `SharedRowsTests`,
  `LaneExpertTests.rowsBoundByLength`: 20 of 20 mutations caught.
- Int4 linears in tiles of 64 rows (2026-12-30, `core/linear_tall`, `numerics.tensorLinearTallFrom` rows x outputs: M5
  Max 2^20, others 0 = never): where there are enough tiles for every core, a simdgroup takes 64 rows x 32 outputs
  and sums all of k, weights staged as halves: 43-44 -> 49 TFLOPS (limit ~50). Too few tiles lose up to half the speed
  (the numbers are in the file). Not linear_lanes' bits, so chosen by the sequence's class of rows, as
  `usesTensorLinear`; fewer than 64 rows of such a class take `linear_tall_short_int4`. Split rows hold at least 64.
  Trap, again: `if (r < rows)` around the stores, even in a loop that does not run, keeps the compiler from
  joining neighbouring stores (40 TFLOPS): a kernel of its own for the case.
  Qwen4 int4-linears, ms per chunk of 512 / 2048 tokens 115 / 409 -> 114 / 399 (4483 / 5128 tok/s; 256 tokens the
  same). Served, first token of 2K / 8K / 33K tokens 0.60 / 2.28 / 9.28 s. References met; KL against the kernels
  before 0.0004 (two products), from full accuracy 0.0123 (one). Only Qwen4 was run. 7 of 7 mutations caught.
- Relaxed maths in four kernel files (2026-12-30, M5 Max; `#pragma METAL fp math_mode(relaxed)` at the top of
  `core/linear_tall`, `core/linear_lanes`, `moe/experts_lanes`, `recurrent/deltanet_tensor`; everything else is compiled
  with `mathMode = .safe`): the compiler may regroup sums; infinities and NaNs keep their meaning. Large int4
  linears 8% faster, DeltaNet's scan 13%, gate / up 3%. `fast` gains nothing more, `contract(fast)` alone nothing at
  all, and the other prompt kernels nothing. Still the same bits from run to run and between tile shapes (the
  bit-identity tests pass), but another compiler could group differently: the pragma is in the source, so the
  numerics fingerprint covers it. Never in the samplers (NaN masks). Qwen4 int4-linears, ms per chunk of 512 / 2048
  tokens 114 / 399 -> 109 / 385 (4682 / 5314 tok/s). References met; KL against the kernels before 0.0002 (two products),
  from full accuracy 0.0124 -> 0.0119 (one). Only Qwen4 was run.
- Hyper-connections move less memory (2026-12-30, M5 Max): (1) `linear_tensor_run` (core/linear_tensor;
  `numerics.tensorLinearOneRunFrom` rows x outputs: M5 Max 2^19, others 0 = never): BF16 linears with a simdgroup per
  tile that sums all of k. The down product at 512 / 1024 / 2048 rows, us: 50 / 145 / 411 -> 141 / 169 / 240, so for 2048 rows
  only. (2) `hc_up_mix_tensor` takes the normed values from the 16-bit rows the down product reads, not from the
  float32 streams (285 -> 253 us at 2048 rows, nothing at 512). With one product they are then rounded to 11 bits there too.
  Trap: every `Ops.splitRows` is the same scratch buffer ("until the next call"); two sets alive at once need a
  buffer of their own (`HyperScratch.low`). With the mix reading overwritten rows, MoE looked 18 ms faster (other experts
  chosen): when a change speeds up a block it does not touch, suspect the values.
  Qwen4 int4-linears, ms per chunk of 512 / 1024 / 2048 tokens 109 / 196 / 385 -> 109 / 195 / 368. Served, first token of 8K
  tokens, with the entry above: 2.28 -> 2.22 s; chunks of 2048 1.90 -> 1.76. References met; KL against the kernels
  before (two products) 0.0002, with (1) at 512 rows 0.0023 (three texts, loss unchanged); from full accuracy 0.0120 ->
  0.0125, with (1) 0.0133, loss change +0.0007 +- 0.005. Only Qwen4 was run. 11 of 11 mutations caught.
  Not done: writing the streams only every second block, as Splash does: the norm kernel takes 315 us instead of 421
  without the store (2048 rows), 91 instead of 97 (512), so 3-4 ms of 368 and 0.2 of 109, for a second set of
  block outputs and inject logits. `hc_norm_split` runs at the speed of memory (184 MB per call).
  Where a served prompt's time goes (8,442 tokens, before both entries; Splash 1.13 s, ours 2.28): chunks of 512 not 2048
  0.38 s, slower kernels ~0.37, no 8-bit activations ~0.26, the MTP head over the prompt ~0.1, saving states ~0.02.
- Decode linears and hyper reads on the neural accelerators (2026-12-30; `numerics.decodeKernels` `.tensor`, M5 Max,
  others `.fast`; `include/decode.h`, `core/linear_decode`, `hyper/hyper_decode`, `Engine/DecodeLinear.swift`; learnt
  from Splash): steps of several rows (drafts being checked, several chats) for little more than one. A tile is one
  16 x 32 x 16 product whose rows 0-7 are 8 activation rows rounded to half and rows 8-15 what that left: float32
  accuracy (2e-7) whatever `tensorHalves` says, 8 rows for the price of one (linears on M5 Max: 16 rows, rounded, since 2027-01-01, `decodeHalves` below). k in 16 runs, a simdgroup each, added in
  order. Every step size runs the same kernel, so a row keeps its bits and drafts still give the tokens of one token
  at a time (texts of 8 prompts x 300 tokens the same with and without drafts, at 1 to 8 chats). For int4 (groups of
  32) and BF16 weights from 64 outputs, inputs in whole 32s; DeltaNet's b / a and other narrow ones keep `linear_wide`.
  Int4: one power of two per matrix (`GPUTensor.decodePower`: the CPU reads its scales once). A hyper read is three
  launches (two stages since 2026-12-31, below): write + norm + inject logits by stream, the down product in 4 parts, up + mix; streams keep
  `hc_write`'s bits (that kernel is compiled with safe maths, the products relaxed).
  Qwen4 int4-linears, GPU ms per step of 1 / 2 / 4 / 8 chats 9.65 / 11.8 / 15.7 / 25.9 -> 10.4 / 12.2 / 15.5 / 21.5 (at 8:
  hyper reads 4.8 -> 3.6, DeltaNet 5.6 -> 4.1, attention 2.3 -> 1.9, head 1.5 -> 0.7; MoE 11.7 -> 11.1, now half of it).
  One session, ms per step of 1 / 2 / 3 / 8 / 16 rows 11.4 / 12.9 / 14.7 / 24.7 / 40.2 -> 12.2 / 13.5 / 14.6 / 20.4 / 29.3: one
  row costs 0.8 ms more (hyper reads 0.5). Served with drafts, tok/s (two runs each), code at 1 / 2 / 4 chats 187 / 227 /
  268 -> 192 / 263 / 340, prose 133 / 182 / 223 -> 132 / 190 / 270, 8 mixed 267 -> 355. Without drafts one chat is slower
  (step 9.65 -> 10.4).
  References met (2.7e-5 to 5.6e-5), draft agreement unchanged; KL against the kernels before, read 8 tokens at a time,
  0.00002 (10 texts). Only Qwen4 was run. 29 of 30 mutations caught, the other changes no result.
  Traps: rows of weights 16 KB apart (8192 BF16 values) share their place in the cache: reading 32 values of k at a
  time lost each 128-byte line before its second half was used (17 -> 12.6 us for the down product with 64). A kernel
  timed alone, over and over, looks ~3 us per hyper read better than between others. A layout question first asked
  inside a lane launched a kernel there (`MetalContext.checkLayout` leaves the lane now).
  Greedy texts after short prompts (34-41 tokens) differ from the kernels before: not decoding (after longer prompts
  the logits agree to 1e-13), but the prompt's one-product kernels, whose rounding to 11 bits makes any 1e-7 before
  them visible; with `tensorHalves` 2 old, new and one full read agree.
- Prompt attention on the neural accelerators (2026-12-29; `numerics.attentionTensorFrom`
  tokens, M5 Max 24, others 0 = never; only with `tensorHalves` 1; `attention/attend_tensor.metal`,
  `Engine/AttentionTensor.swift`; the design is Splash's, the code ours). Scores, softmax and
  output in one kernel: a tile is 32 rows (Qwen4: 4 tokens x 8 query heads of one KV head),
  walks its keys in steps (of 128 at Qwen4's head size), keeps an online softmax (weights as
  halves in threadgroup memory, output sums in registers, scaled down when the largest score
  rises). No scores in device memory. With an indexer each tile has a list of the blocks of 4
  keys its few tokens picked (`qsa_tile_blocks`): at 32k tokens of context 3,700 keys (a token:
  2,048), where the 32-token tiles of `whole_picked` needed 9,500. Head sizes 64, 128, 256, up
  to 32 query heads per KV head, indexer groups of 4; else, and at `tensorHalves` 2, the float32
  kernels as before. Queries are split once (`linear_split_rows`), keys and values rounded to
  halves while loading (since 2026-12-31 the cache holds them so, below; they must be below 65504). A row's bits depend
  on the chunk (its tile's keys), not on other sequences.
  Attention per layer and 512-token chunk of Qwen4 int4-linears at 32k tokens of context: the
  products 21.7 -> ~1.9 ms. Whole attention block, ms per layer at 512 / 2048 tokens from an
  empty context: Qwen4 1.47 / 8.6 -> 1.27 / 6.2, gpt-oss 1.42 / 7.7 -> 1.08 / 4.9, Qwen3.5-0.8B
  0.49 / 3.3 -> 0.37 / 1.95, Gemma 3 1B 0.25 / 1.28 -> 0.18 / 0.73; never slower down to 32 tokens
  (at 16k of context too). Served, Qwen4, first token of 2K / 8K / 33K tokens 0.69 / 3.16 / 18.5
  -> 0.66 / 2.58 / 10.5 s (chunks of 1024: 0.59 / 2.31; 33K without
  drafts, for memory: 9.3 against 10.3 at 512).
  Traps: `cond ? load : 0` around the value loads cost 30% (load key 0 instead: its weight is
  0). Leaving out single launches while tracing changes what later layers pick: time kernels on
  recorded inputs. Halved copies of keys and values made
  per chunk: 0.1 ms less per layer in short contexts, nothing at 32k.
  Left at 32k: scores of the indexer 0.43 ms per layer, selection 0.34; short chunks in long
  contexts have few tiles (32 tokens at 16k, Qwen3.5: 1.45 ms), so splitting a tile's keys would
  help there. `AttendTensorTests`: 20 of 20 mutations caught.
  Quality against full accuracy (KL in nats, 10 texts each), old attention with one product ->
  this: texts of 1,024 tokens 0.0115 -> 0.0114, of 5,120 (the indexer picks) 0.0074 -> 0.0075,
  loss change +0.0048 -> +0.0031 (+- 0.003): no measurable difference.
- Int4 linears with both operands in registers (2026-12-30, M5 Max; `core/linear_lanes.metal`,
  `Ops.tensorProductKernel`; the experts' `lane_walk`, now over a range of k): the same split rows as
  `linear_tensor`, scales applied while loading, so nothing is corrected or scaled after each 32
  values of k. 36 -> 43-44 TFLOPS from 512 rows on (limit ~50), faster at every size tried from 9 rows;
  error 2-3e-7 (was 1e-7; one product rounds to 4e-4). Tiles of 32 rows, of 16 up to 16 rows; k always in
  four runs, a simdgroup each, summed in order, so tiles have equal bits (`tileHeightsKeepTheBits`). BF16
  weights keep `linear_tensor`: in registers they gain nothing (40-43 both ways). Without
  `hasLaneLayout`: `linear_tensor_int4`.
  Tried: one simdgroup summing all of k 47-49 TFLOPS, but a third of the speed with few tiles; two runs
  46-47, slower below 100 rows; one simdgroup doing all four runs 26-28; the runs' sums kept in
  registers 33.
  Prompt chunks, ms: Qwen4 int4-linears, 512 / 2048 tokens 134 / 486 -> 127 / 456 (DeltaNet 5.1 -> 4.4 per layer
  at 2048, attention 6.2 -> 5.6), Dory2 int4, 512 tokens 183 -> 162. Served, first token of 2K / 8K /
  33K tokens 0.65 / 2.57 / 10.50 -> 0.62 / 2.45 / 10.02 s. 14 of 14 mutations caught.
  A near-tie in a reference: Qwen4 int4-linears' prompt has two experts 9.5e-7 apart (layer 31), and any
  change of rounding there moves the logits by 0.01. Its logits are now checked on two other prompts
  (`reference-linears/{monday,bread}`), and the test refuses references with choices closer than 5e-5
  (`smallest_router_gap` in their manifests; `qwen4_reference.py --prompt TEXT --steps 0`, 100 s). When a
  real-model test fails after a kernel change, compare the router scores by layer first.
- Several long conversations (2026-12-29; coding agents, prompts of 4k to 16k
  tokens, on Qwen4 int4-linears, M5 Max; before: 4 agents 63 tok/s with failed
  requests, 8 agents 53 and 7 of them failed, once the server was killed by
  macOS). (1) The stepping thread had no autorelease pool: every state read
  from disk (`FileHandle.read`) stayed in memory; now `Scheduler.step`,
  `PrefixCache.readFile` and its writer have one, and only one write is queued
  (queued bytes were not counted): `nothingIsKeptBeyondTheBudget`. (2) The
  cache's default margin is 1/8 of memory (4 to 16 GB; was 2): "free" counts
  other programs' inactive pages. (3) `StepRunner.fits` lets free sessions go
  when making them small is not enough (each keeps its recurrent copies), and
  with more than one session keeps room for 3 states in transit
  (`savingBytes`). (4) Equal requests' turns last at least 40 x state bytes / 3
  GB/s (`Scheduler.turn`): 2 s turns wrote 0.5 GB each. Now all finish, total
  tok/s, prompts included: 4 agents 78 to 91, 8 agents 89. Two sessions hold
  about all this Mac has room for at 16k tokens; two agents together are no
  faster than one after the other (116 against 118).
- Device and tuning (`Device/`): `DeviceInfo` (chip name and generation /
  tier, GPU architecture, IORegistry core count, families, limits) and
  `KernelTuning`, owned by `MetalContext`: every kernel choice and tuning
  value in one place. `numerics` settings change results (within
  tolerance) and must match on every cluster node; `performance` settings
  give identical bits for every value (each has a bit-identity test). Values
  come from `KernelTuning.builtIn(for:)` (M1 Pro, the
  defaults every other chip takes, and M5 Max, 2026-12-27: add per-chip
  entries in `measured(for:)` when measured on that hardware), overlaid by a partial
  JSON file (METALCHICKEN_TUNING, else ~/Library/Application Support/
  MetalChicken/tuning/<device id>.json); unknown keys and invalid values are
  errors. Tile sizes are compile-time macros of the kernels (EMM_ROWS,
  EMM_K), and Swift reads the same values. A new kernel variant is a new
  `KernelFamily` case (`.tensor`, below): every selection point is a
  switch, so each must decide; `validate(for:)` gates it by device.
  TensorOps experts (2026-12-27, `moe/experts_tensor.metal`,
  `numerics.expertKernels` `.tensor`; built in for M5 Max only, refused
  without family apple10, whose tests also skip the file): batched
  (prefill) 4-bit experts through Metal's `matmul2d` on the GPU's neural
  accelerators; float experts and decode run `.fast`. Same worklist,
  slots, expert table and biases as `experts_mm`; tiles of 32 slots x 64
  outputs, k steps of 32, one 16 x 32 product per simdgroup. The
  accelerators take 16-bit operands: float32 ones are slow (Moonlight's
  shape 7 TFLOPS) or, with relaxed precision, inexact (1.5e-3 of the
  output's RMS); activations rounded to half 22 TFLOPS at 7.6e-4. So each
  activation is split into hi + lo halves, both multiplied: 17 TFLOPS at
  3.5e-6, as float32. Rows are first scaled by exact powers of two
  (`moe_row_scale` for x and h, each weight row by its largest scale) so
  nothing overflows half (`TensorExpertTests.extremeMagnitudes`: x rows
  1e-4 to 1e5, weight rows 2^-24 to 2^14). Bits do not depend on tile
  height, chunk or batch mates. 48-row tiles were no faster, 16 and
  64-wide k steps slower. Moonlight, M5 Max: routed experts 7.09 -> 3.80
  ms per layer, 512-token prefill 1573 -> 2157 tok/s; whole-model chunk
  vs stepwise error unchanged (1.2e-4), same text. Its library takes
  0.2-0.35 s to compile (once per process): `Model.prepareKernels` starts
  it in the background before the weights are locked (one lock per
  library: other kernels do not wait).
  TensorOps linears (2026-12-27; rewritten 2026-12-29, see "Kernels
  reviewed for M5 Max"; `core/linear_tensor.metal`,
  `numerics.linearKernels` `.tensor`, M5 Max only; number format, scaling
  and staging shared with the experts in `include/tensor.h`): every
  general linear (shared experts, dense MLP, attention, DeltaNet and
  Mamba2 projections) of BF16 or int4 weights; F32 weights and the
  batched MLA products keep `linear_mm`. BF16 weights are read by the
  accelerators straight from the weight buffer as bfloat (exact, no
  scaling): 19 TFLOPS alone against 14 staged and linear_mm64's 11; edge
  tiles and a partial last k step are staged (same bits). Int4 is staged
  as half. Tiles 32 x 128, one 16 x 32 product per simdgroup. A call
  costs 60-100 us however small (2048 inputs), so it runs from
  `numerics.tensorLinearMinRows` (128) rows and `tensorLinearMinOutputs`
  (512) outputs. Rows of several sessions share a dispatch, so
  `Ops.linearClass(rows:)` (per-row / matrix / TensorOps) is chosen by
  each session's tokens and `Batch.runs` splits steps by it
  (`TensorLinearTests.batchedChunksKeepSoloBits`). 512-token prefill, M5
  Max: Moonlight 2160 -> 2380 tok/s (shared experts 1.66 -> 1.20 ms per
  layer, dense MLP 6.6 -> 4.7), Qwen3.5-0.8B 7915 -> 10400; same text,
  errors against transformers unchanged.
  MLA prefill over all keys at once (2026-12-27,
  `mla/attention_whole.metal`, `Engine/MLAWhole.swift`,
  `numerics.attentionWholeFrom`: tokens of one sequence; M5 Max 16, M1 Pro
  0 = never, not measured there): scores [rows, keys] into the split
  kernels' partials buffer, one softmax per row, one output product, instead
  of a partial output per 64-key block (over 1 GB per 512-token chunk at
  context 4096). Not TensorOps: queries and cache are both float32, so
  float32 accuracy takes three 16-bit products, ~13 TFLOPS against ~12 for
  simdgroup matrices reading both operands from device memory. One
  simdgroup per 32 x 32 tile (16-row and 16-column tiles slower, 64 no
  better); ~11 TFLOPS. A row's bits do not depend on pass, chunk or
  neighbours; any head count from 2. Attention block, 512 tokens, ms per
  layer at context 0 / 4096: 2.5 / 21.4 -> 1.7 / ~9 (4096 estimated from
  the stages). Moonlight: 512-token
  prefill 2385 -> 2660 tok/s, a 9,230-token prompt + 64 tokens 14.5 -> 8.2
  s, same text. `WholeAttentionTests`: 14 of 14 mutations caught.
  Formats of the matrix units (2026-12-28, M5 Max, standalone benchmark:
  matmul2d, both operands read from device memory, 512 x 2048 x 2048, one
  simdgroup per 16 x 32 to 64 x 64 tile, the best tile; TFLOPS):
  int8 x int8 or uint8 x uint8 -> int32 97, int8 x int2 95, int8 x int4
  90, uint8 x uint4 77 (all exact); half or bfloat (or int8 / uint8
  activations) x half / bfloat / int8 / int4 / int2 / fp8 / fp4 -> float
  50-51 whatever the weight format, so smaller weights save memory traffic,
  not arithmetic; fp4 x fp4 41; float32 on either side 12. Results into
  half are no faster (error ~1e-3 to 2e-4), into bfloat 2e-3 to 1e-2: always
  accumulate in float. Packed formats are only ever the right operand
  (except fp4 / fp8 with themselves). Built-in block scales
  (`tensor_blockwise`, one power of two per 32 values) work for half x
  fp4 / int4 / e4m3 and bfloat x int4, at 43-45; int8 activations with them
  do not compile, and half x int8 with them HANGS THE GPU until the process
  is killed: do not use.
  On expert shapes (hi + lo activations split once into device memory,
  weights read directly by the accelerators, group scales applied by hand
  after each 32-wide k step; error 2e-7, today's staged tiles 5e-7), one
  gate product for all experts, ms staged -> direct: gpt-oss fp4 (64 rows
  per expert) 2.37 -> 1.64, Moonlight int4 (48) 1.33 -> 1.11, Qwen4 (16)
  0.86 -> 1.01 (splitting costs 0.33 there; gate and up could share it).
  32 x 32 tiles for many rows, 16 x 32 for few. Built-in scales are slower
  than staging there (gpt-oss 2.60). Activations as int8 digits with int4
  weights: two digits 1.37 (gpt-oss's shape) but error 1e-3, three digits
  1.83 at 3.4e-6: no gain over halves at equal accuracy. Int4 weights are
  stored q + 8 and int4b wants q: the benchmark used a converted copy.
  BF16 linears with activations split once: Moonlight's shared experts 0.32
  -> 0.27 ms, dense MLP 1.20 -> 1.00, Qwen3.5-0.8B's MLP 0.30 -> 0.18, same
  error. In the engine: fp4 experts only (next entry).
  FP4 experts read in place (2026-12-28, `moe/experts_direct.metal`; replaces
  the staged `.tensor` fp4 kernels): `moe_split_rows` writes each slot's row
  once as hi / lo halves, by expert (x into y's buffer, h in place), then one
  simdgroup per 32 x 32 tile multiplies them with the stored words
  (`metal_fp4_e2m1_format`), one scale group (32) per k step, scales applied to
  the float products. Error 3e-7 (staged 1e-6). gate and up in loops of their
  own (together 6% slower); 64 outputs per simdgroup much slower. gpt-oss-20b,
  M5 Max, prompt chunk ms at 128 / 256 / 512 / 1024 / 2048 tokens: 88 / 135 /
  234 / 452 / 913 -> 88 / 130 / 218 / 411 / 834. Less than the products alone
  had promised: the staged gate / up kernel already shares its activations. It
  runs near the arithmetic limit (all operands cached: 10% faster).
  Int4 likewise, without the q + 8 correction it would need (standalone,
  Moonlight's shape, ms for all products): 16 rows per expert 1.71 -> 1.94, 48
  3.64 -> 3.63, 192 12.2 -> 11.1: not done.
  Metal 4.1 (2026-12-28): against 4.0 the same bits (every end-to-end fixture
  and kernel setting) and speed (Qwen4, Moonlight, gpt-oss). `this` is a
  generic pointer there: write member functions as `void f(...) thread`.
  Reviewed for further use: its `unpack` of 4-bit words instead of
  `int4_value` / `fp4_value2` is no faster (Qwen4 prompt 317 -> 319 ms);
  matmul2d also reads fp8 (e4m3) weights in place, for Mistral Small 4's; not
  tried: int4 linears read in place. Float atomics would make sums depend on
  order.
  General attention likewise (2026-12-27, `attention/whole.metal`,
  `Engine/AttentionWhole.swift`, same setting; tile products shared with
  MLA's in `include/whole.h`): instead of `qsa_attention_mm`, every option
  kept (window, sinks, key selection, BF16 cache). A tile is 32 tokens of
  one query head; S is [heads, tokens, keys] from the window's start
  rounded down to 128 keys, so the softmax's lanes, and its bits, do not
  move. Passes come from `Ops.wholePasses` (nearly equal sizes, never too
  small for a tile; MLA's too: equal ceil-sized ones could leave a last
  pass of one token). Kernel alone, 512 tokens at context 4096, ms:
  Qwen3-1.7B shape 18.7 -> 3.1, Qwen3-30B 11.8 -> 6.3, Qwen4 11.8 -> 4.8,
  gpt-oss 12.3 -> 9.9 (window layers 1.27 -> 0.29), Gemma window layers
  0.98 -> 0.16; at 16 tokens equal or faster. Real model on M5 Max:
  Qwen3.5-0.8B (6 of 24 layers attend) 512-token prefill 10,400 -> 11,000
  tok/s, a 10,154-token prompt + 64 tokens 2.8 -> 1.6 s, same text, errors
  against transformers unchanged; Gemma 3 1B (sliding windows; its slow
  test passes, the 776-token prompt included) 7,880 -> 8,720 tok/s, a
  10,459-token prompt + 64 tokens 2.55 -> 1.7 s, same text; gpt-oss-20b
  (sinks and windows; slow test passes, with the TensorOps experts on its
  MXFP4 weights too) 2135 -> 2195 tok/s, a 9,424-token prompt + 64 tokens
  8.3 -> 7.8 s, same text (experts are 74% of its prefill).
  Qwen4-35B-A3B int4 (all slow tests pass, 23.3 GB locked): prefill
  attention 3.08 -> 2.54 ms per layer, 1650 -> 1690 tok/s, a 4,339-token
  prompt + 64 tokens 4.2 -> 3.65 s, same text; decode 58 tok/s without
  drafts. `Qwen4ModelTests.selectedKeysMatchReferenceAttention`: past the
  indexer's budget (4,339 tokens) the first 4 layers match the reference
  attention to 1.9e-6. Whole-model logits cannot be compared on that
  prompt: any kernel change, or another chunk size, moves them by 0.5-0.9
  (from 1000 tokens on; ~10x per 4 layers, selection on or off).
  `WholeIndexedAttentionTests`: 16 of 18
  mutations caught (2 equivalent: the sink left out of the maximum, the
  column clamp, which only prevents reads past the edge).
  Fixed 2026-12-29: with a sliding window, a pass of 1 to 7 tokens past a
  multiple of 32 could get up to 7 rows wrong, differently from run to run: its
  last tile moves back over rows of the tile before, both store them, and it
  left out those rows' first keys (`lastTileMovedBack`; heads of 256 show it
  most). A test that fails once is worth its cause.
  Long prompts (2026-12-29, measured on this project's code, Qwen4
  int4-linears, M5 Max, 512-token chunks): reading 4k / 8k / 16k / 32k tokens
  took 4.0 / 7.4 / 17.4 / 58 s, attention 83% of a chunk at 32k; now 4.0 / 7.0 /
  14.8 / 36.9 s, same bits. (1) `qsa_select` compared every indexer group with
  the others (68 ms per layer and chunk at 32k); `qsa_select_fast` finds the
  cut-off score 4 bits at a time (0.3 ms; one token 0.43 -> 0.03;
  `IndexerSelectTests`). (2) The whole-key scores were held in 64 MB, 27 tokens
  at 32k, less than a tile: `performance.attentionScoreTokens` (M5 Max 64, as
  fast as 128; at most 256 MB) and passes of whole tiles: 71 -> 44 ms per layer
  at 32k; gpt-oss, 32k tokens 63.6 -> 54.0 s. Left there: attention 44 ms, scores
  5.6. (3) `attention/whole_picked` (`performance.attentionPickedFrom`, M5
  Max 6144 positions, others 0 = never; later on 2026-12-29; same bits): products
  over only the pieces of 8 keys that some token of a 32-token tile picked, S
  in its old layout so that the softmax's lanes do not move. Pieces needed
  (code and prose alike): 90% at 4k, 80 at 8k, 61-65 at 16k, 42-45 at 32k.
  Attention per layer and chunk, ms: 8.3 -> 7.6 at 8k, 19.2 -> 12.2 at 16k, 44.1
  -> 21.7 at 32k; break-even at 4k. Reading 32k tokens in 512-token chunks 39.0
  -> 33.5 s (that day's numbers); served, a 28,206-token prompt's first token
  30.3 -> 26.7 s, same text. Two traps: a simdgroup_store whose column came from
  a thread array made the scores 3 times slower (read the list again instead),
  and building a tile's list in one simdgroup took 13 ms (bits in parallel,
  then the list: 0.1). `pickedPiecesKeepTheBits` (NaN in all that is left out):
  9 of 9 mutations caught.
  Lean / drafting session at context 32768: 2.2 / 2.5 GB.
  `metalchicken info` prints the device, its resolved tuning and the numerics
  fingerprint. `metalchicken tune <model-dir> [--dry-run] [--output FILE]`
  (`Tuner`) sweeps the performance settings with the model's shapes (expert
  tiles, attention shapes over contexts 32-8000, tokens per group, fused
  decode; ~25 s on Moonlight) and writes only the `performance` section to
  the machine's file; a value changes only if > 2% faster. On M1 Pro it
  keeps the built-ins except tokens per group (1 is ~3% faster for
  Moonlight prefill attention; not applied). Tuning on other Macs: later,
  on that hardware. `MetalContext.numericsFingerprint` = SHA-256 of the
  numerics settings, engine kernel sources, GPU architecture and OS
  version: nodes must match before sharing a replicated router (no
  handshake yet: it belongs with the RDMA transport).
- Architecture description (`Config/Architecture.swift`; restructured
  2026-12-25, decision: general switches + per-family adapters, aiming at
  every common LLM family): layers are (mixers, FFN) with `MixerSpec`
  .mla / .attention(AttentionSpec) / .gatedDeltaNet / .mamba2 (a layer:
  `mixers` [MixerBranch: mixer, input / output scale], summed, and `ffn`
  FFNSpec?, 2026-12-26: zero mixers is an FFN-only layer, no FFN a
  mixer-only one; `LayerSpec.mixer` is the one mixer of a classic
  layer; the MLA path and hyper-connections take classic layers only); `AttentionSpec`
  carries the options families pick from (output gate, q/k norm, q/k/v
  and output biases, sliding window, logit softcap, sinks, its own rope
  or none, indexer); the model has `norm` (`NormSpec`: rms / layer, eps,
  weight offset (1 + w), placement pre / sandwich / post), activation
  (silu, gelu_pytorch_tanh, gelu), gated FFN, FFN biases, embedding
  scale, final logit softcap, `names` (`WeightNames`: decoder roots tried
  in order, block names), `residual` (.single or .hyper), `ngram`, `mtp`.
  A recipe (below; Swift family adapters until 2026-12-27) maps
  config.json onto it and describes what it sees rather than refusing it;
  malformed configs still throw. `ModelArchitecture.unsupportedFeatures`
  (`Engine/Support.swift`) names the switches the engine cannot run yet:
  `Model` refuses with that list, the catalog shows it ("not supported
  yet: ...") and `metalchicken inspect` prints it; a switch leaves the list
  only once checked against transformers. The norm offset and the names
  now drive the engine (the (1 + w) norms were hard-coded `offset: 1`).
  Restructure bit-identical on every model and kernel setting (logit
  snapshots, Moonlight and Qwen4 included).
  JSON form (2026-12-26, `Config/ArchitectureJSON.swift`, format 1;
  decision: models are to be described by JSON recipes (one per
  architecture, values read from config.json) plus a short file per model
  instance (repo, revision, recipe, overrides, what it was checked
  against), replacing the Swift adapters once every model gives an equal
  description): `ModelArchitecture.fromJSON` / `jsonData()`, strict (an
  unknown key in any object is an error), defaults documented beside each
  key and left out when writing; enums with payloads are one-key
  objects; weight names written as differences from
  `WeightNames.standard`; a layer with one unscaled mixer is {"mixer",
  "ffn"}. `metalchicken inspect DIR --json`. `ArchitectureJSONTests`: every
  architecture here (fixtures, config fixtures, Models/, the hub cache:
  86) round-trips equal and byte-stable.
  Recipes (2026-12-27, `Config/Recipe.swift`, `RecipeEval.swift`,
  `RecipeValue.swift`; `Recipes/*.json`, bundled resources): every model
  type is read by a recipe now; the Swift adapters (`Config/Families/`)
  are gone. A recipe is the architecture JSON with expressions in it (the
  operations are listed at the top of RecipeEval.swift): `{"$op": arg,
  ...named}`, `"$name"` a let value (lazy, once; a recipe that extends
  another replaces a let and every use sees it), `"@key.path"` a raw
  config value, `{"$config": keys, "type", "default", "required"}`
  (required fails only when the value is absent and the default is
  absent or null, so an abstract piece can leave a default to a let),
  arithmetic, comparisons, `$if` / `$switch` (cases inline or a let's
  object; only the chosen case is evaluated), `$map` / `$range` /
  `$chars` / `$repeat`, `$require` / `$unsupported` / `$bad` /
  `$missing` (ConfigErrors, as the adapters threw), and helpers for
  transformers' conventions: `$rope` (rope_parameters / rope_scaling:
  default, linear, YaRN, llama3, longrope; Phi-3's reading),
  `$quantization`, `$yarnMscale`. Files: recipe (format 1), description,
  extends (a name or a list, merged in order: lets and checks replaced
  by name, a null check removed; architecture objects merged deeply,
  other values replaced), family (inherited), modelTypes (not
  inherited), let, checks (evaluated in name order), architecture.
  Unknown keys and malformed JSON are RecipeErrors naming the file.
  Abstract pieces: common (vocab, positions, tie, activation, tokens,
  quantization), decoder (GQA layers: heads, rope, biases, q/k norms,
  windows, norms, FFN list), layer-types (sliding layers from
  layer_types or a pattern), moe-common, qwen-moe, mamba2 (the mixer from
  mamba_* keys), mamba-layers (hybrid layer lists), qwen-hybrid (Qwen4
  and Qwen3.5: DeltaNet / gated attention layers from layer_types or
  full_attention_interval, (1 + w) norms, `model.language_model.` roots,
  one FFN per layer). 29 model types in 28 files, plus the 8 pieces. `RecipeBook(directories:)` (unique names and model types),
  `RecipeBook.bundled`; `ModelArchitecture.parse(json:recipes:)` /
  `load(directory:recipes:)` (default the bundled book);
  `supportedFamilies` lists the book's families. `RecipeTests`: the 83
  folders of `Fixtures/architectures` (config.json, generation_config.json,
  and the description the adapters gave, written before they were
  removed; fixtures, config fixtures, Models/ and hub-cache models) are
  read to exactly that description, every model type covered; evaluator,
  merge, refusal and recipe-mistake cases on inline recipes. Mutations:
  6 of 8 caught (2 survivors change defaults no recorded config leaves
  unset, which the adapters did not test either). A model architecturally
  like one here needs a recipe file (often a few lets over `decoder`),
  not Swift.
  Instances (2026-12-27, `Config/Instance.swift`, `Instances/*.json`,
  bundled): one file per published model: instance (format 1), repo,
  revision (40-hex commit), recipe (by name, required: the explicit
  binding; a model_type no recipe claims can run through a named one;
  InstanceTests check each bundled instance names the recipe that claims
  its model_type), description, license, gated, formats (2026-12-27,
  replacing the free-text fetch: what `metalchicken get` and the app make,
  {"bf16" | "f32": {}, "int4": {linears, head}, "mxfp4": {}} as
  `ConversionOptions`, plus further int4 conversions "int4-VARIANT"
  (lower case, digits, "-"; no two int4 formats with the same options:
  a copy's metalchicken.json says int4 and its scope, and
  `formatName(recorded:int4:)` names it by the format whose options give
  that scope; folder <instance>/<format>); each verified format must be one, and only
  verified ones are offered, `offeredFormats`), chatTemplate (a bundled
  one for sources without: Qwen4), config (values merged over config.json's (text) config before the
  recipe reads it: what transformers' config class resolves that the
  file leaves out), overrides ({let, checks, architecture}, applied as
  a recipe extending the instance's), verified ([{format, against, date, test, logits
  {short / long / cross: max abs error}, greedyTokens, tokenizer,
  notes}]); unknown keys are InstanceErrors. A folder is matched by its
  source (`ModelSource.of`: the hub cache's models--ORG--NAME/snapshots/
  REV, or metalchicken.json for converted models), repo ignoring case,
  revision exactly (another revision: no instance, read by model_type).
  `load(directory:recipes:instances:)` reads through the instance;
  `parse(json:recipes:instance:)`. 24 bundled instances, one per model
  checked against transformers here (none needs overrides). User folders:
  ~/Library/Application Support/MetalChicken/Recipes and /Instances
  ($METALCHICKEN_RECIPES / $METALCHICKEN_INSTANCES), added to the
  library's (`RecipeBook.standard()`, `InstanceBook.standard()`, the
  defaults, read at each load; a name or model_type defined twice is an
  error). The catalog lists instances and their copies (see Catalog/);
  `inspect` names the instance.
  `InstanceTests` (overrides, named recipes, sources, refusals, user
  recipes, local models read the same through their instances; 6
  mutations caught).
  Importing (2026-12-27, `metalchicken import`, called `metalchicken draft` until 2027-01-01; `Import/`; decision: a recipe
  and an instance drafted from transformers' own classes, checked
  numerically, rather than read from its modelling code).
  One command since 2026-12-28 (Tim's decision: a single tool others can use;
  Python only where transformers itself is needed, set up and run by the
  tool): `metalchicken import ORG/NAME[@REV] | MODEL_DIR | PROBE_DIR [--no-check]
  [--output DIR] [--hide RECIPES]` (`ImportCommand`), 1 to 7 s a model:
  (1) `WeightImport`: config.json and the weight files' headers (ranged
  requests, no weights downloaded) written as sparse files of the full size,
  so that `Model` itself loads them: a recipe fits when every tensor it wants
  is there at its shape and no decoder tensor is left over (`WeightFit`,
  `WeightStore.startRecording`); the recipe that claims the type, else every
  other, else with up to 4 switches changed. F16 headers read as BF16;
  weight_shape values are filled in from weight_packed. Not compared: what
  `metalchicken convert` rewrites first (mxfp4, fp8, fused experts).
  (2) `ReferencePython`: a Python of our own in ~/Library/Application
  Support/MetalChicken/Python ($METALCHICKEN_PYTHON; ~20 s the first time, ~1
  GB): uv (fixed release, SHA-256), Reference/requirements.lock (every
  package by hash; made with `MACOSX_DEPLOYMENT_TARGET=14.0 uv pip compile
  --generate-hashes`), offline and without the user's environment when it runs;
  a model type the locked transformers does not know is tried with the newest
  release (env-newest). The search below must agree, and the result must fit
  the weights too. Unknown to transformers, or --no-check: the draft of (1)
  is written, marked UNVERIFIED, with the unread config keys and the other
  recipes that fit.
  Wrapped causal models (`language_model.model.` + `language_model.lm_head`:
  Kimi K2.6, Mistral Small 4) are a standard root; `WeightNames.head(root:)`
  names the head. The probe has 24 tokens, so it cannot see what starts at a
  later position: rope settings our parser does not know are listed as unread
  keys, and Mistral 4's `llama_4_scaling_beta` (queries times 1 + beta ln(1 +
  floor(pos / 8192))) ends the context at original_max_position_embeddings
  (common.json) until the engine has it. Expert blocks that differ between
  layers are refused (the first layer's ran for all, silently).
  Why not without Python (measured on Qwen3.5-0.8B, Gemma 3 1B, gpt-oss-20b,
  one mistake at a time, 3000 tokens of text): how well the real weights
  predict text catches gross mistakes, not small numbers or single layers,
  and on gpt-oss wrong settings did better (top-k not normalized -1.4 nats,
  swiglu alpha 1 -1.0, no YaRN -0.6).
  Checked so on Qwen3.5 and SmolLM3 (recipes hidden), Granite 4 Tiny, Muse
  Glimmer, gpt-oss, DeepSeek-V2-Lite, Gemma 3, Nemotron 3 Nano, Qwen4 and
  TinyLlama; Mistral Small 4 (DeepSeek-V2's recipe with renormalized top-k;
  its fp8 weights cannot be converted yet). Kimi K2.6's real weight list fits
  deepseek_v3 (--no-check). Not: NemoChonk / Mistral 5 Nano (params.json only, no transformers class).
  `Reference/import_probe.py MODEL_DIR OUT` (no remote code; quantization
  left out; refuses a "tiny" model over 50 M parameters, a size its
  shrink_rules do not know) builds
  a tiny random model of the checkpoint's class (sizes shrunk, 4-8
  layers covering every per-layer list's values, a seed whose logits
  are stable under 1e-7 weight noise) and writes OUT/tiny, the logits
  of each layer prefix (probe.safetensors) and probe.json: raw and
  resolved config, the class's defaults, recipe expressions for the
  per-layer lists the class derives (periodic rules over int keys,
  checked at several layer counts), the scalar keys that change the
  tiny logits when changed alone, repo and revision (no paths). Fused
  experts (gpt-oss) are then split as `metalchicken convert --floats` does.
  The search (`Importer`): every
  recipe (and piece, with lets its leaves give) runs the tiny model;
  from each, a search over the engine's switches (`ImportSwitch`: global
  and per-layer switches, every rope's interleaving, scalars from unread
  numeric keys by identity / reciprocal / sqrt / 1/sqrt) layer prefix by
  prefix: a passing change (uniform before model-wide before one layer),
  then a scalar coordinate descent (fields one at a time, then pairs:
  global norms make ratios, not values, matter), then pairs of the best
  changes, then the change most lowering the RMS error; differences not
  needed are pruned; the base with every prefix agreeing in the fewest
  changes wins. Changes are consolidated (uniform, pattern by a config
  list, scalar from a key) and emitted (`ImportEmit.swift`): a recipe
  extending the base (each change as the let whose override gives it,
  found by trial, else an architecture value; patterns as a `$map` over
  the config list with the derivation as default; checks pinning keys it
  does not read that change the logits, and per-layer lists to the
  probed entries) and an instance naming it (`config` with resolved
  values, or literal layers, only when the recipe alone does not give
  the expected description). Checked: the recipe on the tiny model,
  and on the real raw config against the base plus the changes; the
  instance must give it. Probes `Fixtures/probes/{qwen3_5, smollm3,
  granite}` (from Qwen3.5-0.8B, SmolLM3-3B, granite-4.1-3b):
  `ImportTests` rediscover Qwen3.5's SiLU DeltaNet gate with its recipes
  hidden (drafted recipe = bundled on the real config), SmolLM3 (llama,
  rope off where no_rope_layers is 0) and Granite dense (llama with
  four multipliers), each drafted recipe equal to the bundled one on
  the real config, and every probe's bundled recipe needs no change;
  defaults: for each key the recipe reads that config.json sets, the
  recipe must read the config without it as with the class's default,
  else a `...Default` let is overridden by trial (those lets first; an
  object default such as rope_parameters offers its scalar fields:
  Qwen3.5's partialDefault; SmolLM3's tie, context and KV heads) or it is
  reported; a bundled base used unchanged is checked too (reported, not
  fixed: `bundledRecipesMatchTheProbes` fails on any difference); 12 of
  13 mutations caught (the survivor equivalent: base order only). A draft is not a check: the real weights still go
  against transformers (dense_reference.py) before an instance's
  verified entry.
  Llama-shaped dense family (2026-12-25, `Recipes/llama.json` and its siblings:
  llama, mistral, qwen2, qwen3; covers Llama 2 / 3.x, SmolLM, Mistral,
  Qwen2 / 2.5, Qwen3) runs on the general path: one residual stream
  (pre-norms, the pending block output added by the next norm as in the
  MLA step; `layer.attnNorm` / `ffnNorm`, `finalNorm`), dense SwiGLU FFNs,
  attention without gate or q/k norm, q / k / v / o biases (`add_bias`
  kernel after the product), llama3 rope frequency smoothing
  (`Llama3RopeSpec`), NFC normalizer in `BPETokenizer` (Qwen2 / 3).
  Switches as transformers' modeling files set them (llama:
  attention_bias on q/k/v/o, mlp_bias; mistral: no biases, sliding_window
  on every layer; qwen2: q/k/v biases always; qwen2 / 3 sliding layers by
  layer_types or use_sliding_window + max_window_layers; qwen3: q/k norms).
  (FFN biases, YaRN and fused names came later; see the small members
  below.) Sliding windows (2026-12-26): every
  indexed-attention kernel (reference, split, matrix, multi-sequence)
  takes `window` (0: none) and sees positions pos - window < j <= pos (as
  transformers' mask); split / matrix blocks wholly before the window
  return unwritten and the merge starts at the window's first block (no
  window: same bits, all snapshots unchanged); the KV cache stays full
  length. Per-layer windows share the attention scratch. Qwen2 / 3 drop
  sliding_window unless use_sliding_window (as their config classes,
  layer_types or not). Window plus indexer refused (untested). Fixtures
  `synthetic-mistral` (window 5, 80 greedy tokens past a key block),
  `synthetic-qwen2-window` (window 4 on layers 1-2); a double-precision
  oracle checks each kernel with windows of 5, 64 and 70 over 200
  positions. TinyLlama-1.1B-Chat (revision fe8a4ea1, hub cache): logits
  3.5e-5 from transformers, greedy tokens equal (DenseModelTests). Not
  checked on a real windowed checkpoint yet. Fixtures
  `synthetic-llama` (llama3 rope, untied), `synthetic-qwen2` (biases,
  tied), `synthetic-qwen3` (q/k norms, head_dim 32 != hidden / heads,
  attention_bias) from transformers' own classes are in the end-to-end
  model list (`ReferenceHarnessTests.denseModels`): logits ~3e-6.
  Real model: Qwen/Qwen3-1.7B (revision 70d244cc, BF16, from the Hugging
  Face cache, `hf download ... --exclude "*.py"`); reference by
  `tools/reference/dense_reference.py MODEL_DIR Models/qwen3-1.7b/reference`
  (transformers float32, 10 s); `DenseModelTests` (opt-in) check
  last-token logits (max abs err 7.8e-5), 16 greedy tokens and tokenizer
  cases. Decode 38.9 tok/s on M1 Pro (unoptimised: no dense-specific
  fusion); `metalchicken serve` chats with its own template and reasoning
  split. Qwen4 and MLA models bit-identical through the change.
- Llama-family MoE members (2026-12-26, `Recipes/mixtral.json`,
  qwen2_moe, qwen3_moe): mixtral (Mistral attention, every layer MoE, softmax
  top-k renormalized, `WeightNames.mixtral`: block_sparse_moe, experts
  w1 / w3 / w2), qwen3_moe (Qwen3 attention; MoE every
  decoder_sparse_step except mlp_only_layers; norm_topk_prob, default
  false as the config class), qwen2_moe (Qwen2 attention, plus the gated
  shared expert). Expert count under num_experts or num_local_experts
  (transformers 5 writes the latter). Single-stream MoE needed no engine
  change; `WeightNames.moe` / `expertGate/Up/Down` name the blocks. The
  shared-expert check now also finds int4 (`weight_packed`) shared
  experts. quantize_int4.py takes Mixtral's expert names. Fixtures
  `synthetic-mixtral`, `synthetic-qwen3-moe`, `synthetic-qwen2-moe` and
  int4 `synthetic-mixtral-int4`, `synthetic-qwen2-moe-int4` (--linears
  --head) in the end-to-end list; widths chosen so greedy margins are >
  0.01 (a near-tie at 3e-5 appeared at one width). Real model:
  Qwen/Qwen3-30B-A3B (revision ad44e777, Apache-2.0; 48 layers, 128
  experts top-8), `fetch_models.sh qwen3-30b` (61 GB downloaded shard by
  shard, int4 routed experts, 19.4 GB in Models/qwen3-30b-a3b/int4;
  the Qwen4 loop is now `convert_by_shard`); reference `dense_reference.py
  --layerwise Models/qwen3-30b-a3b/int4 Models/qwen3-30b-a3b/reference
  --long` (transformers on the meta device, one layer loaded at a time,
  per-expert weights stacked into its fused layout, int4 decoded exactly;
  27 min, 23.8 GB peak; equal to the whole-model path on every MoE
  fixture, float and int4). `DenseModelTests.qwen3MoEMatchesReference`:
  logits 5.5e-5 (7-token prompt) and 3.4e-5 (799 tokens), 16 greedy
  tokens and tokenizer cases equal. M1 Pro, 18.8 GB locked: decode 28
  tok/s (step 30.3 ms GPU: attention 16.6, MoE 8.6, head 3.4; the
  attention projections are the general path's, unoptimised), 512-token
  prefill 295 tok/s (MoE 60%).
- Gemma 3 text (2026-12-26, `Recipes/gemma3_text.json`, model type
  gemma3_text): sandwich placement (`WeightNames.gemma`: input /
  post_attention / pre_feedforward / post_feedforward norms; the block
  output is normed in place before it joins the residual), (1 + w)
  RMSNorms on one stream (`RMSNormParams.offset`, 0 elsewhere: a weight
  of exactly w, so all snapshots unchanged), embeddings times sqrt(hidden)
  (`scale_floats`), gated GELU-tanh (`glu_act` in common.h: `swiglu`
  and `linear_swiglu_fast` take the activation; dense only, refused in
  experts), softmax scale query_pre_attn_scalar^-0.5, per-layer rope
  (`RopeSpec.Kind.linear` for the full layers' scaling; local layers
  theta rope_local_base_freq; `Model.rope(layer:spec:)` gives each
  layer's table), layer types from layer_types or every
  sliding_window_pattern-th layer full (transformers 5's rope_parameters
  per layer type read too). Refused: softcaps, bidirectional attention.
  Tokenizer: transformers' GemmaTokenizer rebuilds the pipeline (spaces
  -> "▁", no prefix, decoder Replace / ByteFallback / Fuse), picked by
  tokenizer_class or the model type in config.json. Fixture
  `synthetic-gemma3` (sliding window 4, linear rope 2 on the full layer,
  head_dim 32 != hidden / heads, scalar 24, untied: a random tied model
  repeated one token) in the end-to-end list; `ModelTests` now also
  check the unfused and reference kernel settings against transformers.
  Real model: unsloth/gemma-3-1b-it (ungated copy, revision 5b11413a,
  Gemma terms of use; hub cache); reference `dense_reference.py MODEL_DIR
  Models/gemma-3-1b-it/reference --bos --long` (BOS-led prompts, and a
  776-token prompt past the 512-token window); `DenseModelTests` check
  both prompts' last-token logits, 16 greedy tokens and tokenizer cases.
  Exact strings (found on Gemma, they apply everywhere): Foundation's
  JSONSerialization drops a string's leading U+FEFF (Gemma has
  "\u{FEFF}" tokens), and Swift's String equality is canonical
  equivalence (Gemma's vocab has 434 canonically equal pairs; a merge
  "Cafe" + U+0301 found the precomposed "Café"). `ExactString`
  (Common/) compares scalars; tokenizer vocabularies, the word cache and
  added-token lookups use it. Tokenizer and chat-template files parse
  with `JSONObject.parseDictionaries` (our parser, strings decoded by
  us; an object whose keys collide canonically comes back as a
  JSONObject so nothing is lost); JSONObject keys compare exactly.
- gpt-oss (2026-12-26, `Recipes/gpt_oss.json`, model type
  gpt_oss) on the general path, one stream: attention sinks (a learned
  logit per head in each softmax, value zero: `AttentionSpec.sinks`,
  `<attn>.sinks` read as F32 into `AttentionWeights.sinks`; the reference
  kernel starts its online softmax at (sink, 1), the split / matrix
  merge adds the sink to M and exp(sink - M) to the denominator after
  the blocks; multi-sequence merge likewise; without sinks the same
  code runs: all snapshots unchanged), YaRN rope outside MLA (the q / k
  rope's cos / sin times the attention factor, as transformers; still
  refused with hyper-connections), q / k / v / o biases, alternating
  window-128 / full layers. MoE: `RouterSpec.logitBias` (`<router>.bias`
  added after the router projection; transformers' top-k then softmax
  of the selected equals our softmax renormalized), `WeightNames.router`
  ("router"), `MoESpec.expertBias` (per-expert gate / up / down biases,
  copied to one F32 buffer per layer; three more addresses per expert in
  the table, `ExpertPtrs` in include/moe.h, null when absent) and
  `expertActivation` `.clampedSwiGLU(alpha, limit)` (`ExpertParams.act`;
  `expert_glu` / `expert_down` in moe.h used by every expert kernel:
  reference, fast, default and thin tiles; the SiLU expression is
  unchanged, so other models keep their bits). Experts in MXFP4
  (`ExpertFormat.fp4`, `WeightQuantization.int4Grouped(fp4: true)` from a
  config group of format "mxfp4-bf16-pack-quantized", ours): OpenAI's
  e2m1 codes keep their bytes (the same nibble order as our int4 words),
  scales become BF16 2^(e - 127) (exact); `fp4_value2` (load8.h) builds
  twice the value from bits (magnitudes are the nibbles of 0xC8643210)
  and the fetch halves the scale, so every product is exact; the
  reference `LoadFP4` reads a table. Kernels `*_fp4` for reference, fast,
  default and thin tiles (no half staging); linears refuse fp4. The
  converter (quantize_int4.py, gpt_oss) splits transformers' fused
  transposed float experts (gate_up_proj [E, H, 2I], gate / up columns
  interleaved; down_proj [E, I, H]; biases) per expert into int4, and
  rewrites MXFP4 `_blocks` [E, out, in/32, 16] / `_scales` (rows
  interleaved likewise) without requantising (--linears / --head refused
  there). Fixtures `synthetic-gpt-oss` (int4 experts) and
  `synthetic-gpt-oss-mxfp4` (an OpenAI-layout MXFP4 checkpoint quantised
  by make_fixtures, converted; reference decoded by transformers'
  convert_moe_packed_tensors) in the end-to-end list: sinks random N(0, 1),
  swiglu_limit 1 so the clamps act, YaRN factor 32. MoE kernel tests
  (`GPUOpsTests.moeModels`) now run on every MoE fixture of the general
  path too, the batched one with default and thin tiles (equal bits).
  Found there: splitting an int4 shared expert across ranks at a
  non-group boundary hit a precondition; MoEWeights now refuses it.
  Real model: openai/gpt-oss-20b (revision 6cee5e81, Apache-2.0; 24
  layers, 64 heads / 8 KV x 64, 32 experts top-4 MXFP4, vocab 201088;
  hub cache, safetensors shards only, SHA-256 checked), converted by
  `quantize_int4.py SRC Models/gpt-oss-20b/mxfp4 --source ...` (10 s,
  14.4 GB: BF16 scales); its decoded experts equal transformers'
  convert_moe_packed_tensors on the source (layers 0 and 23). Reference
  `dense_reference.py --layerwise Models/gpt-oss-20b/mxfp4
  Models/gpt-oss-20b/reference --long` (14 min, 22 GB peak; layer-wise
  rebuilds the fused interleaved experts and biases, equal to the
  whole-model path on both fixtures). `DenseModelTests.gptOssMatchesReference`:
  logits 5.4e-5 (short prompt), 6.2e-5 (776 tokens, past the 128
  window), 16 greedy tokens and tokenizer cases equal. The harmony chat
  template renders (our Jinja) and tokenizes as transformers on 10
  cases (system / developer, reasoning effort, thinking, tools with
  TypeScript-style namespaces, calls, results, builtin tools, identity).
  M1 Pro, 13.2 GB locked: decode step 32.2 ms GPU (attention 9.9, MoE
  15.3 at ~88 GB/s, head 6.5), 512-token prefill 301 tok/s (MoE 82%).
  Harmony in the server (2026-12-26, `Chat/ChatOutput.swift`):
  `ChatOutputFormat` .tagged (`<think>` markers, Qwen4 calls: the old
  behaviour), .recipients (Muse Glimmer, below) or .harmony (`HarmonyFormat`: the tokenizer has <|start|>
  <|end|> <|message|> <|channel|> <|call|> <|return|> and the template
  writes channels); `ChatOutputParser` gives each generated token its part
  (reasoning, content, tool, hidden markup) and parses the calls at the
  end, so `Completion` only sends parts. Harmony: the prompt ends with
  `<|start|>assistant`, so a response starts in a header; analysis
  bodies are reasoning, final and commentary preambles content,
  commentary with a recipient a call (`to=functions.NAME` before or after
  the channel; arguments must be a JSON object, else the call comes back
  as text, as without tools). Requests: assistant reasoning_content
  becomes `thinking`, a null content is dropped (the template tests
  `"<|channel|>…" in message.content` whenever the key is there; with
  None transformers fails too), call arguments parsed to objects (its
  `tojson`). Grammar (`ChatGrammar.harmony`): an optional analysis
  message, then a final message with the JSON or one call (commentary
  to=functions.NAME <|constrain|>json); <|call|> / <|return|> are stop
  tokens. Tests (`HarmonyTests`): parser cases on byte tokens, gpt-oss's
  own template and tokenizer (calls it writes parse back), and the server
  over `ScriptedBackend` (plays back a token script, checks constraints
  token by token): reasoning / content split, streaming order, calls
  (auto, required, named), JSON schema, history rendering. gpt-oss-20b
  served: answers with reasoning split, calls get_weather, answers from
  the result, forced calls and schema JSON valid, reasoning streamed
  first.
- Mamba2 and Granite 4.0-H (2026-12-26, `Engine/Mamba2.swift`,
  `Kernels/recurrent/mamba2.metal`, `Recipes/granitemoehybrid.json`, model
  type granitemoehybrid): `MixerSpec.mamba2(Mamba2Spec)` (heads x
  headDim, state, groups, conv kernel + bias, dt clamp) on the general
  path. in_proj read as three row views (z, x B C, dt); the existing
  causal conv (now with an optional bias, `ConvParams.bias`; others
  unchanged), `mamba2_gates` (dt = softplus(dt + dt_bias), decay =
  exp(-exp(A_log) dt)), `mamba2_scan` (reference: one thread per (state
  row, head), tokens in order; S = decay S + dt x B, y = S C + D x; the
  state after the first token to a mid slot for speculative rollback),
  `mamba2_gated_norm` (y * silu(z), then RMS over groups). State per
  layer in `DeltaNetState` (now shape-generic: [heads, headDim, state] +
  conv history), so slots, batching, prefix cache, pause / resume and
  rollback work unchanged. transformers clamps dt in prefill only, so a
  time_step_limit other than (0, inf) is refused. Granite: NoPE attention
  (`AttentionSpec.rope` nil now runs: no rotary step), softmax scale
  attention_multiplier, `ModelArchitecture.residualScale` (block output
  times residual_multiplier before the add) and `logitScale` (1 /
  logits_scaling, after the head), embeddings times embedding_multiplier,
  `WeightNames.gateUp` (fused [2I, H] gate / up as row views, gate
  first; Granite's shared_mlp input_linear / output_linear; also for
  Phi-3 later), layer types "mamba" / "attention" or transformers 5's
  "linear_attention" / "full_attention". Tokenizer: Split pre-tokenizer "Removed" +
  invert (matches only; Granite's) besides "Isolated". Config floats
  written as {"__float__": "Infinity"} by transformers are read.
  Fixture `synthetic-granite` (transformers' class; layers M M A M, 2
  Mamba groups, multipliers away from 1, Mamba chunk 8 so transformers'
  chunked scan spans chunks; untied: a tied random model repeated one
  token) in the end-to-end list; `Mamba2Tests`: each layer vs
  transformers' mixer output (2e-5), chunkings bit-identical (state and
  outputs), mid state = state after one token. Reference scripts set
  USE_HUB_KERNELS=NO (transformers' `kernels` integration is installed;
  nothing was ever fetched: forward replacement needs kernelize()).
  Real model ibm-granite/granite-4.0-h-1b (revision d18cca4c,
  Apache-2.0; hub cache, 2.9 GB; reference `dense_reference.py MODEL_DIR
  Models/granite-4.0-h-1b/reference --long`, 22 s): logits 6.5e-5 /
  1.4e-4 (long), greedy tokens and tokenizer cases equal
  (`DenseModelTests.graniteHybridMatchesReference`).
  Fast scan (`mamba2_scan_fast`, `numerics.mamba2Kernels`, default fast;
  `Ops.mamba2Scan`): one simdgroup per (state row, head), the row's
  state entries in registers (1, 2, 4 or 8 per lane, a template
  parameter as in the DeltaNet kernel), y by simd_sum; close to the
  reference, bit-identical for any chunking (`Mamba2ScanTests` on random
  inputs at Granite's shape, partial lanes and state 256; 9 mutations
  caught). Granite 1B on M1 Pro: decode step 38.4 -> 21.0 ms GPU (Mamba2
  26.0 -> 8.4: now its projections; generate 22 -> 35 tok/s), 512-token
  prefill 108 -> 952 tok/s (Mamba2 125 -> 7.7 ms per layer, 51% of the
  chunk; MLP 42%).
  Chunked scan (2026-12-26, `recurrent/mamba2_chunked`,
  `numerics.mamba2ChunkFrom` (16) tokens and up; stateSize % 8 with
  stateSize / 8 in 1-32, headDim % 8; not with a mid state): the SSD form
  in groups of 32 tokens (from the chunk's start, as DeltaNet's chunked
  kernels): M = (C B^T) . exp(g_t - g_s) dt_s (causal, D on the
  diagonal), Y = diag(G) C S0^T + M X, S^T = G_L S0^T + B^T diag(w) X.
  `mamba2_chunk_cb` (C B^T per token group and B / C group, padded copies
  of a partial last group's C and B), `mamba2_chunk_decay` (M, diag(G), w
  per token group and head), `mamba2_chunk_state` (groups in order; one
  threadgroup per 8 state rows of a head, its 4 simdgroups split the
  state columns with S^T in registers, C S^T partials summed in
  simdgroup order, one simdgroup per 8-token block for M X and the
  store). Close to the reference (`Mamba2ScanTests`: 5 shapes, partial
  groups and row blocks; `Mamba2Tests.chunkedScanMatchesTransformers` on
  every Mamba2 fixture; 18 mutations, 2 equivalent survivors). Scan
  alone, 512 tokens: Granite shape 3.0 -> 0.87 ms, Bamba 7.5 -> 2.2,
  Nemotron-H (8 groups) 3.9 -> 1.5. A first version (one threadgroup per
  32 rows doing all columns, decay terms per threadgroup) gave only 2x:
  the chain per simdgroup was the limit. The Mamba2 block is now its
  projections (Granite 512 tokens: z / xbc / out 1.4 ms each at ~3.5
  TFLOPS, scan 0.9). 512-token prefill: Granite 1B 955 -> 1100 tok/s,
  Tiny int4 690 -> 760, Falcon-H1 0.5B 2028 -> 2311, Nemotron-H 4B 391 ->
  419, Bamba 174 -> 183, Nemotron 3 Nano 298 -> 306. Long-prompt logits
  vs transformers: Granite 1B 1.4e-4 -> 6.9e-5, Nemotron-H 1.3e-4 ->
  5.8e-5, Falcon-H1 2.2e-4 -> 1.1e-4, Bamba 1.8e-4 -> 2.8e-4, Nano 1.3e-3
  -> 1.2e-3; Granite Tiny BF16 7.8e-5 -> 5.1e-4 and int4 3.8e-4 -> 7.3e-5
  (the two trade places: near-tie expert choices, as on Nano). Only the
  Mamba2 models' snapshots changed (30 of 117).
  Granite MoE (2026-12-26; Tiny / Small): experts stored fused
  (`block_sparse_moe.input_linear.weight` [E, 2I, H], gate rows first;
  `output_linear.weight` [E, H, I]; `WeightNames.fusedExpertGateUp /
  Down`) are read as per-expert row views (`GPUTensor.reshaped`), so the
  BF16 checkpoint runs from the hub cache; per-expert tensors (as
  quantize_int4.py now writes Granite's, `block_sparse_moe.experts.E.
  {gate,up,down}_proj`) are used when there are no fused ones. The
  shared MLP sits beside the block (`WeightNames.layerSharedExpert`
  "shared_mlp", fused gate / up) and is a plain sum; router "router.layer",
  top-k then softmax (= our softmax renormalized). save_pretrained
  writes the published names. Fixtures `synthetic-granite-moe` (8
  experts top 2) and `synthetic-granite-moe-int4` (--linears --head; the
  shared MLP stays float; the fixture script checks the converter's
  split against the source's fused tensors) in the end-to-end and MoE
  kernel lists; `dense_reference.py --layerwise` takes Granite's names
  (hub or converted; equal to the whole-model path on the fixtures).
  Real model ibm-granite/granite-4.0-h-tiny (revision 791e0d3d,
  Apache-2.0, 13.9 GB BF16; int4 5.2 GB in Models/granite-4.0-h-tiny/int4,
  20 s): logits BF16 3.6e-5 / 7.8e-5 (long), int4 2.9e-5 / 3.8e-4,
  greedy tokens and tokenizer cases equal (`DenseModelTests.
  graniteTinyMatchesReference`; layer-wise references 37 s BF16, 7 min
  int4). M1 Pro: decode step BF16 22.3 ms GPU (MoE 10.7, Mamba2 8.5),
  int4 19.1 (MoE 6.9); 512-token prefill ~680 tok/s both (MoE 57%,
  Mamba2 36%).
  Bamba (2026-12-26, `Recipes/bamba.json`, model type bamba;
  Mamba2 config reading shared with Granite, `parseMamba2`): the same
  Mamba2 mixer, plain pre-norm layers (input_layernorm, pre_ff_layernorm,
  `feed_forward` SwiGLU, final_layernorm), GQA attention with half-split
  rope on the first partial_rotary_factor of each head; attention layers
  from layer_types or attn_layer_indices. BambaConfig forces the factor
  to 0.5 unless rope_parameters gives one (a top-level value is
  overridden; `BambaRopeTests`, checked against the config class).
  Fixture `synthetic-bamba` (end-to-end list; Mamba2Tests run on it too).
  Found there: fixtures saved by a BF16 round trip in memory also round
  the rope's inv_freq buffer, so the Granite / Bamba fixtures now reload
  from disk as the others do (Granite's bytes unchanged). Real model
  ibm-ai-platform/Bamba-9B-v2 (revision b42852dc, Apache-2.0; one 19.6
  GB F16 file, SHA-256 checked): the engine does not read F16, so
  `quantize_int4.py --bf16` (F16 tensors kept float are written BF16; no
  quantization_config when nothing is quantised) copies it to
  Models/bamba-9b-v2/bf16 (70 s); reference `dense_reference.py
  --layerwise ... --bos --long` on that copy (108 s, 22 GB peak): logits
  2.3e-4 / 1.8e-4 (long) at magnitude ~10-20, greedy tokens and
  tokenizer cases equal (`DenseModelTests.bambaMatchesReference`). Its
  config.json says bos 1 / eos 2 (the tokens '"' and '#'; the tokenizer's
  are 128000 / 128001): generation stops on '#' there as in transformers.
  M1 Pro, 18.5 GB locked: decode step 116 ms GPU (MLP 69, Mamba2 39, ~160
  GB/s), 512-token prefill 164 tok/s.
  Falcon-H1 (2026-12-26, `Recipes/falcon_h1.json`, model type
  falcon_h1): every layer runs Mamba2 and attention side by side on the
  normed input (two `MixerBranch`es: input times ssm_in /
  attention_in_multiplier, outputs times ssm_out / attention_out, summed
  in `HybridSession` through `HybridScratch.branchIn / branchOut`, made
  only when a layer needs them), then the MLP (`mlpGateScale` before the
  activation, unfused then; `mlpOutputScale` after). Mamba2: in_proj
  sections times ssm_multipliers (`Mamba2Spec.projScales`: z and dt by
  scalar, x | B | C by `scale_columns` over a per-column vector),
  `outputNorm` gateThenNorm (Granite, Bamba) / normThenGate
  (norm_before_gate) / gateOnly (mamba_rms_norm false: no norm weight;
  `Mamba2Params.normMode`), width mamba_d_ssm (absent: the class's
  1024; null: expand * hidden). key_multiplier scales keys before rope:
  folded into the softmax scale. embedding / lm_head multipliers are the
  embedding and logit scales. Tokenizer: byte-level pre-tokenizers are
  now a list of split steps (`TokenizerPipeline.SplitStep`: regex,
  Punctuation Isolated / Contiguous as tokenizers' is_punc; a Split
  after ByteLevel only for "[0-9]", digits mapping to themselves;
  `PunctuationPreTokenizerTests` against the tokenizers library).
  Fixtures `synthetic-falcon-h1` (norm before gate, 2 groups) and
  `synthetic-falcon-h1-gate` (gate only), every multiplier away from 1,
  head_dim 24 != hidden / heads, d_ssm 96 != expand * hidden; the gate
  fixture's seed is one whose chat answer is not one repeated token
  (`ChatServerTests.chatMatchesSolo` needs two). Real model
  tiiuae/Falcon-H1-0.5B-Instruct (revision 8f2587ca, Falcon LLM license;
  hub cache, 1.04 GB BF16, SHA-256 checked; reference `dense_reference.py
  MODEL_DIR Models/falcon-h1-0.5b/reference --long`, 9 s): logits 5.9e-5
  / 2.2e-4 (long), greedy tokens and tokenizer cases equal
  (`DenseModelTests.falconH1MatchesReference`). M1 Pro: decode step 12.3
  ms GPU (Mamba2 3.9, attention 3.8, MLP 3.3; 58 tok/s generate),
  512-token prefill 2023 tok/s. Layer restructure and Falcon-H1:
  bit-identical on every other model and kernel setting (69 snapshots
  against the previous commit, in a worktree).
  Nemotron-H (2026-12-26, `Recipes/nemotron_h.json`, model type
  nemotron_h; dense members): every layer one block, a norm (`norm`)
  then its `mixer`: Mamba2 (gate then grouped norm), NoPE GQA attention
  or an ungated MLP down(relu2(up x)) (mixer-only and FFN-only
  `LayerSpec`s; an FFN-only layer reads `inputNorm`). Ungated dense MLPs
  (`SwiGLUWeights.gate` nil, `activate_floats`) and `Activation.relu2`
  (glu_act code 3) on the general single-stream path. Layers from
  layers_block_type (legacy mamba / attention names) or
  hybrid_override_pattern (`NemotronHLayerTests`, checked against the
  config class). Weights under `backbone.` (roots tried in order),
  embeddings, norm_f. MoE layers (Nemotron 3: ungated relu2 experts,
  latent projections) are refused for now. Config files with Python's
  bare Infinity / NaN are read (`ModelArchitecture.configObject`, also
  in the catalog; `PythonFloatConfigTests`). Fixture
  `synthetic-nemotron-h` (M - * - M -, 2 groups, head_dim 24). Real
  model nvidia/Nemotron-H-4B-Instruct-128K (revision f3c0b6c3, NVIDIA
  Open Model License; hub cache, 8.98 GB BF16, SHA-256 checked;
  reference `dense_reference.py MODEL_DIR Models/nemotron-h-4b/reference
  --long`, 46 s, 18 GB peak): logits 4.4e-5 / 1.3e-4 (long), greedy
  tokens and tokenizer cases equal (`DenseModelTests.
  nemotronHMatchesReference`). M1 Pro, 9.0 GB locked: decode step 51.7
  ms GPU (Mamba2 22.4, MLP 21.7, head 4.9; ~160 GB/s), 512-token prefill
  388 tok/s. Bit-identical on every other model (75 snapshots against
  the previous commit). Not yet: F16 weights (the chunked
  prefill scan came later: see Mamba2 above).
  Nemotron-H MoE (2026-12-26, Nemotron 3): "moe" blocks (pattern E) are
  FFN-only layers whose `mixer` is DeepSeek-V3's router (`gate`, sigmoid
  + e_score_correction_bias, n_group by top-2 sums, renormalized,
  routed_scaling_factor), ungated relu2 experts `experts.E.up_proj /
  down_proj` and an ungated relu2 shared expert `shared_experts`
  (moe_shared_expert_intermediate_size; always built, as transformers).
  `ExpertActivation.relu2Ungated`: the expert table's gate slot points at
  the up rows and the kernels compute relu(g) * u (`ExpertParams.act` 2
  in `expert_glu`), i.e. relu(u) * u = relu(u)^2 exactly, so every expert
  kernel (reference, fast, default and thin tiles, int4) runs it
  unchanged. Up-only kernels (2026-12-26, `moe_up_*`: the gate / up
  kernels' `Gated` template parameter false; `MoEFFN.ungatedKernels`,
  default on) compute only the up product (staged from the gate slot)
  and apply expert_glu(u, u): bit-identical to the gated kernels with
  gate = up on every path (reference, per-token fast, default tiles, thin
  tiles 128 wide like the down tiles, thin half; `BatchedExpertTests.
  ungatedKernelsMatchGateEqualsUp`; the gated kernels are unchanged, all
  other snapshots identical). The fixture's experts are 160 wide so whole
  and partial thin tiles are covered. LatentMoE (`MoESpec.latentSize`, moe_latent_size; Nemotron 3
  Super): the router and shared expert read x, the experts fc1(x)
  (`fc1_latent_proj`) at the latent width (`expertDim`), their weighted
  sum goes through `fc2_latent_proj`, then the shared output is added
  (transformers' order); single node only. Ungated / latent experts are
  refused with MLA or hyper-connections; a non-relu2 dense activation
  beside relu2 experts is refused. quantize_int4.py takes
  `mixer.experts.N.{up,down}_proj`; dense_reference.py --layerwise reads
  `backbone.` names and stacks the per-expert tensors (equal to the
  whole-model path on the three fixtures). Fixtures
  `synthetic-nemotron-h-moe` (M E * E - E, 8 experts top 2, 2 groups /
  1, random correction bias, experts 160 wide, seed 4922), `-latent` (latent 24, seed
  4912), `-moe-int4` (experts only) in the end-to-end and MoE kernel
  lists (router captures in the fixture: MoETests per layer). Real model
  nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 (revision bf77c317, NVIDIA
  Open Model License; 52 layers, 128 experts top 6, hidden 2688;
  `fetch_models.sh nemotron3-nano`: 63 GB downloaded shard by shard,
  20.9 GB with int4 experts); reference `dense_reference.py --layerwise
  ... --long` (~20 min): logits 4.2e-5 (short) / 1.3e-3 (823 tokens),
  greedy tokens and tokenizer cases equal (`HubFamilyTests`, long
  tolerance 2e-3 for this case: its last logits move in steps of ~5e-4
  under any perturbation (transformers fp32 with 1e-7 relative noise per
  layer: 5.2e-4, fp32 vs float64 5.3e-4, otherwise ~5e-5), from near-tie
  top-6 choices (10 with float64 margins < 1e-5); transformers' fp32 and
  float64 runs choose the same experts, our choices not captured). M1 Pro,
  20.9 GB locked: decode step 32.4 ms GPU (MoE 13.2, Mamba2 11.9, head
  4.0), generate 27 tok/s; 512-token prefill 295 tok/s (MoE 54 ms per
  layer, 71%; with gate = up kernels 235 tok/s, 73 ms: decode barely
  changed, the repeated rows were cache hits). Super (247 GB) does not fit
  here: latent checked on the fixture only.
- Small Llama-shaped members (2026-12-26, branch families; all in
  `Recipes/`): olmo2, phi3, starcoder2, glm, glm4. Engine
  switches, each on the general single-stream path only: post norm
  placement (OLMo 2: no norm before a block, `HybridSession.read` copies
  x; output norms by name), q / k norms over the whole projection
  (`AttentionSpec.qkNormWhole`, weight [heads * headDim]), fused q / k / v
  (`WeightNames.fusedQKV`, row views as gateUp; Phi-3's qkv_proj),
  LayerNorm (`layer_norm` kernel in core/norm.metal: mean, then biased
  variance, optional bias; `NormSpec.bias`, `Layer.attnNormBias /
  ffnNormBias`, `Model.finalNormBias`; `Ops.residualNorm(layerNorm:)`
  adds then norms, unfused), dense MLP biases (`SwiGLUWeights.gateBias /
  upBias / downBias`, gated or not; the fused SwiGLU steps aside; refused
  with a partial intermediate range), interleaved rope (GLM: pairs (2i,
  2i + 1) by inv_freq[i], kept in place: the existing rope kernel's
  interleaved mode, as transformers' GLM). Members: olmo2 (post norms,
  whole q / k norms, eps 1e-5), phi3 (fused qkv_proj / gate_up_proj,
  window on every layer, partial rope), starcoder2 (LayerNorms with
  biases, ungated GELU-tanh mlp.c_fc / c_proj, use_bias on q / k / v / o /
  MLP, tied by default), glm (fused gate / up, interleaved rope on
  partial_rotary_factor, default 0.5 as GlmConfig, head_dim default 128,
  eps 1.5625e-7, q / k / v biases), glm4 (glm plus sandwich norms
  post_self_attn_layernorm / post_mlp_layernorm). Tokenizers: transformers'
  AutoTokenizer ignores a LlamaTokenizer class for 90 model types (their
  registered tokenizer is a generic backend, or they are listed as having
  wrong hub classes; `BPETokenizer.notLlamaTokenizerModelTypes`, from
  transformers 5.27.1): Phi-3's file is read as written (TinyLlama, type
  llama, still rebuilt); a Digits pre-tokenizer step (Rust is_numeric:
  Nd / Nl / No, individual or runs) and a regex ByteLevel inside a
  Sequence (StarCoder2: its GPT-2 split at its place). Fixtures
  `synthetic-olmo2` (seed 4601: 4321 gave a one-token chat answer),
  `synthetic-phi3` (window 5, half rope), `synthetic-starcoder2`
  (window 6), `synthetic-glm`, `synthetic-glm4` (head_dim 24),
  `synthetic-llama-mlp-bias` (gated MLP biases) in the end-to-end list.
  Real models in `HubFamilyTests` (DenseModelTests.swift, one table,
  serialized: together they exceed memory; references by
  dense_reference.py --long, GLM --layerwise), logits short / long:
  allenai/OLMo-2-0425-1B-Instruct (48d788ec, Apache-2.0) 4.6e-5 / 9.6e-5;
  microsoft/Phi-3-mini-4k-instruct (f39ac1d2, MIT) 1.0e-4 / 2.2e-4;
  bigcode/starcoder2-3b (733247c5, BigCode OpenRAIL-M; F32 weights run
  as stored) 3.7e-5 / 1.1e-4; zai-org/GLM-4-9B-0414 (645b8482, MIT)
  1.4e-4 / 4.3e-4 (logits ~20); greedy tokens and tokenizer cases equal.
  Generate on M1 Pro (unoptimised general path): OLMo 2 1B 35 tok/s,
  StarCoder2 3B F32 11, GLM-4 9B 8. Every earlier model bit-identical (78
  snapshots against the previous commit). Not yet: window on a real
  checkpoint.
  Longrope (2026-12-26; Phi-3.5, Phi-4-mini): `RopeSpec.Kind.longrope`
  (`LongRopeSpec`: short / long per-pair divisors, switch at
  original_max_position_embeddings, attention factor sqrt(1 + ln f / ln
  orig) in both sets, f default max / orig positions). Phi3Config's
  reading (`parseRope(phi3:)`): types "su" / "yarn" mean longrope, its
  top-level original_max_position_embeddings (default 4096) wins over
  rope_scaling's. The frequency buffer holds the short set then the long
  (`frequencyTable()`); the `rope` kernel reads the long half from
  `RopeParams.longFrom` (0 or never). Decision 2026-12-26: a session
  whose context passes the switch takes the long factors at every
  position, else the short (llama.cpp's rule), so results do not depend
  on chunking. transformers picks a set per forward call, so its cached
  generate mixes short keys with long queries past the switch and the
  text breaks (Phi-3.5 at 4088 + 16 tokens: "opening the sl.\n.\n." vs
  "opening the sluice gate, and the wheel" all long); tried first, per
  position (= transformers' generate), and dropped for that. Batched steps
  rope q (and batched k) per run of sessions with the same set
  (`AttentionSequence.context`); other models keep one dispatch.
  Refused with MLA, hyper-connections or an indexer. Fixture
  `synthetic-phi3-longrope` (switch at 16, rope on 3/4 of each head):
  reference transformers with the long set forced (`force_long_rope`),
  `short.json` the short set's logits (`LongRopeTests`: context 16 vs
  17, mixed-context batches keep solo bits). `dense_reference.py --cross
  N` (prompt of N - 8 tokens, 16 cached greedy steps across N, long set
  forced). Real models microsoft/Phi-3.5-mini-instruct (revision
  2fe19245, MIT) and microsoft/Phi-4-mini-instruct (cfbefacb, MIT; rope on
  3/4 of each head, tied head, byte-level GPT-4o-style tokenizer) from the
  hub cache: logits short / 800 tokens / across 4096: Phi-3.5 1.8e-4 /
  1.9e-4 / 2.6e-4, Phi-4-mini 1.7e-4 / 1.1e-4 / 4.4e-4; greedy tokens and
  tokenizer cases equal (`HubFamilyTests`); generate ~18 tok/s on M1 Pro.
  Every earlier model bit-identical (105 snapshots).
  Cohere (2026-12-26, model type cohere, `Recipes/cohere.json`):
  `ModelArchitecture.parallelBlocks`: a layer's FFN reads the mixer's
  normed input (no FFN norm loaded), its output in `branchOut`, summed
  into y, and the sum joins the residual once; LayerNorm without bias
  (`NormSpec.bias` false), interleaved rope on the whole head, q / k / v /
  o biases, logits times logit_scale (default 0.0625, the config class's),
  tied by default; use_qk_norm (a LayerNorm with per-head weights)
  refused. Fixture `synthetic-cohere` (logit scale 0.5, seed 4705).
  Real model CohereLabs/aya-expanse-8b (revision 5062468b, CC-BY-NC-4.0,
  gated: accepted on Hugging Face 2026-12-26; F16): the curl fetch cannot
  reach gated repos, so it was fetched by the logged-in client shard by
  shard (SHA-256 checked) and converted with `quantize_int4.py --shard
  --linears --head --bf16` to Models/aya-expanse-8b/int4 (6.0 GB; the
  head stays the tied BF16 embedding: the source config omits
  tie_word_embeddings, CohereConfig defaults it to true, and the
  converter read a missing key as untied; it now takes the config
  class's default). Reference `dense_reference.py --layerwise` on that
  copy (--long --bos): logits 4.1e-5 / 5.1e-5 (long), greedy tokens and
  tokenizer cases equal (`HubFamilyTests`); generate 11 tok/s, 3.9 GB
  locked.
  DeepSeek-V2 (2026-12-26, model type deepseek_v2 in
  `Recipes/deepseek_v2.json`, family "DeepSeek-V2"): the MLA path with
  transformers' DeepseekV2 router: softmax over all experts, never
  renormalized (norm_topk_prob, scoring_func unread), times
  routed_scaling_factor; greedy (groups unread) or group_limited_greedy:
  groups ranked by their best probability (`RouterSpec.groupScore .max`,
  `RouterParams.groupMax`, both router kernels: the best logit, lowest
  index on ties; V3 keeps the top-2 sum); MoE on every layer from
  first_k_dense_replace (moe_layer_freq unread). Top-k above the chosen
  groups' experts refused. Fixtures `synthetic-deepseek-v2` (grouped, q
  LoRA) and `synthetic-deepseek-v2-lite` (greedy, YaRN, no q LoRA, with
  the unread fields set) in the MLA list (MoE kernels, partitions);
  router tests on constructed logits and fast vs reference exactly.
  Real model deepseek-ai/DeepSeek-V2-Lite-Chat (revision 85864749,
  DeepSeek License; `fetch_models.sh deepseek-v2-lite`: 31.4 GB
  downloaded shard by shard, 10.7 GB int4 routed experts in
  Models/deepseek-v2-lite-chat/int4); reference `dense_reference.py
  --layerwise ... --long --bos`, 60 min): logits 5.9e-5 / 4.6e-4 (long),
  greedy tokens and tokenizer cases equal (`HubFamilyTests`, local copy);
  generate 23.6 tok/s on M1 Pro. Bit-identical on every
  earlier model (96 snapshots against the previous commit).
- Qwen3.5 (2026-12-27, `Recipes/qwen3_5_text.json`, qwen3_5_moe_text;
  family "Qwen3.5"; recipe only, from the survey of popular hub models):
  Qwen4's Gated DeltaNet and output-gated attention (same weight names,
  same q_proj gate layout, (1 + w) norms, per-head q / k norms, partial
  half-split rope; text M-RoPE is plain rope) on one residual stream,
  with a dense SwiGLU MLP or softmax top-k (always renormalised) experts
  plus the sigmoid-gated shared expert. No hyper-connections, n-gram
  table or indexer; the MTP head is not read. One engine switch:
  `GatedDeltaNetSpec.outputGate` (`.sigmoid` Qwen4's output_gate_type,
  `.silu` Qwen3-Next / 3.5's RMSNormGated; `norm_rows_gate` and
  `mul_sigmoid` take the activation, sigmoid keeps its bits: all 125
  snapshots unchanged, real Qwen4 included). DeltaNet's A_log and dt_bias
  of different stored types are copied to F32 (`ModelWeights.floatCopy`;
  Qwen3.5 stores A_log F32 beside a BF16 dt_bias). qwen-hybrid is the
  piece both read (the Qwen4 recipe now extends it; its description
  unchanged). Fixtures `synthetic-qwen3_5` (L L F L F, dense) and
  `synthetic-qwen3_5-moe` (8 experts top 2, shared expert) from
  transformers' Qwen3_5ForCausalLM / Qwen3_5MoeForCausalLM, A_log and
  the gated norm stored F32 as published; seeds picked for greedy
  margins >= 0.01 (a first MoE seed passed every block alone, 5e-7, but
  accumulated error tipped one close expert choice end to end: 2.4e-4)
  in the end-to-end and MoE kernel lists; with the gate left sigmoid
  every fixture test fails. Real model Qwen/Qwen3.5-0.8B (revision
  2fc06364, Apache-2.0; hub cache; reference `dense_reference.py
  MODEL_DIR Models/qwen3.5-0.8b/reference --long`): logits 4.0e-5 / 6.8e-5
  (799 tokens), greedy tokens and tokenizer cases equal (`HubFamilyTests`);
  its chat template renders as transformers (5 cases: tools, parallel
  calls, results, reasoning, thinking off) and its calls are Qwen4's
  XML form: served, auto mode makes parallel calls, forced single calls
  parse. Generate ~79 tok/s on M1 Pro. Larger members (2B, 4B, 35B-A3B)
  need only instance files once checked.
- SmolLM3 and Granite dense (2026-12-27, `Recipes/smollm3.json`,
  `granite.json`; family Llama; tidied from `metalchicken import`'s output, no
  engine change): smollm3 is llama with rope off where no_rope_layers is
  0 (absent: every no_rope_layer_interval-th layer, default 4), tied,
  32768 positions and 4 KV heads by default (`kvHeadsDefault`, a decoder
  let), use_sliding_window refused (not checked);
  granite is llama with embedding_multiplier, residual_multiplier,
  attention_multiplier as the softmax scale and logits / logits_scaling
  (all default 1), 2048 positions by default. Real models (hub cache,
  Apache-2.0; `HubFamilyTests`, references `dense_reference.py --long`):
  HuggingFaceTB/SmolLM3-3B (fcdab600) logits 1.2e-4 / 9.3e-5 (799
  tokens), ibm-granite/granite-4.1-3b (c0650403) 4.8e-5 / 7.1e-5; greedy
  tokens and tokenizer cases equal. `METALCHICKEN_HUB_CASES=a,b` runs only
  the cases whose id contains a part; the test prints each LOGITS
  comparison. SmolLM3's template renders as transformers (4 cases:
  tools, results, thinking on / off, /no_think); served, reasoning split,
  parallel Hermes calls (its template drops assistant calls and renders
  results as user turns, so given results it calls again). Granite 4.1
  served: answers, calls tools. Generate ~25 / 22 tok/s on M1 Pro.
- Muse Glimmer (2026-12-27, `Recipes/muse_glimmer_text.json`, family
  "Muse Glimmer"; the text decoder of meta-models' image-text model,
  read through text_config): sandwich (1 + w) RMSNorms with eps
  rms_norm_eps before blocks and post_norm_eps after
  (`NormSpec.outputEps`), a plain final norm (`NormSpec.finalWeightOffset`
  0), token embeddings through a weightless RMSNorm
  (`ModelArchitecture.embeddingNorm`), weightless per-head q / k norms
  (`AttentionSpec.qkNormWeight` false), queries times qk_scale_factor
  (folded into the softmax scale), a sigmoid output gate from its own
  `self_attn.gate_proj` (`AttentionSpec.gateProjection`; `gateInQ` is
  Qwen's q_proj-doubling gate), sliding / full layers by layer_types, rope
  off where layer_rope_theta is 0 (defaults: every 4th layer counted back
  from the last), logits times output_multiplier then
  `finalLogitSoftcap` (`softcap_floats` after the head, precise tanh;
  no longer refused, except with an MTP head). Weightless norms use
  constant F32 weights of 1 - offset (`ModelWeights.constant`): no kernel
  change. These switches run on the general single-stream path only.
  `WeightNames.standard` roots are now model. then model.language_model.
  (a multimodal checkpoint's decoder; the first whose embedding exists);
  the decoder piece has lets qkNormWeight / outputGate / gateProjection.
  Fixtures `synthetic-muse-glimmer` (transformers'
  MuseGlimmerForConditionalGeneration, vision one narrow layer; eps 0.05
  before / 1e-6 after so mixing them shows, window 4, NoPE full layers,
  cap 4) and `-int4` (--linears --head) in the end-to-end and converter
  lists; 6 of 6 mutations caught. Converters (both): vision_tower. /
  vision_adapter. / vision_projection. dropped, `self_attn.gate_proj` int4
  with --linears. `SafeTensorsWriter` writes large pieces in 1 GB slices
  (write(2) refuses > 2 GB: the 2.7 GB embedding failed with EINVAL).
  Drafting: import_probe.py probes a multimodal checkpoint through its
  wrapper class (`Family`: other sub-models one narrow layer; the
  wrapper's logit processing is probed too) and ImportProbe reads the tiny
  config's text part; the bundled recipe agrees on every prefix with no
  change. With it hidden the drafter does not find Glimmer (seven
  differences on layer 1 at once, from Gemma 3); new switches in its
  search: embeddingNorm, finalWeightOffset, qkNormWeight, gateProjection,
  finalLogitSoftcap as a scalar. Template check (reusable):
  `tools/reference/template_cases.py MODEL_DIR Models/<name>/reference/
  template.json` renders 10 conversations (system, turns, tools, call and
  result, reasoning, efforts, a refused effort, unicode) with transformers
  at a fixed date; `HubFamilyTests` compares ours (`JinjaTemplate.render(
  now:)` pins strftime_now) for each case that has the file.
  Its chat output (2026-12-27, `ChatOutputFormat.recipients`,
  `RecipientFormat` in Chat/ChatOutput.swift; found when the template
  writes `<atem:function_calls>` and the tokenizer has <|start|>
  <|message|> <|eom|> <|eot|>): messages `<|start|>assistant
  to=RECIPIENT<|message|>` + body + <|eom|> (more follow) or <|eot|> (a
  stop token); the prompt ends with `<|start|>assistant`. to=self is
  reasoning, to=commentary (preambles) and to=user content (joined with
  nothing between), any other recipient a call whose body is one
  `<atem:function_calls><atem:invoke name=..>` block of
  `<atem:parameter name=..>VALUE</atem:parameter>` (names attribute-
  unescaped; values JSON if they parse, else strings, as Qwen4's);
  parallel calls are consecutive messages; anything else in a call body,
  or no tools in the request, returns the calls as text. The template
  reads reasoning_content itself (no request rewriting). Grammar
  (`ChatGrammar.recipients`): any number of to=self messages, then
  to=user with the JSON, or calls (plain strings raw up to
  `</atem:parameter>`, other values JSON; `ChatGrammar.parameters` is
  now shared with Qwen4's calls); required + parallel allows more call
  messages after <|eom|>. `RecipientFormatTests` (parser on byte
  tokens, Glimmer's own template and tokenizer round trip, scripted
  server: split and streaming, parallel / required / named calls,
  history, schema JSON; grammar shapes): 9 of 9 mutations caught. Real
  model served: reasoning split, a commentary preamble then two
  parallel get_weather calls, answers from results sent back out of
  order, a forced named call, schema JSON after reasoning.
  Real model meta-models/Muse-Glimmer-1.5-30B (revision 4bc2b405,
  Apache-2.0; 52 layers, hidden 6656, 32 / 2 heads x 128, vocab 202048;
  59.6 GB BF16): `metalchicken get muse-glimmer-1.5-30b --format int4` (55.5 GB
  over the network, converted shard by shard, 11.5 min, 17 GB: linears and
  head int4, embedding BF16); reference `dense_reference.py --layerwise
  --long --bos` on that copy (it now builds image-text classes on text
  only, vision tower skipped; equal to the fixtures' references exactly):
  logits 4.9e-5 / 4.3e-4 (800 tokens), 16 greedy tokens, tokenizer cases
  and template cases equal (`HubFamilyTests`). M1 Pro, 14.9 GB locked:
  decode step 110 ms GPU (MLP 81, attention 22; ~145 GB/s), 9 tok/s;
  512-token prefill 41 tok/s (compute-bound: ~29 TFLOP per chunk).
- Dory2 (2026-12-28, model type dory2, `Recipes/dory2.json`;
  Nemotron-Labs-Dory2.0-4B): one block per layer (DeltaProduct, NoPE
  attention or ungated relu2 MLP), and the 24 layers after the first 14 run
  several times per token. Decisions (Tim): loop count fixed when the model
  is loaded (`Model(loops:)`, `--loops` for generate / serve / profile,
  `ModelService.Config.loops`), 2 by default (NVIDIA's advice; the instance's
  `config` sets it, config.json says 4; 1 to 4).
  Loop (`LoopSpec`, `Engine/Loop.swift`, `recurrent/loop.metal`):
  `ModelArchitecture.unrolled` writes the loop's layers out once per pass, so
  caches, states, prefix snapshots and rollbacks, all keyed by layer index,
  need no loop code; weights are looked up by `LayerSpec.source` and are
  shared. The conditioning (pass, count) is constant then: `LoopLoader` works
  every head out on the CPU at load, folds gamma into the norms' weights, and
  the GPU only shifts, runs the low-rank adapter and scales. The prefix
  cache's identity has the count. Refused: recurrent_kv_cache_mode last_loop
  (results would depend on chunking).
  DeltaProduct (`GatedDeltaNetSpec.updates` > 1, `Engine/DeltaProduct.swift`,
  `recurrent/delta_product.metal`): DeltaNet's recurrence kernels over
  updates x tokens virtual tokens (decay 1 but for the first), read at each
  token's last. The kernel (chunked or not) is chosen by real tokens, so
  decode-sized steps keep their bits however split; states inside a verify
  step by running it in pieces.
  Reference: transformers has no such class; `tools/reference/dory2_model.py`
  is plain PyTorch written from NVIDIA's vLLM code, and agrees with NVIDIA's
  llama.cpp branch to 3e-5 (its Metal path is off by ~0.013 on 823 tokens;
  its CPU path and our float64 run agree with ours). Fixture
  `synthetic-dory2` (`dory2_fixtures.py`; 3 loops, logits also at 1, 2, 4) in
  the end-to-end list; `LoopTests`; 18 of 18 mutations caught. Real model
  (revision 9707c00c, OpenMDW-1.1, 8.2 GB BF16; `HubFamilyTests`, 2 and 4
  loops): logits 2.5e-5 / 9.0e-5 (823 tokens), greedy tokens, tokenizer and 10
  template cases equal (transformers cannot read its config: run
  template_cases.py on a folder of its tokenizer files only). Served:
  reasoning split, tool calls, schema JSON.
  M5 Max, generate at 1 / 2 / 4 loops 42 / 31 / 21 tok/s; at 2: step 26.8 ms GPU
  (MLP 12.2, DeltaProduct 10.2, head 1.8, attention 1.3, conditioning 1.1) at
  370-440 GB/s, near this Mac's 442: only smaller weights make it faster.
  512-token prefill 1308 tok/s.
  Int4 (2026-12-28; format "int4": linears, fitted; no engine change): `mixer.*`
  q / k / v / o / z / out / up / down_proj; b / a, the conditioning and lm_head stay
  BF16. The converters take these names for this model only (Nemotron-H's
  `mixer` linears are not checked). 8.23 -> 2.95 GB locked; step 27.0 -> 12.6 ms
  GPU, generate at 2 loops 32 -> ~62 tok/s, prefill 1305 -> 1200. References
  (dory2_reference.py decodes int4; Models/.../int4-loops{2,4}): 3.4e-5 / 1.1e-4.
  Quality against BF16 at 2 loops (1,117 tokens of prose, code, maths, French;
  KL in nats, same top token): largest-value scales with an int4 head 0.114,
  86.7%; fitted scales 0.077, 87.7%; fitted with BF16 head (chosen) 0.059, 90.3%.
  Not worse at 4 loops (0.114 -> 0.108). For scale: 2 against 4 loops is 0.024.
  One group int4 at a time (largest-value scales): MLP 0.043, head 0.028,
  DeltaProduct out 0.017, attention 0.009, v 0.008, z 0.005, k / q 0.003.
  `metalchicken import` on a model nothing fits now lists what the weights hold
  by kind of layer (`WeightContents`) and the config keys no recipe names
  (`RecipeBook.unknownKeys`).
- Int4 Linears (2026-12-25, step 3 of the family plan; opt-in at
  conversion): `quantize_int4.py --linears` also quantises attention
  q / k / v / o (not in MLA models: their projections have own kernels),
  dense MLP and shared-expert gate / up / down, the MTP head's likewise;
  `--head` also lm_head (a tied head becomes its own int4 `lm_head`, the
  config untied, the BF16 embedding kept for lookups; a stored copy of a
  tied head is dropped). Routers, gates, DeltaNet, indexer, hyper-
  connection and n-gram weights stay float. Same format and group (32) as
  the experts; metalchicken.json records `"int4": "experts+linears+head"`.
  Converted files now include tokenizer.json. Engine: `GPUTensor.int4`
  (packed I32 values + BF16 scales, logical shape [out, in]; row and
  whole-group column views move both), `ModelWeights.linear` loads either
  form (attention, MLP, shared experts, head); every general linear kernel
  (reference `linear`, `linear_fast` r1-8, `linear_wide`,
  `linear_swiglu_fast`, `linear_mm`, `linear_mm64`) has an `_int4`
  instantiation, scales at buffer 4 (SwiGLU 5 / 6) and
  `LinearParams.groupShift`; float kernels get an unread binding (all
  snapshots unchanged). Each int4 kernel is bit-identical to its float
  twin on the dequantised weights (`Int4LinearTests`: q * scale is exact in
  fp32). Fixtures `synthetic-llama-int4`, `synthetic-qwen2-int4` (tied
  head untied) in the end-to-end list. Qwen3-1.7B int4 (1.59 GB, in
  Application Support as Qwen3-1.7B-int4): logits 5.5e-5 from transformers
  on the dequantised weights (`dense_reference.py --int4 DIR`), greedy
  tokens equal; decode step 23.3 -> 11.2 ms GPU (generate 36.4 -> 62.0
  tok/s, 0.97 GB locked vs 3.44), 512-token prefill 899 -> 846 tok/s
  (compute-bound: int4 decode in the staging).
  DeltaNet and Qwen4 (2026-12-27): --linears also takes Gated DeltaNet's
  in_proj_qkv / in_proj_z / out_proj (b / a stay float; DeltaNetWeights
  loads them with `ModelWeights.linear`; quantization_config's ignore then
  names in_proj_a / b only; fixtures `synthetic-qwen4-linears-int4`,
  `synthetic-qwen3_5-int4`). Qwen4-35B-A3B converted from its int4 copy
  (`metalchicken convert .../int4 .../int4-linears --linears --head`, 26 s,
  ~4 GB new: the rest cloned): attention, shared experts, DeltaNet, MTP
  and head int4, 258 matrices; decode step 39.5 -> ~25 ms GPU (24.4 ->
  ~38 tok/s: DeltaNet 13.7 -> 5.4 ms, head 6.3 -> 1.7, attention 4.1 ->
  1.8), 512-token prefill 207 -> ~300 tok/s (all 20.5 GB locked: before,
  2.5 GB did not fit the wire limit). Hyper-connection reads int4 too
  (fused `hc_down_inject_int4_*` / `hc_up_mix_r*_int4`, bit-identical to
  the unfused and dequantised paths; in `Archive/` since 2026-12-31, such weights are refused) broke the model:
  transformers on those weights answers "The capital of Germany is" with
  "  .\nA. Birminghan" (KL 2.3 nats from the float-hyper copy; hyper
  reads 4.2 -> 3.7 ms only, latency-bound), so the converter leaves them
  float. Checked (instance format "int4-linears", reference
  Models/qwen4-35b-a3b/reference-linears from qwen4_reference.py --model):
  logits 2.96e-5 from transformers on its dequantised weights, 16 greedy
  tokens equal; against the int4 copy's reference KL 0.031 nats, same
  greedy text; MTP draft agreement 68.4% (int4 72.6%; bar 0.65 for this
  copy). `metalchicken generate` with speculation, 64 tokens: 13.8 -> 25.9
  tok/s (the int4 copy now misses 2.5 GB of the wire limit and pages).
  Fitted scales for int4-linears (2026-12-29; Tim: replaces the copy above;
  same size and speed): logits 2.96e-5 from transformers, draft agreement
  72.6%. Quality against the published BF16 weights (transformers float32, a
  layer at a time, n-gram table int8; 8 texts x 320 tokens; mean KL in nats, same
  top token), largest-value scales -> fitted: routed experts only 0.078 -> 0.068
  (91.4 -> 92.5%), experts + linears + head 0.217 -> 0.167 (84.9 -> 86.0%; +-0.02
  to 0.035 over the texts, one code sample worse). So the linears cost more than
  the experts. One group back in BF16 (fitted, BF16 head: 0.157): DeltaNet qkv
  0.125, attention 0.142, DeltaNet out 0.144, shared experts 0.146, DeltaNet z
  0.159 (nothing); shared experts + qkv 0.123 with the int4 head. Decode (M5 Max,
  profiler): int4-linears 9.6 ms GPU (92 tok/s), + BF16 shared experts 10.2 (88;
  since lanes and one-output SwiGLU they no longer gain from BF16), + qkv 11.8
  (76), int4 15.6 (59). Not made: a format with chosen linears in BF16 needs a
  converter option. Only the 23 shards without n-gram rows are needed (75 of 114
  GB); qwen4_reference.py --guess checks a greedy continuation in one pass.
  Moonlight's int4 experts likewise (2026-12-29, the same texts): KL 0.052 ->
  0.039 (every text better), same top token 91.4 -> 91.6%, loss unchanged (0.042
  above BF16 either way); logits 2.8e-4 from transformers.
  Not yet: int4 embedding, int4 in the MLA kernels. DeepSeek-shaped models run
  the MLA step unchanged (bit-identical); others (`Model.isHybrid`) run
  `HybridSession.swift` with blocks from `HybridBlocks.swift` and reference
  kernels in `Kernels/` attention/, recurrent/, hyper/ (linear layers and routed experts use the
  usual fast kernels; router is the reference softmax path; MLA-only fast
  attention does not apply). Matches transformers (logits ~4e-6, greedy
  text, windows 1-3). Single node only; Tuner refuses hybrids.
  `metalchicken profile` on a hybrid times each labelled work item of a real
  step (`Segment.add(label, bytes:)`; replays are harmless: state goes slot
  to slot, caches are positional) and sums by label. Since 2026-12-28 each
  layer is timed once per pass (`Model.passTimes`, the MLA path too; median
  of the passes): repeated back to back, as before, a layer found its
  weights in the system-level cache and small blocks looked too fast
  (Qwen4 int4-linears, M5 Max: blocks summed to 8.6 of an 11.6 ms step, now
  11.3 of 11.5; int4 16.4 of 16.4, Moonlight 9.6 of 9.6), so earlier
  per-block figures here are too low for small blocks. Decode runs block
  after block; chunks in step order, since grouped layers all saw one
  input and chose other experts (MoE +14%). True decode read speeds,
  int4-linears: MoE 167 GB/s, attention 184, DeltaNet 205, hyper reads 291,
  head 374. Its 4-bit shared experts cost 0.1-0.2 ms per token against BF16
  (small matrices: unpacking outweighs the bytes saved). Qwen4 on M5 Max:
  decode step int4 16.4 ms GPU (57 tok/s), int4-linears 11.5 (80; with
  drafts ~82-89 generated), 512-token prefill 1682 / 1619 tok/s.
  Earlier figures: Qwen4 on M1 Pro
  (2026-12-23, weights locked): decode 77.6 ms GPU at context 32, of
  which MoE 35.7 (24 GB/s: the reference softmax router took 0.72 of
  each layer's 1.0 ms). The fast router now covers softmax (bit-identical:
  exps in parallel, summed in index order by one lane): decode 49.4 ms
  (MoE 8.9, DeltaNet 18.5, hyper reads 8.1, attention 6.6, head 5.6);
  ~5.1 GB of weights read per token (floor ~30-35 ms). Prefill 109 tok/s: reference DeltaNet and
  attention kernels are sequential over tokens (62 / 43 ms per layer for
  512 tokens). Indexed attention has a split-key fast path
  (`attention/split`, `numerics.attentionKernels`; `Ops.qsaAttention`):
  64-key blocks at absolute positions, one threadgroup per (KV head,
  block, token) computing all its query heads, fixed-order merge,
  partials capped at 64 MB; bit-identical for any chunking, pass size or
  threadgroup size (tested). Decode attention at context 1024: 74 -> 8.8
  ms (13.5 at 4000); 600-token generate 13.9 -> 16.8 tok/s, same text.
  With dims per lane as a template parameter (as DeltaNet below): 7.9 ms
  at 1024, 10.6 at 4000; prefill attention 27.5 ms per layer (no reuse
  across tokens).
  (These products are in `Archive/` since 2026-12-31, `attentionSplitSimdgroups` with them; the merge is `attention/merge`.)
  Decode split shared across the threadgroup (2026-12-26): a block's
  scores ((head, key) pairs) and then its value sums ((head, 32-dim
  slice) pairs, keys in order) are shared by
  `performance.attentionSplitSimdgroups` (16) simdgroups, and a KV head's
  query heads go to several threadgroups until a dispatch has
  `attentionSplitMinThreadgroups` (32) (`QSASplitParams.headGroups`);
  each value computed as before, so every snapshot is unchanged (122,
  Qwen4 included; tested for 1, 3, 5, 32 simdgroups and 1 to all head
  groups). It was latency-bound: one simdgroup per head walked a block's
  keys one by one (~2.6 us per key). Kernel alone, Qwen3-1.7B shape:
  context 33 87 -> 26 us, 1000 307 -> 111, 4000 908 -> 440; Qwen3-30B
  (4 KV heads) context 33 ~85 -> 28. Decode step: Qwen3-30B-A3B 31.5 ->
  27.8 ms, Qwen3-1.7B 23.5 -> 21.2, Qwen4 40.6 -> 38.9, gpt-oss-20b 32.0
  -> 31.0, TinyLlama 13.8 -> 13.4. Long context was still slow (Qwen3-30B
  at 4000: 0.76 ms per layer, ~11 GB/s of fp32 cache): a full simdgroup
  per score.
  Decode attention kernel and BF16 KV cache (2026-12-26,
  `attention/decode.metal`, `qsa_attention_decode[_multi]_{h,g}N_dD_
  {f32,bf16}`): decode-sized chunks (tokens < matmulMinRows; headDim % 4
  == 0, <= 256) run one 64-thread threadgroup per (KV head x head group,
  key block, token), writing the split kernel's partials. Scores: a
  thread per key (queries staged 64 dims at a time in threadgroup memory,
  float4 key loads, the heads' FMAs per load), or with at most 2 query
  heads per KV head (`g`, chosen by heads per KV head, never by the head
  grouping, so groupings keep their bits) 8 lanes per key, each 8-lane
  group reading 128 contiguous bytes, partials by xor shuffles. Block max
  and sum by simd_max / simd_sum over the two simdgroups; values a
  thread per dim (tid + 64 i), four keys per step with their weights as a
  float4. The merge now sums blocks in subsets (`qsa_merge_subsets`:
  blocks / 8, at most 1024 / headDim and 64; from the token's block count
  only, so the launch size never changes a bit; subsets added in order;
  M by simd_max): 35 -> 9 us at context 4000, 65 -> 10 at 8000. Kernel
  plus merge alone, float cache, us at context 1000 / 4000 / 8000 (was
  the split kernel at 4000): Qwen3-30B shape 46 / 126 / 270 (777),
  Qwen3-1.7B 39 / 183 / 371 (444), Qwen4 77 / 191 / 320 (775), gpt-oss
  41 / 125 / 249 (1030); context 32 ~20-38 (26-85). Tried: a thread per
  key for every shape (1.7B and gpt-oss faster with 8 lanes per key, the
  8-head shapes slower), q fully in threadgroup memory (v1: 262 at 4000
  on 30B). Close to the old kernels (snapshots of the 72 general-path
  attention settings moved by at most 5.5e-6; MLA, Mamba and reference
  settings unchanged).
  BF16 cache (removed 2026-12-31, kernels in `Archive/`; was `numerics.kvCacheBF16`, default off): keys and values
  stored as BF16 (`scatter_rows_bf16`, round to nearest even,
  `bf16_round` in common.h; the single-sequence paths stage k / v in
  float in `AttentionScratch.kv`, then scatter), read as float by every
  attention kernel (reference, decode, split, matrix: `KV` template
  parameter, `kv_load4`, bf16 simdgroup fragments converted
  element-wise); half the cache memory and of the prefix / pause
  snapshots (`keyRowBytes`). Each kernel on a BF16 cache gives exactly its
  bits on a float cache of the rounded values (tested), batching keeps
  solo bits (`BatchTests.Kernels.bf16Cache`), prefix hits give solo
  tokens. Not faster yet (us at 4000: 30B 142, 1.7B 144, Qwen4 244,
  gpt-oss 146): the kernel is not bandwidth-bound. Against transformers'
  float runs it moves fixture logits by relative RMS 4e-4 to 4e-3 (int4
  MoE fixtures 2.5e-2 / 4e-2: one token's near-tie expert choice flips
  and attention carries it on).
  Fused general-path decode (2026-12-26, `Ops.fusedDecode`; one
  sequence): `linear_fast_multi` (core/linear.metal, `Ops.linears`): up
  to three linears over one x in one dispatch (attention q, k, v), each
  output as linear_fast computes it, used when every part would run
  linear_fast with one weight format; `head_norm_rope`
  (attention/rope.metal, `Ops.headNormRope`): per (row, head) of q and k,
  the per-head RMS norm (if any) as norm_rows, then rope as `rope` (partial,
  interleaved, YaRN factor, longrope set): 4 dispatches -> 1 (not with
  whole-projection norms or without rope). Both bit-identical (tested:
  `FusedKernelTests` multi / head cases, 11 mutations; all 122 snapshots
  unchanged). With the split change, decode step: Qwen3-1.7B 23.5 -> 20.5
  ms, Qwen3-30B-A3B 31.5 -> 26.9, gpt-oss-20b 32.0 -> 30.8, Qwen4 40.6 ->
  38.7, TinyLlama 13.8 -> 13.4. Prefill chunks (>= `Ops.matmulMinRows`) compute the
  same block partials on simdgroup matrices (`qsa_attention_mm`, same
  merge): one simdgroup per token whose 8 rows are query heads of the KV
  head (zero-padded when fewer, octets in turn when more), S = Q K^T
  8 x 64 and O = P V, 4 tokens per threadgroup sharing the key block;
  keys and values loaded straight from the cache (padded to whole key
  blocks); headDim % 8 == 0. Close to the split kernel (Qwen4 logits
  4.6e-5 apart), bit-identical for any chunking of chunks >= 16 tokens
  (tested). Kernel alone, 512 tokens, every group selected: 13.5 -> 3.2
  ms at context 512, 233 -> 43 ms at 4096; attention block 27 -> 16.7 ms
  per layer (the rest is its projections). 8 tokens per threadgroup: no
  faster. DeltaNet recurrence fast path
  (`recurrent/deltanet_fast`, `numerics.deltaNetKernels`;
  `Ops.deltaNetRecurrence`): one simdgroup per state column, rows in
  registers, sums by simd_sum; bit-identical for any chunking (tested).
  Rows per lane are a template parameter: per-lane arrays indexed by a
  runtime count spill to memory (19.3 -> 3.7 ms for 512 tokens; the
  reference takes 45). Qwen4 prefill 111 -> 181 tok/s (208 with the
  attention fix), DeltaNet decode
  18.3 -> 15.6 ms (the rest is its projections and small dispatches).
  The recurrent state is stored column by column ([vHeads, vDim, kDim])
  so each simdgroup reads its column contiguously: decode recurrence
  75 -> 23 us per layer (decode 42.1 -> 40.2 ms). Measured per stage
  (decode, per layer): projections qkv + z + b + a 296 us, out 79 us
  (~170-210 GB/s), recurrence 23 us, the five small kernels ~25 us in
  all. Fused decode kernels `deltanet_ba_gates` (b and a projections +
  gates, one wide dispatch), `deltanet_conv_norm` (conv + state update +
  q/k norm) and `norm_rows_gate` (norm + output gate, every chunk size)
  take a layer from 12 dispatches to 7, bit-identical (tested), but gain
  only ~0.2 ms per token: the small dispatches were not the cost.
  Chunked recurrence (2026-12-24, `recurrent/deltanet_chunked`,
  `numerics.deltaNetChunkFrom` (16) tokens and up; kDim % 8, kDim <=
  128, vDim % 16): groups of 32 tokens per value head as matrix
  products (T = (I + A)^-1 by forward substitution, the WY form of the
  delta rule): `deltanet_chunk_prep` (all groups and heads in parallel,
  tiles to `DeltaNetScratch.chunk`) then `deltanet_chunk_state` (groups
  in order, 16 state columns per threadgroup in threadgroup memory).
  Close to the reference (tested with strong decay too; Qwen4 logits
  pass); groups start at the chunk's first token. 512 tokens at the
  Qwen4 shape: 3.65 -> 1.9 ms (prep 0.72 with full groups read in
  place, state 1.19: it re-reads each group's tiles per column block,
  ~200 MB at ~180 GB/s; 8 or 32 columns are slower). DeltaNet prefill
  16.5 -> 14.85 ms per layer. Its test's Qwen4-shape oracle is the
  per-token fast kernel: the reference takes ~140 ms there and several
  at once trip the GPU watchdog.
- Command buffers (2026-12-24): a step is split into buffers of at most
  `performance.commandBufferTokenLayers` (4096) tokens x layers, at least
  one layer each, at layer starts (`Segment.startsLayer`) and at sync
  points (host action, cross-node all-reduce); buffers between sync
  points follow in queue order (tracked resources), after one they wait
  on the shared event. Decode and speculative steps stay whole; a Qwen4
  512-token chunk is 6 buffers. Bit-identical for every split (tested,
  with the event wait mutation caught). Qwen4 prefill of 2048 tokens
  (median of 3): chunks of 512 256 tok/s unsplit / 240 split (runs
  overlap), 1024 264, 2048 270 (no watchdog). Moonlight: 274 / 290 /
  299. Default maxChunk is 1024 (capped at maxContext). The logits buffer
  starts at 4 rows and grows when a step asks for more
  (`Session.ensureLogitRows`): sized for whole chunks it was most of a
  session (Qwen4, context 4096: 512-token chunks 1529 -> 1048 MB, 1024
  2413 -> 1447, 2048 4181 -> 2245; Moonlight 1024: 694 MB).
  `KernelTuningTests.m1ProBuiltInsArePinned` compares the M1 Pro
  built-ins with `Fixtures/tuning/apple-m1-pro.json` (`m5MaxBuiltInsArePinned`:
  `apple-m5-max.json`): tuning for another chip adds an entry in
  `measured(for:)` rather than changing them.
- Hybrid state: DeltaNet recurrent + conv state and the n-gram conv state
  live in `maxWindow + 1` slots; chunk k reads slot k and writes k + 1
  (`Session.stateIndex`), so decode steps queued past a stop are dropped
  safely. Attention K/V, raw and compressed indexer keys are positional.
- N-gram embedding: looked up on the CPU (`NGramTable`, tokens kept by
  position for the EOS-reset hashes) in a segment host action: the step is
  split into command buffers at the layer before it and the GPU waits on a
  shared event while the CPU reads the (possibly GPU-sampled) ids.
  The table is not resident, so a token's 16 rows (plus their int8
  scales) are mostly cold pages: read in order they cost ~4.5 ms per token
  on M1 Pro (SSD faults one at a time), all while the GPU waits; copied
  concurrently (32 lanes) 2 tokens take ~2 ms instead of ~9. Decode 21.6
  -> 23.3 tok/s. Tried 2026-12-24 and dropped: starting the lookup at
  commit when the CPU already knows the ids (speculative steps), to
  overlap layers 0-1 (~1.1 ms): ~0.5-1 ms less waiting, within the step's
  run-to-run noise. A verify step's CPU-side overhead is now ~3 ms of
  ~52 (encode 0.75, lookup wait ~1.6, commit and wake ~0.4), so deciding
  acceptance on the GPU to queue steps would save ~1 ms: not worth moving
  positions and attention lengths to the GPU.
  Scales beside their rows (2026-12-28; group format
  "int-quantized-inline-scale"): one SSD read per row instead of two.
  Conversions before that keep `shard_K.weight_scale` F32 [rows] beside I8
  [rows, d]; `NGramTable` reads both (by shape), builds before that refuse
  the new layout, and converting an older copy again (`metalchicken convert SRC
  DST` with the same options) moves the scales without requantising and
  clones the rest. Qwen4 on M5 Max, cold rows, one token's lookup: median
  0.66 -> 0.56 ms (a standalone C test had promised 0.70 -> 0.45; the
  difference is not explained); per generated token no reliable gain
  (10.51 / 10.71 -> 10.52 / 10.54 ms), same logits and text. The local
  int4-linears copy has the new layout, int4 the old one. Old files kept in
  `Fixtures/convert/qwen4-split-scales` (ConverterTests).
  Read ahead (2026-12-28; `NGramTable.readAhead`, `Model.nGramReadAhead`,
  same results): new text waited ~64 ms per 512-token chunk for the SSD with
  the GPU idle (already the fastest way to read: up to 256 threads no
  better, madvise(WILLNEED) 434-1533 ms). The scheduler and solo generation
  name the prompt chunk that comes after the step; its rows are read in the
  background once the step's own lookup is done (not beside it: they would
  share the SSD). One chunk ahead only: a row is a 16 KB page, ~130 MB per
  512 tokens. The table keeps its files mapped (a read may outlive the
  model). Qwen4 int4-linears, M5 Max, first token of a new 3500-token
  prompt 2.89 -> 2.54 s (2.43 with the rows in memory; the first chunk
  still waits). When timing prompts use text not seen before, or evict the
  table (msync MS_INVALIDATE): repeated text is ~0.45 s faster.
  `NGramReadAheadTests`: exactly the later chunks' rows, same tokens.
- Steps shared by several sessions, by block (2026-12-28;
  `metalchicken profile DIR [context] --sessions 1,2,4,8`,
  `Model.profileSessions`: lean sessions on texts of their own, continued
  greedily, one token each, no drafts; blocks timed in step order). Qwen4
  int4-linears, M5 Max, context 32, GPU ms per step at 1 / 2 / 4 / 8
  sessions: MoE 2.9 / 4.4 / 7.3 / 11.5, DeltaNet 2.3 / 2.5 / 3.3 / 6.3,
  hyper reads 2.4 / 2.6 / 3.0 / 4.6, attention 1.0 / 1.3 / 1.6 / 2.7, head
  0.8 / 0.8 / 1.0 / 2.1; step 9.6 / 11.7 / 16.3 / 27.7, wall 10.9 / 13.2 /
  18.3 / 30.0 (92 / 152 / 218 / 266 tok/s). MoE is 48% of each further
  session's 2.57 ms: 8 tokens choose ~57 distinct experts of 64 slots, so
  little is shared. The dense blocks share well up to 4 rows, not from 4
  to 8 (the head's 8 rows cost two passes of 4): arithmetic, see the next
  entry.
  Through the app (64-token prompts, 128 tokens each, drafts up to 6
  sessions), total tok/s at 1 / 2 / 3 / 4 / 6 / 8: 122 / 178 / 180 / 198 /
  197 / 229.
- Rows innermost in the decode linears (2026-12-28;
  `performance.linearRowsInside`, macro LIN_ROWS_INSIDE; M5 Max on, off
  elsewhere, not measured there; same bits): linear_fast(_multi) with 2
  outputs per simdgroup and row blocks of 4 or 8 loads every row's x word
  first, then steps through its elements with the rows inside. 8 int4 rows
  ran at 4.4 TFLOPS whatever the outputs per simdgroup or simdgroups per
  threadgroup, and as two blocks of 4: not memory, not x loads. Alone, int4,
  ms at 4 / 8 rows: head 0.91 / 1.97 -> 0.74 / 1.40, 8192 x 2048 0.037 /
  0.071 -> 0.030 / 0.058, 2048 x 4096 0.021 / 0.040 -> 0.017 / 0.029; BF16
  1-23% faster; 1 and 2 rows the same. Only this form gains: x words as
  float xv[R][8] instead of two float4 per row are 3 times slower (step at 8
  sessions 44 ms; spills, presumably), 4 outputs or outputs outside the rows
  slower. The final hyper read before the head now runs once over
  consecutive entries (~0.07 ms at 8). Qwen4 int4-linears at 8 sessions:
  head 2.10 -> 1.47 ms, DeltaNet 6.3 -> 5.6, attention 2.7 -> 2.4, MoE 11.5
  -> 11.8 (not explained), step 27.7 -> 26.0 ms GPU, 270 -> 287 tok/s; at 4
  225 -> 232. Hyper reads have loops of their own (not tried).
  Benchmark the engine's own source, not a copy of the loop.
- Drafts at 3 to 10 sessions (2026-12-28; `speculativeMaxDecoding` on M5
  Max 6 -> 12; M1 Pro stays 2). Qwen4 int4-linears,
  `metalchicken serve`, the same prompts (prose, code, questions) with drafts
  always on and always off, 128 greedy tokens each, counted while every
  session generates, total tok/s off / on: 3 183 / 204, 4 217 / 238, 5 208 /
  224, 6 229 / 249, 7 249 / 268, 8 265 / 283, 9 234 / 257, 10 247 / 268: +7
  to 12% everywhere, same text. An estimate from the one-token profile had
  said a loss at 8. The dips at 5 and 9 are not explained (row blocks of
  up to 8, perhaps). A second run (other prompts, context 600): 10 247 / 268,
  12 272 / 284, 14 292 / 282, 16 307 / 293, without drafts 18 285, 20 290:
  drafts pay up to 12 and cost 3-4% from 14. 20 drafting sessions passed 31.5
  GB wired (stopped by a guard). The scheduler never drafts for more than 16
  (2 rows each of the 32 it keeps beside a chunk).
  Found and fixed there: `Model.makeBatch` cut the scheduler's step rows
  (chunk + 32) to maxContext, so with a shorter context enough prompts
  arriving together trapped (`SchedulerTests.stepsLongerThanTheContext`).
- Second drafts and priorities (2026-12-28; M5 Max only, same tokens): a
  verify entry may be [last, draft, second draft]. The second draft is the
  MTP head run once more on its own output row and first draft, in a small
  command buffer after the step (`Batch.draftAgain`; the cache row it writes
  is written again by the next step). `Entry.moreDrafts` (first
  `secondDraft`) asks for them; up to four since 2026-12-30, below. No more memory:
  a 3-token step uses exactly the 4 recurrent-state copies a drafting
  session has (from, to, after tokens 1 and 2: `Session.stepEntry(
  rollback:)`, `rollBack(tokens:keep:)`, DeltaNet `stateMid2`;
  `Model.maxVerifyTokens`: convolution histories must hold the step's
  tokens; no Mamba2). Constrained requests take one draft; solo
  `generateSpeculative` too.
  Second guess right given the first: code 90%, chat 77, prose 54, French
  55. Which drafts to check (`Serving/DraftPlanner.swift`, the scheduler's
  choice): every request that may draft does each step, and the head's own
  probability of its draft (`token_logprobs` over the draft vocabulary)
  says how good it is. `DraftConfidence` corrects it by how recent drafts of
  like probability did (checked or not; 8 bins, greedy / sampled, first /
  second), as the head is too sure in the middle (second drafts at 70-90%:
  62% right). `DraftPlanner` takes the drafts that make the sum of the logs of
  the requests' expected speeds largest (Tim's decision: fairer; the most
  total tokens per time took prose's only draft to give code a second one:
  prose -37% at 2 sessions for +3% in total). A second draft is made only
  after a first with chance 0.8 (`Entry.moreDraftsFrom`).
  Before that: a running average of each request's recent drafts (committed
  in 47b9384). Telling right from wrong drafts (AUC, 2,844 drafts): 0.89 by
  confidence, 0.69 by the average. Tried on recorded drafts: no drafting for
  3 tokens after a bad one, slower (the next draft is still 58% right).
  Step times by rows are measured, not built in (`StepRunner.
  measureStepTimes`, `Scheduler.prepare`, by ModelService before serving, or
  the first step; `performance.measuresStepTimes`, on for M5 Max, elsewhere
  every draft is checked as before): 1-23 rows in one session, best of two
  (~2 s for Qwen4), then corrected by each decode step (`StepCosts`; that
  part is checked by unit tests only). The log has them. Qwen4 int4-linears,
  M5 Max, ms: 11.6 13.1 14.8 16.3 | 20.6 21.8 23.3 24.9 | 31.4 ... 43.1 (16)
  | 50.5: rows go in blocks of 4 and 8 (the dips at 5 and 9 sessions).
  Total tok/s, mixed texts, greedy, no drafts / one each / average (2 runs) /
  confidence (3 runs, up to 3% apart; the others measured earlier the same
  day): 1 session 88 / 128 / 134 / 135, 2 146 / 195 / 198 / 198, 3 182 / 202 /
  214 / 221, 4 216 / 234 / 229 / 240, 5 207 / 218 / 243 / 248, 6 229 / 238 /
  254 / 261, 8 260 / 268 / 262 / 276, 10 246 / 255 / 279 / 284. Sampled (T 0.7,
  top-p 0.95), average / confidence: 1 128 / 135, 3 209 / 214, 5 245 / 243, 8
  268 / 272. Same text. Which drafts are checked depends on measured times,
  so tests that compare the drafts of two runs set `decodeStepCosts`.
  Priorities (`performance.favouredMaxDecoding` 2; others 0 = never): with
  `favouredMinDecoding` (3) or more decoding, while at most 2 of them have
  the best priority and others are worse, only those draft (second drafts too), also above
  `speculativeMaxDecoding`; equal priorities: as above. One chat with a
  better priority against all equal (three chats each): of 3 sessions +28%
  (each other -34%, total -12%), of 4 +36 (-31, -12), of 5 +49 (-27, -10), of
  8 +51 (-27, -17). Tried first: everybody drafting and the favoured one
  twice: +1 to +9% for it, -7 to -11% for the others.
  Dropped (Tim's decision): favouring likely chats without a priority
  (streamed, no tools or JSON format) the same way. A chat gets 38 tok/s of 8
  sessions anyway, faster than anyone reads, and the others pay ~30% for a
  guess; clients that want it send a priority.
- Up to four drafts from the head (2026-12-30; Qwen4, M5 Max; same tokens):
  since the decode kernels of that day further rows are cheap (8 rows 20 ms, one 12),
  so more guesses pay. The head runs once more on its own output for each
  (`StepRunner.draftOn`; ~0.9 ms for one chat, 1.5 for 8), and goes on after the second
  while its probabilities so far multiply to `goOnFrom` (0.8) or more. Limits by requests
  decoding, in `performance` (M5 Max; others as before: 2 drafts, second ones never):
  `speculativeMaxDecoding` 16 (12), `secondDraftMaxDecoding` 10 (12),
  `thirdDraftMaxDecoding` 5, `headDrafts` 4. A favoured request has all of them.
  `DraftConfidence` keeps third and later drafts apart; a draft is scored only
  if all before it were right.
  Right given all before, draft 1 to 8, %: code 90 87 86 85 84 86 84 85, prose 67 58 56
  54 51 51 51 41.
  Served, total tok/s, at most two up to 12 chats (before) -> now: code alone 181 -> 204,
  prose 136 -> 134, mixed texts 2 / 3 / 4 chats 228 / 286 / 319 -> 246 / 293 / 329; 5 to
  10 chats the same (within 1%), 12 / 14 / 16 425 / 407 / 396 -> 439 / 442 / 443 (one run).
  Four for up to 10 chats: nothing at 6, -1% at 8, -4% at 10 (two runs each). Five to
  seven drafts, or going on from 0.6 or 0.45: no better on code, 1-2% worse on prose, up to
  5% on mixed texts. Only Qwen4 was run. 18 of 20 mutations caught, the others
  only waste time (drafts made that no step has room for; third drafts judged as first).
- Verify steps encoded ahead (2026-12-28; same tokens): `Batch.prepareStep`
  encodes a step without committing it or advancing anything, `commit` runs
  it (it traps if another step was committed since). `generateSpeculative`
  encodes the next verify step while the GPU runs this one, once for each
  outcome of the draft, and drops the wrong one. `idsKnown` (solo speculative
  and `StepRunner`: the CPU wrote the ids, nothing else in flight): the n-gram
  lookup starts at the commit, not when the GPU gets there, and the step stays
  one command buffer. Qwen4 int4-linears, M5 Max, ms per token (3 texts,
  alternating in one process; the same with the n-gram table evicted): 7.30,
  early lookup 7.12, ahead 6.86, both 6.72. `metalchicken generate` 85.5 -> 91.2
  tok/s; `metalchicken serve` (early lookup only) 1 request 143.6 -> 147.4, 4
  requests 230 -> 235. A dropped step must give its command buffers back (a
  queue has 64, and `makeCommandBuffer` waits forever without one): hence the
  autoreleasepool around it; without it the thread sanitizer build hung
  (`SpeculativeTests.droppedStepsGiveTheirBuffersBack`: only that build shows
  it).
  The server's steps (`StepRunner.encodeAhead`; the scheduler knows nothing of
  it): while a step runs, up to `stepsAhead` (4) likely next ones are encoded:
  per entry, how many drafts are kept and how many the scheduler then has
  checked, by how often each came up lately, combinations at least 5% likely.
  The next step uses one only if all its encoding depends on is equal (`Row`:
  session, position, tokens, sampling, ...; state slots), else it is encoded as
  before. Never with token masks (copied while encoding). The head's positions
  are written at the commit (`writeMTPPositions`), as the running step reads
  them. Held steps take at most 32 of the queue's 64 command buffers. Qwen4
  int4-linears, M5 Max, two servers of each build, tok/s at 1 / 2 / 4 requests:
  142.4 / 190.2 / 231.5 -> 146.9 / 191.9 / 234.2, same text; the server's CPU time
  over that run (loading included) 5.2 -> 11.2 s. Decision (Tim): keep it for
  any number of requests, the CPU time is affordable. Steps found ready, with no
  least likelihood: 95 / 83 / 40% (3 requests 23%, 8 19%). Alternating in one
  server had shown more (1 request 137.5 -> 144.8, 2 169.9 -> 189.8): not
  explained, trust the builds. gpt-oss (no drafts, one possible step, always
  ready): 88.3 -> 90.1, 4 requests 196.3 -> 199.3 (one server only).
  `StepsAheadTests`.
- Copied drafts (2026-12-29; same tokens; models without an MTP head):
  `CopiedDrafts` finds the longest earlier match of a request's last tokens
  (prompt and output) and offers what followed it; `CopyConfidence` gives the
  chance of each by match length (learned over all requests), `DraftPlanner`
  picks how many to check, as for the head's drafts. Only where step times are
  measured (M5 Max) or given; off with `--no-speculative`,
  `Scheduler.Config.copiedDrafts` false. `StepRunner.Config.callerDrafts`:
  verify entries without a head. Up to 7 for every model since later that day, 31 on M5 Max (next entries); first 2 with
  DeltaNet / DeltaProduct, 1 with Mamba2.
  Constrained requests take one draft. `metalchicken generate` runs such models
  through a one-session Scheduler. Served on M5 Max, 12 tasks x up to 400 greedy
  tokens, one request, tok/s without -> with (chat / new code / editing code /
  summaries / JSON): Qwen3.5-0.8B 217 -> 236 / 312 / 569 / 349 / 369, Gemma 3
  1B 164 -> 175 / 201 / 922 / 196 / 312, Dory2 int4 77 -> 79 / 86 / 187 / 139 /
  121, gpt-oss 93 -> 94 / 94 / 145 / 115 / 119. Four at once, total: Gemma 442 ->
  612, Dory2 187 -> 205, gpt-oss 182 -> 188: requests that copy gain, others may
  lose (gpt-oss new code 51 -> 44 beside edits 50 -> 62). Same text everywhere.
  Timing the steps delays the first answer after loading (gpt-oss 5.4 -> 7.4 s,
  Dory2 1.9 -> 3.2).
  Since 2026-12-29 they are remembered (`Scheduler.Config.stepTimesDirectory`,
  ~/Library/Caches/MetalChicken/step-times; the app, serve and generate): one
  file per model files, options, tuning, kernels, GPU and system
  (`StepRunner.stepTimesKey`), forgotten once real steps run in under 0.7 of
  them (measured on a busy machine). First answer from the second load on:
  gpt-oss 8.0 -> 4.8 s, Dory2 3.9 -> 1.3, Qwen4 12.5 -> 10.3.
  `CopiedDraftsTests` (45 fixtures); 6 of 8 mutations caught, the others change
  no result (a disallowed draft is dropped again by its mask; a step encoded
  ahead with the wrong state slot is not used).
  Swift 6.4.4 bug found: `var a = x.map { .. }, b = x.map { .. }` as stored
  properties in one declaration gives b the first closure: declare them apart.
- Seven copied drafts with recurrent state, and beside Qwen4's head (2026-12-29;
  same tokens; since 2026-12-30 up to 31 on M5 Max, next entry). `Model.maxVerifyTokens` is 8 elsewhere; `midTokens` (2 or 3) is
  what the kernels keep states inside of. Longer verify steps (`Entry.redo`)
  leave each recurrent layer's inputs (convolution inputs, beta / decay or dt /
  decay, the n-gram convolution's) in buffers of their own
  (`HybridScratch.kept`, `Batch.keptRows`: 24 or 32 rows, once per batch); when only some drafts are
  kept, `Batch.redo` (`BatchRedo.swift`) runs just the convolutions and
  recurrences of the kept tokens again from the untouched `from` slot into
  `mid`, in a command buffer before the next step. No more state copies per
  session. Such entries must lie in a step's first `keptRows` rows, so decoding
  requests go first there. `Batch.settle` before the CPU touches states.
  Beside a head (`Scheduler.offer`; only with step times): per request the
  head's drafts or copied ones, whichever expect more tokens; matches under 9
  tokens do not count (counting all cost chat, new code and JSON 3-7%: the
  head is mostly right there too); no second draft while a copy is checked.
  M5 Max, the 12 tasks above, one request, tok/s chat / new code / editing /
  summaries / JSON, no drafts -> now: Qwen3.5-0.8B 217 -> 235 / 347 / 1176 / 406
  / 382, Dory2 int4 77 -> 79 / 86 / 272 / 161 / 122; Qwen4 int4-linears, head only
  -> now: 142 / 172 / 184 / 161 / 188 -> 142 / 173 / 252 / 161 / 188. Four at
  once, total: Qwen3.5 602 -> 815, Dory2 187 -> 206, Qwen4 213 -> 217 (edits 63 ->
  86, new code 55 -> 51: it waits for the longer steps). Same text everywhere.
  Tests: `CopiedDraftsTests` on every fixture, Qwen4's included, and pauses
  after partly right steps; 6 of 8 mutations caught, the other two change an
  offset that is always 0 today (these entries are in a step's first run).
- Up to 31 copied drafts, and cheaper long checks (2026-12-30; same tokens; Qwen4
  int4-linears on M5 Max, only that model was run). `performance.mostCopiedDrafts` (M5 Max 31,
  others 7); the planner still weighs each against the step times, now measured up to 32
  rows. Evaluated first: matches from 6, 9 or 13 tokens within ~3% (9 stays); editing code with at
  most 7 / 15 / 23 / 31 drafts 319 / 404 / 416 / 424 tok/s, other tasks within 2-3%; replayed, no gain past 31.
  A verify entry must give each row the bits of a step of its own, but the kernels go by row counts
  (9 linears, 16 DeltaNet and whole attention, 24 experts): `Entry.decode` (every verify entry, the
  head's too) and `Ops.decodeView()` run the one-token kernels for any number. Whatever picks a
  kernel by rows must ask them: missed first in the hyper read before the head and MLA's whole attention
  (`longChecksKeepTheBits`: every fixture, up to 32 rows, beside a prompt chunk).
  `encodeAhead` first takes the likeliest outcomes of each request (32 x 32 are possible).
  What made long checks dear, and now does less:
  (1) Greedy sampling launched once per row, each on one core, one after the other (~0.1 ms a row): `Ops.argmax`,
  `core/argmax_split`: all rows in one launch over every core, by `sampleSplitFrom` as the other samplers.
  (2) Tokens that chose the same expert each read it (32 tokens of code: 92 experts for 256 choices per
  layer, 8 tokens 38 for 64): `moe/experts_shared`, `Engine/SharedExperts.swift`, `performance.expertSharedFrom`
  tokens (M5 Max 10, since later that day 3: see "measured from the limit" below; others 0 = never): tiles of an expert
  and up to 4 slots, each word of weights loaded once. The same arithmetic, so experts_fast's bits; int4,
  gated experts only. MoE ms per step at 1 / 8 / 16 / 32 rows 2.93 / 9.87 / 17.4 / 31.2 -> 3.13 / 9.58 / 16.0 / 24.3
  (so not used at 1). Tried: tiles of 8 slots 25.8, 1 output per simdgroup 27.7, on the matrix units with the decode
  tile 22.2 (other bits, and 3.9 at one row). Launches have a fixed number of threadgroups that take turns:
  indirect ones are not allowed on overlapping encoders.
  Served, ms per step of 32 rows 58 -> 47; tok/s before (1) and (2) -> now: editing 424 -> 495, new code 186 ->
  192, fixes 187 -> 195, tests 202 -> 209, porting 218 -> 231, chat 137 -> 140, summaries 151 -> 157, JSON 216 -> 219; four at once,
  per chat, editing 147 -> 172, new code 87 -> 93, the rest +2 to +9%. Same text everywhere. References as before.
  Left in a 32-row step: experts 24 ms, DeltaNet 9 (its recurrence, once per row), hyper reads 4, attention 3, head 2.4,
  the draft head over all rows 2.2 (leaving out its experts: +1% at most, not done).
  Step times measured at load leave out most rows' logits, so long steps look too cheap until real ones correct them.
  Traps: a failed build left an old binary running and gave plausible numbers: check the build before
  timing. Repeating a step to time it moves the recurrent state on (`stateIndex`), which looks like different bits.
  35 of 41 mutations caught; the others change no result.
- Draft models (2026-12-30; Tim's decision: built for any model, for Qwen4 instead of its own head; same tokens;
  guess trees not wanted for now): DFlash2 (incoai/Qwen4-35B-A3B-DFlash2, Apache-2.0, five layers of its own) reads
  rows out of the main model and guesses a whole block, here 7 tokens, in one pass, for every chat that wants some.
  Described by its own config.json (`Config/BlockDraftSpec.swift`: layers read (`target_layer_ids`) and how
  (`target_hidden_reduction`: "none" for one stream, "stream_mean", "next_layer_mix": the input of the next layer's
  mixer), block size, window, convolutions over the block, selector; what it does not know is refused). Nothing in the
  engine names a model: only the instance does ("draft": repo, revision, "config" merged over the draft's; Qwen4's
  published config does not say how its layers are read). A model without one works as before.
  `BlockDraft` (weights, a cache of keys and values per session: the last window, moved when full),
  `BlockDraftOps` (a step ends by adding its rows to the caches; the pass), `BlockDraftSelect` (on the CPU: the best 16
  ids of each row, then a walk where each guess depends on the one before it; sampled guesses use the noise of the
  token's own position), `BatchBlockDraft`, `Kernels/blockdraft`, `include/block_draft.h`. The pass runs decode kernels
  for any number of blocks (`decodeView`), so a guess has the same bits whoever shares it; with kernels picked by rows
  four chats trapped (`sharedPassKeepsTheBits`). The pass runs after the step, for the outcome known by then; meanwhile
  the CPU encodes the next steps and sends the redo of partly kept ones. `DraftPlanner` picks how many guesses are
  checked, of the draft model's or copied ones; step times are always measured with a draft model. Saved
  conversations hold the draft's last window, and name the draft in their identity. The head is not loaded then.
  Files: `metalchicken get NAME` and the app fetch it with the model into <Models>/<instance>/draft (converted to int4
  with fitted scales, 790 -> 405 MB, `Convert/BlockDraftConverter.swift`); `get --draft-only` for a model already
  here; `--draft-model none|DIR` (generate, serve). `Model.load` (`Engine/InstalledDraft.swift`) takes an installed
  draft if its repo and revision are the instance's, and goes on without one it cannot read (a line in the log);
  deleting an instance's last copy deletes it too. The app shows "with draft model" in the model's row, or a button
  to get it (no tests of the window).
  Qwen4 int4-linears, M5 Max, 25 tasks (greedy, no thinking), tok/s of generation with its head -> with the draft:
  new code 193 -> 223, editing 457 -> 500, fixes 196 -> 229, tests 206 -> 266, porting 220 -> 264, chat 141 -> 142,
  summaries 151 -> 162, JSON 220 -> 303; all, prompts included, 93.4 -> 82.4 s, four at once 64.2 -> 57.7 s (each chat's
  speed there: chat 58 -> 56, the others +4 to +24%). Every text the same. First token of 8K / 33K tokens 2.21 / 9.06 -> 2.15 / 8.76 s.
  20.4 GB locked. The pass takes 1.2 ms GPU for one chat, 2.4 for four; a cycle ~18.4 ms, the step 15.5 of it.
  Checked: PyTorch written from the published code (`tools/reference/dflash2_model.py`; fixtures by
  `dflash2_fixtures.py`: four tiny drafts for two models). The real draft along 3,153 tokens of four tasks: the published
  weights give PyTorch's first guess every time and all seven in 99.5%; int4 costs 2% of the tokens kept per step.
  Only the first 95,744 ids are scored (`BlockDraft.defaultVocabulary`; all: 1% slower; 65,536: 5 to 6% fewer tokens
  per step). `BlockDraftTests`, `InstalledDraftTests`, `Qwen4ModelTests.draftRowsFromChunks` (opt-in: the fixtures' layers
  are too narrow for the 16-bit rows of prompt chunks); 39 of 42 mutations caught, the others change no result. Only
  Qwen4 was run.
  Traps: a test that fails under every mutation fails without any: run it unmutated first. Rows of a prompt read in
  chunks and token by token can differ by 10% from the first near-tied expert on (here token 64, beside a key block's edge, which
  looked like a bug): shift the text, or change the chunk, and see whether the place moves.
- Server chunks of 2048 tokens (2026-12-30; Tim's decision; `numerics.serveChunk`, M5 Max, was 512; others 256): since
  chats resume where a reply starts or ends, a larger chunk costs a follow-up nothing by itself. What held it back was the n-gram
  table: a prompt's first chunk waits for its rows, 32,768 cold ones for 2048 tokens. `NGramTable` now says its rows are
  read here and there (madvise MADV_RANDOM: without it macOS reads around each) and takes large lookups with 64
  threads (`inLanes`; Dispatch gives no more than there are cores). First token of text not seen before (medians of 5,
  two runs), at ~1,700 / ~6,800 tokens, ms: chunks of 512 558-627 / 1835-1939 -> 504-540 / 1823-1899, of 2048 726-753 /
  1968-2011 -> 444-477 / 1495-1560.
  Qwen4 int4-linears with the draft model, 512 -> 2048: first token of 2K / 8K / 33K tokens 0.58-0.63 / 2.15-2.19 / 8.7-8.8 ->
  0.47 / 1.76 / 7.5 s; the 25 tasks 82-87 -> 81 s. The price: another chat's reply stops for 0.42-0.46 s per chunk
  (0.13), and (until blocks shared their scratch, next entry) the step's buffers took 1.2 GB more, so fewer chats fit at
  once on this 36 GB Mac. It varies with what is free: freshly loaded, six short chats still ran together; in the
  benchmark's four at once about two did (512 and 1024: three to four): 383-390 -> 304-313 tok/s in all, first
  token 0.17-0.19 -> 1.8-2.0 s. Six chats of 6K tokens passed 31.5 GB wired (512: 30.9; stopped by a guard). The 25 tasks four at
  once 53-57 -> 59-61 s. Replies can differ from those at 512 (10 of 25 did: rounding), not with or without drafts, nor
  with what else runs. Only Qwen4 was run.
  Trap: `withoutActuallyEscaping` around `Thread` blocks traps: a thread may hold its block after it said it was done.
- Blocks share their scratch (2026-12-30; every chip, same bits; `Engine/ScratchPool.swift`): each block kind (hyper read, DeltaNet /
  DeltaProduct / Mamba2, attention, n-gram injection, MLP, MoE) had buffers of its own though they run one after another. Now
  each is planned, then takes its buffers from one set (its k-th largest needs the set's k-th). Not in it: what outlives a block
  or the CPU writes ahead (streams, block outputs, inject logits, the n-gram rows, kept rows, loop scratch, a draft model's rows),
  and MLA attention's (not tried). Buffers may be longer than asked for: never size work by `length`
  (`AttentionScratch.scoreBytes`). New scratch: take `from buffers: BufferSource?` and plan it, or say why not.
  Qwen4 at context 32768, buffers in memory after a long prompt (`mincore`; Metal wires a buffer at first use), chunks of
  512 / 2048: 0.54 / 1.72 GB before, 2048 now 0.92. Chunks of 2048, before -> now: four short chats 305 -> 390 tok/s in all, first token
  1.8 -> 0.16 s (as chunks of 512); the 25 tasks four at once 59-61 -> 54 s, one at a time 81 -> 80; every text the same.
  `ScratchPoolTests`: own, shared, and with junk in the whole set before every piece of work (`Batch.scratchJunk`), on every
  fixture; the same on the real Qwen4 by hand (chunks of 2048 and decode steps). 3 of 3 mutations caught. Only Qwen4 was run.
  Traps: a guard that stops a script must stop its children too (a test process went on to 33.7 GB); junk copied in 64 KB
  pieces fills memory with encoded launches on a real model (use 64 MB).
- The GPU waits less between steps (2026-12-30; learnt from Splash; same bits). (1) `Batch.startStep`: a served step goes to the
  GPU in pieces while the rest is encoded, `performance.startLayers` layers (M5 Max 2, others 0 = whole steps: not measured), then
  four times as many, then the rest; the n-gram lookup starts when it is reached. More command buffers cost the GPU nothing measurable.
  (2) With a draft model its pass is sent right behind the step (`StepRunner.draftsEarly`, every chip), before anyone knows which guesses
  were right: `draft_follow` (`blockdraft/follow.metal`) counts them as the runner does and fills in the ids, the positions and the tables of where
  the blocks' rows lie in the caches (`Ops.draftTables`: buffers now, not setBytes; the kernels that read them are the same). A request that ends
  with the step has guessed for nothing. (3) With both, no steps are encoded ahead (`stepsAhead` 0): it gained nothing more and took 5 times
  the CPU time. Models without a draft model keep 4.
  Qwen4 int4-linears with its draft model, idle GPU time per cycle at 1 / 2 / 4 chats, ms: whole steps, none ahead 1.46 / 1.63 / 1.90 -> pieces 0.91 /
  1.02 / 1.23 -> both 0.59 / 0.72 / 0.90 (4 whole steps ahead, as before: 1.83 with one chat); ms per token at 1 chat 3.93 -> 3.64. Served: short
  prompts 240 -> 255 tok/s, four at once 383 -> 388; the 25 tasks 80 -> 76 s, four at once 54 -> 49; first token of 2K / 8K / 33K tokens 0.48 / 1.76 / 7.5 ->
  0.46 / 1.70 / 7.1 s; every text the same. Only Qwen4 was run. What is left and what was not built: `TODO.md`.
  `StepsAheadTests.piecesKeepTheBits` (every fixture), `BlockDraftTests.earlyGuessesAreTheSame` / `followsAStep`; 9 of 9 mistakes in the kernel caught.
- Experts in generation steps, measured from the limit (2026-12-30; same bits). The limit is reading each chosen expert once
  (a kernel that only reads, on recorded choices: ~410 GB/s). Both products of a Qwen4 layer, us at 1 / 2 / 4 / 8 / 16 / 32 rows of one text:
  only reading 38 / 56 / 87 / 159 / 276 / - (not the limit from 16 rows on: see "Experts at 16 rows"), before 43 / 64 / 109 / 206 / 375 / 721 (per token), now 43 / 63 / 99 / 180 / 284 / 471. Reading an
  expert again for every token that chose it costs almost nothing by itself (165 for 159: the caches). Without unpacking the
  weights and without the rows the products take 6% less, so number formats are not the way; tiles of 8 rows on the matrix units: 53 / 73 / 113 / 200.
  (1) `moe/experts_shared`, from 3 rows (`expertSharedFrom`, was 10): each threadgroup looks for its own tile (a lane per token),
  so no launch sorts the slots first; a simdgroup computes 2 to 16 outputs one after another (`sharedRuns`): longer stretches of memory, fewer
  threadgroups that find nothing. How fast that search is matters: slots one by one, 8 rows took 194 instead of 182.
  (2) `moe/router_rank` (replaced 2026-12-31 by `router_lanes`; every chip, up to 256 experts without groups): all experts ranked at once, not picked one after
  another: 12.6 -> 6.2 us per layer at any number of rows.
  Dropped: the shared expert beside the router and the choice, which leave the memory idle: 9 us per layer slower (alone it is a wait of 17 + 11 us).
  Qwen4 int4-linears, experts in ms per step of 1 / 2 / 3 / 8 / 16 / 32 rows 2.93 / 4.04 / 5.17 / 9.62 / 14.1 / 22.1 -> 2.77 / 3.88 / 4.94 / 8.50 / 12.9 / 20.9 (Splash
  3.3 / 4.3 / 5.0 / 8.0 / 10.4). Served: short prompts 255 -> 280 tok/s, four at once 388 -> 392; the 25 tasks 76 -> 74.5 s, four at once
  49 -> 47.4; every text the same. Only Qwen4 was run. 20 of 24 mutations caught, the others change no result. Left: ~20 us per layer above
  reading, partly the wait between the two products (Splash hides it: one launch, down pieces waiting for theirs).
  Traps: the fixtures' experts are 8 at most and their choices 2 or so: test with `topK` 8 what real models do. A failed build in a copy ran the
  tests of the build before.
- Hyper-connection reads of generation steps, measured from the limit (2026-12-31, M5 Max; `hyper/hyper_decode`,
  `decode_walk_scaled` in `include/decode.h`). The limit is reading 8.4 MB of BF16 weights per read, 81 reads a step: 21.2 us each, 1.7 ms a
  step; Splash's are 8-bit, half of that. The products take 5.5 to 7 us with the weights in the cache, so arithmetic is not it.
  Before: norm 6 + down 14 + up 16 us, one after the other, whatever the rows. Now two stages: a stream's norm is one factor, so the down
  product runs beside the norm on streams not scaled yet (a part per stream) and the up kernel scales the parts; it also writes the streams, which
  both of the first stage read. An activation's power of two is found for every 64 values of k while loading: measuring the whole run
  first held the weights back by 5 us. Per read, alone, at 1 / 8 / 16 rows 35.5 / 36.0 / 36.7 -> 29.0 / 30.2 / 32.2.
  In real steps (profiler) ms per step of 1 / 3 / 8 / 16 rows 3.07 / 3.17 / 3.20 / 3.25 -> 2.71 / 2.85 / 2.95 / 3.04 (Splash 2.1 / 2.2 / 2.2 / 2.4); the 25 tasks 74.5 -> 72.7 s.
  Left: ~6 us per read above two launches and the reading, some of it a cache full of what the block before wrote (2 to 4 us). Less than
  ~1.9 ms a step takes smaller weights (8-bit, tried 2026-12-28 and dropped: KL 0.016, loss +1%).
  No help: reading the next matrix ahead (0.5 us at best), its cache lines asked for first (slower), more runs, pages touched beforehand (address
  translation is not the cost). The other decode linears with a power per 64 values: slower (DeltaNet 3.31 -> 3.56 ms), so they keep `decode_walk`.
  Other bits than before: against the kernels before, read 8 tokens at a time (10 texts, 640 positions) KL under 1e-5, every top token the same; 2 of 25
  replies part at a near-tie. References met (2.7e-5 to 5.6e-5). Only Qwen4 was run. 21 of 25 mutations caught, the others change no result.
  Traps: loops over the number of streams (or a test for it) in the up kernel took back all of the gain, 5 us: always four, missing ones with factor
  0. The prototype on the bench had four fixed: bench the engine's own source before believing a gain. The repeated stream is stored again,
  so it needs the last one's `old` too: only fixtures with fewer than four streams show it.
- DeltaNet in generation steps, measured from the limit (2026-12-31, M5 Max; same bits, every chip, not timed on M1 Pro). The limits, us per layer
  of Qwen4: reading qkv / z / out 23.5 / 12.9 / 12.8, reading and writing the state (4 MB) 9.7, all of it at once 54.5 (1.64 ms a step). Before, at 1 / 8 / 16
  tokens 86 / 115 / 172, now 84 / 92 / 130. Two kernels were still M1 Pro code and went through the tokens one after another:
  (1) `deltanet_conv_norm`: a simdgroup per token and block of channels, not one for all tokens (64 simdgroups for 32 cores): 6.9 / 18.7 / 32.1 -> 6.6 / 4.7 / 5.2 us.
  (2) `deltanet_recurrent_fast`: two state columns per simdgroup share k and q, the next token's inputs are loaded early, and head sizes of whole
  lanes have kernels of their own (`_whole`: checking at run time cost 1 to 3 us): 10.3 / 18.2 / 31.6 -> 11.2 / 13.5 / 20.6 us. ~0.65 us per token over moving the state is left.
  (3) z beside qkv, not beside the convolution. The recurrences redone after partly kept guesses (`Batch.redo`) use the same kernels: 1.21 -> 0.90 ms.
  In real steps (profiler) ms per step of 1 / 3 / 8 / 16 / 32 rows 2.56 / 2.81 / 3.37 / 5.03 / 8.95 -> 2.49 / 2.55 / 2.68 / 3.78 / 6.52 (Splash 3.2 / 3.4 / 3.4 / 3.5). The 25 tasks
  72.7 -> 70.4 s, four at once 47.0 -> 46.0; every text the same. Only Qwen4 was run. 23 of 25 mutations caught, the others change no result.
  No help: four columns, four neighbouring rows per lane (also other bits), more simdgroups per threadgroup; for the large products 32 runs of k (2 us alone,
  nothing in the block), 16 rows sharing one read of the weights (slower: the caches share it already, 16 rows wait for the matrix units).
  Splash never moves the state for guesses: each row's query is changed so that all read the old state in one product, and the next step
  moves it for the kept ones. Not for us: a row's bits would depend on where its step began.
- Attention in generation steps, measured from the limit (2026-12-31, M5 Max; `attention/attend_step`, `merge_step`, `indexer_step`,
  `include/attend_step.h`, `Engine/StepAttention.swift`). The limit, us per Qwen4 layer at 350 / 4,000 / 12,000 tokens of context: reading the
  weights and what a token sees of the cache 45 / 78 / 151. Before, at 8 rows, 129 / 291 / 607: M1 Pro kernels, a threadgroup per block of 64 keys and token.
  Now a row's groups of 4 keys (its picks, or all from the window's start) are cut into slices, whose length depends only on that row's own number of
  groups (`step_slice_groups`), so its bits do not depend on the step. A slice and KV head is one threadgroup on the matrix units (scores and output;
  16-bit halves hi + lo, float32 accuracy whatever `tensorHalves` says: 1.5e-6; one half would save ~4 us at 2e-4); `qsa_merge_step` adds the slices in
  order and applies the output gate. The indexer's scores run on the matrix units too, and its choice is written as a list (`qsa_select_step`), so nothing
  walks keys that were not picked. Launches: q, k, v and the index projections side by side, then norms and ropes, then scores, choice, attend, merge.
  Whole block, us per layer at 1 / 3 / 8 / 16 / 31 rows: context 350 72 / 77 / 81 / 116 / 194, 4,000 122 / 140 / 194 / 259 / 408, 12,000 129 / 146 / 197 / 266 / 420.
  In real steps after short prompts (profiler) ms per step of 1 / 3 / 8 / 16 / 32 rows 1.17 / 1.32 / 1.33 / 1.65 / 2.57 -> 0.83 / 0.86 / 0.89 / 1.25 / 2.02 (Splash 1.1 /
  1.2 / 1.2 / 1.2).
  When: `decodeKernels` `.tensor`, heads of 64, 128 or 256 in eights per KV head, float32 cache, indexer groups of 4 (`takesStepAttention`); else as
  before. Also prompt pieces under `matmulMinRows`. The draft model's pass too, since its cache is
  float32 ("The draft model's cache in float32", below).
  Predictions against the kernels before (read 8 tokens at a time, 10 texts): KL 0.00007 after 512 tokens (one text), 0.00000 after 4,096 and 12,032, there
  every top token the same. References met (2.7e-5 to 5.4e-5); 1 of 25 replies parts at a near-tie. Only Qwen4 was run.
  Fixture `synthetic-qwen4-wide` (heads of 64: the other Qwen4 fixtures are too narrow for these kernels). `StepAttentionTests`: 41 of 46 mutations
  caught, the others give equally right results.
  No help: launching q / k / v beside the indexer's chain with barriers per buffer.
  Traps: a head's power of two must be undone by the lane that knows it (other rows' factors gave errors of 1.3); places a token cannot see must load
  a key that it does see, for a weight of 0 times infinity is not 0.
- Experts at 16 rows, measured from the limit again (2026-12-31, M5 Max; same bits; `moe/experts_shared`). Both products of a Qwen4 layer, us at 1 / 4 / 8 / 16 / 32
  rows of one text (8 / 19 / 37 / 56 / 76 different experts): only reading each expert once, with the tiles listed beforehand, 36 / 84 / 175 / 255 / 350; before
  44 / 100 / 183 / 284 / 472, now 44 / 99 / 179 / 280 / 459. Up to 8 rows memory is the limit, from 16 on also the arithmetic (unpacking, loading rows and
  multiplying each cost 20 to 40 us there that hide behind the reading below). Changed: 4-bit values are put together as halves (`shared_value`, exact), and down
  outputs come in runs of 4 below 12 rows (was 2; gate / up stays at 2; 4 and 8 from 12 rows).
  In real steps (profiler) ms per step of 8 / 16 / 32 rows 8.49 / 12.95 / 20.88 -> 8.27 / 12.75 / 20.33, 1 to 3 rows as before. The 25 replies are the same, alone and four at once;
  references met as before. Only Qwen4 was run. 6 of 6 mutations caught.
  No help: tiles sorted beforehand by a launch of their own (saves 7 us, costs 6), both products in one launch (slower from 16 rows), activations read once for several outputs
  (up to 3 times slower: registers), an output per lane with rows shared by the lanes (slower), tiles of 2, 3 or 8 rows, other group sizes, a table for the
  4-bit values, matrix units (49 / 108 / 190 / 289 / 413: worth it at 32 rows only, and one row must have the same bits in every step).
  Around the products: router 7, choice 9.5, shared expert 3, sum 3 us per layer, about as much as Splash.
  Splash on the same choices (2027-01-01: its own, recorded, given to our whole expert stage), ms a step, Splash : ours: 8 rows 8.13 : 7.80, 16 rows 10.50 : 11.65, so 1.15 ms are between us there. The rest of what
  the tables show is not the text (the prompt is the same) but the rows: its 16 are a tree of guesses, 7 of them alternatives for a place another row has, and choose 45 different experts; ours are 16 consecutive tokens (52). Splash gains its 1.15 ms by taking other kernels for experts that 3 or more rows chose, with rows in 16 bits: a row's bits then depend on its step.
  Trap: a single timing can be 20% off (121 us once, 99 in nine repeats): repeat before believing or dropping a variant.
- The draft model's cache in float32, and an archive for kernels nothing runs (2026-12-31; Tim's decision: moved to `Archive/`,
  not deleted, and no longer tested). The draft's keys and values were BF16, so on M5 Max its pass ran M1 Pro kernels; now it takes the
  step attention. Same guesses; pass of 1 / 4 chats 1.14 / 2.57 -> 1.10 / 2.56 ms after 350 tokens, 1.27 / 3.15 -> 1.24 / 2.98 after 3,000. The price:
  its cache takes twice the memory (22 -> 44 MB per served chat), in saved conversations too. The 25 replies are the same, alone and four at once;
  references met as before. Only Qwen4 was run. Kernels 459 -> 382.
  Archived: general attention over a BF16 cache (nothing used it any more; `numerics.kvCacheBF16` is gone and an error in a tuning file), the
  first split-key products (`performance.attentionSplitSimdgroups` with them), 4-bit hyper-connections (refused at load), the early drafts. Head sizes
  `attention/decode` does not take (not a multiple of 4, or over 256; no model here) run the reference kernel in generation steps, one session at a time.
  Kernels keep their `KV` template parameter, so that the archived instantiations fit.
  Draft fixtures `qwen4-wide` and `llama-wide` (heads of 64: the others are too narrow for the step attention).
- Attention caches of split rows (2026-12-31, M5 Max; same bits; `AttentionCache.split`, `Ops.splitsCache`). The limit of prompt attention
  (`qsa_attend`) is reading the cache: with every key in the GPU's caches a layer's kernel takes 3.9 ms at 16,000 tokens of context, before 7.1. It
  read float32 and used halves. Now a position's keys (and values) are stored as `[rounded to halves | what that left]`, in the same bytes, so that
  growing, pauses and saved files need no change: prompt chunks read only the first part of each row, generation steps both (they split while
  loading before). `scatter_rows_split` writes them. Values are loaded 32 keys at a time instead of 16.
  When: only where every kernel that can meet the cache reads it so: chunks on `attend_tensor` (`tensorHalves` 1) from `matmulMinRows` on, and
  step attention below. Other settings, head shapes and the draft model's cache keep float32; other kernels refuse split caches (preconditions). A new
  kernel over the cache must handle both, or `splitsCache` must say no.
  `qsa_attend`, all 10 layers of Qwen4, ms per 2048-token chunk after 0 / 2K / 16K tokens: 15.5 / 36.5 / 71 -> 10 / 24.5 / 39.5 (Splash, 8-bit cache: 8.4 / 19.6 /
  24.0). Whole chunk 372 / 396-400 / 444 -> 368 / 382 / 411. Served, first token of 2K / 8K / 33K tokens 0.47 / 1.73 / 7.27 -> 0.46 / 1.69 / 6.88 s. Generation steps as
  before; the 25 replies the same, alone and four at once; references as before. Only Qwen4 was run.
  `SplitCacheTests` (every fixture; growth, pauses, files, drafts): 24 of 24 mutations caught.
  No help: each key loaded once per tile (registers), relaxed maths, picks read ahead (~1 ms), four runs of values ahead.
  Left: with both halves gone 1 byte per value is all that would shrink the reading further (Splash's 8-bit cache; costs accuracy).
- Activations and attention in 8 bits (2026-12-31; Tim's decision: the default; M5 Max `numerics.activationBits` and `attentionBits` 8, others 16; only with
  `tensorHalves` 1; back with {"numerics": {"activationBits": 16, "attentionBits": 16}} in the machine's tuning file, full accuracy with `tensorHalves` 2). The matrix
  units multiply int8 by int8 about twice as fast as halves, exactly, into int32.
  Activations (`include/int8.h`, `core/linear_int8`, `moe/experts_int8`): int4 products of prompt chunks of 64 rows and more, from 512 outputs, and the experts: codes with a
  scale per 64 values (an expert's h: per 32), each 32 values of k scaled as floats. Routers, gates and BF16 products keep halves. The codes are made once
  from the split rows (`SplitRows.codes`, `Ops.int8Rows`).
  Attention (`AttentionCache.format` .codes, `attention/codes`, `attend_int8`, `attend_step`'s `_codes`): keys and values are stored as codes with a scale per
  position, KV head and part (`scales`), so generation steps read rounded ones too; queries and softmax weights are codes in prompt chunks only (a value's scale goes
  into its weight, so the product needs none per key). A quarter of the cache's memory (32K tokens of Qwen4: 1.3 -> 0.3 GB), of saved chats too. Used where split rows
  were (`Ops.cacheFormat`: also heads of 64 to 256 without an indexer); draft models' caches stay float32.
  Qwen4 int4-linears, ms per chunk of 512 / 2048 tokens and of 2048 after 2K / 16K: 113 / 367 / 383 / 412 -> 106 / 326 / 338 / 360 (activations alone 103 / 329 / 345 / 375). Of
  2048: large linears 109 -> 86, expert products 116 -> 100, attention's kernel after 0 tokens 10.9 -> 6.8. Generation steps as before.
  Quality from full accuracy (32 texts, read after 2,048 and 12,288 tokens; KL in nats, 16 -> 8 bits): chunks 0.0051 -> 0.0087 and 0.0060 -> 0.0114, steps 0.0050 -> 0.0087 and
  0.0072 -> 0.0092; loss changes -0.013 to +0.007, within two standard errors. Twice the distance, then, but no measurably worse predictions. Draft guesses are kept as often (70%).
  20 of 25 replies differ from those at 16 bits; the same with and without drafts, alone and four at once. References (at `tensorHalves` 2) as before. Only Qwen4 was run.
  `Int8ActivationTests`, `Int8AttentionTests`: 42 of 42 mutations in the kernels caught, 8 of 11 in Swift (the others change no result).
  Traps: every fixture test passed while the second and later prompts of a step read the wrong queries (a row's offset in the 16-bit rows' length); the 25 replies four at once
  showed it. A batch test needs steps whose chunks share a launch: two or more of one class of rows. A test that compares two runs of the same wrong code passes: compare with
  another format too (`closeToSixteenBits`). Device pointers in an array inside a kernel stay in memory: a quarter slower.
- Hyper-connections in 8 bits (2026-12-31; Tim's decision; `numerics.hyperBits`, M5 Max 8, others 16; only with `tensorHalves` 1; `include/hyper_codes.h`,
  `hyper/hyper_int8`, `Engine/HyperCodes.swift`; learnt from Splash). Both projections of every read as int8 with a BF16 scale per 64 values of a row, made from the
  BF16 weights when a model is loaded: no file changes, +350 MB (the BF16 ones stay mapped and locked) and +1 s of loading (10 s; half of it kernels, half the
  weights). To save that memory a converter would have to store them: not done.
  Prompt chunks also hold the streams in BF16 between the blocks (`HybridScratch.streams16`) and multiply the normed values as codes. `streams` (float32) are up to
  date only after `flushStreams`: head, MTP head (and the n-gram injection until the entry on it below); a draft model that reads the streams gets them from `capture`. A run is narrow or not for a
  whole step (`takesInt8Hyper`, by its class of rows). Steps (`HyperWalk<DecodeInt8>`): the weights only; one row and many have the same bits.
  Qwen4 int4-linears, reads in ms per chunk of 512 / 2048 tokens 19.0 / 72.6 -> 11.7 / 43.2 (Splash's 8-bit mode 45 at 2048); whole chunk 105.5 / 325.5 -> 97.7 / 297.8, after 2K /
  16K 337 / 358 -> 310 / 332. Per step of 1 / 3 / 8 / 16 / 32 rows 2.62 / 2.79 / 2.90 / 2.99 / 3.84 -> 1.90 / 2.12 / 2.26 / 2.36 / 3.18 (Splash 2.1 / 2.2 / 2.2 / 2.4).
  Quality from full accuracy (32 texts, read after 2,048 and 12,288 tokens; KL, 16 -> 8 bits here, the rest in 8 bits both times): chunks 0.0087 -> 0.0123 and 0.0114 -> 0.0194,
  steps 0.0087 -> 0.0116 and 0.0092 -> 0.0131. Loss from full accuracy -0.002 to +0.009, within a standard error each; against 16 bits -0.001 to +0.014 (one of
  four at two standard errors): further away again, but no clear loss. The trial of 2026-12-28 below (+1%) had fewer texts. 20 of 25 replies differ from those at 16 bits;
  alone, four at once and without drafts they are the same. References (at `tensorHalves` 2) as before. Only Qwen4 was run.
  No help: writing the streams every second block only (Splash does); tiles in the order of the lanes that load them.
  Traps: the step's walk with the weights in members of a policy struct took 27 us per read, written out 22. The streams widened again after the last block's write lost it: only a draft
  that reads the last layer shows that (`draftReadsTheStreams`). `Int8HyperTests`: 40 of 43 mutations in the kernels caught, 13 of 17 in Swift (the others change no result).
- The steps around the experts (2026-12-31; choosing and lists: every chip, same bits, not timed on M1 Pro; the sum: M5 Max, with 8-bit activations and
  hyper-connections). (1) `moe/router_lanes`: one simdgroup per token holds every score in registers (8, 16 or 32 per lane: up to 1024 experts without groups);
  replaces `router_rank` and `router_select_flat` (in `Archive/`). (2) `moe/worklist`: a bit per expert and token first, then tiles and slots from the bits: no kernel looks
  through all slots for an expert's own. A token's choices must be distinct and sorted, whatever the scores (NaN, -infinity). (3) The experts' outputs are int8 with a
  BF16 scale per 32 values (`moe_down_codes_int4`, `include/expert_sum.h`), and where the next thing is a hyper-connection read in 8 bits it adds them up itself
  (`hc_norm_experts`, the last run of the step; `MoEFFN.leavesSum`, `ExpertSum`), as the sum is all memory traffic: no float32 row per token written and read again. Else
  `moe_combine_codes` (n-gram layer or head next, other streams, latent or separate shared experts): the same bits. What the read needs (codes, scales, slotRow, weights,
  sharedGate) is not in the blocks' shared scratch.
  Alone, us per Qwen4 layer at 512 / 2048 tokens: choice and lists 57 / 181 -> 15 / 33, sum and norm 154 / 545 -> 75 / 351. In the model, ms per chunk of 2048: router product 2.9, choice 5.0 -> 0.8,
  lists 2.8 -> 0.9, sum 9.0 -> 3.2: ~20 -> 7.9 (Splash 12.5). Whole chunk of 512 / 1024 / 2048 tokens 97.7 / 162.9 / 297.8 -> 93.9 / 154.3 / 281.8, of 2048 after 2K / 16K 310 / 332 -> 293 / 315.
  Generation steps as before (their choice of experts is faster alone, not measurably in a step).
  Quality from full accuracy (32 texts, after 2,048 and 12,288 tokens; KL before -> now): chunks 0.0123 -> 0.0121 and 0.0194 -> 0.0170, steps 0.0116 -> 0.0120 and 0.0131 -> 0.0132, loss changes
  within a standard error: no measurable difference. With 16 bits everywhere the 25 replies are those of before the 8-bit work; in 8 bits 9 of 25 differ from the build before, none
  between alone, four at once and without drafts. References as before. Only Qwen4 was run.
  No help: the choice without the reference's bits (saves 0.4 ms per chunk). A scale's place by row instead of by segment: faster alone, not tried in the model.
  Traps: loading a token's choices one by one, or testing each lane's mask while adding up, cost 9 us per layer. The first test ran on a fixture with float experts and never launched the new kernel:
  check `pipelineNames`. 25 of 27 mutations in the kernels caught (the others change no result here), 13 of 13 in Swift.
- Large linears of prompt chunks in 8 bits, measured from the limit (2026-12-31, M5 Max; `int8_walk` in `include/int8.h`, `core/linear_int8`). Alone, 2048 rows x 2048 -> 8192: the
  matrix units' products without anything else 92.6 TFLOPS, ours 66.7, now 73.0. Memory is not it (all operands cached: 77): the time goes to unpacking the 4-bit weights and to scaling the
  int32 sums every 32 values of k. (1) One product over 32 values of k (even and odd nibbles side by side), not two over 16. (2) The sums' two scales applied one after the other, not
  multiplied first: 32 fewer registers. (3) 32-bit offsets, operands written by component. (4) Four tiles side by side per threadgroup. Rounding differs by 9e-8 from before; a row's bits
  depend on nothing else. (5) The gates before the output projections write its codes at once (`deltanet_gate_codes_*`, `qsa_gate_codes_*`, `int8_store`; `Ops.rowsTarget` decides), not
  16-bit rows that `int8_rows` reads again.
  Qwen4 int4-linears, all large linears in ms per chunk of 2048 tokens 85.6 -> 74.2 (Splash 71), DeltaNet as a whole 94 -> 84, attention 34 -> 30. Whole chunk of 512 / 1024 / 2048 tokens
  93.9 / 154.3 / 281.8 -> 91.4 / 148.8 / 271.5, of 2048 after 2K / 16K 293 / 315 -> 283 / 307. Generation steps as before.
  Quality from full accuracy (32 texts, after 2,048 and 12,288 tokens; KL before -> now): chunks 0.0121 -> 0.0113 and 0.0170 -> 0.0161, steps 0.0120 -> 0.0113 and 0.0132 -> 0.0129. One loss change of
  four was two standard errors (+0.024 +- 0.011, 512 steps); at other places of the same texts with 2,560 steps -0.005 +- 0.005 (before: +0.003 +- 0.004): noise. 10 of 25 replies differ from the build
  before, none between alone, four at once and without drafts. References as before. Only Qwen4 was run.
  No help: loading ahead, codes or weights in tile order, scales as halves, other ways to unpack, one activation scale per 64 values with the weights' applied per 32, 8-row tiles. The same
  loop in the hyper-connections' products: down the same, up + mix 13% slower (left as it was). The experts' products do not change with it.
  The weights in 8 bits too, for memory: next entry.
  Traps: the prototype was 10% faster than the same loop in the engine's source until (3): bench the engine's own source. Differences of the first k launches moved 1 to 3 ms between neighbours from run to
  run: compare blocks, not launches. 29 of 31 mutations caught, the others change no result.
- Large linears with 8-bit weights, for 1.3 GB (2026-12-31; Tim's decision; `numerics.linearCodesMB`, the most they may take for a model: M5 Max 2048, others 0 = never; only where the
  activations are in 8 bits; `core/linear_codes`, `Engine/LinearCodes.swift`). When a model is loaded, its int4 linears of attention, DeltaNet and dense MLPs (from 512 outputs, whole tiles of 32,
  inputs in whole 64s) get an int8 form beside the int4 one, with a BF16 scale per 64 values, in the order the lanes load them. All or none, by the limit, so what runs depends on the model alone; a
  matrix that several layers read (loops) has one. Only products that were in 8 bits take them (`usesInt8`); generation steps keep the int4 weights, half the bytes. Locked and unlocked with the files, and
  checked against free memory once made.
  64 values of k are summed in the matrix units before any scale: 73 -> 93 TFLOPS (2048 rows x 2048 -> 8192), their limit; 512 rows 71 -> 86, 64 rows 56 -> 51. Bytes with int4's scales gain nothing.
  The scale is fitted: of the 96 BF16 values from the smallest that holds the group's largest value, the one with the least squared error, from how often each 4-bit value occurs (measured with float32 scales on the
  real weights: ~0.4% of their size, 2 to 3 times less squared error than the largest value's own scale).
  Qwen4 int4-linears, all large linears in ms per chunk of 2048 tokens 74 -> 59 (Splash 71), whole chunk of 512 / 1024 / 2048 tokens 91.3 / 148.8 / 271.2 -> 87.8 / 141.3 / 254.8, of 2048 after 2K / 16K
  281 / 303 -> 267 / 289. Loading 9.5 -> 10.6 s. Wired after loading 24.8 -> 26.2 GB; most seen with four chats at once 30.0 (the guard is at 31.5). Generation steps as before.
  Quality from full accuracy (32 texts, after 2,048 and 12,288 tokens; KL before -> now): chunks 0.0113 -> 0.0110 and 0.0161 -> 0.0153, steps 0.0113 -> 0.0131 and 0.0129 -> 0.0139. The same top token came
  out less often in these 512 steps (97.1 -> 94.3%); over 2,560 it did not (95.7 -> 95.6%, KL 0.0165 -> 0.0166, loss -0.0006 +- 0.004): noise. 9 of 25 replies differ from the build before, none between
  alone, four at once and without drafts. References (at `tensorHalves` 2) as before. Only Qwen4 was run.
  Trap: float32 scales took half of the gain (84 TFLOPS): they fill twice the registers while the products run. Bench the engine's own source: the prototype had BF16.
  `LinearCodesTests`: 23 of 23 mutations in the kernel caught, 23 of 24 in Swift (the other locks memory twice).
- The rest of DeltaNet in prompt chunks, measured from the limit (2026-12-31, M5 Max; `recurrent/deltanet_tensor_prep`, `deltanet_tensor`, `deltanet_gate_tensor` (`deltanet_gate_blocks`),
  `include/deltanet_tensor.h`, `narrowDeltaNet` in `Engine/TensorDeltaNet.swift`; Splash's figures and rows in 16 bits were the lead). Everything but the large linears, per layer: the recurrence's
  products alone are ~4 of 30 layers' 12.4 ms, the rest was memory (290 MB per layer at 2048 tokens) and waiting for it.
  (1) v is convolved by the prep kernel, which reads the rows in order, and stored as halves in the order the scan loads them (a power of two per token and 128 values): in the scan, column by
  column, it took 5.3 of 12.4 ms. Every setting; with two products as two halves. (2) Where a layer's three large products run in 8 bits (`usesNarrowDeltaNet`: chunks of 64 tokens and more), qkv, z and
  the recurrence's outputs are halves (`linear_codes_half`, `linear_int8_int4_half`; 65504 at most), the outputs by blocks of 16 tokens, so a lane stores four at once; the gate reads them so, a
  launch per sequence. Else float32 as before.
  Qwen4 int4-linears, ms per chunk of 512 / 2048 tokens 7.8 / 25.8 -> 6.3 / 19.4 (Splash 19.1 at 2048): of 2048 prep 6.4 -> 7.7, scan 12.8 -> 6.6, gate 4.8 -> 3.4, the small linears b and a ~1.7.
  Whole chunk of 512 / 1024 / 2048 tokens 87.8 / 141.3 / 254.8 -> 86.4 / 137.5 / 248.8, of 2048 after 2K / 16K 267 / 289 -> 261 / 282. Generation steps run other kernels.
  Quality from full accuracy (32 texts, after 2,048 and 12,288 tokens; KL before -> now): chunks 0.0110 -> 0.0137 and 0.0153 -> 0.0166, steps 0.0131 -> 0.0106 and 0.0139 -> 0.0131, loss changes +0.0037 +- 0.0037,
  +0.0009 +- 0.010, +0.0085 +- 0.010, -0.0044 +- 0.014 (chunks, then steps): within about a standard error, no measurable difference. (The reference, two products, was made with this build: v's halves are in it too.)
  20 of 25 replies differ from the build before, none between alone, four at once and without drafts. References (at `tensorHalves` 2) as before. Only Qwen4 was run.
  Left: prep runs near the speed of memory (64 MB per layer), its solves 1.2 ms; b and a in one launch ~0.3 ms (not built); keys or values in 8 bits ~1 ms each (not tried: accuracy).
  No help: loading the next block's operands ahead (slower: registers), `fast::exp`, the value convolution as a launch of its own, both simdgroups loading all values.
  Traps: loading a `vec<half, 1>` crashes Metal's compiler ("interrupted connection", no line): load elements. 10 KB of threadgroup memory let only three threadgroups share a core: less of it in prep
  is 10% faster at 2048 tokens (slower at 512). On the path of separate kernels v comes in rows of q | k | v: a wrong stride there, and a test that passed v alone, both looked like kernel bugs.
  Mutations in the kernels: 38 of 41 caught; two change no result (rows past the chunk are left out twice), the third, a barrier left out, is a race that did not show. In Swift 21 of 22 (the other: the scratch of the chunked kernels is
  already large enough for these shapes; too small would trap).
- The rest of attention in prompt chunks, measured from the limit (2026-12-31, M5 Max; `attention/indexer_chunk`, `attend_int8`, `prep_tensor`, `Engine/ChunkIndexer.swift`; all but the large
  linears; Splash's figures were the lead). (1) While every indexer group fits the budget nothing is scored or chosen (`seesAll`; the same bits). (2) Else scores are half products on the matrix units, the choice a bit
  per group from two histograms (`qsa_index_pick`), the tiles' lists made from the bits. Near-ties at the cut-off can go the other way than in float32; generation steps choose as before. (3) `qsa_attend_int8`:
  a simdgroup's run of 32 keys takes its weights relative to its own largest score, so two barriers fewer; one comparison per key, one scale per score. From `numerics.attentionSmallTilesFrom` positions (M5 Max
  8192, others 0 = never) tiles of 2 tokens instead of 4: fewer keys that only some of a tile's tokens picked. Shorter chats are faster with 4. (4) Where q and the output projection run in 8 bits
  (`usesNarrowAttention`: every sequence of the run with 64 tokens and more), q's projection and the attention's output pass on as halves.
  Qwen4 int4-linears, ms per chunk of 2048 tokens after 0 / 16K tokens: the indexer (its query projection too) 2.4 / 16.8 -> 0 / 4.9, attention's kernel 7.7 / 29.0 -> 7.4 / 23.1; all of it 14.5 / 50 ->
  10.0 / 29 (Splash 10.5 after 0). Whole chunk after 0 / 2K / 16K 250 / 260 / 283 -> 245 / 254 / 264 (Splash 252 / 256 / 267); 512 / 1024 tokens 86.4 / 137.5 -> 85.0 / 136.2. Generation steps as before.
  Quality from full accuracy (32 texts, after 2,048 and 12,288 tokens; KL before -> now): chunks 0.0137 -> 0.0134 and 0.0166 -> 0.0168, steps 0.0106 -> 0.0110 and 0.0131 -> 0.0133, loss changes -0.0013 to +0.0065, within
  1.4 standard errors: no measurable difference. 20 of 25 replies differ from the build before, none between alone, four at once and without drafts. References (at `tensorHalves` 2) as before. Only Qwen4 was run.
  Left: the kernel's products and all its reading of memory are ~8% of its time, the rest is instructions around them, spread thin.
  No help: two accumulators at once (registers: up to 2 times slower), runs of 64 or 128 keys before scaling, products over 32 values, half `exp`.
  Traps: a variant with half the tokens per tile launched for full tiles does half the work and looks 40% faster: fill outputs with NaN first. A test that failed now and then was a layer built by hand, gated but without
  q / k norms: its projection ran 850 KB past a buffer, over caches, once until the GPU hung. Models like that are refused at load; `attention` now checks too. Mutation runs before that was found were worthless
  ("1 issue" came without any mistake): run the unmutated tests several times first.
  41 of 45 mutations in the kernels caught, 17 of 22 in Swift; the others change no result in the layers there are.
- The n-gram injection in prompt chunks, measured from the limit (2026-12-31, M5 Max, where hyper-connections run in 8 bits; `hyper/ngram_int8`, `Engine/NGramInt8.swift`). Its two projections are 86 GFLOP per
  2048 tokens: 1.7 ms in halves, 0.9 as int8; the rest was memory traffic that need not be. (1) Both projections in 8 bits (`NGramCodes`, made from the BF16 weights at load, +22 MB; the largest value of
  each 64 as 127; inputs padded with zeros to whole 64s), by `linear_codes_half`. (2) The gated value, and its norm, the convolution's input, are the value's row times one number per stream: the gate kernel leaves
  two numbers per row and stream, and the convolution works its inputs out from the value's rows (the saved history is as before, in float32: chunks and steps share it). (3) The streams stay in BF16; the gate kernel
  adds the block before it, experts' rows included (`ExpertSum`, as `hc_norm_experts`). (4) The embedding goes into BF16 streams at once (`hc_expand_bf16`, the same bits).
  Qwen4 int4-linears, ms per chunk of 2048 tokens: injection 4.7 -> 1.5, the streams' conversions and the write before it 1.4 -> 0.2. Splash: ~3 (its two kernels 1.1, and the BF16 projections 1.95, which
  tables here before this day counted among its large linears: those are ~69, not 71). Whole chunk of 512 / 1024 / 2048 tokens 85.0 / 136.2 / 245 -> 83.6 / 133.0 / 239.7, of 2048 after 2K / 16K 254 / 264 -> 250.6 / 259.3.
  Generation steps run other kernels (0.17 ms, of which reading the weights is ~0.1).
  Quality from full accuracy (32 texts, after 2,048 and 12,288 tokens; KL before -> now): chunks 0.0134 -> 0.0127 and 0.0168 -> 0.0159, steps 0.0110 -> 0.0120 and 0.0133 -> 0.0141, loss changes -0.0009 to +0.0086, within a standard
  error: no measurable difference. 19 of 25 replies differ from the build before, none between alone, four at once and without drafts. References (at `tensorHalves` 2) as before. Only Qwen4 was run.
  Trap: `headReadsTheStreams` judged one prompt whose distance was just under its limit: it takes eight now.
  `NGramInt8Tests`: 31 of 31 mutations in the kernels caught, 21 of 24 in Swift (one rounds a scale down where the codes are clamped, the others change no result).
- The experts' products in prompt chunks, measured from the limit (2027-01-01, M5 Max; `moe/experts_int8`). Gate + up and down of one Qwen4 layer and 2048 tokens take 1.63 + 0.72 ms alone. Only reading the chosen
  experts' weights: 0.47 + 0.21; the products without scales, unpacking or memory traffic: 0.99 + 0.55. So from 2048 tokens on it is not memory (at 512 it is: 0.39 + 0.18 of 0.60 + 0.28). The rest is spread: of gate + up
  scales and unpacking 0.22, activations 0.13, weights from memory 0.11, storing 0.10.
  Built: a gate / up threadgroup computes four pieces of 32 outputs side by side (`kGateColumns`), which share the rows they read, and passes the gates on as halves: 1.63 -> 1.48 ms (with float gates, the same bits as
  before, 1.52). h moves by 0.2% of its size, its codes' own rounding is about 0.7%. Every simdgroup must reach the barrier, also those past the last output.
  Qwen4 int4-linears, ms per chunk of 2048 tokens: gate + up 66.5 -> 61.3, both products 99 -> 94 (Splash 94); whole chunk of 512 / 1024 / 2048 tokens 83.6 / 133.0 / 239.7 -> 83.2 / 131.5 / 232.4, of 2048 after 2K / 16K
  250.6 / 259.3 -> 245.7 / 251.5 (one run each: the kernel saves ~5 ms of 2048 tokens, what is beyond that is variation between runs; 512 tokens: no change, 84.2 in a second run). Generation steps run other kernels.
  Quality from full accuracy (32 texts, after 2,048 and 12,288 tokens; KL before -> now): chunks 0.0127 -> 0.0123 and 0.0159 -> 0.0165, steps 0.0120 -> 0.0116 and 0.0141 -> 0.0111, loss changes +0.0004 to +0.0062, within 1.5 standard
  errors: no measurable difference. 10 of 25 replies differ from the build before, none between alone, four at once and without drafts. References (at `tensorHalves` 2) as before. Only Qwen4 was run.
  No help: one scale per 64 values of k, each pair of int4 scales folded into the codes as factors up to 15 (working the factors out costs more than the scaling, 1.63 -> 1.85; free ones would give 1.39 but take 2 GB for the
  model); tiles of 64 rows (1.83 even so); activations' scales applied per 64 and weights' per 32 (1.89: registers); leaving out the work for 8 missing rows of a tile; 8 pieces side by side; down with 4 or 8 simdgroups.
  int8 x int8 into float needs Apple's block scales: operands in memory and powers of two only, so not for these weights.
  Trap: the first timings of a process can be 50% off: the best of 25 passes, variants in turn, repeat to 0.5%.
  The test's own arithmetic leaves out rows with a gate within 2e-4 of the middle of two halves: float32 may round it the other way. A layer 160 wide did not show wrongly spaced pieces (the few there are were covered twice); 320 does.
  10 of 12 mutations caught; the others: gates not clamped (none come near 65504), and simdgroups past the end leaving before the barrier (no effect seen here, but undefined).
- Weights nothing reads any more are let go (2027-01-01; `ModelWeights.apart`, `release`; model files unchanged). The GPU wires the whole of every buffer a step reads from (reading one page of the embedding's file wired all 1,017 MB), so leaving
  bytes unlocked is not enough: such tensors get buffers of their own, and a file's buffers are made around them, in whole pages. (1) The BF16 hyper-connection projections where every read is in 8 bits (`HyperWeights.readsOnlyCodes`), 680 MB. For that,
  prompt pieces of 9 to 31 tokens take the steps' 8-bit kernels; they were the last to read the BF16 ones. With the model's own MTP head its projections stay. (2) The draft model's selector tables, which the CPU reads: only the rows of the ids it scores stay locked,
  156 MB less. Any setting that still reads them works, from unlocked pages.
  Qwen4 int4-linears with its draft model, context 32768, wired GB over the Mac's own, before -> now: locked 21.8 -> 20.7, four chats at once 25.7 -> 24.8. A fourth chat fits again (6 of 25 tasks had waited over 1 s, now none): the 25 tasks four at once 48.1 -> 45.0 and 45.2 s. Chunks and
  steps take as long as before; the 25 replies are those of before, alone and four at once; references as before. Only Qwen4 was run.
  The rest of what is wired is read: the files' other tensors, the 8-bit large linears (1.3 GB; chunks) beside their int4 form (steps), the 8-bit hyper-connections (0.35), sessions, scratch. Two parts are larger than they must be (`TODO.md`): the token embedding (1.0 GB, not locked, but wired while
  the GPU works, for a few rows a step) and the recurrent state's four copies per chat (~265 MB).
  `WeightPartsTests`, `Qwen4ModelTests.unreadWeightsAreLetGo` (opt-in: the fixtures are too narrow): 9 of 10 mutations caught, the other changed no result and its code is gone.
- One product per activation in generation steps too (2027-01-01; `numerics.decodeHalves`, M5 Max 1, others 2; only with `tensorHalves` 1; `include/decode.h`, `core/linear_decode`): the decode linears' 16-row product holds 16 rows
  rounded to halves, not 8 rows and what their rounding left. Hyper-connections, attention's own products and the experts keep their kernels. A row still has the same bits in a step of any size: 16 runs of k, added in pairs, then the pairs in
  order. Three kinds of tiles, kernels of their own: up to 8 rows (`linear_decode`), 16 (`_two`), and 16 by half the simdgroups, each a pair of runs (`_pairs`, from 2048 outputs), which fits all sums into the threadgroup memory at once (`_ready` since, next entry).
  Alone, int4, us at 8 / 16 / 32 rows: 2048 x 8192 28.7 / 41.6 / 71.5 -> 26.7 / 31.1 / 43.0, the head 297 / 532 / 1044 -> 274 / 316 / 464.
  Qwen4 int4-linears, a whole cycle (step, draft pass, redo) by the GPU's clock at 1 / 3 / 8 / 16 / 32 rows, ms: 10.1 / 12.6 / 16.4 / 22.9 / 36.2 -> 10.1 / 12.6 / 16.3 / 22.0 / 32.9 (Splash 11.1 / 13.3 / 16.5 / 19.8). At 16 rows DeltaNet
  3.84 -> 3.34, head 1.33 -> 0.85, attention 1.19 -> 1.06; what is left to Splash there is the experts (12.5 : 10.4). Served, one chat: no difference; four at once, short prompts 441 / 422 -> 455 / 446 tok/s, the 25 tasks 48.8 -> 48.5 s (nothing measurable).
  Quality from full accuracy (32 texts, steps after 2,048 and 12,288 tokens; KL two products -> one): 0.0113 -> 0.0119 and 0.0111 -> 0.0113, loss changes within a standard error: no measurable difference. 19 of 25 replies differ from those with two
  products, none between alone, four at once and without drafts. References (at `tensorHalves` 2) as before. Only Qwen4 was run.
  `metalchicken import` now always runs at `tensorHalves` 2: it compares with transformers, and refused right recipes otherwise.
  No help: 8 runs of k (one row 10% slower where there are 4096 outputs). Traps: a kernel that could do several kinds of tiles cost one-token steps 4 to 7% by its registers alone; relaxed maths regroups the sum of pairs unless told not to (`decode_pair`).
  25 of 27 mutations caught, the others only guard reads past the last row.
- Activations of generation steps prepared once (2027-01-01, M5 Max; same bits; `linear_decode_rows`, `linear_decode_ready`, `decode_walk_ready` in `include/decode.h`, `Ops.decodeRows`). With 32 rows the decode linears ran at 20 of the matrix units' 50 TFLOPS,
  and not for memory: every tile of 32 outputs measured, scaled and rounded the same rows again (256 times for 8192 outputs). Now a launch does it once for all products that read them, run of k by run of k, so the bits are `decode_walk`'s. From 9 rows and 2048 outputs in
  all (`decodeRowsFrom`; the same bits for any value, ~2.5 us a launch); in a lane, where a step is one launch, only what was prepared before it. Alone, int4, us at 16 / 32 rows: 8192 x 2048 (outputs x inputs) 35.0 / 52.6 -> 30.5 / 38.6, 2048 x 4096 20.3 / 30.4 -> 16.8 / 19.8,
  95744 x 2048 357 / 578 -> 316 / 418.
  Qwen4 int4-linears, real steps of four chats (27 rows), ms: DeltaNet 5.20 -> 4.53, head 1.47 -> 1.03, attention 1.47 -> 1.22, the draft model's pass 2.35 -> 1.78 (Splash 1.33); one chat (8 rows) as before. Served, four chats (old and new in turn, twice): a cycle 31.8 -> 30.9 ms,
  the 25 tasks 44.3 -> 43.1 and 43.4 s, short prompts 483 / 486 -> 496 / 493 tok/s. Every reply the same. References as before. Only Qwen4 was run.
  No help: tiles of 32 rows that load the weights once for two products (registers: slower than twice 16), the row groups of a tile's outputs one after another (no difference), 4 runs per simdgroup.
  Traps: the time at the step sizes that are replayed (27 rows) is not the gain served (22 on average, many of 16). A test that compares two runs of the same wrong rows passes: the draft's context is compared with one token at a time (`contextOfChecksKeepsTheBits`).
  25 of 28 mutations in the kernels caught, 10 of 13 in Swift; the others change no result.
- Between two steps of four chats (measured 2027-01-01, M5 Max, Qwen4; tried and dropped): from a step's end to the next one's start on the GPU 2.6 ms: the draft pass 1.6, 0.35 that `Batch.redo` takes from it (~0.2 per partly kept chat: its states read and written
  once, at the speed of memory), then ~0.65 idle: waking the CPU 0.09, choosing guesses 0.10 to 0.20, scheduler 0.04, building the segments 0.14, encoding the first layers 0.15, the GPU's start 0.10. The redo of all chats and layers side by side (two stages, not up to 240 launches one after
  another) takes half the time, but the pass beside it gets that much slower; the chats' guesses chosen on several cores save 0.1 ms; together 0.04 ms of a 30 ms cycle, so neither was kept. Having the next step catch the states up instead of a redo would save the 0.35 and cost about as much
  (the kept tokens once more, ~0.65 us each per layer).
- Experts of four chats on the matrix units (prototype, 2027-01-01, M5 Max; Tim was ready to give up "a row has the same bits in every step" for it; not built: it does not pay). Products of a Qwen4 layer, us at 8 / 16 / 24 / 32 rows of four chats (45 / 68 / 85 / 101 different experts): only reading each
  expert once 213 / 330 / 397 / 475, `experts_shared` 209 / 323 / 421 / 520, matrix units for every expert (16-row tiles, rows prepared once, h as halves) 242 / 350 / 432 / 508, for experts of 3 rows and more only - / 340 / 422 / 499. So 0.8 ms a step at 32 rows, nothing below.
  ~5 us per different expert is what Splash takes too. Its steps do not choose fewer: 64 / 78 / 90 at 16 / 24 / 32 rows (trees, averages of 24 steps), ours ~59 / 73 / 84 (consecutive tokens, 14 steps). In the engine the products take what they take alone (429 at 24 rows), the shared expert beside them 10, the rest 16.
  Traps: how many experts a single step chooses says little (81 and 90 for the same setting); stage times at different rows or choices are not a gap.
- gpt-oss-20b with a draft model (2027-01-01, M5 Max; same tokens): z-lab/gpt-oss-20b-DFlash (MIT, 8 layers, a first-generation DFlash: neither convolutions nor a selector; 1.57 GB, 436 MB int4). `BlockDraftSpec` now takes biases (`attention_bias`), YaRN, `block_size` outside
  dflash_config, and drafts without a window: these see the last `fullWindow` (4096) tokens, not the whole conversation (32 KB per token and chat); only guesses depend on it. A draft reads its own model's layers, so each model needs one made for it: none was found for Gemma 3 1B, Qwen3.5-0.8B (4B
  and larger have some), Dory2 or Moonlight. Fixture `llama-first-wide` (YaRN from transformers' own function).
  `moe/experts_shared` takes MXFP4 experts too (`SharedFP4`, experts_fast's bits; from 3 rows, as int4): steps of 4 / 8 / 16 / 32 rows 20.4 / 29.8 / 50.6 / 92.6 -> 19.1 / 24.4 / 34.1 / 52.7 ms; the pass adds ~4.
  The 25 tasks, one at a time / four: 215.9 / 125.0 s -> shared reads 200.8 / 109.3 -> and the draft 160.3 / 93.5; new code 85 -> 117 tok/s, editing 170 -> 236, chat 145 -> 187. Every reply the same. Peak wired 17.5 -> 19.1 GB.
- The other models since the Qwen4-only days (2027-01-01, M5 Max; adbe00d -> 3ccbfa2; Gemma 3 1B, Qwen3.5-0.8B, Dory2 int4, Moonlight, gpt-oss): references met on all. Prompts of 512 tokens 8 to 32% faster. A step of one token 11 to 19% slower on all five: `numerics.decodeKernels` `.tensor`, chosen on
  Qwen4, which checks guesses in most steps; `.fast` gives the old times back. The 25 tasks, .tensor : .fast, one at a time / four, s: Gemma 56.7 / 23.7 : 53.3 / 25.5, Qwen3.5 41.7 / 19.2 : 40.0 / 19.6, Dory2 131.2 / 60.0 : 143.2 / 82.3, Moonlight 117.9 / 65.8 : 109.6 / 63.8, gpt-oss without a draft 215.9 / 125.0 : 202.3 / 125.3.
  Left as it is for now: better for several chats, guesses and long steps; a choice per model would suit Moonlight.
- Qwen4's int4 copy has fitted scales since 2027-01-01 (KL 0.078 -> 0.068): made without downloading everything, from int4-linears, whose experts are the same conversion (two of the published files converted to check: byte for byte); new reference, logits 3.6e-5, draft agreement 78.9%.
- Larger weights do not feed the matrix units better (measured 2026-12-28,
  M5 Max, Qwen4; prototype kernels): memory reading is the limit. One
  token's experts, 4-bit / 8-bit / BF16: 1.42 / 2.31 / 4.50 ms at ~400 /
  437 / 450 GB/s. Prompt, one layer's gate + up at 16 rows per expert: 1.43
  / 1.94 / 3.42 ms; one pass (activations as one half) instead of two saves
  at most 3% and costs accuracy (5e-7 -> 2e-4). BF16 instead of 4-bit linears:
  prompts 4% faster, decode step 9.6 -> 15.7 ms. The 4-bit prompt tiles read
  at 211 GB/s against BF16's 313, so their staging may have room.
- 8-bit hyper-connections (tried 2026-12-28 on M5 Max, Qwen4
  int4-linears, dropped then; built 2026-12-31, above): decode step 9.6 -> 8.9 ms GPU (+7% tok/s), but KL
  0.016 from BF16 (rounding alone: 0.0007), 95.4% same top token,
  prediction loss +1% (one scale per 32 values; one per row is worse: KL
  0.020). Real-model tests that hold log-probs: one variant per process,
  weights not locked, results on disk; doing it all in one process probably
  caused a kernel panic (36 GB all wired).
- Decision 2026-12-23: indexer group ties go to the lowest index.
  Scores are sums of ReLUs, so exact ties (0) are common; transformers'
  default torch.topk order among ties is unspecified, so fixtures are made
  with its deterministic mode (stable sort, same rule).
- Qwen4 conversion: `tools/quantize_int4.py` also takes fused experts
  (`experts.gate_up_proj` [E, 2I, H], gate rows first, `down_proj`
  [E, H, I]) and writes them per expert; n-gram table shards become int8
  per row (`shard_K.weight` I8 [rows, d + 4], each row's F32 scale after
  its values, see below; a second quantization_config group, `WeightQuantization.int4Grouped.int8Rows`) in
  `ngram-*` files, which never become GPU buffers (buffers are made per
  file, lazily); MTP weights go to `mtp-*` and the token embedding to
  `embed-*` files (so either can later stay unmapped or move to the CPU
  without re-downloading); vision tensors are dropped. `--shard FILE DST` / `--finish
  SRC DST` convert one file at a time: `fetch_models.sh qwen4` downloads,
  checks, converts and deletes each of the 33 shards (~114 GB in, ~46 GB
  out, resumable, checks free disk). Committed fixture
  `synthetic-qwen4-int4` (in the end-to-end model list) is synthetic-qwen4
  converted; the fixture script checks that the fused layout loads to the
  same transformers logits and converts to identical tensors.
- MTP and speculative decoding (2026-12-24, `Engine/MTP.swift`,
  `Engine/Speculative.swift`): transformers ignores `mtp.*`, so the head's
  wiring follows the main model's blocks and the weight shapes: streams =
  fc_hidden(grouped norm(H_t)) per stream + fc_embedding(norm(embed(x_t+1)))
  added to each, one indexed-attention + MoE layer with hyper-connections
  and its own attention cache, `mtp.hyper_connection_mixer`, shared lm_head
  (no final norm, as the main model). Checked teacher-forced
  (`Session.mtpAcceptance`): its draft for t + 2 equals the main model's
  greedy prediction 78.6% over three prompts (code 90.5%; ungrouped hidden
  norm 75.1%). The head is always loaded (+0.56 GB locked).
  `generateSpeculative` (default in `metalchicken generate` for models with an
  MTP head; `--no-speculative`): each step runs
  [next, draft] (per-row decode kernels: the greedy tokens exactly, tested),
  then the head for both outcomes in the same command buffer; a rejected
  draft rolls back to the state after the first token (DeltaNet kernels
  write it to one of two `midSlots`; convolution histories rebuilt on the
  CPU by copying rows; `Session.stateFromOverride`). Synchronous (one step
  in flight). Qwen4, 128 tokens: 21.6 -> 27.5 tok/s prose (54 of 73
  drafts), 28.8 code (60 of 68). Per step: 1-token 39.7 ms GPU, 2-token
  50.2, head 8.1 (mostly the 1 GB lm_head), ~5 ms CPU gap.
  Break-even is ~50% of drafts accepted; measured 64-88% (prose, code,
  French translation, random hex, a surreal story: CLI 150 tokens
  17.9 -> 19.5 tok/s at 64%, 18.2 -> 21.4 at 81%).
  Draft vocabulary (`draftVocabulary`, default the first 65536 ids,
  `--draft-vocab`): the head scores only a prefix of lm_head's rows (BPE
  ids are merge ranks, common first); tokens unchanged (tested, also with
  512 ids). Teacher-forced over five generated texts: all 76.2% accepted,
  128k 75.3, 64k 74.0, 32k 71.5, 8k 64.6 (correct token in the first 64k:
  94.7%). 150 tokens, median of 4: prose 26.8 -> 29.2 tok/s, code 29.3 ->
  31.7, French 27.1 -> 28.0 (accepts fewer drafts there); 32k slower than
  64k on all three.
- Sessions of one model are independent sequences and may run
  concurrently from different threads (`ConcurrentSessionTests`: two
  sessions generating at once, greedy and speculative with rollbacks, get
  their single-session tokens). No batching: each step serves one
  request, so concurrent streams share the weight reads' bandwidth, not
  the reads. The whole suite runs clean under `swift test
  --sanitize=thread`: encodeStep queues an empty block on the session's
  serial sync queue before commit, so the sanitizer sees the order (the
  real one goes through the GPU's shared event); that run found a real
  race in `InProcessGroup` (ranks writing elements of one array).
- Batching (2026-12-24, `Batch.swift`, `BatchStep.swift`,
  `BatchGenerate.swift`): a `Batch` owns a step's scratch, input slots,
  logits, event chain and collective; a `Session` owns its sequence
  (caches, recurrent state, n-gram history, MTP cache, position).
  `makeSession(batch:)` shares one; without it each session has its own
  (unchanged behaviour). A step's entries are sessions' rows side by
  side: embedding, norms, every projection, hyper reads / writes, FFN /
  MoE and the head projection run once over all rows; attention over
  its cache and the cache writes (MLA `mla_prepare`, indexed-attention
  K norm / rope, V and index keys copied in by `copy_floats`), DeltaNet
  convolution + recurrence and the n-gram injection run per entry with
  that session's state (`MLAAttention.Sequence`, `Ops.AttentionSequence`,
  `Ops.DeltaNetSequence`); head rows are gathered first. A one-entry step
  encodes the same dispatches as before (snapshots identical).
  `Batch.run(manifest, sessions:)` takes multi-request manifests;
  `Batch.generateGreedy` schedules decode rows first, then prompt
  chunks, one step at a time (not queued ahead). Batched steps give each
  session its solo bits at any size (tested with fast, unfused and
  reference kernels; mutations caught): decision 2026-12-25, kernels are
  chosen by each session's tokens, not the step's rows. A step is encoded
  in runs of consecutive entries of one kind (`Batch.runs`: tokens below
  matmulMinRows or not, and below batchedExpertMinTokens or not); each
  run's row-wise blocks run on its own rows, a decode-sized run of 16+
  rows with `Ops.view(linears: .perRow, ...)` (same settings and pipeline cache, per-row
  linears and per-token experts for any row count), and the head in runs
  by head rows. The matrix kernels give a row the same bits whatever rows
  share its tile. Hybrid hyper reads keep each run's inject logits at its
  own rows of the scratch for the hyper write over all rows. 16 sessions
  (16 rows, which used to switch every linear to the matrix kernels):
  Qwen4 42.5 -> 65.1 tok/s total, Moonlight 71.3 -> 107.2 (24: 109.5);
  Qwen4 at 20 lean sessions passes the GPU working set (33.7). The n-gram rows of all entries are looked up in
  one concurrent pass. A session's `maxWindow` (default the batch's)
  sets its copies of the recurrent state (window + 1) and
  `speculative: false` drops the two rollback copies and the MTP cache:
  a Qwen4 DeltaNet state copy is 60 MB, so a default session took ~410
  MB at context 256 and a lean one (window 1, as batched generation
  needs) ~145. With weights locked (24.3 GB) 6 default sessions passed
  the GPU's recommended working set (26.8 GB on 32 GB) and the driver
  paged buffers in before each command buffer: at 8 sequences the step
  took 251 ms for 161 ms of GPU work (12-267 ms before a buffer
  started, the host action only 2-5 ms). 16 lean sessions: 26.7 GB.
  `linear_fast` (2026-12-24) read each weight word once per block of
  rows already, but its time still grew with the rows (8192 x 2048: 1 /
  4 / 8 rows 192 / 326 / 626 us): each lane re-read 32 bytes of x per
  row for every 16 bytes of weights, and the per-row sums sat in an
  array indexed by the runtime row count. Now each simdgroup computes 4
  consecutive outputs (`kLinFastOuts`, x loaded once for all of them)
  over blocks of R = 1, 2, 4 or 8 rows fixed at compile time
  (`lin_partials_outs`, `Ops.linearFastBlockRows`): 183 / 191 / 314 us,
  lm_head-sized 65536 x 2048 at 8 rows 5.7 -> 2.4 ms, one row as fast or
  faster. Same operations per (output, row): bit-identical (tested for
  every block size; all snapshots unchanged). Decode, total tok/s (solo
  / 2 / 4 / 8 / 12 sequences, lean sessions): Qwen4 24.3 / 38.2 / 53.3 /
  61.2 / 57.5, Moonlight 44.0 / 64.9 / 84.3 / 94.5 / 89.9 (before:
  Qwen4 8 seqs 48.1, Moonlight 81.8; 16 rows reach the matrix kernels
  (`matmulMinRows`), slower than per-row kernels for so few rows: Qwen4
  39.1, Moonlight 66.7). With projections still per sequence: Qwen4 4
  seqs 30.8, Moonlight 8 66.0. Qwen4 step at 1 / 4 / 8 seqs (ms):
  DeltaNet 13.1 / 18.1 / 29.9, attention 5.6 / 12.7 / 23.1, MoE 7.9 /
  21.4 / 38.2, head 5.6 / 5.9 / 9.6, hyper reads 4.9 / 10.9 / 19.1 (were
  DeltaNet 45.5, attention 26.8, head 23.0 at 8). The same row blocks
  in `linear_swiglu_fast` (4 outputs per simdgroup) and `hc_up_mix` (1
  output: 4 was slower, 213 vs 194 us per hyper read at 8 rows; the
  old loop 237), bit-identical (row-blocking tests; all snapshots
  unchanged): SwiGLU 1408 x 2048 at 1 / 8 rows 106 / 147 -> 44 / 143 us
  (512 x 2048 at 8 rows 57 -> 77: 32 threadgroups). The wide kernels
  (`linear_wide`, `hc_down_inject`, `deltanet_ba_gates`) keep the
  runtime row loop: compile-time blocks of 8 doubled them (256 x 8192
  at 8 rows 101 -> 213 us). Row-block variants hold more registers
  (linear_swiglu_fast with 8 rows allows only 384 threads per
  threadgroup; dispatching 512 gave wrong results without an error:
  KernelLimitsTests checks each variant allows its dispatch). Decode
  then (total tok/s, 1 / 4 / 8 / 12 sequences): Qwen4 24.4 / 55.7 / 62.7
  / 58.0 (solo pipelined 24.8), Moonlight 4 / 8 87.1 / 96.4; Qwen4 step
  at 8 seqs: hyper reads 19.1 -> 15.6 ms (1 seq 4.9 -> 3.9), MoE 38.6,
  DeltaNet 29.8, attention 23.0, head 9.5. Routed experts gain little
  from sharing reads: 8 tokens x top-8 of 256 touch ~57 distinct
  experts of 64 slots.
  Multi-sequence kernels (decision 2026-12-25: one dispatch over every
  session of a step, with a per-dispatch table of each session's rows
  and cache GPU addresses (setBytes, up to 4 KB) and the caches declared
  with useResource; rather than concurrent per-session dispatches).
  Measured first (Qwen4, 8 sessions x 1 token vs 1 session x 8 tokens:
  attention 23.1 vs 8.5 ms, DeltaNet 29.8 vs 23.8, n-gram inject 2.5 vs
  0.5): the DeltaNet recurrence already fills the GPU per session (its
  cost is each session's 2 MB fp32 state, read and written per layer:
  ~960 MB per step at 8 sessions), but split-key attention at short
  context is (KV heads x blocks) threadgroups: 2 per layer on Qwen4,
  ~210 us each. `scatter_rows` writes keys (normed and roped over all
  rows first), values and raw index keys into each cache (-0.7 ms);
  `qsa_attention_split_multi` / `qsa_attention_merge_multi` run every
  decode-sized session (tokens < matmulMinRows, rows within one pass of
  the partials; else per session) in one dispatch each: the per-token
  code is shared with the one-sequence kernels (`qsa_split_block`,
  `qsa_merge_token`), so bit-identical (tested across a 64-key block
  boundary with sparse selections; mutations caught). Each session's
  selection lives at its own rows of `selected` (row * maxGroups).
  Attention at 1 / 4 / 8 sessions: 6.1 / 6.5 / 9.2 ms (was 5.8 / 12.6 /
  23.1). Qwen4 decode, total tok/s (1 / 2 / 4 / 8 / 12 / 16): 24.5 /
  41.4 / 60.3 / 69.5 / 65.2 / 42.5 (16 rows: matrix kernels).
  MLA: the head-batched split runs one threadgroup per (key block, token
  group), so one decode token at short context is one threadgroup per
  layer; `mla_attention_split_hb_multi` (body shared with the
  per-sequence kernel, `mla_split_hb_group`) runs one token per
  threadgroup over its own session's cache (table as above; results do
  not depend on tokens per group), and one `mla_attention_merge` covers
  all rows (it already reads each row's position). The latent prepare
  still runs per session. Moonlight attention at 1 / 4 / 8 sessions:
  6.0 / 8.5 / 13.5 ms (was 6.3 / 12.5 / 22.2); decode 1 / 2 / 4 / 8 /
  12 / 16: 43 / 69.1 / 92.1 / 102.6 / 96.8 / 71.3 tok/s. N-gram
  injection: projections, norms and gate once over all rows, the causal
  conv per session (Qwen4 8 sessions 2.5 -> 0.6 ms). The block-boundary
  test runs on every model.
- Scheduler (2026-12-25, `Serving/Scheduler.swift`): serves greedy
  requests as they arrive (`submit` / `cancel` from any thread, `step` /
  `runUntilIdle` on one, events `.token` / `.finished(.stop / .length /
  .cancelled)`). Sessions from a pool (lean, reset between requests), as
  many as `maxSessions` or, if nil, as fit the GPU's recommended working
  set (per-session bytes measured on the first), and at most
  stepTokens - chunkTokens so the oldest waiting chunk always fits. Each
  step: admit waiting requests oldest first, one row per decoding
  request, then prompt chunks in arrival order while they fit. Decision
  2026-12-25: chunks end at fixed boundaries (multiples of chunkTokens
  from the prompt's start, whatever the load), so with solo-bit batched
  steps a request's tokens are exactly `Session.generateGreedy`'s with
  `maxChunk: chunkTokens`, whatever else runs (tested with scripted
  arrivals, cancellation into a reused session, stop tokens, submits
  from another thread, under the thread sanitizer; reset and boundary
  mutations caught). Qwen4, 12 requests (200-480-token prompts, one
  arriving every 4 steps, 64 tokens each): 256-token chunks 26.9 s,
  first token median 1.35 s; 64-token chunks 33.2 s, 4.26 s (each mixed
  step reads the weights for the decode and the prompt rows).
  `metalchicken serve <model-dir>` (2026-12-25, `CompletionServer`, Network
  framework, no dependencies): local HTTP on 127.0.0.1:8080, OpenAI-style
  `POST /v1/completions` (text or token-id prompt with BOS as generate,
  `max_tokens` default 16, `stream` as server-sent events ending `data:
  [DONE]`, `temperature` default 1 as OpenAI (0: greedy), `top_p`,
  `top_k`, `seed` (random if absent, reported in sampled responses),
  `stop`, `ignore_eos`) and `GET /v1/models`; one request per
  connection; a client that disconnects cancels its request. Stop strings
  (up to 16) are matched on the decoded text (Unicode scalars), cut from
  it, and cancel the scheduler's request; streams hold back an ending
  that may start one. n / best_of > 1, echo and suffix are
  refused (400), not ignored. Defaults: context 32768, chunks of
  `numerics.serveChunk`, sessions as fit.
  Streamed text holds back a trailing partial character (U+FFFD); the
  deltas join to the whole body's text (tested; mutations caught). Tests
  use a byte tokenizer on the fixture models. Qwen4, 8 requests at once
  (6 sessions fit at context 4096; the other 2 wait): ~46 tok/s total,
  one warm short request 86 ms to its first token. Six 7-13-token prompts
  arriving together take one 0.8 s step (53 rows): prompts under
  matmulMinRows run per-row linears and per-token experts (solo bits),
  slower than the six run one after another (~0.5 s).
  Priorities and preemption: see below.
  Scheduler and engine meet only in manifests (2026-12-25, decisions:
  the engine decides drafts and owns sessions): `StepRunner`
  (`Engine/StepRunner.swift`) owns the batch and a session pool keyed
  by request id; the scheduler holds request ids, asks `reserve()` for
  room (maxSessions or measured memory) and builds one `StepManifest`
  per step: entries (tokens, positions, `sample` with sampling
  parameters, logprobs and token masks, `verify` [last, draft], `draft`,
  `next` for the MTP head's input after an unsampled chunk) plus
  `starts` / `releases`. The runner checks the whole manifest before
  changing anything, keeps a draft equal to its first sample (else rolls
  back) and returns per entry the tokens kept, their logprobs, whether
  the draft was kept and the head's next draft. So the scheduler only
  verifies a draft that cannot end the request (not a stop token, 2+
  tokens to go, its constraint allows something after it). The extended
  fields are optional in JSON (older manifests decode). Same tokens as
  before (all scheduler, server and chat tests unchanged except one
  verify count: a stop-token draft now takes a plain step).
- Prefix caching (2026-12-25, `Engine/PrefixCache.swift`; decisions: a
  snapshot store owned by StepRunner, memory tier as free unless a budget
  is given, LRU, evicted entries written to disk rather than dropped).
  The scheduler marks each prompt's chunk ending at its last chunk
  boundary B below the prompt's end (`Entry.snapshot`); the runner then
  copies the sequence's state after B (attention keys / values, raw and
  compressed index keys up to B, DeltaNet recurrent + conv, n-gram conv
  at the current slot, the MTP head's cache; MLA: latent rows), keyed by
  tokens [0, B] (the head's last row depends on token B). At admission
  `cachedPrefix(of:)` finds the longest key the prompt starts with; the
  start (`StepManifest.Start.prefix`) restores it into slot 0 and the
  prompt continues from B in its usual chunks, so tokens are
  bit-identical (tested per model, greedy and sampled, both recurrent
  slots, a boundary inside an indexer group, draft logits of
  speculative sessions; released sessions scrubbed in those tests so
  only the restore can supply state; 16 mutations caught). A restore
  that fails (file gone or damaged) starts empty; the scheduler reads
  `position(of:)`. Disk files (`<sha256 of key>.prefix`, header with
  identity and key, then the bytes) live in a directory per identity:
  SHA-256 of the model files (config.json, weight file names, sizes,
  dates, headers), the numerics fingerprint, chunk size, context and
  speculative layout; written owner-only (they hold prompt tokens).
  `metalchicken serve`: on by default, `--prefix-cache-mb`, `--prefix-cache-
  disk-mb` (default 25% of free disk up to 32 GB, 0: none),
  `--prefix-cache-dir` (default ~/Library/Caches/MetalChicken/prefix),
  `--no-prefix-cache`. Qwen4, two-turn chat with a ~2.9k-token system
  prompt: second turn first token 10.6-11.4 s -> 1.0 s, same text; the
  snapshot is 186 MB. On 32 GB with weights locked free memory is under
  the 2 GB margin, so entries go straight to disk and hits read them back
  (also after a restart: 2.2 s for the first request). Only the last
  boundary of each prompt is saved (entries do not share rows).
- Resumed chats (2026-12-30; Tim's decision: save where a reply starts and where it
  ends, and let a resumed chat round differently from one read again; replaces the
  copy made at a prompt's last chunk boundary above): a conversation is stored once,
  when its request ends (`StepManifest.saves`), up to the last token run (key: those
  tokens and the last one sampled). It can also be restored to its marks
  (`Entry.mark`, `PrefixCache.Entry.cuts`): attention rows are positional, so only the
  recurrent state is held again for each (`Track.marks`, copied while the prompt is
  read). Marks: where the reply starts, for prompts that do not repeat it (reasoning not
  sent back, edited or new replies), and a new prompt's last chunk boundary, for others
  that start alike. While the request still runs, `cachedPrefix` makes those a copy from
  its session. A cancelled reply (client gone, stop string) is kept only up to its last
  mark. Not saved: under `PrefixCache.Config.minTokens` (256).
  The reply's start is `GenerationRequest.replyStart`, from `ChatTemplate.prompt` (what
  add_generation_prompt adds; nil if that is not whole tokens: then the last chunk
  boundary). A chunk ends there, and chunks count from where the request was
  restored (`Scheduler.Request.chunkEnd`). So tokens do not depend on what else runs,
  but may on whether the chat was resumed: a reply was run token by token.
  Without other work the scheduler releases, and so saves, at the end of the step, not
  when the next request comes. States are copied over several cores (`StateCopies`).
  `ResumedChatTests`: the saved bytes and tokens of three turns are those of a session
  that ran the same pieces, on every fixture; 20 of 20 mutations caught. Many mutations
  at once: one build of a worktree with each behind an environment variable, then the
  tests four at a time; run it without any first (a worktree has no Models/:
  METALCHICKEN_MODELS).
  Qwen4 answers as its template writes them back (3 of 3 tried), reasoning included if
  the client returns `reasoning_content`.
  Qwen4 int4-linears, M5 Max, first text of a follow-up turn, 7-12K tokens of
  conversation, ms: after replies of 1200 tokens 435-661 -> 106-285, of 200 163-329 ->
  115-148. With 1.5 s between turns 322-432 -> 298-322: the first GPU step after a pause
  takes ~200 ms longer (see `TODO.md`). New prompts as before; an 8K prompt again 106-119
  -> 59-66. Trap: a 33K prompt again at once 264-496 -> 626-2349 when memory is full of
  saved states (221 -> 235 when not): storing waits for older ones to be written. That
  wait was in the first prompt before (both together: 32.4 -> 32.3 s for three).
- Preemption (2026-12-25, decisions: priorities plus equal-priority time
  slices; priority a request field, lower first, default 0, as vLLM's).
  Manifests carry `pauses` (the runner saves the session's state at its
  position, the same regions as a prefix snapshot at the current slot
  (a rolled-back one after a rejected draft), plus the token history
  and its track, then frees the session) and `Start(resume:)`
  (restored into any free session). Saved states are pinned entries of
  the prefix cache's store (keys [-1, id]): never dropped (memory, then
  disk; a pinned entry with no disk room stays in memory over budget),
  not found by prompt lookups, deleted at start (they belong to an
  earlier process); `canPause` refuses when neither tier can hold the
  state, and then nothing is paused. Scheduler: waiting requests in
  (priority, waiting since) order; after normal admission, for each
  still waiting: a better priority pauses the worst running request
  (latest arrival among ties), else, with `timeSlice`, once it waited a
  slice and the longest-running equal-priority request ran one (resets
  at each start, so no ping-pong). Prompt chunks are scheduled in
  priority order. Paused requests resume with exactly their solo tokens
  (tested pausing at prompt chunks, decode, verify steps with accepts and
  rejects, sampled, logprobs, on disk; sessions scrubbed; 12 mutations
  caught, one by a hang). Server: `priority` on both endpoints;
  `metalchicken serve` on by default (`--no-preemption`, `--time-slice S`,
  0: priorities only; the store follows the prefix cache options).
  Qwen4, 2 sessions: two 200-token low-priority requests and an urgent
  one arriving at 3 s: its first token 11.8 s -> 3.5 s (0.5 s after
  arriving), the others' text unchanged; three equal requests, the
  third arriving at 0.5 s: its first token 6.3 -> 2.9 s, total 10.6 ->
  9.8 s.
- Chat (2026-12-25, `Chat/`, decisions: our own Jinja renderer; Qwen4's
  Python encoder translated to a template; reasoning as
  `reasoning_content`; text only). `JinjaTemplate` renders as
  transformers' apply_chat_template environment (jinja2 sandbox,
  trim_blocks, lstrip_blocks, loopcontrols, its tojson / raise_exception
  / strftime_now, namespace, Python str / repr / truthiness, dict order
  kept: `JinjaObject.parse` keeps JSON key order) plus one filter of ours,
  `| data`: the value is its own segment, tokenized with special tokens
  off (Tokenizer `encode(_:addBOS:allowSpecial:)`); other text merges
  into scaffolding segments (special tokens on). A template without
  `data` is one segment, as transformers tokenizes it (no BOS added).
  `Sources/MetalChicken/ChatTemplates/qwen4.jinja` (bundled) is encoding_qwen4.py's text path
  (read, never run): effort system turn, developer -> system, reasoning
  stripped / dropped before the last user turn unless preserved,
  assistant content trimmed, `<think>` / `<think></think>` generation
  prompt, tools block appended to the effort turn, calls after the
  content (`<tool_call>` + data `<function=..>` body + `</tool_call>`),
  tool turns, result runs reordered to their calls' ids (stable sort, as
  Python's); media raise. Call arguments must be objects (Jinja cannot
  parse JSON: the server parses OpenAI's strings first). quantize_int4.py
  `--finish` installs it as `chat_template.jinja` for qwen4 model types
  without a template. `ChatTemplate.load`: chat_template.jinja, else
  tokenizer_config's chat_template (string or named list). Fixtures
  (`tools/reference/chat_fixtures.py`): 50 feature templates + Moonlight's
  rendered by transformers' environment (and Moonlight's ids), and 22
  Qwen4 cases (8 with tools) whose segments were written by hand from the encoder's
  source and whose ids come from tiktoken per segment.
  `POST /v1/chat/completions`: messages (text or text parts), the
  completions' sampling and stop fields, max_completion_tokens /
  max_tokens (default: rest of the context), reasoning_effort,
  enable_thinking, chat_template_kwargs, tools (tool_choice auto, none,
  required or a named function; parallel_tool_calls), tool messages
  and assistant tool_calls (arguments parsed to objects, 400 if not a
  JSON object), response_format (text, json_object, json_schema);
  tools refused for a model without a `ToolCallFormat`. Tool calls (2026-12-25, `ToolCalls.swift`):
  the encoder's parser (read, not run): from the first `<tool_call>` id
  the response is a tool section, parsed when it ends with its regexes
  (values JSON if they parse, else strings; repeated keys as a Python
  dict); content is the text before it; calls come back as `tool_calls`
  (ids `call_` + 24 random characters, arguments a JSON string) with
  finish_reason tool_calls, streamed as one delta when the response ends
  (Qwen4's XML parameters are not JSON until parsed); unterminated or
  malformed calls return the section as content text, special tokens
  kept. Without tools in the request, call tokens stay special tokens. Reasoning is split by the
  tokenizer's `<think>` / `</think>` ids (`ReasoningMarkers`): from a
  prompt ending in `<think>` or a leading generated `<think>` to the
  first `</think>`; streamed as `reasoning_content` deltas before the
  content ones (role in the first chunk); stop strings apply to content.
  Qwen4 answers with its reasoning split out (effort off: content only);
  asked for the weather in two cities it makes two parallel calls, and
  given the results (sent back out of order) answers with each in place.
  Our Moonlight is the base model (not Instruct): its template renders
  and tokenizes as transformers, but it does not chat.
- Sampling (2026-12-25, `Engine/Sampling.swift`, `core/sample.metal`
  `sample_tokens`; decisions: on the GPU, draws keyed by seed and
  position): `SamplingParams` (temperature > 0, topK, topP, seed; nil is
  greedy, still `argmax_sample`, unchanged) on `Session.generate`,
  `Scheduler.submit`, `metalchicken generate --temperature/--top-k/--top-p/
  --seed` (sampling turns speculative decoding off) and the server. As
  transformers' warpers: temperature, top-k, then top-p, ties at a
  cut-off kept. Cut-offs are logit thresholds found 4 bits per pass (16
  candidate thresholds bucketed per pass, 8 passes each; no sort); the
  draw is Gumbel-max: argmax of (logit - max) / T - log(-log(u)), u from
  SplitMix64 of (seed, position, token id), so a token depends only on
  its row and parameters (not chunking, windows, batch mates or
  threadgroup size: float sums over 1024 fixed lanes, a fixed shuffle
  tree, then lane groups in order). One dispatch per step for every
  sampled row (a table of row addresses, one threadgroup each). Tested
  against a double-precision CPU reference that sorts (kept sets, same
  draws except near-ties), token frequencies vs the filtered softmax,
  thread counts, other rows, windows, scheduler vs solo; mutations
  caught. Qwen4 vocabulary (248k), GPU time per step for 1-16 rows: T
  only 0.2-0.3 ms, top-k 1.8, top-p 3.7, both 2.5 (one row per dispatch,
  1 bit per pass: 4.4 ms a row, 33 ms for 8). Qwen4 generate, 120
  tokens: sampled with top-p 19.0 tok/s, greedy (not speculative) 18.9.
- Speculative serving (2026-12-25, decisions: batched verify entries;
  greedy and sampled): the scheduler's sessions are speculative when the
  model has an MTP head (`Scheduler.Config.speculative`; `metalchicken serve
  --no-speculative / --speculate N / --draft-vocab K`). While at most
  `performance.speculativeMaxDecoding` (2) requests are decoding, a
  decoding request's row is a verify entry [next, draft] (both rows
  sampled: `SampleTarget.rows`, row j drawn at its own position, so a
  kept draft's second token is what a plain step would give); a rejected
  draft rolls its session back (`Session.rollBack`, mid slots
  alternating). The head runs over the step's speculative rows after the
  main model (`Batch.buildMTPWork(MTPEntry)`, `BatchMTP.swift`): its own
  row space (drafting entries first), next tokens from `mtp.ids`
  (prompt tokens written by the CPU, the rest by the main samplers via
  `SampleTarget.nextIDs`), attention per session over its MTP cache
  (multi-sequence kernels), MoE and the draft-vocabulary lm_head rows
  only for drafting entries; the others (prompt chunks, decode rows while
  not speculating) only fill the head's cache, so it holds every position.
  Kernels by each entry's tokens (`runs(scale:)`: fc_hidden runs on
  tokens x streams rows), so a draft's logits are bit-identical to solo
  `generateSpeculative`'s for the same token whatever shared the step
  (tested by logits-row hashes, also with speculation turning on and off).
  Sampled drafts: the request's parameters and seed at the drafted
  token's position (Gumbel noise shared with the main model's draw;
  `Ops.sample(stride:)` for the draft vocabulary): Qwen4 70-81% accepted
  at T 0.7 / top-p 0.95 (drawn one position off: 46-66%). Solo
  `generateSpeculative` now takes a plain step for its last token (as the
  scheduler). The synthetic Qwen4 fixtures carry a random MTP head
  (`make_fixtures.py add_mtp_head`; references unchanged): drafts rarely
  right, so accept paths are tested with a test-only draft override.
  Qwen4, N requests of 96 tokens at once, total tok/s off / on (greedy;
  sampled): 1: 22.8 / 35.3 (83% accepted; 22.0 / 31.2), 2: 39.4 / 54.5
  (38.5 / 49.2), 3: 49.7 / 51.8, 4: 59.3 / 57.9, 6: 59.6 /
  47.3; the head's cache fill when not speculating costs nothing
  measurable (4: 58.1 / 59.4). Same tokens in every case. Speculative
  sessions hold two more DeltaNet state copies and the head's cache, so
  fewer fit.
- Logprobs (2026-12-25, decision: the raw model's, log softmax of the
  logits before temperature / filters, as vLLM's default):
  `token_logprobs` (core/logprobs.metal) after the samplers in the same
  encoder, one threadgroup per sampled row (all in one dispatch): log-sum-
  exp over 1024 fixed lanes, the chosen token's value, up to 20
  alternatives by repeated argmax passes (larger first, ties to the lower
  id, NaNs never listed); independent of threadgroup size (tested against
  a double CPU log softmax). `SampleTarget.logprobs`, results at the
  batch's row per logits row; `Scheduler.submit(logprobs:)`, events
  `.token(request:token:logprobs:)` (verify rows: both). Server:
  completions `logprobs` 0-20 (legacy tokens / token_logprobs /
  top_logprobs / text_offset), chat `logprobs` + `top_logprobs` 0-20
  (`logprobs.content`: token, logprob, bytes via `Tokenizer.tokenBytes`,
  top_logprobs). They cover the tokens whose text the response holds:
  content only (not reasoning or tool calls), not a final stop token,
  up to the token a stop string starts in; streamed chunks carry the
  tokens their text completes; -inf as -9999. Tested against replayed
  solo logits (same bits). Qwen4: 20 alternatives per token cost nothing
  measurable (83 tokens 2.86 vs 2.87 s).
- Constrained decoding (2026-12-25, `Grammar/`; decision: our own
  engine, JSON schema compiled to token masks). `GrammarBuilder` lowers
  expressions (bytes, text, special tokens, rules, repetition) to rules;
  left recursion is refused. `GrammarStacks` holds the parse as a set of
  hash-consed stacks (as llama.cpp's grammar sampler, tail references
  do not grow them), expansion and byte steps memoized. `GrammarMatcher`
  (one per request; its states mean nothing to another matcher) builds a
  mask by walking `TokenVocabulary`'s byte trie (specials apart: named
  as whole tokens) over states interned as a DFA built as needed; masks
  cached by state (256). Stop tokens only once the grammar is complete.
  Qwen4 vocabulary (248k), release: mean 1.5 ms, worst 14 ms, cached
  0.13 ms (nested arrays and per-byte state sets were 13.8 / 159).
  `JSONGrammar`: RFC 8259 (valid UTF-8, paired \u surrogates), no
  whitespace around the root (a complete document allows only a stop;
  on a random model leading whitespace filled the budget), runs between
  tokens at most 32 bytes; schemas: type (lists), enum, const,
  properties / required / additionalProperties false (keys in schema
  order, no others when properties are given), items, min/maxItems,
  min/maxLength, anyOf, allOf of one, local $ref (recursion); annotations
  ignored; keywords it cannot enforce (pattern, minimum, oneOf, ...)
  refused, never ignored. Samplers (`argmax_sample`, `sample_tokens`)
  take a per-row mask (`SampleTarget.masks`, copied into
  `Batch.maskBuffer`): a masked id counts as a NaN logit (before
  temperature and cut-offs, as vLLM), so a masked row equals its
  NaN-ed row exactly; unmasked rows unchanged (snapshots identical);
  logprobs stay raw. Scheduler (`tokenVocabulary`, `submit(grammar:)`):
  masks of a step's constrained rows computed concurrently; a verify
  row's second row masked as if the draft were accepted; a draft the
  grammar refuses is not verified; drafts themselves are unconstrained;
  a request ends (.stop) when nothing more is allowed. Greedy tokens are
  the best allowed token of the solo logits (tested). `ChatGrammar`:
  response_format JSON, or forced calls in Qwen4's format (required: 1+
  calls, 1 if not parallel; named: 1), auto + response_format + tools:
  JSON or calls; after free reasoning to `</think>` when the prompt ends
  in `<think>`. Plain string parameters are raw text up to
  "\n</parameter>" (`textUntil`, a KMP automaton), strings with limits
  and other values JSON (a raw string that reads as JSON comes back as
  JSON, as the template / parser do). Server builds the vocabulary on the
  first constrained request (~2 s for Qwen4). Qwen4: schema answers and
  forced calls valid, thinking then JSON; warm 26.2 vs 29.5 tok/s
  unconstrained (masks are computed on the stepping thread before
  encoding).
- Hermes tool calls (2026-12-26, `ToolCallFormat.Style.hermes`; Qwen2.5,
  Qwen3, Hermes 2 Pro): `<tool_call>` + one JSON object of exactly
  "name" and "arguments" (an object; either order) + `</tool_call>`,
  found when the template writes `<tool_call>` and "arguments" without
  Qwen4's `<function=`. Forced calls: open, `\n{"name": "NAME",
  "arguments": ` JSON of the parameters schema `}\n`, close; parallel
  calls separated by "\n" (as the template). Qwen3's `<tool_call>` /
  `<think>` are plain (not special) added tokens, so grammar
  vocabularies take the output format's control tokens as whole tokens
  (`TokenVocabulary(controls:)`, `ChatOutputFormat.controlTokens`):
  before, a grammar could never match them on Qwen3. Reasoning: a
  prompt ending in `<think>` plus whitespace starts inside it (QwQ / R1
  write "<think>\n"); where the template has an `enable_thinking` switch
  and the prompt did not just close reasoning, grammars allow an
  optional leading `<think>…</think>` block (Qwen3 thinks before a forced
  call); whitespace between `</think>` and the answer is not content.
  Tests (`HermesToolCallTests`): parser cases, grammar shapes, a scripted
  server (auto, streamed, required, thinking off refuses the block,
  history), and Qwen3's own template and tokenizer (calls it writes parse
  back; the forced-call grammar takes them token by token, and refuses
  them without the control ids); 8 mutations caught. Qwen3-1.7B served
  (T 0.6, top-p 0.95, top-k 20): parallel calls with and without
  thinking, required and named, answers from results, schema JSON after
  thinking. Greedy thinking loops on Qwen3 (as its card warns).
- Not yet: steps queued ahead in batched generation, int4 in the MLA
  kernels and the embedding, `language_model.` name prefix (K2.6). (Int4
  DeltaNet is done; int4 hyper-connections broke Qwen4's output and are
  refused.) All open work is listed in `TODO.md`.

## Cluster-readiness rules (apply from day one)

- **`Collective` protocol** for every cross-node op (all-reduce, all-gather,
  partial exchange). Single-machine implementation is a no-op/identity.
- **Partition plan**: what this node owns (heads, experts, KV slices).
  Single machine owns everything.
- **Per-step manifest** (token IDs, positions, request order) produced by the
  scheduler and consumed by the engine, even locally.
- **Segment chains with gates**: work is pre-queued as event-gated command
  buffer segments (2-3 per layer, window of 2-3 steps ahead). Locally the gates
  are trivially satisfied.
- **Determinism**: fixed reduction orders, lowest-index tie-breaking in top-k,
  so replicated routers on every node produce bit-identical choices.

## Target cluster design (for reference)

- 2x2 hybrid: tensor parallel within pairs, expert parallel across pairs.
- Replicated deterministic router on every node: each node queues tokens for
  its local experts and drops the rest — no dispatch messages.
- KV layout by context length: Layout A (replicated KV, heads split, 2
  syncs/layer, best below ~15k ctx) or Layout B (sequence-split KV, 3
  syncs/layer, adds a query all-gather; merge partial attention with online
  softmax in fixed order).
- TB5 RDMA (macOS 26.2+, TN3205): Verbs API, two-sided send/recv only (no RDMA
  write/read/atomics), UC queue pairs, pre-posted fixed-size receives, CPU
  polls the CQ, seq number + checksum in headers, no hardware ACKs.
- A real-time CPU sync thread per node polls RDMA and signals Metal shared
  events; GPU work never waits on remote data inside a kernel.
- Ingress (API, templating, tokenizer, scheduler, manifest, egress) on one
  node or a small separate box; keep it from jittering the sync thread.
- Scheduler: interactive requests first, chunked prefill (4k-16k tokens per
  step), per-step token budget, preemption, prefix caching.

## Early kernel drafts (in `Archive/Kernels/drafts/`, never compiled; reference only)

Superseded: new TensorOps kernels are written for the engine as it is
(`moe/experts_tensor.metal` was, 2026-12-27), not from these.

Written against Metal 4 TensorOps / MetalPerformancePrimitives with K2.6
constants hard-coded; must be templated over dims. Lines marked `VERIFY` are
API guesses to check against the real headers.

- `expert_simple.metal` — one expert, FP16, fused gate+up SwiGLU + down.
- `expert_quant.metal` — templated weight loader policy, FP16 and
  INT4_BF16_G32 (low nibble = even k, offset 8, w=(q-8)*scale).
- `expert_interleaved.metal` — BK=128, gate/up half-step interleaved double
  buffer.
- `int4_coop_loader.metal` — dequant directly into cooperative tensors via a
  coordinate probe (layout is undocumented).
- `router.metal` — TensorOps logits (split-K), sigmoid + bias top-k with
  deterministic ties, worklist builder, gather.
- `mla_attention.metal` — absorbed-MLA attention for prefill+decode chunks
  with causal mask, online softmax, multi-slice + fixed-order merge.
- `expert_swiglu.metal` — earlier split-expert version, superseded; keep for
  reference only.

## Milestones

1. Package skeleton; Metal library builds and loads; trivial kernel test passes.
2. safetensors loader, config parsing, tokenizer, reference-comparison harness
   (reference outputs generated with HF transformers / MLX, saved as fixtures).
3. Layer-by-layer correctness: embedding -> attention -> dense/MoE FFN ->
   head, each checked against reference on tiny models.
4. Working CLI generating text (unoptimized).
5. Performance: fused segments, pre-queued chains, TensorOps tuning,
   quantized weights.

## Working style

- Correctness before speed: every kernel gets a reference test first.
- Prefer small, verifiable steps; build and run tests after each change.
- Ask before large structural changes to these decisions.
