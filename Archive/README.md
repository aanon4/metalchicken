# Archive

Kernels nothing runs any more, kept for reference (moved here 2026-12-31). They are not compiled, not part of the
library or the app, and not tested: they may stop fitting the engine as it changes. The last commit in which they
worked, with the Swift code that launched them and their tests, is `dc1adbb` unless a row names another
(`git show dc1adbb:Sources/MetalChicken/Kernels/attention/split.metal`).

| Here | What it is | Why it is no longer used |
| --- | --- | --- |
| `Kernels/attention/split.metal` | The first fast attention kernel of generation steps (20 kernels) | `attention/decode` replaced it for head sizes that are a multiple of 4, up to 256: every model here. Other sizes run the reference kernel |
| `Kernels/attention/cache_bf16.metal` | Attention over keys and values stored in 16 bits (56 kernels, 10 of them in `split.metal`) | No faster. Off everywhere but in the draft model's cache, which is float32 now: its pass takes 0.01 to 0.17 ms less |
| `Kernels/hyper/int4.metal` | Hyper-connection reads with 4-bit weights (11 kernels) | 4 bits there broke Qwen4's answers; such weights are refused when a model is loaded |
| `Kernels/moe/router_rank.metal` | Choosing experts by ranking all of them at once, up to 256 (2 kernels) | `moe/router_lanes` keeps a token's scores in registers: a sixth of the time for 2048 tokens, the same bits. Last worked in `4f6364e` |
| `Kernels/moe/router_flat.metal` | Choosing experts one after another, without groups (2 kernels) | The same, up to 1024 experts. Last worked in `4f6364e`, in `moe/router_fast.metal` |
| `Kernels/drafts/` | Seven sketches from before the engine existed, never compiled | The kernels in `Sources/MetalChicken/Kernels` were written instead |

To bring one back: each piece names the file it came from. The kernels that stayed still take the cache's or the weights'
format as a template parameter, so the instantiations here can be pasted back; the Swift side and the tests are in
`dc1adbb`. `#include` lines are relative to the folder a file had under `Sources/MetalChicken/Kernels`.
