# Tela-native patches (H3LiveChat fork)

These patches touch Tela's own source (`native/...`, `apps/tela/...`) and are covered by the
Tela license (Business Source License 1.1) — they are **not** part of H3LiveChat's Apache-2.0 code.
They live here because the H3LiveChat public repository only ships its own web/application code.

| Patch | What it changes |
|---|---|
| `anchor-native.patch` | anchor archive tensors / handoff state for `H3_HANDOFF=latent` |
| `context-18769-tela.patch` | 18769-context experiment hooks in `render_spec.h` |
| `latent-handoff-tela.patch` | latent tail handoff (`X-H3-Tail`), canvas-prefix mask |
| `live-latent-7-tela.patch` | 7-step latent continuation (`pack.cpp`) |
| `perf-top5-native.patch` | top-5 residual override in `serve/internal.h` |
| `perf-top5-sweep.patch` | INT4 GEMM kernel tweaks |
| `perf-top5-vertical-native.patch` | vertical resolution support in `serve/http.cpp` |
| `split-history-native.patch` | split-history (`H3_SPLIT_HISTORY=1`) double-history replacement |
| `tela-0.5.19-handoff.patch` | v0.5.19 latent-handoff baseline |

Build: see `H3LIVECHAT-FORK.md` and `tools/live-7/compile.cmd`.
Binaries: GitHub release `tela-v0.5.19-h3livechat-20261219` in this private repository.
