# Tela-native patches (H3LiveChat fork)

These patches touch Tela's own source (`native/...`, `apps/tela/...`) and are covered by the
Tela license (Business Source License 1.1) — they are **not** part of H3LiveChat's Apache-2.0 code.
They live here because the H3LiveChat public repository only ships its own web/application code.

These are historical alternatives and increments. Do not apply the entire set to the branch tip.
Use a fresh LF export of the listed commit for each check. With the private clone at
`../tela`, run `git -c core.autocrlf=false apply --check --no-index ../tela/patches/NAME.patch`
from the export root. For rows marked **native**, add `--directory=native`.

| Patch | Base | Root | Change |
|---|---|---|---|
| `anchor-native.patch` | `0cb92fe` | **native** | Capture reference statistics and adjust the unfrozen latent region. |
| `context-18769-tela.patch` | `1210246` | repo | Export seven slots and apply a canvas prefix. Includes two CUDA build fixes. |
| `latent-handoff-tela.patch` | `1210246` | repo | Two-slot tail and keyframe handoff experiment. |
| `live-latent-7-tela.patch` | legacy¹ | **native** | Seven-slot continuation and optional quiet audio prefix. |
| `perf-top5-native.patch` | `7b9bc4c` | repo | Report the actual per-step attention choices. |
| `perf-top5-sweep.patch` | `46ca42d` | repo | Experiment with INT4 GEMM traversal and VAE batch limits. |
| `perf-top5-vertical-native.patch` | `46ca42d` | repo | Publish tails before deferred media encoding completes. |
| `split-history-native.patch` | `5c575ff` | repo | Separate conditioning from the boundary restored for decode. |
| `tela-0.5.19-handoff.patch` | `1210246` | repo | Alternative tail-v1 prefix experiment. |

¹ [build.py](../tools/live-7/build.py) constructs legacy by reversing the live7 delta on `0cb92fe`.
Use the [fork build instructions](../H3LIVECHAT-FORK.md) to reproduce the release snapshots.
See [LICENSE](../LICENSE) for Tela's terms.

Binaries: GitHub release `tela-v0.5.19-h3livechat-20261219` in this private repository.
