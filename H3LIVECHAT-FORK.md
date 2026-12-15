# H3LiveChat fork of Tela

Baseline: upstream `sfumato-ai/tela` **v0.5.19** (commit 1210246).
Branch: `h3livechat` (one commit on top of the tag).

## What we changed (runtime only)

- `native/apps/tela/serve/*` — latent output (`-o latent`), `X-H3-Tail` handoff, canvas-prefix mask, `canvas_latent` inpaint mode
- `native/src/models/h3/pipeline/*`, `pack.cpp`, `stages.h` — latent prefix conditioning for 7-step continuation
- `native/src/kernels/{attn/chunked.cu,moe/wgemm.cu}` — kernels tweaked in the live-7 build

Web side (`H3LiveChat`) lives in the private repo `dragonsn/H3LiveChat` (`releases/latent-20261214-live`, `patches/`).

## Merging a new upstream release

```bash
git fetch upstream --tags
git checkout h3livechat
git rebase v0.5.2x        # conflicts are expected in serve/, pipeline/, kernels/
# rebuild native (tools/live-7/compile.cmd) and re-run the H3LiveChat tests
```

Upstream notes: v0.5.20 renamed `h3::` -> `tela::` / `include/h3` -> `include/tela`, so the rebase onto 0.5.20+ is a rename-aware merge.
