# H3LiveChat fork of Tela

## Experimental single-pass DWD on the dwd-single-pass branch

Build the current checkout as described below. The historical binaries lack the HTTP capability.
Start a dedicated H3 listener with an explicit base checkpoint, text encoder and model roots.
Append the following options for the pi-H3 1.5 two-step DWD adapter.

```text
--listen 127.0.0.1:8767 --dwd-adapter <local-file> --lora none --quant dit=w4a8 --sampler piflow --steps 2 --shift 12/3 --cfg 1 --spark on
```

An active startup adapter enables `dwd_single_pass` in `GET /health`. Wait for `ready`.
On `POST /v1/videos`, set `"dwd_adapter":"startup"` to require this capability.
The marker asserts the server's selection. It never enters the model path parser.
The configured adapter applies to all video jobs for the lifetime of this listener.
Without a startup adapter, the marker returns HTTP 400. Client paths and filenames are always rejected.
The same checks apply to multipart fields and entries in `options`.

Submit one shot per request. Use the startup checkpoint, no AnyFlow overlay, no `window_*`,
no canvas, no tail or Anchor headers and CFG 1. A PNG `first_frame` is supported.
If the planner needs automatic windowing, reduce resolution or frame count. The single-pass
memory requirement still applies. DWD bypasses video VAE decoding. Reference encoding,
audio processing and startup codec preloading can still require the ordinary codec files.
The test `ctest --test-dir build -L cpu -R engine_serve --output-on-failure` covers the
HTTP contract with a CPU backend. It does not measure generation or continuity.

## Historical release

Private Windows x64 release [tela-v0.5.19-h3livechat-20261219](https://github.com/dragonsn/tela/releases/tag/tela-v0.5.19-h3livechat-20261219) on `h3livechat`. Upstream is `sfumato-ai/tela` v0.5.19 at `1210246cb48f50a7d24c2b3cb9001fd1392fdbe8`. Keep the fork and assets private. See [LICENSE](LICENSE) for BSL-1.1 terms.

## Which files to install

The release contains the original five deployed files and `SHA256SUMS`. Put the five binaries in `H3LiveChat/releases/latent-20261214-live/bin/` on the destination machine. The launcher checks the original split EXE hash. Obtain `cublasLt64_12.dll` and `cudart64_12.dll` from the NVIDIA CUDA Toolkit 12.x for Windows x64 (built with 12.8). Make them available on PATH or in that bin directory. Neither NVIDIA DLL is bundled.

| File | Source snapshot | Configuration and behavior |
| --- | --- | --- |
| `tela.exe` | `0cb92fe` with the live7 patch reversed | Legacy 12-14 path. Seven-slot tail export and latent prefix mask, before the quiet audio prefix. |
| `h3.dll` | Same legacy build, target `h3` | Original C ABI v5 library. The CLIs link the engine statically. |
| `tela-live7.exe` | `0cb92fe` | Seven-slot continuation with an optional 22-frame quiet prefix for speech. Select explicitly with `H3_HANDOFF_TELA`. |
| `tela-live7-anchor.exe` | `5c575ff` | 12-16 latent handoff with anchor statistics, attention telemetry and early tails. Use `H3_HANDOFF=latent` and leave split disabled. |
| `tela-live7-split.exe` | `0b7bc7c` | 12-17 production path. Set `H3_HANDOFF=latent`, `H3_SPLIT_HISTORY=1` and `H3_PREFIX_REFRESH=pulse`. Pass the split switch to both Web and Tela. |

`app/engine.py` chooses anchor or split for latent mode unless `H3_HANDOFF_TELA` overrides it. The deployed PowerShell launchers pin the split path and check its SHA256. Selecting a different EXE in an isolated test requires accounting for that override. A split-capable EXE with split disabled still supports the anchor path.

## Patch history and Web counterparts

See the [nine native patches and their bases](patches/README.md) and the companion [Web patch directory](https://github.com/dragonsn/H3LiveChat/tree/master/patches). The branch contains the deployed native changes. Alternative experiments such as the INT4 sweep are separate.

1. **Tail and canvas** (`7eea780`). POST `/v1/videos` with `X-H3-Tail: 7` to export the final seven slots per channel. GET `/v1/videos/{id}/content?variant=h3-tail` returns a safetensors file with F32 `video` shaped `[24,7,H,W]`. On input, `h3_live_prefix_v1` freezes 2 or 7 slots. The active exporter is in `serve/http.cpp`. The unused two-slot helper in `serve/latent_tail.h` predates the deployed path. See `context-18769-{tela,web}.patch`, `h3-prefix-web.patch` and `live-latent-web.patch`. The kernel delta selects the dense scatter template via the tag in `chunked.cu` and fixes indentation in `wgemm.cu`.
2. **Speech overlap** (also in `7eea780`). `h3_live_quiet_v1=22` requires seven frozen video slots. Encode silence and mask the corresponding audio ticks. See `live-latent-7-{tela,web}.patch`. Seven denotes latent time positions, independent of DiT sampling steps.
3. **Anchor** (`7b9bc4c`). `X-H3-Anchor: capture` adds 24 pairs of means and sample deviations to the tail metadata. A later canvas can send `h3_anchor_v1` with `reference` and `strength`. After sampling, the adjustment ramps over ten slots and preserves the seven frozen slots. See `anchor-{native,web}.patch`.
4. **Step telemetry** (`46ca42d`). Capture the actual block-zero attention choice per step in `tela.attention_steps` for each video job. See `perf-top5-native.patch` and `perf-top5.patch`.
5. **Early download** (`5c575ff`). `X-H3-Early-Tail: 1` with tail export allows download during the `encoding` state. A single CPU writer owns copied media while the next job proceeds. See `perf-top5-vertical-native.patch`, `perf-top5-vertical.patch` and `perf-vertical-live.patch`.
6. **Split history** (`0b7bc7c`). See `split-history-native.patch` and `split-history-web.patch`. The deployed Web changes span `app/engine.py`, `handoff.py`, `refresh.py`, `native_worker.py`, idle, server, UI and launchers. `app/media.py` handles HTTP transport. `app/latent.py` is separate from the split canvas builder.

### Split contract

The pulse path uses 384x640, 4 or 8 sampling steps, full denoise and no custom sigmas. Web sends the real boundary in `video` and, on a refresh, adds `h3_read_v1` (F32, `[24,7,40,24]`) blended 90% toward the selected root. The native path checks the seven-slot mask, finite values, initial sigma 1 and T in 27, 32, 37 or 42. It swaps only the conditioning prefix for `run_dit`, restores the real boundary in both the result and request, then applies anchor correction and decodes. Expect paired `split_in` and `split_out` logs. With the switch off or no second tensor the regular path runs.

CLI request mode uses `tela render --request input.safetensors -o latent.safetensors`. The argument after `-o` is a filename. With `-o latent`, the name is literally `latent`. The request path writes a full F32 video tensor and bypasses split. Web handoff uses the HTTP sidecar described above.

## Rebuild from a full Git clone

Use Python 3.9+, Git, Windows tar, Visual Studio 2022 C++ with MSVC 14.38, CMake, Ninja and CUDA Toolkit 12.8.93. The tested build used CMake 4.3.3 and SM 89. Open an x64 developer prompt or use the default VS Community installation. Choose a fresh destination outside the clone.

```bat
git switch h3livechat
tools\live-7\compile.cmd D:\tmp\tela-rebuild -j 10
```

The [build script](tools/live-7/build.py) exports pinned Git trees, reverses the bundled live7 patch for the legacy pair, then builds live7, anchor and split. It reuses the anchor build directory for split after saving the anchor executable. Collect the five files from the destination's `bin`. No model, service or generation is required. To build just the checked-out revision, run these commands.

```bat
cmake -G Ninja -S native -B build -DCMAKE_BUILD_TYPE=Release -DH3_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --target h3-cli h3 -j 10
```

The native `h3-cli` target always emits `tela.exe`. Only the legacy build supplies the release DLL. The original 12-16 build recompiled `dit.cpp` and the three serve translation units on the initial anchor build, linking the DiT object before the static libraries. The 12-17 link also placed the replacement `pipeline.cpp` object immediately after that DiT object. A normal clean CMake build uses the same source changes with different object placement. Paths embedded in CUDA and MSVC objects and PE timestamps also affect raw hashes.

## Release SHA256

```text
9f1299e0454df66e3102832b66d5ad6d6892711bf34490099b8566f6778085ca  tela.exe
fb6bf923902d71793a852b929bc441a78a2ead715e3cb89709c9ec8a20e6535d  tela-live7.exe
c9f9ee80ce04226e8cad3cbfcca97a9ed5629388e167123d411604991f83e6d9  tela-live7-anchor.exe
0b40e14719fb676a8e0cb92f91fdaed09cbbf333e21b1044b1d081921ebeda29  tela-live7-split.exe
46c780dd610e30d07d989cd4243555b0a8d5fe11ff32b05263500822b5d2b0a3  h3.dll
```

From a new staging directory, download and verify the originals before deployment.

```powershell
gh release download tela-v0.5.19-h3livechat-20261219 -R dragonsn/tela
if ($LASTEXITCODE) { throw 'Download failed' }
if ((Get-FileHash SHA256SUMS).Hash -ne 'AC6DD45622E780752770E4150EF0E66D4568556C125F46559FF97B7B1F75425A') { throw 'Unexpected manifest' }
Get-Content SHA256SUMS | ForEach-Object {
    $hash, $name = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $name -ErrorAction Stop).Hash -ne $hash) { throw "Mismatch in $name" }
}
```

## Verification on 2026-12-19

All native changes were recovered. The archived legacy, live7 and initial anchor source trees differ from their Git counterparts only by an unused header and line endings. All 932 files in the deployed anchor tree match after newline normalization. The split patch changes only `pipeline.cpp`. Its Git blob matches the deployment build input (SHA256 `0d3b631bf7fabafc1413701a274861c3245497396536cd3162ab8bcbd6590206` for the source file). The deployed Web patch reproduced all ten staged text files after newline normalization.

Two clean compilations were checked. The portable Git build above produced different raw hashes. The second used the verified original source paths and original link order, with all objects rebuilt in separate output directories. [compare_pe.py](tools/live-7/compare_pe.py) found **all five files identical after excluding only COFF, debug and export timestamps** in memory. The raw files were left untouched. Run `python tools/live-7/compare_pe.py ORIGINAL_DIR REFERENCE_BUILD_DIR` on matching-layout builds. Use the release checksums for deployment.

An independent rebuild confirmed that the historical working directory matters as well.
Use separate output trees for the three original source paths. Build the initial anchor tree at
`7b9bc4c`, then recompile `dit.cpp` and the three serve units against the `5c575ff` headers and sources.
Use the original long include paths for those units. For split, use the historical short include paths,
compile the verified `0b7bc7c` source as relative `pipeline.cpp` from its original working directory,
and link `dit.cpp.obj` then `lens.obj` before the libraries. Changing the directory alone can change
anonymous namespace identifiers. Keep all new objects and link outputs outside the archived inputs.
The portable script rebuilds the source snapshots without reproducing this machine-specific layout.

- All four deployed and rebuilt CLIs reported v0.5.19 ABI v5 and passed request-mode dry runs with `-o latent` and a missing-output negative check.
- 15 Web tests passed (`scripts.test_reanchor`, `scripts.test_anchor_toggle`). CPU replay of 100 archived anchor segments left the prefix intact with maximum absolute error 0.
- A temporary CPU harness ran the recovered header, tail, inpaint, split and anchor code against Web-built canvases with a stand-in for DiT. It checked 90/107/124/141 frames, disabled split, missing read tensor, prefix replacement and restoration, tail metadata, and rejection of bad masks, initial sigma, non-finite values and wrong shape.
- Strict perf lint passed. Strict style scan flagged nine prose comments (three on the pre-recovery live7 baseline). The original source is preserved. No server, GPU inference or end-to-end generation was run.

<details>
<summary>Raw SHA256 from the two local rebuilds, for provenance only</summary>

Git snapshot build

```text
658650425d1a09c1d9e0dcb7dd6546cc2cfa54731ab12bccb9f90977e5c7165c  tela.exe
6b6a4be5a0119d0ac1e83bbbe080c9fbac622eebb916446b09535f5f0836c877  tela-live7.exe
1f4bac0d41f73fee8399dad4efb8f99fdc6d4cbc3b51305b416cc441024af747  tela-live7-anchor.exe
4e68770e76d74e1ff13932d81ca49b1dc429831acdaa915fbfa24d46ebf359eb  tela-live7-split.exe
4b49ad7cec965469a49b057a0e5478eca52937840cf1b96517a1790ba0402c64  h3.dll
```

Historical paths and link order

```text
3d24246ef8a291f99a377fe9bef11a0c88ac7c097916e88eb731449500ee157e  tela.exe
b8a572fa7b63358a06ac3dbaa94c1d7764e5f02421ef9f58d773aaad65e517f7  tela-live7.exe
9d19fa85d2346f9dd0d84a5e096bc2953ce207458c598185382ae9f4ca9d72b3  tela-live7-anchor.exe
171eacbbef1d2eddb2fac9689d4ce11c116de00be0d6db62d9b139ff28d5ce75  tela-live7-split.exe
1291ba78a89c269a5c1d7e60418fd9a7bebbd515fed72ec4fa88410f79b11705  h3.dll
```

</details>

## Future upstream merges

Keep these pinned commits reachable. Fetch upstream tags and merge on a separate branch. Tela 0.5.20 changed `h3::` to `tela::` and `include/h3` to `include/tela`. Check the serve, pipeline and kernel changes against those renames before building new snapshots.
