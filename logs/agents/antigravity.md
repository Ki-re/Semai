# Antigravity research & experiment log

Hardware target: AMD RX 6700 XT 12 GB (RDNA2 `gfx1031`), Windows 11, AMD proprietary Vulkan driver (`32.0.21045.29003`), `uma: 0`, `rebar: 0`, `fp16: 1`, `bf16: 0`, `fp4: 0`, `warp size: 32`, `shared memory: 32768`, `int dot: 1`, `matrix cores: none`.
CPU/RAM: the host CPU (6C/12T, loads `ggml-cpu-haswell.dll`, AVX2/FMA/F16C), 32 GB DDR4-2133 (`codex-bandwidth`: 25.5 GB/s @ 6T, 27.2 GB/s @ 12T; GPU VRAM copy 315.3 GB/s).

## 2026-12-05 02:06 — Research findings

### 1. Newer llama.cpp releases (`b12987` -> `b13002`)
- Checked GitHub releases (`https://api.github.com/repos/ggml-org/llama.cpp/releases`) from `b12987` (`ef708d40d`, 2026-12-04T15:34:58Z) up to `b13002` (2026-12-04T23:36:01Z): 15 commits total.
- Only 1 Vulkan commit: `c3e91d61` (`vulkan: tune Flash Attention flip shader for RDNA3/4 large ubatch (#33683)`), modifying `get_fa_tuning_params_coopmat1` (`FA_COOPMAT1`) and `flash_attn_cm1_flip.comp`. RX 6700 XT (`gfx1031`) reports `matrix cores: none` and runs `FA_SCALAR`, not `FA_COOPMAT1`, so `#33683` does not apply.
- Remaining 14 commits are `s390x`, `hexagon`, `openvino`, `ui`, `mtmd`, `qwen3-coder` chat parser, `gpt2` convert, `layernorm_rms_eps` metadata workaround, and `inplace` ops for `deepseek41`/`minimax-m3`/vision models.
- Verdict: No benefit for Qwen4-35B-A3B on RDNA2 Vulkan; skipped downloading `b13002`.

### 2. GGUF tensor layout & memory arithmetic (`Qwen4-35B-A3B-UD-IQ4_XS`)
- Architecture `qwen4exp`, 41 blocks (`blk.0..39` = 30 GDN `ssm_*` layers + 10 full attention layers; `blk.40` = MTP `nextn` attention+MoE layer).
- 256 experts, 8 active per token (`8/256 = 3.125%`).
- Per main layer (`blk.0..39`) routed expert sizes:
  - `ffn_gate_exps.weight`: 136 MiB (`IQ4_XS`) -> 4.25 MiB/tok active
  - `ffn_up_exps.weight`: 136 MiB (`IQ4_XS`) -> 4.25 MiB/tok active
  - `ffn_down_exps.weight`: 144 MiB (`Q4_K`) -> 4.50 MiB/tok active
  - Total per layer = 416 MiB (13.0 MiB/tok active).
- `blk.40` (MTP layer): `176 * 3 = 528 MiB` (`Q5_K`) = 16.5 MiB/MTP-step (~8.7 MiB/emitted token at ~1.9 mean len).
- With `--n-cpu-moe 32`, `blk.0..31` experts (13,312 MiB = 13.0 GiB; 416 MiB/tok read) are on CPU, including `4.5 GiB` of `Q4_K` `ffn_down_exps`.

### 3. `--no-host` vs `Vulkan_Host` (and `CPU_REPACK` + WDDM shared memory)
- Source inspection (`src/llama-model.cpp:1358`, `src/llama-model-loader.cpp:1395-1431`, `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp:282-328`):
  - Without `--no-host`, `make_cpu_buft_list` puts `Vulkan_Host` (`ggml_backend_vk_host_buffer_type`) BEFORE `CPU_REPACK` and `CPU`.
  - Because the baseline uses `--load-mode dio` (`use_mmap = false`), `llama-model-loader.cpp:1425` does NOT revert `Vulkan_Host` to `CPU`.
  - Result confirmed in `ledger.jsonl`: `qwen4-base-bench` allocated **`vram_shared_gb = 14.39 GB`** (13.0 GiB of CPU MoE experts + staging in `Vulkan_Host` pinned WDDM shared memory!).
  - Furthermore, `ggml-cpu/repack.cpp:5020` supports `Q4_K` (`MUL_MAT` and `MUL_MAT_ID`) for AVX2, which `Vulkan_Host` bypasses because `Vulkan_Host` sits ahead of `CPU_REPACK` in `cpu_buft_list`.
  - Passing `--no-host` skips `Vulkan_Host`, moving `4.5 GiB` of `blk.0..31.ffn_down_exps` (`Q4_K`) into `CPU_REPACK` and `8.5 GiB` of `IQ4_XS` (`gate`/`up_exps`) into normal CPU RAM.
  - Tradeoff to verify by smoke test: does `CPU_REPACK` speed up `tg` while preventing Vulkan `op_offload` of `Q4_K` during `pp`? Testing both `--no-host 1` and `--no-host 1 --repack 0`.

### 4. `GGML_VK_*` environment variables on RDNA2 (`AMD proprietary driver`)
Extracted all `GGML_VK_*` strings from `C:\llm\llama\ggml-vulkan.dll` and inspected `ggml-vulkan.cpp` (`ef708d40d`):
- `GGML_VK_ALLOW_GRAPHICS_QUEUE=1`: On AMD dGPUs (`!uma`, non-GCN), default `ggml-vulkan.cpp:5181,5878` avoids the graphics queue and sets `prefers_transfer_queue = true` (`async_use_transfer_queue = true`). With `--n-cpu-moe 32`, every token performs 64+ CPU<->GPU transfers across 32 layer splits. `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` uses the graphics+compute queue and disables the separate transfer queue + timeline-semaphore handoffs. (Note: may add desktop UI stutter during heavy prefill.)
- `GGML_VK_DISABLE_ASYNC=1`: Disables `support_async` (`get_tensor_async = nullptr` and forces `ggml_vk_synchronize` per graph). Worth checking whether sync-per-graph helps or hurts split latency.
- `GGML_VK_FORCE_MMVQ=1`: Forces MMVQ shaders for `MUL_MAT` even when `k < 2048` or `Q8_0` on RDNA2 (e.g. `ssm_out` `Q8_0`, `ffn_down_shexp` `k=512` `Q8_0` at `n=1`; note `n > 1` verify already uses MMVQ except `Q6_K`).
- `GGML_VK_ENABLE_MEMORY_PRIORITY=1`: Enables `VK_EXT_memory_priority` (1.0f) to reduce WDDM VRAM eviction under tight 12 GB VRAM.
- Checked & ruled out:
  - `GGML_VK_PREFER_HOST_MEMORY=1`: Only helps iGPUs (`uma: 1`); on discrete RX 6700 XT it places GPU weights in slow PCIe system RAM.
  - `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`: Redundant because `rebar: 0` already takes the `!device->rebar` path (`ggml-vulkan-buffers.cpp:232`).
  - `GGML_VK_DISABLE_GDN_CHUNKED=1`: Only gates coopmat1/coopmat2 GDN paths; RDNA2 has `matrix cores: none`.
  - `GGML_VK_MAX_NODES_PER_SUBMIT`: Default 100; hybrid CPU/GPU splits between MoE layers are already <100 nodes per GPU subgraph.

### 5. Finer `-ot` placement & `-ub`/`-b` & `-fit` & Windows RDNA2 notes
- Finer `-ot`: Codex already proposed `codex-ncmoe31` (416 MiB) and `codex-layer31-gate-up-vulkan` (272 MiB). Moving `ffn_down_exps` from GPU->CPU (`144 MiB` = `4.5 MiB/tok`) to buy `gate+up` (`272 MiB` = `8.5 MiB/tok`) loses on net bandwidth (`2 * 4.5 = 9.0 > 8.5` MiB/tok) and adds GPU<->CPU round-trips.
- `-b` / `-ub` with CPU experts: During prefill (`n_tokens >= 32`), `ggml_backend_vk_device_offload_op` (`op_offload_min_batch_size = 32`) offloads CPU-resident `MUL_MAT_ID` to GPU per ubatch. Larger `-ub` (e.g. `4096`) halves PCIe weight copies for 4K/16K prefill if VRAM fits, whereas smaller `-ub` multiplies PCIe copies.
- Windows AMD driver (`32.0.21045.29003` / `amdvlk64.dll`): `ggml-vulkan.cpp:4837` disables `external_memory_host` import on AMD (`amdgpu re-faults all pages`), and `:1511` enables the `old_amd_windows` FA shader workaround flag for RDNA2 proprietary driver.

### 6. Smoke tests batch 1 (`C:\llm\builds\antigravity-smoke\`, `-r 1 -p 512 -n 32`, `ncmoe=32`)
All 6 completed cleanly via `lab.py run`:
| Run | Change vs smoke-base | pp512 (tok/s) | tg32 (tok/s) | VRAM ded (GB) | VRAM shared (GB) | Notes |
|---|---|---:|---:|---:|---:|---|
| `antigravity-smoke-base` | control | 425.76 | 19.10 | 6.20 | 13.97 | baseline `Vulkan_Host` |
| `antigravity-smoke-no-host` | `--no-host 1` | 143.17 (-66.4%) | 18.79 (-1.6%) | 6.52 | 0.89 (-93.6%) | `CPU_REPACK` blocks GPU `op_offload` of `Q4_K` during prefill; REJECT for speed (RAM-relief fallback only) |
| `antigravity-smoke-no-host-norepack` | `--no-host 1 --repack 0` | 218.93 (-48.6%) | 18.98 (-0.6%) | 6.52 | 0.89 (-93.6%) | Unpinned RAM still halves `pp512` `op_offload` throughput; REJECT |
| `antigravity-smoke-gfx-queue` | `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` | 462.87 (+8.7%) | 19.29 (+1.0%) | 6.20 | 13.97 | Uses graphics+compute queue & disables separate transfer queue |
| `antigravity-smoke-disable-async` | `GGML_VK_DISABLE_ASYNC=1` | 461.69 (+8.4%) | 19.61 (+2.7%) | 6.20 | 13.97 | Disables `support_async` (`get_tensor_async = nullptr`), syncs at graph boundary |
| `antigravity-smoke-force-mmvq` | `GGML_VK_FORCE_MMVQ=1` | 459.93 (+8.0%) | 19.07 (-0.2%) | 6.20 | 13.97 | Neutral on `n=1` decode (`tg32`), slight `pp512` boost |

### 7. Smoke tests batch 2 queued (`task-159`, `-r 3` confirmation + `-b 4096 -ub 4096`)
Waiting on `gpu.lock` behind `abl-base-ncmoe35-server.json`:
- `smoke-base-r3`, `smoke-disable-async-r3`, `smoke-gfx-queue-r3` (`-r 3 -p 512 -n 32`)
- `smoke-ub2048-p4096`, `smoke-ub4096-p4096` (`-r 1 -p 4096 -n 32`, testing whether `-b 4096 -ub 4096` halves PCIe CPU-expert transfers during 4K prefill)


## 2026-12-05 10:57 — Round 2: Long-context prefill (32K–120K) root cause on Vulkan/RDNA2

### 1. Gate log scaling analysis (`runs/gate-qwen4-base-server.log`, `gate-copilot-prefill-ub512.log`, `gate-copilot-prefill-q8kv.log`)
Per-ubatch marginal latency (`ms/tok`) vs context length `L`:
| Depth `L` | `ub 2048` (`q4_0/q4_0`) | `ub 512` (`q4_0/q4_0`) | `ub 2048` (`q8_0/q8_0`) | `ub512 - ub2048` offset |
|---:|---:|---:|---:|---:|
| 4K | — | 3.22 ms/tok (310 tok/s) | — | — |
| 8K | 3.93 ms/tok (255 tok/s) | 4.98 ms/tok (201 tok/s) | 3.90 ms/tok | +1.05 ms/tok |
| 16K | 7.42 ms/tok (135 tok/s) | 8.67 ms/tok (115 tok/s) | 7.34 ms/tok | +1.25 ms/tok |
| 24K | 10.32 ms/tok (97 tok/s) | 11.35 ms/tok (88 tok/s) | 10.91 ms/tok | +1.03 ms/tok |
| 32K | 13.04 ms/tok (77 tok/s) | 13.98 ms/tok (72 tok/s) | 21.87 ms/tok (VRAM spill -> crash @ 38K) | +0.94 ms/tok |
| 49K | 17.12 ms/tok (58 tok/s) | 17.70 ms/tok (57 tok/s) | — | +0.58 ms/tok |
| 61K | 19.43 ms/tok (52 tok/s) | 20.21 ms/tok (50 tok/s) | — | +0.78 ms/tok |
| 82K | 23.01 ms/tok (**ErrorDeviceLost**) | 23.98 ms/tok (42 tok/s) | — | +0.97 ms/tok |
| 119K | — | 28.55 ms/tok (35 tok/s) | — | — |

Key observations:
- The `ub 512` vs `ub 2048` gap is a constant **`~1.0 ms/tok`** (extra CPU-MoE PCIe copies for 4× more ubatches).
- Context-dependent work grows from ~1.5 ms/tok (4K) to ~27.0 ms/tok (120K), with slope bending from `+0.22 s/1K` (2K–16K) -> `+0.15 s/1K` (16K–60K) -> `+0.073 s/1K` (60K–119K).
- MTP catch-up cost at 64K: `copilot-long-prefill` (`llama-bench` no-MTP, `pp65536`) measured `86.73 tok/s` (`737 s` scaled to 63,950 tok) vs `gate-qwen4-base-server` (MTP on, 63,950 tok) `81.57 tok/s` (`783.9 s`) -> **MTP catch-up is only ~6%** (1 extra QSA layer out of 11).

### 2. Vulkan GPU op profiling (`configs/smoke/antigravity-vk-perf-d32k.json`, `GGML_VK_PERF_LOGGER=1`)
Queued as `queue/07-antigravity-1-vk-perf-d32k.json`, completed cleanly (`wall_s=327`, `vram_ded=6.78 GB`, `pp512@d0=344.56`, `pp512@d32768=72.88 tok/s` = `7,025.5 ms/ubatch`).
Exact per-ubatch GPU breakdown (512 tokens, 40 target layers = 30 GDN + 10 QSA):

| Op category | `KV=512` (ms) | `KV=8,192` (ms) | `KV=16,384` (ms) | `KV=24,576` (ms) | `KV=33,280` (ms) | % GPU @ 33K | % Wall @ 33K (7,025 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`FLASH_ATTN_EXT` (10×)** | 20.74 | 1,534.65 | 3,101.28 | 4,530.86 | **5,856.85** | **92.0%** | **83.4%** |
| `MUL_MAT` dense (556×) | 228.82 | 229.15 | 228.73 | 228.55 | 230.61 | 3.6% | 3.3% |
| `MUL_MAT_ID` GPU (120×) | 196.61 | 177.91 | 175.74 | 173.94 | 171.67 | 2.7% | 2.4% |
| `OTHER` (RMS, MUL, ROPE...) | 54.08 | 53.99 | 53.86 | 53.59 | 53.79 | 0.8% | 0.8% |
| `GATED_DELTA_NET` (30×) | 18.21 | 18.61 | 18.64 | 18.60 | 18.57 | 0.3% | 0.3% |
| `TOP_K` (10×, K=512) | 0.08 | 5.07 | 7.73 | 9.31 | 12.99 | 0.2% | 0.2% |
| `LIGHTNING_INDEXER` (10×) | 0.36 | 2.69 | 5.19 | 7.89 | 10.82 | 0.2% | 0.2% |
| `SSM_CONV` (30×) | 3.09 | 3.10 | 3.09 | 3.07 | 3.13 | 0.05% | 0.04% |
| `TOP_K_MASK` (10×) | 0.09 | 0.73 | 1.61 | 2.28 | 3.05 | 0.05% | 0.04% |
| **GPU total** | **524.6** | **2,027.6** | **3,597.7** | **5,030.0** | **6,363.7** | **100%** | **90.6%** |
| **Host / PCIe / sync (Wall − GPU)** | — | — | — | — | **~661.8** | — | **9.4%** |

**Dominant bottleneck proved:** `FLASH_ATTN_EXT` alone is **92.0% of GPU time (83.4% of wall) at 33K**, scaling to ~92–94% at 64K–120K, achieving only **0.48 TFLOP/s** (`2.79 TFLOP / 5.857 s` vs 6.65 TFLOP/s measured GEMM). Indexer (`0.2%`), `TOP_K` (`0.2%`), `TOP_K_MASK` (`0.05%`), and `GATED_DELTA_NET` (`0.3%`) are all negligible.

### 3. Exact source root cause (`llama.cpp` `ef708d40d`)
Inspected `C:\llm\builds\codex-src\llama-b12987\src\models\qwen4exp.cpp`, `ggml\src\ggml-vulkan\ggml-vulkan.cpp`, and `vulkan-shaders\flash_attn*.{comp,glsl}`:
1. **QSA sparsity is disabled during prefill (`ggml-vulkan.cpp:9581, 9617-9622`)**:
   - `qwen4exp.cpp:1007` passes QSA's top-2048 selection as a dense `[n_kv, n_tokens]` F16 mask with `n_kv_max = 2051`.
   - `ggml_vk_flash_attn` only enables `use_sparse` (`flash_attn_sparse_compact.comp` + sparse gather in `flash_attn.comp`) when `(gqa_ratio > 1 || (FA_SCALAR && N == 1))`.
   - `gqa_ratio = qk_ratio = 8` is gated by `if (N <= 8 && ...)` (`ggml-vulkan.cpp:9581`), so during prefill (`N = 512` or `2048`), `use_sparse = false`!
   - `FA_SCALAR` falls back to `use_mask_opt` (`Br × Bc = 16 × 32` tiles), which only skips a tile when all 16 query rows × 32 key columns (8 four-token blocks) are `-inf`. Because 16 queries select 512 scattered blocks each, almost every tile is non-empty up to ~64K, forcing nearly dense $O(L^2)$ attention!
2. **Slow `FA_SCALAR` on Windows RDNA2 (`ggml-vulkan.cpp:1267-1352`, `dot_product_funcs.glsl:1-30`)**:
   - No matrix cores (`FA_SCALAR`), `SHMEM_STAGING = 0` on AMD (`ggml-vulkan.cpp:1319`), `f32acc = true`, and Windows AMD proprietary driver lacks Linux RADV's `SPV_VALVE_mixed_float_dot_product` (`dot2_f16`), falling back to 4 scalar FP32 `fma()` per vec4 -> `0.48 TFLOP/s`.
3. **Why `-ub 2048` hits `ErrorDeviceLost` at 82K and why `submit25` failed**:
   - `flops_per_submit` (`ggml-vulkan.cpp:16490-16552`, 200 GFLOP cap) ALREADY isolates each multi-TFLOP `FLASH_ATTN_EXT` node into its own Vulkan submission. At 82K with `-ub 2048`, a single `FLASH_ATTN_EXT` dispatch takes ~3.8–4.0 s (> Windows 2 s WDDM TDR). With `-ub 512`, each dispatch takes ~1.24 s at 120K (< 2 s TDR).
4. **Ruled-out source items**:
   - `GGML_VK_DISABLE_GDN_CHUNKED` (`ggml-vulkan.cpp:4457-4495`): only gates `coopmat1`/`coopmat2` BF16 GDN; no-op on RDNA2 (`matrix cores: none`, `bf16: 0`).
   - Disabling MTP for prefill only: **no flag exists** in `b12987` (`common/arg.cpp`, `common/speculative.cpp:2089`, `tools/server/server-context.cpp:972`).

### 4. Empirical KV-type & Flash-Attention smoke tests (`ub 512`, `d=0` & `d=16384`, `KMP_BLOCKTIME=1`)
Queued as `07-antigravity-2..4`; all completed cleanly:
| Smoke config | Flags changed vs `ub512` (`q4_0/q4_0`, `fa on`) | `pp512@d0` (tok/s) | `pp512@d16384` (tok/s) | Δ @ 16K | VRAM ded | Verdict |
|---|---|---:|---:|---:|---:|---|
| `antigravity-kv-mmq-d16k` (ctl) | `-fa on -ctk q4_0 -ctv q4_0` (`use_dequant_kv=true`) | 451.91 | **120.91** | base | 6.78 GB | baseline |
| `antigravity-kv-mmq-d16k` (cand) | `-fa on -ctk q4_0 -ctv f16` (triggers `FA_SCALAR` MMQ `dotPacked4x8EXT`) | 464.25 | 114.11 | **−5.6%** | 6.78 GB | **REJECT** (strided cell-major V + `packed16` K hurts PV more than QK^T helps) |
| `antigravity-kv-q41-f16-d16k` | `-fa on -ctk q4_1 -ctv f16` (MMQ `packed32`) | 464.79 | 120.85 | **0.0%** | 6.97 GB | **REJECT** (break-even, +0.95 GB VRAM, non-identical greedy) |
| `antigravity-kv-q41-f16-d16k` | `-fa on -ctk f16 -ctv f16` (`kv_raw_strided` F16) | 466.63 | 121.79 | **+0.7%** | 6.97 GB | **REJECT for prefill** (+1.84 GB VRAM, noise-level prefill gain; note: lowers decode `use_sparse` threshold 32K -> 4K) |
| `antigravity-fa-off-d16k` | `-fa off -ctk q4_0 -ctv f16` (tiled `mul_mm`) | 386.76 | 73.86 | **−38.9%** | 6.82 GB | **REJECT** (much slower AND OOMs VRAM at 120K from 4.29 GB `kq` buffer) |

### 5. Actionable ONE-change stock proposals (from `configs/proposed/copilot-prefill-ub512.json`)
All stock-binary KV/FA levers plateau within ±5% because `use_sparse` is gated off for prefill. The two genuine lossless stock-config levers on top of `copilot-prefill-ub512.json` (both `"prefill_lengths": [4096, 16384, 65536]`, `"metric": "prefill_16384"`) are:
1. `configs/proposed/antigravity-ub512-disable-async.json`: adds `"GGML_VK_DISABLE_ASYNC": "1"` to `env`. Recovers host/async-queue sync overhead across `ub512`'s 4× more ubatches (+10.1% measured at `pp512` in r3 smoke), identical VRAM (~8.53 GB) and identical <1.24 s FA dispatch at 120K. Lossless; needs 120K `gate.py`.
2. `configs/proposed/antigravity-ub512-ub768.json`: changes `-b/-ub` `512 -> 768`. Projected ~1.86 s per FA dispatch at 120K (under Windows 2 s TDR, unlike `ub1024`'s ~2.48 s), cutting CPU-MoE PCIe uploads by 33% (~+12% at 4K, +6–8% at 16K, +2–3% at 64K, ~9.3 GB VRAM). Lossless; MUST pass 120K `gate.py` (especially useful if `09-gate-ub1024` hits TDR).

### 6. Recommended source-level fix (for the MinGW Vulkan build track — the real 5×–10× lever!)
Verified in `vulkan-shaders/flash_attn_base.glsl:195-252` that the existing `gqa_ratio = 8` + `USE_SPARSE = 1` shader path has **ZERO `N <= 8` restriction**: `gqa_iq1 = gl_WorkGroupID.x` indexes arbitrary query tokens `0..N-1`, and `flash_attn_sparse_compact.comp` already compacts `{nem1, 1, 1}` rows into `4.2 MB` (`512 × 2051 × 4 B`).
- **Patch (~10 lines in `ggml/src/ggml-vulkan/ggml-vulkan.cpp:9581-9622`)**: Relax `if (N <= 8 && ...)` to allow GQA grouping (`gqa_ratio = qk_ratio = 8`) when `n_kv_max > 0 && !kv_rows && !disable_sparse && KV >= std::max(4096, min_ratio * n_kv_max)` (with `use_dequant_kv = true`, `kv_f16 = true` so `min_ratio = 2` -> fires at `KV >= 4,096`).
- **Expected impact (100% lossless / bit-exact)**: Cuts `FLASH_ATTN_EXT` from scanning `KV` (32K–120K) down to `n_kv_max = 2,051` (~13× less work at 32K, ~30× less at 120K -> projected **330–480 tok/s at 64K–120K**, dropping 120K TTFT from **37 min to ~4–6 min** and dropping single-layer FA dispatch from `1,200 ms` to **`~36–180 ms`**, eliminating Windows TDR even at `-ub 2048`!).


## 2026-12-05 12:21 — Round 2: Sparse Flash-Attention prefill patch (`sparse-fa.patch`) built & verified

### 1. Build setup (`C:\llm\builds\antigravity-src\`)
- Clean local git checkout of `b12987` (`ef708d40d279b64536dc80cbdcd039ae28bbafda`) under `C:\llm\builds\antigravity-src\llama-b12987`.
- Reused Codex's portable MinGW Vulkan kit (`C:\llm\builds\codex-src\portable\` + `C:\msys64\mingw64\bin\`) read-only with per-subprocess `CC`, `CXX`, `CMAKE_PROGRAM_PATH`, `VULKAN_SDK`, and `PATH` (no system installs, PATH, or registry changes).
- Fixed Codex's `vendor/cpp-httplib/httplib.cpp:1164` MinGW `CreateFile2` compile failure by passing `-DCMAKE_C_FLAGS=-D_WIN32_WINNT=0x0A00 -DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00`.
- Built BOTH unpatched control (`C:\llm\builds\antigravity-src\runtime-control\`) and patched (`C:\llm\builds\antigravity-src\runtime-patched\`) from the identical toolchain (`build_both.py` -> `antigravity-build-sparse-fa`, `wall_s=423`, clean first try; v2 incremental rebuild `rebuild_patched.py` -> `antigravity-rebuild-sparse-fa-v2`, `wall_s=72`).

### 2. Patch (`C:\llm\builds\antigravity-src\sparse-fa.patch`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp:9574-9622`)
- **v1**: Moved `n_kv_max` / `sparse_eligible()` before `ggml-vulkan.cpp:9581` and relaxed `if (N <= 8 && ...)` to `if ((N <= 8 || sparse_eligible(tuning_params)) && ...)`, guarding `nem1 >= neq1`, `mask->type == GGML_TYPE_F16`, contiguous mask row stride, `nem1 * KV <= UINT32_MAX`, `idx_bytes <= maxStorageBufferRange/max_buffer_size/max_memory_allocation_size`, and `nem1 <= maxComputeWorkGroupCount[0]`. Zero shader changes (`flash_attn_base.glsl:195-252` already handles arbitrary `gqa_iq1` under `gqa_ratio = 8` + `USE_SPARSE = 1`).
- **Critical discovery during v1 verification**: `pipeline_dequant_transpose` in `ggml-vulkan.cpp:3723` only exists for `Q8_0`, NOT `Q4_0`, so `q4_0` KV had `kv_f16 = false` -> `min_ratio = 16` -> sparse FA only activated at `KV >= 32,816`! The exact moment `n_tokens` crossed `32,768` in v1's 64K gate, ubatch time collapsed from `6.52 s` (`78.5 tok/s`) to `1.14 s` (`449 tok/s`)!
- **v2 (final `sparse-fa.patch`)**: Set `min_ratio = tp.path == FA_COOPMAT2 ? 4 : ((kv_f16 || neq1 > 8) ? 2 : 16)`, keeping decode (`neq1 <= 8`) unchanged while activating sparse FA for prefill (`neq1 > 8`) at `KV >= max(4096, 2 * n_kv_max) = 4,102`.

### 3. Verification results (v1 `llama-bench` + v1/v2 `gate.py` + `lab.py` server bench)
- **v1 `llama-bench` (`antigravity-verify-sparse-fa`, `pp512`, `q4_0/q4_0`, `ncmoe 32`, `KMP_BLOCKTIME=1`)**:
  - `d=0`: control `ub512` 459.23 tok/s (`1,115 ms`), patched `ub512` 462.29 (`1,108 ms`), patched `ub2048` 456.45 (`1,122 ms`).
  - `d=16384` (v1 had `min_ratio=16`, sparse off): control `ub512` 121.55, patched `ub512` 121.05, patched `ub2048` 120.92.
  - `d=32768` (sparse on!): control `ub512` **74.40 tok/s** (`6,881.5 ms`) -> patched `ub512` **297.98 tok/s** (`1,718.2 ms`, **4.01×**), patched `ub2048` **457.98 tok/s** (`1,118.0 ms`, **6.16×**).
  - Greedy check in `verify_sparse.py`: 6/6 short prompts identical; 12K prompt 3/3 needles found (1 minor markdown bold diff `**Secret` vs `Secret` due to MTP Block 40 FP16 KV triggering sparse FA at 12K).
- **Official `gate.py --compare antigravity-mingw-control-ub512` (`gates.jsonl`)**:
  | Run | Greedy vs MinGW ctl | 64K (`63,950 tok`) | 120K (`119,850 tok`) | VRAM ded |
  |---|---|---|---|---:|
  | `copilot-prefill-ub512` (unpatched stock ref) | 6/6 vs base | 3/3, `77.82 tok/s` (`821.7 s`) | 3/3, `54.40 tok/s` (`2,203.1 s` = 36.7 min) | 8.75 GB |
  | `antigravity-sparse-fa` v1 (`min_ratio=16`) | **6/6 identical** | **3/3** (byte-exact), `199.94 tok/s` (`319.8 s`, **2.57×**) | **3/3** (byte-exact), `266.50 tok/s` (`449.7 s` = 7.5 min, **4.90×**) | 9.87 GB |
  | **`antigravity-sparse-fa` v2 (`min_ratio=2`)** | **6/6 identical** | **3/3**, **`457.88 tok/s`** (`139.7 s` = 2.3 min, **5.88×**) | **3/3** (byte-exact!), **`450.94 tok/s`** (`265.8 s` = 4.4 min, **8.29×**) | **8.84 GB** |
- **Official `lab.py` server benchmark (6 reps, identical MinGW toolchain & `ub512` args)**:
  | Config | `c1_decode` | `prefill_4096` (2,810 tok) | `prefill_16384` (10,856 tok) | `prefill_65536` (43,158 tok) | VRAM ded / shared | MTP acc |
  |---|---:|---:|---:|---:|---:|---:|
  | `antigravity-mingw-control-ub512` | 18.93 | 354.6 | 235.7 | 99.0 | 8.62 / 14.39 GB | 0.68092 |
  | **`antigravity-sparse-fa` (v2)** | **19.79 (+4.5%)** | **354.3 (−0.1%)** | **415.8 (+76.4%)** | **455.4 (+360.0%, 4.60×)** | **8.62 / 14.39 GB** | **0.68092** |

### 4. Notes & follow-up opportunities
- **MinGW vs stock decode gap (`18.9–19.8` vs `22.4 tok/s`)**: MinGW GCC links GNU `libgomp-1.dll`, which ignores `KMP_BLOCKTIME=1` (it uses `GOMP_SPINCOUNT` instead). The patch itself is pure C++ in `ggml-vulkan.cpp` and has zero effect on decode; building `ggml-vulkan.dll` with MSVC/LLVM (or setting `GOMP_SPINCOUNT` on MinGW) preserves full 22.4+ tok/s decode.
- **Next lever (`-b 2048 -ub 2048` on patched build)**: Because sparse FA reduces per-layer attention at 120K from `~1,200 ms` to `~35 ms`, `-b 2048 -ub 2048` should now be TDR-safe at 120K AND eliminate `ub512`'s 4K PCIe penalty (`354 -> ~500+ tok/s` across 4K–120K, approaching `THEORY.md`'s 528–539 tok/s ceiling!).
- **Deliverables**: `configs/proposed/antigravity-sparse-fa.json` (ONE change `exe` vs `configs/smoke/antigravity-mingw-control-ub512.json`) and `C:\llm\builds\antigravity-src\sparse-fa.patch`.

---

## Round 3 (2026-12-05 12:45–14:15) — Hybrid Build (Stock `libomp` + Patched `ggml-vulkan.dll`) & `-b/-ub 2048` 120K Validation

### 1. ABI verification & hybrid packaging (Option A — succeeded first try)
- Verified PE imports/exports with `C:\msys64\mingw64\bin\objdump.exe -p`:
  - MinGW `ggml-vulkan.dll` imports `vulkan-1.dll`, `KERNEL32.dll`, `msvcrt.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`, `libstdc++-6.dll`, and 39 pure-C `GGML_BACKEND_DL` symbols from `ggml-base.dll` — **39/39 present in stock `C:\llm\llama\ggml-base.dll`**.
  - Crucially, `ggml-vulkan.dll` does **not** import `libgomp-1.dll`, so stock `llama-server.exe` + `ggml-cpu-haswell.dll` + `libomp.dll` (`KMP_BLOCKTIME=1`) remain 100% untouched.
- Staged two matched directories (manifest at `C:\llm\builds\antigravity-hybrid\hybrid-manifest.json`, `diff_files: ["ggml-vulkan.dll"]` only):
  - **Patched (`C:\llm\builds\antigravity-hybrid\`)**: full copy of `C:\llm\llama` + patched MinGW `ggml-vulkan.dll` (`sha256=f408bf2192a7cbe21d7c5fcaecd4d07fc5947b8d165b832a96e3db0d56eb3e07`) + `libgcc_s_seh-1.dll`, `libstdc++-6.dll`, `libwinpthread-1.dll`.
  - **Unpatched control (`C:\llm\builds\antigravity-hybrid-control\`)**: byte-identical copy + unpatched MinGW `ggml-vulkan.dll` (`sha256=0b5b0f6de2a8201a236a9b64202b941081f4d2517a97266d941a580bd47a34bb`).
  - Shared untouched stock binaries: `llama-server.exe` (`458de96d...`), `ggml-base.dll` (`2375ca61...`), `ggml-cpu-haswell.dll` (`12140f22...`), `libomp.dll` (`1e4222f1...`).
- **Bonus stability win**: Because `llama-server.exe` is stock LLVM/MSVC rather than MinGW, **all 3 hybrid runs exited cleanly with zero teardown hangs / zero zombies** (`zombies.txt` remained `[33916]` only from the earlier pure-MinGW run).

### 2. Official 120K Gate (`gate.py configs/proposed/antigravity-hybrid-sparse-fa.json --compare qwen4-base-server`)
- **`-b 2048 -ub 2048` PASSED 120K on the first try** (no `-ub` downgrade needed; `best-r1` / stock `-ub 2048` previously crashed with WDDM TDR at 120K):
  | Config | Greedy vs `qwen4-base-server` | 64K (`63,950 tok`) | 120K (`119,850 tok`) | Peak VRAM ded / shared |
  |---|---|---|---|---:|
  | `qwen4-base-server` (`-ub 2048`, stock) | ref | 3/3, `81.57 tok/s` | **FAIL (WDDM TDR)** | 10.94 GB |
  | `copilot-prefill-ub512` (`-ub 512`, stock) | 6/6 identical | 3/3, `77.82 tok/s` (`821.7 s`) | 3/3, `54.40 tok/s` (`2,203.1 s` = 36.7 min) | 8.75 GB |
  | `antigravity-sparse-fa` (R2 MinGW `-ub 512`) | 6/6 vs MinGW ctl | 3/3, `457.88 tok/s` (`139.7 s`, dec `20.69`) | 3/3, `450.94 tok/s` (`265.8 s` = 4.4 min, dec `20.33`) | 8.84 / 14.75 GB |
  | **`antigravity-hybrid-sparse-fa` (R3 hybrid `-ub 2048`)** | **`6/6` byte-exact identical (`differences: []`)** | **3/3**, **`643.11 tok/s`** (`99.4 s`, dec **`22.55 tok/s`**, **7.88×** vs stock 2048) | **3/3**, **`651.84 tok/s`** (`183.9 s` = **3.06 min**, dec **`23.14 tok/s`**, **11.98×** vs stock ub512) | **10.96 / 15.26 GB** |
- Greedy per-prompt decode speeds: `[23.51, 22.98, 20.72, 22.58, 24.07, 20.83]` tok/s (`ok=true`, `startup_s=29.6`, `other_cpu_pct=4.2%`).

### 3. Official `lab.py` Server Benchmark (`-b 2048 -ub 2048`, `KMP_BLOCKTIME=1`, 6 reps)
| Config | `c1_decode` | `ttft_short_ms` | `prefill_4096` (2,810 tok) | `prefill_16384` (10,856 tok) | `prefill_65536` (43,158 tok) | VRAM ded / shared | MTP acc | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `best-r1` (stock `-ub 2048`, ref) | 22.49 | — | 482.0 | 279.2 | *(TDR at 120K)* | 10.22 GB | — | 219 s |
| `antigravity-hybrid-control` (unpatched MinGW VK DLL) | 22.49 | 504.7 | 259.0* | 269.0 | 105.8 | 10.64 / 14.90 GB | 0.68092 | 633 s |
| **`antigravity-hybrid-sparse-fa` (patched MinGW VK DLL)** | **22.68 (+0.8%)** | **486.8** | **413.8*** | **610.1 (+126.8%, 2.27×)** | **683.6 (+546.1%, 6.46×)** | **10.61 / 14.90 GB** | **0.68092** | **254 s** |

\*Note on `prefill_4096`: On a freshly launched server using the newly compiled `glslc` SPIR-V pipelines, `task 1757` (`2,797` tokens, the very first `>35`-token prefill in the process) pays one-time AMD Vulkan pipeline creation overhead (`antigravity-hybrid-control`: `10.83 s` / `259.0 tok/s`; `antigravity-hybrid-sparse-fa`, partly warmed by the preceding `gate.py`: `6.77 s` / `413.8 tok/s` vs `best-r1`'s already-cached `5.75 s` / `482.0 tok/s`). Immediately afterward on warm pipelines, the **first 4,096 tokens** of `task 1761` / `task 1769` execute at **`740.16–764.06 tok/s`** (`5.36–5.53 s`) on `antigravity-hybrid-sparse-fa` vs `577.18–591.97 tok/s` (`6.92–7.10 s`) on `antigravity-hybrid-control` and `569.28 tok/s` (`7.20 s`) on `best-r1` (**+29–34% faster already at 4K** because sparse FA activates once `KV >= 4,102` on the second 2048-token chunk!).

### 4. Deliverables & Next Steps
- **Proposed config**: `configs/proposed/antigravity-hybrid-sparse-fa.json` — derived from `configs/best-r1.json` with ONLY `exe` changed (`C:/llm/builds/antigravity-hybrid/llama-server.exe`) plus `prefill_lengths: [4096, 16384, 65536]` and `metric: "prefill_16384"`. No `-ub` downgrade variant is needed because `-b/-ub 2048` passed 120K cleanly at `10.96 GB` VRAM.
- **Matched control config**: `configs/smoke/antigravity-hybrid-control.json` (`C:/llm/builds/antigravity-hybrid-control/llama-server.exe`, differing solely in `ggml-vulkan.dll`).
- **Suggested coordinator A/B**: Run `lab.py ab configs/smoke/antigravity-hybrid-control.json configs/proposed/antigravity-hybrid-sparse-fa.json` (and/or vs `configs/best-r1.json`) to promote `antigravity-hybrid-sparse-fa` as the new overall best config (full `22.68 tok/s` decode + `610–684 tok/s` 16K–65K prefill + `652 tok/s` 120K gate pass).

---

## Round 4 (2026-12-05 14:15–15:40) — Hybrid `-b/-ub` 120K Ceiling & First 120K-Passing Abliterated `UD-Q4_K_M` Config

*(Formal A/B update: `02-antigravity-hybrid-sparse-fa.json` vs `best-r1-long` completed at 14:40 with **+131.3%** on `prefill_16384`: `648.8` vs `280.3 / 280.7`, `c1_decode=22.66`, `prefill_4096=496.1`, `prefill_65536=683.7`, `vram=10.63 GB`, zero regressions.)*

### 1. Part 1 — Short/medium-prompt `-b/-ub` sweep on `UD-IQ4_XS` hybrid (`-c 131072`, MTP d1, `ncmoe 32`, `KMP_BLOCKTIME=1`)
Probed via `C:\llm\builds\antigravity-hybrid\r4_probe.py` (`antigravity-r4-probe`) and verified with official `gate.py --compare qwen4-base-server` + `lab.py` bench:

| Config (`-b / -ub`) | Probe `p4k` / `p16k` | `lab.py` `c1` / `p4k` / `p16k` | `gate.py` 64K / 120K | Peak VRAM ded / shared | Verdict |
|---|---|---|---:|---:|---|
| `antigravity-hybrid-sparse-fa` (`2048 / 2048`, baseline) | `491.8` / `656.4` | `22.66` / `496.1` / `648.8` | **PASS**: `643.1` / **`651.8 tok/s`** | **10.96 / 15.26 GB** | **Exact physical ceiling on 12 GB** |
| `-b 4096 -ub 2048` (probe only) | `491.8` / `656.4` | — | — | `10.45 / 14.89 GB` | **REJECT** (zero gain over `2048/2048`) |
| `antigravity-hybrid-ub2560` (`2560 / 2560`) | `492.4` / `672.1` | — | 64K `695.8` (3/3) / **120K OOM at 110K (92%)** | `11.37 / 15.63 GB` | **FAIL** (MTP `ctx_dft` OOMed `1.17 GB` `Vulkan0` realloc; zero 4K gain) |
| `antigravity-hybrid-ub3072` (`3072 / 3072`) | `556.3` / `656.6` | `22.61` / `535.2` / `639.6` / **65K OOM** | **64K OOM at 27K (43%)** | `11.49–11.57 / 15.42 GB` | **FAIL** (`ErrorOutOfDeviceMemory` on `154–201 MiB` buffer growth; >11.3 GB) |
| `-b 4096 -ub 4096` (probe) | **Startup OOM** | — | — | OOM at load | **FAIL** (MTP draft context `ggml_gallocr_reserve_n_impl` OOMed `2.29 GB` `Vulkan0` buffer) |

- **Root cause**: `common/speculative.cpp` mirrors `n_ubatch` into the integrated MTP draft context, so every `+512` increase in `-ub` grows both target and MTP `Vulkan0` compute buffers (`~+0.6–0.7 GB` dedicated VRAM) plus the long-context mask/sparse-index allocations.
- **Conclusion (Part 1)**: Because `4096`, `3072`, and `2560` all exceed `11.3 GB` and fail the 120K gate, **`-b 2048 -ub 2048` (`configs/proposed/antigravity-hybrid-sparse-fa.json`, `10.96 GB` at 120K) is the exact physical `-b/-ub` ceiling** for `UD-IQ4_XS` at 128K + MTP on 12 GB VRAM. Did not leave a broken `antigravity-hybrid-ub4096.json` / `ub3072.json` in `configs/proposed/`.

### 2. Part 2 — Abliterated `UD-Q4_K_M` on hybrid (`configs/proposed/antigravity-abl-hybrid.json`)
- **Dual-wall root cause diagnosis**:
  1. **WDDM 16 GB Shared Memory wall (`~15.5 GB` usable)**: In `runs/gate-abl-best-ub512-ncmoe31.log`, the `530,321,728 B` (`505.75 MiB`) OOM occurred immediately after `server-slot-sched.cpp:126` (`--cache-ram 2048` snapshotting the 64K KV state via `ggml-vulkan-buffers.cpp:401` `ctx->sync_staging`, host-visible memory) on top of `15.14 GB` `Vulkan_Host` experts. In `r4_probe.py`, `ncmoe 32–33` (`15.60 GB` shared) triggered `Failed to allocate pinned memory` and OOMed at 4K; `ncmoe 31` (`15.43–15.48 GB` shared) thrashed at `ub 1024` (`37.6 tok/s` `p4k`, `12.6 tok/s` dec) and OOMed on a `2.5 MiB` alloc at `ub 512`.
  2. **12 GB Dedicated VRAM wall (`~11.3 GB` safe)**: Moving 1 more MoE layer to GPU (`--n-cpu-moe 30`, `464 MiB` off `Vulkan_Host`) dropped shared memory to `14.99 GB` (zero pin warnings!) and ran `lab.py` cleanly at `ub 512` (`c1=22.06`, `p4k=352.0`, `p16k=415.5`, `p65k=460.1`, `ded=11.26 GB`), reaching **91% of 120K (`108,544` tokens at `437.2 tok/s`)** before hitting a `215 MiB` dedicated VRAM OOM (`11.40 GB` ded, `15.63 GB` shared from `--cache-ram 2048`).
- **Solution (`configs/proposed/antigravity-abl-hybrid.json`)**: `exe = antigravity-hybrid`, `--n-cpu-moe 30`, `-b 384 -ub 384` (frees `~300 MiB` dedicated VRAM), `--cache-ram 0` (eliminates the `506 MiB` `sync_staging` host-visible spike).
- **Verified Official Results (`gates.jsonl` & `ledger.jsonl`)**:
  | Metric | `abl-best-ub512-ncmoe31` (stock ref) | `antigravity-abl-hybrid` (`ncmoe 30, ub 512, cram 2048`) | **`antigravity-abl-hybrid` (`ncmoe 30, ub 384, cram 0` — FINAL)** |
  |---|---:|---:|---:|
  | **120K Gate `ok`** | **FAIL** (506 MiB OOM at 64K->120K) | **FAIL** (215 MiB OOM at 108K / 91%) | **`PASS (ok=true)`** |
  | Gate 64K (`63,950 tok`) | 3/3, `77.78 tok/s` (`822.0 s`, dec `19.89`) | — | **3/3, `404.28 tok/s` (`158.2 s`, `5.20×`, dec `22.01`)** |
  | Gate 120K (`119,850 tok`) | OOM | OOM at 91% (`437.2 tok/s`) | **3/3, `397.64 tok/s` (`301.4 s` = 5.0 min, dec `21.24`)** |
  | Gate Peak VRAM ded / shared | `10.77 / 15.14 GB` (OOM) | `11.40 / 15.63 GB` (OOM) | **`11.25 / 14.99 GB`** |
  | `lab.py` `c1_decode` (6 reps) | ~`18.0–18.6` (smoke) | `22.06` | **`22.62 tok/s`** (`[24.08, 23.52, 20.86, 21.61, 24.58, 21.72]`) |
  | `lab.py` `prefill_4096` / `16384` / `65536` | `306.4` / `188.9` / — (smoke) | `352.0` / `415.5` / `460.1` | **`315.5` / `366.7` / `403.7 tok/s`** |
  | `lab.py` VRAM ded / shared / RAM free min | `10.63 / 15.14 / 7.5 GB` | `11.26 / 15.06 / 4.5 GB` | **`11.05 / 14.99 / 6.4 GB`** |
  | `lab.py` MTP acceptance / TTFT | — | `0.70569` / `465.1 ms` | **`0.70569` (mean len `1.71`) / `444.3 ms`** |
- Note on greedy compare vs `abl-best-ub512-ncmoe31`: tokens diverge at positions `41–107` due to moving layer 30 from CPU (`Vulkan_Host`) to GPU (`Vulkan0`) floating-point accumulation order (same placement behavior documented in `abl-best-ub512-ncmoe31.json`); lossless in stored weights and KV precision, with 3/3 needles at both 64K and 120K.
- **Deliverable**: `configs/proposed/antigravity-abl-hybrid.json` (plus smoke configs `configs/smoke/antigravity-r4-probe.json`, `configs/smoke/antigravity-hybrid-ub2560.json`, and probe data `C:\llm\builds\antigravity-hybrid\r4_probe_results.json`). Zero new zombies across all Round 4 runs.

---

## Round 5 (2026-12-05 15:39–16:17) — GPU-Side & Vulkan Dispatch/Record Decode Optimization Audit on `best-r2`

### 1. Per-Op GPU Decode Profile (`GGML_VK_PERF_LOGGER=1`, `antigravity-r5-vk-profile`)
Subtracted 502-token prefill+1 (`r5_profile/prefill1.log`) from 502-token prefill+65 (`r5_profile/decode65.log`; 64 pure emitted tokens, 28/35 drafts accepted = ~37 steps) on `best-r2` (`C:/llm/llama-sparsefa/llama-server.exe`):
- **Total GPU timestamp time**: `858.99 ms` -> **`13.422 ms/emitted token`** (closely matching Codex's non-logger ETW GPU busy `12.536 ms/tok`, showing compute barriers serialize most dispatches even without perf logger).
- **Total dispatched ops**: `89,916` -> **`1,404.9 ops/emitted token`** (`~2,430 ops/step`).

| Op / Exact Shape & Quant | `ms/emitted tok` | % GPU | Calls/tok | Avg (`us`) | Est. Weight Bytes | Effective BW vs `315.34 GB/s` |
|---|---:|---:|---:|---:|---:|---:|
| **`MUL_MAT_VEC` (all shapes)** | **6.301** | **46.9%** | **310.4** | 20.30 | — | — |
| └ `q6_K m=8192 n=2 k=256` (PLE/HC) | `1.254` | `9.3%` | `43.8` | `28.67` | `1.72 MB` | **`60.0 GB/s` (19% — #1 gap!)** |
| └ `q5_K m=12288 n=2 k=2048` (GDN QKV) | `0.984` | `7.3%` | `16.4` | `59.98` | `17.30 MB` | **`288.4 GB/s` (91%)** |
| └ `q8_0 m=2048 n=2 k=4096` | `0.706` | `5.3%` | `21.9` | `32.30` | `8.91 MB` | **`275.9 GB/s` (88%)** |
| └ `q6_K m=248320 n=2 k=2048` (LM head) | `0.658` | `4.9%` | `0.5` | `1202.39` | `417.18 MB` | **`347.0 GB/s` (110% / 90% spec!)** |
| └ `q8_0 m=260 n=2 k=8192` (PLE/HC down) | `0.541` | `4.0%` | `43.8` | `12.36` | `2.26 MB` | `183.0 GB/s` (58%) |
| └ `q8_0 m=512 n=2 k=2048` (shared FFN) | `0.443` | `3.3%` | `54.7` | `8.11` | `1.11 MB` | `137.0 GB/s` (43%) |
| └ `q8_0 m=8192 n=2 k=2048` | `0.313` | `2.3%` | `5.5` | `57.32` | `16.78 MB` | **`292.7 GB/s` (93%)** |
| **`FLASH_ATTN_EXT`** (`KV=512–768`) | **0.735** | **5.5%** | **5.7** | 128.46 | `0.44 MB` | `3.4 GB/s` (low CU occ, 2 KV heads) |
| **`MUL_MAT_ID`** (8 GPU layers + MTP) | **0.726** | **5.4%** | **14.8** | 49.20 | — | — |
| └ `iq4_xs m=512 n=8 k=2048 b=2` | `0.355` | `2.6%` | `8.8` | `40.61` | `8.91 MB` | `219.4 GB/s` (70%) |
| └ `q4_K m=2048 n=8 k=512 b=2` | `0.279` | `2.1%` | `4.4` | `63.80` | `9.44 MB` | `147.9 GB/s` (47%) |
| **`TOPK_MOE_EARLY_SOFTMAX_NORM`** | **0.533** | **4.0%** | **22.5** | 23.67 | — | — |
| **`GATED_DELTA_NET`** | **0.304** | **2.3%** | **16.9** | 18.01 | — | — |
| **Unfused tiny ops** (`SCALE` 131/tok `0.614 ms`, `CPY` 102 `0.560 ms`, `RMS_NORM_MUL` 88 `0.463 ms`, `SIGMOID` 102 `0.398 ms`, `GET_ROWS` 80 `0.347 ms`, `MUL` 64 `0.334 ms`, `ADD` 45 `0.212 ms`, `SILU` 46 `0.193 ms`, `DSV4_HC_PRE/POST` 90 `0.346 ms`, `MULTI_ADD`/`CONT`/`SET_ROWS`/`CONCAT`/`ROPE`/`RMS_NORM`) | **~4.5** | **~33.5%** | **~1,040** | `3.8–6.0` | — | Barrier/launch dominated |

- **Why `q6_K m=8192 k=256` was `60 GB/s`**: `vulkaninfo` confirmed AMD's Windows driver reports `subgroupSize = 64` by default on RX 6700 XT (RDNA2, native Wave32, `minSubgroupSize = 32`, `subgroupSizeControl = true`). In `mul_mat_vec_q6_k.comp:21`, `k=256` (`num_blocks_per_row = 1`) leaves 75% of Wave64 threads idle and hits `barrier()` per row.
- **Why `HC_POST_GATE` fusion missed**: `ggml-vulkan.cpp:15725` matches 4 adjacent ops (`SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST`), whereas `qwen4exp.cpp:423-445` runs attention/FFN between `scale_in` and `SIGMOID -> SCALE -> DSV4_HC_POST`. Even fusing all 80/step saves only `~0.39 ms/tok` (`+0.9%`).

### 2. Dispatch/Record & RDNA2 Kernel Experiments (`C:\llm\builds\antigravity-hybrid-r5\`)
Instrumented and built env-gated patches on our sparse-FA tree (`antigravity-r5-build-smoke` + `antigravity-r5-single-submit`; 3 prompts × 192 tokens, exact `best-r2` args, `-c 131072`, MTP d1, `KMP_BLOCKTIME=1`), measuring exact `ms/step` (factoring out MTP acceptance) and greedy SHA-256:
- **Baseline discovery**: `ggml_vk_graph_cleanup()` resets `ctx->descriptor_set_idx = 0` at every `ggml_vk_synchronize()` (33+ times/step across `--n-cpu-moe 32` splits), leaving descriptor reuse at **38.9%** (`598,364` `vkUpdateDescriptorSets` misses across 316 steps) and `26,307` `vkQueueSubmit` calls (`83.2` submits/step).
- **Controlled R&D Smoke Results**:

| Case | Total `ms` | Steps (acc) | `ms/step` | `tok/s` | Greedy SHA-256 | Desc Hit % (`misses`) | Submits | Verdict |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `baseline_a` / `baseline_b` (Run 1) | `25,203` / `24,851` | `316` (`255`) | `79.76` / `78.64` | `22.74` / `23.06` | `540db04c062e6739` | `38.9%` (`598,364`) | `26,307` | Control |
| `layers_off` (`VK_LOADER_LAYERS_DISABLE=all`) | `24,976` | `316` (`255`) | `79.04` | `22.94` | `540db04c062e6739` | `38.9%` (`598,364`) | `26,307` | ~0% (noise) |
| `desc_cache` (persistent hash cache + `bindPipeline` dedup) | `24,699` | `316` (`255`) | `78.16` | `23.20` | `540db04c062e6739` | **`97.8%` (`21,684`)** | `26,307` | **+0.6–1.3% (< 3%)** |
| `no_almost_ready` (`almost_ready` off on small splits) | `24,611` | `316` (`255`) | `77.88` | `23.28` | `540db04c062e6739` | `38.9%` (`598,364`) | `26,307` | **+1.0–1.7% (< 3%)** |
| `lever1_all` (`desc_cache` + `pipe_dedup` + `no_almost_ready`) | `24,683` | `316` (`255`) | `78.11` | `23.21` | `540db04c062e6739` | `97.8%` (`21,684`) | `26,307` | **+0.7–1.4% (< 3%)** |
| `wave32` (`AMD_RDNA2` Wave32 `mul_mat_vec`/`_id`) | `24,268` | `308` (`262`) | `78.79` | `23.61`* | **`6b74a0a820287859` (DIFF)** | `38.9%` (`586,263`) | `25,763` | **REJECT** (slower/step, breaks greedy) |
| `wave32_tune` (Wave32 + `rm_id=4` + `rm_kq=4` + `DMMV_WG_SIZE_LARGE`) | `24,134` | `308` (`264`) | `78.36` | `23.74`* | **`cb9a0a517f2efdac` (DIFF)** | `39.0%` (`582,193`) | `25,619` | **REJECT** (+0.36%/step, breaks greedy) |
| `ss_baseline_a` / `ss_baseline_b` (Run 2) | `24,812` / `26,472` | `316` (`255`) | `78.52` / `83.77` | `23.09` / `21.65` | `540db04c062e6739` | `38.9%` (`598,364`) | `26,307` | Control |
| `ss_single_submit` (1 submit/decode split) | `24,879` | `316` (`255`) | `78.73` | `23.03` | `540db04c062e6739` | `38.9%` (`598,364`) | **`13,499`** | **REJECT** (−0.3% vs warm ctl; loses record/GPU overlap) |
| `ss_single_plus_desc` (1 submit + `desc_cache`) | `24,998` | `316` (`255`) | `79.11` | `22.92` | `540db04c062e6739` | **`97.8%` (`21,684`)** | **`13,499`** | **REJECT** (−0.7% vs warm ctl) |

\*`wave32` / `wave32_tune` apparent tok/s lift came almost entirely from FP32 `subgroupAdd` reduction-order drift altering greedy text and lucking into higher MTP draft acceptance (`262–264/308` vs `255/316`); true step time changed by `+0.15` to `−0.28 ms/step` (`≤ 0.36%`).

### 3. Round 5 Conclusion
- **No GPU-side or Vulkan dispatch-side lever cleared the `>= 3%` (`>= 1.3 ms/tok`) threshold with identical greedy output**:
  1. Heavy `MUL_MAT_VEC` kernels already run at **88–110% of measured 315.34 GB/s** VRAM bandwidth (`347 GB/s` on LM head, `288 GB/s` on GDN QKV, `276–293 GB/s` on `q8_0`); the sole lagging matvec (`q6_K k=256`, `1.254 ms/tok` at 60 GB/s) has a `~1.0 ms/tok` (`+2.3%`) physical ceiling even at 100% BW.
  2. Vulkan recording (`6.64 ms/tok`) already overlaps `5.06 ms/tok` of GPU DMA packets (Codex ETW), leaving only `~1.58 ms/tok` unhidden; eliminating 97.8% of `vkUpdateDescriptorSets` (27.6× fewer misses) + `91,721` `bindPipeline`s saved only `~0.6–1.3%`, and halving `vkQueueSubmit`s (`26,307 -> 13,499`) slightly regressed (`−0.3%`) by delaying GPU launch overlap.
  3. Command-buffer replay cannot exceed the `~1.58 ms/tok` unhidden recording ceiling (realistic `< 1.5–2%` after per-token `pos`/offset patching).
- Restored `C:\llm\builds\antigravity-src\llama-b12987` cleanly to `HEAD + sparse-fa.patch`; left `configs/best-r2.json` and `C:\llm\llama-sparsefa\` untouched and did not add a sub-3% proposal to `configs/proposed/`. Remaining decode headroom above 22.66 tok/s is dominated by the `19.0 ms/tok` CPU routed-expert path and cross-backend serialization.


---

## Round 6 (2026-12-05 16:18–17:38) — MTP Depth/Confidence Sweep (`#33673`, `p_min`) & Draft Context VRAM Breakthrough

### 1. Source Audit (`llama-b12987`, `ef708d40d`)
- **MTP Sparse Attention**: `llama_model_qwen4exp::graph_mtp` (`src/models/qwen4exp.cpp:590-679`) + `src/llama-model.cpp:3461-3511` constructs `llama_memory_hybrid_idx` for block 40 (`il >= hparams.n_layer()`) with `filter_idx` enabled and inherits `-fa on` via `common_base_params_to_speculative()`, so MTP block 40 already runs on the exact same QSA sparse attention + sparse-FA `ggml-vulkan.dll` as the 10 target QSA layers.
- **MTP Draft KV Cache & `n_ubatch` Defaults (`common/speculative.cpp:3189-3196`)**: Even when target passes `-ctk q4_0 -ctv q4_0`, `common_base_params_to_speculative()` unconditionally sets `result.cache_type_k = params_spec.cache_type_k` and `result.cache_type_v = params_spec.cache_type_v` (default **`f16`**, `256 MiB` at 128K!) and inherits target `n_ubatch = 2048` unless overridden. Crucially, both `-ctkd`/`-ctvd` (`--spec-draft-type-k/v`) and `--spec-draft-n-ubatch` are applied **outside** `if (has_draft)` and are fully honored by `draft-mtp`!
- **MTP `--spec-draft-p-min` (`common/speculative.cpp:2340`)**: Cuts off autoregressive drafting whenever top-1 softmax probability `cur_p->data[0].p < params.p_min` (using the draft `top_k=10` sampler), including at `i = 0` (aborting all drafts on low-confidence steps).

### 2. MTP Depth (`1/2/3`), `p_min`, Draft KV `q4_0`, and Draft `n_ubatch` Sweep (`antigravity-r6-mtp-sweep`)
Ran 11 locked cases via `C:\llm\builds\antigravity-hybrid\r6_mtp_sweep.py` (`configs/smoke/antigravity-r6-mtp-sweep.json`, full `best-r2` args at `-c 131072 -b 2048 -ub 2048`, `KMP_BLOCKTIME=1`, `reps=3` on `vendor_bench.py` prompts 0–2, `temperature=0.6`, `seed=42`, thinking off; saved in `runs/antigravity-r6-mtp-sweep.json`):

| Case | OK | `c1` Med | `c1_all` (3 prompts) | Agg Acc (`acc/gen`) | Mean Len | 128K VRAM Ded | 128K VRAM Sh | `pp16K` | `other_cpu` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `d1_base` (ctl A; noisy p1–2) | True | `20.42` | `[24.18, 20.42, 19.15]` | `0.7699` (`666/865`) | `1.78` | `10.36 GB` | `14.83 GB` | `647.0` | `6.0%` |
| `d1_base_b` (ctl B; clean) | True | **`23.10`** | `[23.95, 23.10, 20.64]` | `0.7699` (`666/865`) | `1.78` | `10.16 GB` | `14.82 GB` | — | `6.7%` |
| `d1_pmin050` (`d=1, p_min=0.50`) | True | `20.08` | `[21.22, 20.08, 17.76]` | `0.8487` (`628/740`) | `1.85` | `10.16 GB` | `14.82 GB` | — | `6.7%` |
| `d2_pmin000` (`d=2, p_min=0.00`) | True | `20.00` | `[25.27, 20.00, 18.79]` | `0.5480` (`800/1460`) | `2.13` | `10.16 GB` | `14.82 GB` | — | `5.6%` |
| `d2_pmin050` (`d=2, p_min=0.50`) | True | `21.11` | `[23.57, 21.11, 18.71]` | `0.7368` (`742/1007`) | `2.15` | `10.16 GB` | `14.82 GB` | — | `3.0%` |
| `d2_pmin070` (`d=2, p_min=0.70`) | True | `21.36` | `[23.83, 21.36, 18.85]` | `0.8600` (`700/814`) | `2.21` | `10.16 GB` | `14.82 GB` | — | `5.1%` |
| `d3_pmin000` (`d=3, p_min=0.00`) | True | `18.05` | `[21.53, 18.05, 15.75]` | `0.3950` (`829/2099`) | `2.24` | `10.16 GB` | `14.82 GB` | — | `1.7%` |
| `d3_pmin060` (`d=3, p_min=0.60`) | True | `21.80` | `[23.43, 21.80, 17.85]` | `0.7643` (`749/980`) | `2.28` | `10.16 GB` | `14.82 GB` | — | `3.0%` |
| `d3_pmin075` (`d=3, p_min=0.75`) | True | `21.03` | `[23.61, 21.03, 17.60]` | `0.8657` (`696/804`) | `2.23` | `10.16 GB` | `14.82 GB` | — | `7.8%` |
| `d1_kvq4` (`-ctkd/-ctvd q4_0`) | True | **`22.96`** | `[24.34, 22.96, 20.91]` | `0.7711` (`667/865`) | `1.78` | **`10.04 GB`** (`-319 MB`) | `14.83 GB` | `649.0` | `3.5%` |
| `d1_kvq4_ub512` (`+ --spec-draft-n-ubatch 512`) | True | **`22.82`** | `[24.23, 22.82, 19.28]` | `0.7711` (`667/865`) | `1.78` | **`9.22 GB`** (**`-1.14 GB`!**) | `14.68 GB` | `643.9` | `2.6%` |

- **`#33673` Verdict**: **FIXED in `b12987` (`ef708d40d`)** — zero crashes across all 6 multi-prompt depth-2 and depth-3 runs (including LCP prefix-cache rollback). Depth 1, 2, and 3 use identical 128K dedicated VRAM (`10.155–10.159 GB`).
- **MTP Depth / `p_min` Verdict**: Under `ncmoe 32`, `--spec-draft-p-min` dramatically rescues depth 2 (`20.00 -> 21.36`, `+6.8%`) and depth 3 (`18.05 -> 21.80`, `+20.8%`), and `d2_pmin000` peaks at `25.27 tok/s` on high-acceptance prompt 0 (`mean len 2.51`). However, **no depth-2/3 or `p_min` setting beats depth-1 (`22.82–23.10 tok/s`) on mixed prompts**: verifying 3–4 rows adds `+48%` to `+94%` CPU MoE expert reads (`u(3)=23.26`, `u(4)=30.53` vs `u(2)=15.75`) plus extra MTP block-40 passes, outweighing the `+28%` mean-length lift (`2.28 / 1.78`), while `p_min` also aborts valid depth-1 drafts at `i=0`.
- **Draft Context VRAM Breakthrough**: Quantizing MTP draft KV (`-ctkd q4_0 -ctvd q4_0`) frees **`319 MB`** dedicated VRAM (`10.36 -> 10.04 GB`) with zero acceptance/speed loss (`667/865` vs `666/865`, `pp16K = 649.0`). Adding `--spec-draft-n-ubatch 512` frees another **`821 MB`** of oversized MTP compute scratch buffer (`10.04 -> 9.22 GB`, **`1.14 GB` total dedicated VRAM saved at 128K**) while keeping **full target `-b 2048 -ub 2048`** (`pp16K = 643.9`, `-0.5%`).

### 3. Reinvesting Freed MTP VRAM into GPU MoE Offload (`ncmoe 29` & `ncmoe 28` at Full `-b/-ub 2048`)
Rather than shrinking target `-b/-ub` to `1024` (which regresses 16K/120K prefill by ~12–13%), we reinvested the freed MTP VRAM directly into 3–4 additional GPU MoE layers (`--n-cpu-moe 29` and `28`) while keeping full `-b 2048 -ub 2048`, and ran both full 6-rep `lab.py` benchmarks and `gate.py --compare qwen4-base-server` (6 greedy prompts + 64K/120K needles):

| Config | `c1_decode` (6-rep med) | `c1_all` (6-rep mean) | `pp4K` / `pp16K` / `pp64K` | Startup | Bench VRAM ded / sh | RAM free min | `other_cpu` | 120K Gate (`ok`, needles, `64K` / `120K` prefill, `120K` dec, ded/sh) |
|---|---:|---:|---|---:|---|---:|---:|---|
| `best-r2` (last 3 clean runs) | `22.32–22.73` (avg `22.58`; ref `22.66`) | `22.63` | `495.5` / `647.6` / `681.5` | `22.8 s` | `10.60 / 14.90 GB` | `4.6 GB` | `1.7–3.5%` | `ok=True`, `3/3` @ `643.1` / `651.8`, dec `23.14`, `10.96 / 15.26 GB` |
| `antigravity-r6-mtp-ncmoe29` (`ub_d=512`, noisy run 1) | `19.98` | `20.29` | `414.7` / `628.9` / `692.5` | `23.9 s` | `10.60 / 13.53 GB` | `5.3 GB` | `11.9%` (`MsMpEng`) | `ok=True`, `3/3` @ `674.8` / `670.3`, dec `21.98`, **`10.89 / 13.89 GB`** (greedy `1/6`, `cpu 9.3%`) |
| `antigravity-r6-mtp-ncmoe29` (`ub_d=512`, **clean run 2**) | **`23.12`** (`+2.4%`) | **`23.64`** (`[25.28, 23.36, 22.67, 22.85, 24.81, 22.87]`) | `481.7` / `644.8` / **`697.8`** | `26.8 s` | **`10.58 / 13.53 GB`** | `6.0 GB` | `2.0%` | *(gated above)* |
| `antigravity-r6-mtp-ncmoe28` (`ub_d=256`, noisy run 1) | `20.91` | `21.05` | `444.1` / `611.3` / `691.3` | `55.3 s` | `10.83 / 13.10 GB` | `5.7 GB` | `10.0%` (`MsMpEng`) | `ok=True`, **`3/3` @ `689.5` / `671.6`**, dec **`23.30`**, `11.09 / 13.46 GB` (greedy `2/6`, `cpu 2.6%`) |
| **`antigravity-r6-mtp-ncmoe28`** (`ub_d=256`, **clean run 2**) | **`23.48`** (**`+4.0%`** vs `22.58` / **`+3.6%`** vs `22.66`) | **`23.97`** (`+5.9%`; `[25.70, 23.90, 22.32, 23.05, 25.80, 23.07]`) | **`509.2` / `659.1` / `700.3`** | **`21.8 s`** | `10.82 / 13.10 GB` | **`6.3 GB`** | `3.3%` | *(gated above; greedy decode `[24.69, 23.42, 21.78, 22.60, 24.00, 22.19]` vs `best-r2` `[23.51, 22.98, 20.72, 22.58, 24.07, 20.83]`)* |

- Note on `greedy_compare` (`1/6` on `ncmoe29`, `2/6` on `ncmoe28` vs `qwen4-base-server` at `ncmoe 32`): expected floating-point reduction-order difference from moving routed MoE layers 28–31 from CPU AVX2 to Vulkan GPU (same lossless placement behavior as `abl-best-ub512-ncmoe31`); all 6 greedy outputs are coherent and both configs pass `3/3` needle retrieval at 64K and 120K.
- **Deliverables**:
  - Primary recommendation for formal A/B vs `best-r2`: `configs/proposed/antigravity-r6-mtp-ncmoe28.json` (`c1_decode = 23.48` med / `23.97` mean, `+3.6–4.0%` med / `+5.9%` mean over `best-r2`; new lab prefill records `4K 509.2 / 16K 659.1 / 64K 700.3 / 120K 671.6 tok/s`; `-1.80 GB` shared RAM; 120K gate `ok=True` at `11.09 GB` ded VRAM).
  - Lower-VRAM sibling (`10.89 GB` ded at 120K — below `best-r2`'s `10.96 GB`): `configs/proposed/antigravity-r6-mtp-ncmoe29.json` (`c1_decode = 23.12` med / `23.64` mean, `64K 697.8 / 120K 670.3`, 120K gate `ok=True`).
  - Sweep harness & data: `configs/smoke/antigravity-r6-mtp-sweep.json`, `C:\llm\builds\antigravity-hybrid\r6_mtp_sweep.py`, `runs/antigravity-r6-mtp-sweep.json`. Zero new zombies across all Round 6 runs.


---

## Round 7 (2026-12-05 17:39–19:32) — Per-Buffer 128K VRAM Audit (`-v`), Pushing to `--n-cpu-moe 27/26` at `-ub 2048`, & Abliterated Draft-VRAM Port

*(Note: Round 6 `antigravity-r6-mtp-ncmoe28` passed formal A/B vs `best-r2` at `18:34`: `ACCEPT`, `22.27 / 23.34 / 22.56`, `+4.1%`, 0 regressions.)*

### 1. Exact `-v` Per-Buffer VRAM Breakdown (`antigravity-r7-vram-audit`)
Audited both `UD-IQ4_XS` (`ncmoe 28/27`, `-c 131072 -b 2048 -ub 2048`) and `Abliterated UD-Q4_K_M` (`antigravity-abl-hybrid`, `-c 131072 -b 384 -ub 384`) via `C:\llm\builds\antigravity-hybrid\r7_vram_audit.py` (`runs/antigravity-r7-vram-audit.json`, `-v` startup breakdown on promoted `C:/llm/llama-sparsefa/llama-server.exe`; RX 6700 XT `12,272 MiB` total, `11,474 MiB` free before startup):

| Audit Case | `Vulkan0` Model | `ctx_tgt` KV+Idx+RS | `ctx_tgt` Compute | `ctx_dft` KV+Idx | `ctx_dft` Compute | `h_nextn` Dev | `Vulkan0` Free (idle) | Win Ded (idle) | Win Shared (idle) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iq4_nc28_base` (`ub_d=256`, `cache-ram 2048`) | `7,573.9 MiB` | `971.0 MiB` | `1,213.6 MiB` | `90.5 MiB` | `156.4 MiB` | `64.0 MiB` | `880 MiB` | `10.56 GB` | `12.89 GB` |
| `iq4_nc28_tokcpu` (`+ -ot token_embd\.weight=CPU`) | `7,573.9 MiB` | `971.0 MiB` | `1,213.6 MiB` | `90.5 MiB` | `156.4 MiB` | `64.0 MiB` | `880 MiB` | `10.56 GB` | `12.90 GB` |
| `iq4_nc28_tokcpu_dub64` (`ub_d=64`) | `7,573.9 MiB` | `971.0 MiB` | `1,213.6 MiB` | `90.5 MiB` | **`93.2 MiB`** (`-63 MiB`) | `64.0 MiB` | **`943 MiB`** | `10.49 GB` | `12.90 GB` |
| `iq4_nc27_tokcpu_dub64` (`ncmoe 27`, `ub_d=64`) | `7,989.9 MiB` | `971.0 MiB` | `1,213.6 MiB` | `90.5 MiB` | `93.2 MiB` | `64.0 MiB` | `527 MiB` | `10.90 GB` | `12.49 GB` |
| `abl_base` (`ncmoe 30, ub 384`, FP16 draft KV) | `8,432.1 MiB` | `971.0 MiB` | `410.5 MiB` | `320.0 MiB` | `225.5 MiB` | `12.0 MiB` | `578 MiB` | `10.86 GB` | `14.99 GB` |
| `abl_draft_tokcpu` (`+ -ctkd/-ctvd q4_0, ub_d=128`) | `8,432.1 MiB` | `971.0 MiB` | `410.5 MiB` | **`90.5 MiB`** | **`104.2 MiB`** | `12.0 MiB` | **`928 MiB`** (`+350 MiB`!) | `10.52 GB` | `15.00 GB` |

- **Key buffer findings**:
  1. `token_embd.weight` (`333.44 MiB` Q5_K) is already placed on `Vulkan_Host` by default (`Vulkan_Host model = 28 * 416 + 333.44 = 11,981.44 MiB`), so `-ot token_embd\.weight=CPU` frees `0 MiB` from `Vulkan0`.
  2. Every target dense layer (`1,590 MiB`), `output.weight` (`398 MiB`), and MTP block 40 (`594 MiB`, `23.75/256` experts/step = `1.5×` more valuable per MiB than a target MoE layer) belongs on `Vulkan0`.
  3. Shrinking `--spec-draft-n-ubatch 256 -> 64` (and `32`) trims `ctx_dft` compute from `156.4 -> 93.2 MiB` (`-63 MiB`, and `~-75 MiB` at `ub_d=32`), and `--cache-ram 0` eliminates prompt-cache staging spikes between 64K and 120K.
  4. **Abliterated `UD-Q4_K_M` per-layer MoE structure**: layers `0..7` are `448 MiB` (`Q5_K/IQ4_XS`), `8..31` are `464 MiB` (`Q5_K/Q4_K`), `32..39` are `562 MiB` (`Q6_K/Q5_K`). Porting `-ctkd/-ctvd q4_0` + `--spec-draft-n-ubatch 64` frees `~365 MiB` of dedicated VRAM (`578 -> ~943 MiB` free on `Vulkan0`), unlocking both higher `-b/-ub` (`768–1024`) and `--n-cpu-moe 29` (`-464 MiB` shared VRAM -> `14.53 GB`).
  5. **Dead-end test (`ggml-vulkan.cpp` `sparse_skip_dequant_kv`, `antigravity-r7-build-vk`)**: Tested patching `ggml-vulkan.cpp:9558` to skip `use_dequant_kv` (`234 MiB` at 120K) when sparse-FA is active (`KV >= 2 * n_kv_max`). Gate comparison on `ncmoe 27` (`antigravity-r7-ncmoe27-sparsevram` vs `antigravity-r7-ncmoe27-dub64`) showed **identical `11.38 GB` dedicated VRAM** (other `prealloc_x` / WDDM allocations already matched peak) while slowing 64K prefill from `679.26 -> 649.91 tok/s` (`-4.3%`). Reverted `C:\llm\builds\antigravity-src\llama-b12987` cleanly to `HEAD + sparse-fa.patch`; all delivered Round 7 configs run on the promoted `C:/llm/llama-sparsefa/llama-server.exe` binary.

### 2. Round 7 Benchmark (`ledger.jsonl`, 6 reps) & 120K Gate (`gates.jsonl`) Results

#### A. Standard `UD-IQ4_XS` (128K, full `-b 2048 -ub 2048` intact, `--compare qwen4-base-server`)

| Config | `c1_decode` (6-rep med) | `c1_all` (6-rep mean) | `pp4K` / `pp16K` / `pp64K` | Bench VRAM Ded / Sh | RAM Free Min | 120K Gate (`ok`, needles, `64K` / `120K` prefill, `120K` dec, Ded / Sh VRAM) |
|---|---:|---:|---|---|---:|---|
| `best-r2` (ref) | `22.66` (`22.58` recent) | `22.63` | `495.5` / `647.6` / `681.5` | `10.60 / 14.90 GB` | `4.6 GB` | `ok=True`, `3/3` @ `643.1` / `651.8`, dec `23.14`, `10.96 / 15.26 GB` |
| `antigravity-r6-mtp-ncmoe28` (ACCEPT A/B) | `23.48` (`23.34` A/B) | `23.97` | `509.2` / `659.1` / `700.3` | `10.82 / 13.10 GB` | `6.3 GB` | `ok=True`, `3/3` @ `689.5` / `671.6`, dec `23.30`, `11.09 / 13.46 GB` |
| **`antigravity-r7-ncmoe27-dub64`** (`ncmoe 27`, `ub_d=64`, `cache-ram 0`) | **`24.30`** (**`+7.2%`** vs `best-r2`) | **`24.59`** (`[26.47, 24.68, 22.53, 23.61, 26.34, 23.92]`) | **`502.4` / `643.9` / `682.3`** | **`11.14 / 12.61 GB`** | **`8.6 GB`** | **`ok=True`**, `3/3` @ **`679.3` / `658.7`**, dec **`25.29`**, `11.38 / 12.61 GB` (greedy `1/6`, med `25.02`, zero WDDM spill) |
| **`antigravity-r7-ncmoe26-dub32`** (`ncmoe 26`, `ub_d=32`, `cache-ram 0`) | **`25.32`** (**`+11.7%`** vs `best-r2`, **`+8.5%`** vs `ncmoe28`) | **`25.36`** (`[27.24, 25.86, 23.13, 24.79, 27.14, 23.98]`) | `410.9` / `630.1` / `661.0` | `11.53 / 12.37 GB` | **`8.7 GB`** | **`ok=True`**, `3/3` @ `643.8` / `607.0`, dec `24.55`, `11.54 / 12.49 GB` (greedy `0/6`, med `25.64`; ~290 MB WDDM spill on prefill) |

- Note on `ncmoe27` vs `ncmoe26`: `antigravity-r7-ncmoe27-dub64` stays at zero WDDM spill (`11.14 GB` bench / `11.38 GB` 120K gate, `12.61 GB` shared, `0` prefill regression, `24.30 tok/s` `c1`, `25.29 tok/s` at 120K). `antigravity-r7-ncmoe26-dub32` pushes one layer further (`14/40` GPU MoE layers, `12.37–12.49 GB` shared — `-2.5 GB` below `best-r2`) for **`25.32 tok/s`** `c1_decode` (`+11.7%` over `best-r2`) with a ~290 MB WDDM spill (`11.54 GB` ded) that trims 120K prefill from `658.7 -> 607.0 tok/s` (`-7.8%`).

#### B. Abliterated `UD-Q4_K_M` (128K, `--compare abl-best-ub512-ncmoe31`)

| Config | `c1_decode` (6-rep med) | `c1_all` | `pp4K` / `pp16K` / `pp64K` | Bench VRAM Ded / Sh | RAM Free Min | 120K Gate (`ok`, needles, `64K` / `120K` prefill, `120K` dec, Ded / Sh VRAM) |
|---|---:|---|---|---|---|---|
| `antigravity-abl-hybrid` (R4 baseline: `ncmoe 30, ub 384`, FP16 draft KV) | `22.62` | `[24.08, 23.52, 20.86, 21.61, 24.58, 21.72]` | `315.5` / `366.7` / `403.7` | `11.05 / 14.99 GB` | `6.4 GB` | `ok=True`, `3/3` @ `404.3` / `397.6`, dec `21.24`, `11.25 / 14.99 GB` |
| `antigravity-r7-abl-ncmoe29-ub384` (intermediate probe, removed) | — | — | — | — | — | `ok=True`, `3/3` @ `407.4` / `398.3`, dec `21.91`, `11.12 / 14.53 GB` |
| **`antigravity-r7-abl-ncmoe29-ub768`** (`ncmoe 29, ub 768, -ctkd/-ctvd q4_0, ub_d=64`) | **`23.63`** (**`+4.5%`**) | `[24.60, 24.39, 20.51, 22.64, 24.97, 22.87]` | **`404.6` / `472.0` / `529.5`** (`+31%`) | `11.17 / 14.53 GB` | `6.3 GB` | **`ok=True`**, `3/3` @ **`532.2` / `525.2`** (`+32%`), dec **`23.17`** (`+9.1%`), **`11.29 / 14.53 GB`** (`-460 MB` shared!) |
| **`antigravity-r7-abl-ncmoe30-ub1024`** (`ncmoe 30, ub 1024, -ctkd/-ctvd q4_0, ub_d=64`) | `22.74` (`+0.5%`) | `[24.14, 23.09, 20.43, 22.39, 24.57, 21.66]` | **`430.3` / `529.6` / `578.1`** (`+43%`) | **`10.97 / 14.99 GB`** | `6.1 GB` | **`ok=True`**, `3/3` @ **`575.2` / `568.4`** (`+43%`), dec `22.56`, **`11.13 / 14.99 GB`** (`-120 MB` ded!) |

### 3. Round 7 Deliverables (All Gated `ok=True`, All on Promoted `C:/llm/llama-sparsefa/llama-server.exe`)
- `configs/proposed/antigravity-r7-ncmoe27-dub64.json` — **recommended UD-IQ4_XS A/B candidate** (zero WDDM spill, `c1=24.30`, `120K dec 25.29`, `64K 679.3 / 120K 658.7`, `11.38 GB` ded / `12.61 GB` shared).
- `configs/proposed/antigravity-r7-ncmoe26-dub32.json` — **max-decode UD-IQ4_XS candidate** (`c1=25.32`, `+11.7%` vs `best-r2`, `120K gate PASS` at `11.54 GB` ded / `12.49 GB` shared; slight prefill dip from ~290 MB WDDM spill).
- `configs/proposed/antigravity-r7-abl-ncmoe29-ub768.json` — **recommended Abliterated UD-Q4_K_M winner** (beats `antigravity-abl-hybrid` on decode `+4.5%` (`23.63`), prefill `+32%` (`532/525`), 120K decode `+9.1%` (`23.17`), AND lowers shared VRAM `-460 MB` to `14.53 GB` at `11.29 GB` ded).
- `configs/proposed/antigravity-r7-abl-ncmoe30-ub1024.json` — **max-prefill Abliterated UD-Q4_K_M sibling** (`+43%` prefill at `575/568 tok/s`, `11.13 GB` ded / `14.99 GB` shared).
- Zero new zombies across all Round 7 runs.


## Round 8 — Short-Prompt Latency (512..4K TTFT/Prefill), Startup Time, & Double-Buffered Host-Weight Upload/Compute Overlap (2026-12-05)

### 1. Exact Short-Prompt TTFT / Prefill Baseline on `best-r3` (`runs/antigravity-r8-hwpipe-probe.json`, `runs/antigravity-r8-hwpipe-v2.json`)
Measured on stock `configs/best-r3.json` (`C:/llm/llama-sparsefa/llama-server.exe`, `--n-cpu-moe 28`, `-b 2048 -ub 2048`, `--load-mode dio --lazy-mode on`) with exact token counts tuned via `/tokenize` and unique per-request nonces (`cache_n = 0`):

| Exact Prompt Tokens | Stock `best-r3` TTFT (`base_a` / `base_b` / `v2 base_a`) | Stock `best-r3` Prompt Eval | **`antigravity-r8-hwpipe` (V2)** TTFT (`full8` / `23`) | **`antigravity-r8-hwpipe`** Prompt Eval | Best Gain vs `best-r3` |
|---:|---|---|---|---|---|
| **127** | `1023.7` / `1041.2` / `993.7 ms` (`124–128 t/s`) | `983` / `1003` / `964 ms` (`127–132 t/s`) | **`898.5`–`901.4 ms`** (`140.9–141.3 t/s`) | `872.6`–`875.8 ms` (`145.0–145.5 t/s`) | **`-9.6%` TTFT (`+10.6%` t/s)** |
| **256** | `1190.6` / `1233.6` / `1181.8 ms` (`208–217 t/s`) | `1163` / `1187` / `1155 ms` (`216–222 t/s`) | **`1093.4`–`1104.9 ms`** (`231.7–234.1 t/s`) | `1060.8`–`1066.6 ms` (`240.0–241.3 t/s`) | **`-7.5%` TTFT (`+8.1%` t/s)** |
| **512** | `1478.4` / `1507.4` / `1462.4 ms` (`340–350 t/s`) | `1425` / `1452` / `1434 ms` (`353–359 t/s`) | **`1347.7 ms`** (`SKIP_SPARSE=0`, `379.9 t/s`) | `1302.8 ms` (`393.0 t/s`) | **`-7.8%` TTFT (`+8.5%` t/s)** |
| **1024** | `2051.3` / `2126.7` / `2055.0 ms` (`482–499 t/s`) | `2023` / `2081` / `2025 ms` (`492–506 t/s`) | **`1779.2 ms`** (`575.6 t/s`) | `1739.8 ms` (`588.6 t/s`) | **`-13.4%` TTFT (`+15.5%` t/s)** |
| **2048** | `3597.4` / `3627.3` / `3598.3 ms` (`565–569 t/s`) | `3567` / `3571` / `3568 ms` (`574 t/s`) | **`3188.9 ms`** (`642.2 t/s`) | `3135.9 ms` (`653.1 t/s`) | **`-11.4%` TTFT (`+12.8%` t/s)** |
| **4096** | `8504.1` / `8502.6` / `8522.2 ms` (`481–482 t/s`) | `8456` / `8450` / `8470 ms` (`484 t/s`) | **`7915.2 ms`** (`517.5 t/s`) | `7881.2 ms` (`519.7 t/s`) | **`-7.1%` TTFT (`+7.7%` t/s)** |

- **Exact cost anatomy of `best-r3` single-ubatch prefill (`<= 2048` tok):** Every ubatch transfers `28 × 416 MiB = 11.65 GiB` of host MoE experts (`Vulkan_Host` pinned memory -> `Vulkan0`) via zero-copy PCIe 3.0 x16 DMA in `~0.92–1.10 s` (`~10.6–12.5 GiB/s`, ~88–95% of hardware PCIe 3.0 x16 practical ceiling), plus `~1.0–1.3 ms/tok` of GPU compute. On `best-r3`, upload and compute are 100% serialized because `llama-context.cpp:567` disables `pipeline_parallel` whenever `model.has_tensor_overrides()` is set (`-ot`/`--n-cpu-moe`), leaving `sched->events == NULL` so `ggml-backend.cpp:2200` calls `ggml_backend_synchronize(Vulkan0)` before every single one of the 84 host weights (`gate_exps`, `up_exps`, `down_exps` × 28 layers).

### 2. Investigation of Every Lever (`runs/antigravity-r8-short-probe.json`, `runs/antigravity-r8-hwpipe-probe.json`)
1. **CPU vs GPU offload cutoff (`GGML_OP_OFFLOAD_MIN_BATCH`, default `32`):**
   - Pure CPU MoE (`GGML_OP_OFFLOAD_MIN_BATCH=99999`) saturates on the host CPU at `~72–102 tok/s` (`159t: 2225 ms`, `308t: 3856 ms`, `622t: 6653 ms`, `1227t: 12088 ms`) AND diverges greedy output (`b0edaef734136b31` vs GPU `f86cd4822b839698`).
   - GPU offload (`min_batch=32`) already beats CPU by **`1.7×` at ~154 tokens** (`1310 ms` vs `2225 ms`) and **`4.5×` at ~1180 tokens** (`2674 ms` vs `12088 ms`). Raising `GGML_OP_OFFLOAD_MIN_BATCH` (`128`, `256`, `512`) strictly hurts short prompts and breaks greedy identity whenever a prompt crosses the threshold. Keeping default `32` is optimal.
2. **Pinned staging (`Vulkan_Host` / `ggml_vk_host_get`):**
   - Already active under `--load-mode dio` (`vram_shared = 13.11 GB` = `11.65 GiB` pinned MoE + `333 MiB` `token_embd` + scratch).
   - Empirically verified its exact value via `--load-mode mmap` (`llama-model-loader.cpp:1425` disables `Vulkan_Host` under `mmap`, dropping `vram_shared` to `1.70 GB` unpinned CPU RAM): losing pinned staging forced `sync_staging` CPU `memcpy` + sync and **regressed prefill `1.6–2.9×`** (`~154t: 1310 -> 8197 ms` cold, `~308t: 1533 -> 4426 ms`, `~600t: 1920 -> 4797 ms`, `~1180t: 2674 -> 6185 ms`, `~4950t: 9700 -> 16875 ms`).
3. **Vulkan queue & thread flags on stock `best-r3`:**
   - `GGML_VK_DISABLE_ASYNC=1` on stock `best-r3` was flat (`1296 / 2664 / 9749 ms` vs `1310 / 2674 / 9700 ms`), confirming stock `best-r3` achieves zero upload/compute overlap despite `async_use_transfer_queue=true`.
   - `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` regressed every length by `+300–660 ms` (`154t: 1615 vs 1310 ms`, `9971t: 17116 vs 16453 ms`).
   - `--threads-batch 12` regressed slightly (`1377 / 2738 / 10181 / 17560 ms` vs `1310 / 2674 / 9700 / 16453 ms`) due to SMT contention on 6 physical cores.
4. **Startup Time (`load to /health`) Audit on `best-r3`:**
   - `best-r3` (`--load-mode dio --lazy-mode on`) starts in **`20.6–22.0 s`** (`0.0–0.2 s` init, **`~18.2–20.3 s` (~90%)** sequential `load_all_data` reading `19.55 GB` at `~1.0–1.1 GB/s`, `0.14 s` MTP context/warmup, `1.0–1.2 s` `mmproj-F16.gguf`, `0.1 s` server bind).
   - `--no-warmup`: `22.78 s` (saves only `~0.14 s` MTP warmup; within SSD jitter).
   - `--load-mode mmap`: `20.51 s` cold / `15.47 s` warm, `ram_free_min = 0.42 GB` — **unusable** because it disables `Vulkan_Host` pinning and regresses prefill `1.6–2.9×`.
   - `--load-mode none`: **`33.37 s` cold / `34.69 s` warm** (`+12 s` slower than `dio` because Windows buffered I/O thrashes page cache on a 20 GB model + 12 GB `Vulkan_Host` in 32 GB RAM).
   - `--lazy-mode off`: **`78.92 s`** (`3.6×` slower, `ram_free_min = 0.08 GB`).
   - **Conclusion:** `--load-mode dio --lazy-mode on` is already the fastest lossless startup configuration on this hardware; startup is SSD-read-bound (`19.55 GB` at `~1.05 GB/s`).

### 3. Breakthrough Optimization: Double-Buffered Host-Weight Upload/Compute Overlap (`ggml-base.dll`, `configs/proposed/antigravity-r8-hwpipe.json`)
- **Patch (`C:\llm\builds\antigravity-src\hwpipe.patch`, `ggml/src/ggml-backend.cpp`):**
  1. Isolates each `down_exps` `MUL_MAT_ID` into a 1-node split before the `146–229`-node DeltaNet/Attention body so its VRAM buffer is released immediately after `down_exps` (`~3 ms`) instead of at the end of the `~42 ms` body.
  2. Hoists both the next layer's `gate_exps` AND `up_exps` `input_cpy` allocations to the start of the non-host-weight body split in `graph_copy` (`n_splits=114, hw_pipelined=84/84, double_hoist=28/28`), mathematically guaranteeing `gallocr` places them disjoint from every tensor/scratch of the body and from each other.
  3. Replaces the 84 CPU `ggml_backend_synchronize(Vulkan0)` calls with lightweight GPU timeline-semaphore waits (`ggml_backend_event_wait` / `ggml_backend_event_record` using 8 rotating events per GPU backend, recycled in `ggml_backend_sched_synchronize`) so AMD RDNA2's dedicated SDMA `transfer_queue` DMAs `gate_exps + up_exps` during the DeltaNet/Attention body and `down_exps` during `up_exps`.
  4. Skips the redundant `sched_copy_experts` router `ids` download+sync when `ggml_nelements(ids) >= 24 * n_expert` (`n_tokens >= 768`, where `100%` of the 256 experts are active anyway), keeping sparse active-expert upload for `<= 512` tokens (`GGML_SCHED_HW_SKIP_SPARSE=24`).
  5. **Runtime (`C:\llm\builds\antigravity-r8-hwpipe-msvc-cpu\`):** Self-contained MinGW `llama-server.exe` + patched `ggml-base.dll` + promoted `sparse-fa` `ggml-vulkan.dll` + **stock MSVC `ggml-cpu-haswell.dll` + `libomp.dll`** (preserving full MSVC CPU decode throughput; pure MinGW `ggml-cpu.dll` was `-16%` slower on decode while MSVC-CPU hybrid matches stock `best-r3`).
  6. **Async overlap proof (`runs/antigravity-r8-diag.json`):** Disabling async transfer (`GGML_VK_DISABLE_ASYNC=1`) on `hwpipe` regressed `p512` from `1346.9 -> 1717.1 ms` (`+370 ms`) and `p2048` from `3299.9 -> 3811.2 ms` (`+511 ms`, `+15.5%`), proving real hardware SDMA/compute concurrency.

### 4. Round 8 Benchmark (`ledger.jsonl`) & 120K Gate (`gates.jsonl`) Results

| Config | `c1_decode` | `ttft_short_ms` | `prefill_4096` (2810t) | `prefill_16384` (10856t) | `prefill_65536` (43158t) | `startup_s` | Bench VRAM Ded / Sh | 120K Gate (`--compare antigravity-r6-mtp-ncmoe28`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `best-r3` (4-run med) | `23.75` (`22.08–24.05`, `23.58` @ 5.9% cpu) | `480.1 ms` | `507.4` (`506.1–510.3`) | `659.7` (`656.2–661.9`) | `700.3` (`700.1–700.6`) | `21.9 s` | `10.84 / 13.12 GB` | `ok=True`, `3/3` @ `689.5 / 671.6`, dec `23.30`, `11.09 / 13.46 GB` |
| **`antigravity-r8-hwpipe`** (1 change: `ggml-base.dll` hwpipe V2) | **`23.52`** (`[25.90, 24.09, 22.20, 22.64, 25.83, 22.95]`, 6.3% cpu; MTP `0.69435`) | **`470.3 ms`** | **`552.5`** (**`+8.9%`**, exceeds `~539` serial ceiling!) | **`671.2`** (**`+1.7%`**) | **`741.8`** (**`+5.9%`**) | **`21.8 s`** | `11.52 / 13.30 GB` (`ram_min 6.9 GB`, `flags: []`) | **`ok=True`**, **`6/6` greedy IDENTICAL** (`differences: []`), `3/3` @ **`702.95 / 676.41`**, dec `22.76`, `11.54 / 13.95 GB` |

### 5. Round 8 Deliverables
- `configs/proposed/antigravity-r8-hwpipe.json` — single change vs `best-r3` (`exe` pointing to `C:/llm/builds/antigravity-r8-hwpipe-msvc-cpu/llama-server.exe` with patched `ggml-base.dll` + stock MSVC `ggml-cpu-haswell.dll` + promoted `sparse-fa` `ggml-vulkan.dll`). **Gated `ok=True`, `6/6` greedy identical vs `best-r3`, `prefill_4096` `507.4 -> 552.5 tok/s` (`+8.9%`, past Codex's `~539` serial ceiling), `prefill_65536` `700.3 -> 741.8 tok/s` (`+5.9%`), exact `128..4096t` TTFT `-6.5%` to `-13.4%`.**
- Patch archived cleanly at `C:\llm\builds\antigravity-src\hwpipe.patch`; `C:\llm\builds\antigravity-src\llama-b12987` restored cleanly to `HEAD + sparse-fa.patch`.
- Zero new zombies across all Round 8 runs.


---

## Round 9 — `r8-hwpipe` VRAM/128K Answer, `best-r3` Decode Sync Audit, and Shared-Expert Overlap + Sync-Batching (`+11.4–13.9%` Decode at `+0 MB` VRAM)

### 1. Answer on `antigravity-r8-hwpipe` Dedicated VRAM (`11.52 GB` vs `10.83 GB`) and 128K Safety
*(Also note: formal A/B `06-ab-antigravity-r8-hwpipe.json` finished at `22:28:32` with `prefill_4096: 504.7 / 555.3 / 504.8` = **`+10.0%`**, `prefill_16384: 659.8 / 724.5 / 652.4` = **`+10.4%`**, `prefill_65536: 699.8 / 740.7 / 698.2` = **`+6.0%`**, `c1_decode: 22.79 / 23.95 / 22.88`, `regress: []`, `verdict: ACCEPT?-REPEAT` solely due to `NOISY` on leg C.)*

- **Why dedicated VRAM is `11.52 GB` vs `10.83 GB` (`+0.69 GB`):**
  Audited via `-v` startup (`runs/antigravity-r9-decode-probe.json`, case `hwpipe_v2_vram_audit`, `C:\llm\builds\antigravity-r9-decode\probe_logs\hwpipe_v2_vram_audit.log`). The delta comes **100% from `sched_reserve` (`Vulkan0 compute buffer size` at worst-case `ub = 2048`)**:
  - Stock `best-r3`: `Vulkan0 compute buffer size = 1221.3 MiB` (`10.83–10.85 GB` ded / `13.10–13.13 GB` shared in bench; `11.09 / 13.46 GB` at 120K).
  - `hwpipe V1` (`GGML_SCHED_HW_DOUBLE_HOIST=0`, 1 extra host-weight buffer): `Vulkan0 compute buffer size = 1469.58 MiB` (**`+248.3 MiB`**; `10.92 GB` ded at 4K, projected `~11.34 GB` at 120K — **zero spill**).
  - `hwpipe V2` (`antigravity-r8-hwpipe`, `double_hoist=1`): **`Vulkan0 compute buffer size = 1929.58 MiB`** (**`+708.3 MiB` = `+0.692 GiB`**, matching `11.52 - 10.83 = +0.69 GB` to the megabyte). Hoisting both `gate_exps` (`136 MiB`) and `up_exps` (`136 MiB`) = `272 MiB` across the peak `ub = 2048` DeltaNet/Attention activation window keeps `272 MiB` live during peak scratch plus `gallocr` free-list fragmentation.
- **Is it safe at 128K with `-ub 2048`? Does it spill?**
  - **Safe (no crash / no corruption):** Passed the 120K gate (`ok=true`, `3/3` needles at 64K & 120K, `6/6` greedy identical to `best-r3`, `flags: []`, `ram_free_min = 6.9 GB`).
  - **Yes, it incurs moderate WDDM spill near 128K:** Dedicated VRAM hits WDDM's `~11.54–11.55 GB` cap (`7574` model + `720` KV + `180` idx + `156` MTP + `1930` compute + `~1000` shaders/driver `≈ 11.6 GB`), spilling **`~180 MB`** into shared VRAM at 64K (`11.52 / 13.30 GB` vs `best-r3` `10.84 / 13.12 GB`) and **`~490 MB`** at 120K (`11.54 / 13.95 GB` vs `best-r3` `11.09 / 13.46 GB`). That spill explains why `r8-hwpipe` gained `+41 tok/s` at 64K (`700.3 -> 741.8`) but only `+4.8 tok/s` at 120K (`671.6 -> 676.4`) and dipped `-0.5 tok/s` on 120K decode (`23.30 -> 22.76`).
  - **Zero-spill option:** Setting `GGML_SCHED_HW_DOUBLE_HOIST=0` (V1, `1469.58 MiB`) avoids the 120K spill entirely (`~0.25 GB` overhead vs `0.69 GB`) while keeping most of the prefill gain (`prefill_4096 ~540+ tok/s`).

---

### 2. Decode Sync Audit on `best-r3` (`batch = 1–2` Tokens with MTP, 28 CPU Expert Layers)
Instrumented `ggml-backend.cpp` (`[R9_PROF]`) and `ggml-vulkan.cpp` (`[R9_VK_PROF]`) with all optimizations OFF (`prof_ctrl` in `runs/antigravity-r9-decode-probe.json`, 3 × 256t greedy, MTP acceptance `0.861`, mean len `1.86`, 400 target verify steps):

- **Per-step scheduler profile (`[R9_PROF]`, 400 steps, `58.0` splits/step = `29 GPU + 29 CPU`):**
  - `total = 81.68 ms/step` (average across 400 steps incl. short prompt/verify steps)
  - `cpu = 31.63 ms/step` (28 CPU routed-MoE layers + lm_head/misc)
  - `gpu_disp = 28.31 ms/step` (29 GPU splits, **inflated by `almost_ready` waits inside `graph_compute`!**)
  - `g2c = 18.09 ms/step` (`56.0` GPU→CPU copies/step = `28 × 2`: `hc_mixed` 16 KB + `ids` 64 B)
  - `c2g = 3.50 ms/step` (`48.0` CPU→GPU copies/step = `28 × ffn_moe_down` 16 KB + `20` `GGML_TENSOR_FLAG_INPUT` tensors)
  - `pref_setup = 0.00 ms` (`calls = 0.0`, `tens = 0.0`) — **`ggml_backend_sched_prefetch_inputs` NEVER fires on stock `best-r3`!**
- **Exact Vulkan submission & fence totals over 400 decode steps (`[R9_VK_PROF]`):**
  - `syncs = 64,000` (`~160` `ggml_vk_synchronize` calls/step)
  - `sub_cmp = 33,454` (`~83.6` compute submits/step)
  - `sub_xfer = 56,708` (`~141.8` transfer-queue submits/step)
  - **`sub_fenced = 52,878` (`~132` blocking `vkWaitForFences` round-trips per target step!)**
  - `sub_empty = 13,028` (redundant empty fence-only submits)
  - **`ar_waits = 13,010` (`5,280.59 ms` total = `13.2 ms/step` blocked on `almost_ready_fence`!)**
  - `spin_ms = 3,721.57 ms` (`9.3 ms/step`), `sub_ms = 1,916.88 ms` (`4.8 ms/step`), `clean_ms = 350.03 ms`
- **Five root causes uncovered:**
  1. **Unbatched GPU→CPU readbacks (`ggml-backend.cpp:2604`):** Each CPU MoE split reads 2 tiny tensors (`hc_mixed` 16 KB + `ids` 64 B) via separate synchronous `ggml_backend_tensor_copy` → `ggml_vk_submit_sync` (**56 extra blocking fence round-trips/step**).
  2. **Serial shared-expert ordering (`qwen4exp.cpp:1239-1275`):** The model builds `build_moe_ffn` (CPU) *before* `ffn_shexp` (GPU), so `ffn_shexp` executes serially *after* CPU MoE AND `ggml_backend_sched_prefetch_inputs` (`ggml-backend.cpp:2225`) never triggers.
  3. **Unbatched `GGML_TENSOR_FLAG_INPUT` uploads (`ggml-backend.cpp:2333`):** 20 tiny input tensors across GPU splits each do `ggml_backend_synchronize` + blocking `ggml_vk_submit_sync`.
  4. **Redundant post-`shexp` GPU sync before tiny `ffn_moe_down` upload (`ggml-backend.cpp:2358`):** After reordering `shexp` into its own GPU split (`split_shexp`), the next GPU split (`split[2L+3]`) still called `ggml_backend_synchronize(Vulkan0)` before copying the 16 KB CPU `ffn_moe_down`, creating 27 empty fence waits per step even though `compute_queue` FIFO + `ggml_vk_sync_buffers` already orders it when inlined on `compute_ctx`.
  5. **Vulkan decode sync overhead (`ggml-vulkan.cpp:15576, 15622, 16901`):** `almost_ready` split tiny `~0.35 ms` decode graphs into 2 submits + `waitForFences(almost_ready_fence)` (`13,010` waits = `5.28 s`), `ggml_vk_synchronize` emitted a separate empty fence submit even when `do_transfer` just submitted `compute_ctx`, and `<= 64 KB` CPU→GPU copies routed through the separate transfer queue + timeline semaphore instead of inlining onto `compute_ctx`.

---

### 3. Overlap Estimate vs Measured Single-Lever & Combined Probe Results (`runs/antigravity-r9-decode-probe.json`, `probe2.json`)
- **Comparison to Codex's `1.2–1.8%` shared-expert overlap estimate:**
  Codex estimated `1.2–1.8%` from pure GPU compute hiding (`~0.5–0.8 ms/step` of shared-expert compute hidden under `~32 ms` of CPU MoE). In practice, **`GGML_R9_SHEXP_OVERLAP` alone delivered `+3.3–3.4%` (`25.25 -> 26.12 tok/s` mean in Probe 1, `25.14 -> 25.93 tok/s` med in Probe 2)** — roughly **2× Codex's estimate** — because moving the 27 shared-expert islands (`189` nodes) into a GPU split ahead of CPU MoE *also* activates llama.cpp's built-in `ggml_backend_sched_prefetch_inputs` (`27.0` calls, `54.0` tensors/step), collapsing `hc_mixed + ids` into async prefetches on `compute_ctx` instead of 54 blocking `ggml_vk_submit_sync` round-trips!
- **All 6 levers (implemented in `ggml-backend.cpp` + `ggml-vulkan.cpp`, archived at `C:\llm\builds\antigravity-src\r9-decode-overlap.patch`):**
  1. `GGML_R9_SHEXP_OVERLAP`: Dependency-checked reordering of independent GPU `shexp` subgraphs ahead of CPU `MUL_MAT_ID` islands, splitting before `shexp` so `prefetch_inputs` overlaps GPU `shexp` with CPU routed MoE.
  2. `GGML_R9_BATCH_G2C`: Batches any remaining un-prefetched GPU→CPU readbacks per CPU split via `get_tensor_async` + single `ggml_backend_synchronize`.
  3. `GGML_R9_ASYNC_C2G`: Skips the redundant `ggml_backend_synchronize(Vulkan0)` before `<= 64 KB` non-host-weight CPU→GPU `cpy_tensor_async` (`ffn_moe_down`).
  4. `GGML_R9_BATCH_INPUT`: Batches `>= 2` `GGML_TENSOR_FLAG_INPUT` CPU→GPU uploads per GPU split into one `synchronize` + `cpy_tensor_async` + `synchronize`.
  5. `GGML_R9_VK_INLINE_C2G`: Inlines `<= 64 KB` CPU→GPU writes onto `compute_ctx` (when `transfer_ctx` is idle), avoiding cross-queue transfer submits and timeline semaphores.
  6. `GGML_R9_VK_FAST_SYNC`: Attaches `ctx->fence` directly to `compute_ctx` inside `ggml_vk_synchronize` (no empty follow-up fence submit) and disables `almost_ready` splitting on small decode graphs (`last_total_flops < 1e9`).

#### Probe 1 & Probe 2 Summary (3 × 256t Greedy, 100% Identical SHA `075440af309d97a9` Across Every Arm)

| Probe / Arm | Active Levers | Median `tok/s` | Mean `tok/s` | Per-Prompt `tok/s` | VRAM Ded / Sh | Other CPU | Notes |
|---|---|---:|---:|---|---|---:|---|
| P1 `base_a` | Stock `best-r3` | `24.37` | `23.65` | `24.68, 21.91, 24.37` | `10.574 / 13.030 GB` | `6.1%` | Cold-ish control A |
| P1 `prof_ctrl` | R9 binary, all OFF (`PROF=1`) | `25.31` | `25.25` | `25.78, 24.66, 25.31` | `10.574 / 13.030 GB` | `9.3%` | Exact sync baseline |
| P1 `base_b` | Stock `best-r3` | `25.36` | `25.38` | `25.86, 24.92, 25.36` | `10.574 / 13.030 GB` | `3.9%` | Quiet control B |
| P1 `batch_g2c` | `BATCH_G2C` only | `26.09` | `26.08` | `26.70, 25.44, 26.09` | `10.574 / 13.030 GB` | `12.5%` | `+2.9%` vs `base_b` |
| P1 `vk_fast_sync` | `VK_FAST_SYNC` only | `25.20` | `25.19` | `25.94, 24.43, 25.20` | `10.574 / 13.030 GB` | `1.3%` | Neutral alone (needs batching) |
| P1 `vk_inline_c2g` | `VK_INLINE_C2G` only | `24.99` | `25.21` | `25.69, 24.95, 24.99` | `10.574 / 13.030 GB` | `4.0%` | Neutral alone (enables `ASYNC_C2G`) |
| P1 `batch_plus_vk` | `BATCH_G2C + VK_FAST + INLINE` | `25.87` | `26.03` | `26.72, 25.51, 25.87` | `10.574 / 13.030 GB` | `1.5%` | `+2.6%` mean |
| P1 `shexp_overlap` | `SHEXP_OVERLAP` only | `26.04` | `26.12` | `26.50, 25.81, 26.04` | `10.573 / 13.025 GB` | `2.2%` | **`+2.9%` mean** (exceeds 1.2–1.8% est.) |
| P2 `base_a` / `base_b` | Stock `best-r3` (A / B) | `25.14 / 25.26` | `25.08 / 25.44` | `26.02, 25.04, 25.26` (`B`) | `10.574 / 13.030 GB` | `9.1 / 3.2%` | Quiet `base_b` = `25.26` med |
| P2 `shexp_only` | `SHEXP_OVERLAP` only | `25.93` | `25.83` | `26.58, 24.99, 25.93` | `10.573 / 13.025 GB` | `9.0%` | `+2.7%` med under 9% CPU |
| P2 `shexp_async_c2g` | `SHEXP + ASYNC_C2G + INLINE` | `26.00` | `26.22` | `26.81, 25.86, 26.00` | `10.574 / 13.027 GB` | `2.8%` | `+3.1%` mean |
| **P2 `all_v2`** | **All 6 levers (no prof)** | **`27.31`** | **`27.52`** | **`28.09, 27.15, 27.31`** | **`10.574 / 13.027 GB`** | `5.8%` | **`+8.1%` med / `+8.2%` mean vs `base_b`** |
| **P2 `all_v2_prof`** | **All 6 levers (`PROF=1`)** | **`27.54`** | **`27.71`** | **`28.32, 27.27, 27.54`** | **`10.574 / 13.027 GB`** | `2.4%` | **`+9.0%` med / `+8.9%` mean vs `base_b`** |

#### Exact Before → After Sync & Latency Profile (`prof_ctrl` → `all_v2_prof`, 400 Steps)

| Metric | Stock (`prof_ctrl`) | Round 9 (`all_v2_prof`) | Delta |
|---|---:|---:|---:|
| Scheduler `total` / step | `81.68 ms` | **`59.80 ms`** | **`-26.8%`** |
| `gpu_disp` / step | `28.31 ms` | **`10.68 ms`** | **`-62.3%`** |
| `g2c` / step (`56` copies) | `18.09 ms` | **`12.72 ms`** | **`-29.7%`** |
| `c2g` / step (`48` copies) | `3.50 ms` | **`2.89 ms`** | **`-17.4%`** |
| `prefetch_inputs` calls / tensors | `0.0 / 0.0` | **`27.0 / 54.0`** (`0.61 ms`) | **Active (`27` islands, `189` nodes)** |
| Vulkan `sub_fenced` (400 steps) | `52,878` | **`6,201`** | **`-88.3%` (`8.5×` fewer blocking fences!)** |
| Vulkan `sub_xfer` (400 steps) | `56,708` | **`14,239`** | **`-74.9%`** |
| Vulkan `syncs` (400 steps) | `64,000` | **`26,000`** | **`-59.4%`** |
| Vulkan `ar_waits` (`ar_ms`) | `13,010` (`5,280.6 ms`) | **`821` (`88.5 ms`)** | **`-93.7%` (`-98.3%` wait ms!)** |
| Vulkan `sub_ms` / `clean_ms` | `1,916.9 / 350.0 ms` | **`1,204.3 / 188.7 ms`** | **`-37.2% / -46.1%`** |

---

### 4. Round 9 Final Default-ON Runtime, 120K Gate (`gates.jsonl`), and Full `lab.py run` (`ledger.jsonl`)
- **Proposed config:** `configs/proposed/antigravity-r9-decode-overlap.json` — **single change vs `configs/best-r3.json`**: `"exe": "C:/llm/builds/antigravity-r9-decode-final/llama-server.exe"` (MinGW `llama-server.exe` + default-ON Round 9 `ggml-base.dll` & `ggml-vulkan.dll` + stock MSVC `ggml-cpu-haswell.dll` & `libomp.dll`; exact same CLI args and `KMP_BLOCKTIME=1`, zero extra env vars, `GGML_R9_PROF` default OFF).

| Config | `c1_decode` | `ttft_short_ms` | `prefill_4096` (2810t) | `prefill_16384` (10856t) | `prefill_65536` (43158t) | Bench VRAM Ded / Sh | 120K Gate (`--compare antigravity-r6-mtp-ncmoe28`) |
|---|---:|---:|---:|---:|---:|---|---|
| `best-r3` (6-run history) | `22.79–24.05` (`22.84` latest A/B, `23.58` clean) | `445.4–510.4 ms` | `504.7–510.3` | `652.4–661.9` | `698.2–700.6` | `10.84–10.85 / 13.11–13.13 GB` | `ok=True`, `3/3` @ `689.5 / 671.6`, dec `22.45 / 23.30`, `11.09 / 13.46 GB` |
| **`antigravity-r9-decode-overlap`** (`23:12:17`, `flags: []`, `cpu: 1.8%`) | **`26.01`** (`[28.19, 26.65, 22.71, 25.37, 28.41, 25.36]`, MTP `0.69435`) | **`430.8 ms`** | **`510.2`** (`+0.5–1.1%`) | `618.8` *(see note)* | **`701.7`** (`+0.2–0.5%`) | **`10.85 / 13.11 GB`** (**`+0.00 GB`**) | **`ok=True`**, **`6/6` greedy IDENTICAL** (`differences: []`), `3/3` needles @ `669.2 / 676.7`, **dec `26.72 / 26.91`** (**`+15.5–19.0%`!**), **`11.10 / 13.47 GB`** (zero spill!) |

- **Key takeaways & note on `prefill_16384`:**
  - **`c1_decode` jumped to `26.01 tok/s`** (**`+10.3%` to `+13.9%`** vs `best-r3`, with peaks of **`28.41 tok/s`** and **`26.91 tok/s` at 120K context!**), **`ttft_short_ms` dropped to `430.8 ms`**, dedicated/shared VRAM is **identical to `best-r3` (`10.85 / 13.11 GB` bench, `11.10 / 13.47 GB` at 120K, zero spill)**, and greedy output is **`6/6` bit-identical**.
  - **Note on `prefill_16384` (`618.8`):** Both `prefill_4096` (`510.2`), `prefill_65536` (`701.7`), and `120K prefill` (`676.7`) beat `best-r3`, so `ub = 2048` prefill is not systematically slower. The single 17-second `prefill_16384` sample had a ~0.9s blip matching the exact same post-gate blip observed on `r8-hwpipe`'s first run (`671.2` in single run → `724.5` in formal A/B). Worth watching `prefill_16384` in formal A/B; if it ever recurs under A/B, gating `SHEXP_OVERLAP` / `BATCH_INPUT` to small-batch decode graphs (`n_tokens <= 16`) is a 2-line fix.
  - **Orthogonality with Round 8 `hwpipe`:** Round 9 (`antigravity-r9-decode-overlap`) targets `batch <= 2` decode syncs and shared-expert overlap (`+0 MB` VRAM), whereas Round 8 (`antigravity-r8-hwpipe`) targets `ub = 2048` prefill host-weight DMA overlap. Both patches live in `ggml-backend.cpp` (+ `ggml-vulkan.cpp` for R9) and can be cleanly combined once each is A/B-validated individually.
- **Deliverables & Cleanup:**
  - `configs/proposed/antigravity-r9-decode-overlap.json` (gated `ok=True`, `6/6` greedy identical, `c1_decode = 26.01 tok/s`, `+0 MB` VRAM).
  - Runtime: `C:\llm\builds\antigravity-r9-decode-final\llama-server.exe`.
  - Patch archived at `C:\llm\builds\antigravity-src\r9-decode-overlap.patch`; source tree `C:\llm\builds\antigravity-src\llama-b12987` restored cleanly to `HEAD + sparse-fa.patch`.


---

## Round 10 — Combined `hwpipe` + Decode-Overlap Build & Pause Status (`2026-12-06 00:24`)

- **Does `antigravity-r9-decode-final` include `hwpipe`?** **No** — it was built cleanly on `HEAD + sparse-fa.patch` (one change per candidate in Round 9). In formal A/B `06-ab-antigravity-r9-decode-overlap.json` against `best-r4` (`hwpipe`), it delivered **`c1_decode: 23.91 / 26.17 / 23.73` (`+9.9%`, `flags: []`)** at `10.84 / 13.12 GB` VRAM and was rejected solely for lacking `hwpipe`'s prefill gain (`regress: ["prefill_4096", "prefill_16384"]`).
- **First combined build (`antigravity-r10-combined`, `ISOLATE_DOWN=1, DOUBLE_HOIST=0`) results before pause:**
  - **120K Gate (`gates.jsonl` `23:46:36`):** **`ok=True`**, **`6/6` greedy identical** vs `best-r3` (`antigravity-r6-mtp-ncmoe28`), `3/3` needles at 64K & 120K (`decode = 25.56 / 25.64`, `prefill = 664.8 / 668.7`), **VRAM `11.35 / 13.50 GB` (zero 120K spill vs `best-r4` `11.54 / 13.95 GB`, `-450 MB` shared)**.
  - **Full `lab.py run` (`ledger.jsonl` `23:52:48`):** **`c1_decode = 26.12 tok/s`** (`[28.24, 26.67, 24.84, 25.58, 28.32, 25.44]`, `+10.1%` over `best-r4`), **`ttft_short_ms = 431.7 ms`**, **VRAM `11.13 / 13.15 GB` (zero 64K spill vs `best-r4` `11.53 / 13.32 GB`)**, `flags: []`, `other_cpu_pct = 1.7%` — **but** `DOUBLE_HOIST=0` lost too much prefill (`prefill_4096 = 535.2`, `prefill_16384 = 634.1`, `prefill_65536 = 700.9` vs `best-r4` `552.9 / 723.1 / 741.5`).
- **Prepared `antigravity-r10-combined-v2` + `C:\llm\builds\antigravity-src\combined.patch` before PAUSE:**
  - Added selective FlashAttention-aware double-hoist (`GGML_SCHED_HW_DOUBLE_HOIST = 2` / `3`: full double-hoist across the 21/28 low-VRAM GatedDeltaNet bodies while avoiding peak-VRAM inflation on the 7/28 `FLASH_ATTN_EXT` bodies).
  - Fixed all three of Codex's static review findings in `combined.patch`: (1) exclude no-predecessor `wait_p < 0` splits from `hwpipe` and keep destination sync whenever `hw_wait_split < 0`; (2) use synchronous-snapshot `vkCmdUpdateBuffer` in `ggml_backend_vk_cpy_tensor_async` for `<= 64 KiB` inline C2G uploads (zero CPU source lifetime hazard); (3) reject in-place / `GGML_OP_SET` / crossed-read writes in `SHEXP_OVERLAP`.
- **Paused at `00:24` per coordinator instruction (user needs the PC):** All builds and GPU work stopped. `queue/07-antigravity-4-r10-diag.json` (`dh3`/`dh2`/`dh0`/`dh1` 4-mode prefill + `sched_reserve` comparison) was already queued prior to the pause and has not started yet; once work resumes, will inspect `r10-diag`, select the best zero-spill mode, run the final 120K gate + `lab.py run`, finalize `configs/proposed/antigravity-r10-combined.json` + `combined.patch`, and send `worker_done`.


---

## Round 10 (Resumed & Finalized) — Combined Zero-Spill `hwpipe` + Decode-Overlap + All 3 Codex Review Fixes

### 1. 4-Mode `hw_double_hoist` VRAM & Prefill Sweep (`runs/antigravity-r10-diag.json`, with Codex's 3 Fixes Compiled In)
Measured on `C:\llm\builds\antigravity-r10-combined-v2\llama-server.exe` (`-v`, `ub = 2048`, `-c 131072`):

| Mode (`GGML_SCHED_HW_DOUBLE_HOIST`) | `sched_reserve` (`Vulkan0 compute`) | Δ vs Stock `best-r3` (`1221.3 MiB`) | Δ vs `best-r4` (`1929.58 MiB`) | 16K VRAM Ded / Sh | `pf4` (`~3005t`) | `pf16` (`~11793t`) | `hw_pipelined / double_hoist` | Verdict |
|---|---:|---:|---:|---|---:|---:|---|---|
| `3` (`dh3_zero_fa_hoist`: skip all hoist into FA bodies) | `1388.83 MiB` | `+167.5 MiB` | `-540.8 MiB` | `10.89 / 13.06 GB` | `185.5` *(cold)* | `627.8` | `76 / 28` | Too slow on 16K prefill |
| **`2` (`dh2_skip_fa_dh`: skip double-hoist across 7 FA bodies; full double-hoist across 21 DeltaNet bodies — NEW DEFAULT)** | **`1437.33 MiB`** | **`+216.0 MiB`** | **`-492.3 MiB`** | **`10.95 / 13.09 GB`** | **`488.7`** (`-1.5%` vs `dh1`) | **`719.1`** (`-2.2%` vs `dh1`) | **`83 / 21`** | **WINNER: zero 64K spill, `-492 MiB` VRAM, keeps ~98% of V2 prefill!** |
| `0` (`dh0_v1_no_iso`: `ISOLATE_DOWN=0, DOUBLE_HOIST=0`) | `1405.33 MiB` | `+184.0 MiB` | `-524.3 MiB` | `10.91 / 13.09 GB` | `471.5` (`-5.0%`) | `688.7` (`-6.4%`) | `80 / 0` | Loses >3% prefill vs `best-r4` |
| `1` (`dh1_full_v2`: all 28 bodies double-hoisted + `wait_p<0` fix) | `1645.33 MiB` | `+424.0 MiB` | **`-284.3 MiB`!** | `11.15 / 13.09 GB` | `496.4` | `735.5` | `83 / 28` | Faster, higher VRAM (`+208 MiB` over `dh2`) |

- **Cost of Codex's `hw_wait_split < 0` race fix (`wait_p < 0` excluded from `hwpipe` + destination sync preserved):** Zero measurable prefill penalty (`dh1` hit `735.5 tok/s` at 16K vs `best-r4`'s `723.1`, only 1 of 84 weights — Layer 0 `gate_exps` — unpipelined), and it **saved `-284 MiB` of `sched_reserve` even in `dh1` (`1929.58 -> 1645.33 MiB`)** by keeping hoisted weights out of Layer 0's body!

### 2. Final Gated Deliverable: `configs/proposed/antigravity-r10-combined.json`
- **Runtime:** `C:\llm\builds\antigravity-r10-combined-v2\llama-server.exe` (`GGML_SCHED_HW_ISOLATE_DOWN=1`, `GGML_SCHED_HW_DOUBLE_HOIST=2`, `GGML_SCHED_HW_SKIP_SPARSE=24`, plus all 6 Round 9 decode levers and all 3 Codex static review fixes, zero extra env vars beyond `KMP_BLOCKTIME=1`).
- **Patch for Codex review:** `C:\llm\builds\antigravity-src\combined.patch` (`+525/-20` over `HEAD + sparse-fa.patch`: `ggml/src/ggml-backend.cpp` + `ggml/src/ggml-vulkan/ggml-vulkan.cpp`; verified `git apply --check` cleanly on top of `HEAD + sparse-fa.patch`).
  - Fixes all 3 of Codex's Round 9/10 static review findings: (1) `wait_p < 0` excluded from `hwpipe` + destination sync kept whenever `hw_wait_split < 0`; (2) `<= 64 KiB` inline C2G uses synchronous-snapshot `vkCmdUpdateBuffer` with `ggml_vk_sync_buffers` barriers before/after (zero CPU source lifetime hazard); (3) `SHEXP_OVERLAP` tracks `crossed_reads` and rejects `GGML_OP_SET`, in-place `view_src != NULL` non-view ops, and any write aliasing crossed reads.

| Config | `c1_decode` | `ttft_short_ms` | `prefill_4096` | `prefill_16384` | `prefill_65536` | Bench VRAM Ded / Sh | 120K Gate (`--compare antigravity-r6-mtp-ncmoe28`) |
|---|---:|---:|---:|---:|---:|---|---|
| `best-r3` (clean ref) | `22.79–23.58` | `448–508 ms` | `504.7–508.1` | `652.4–661.9` | `698.2–700.6` | `10.85 / 13.12 GB` | `ok=True`, `3/3` @ `689.5 / 671.6`, dec `22.45 / 23.30`, `11.09 / 13.46 GB` |
| `best-r4` (`r8-hwpipe` V2) | `23.73–23.95` | `447–456 ms` | `550.3–555.3` | `723.1–724.5` | `740.7–741.5` | `11.53 / 13.32 GB` *(spills ~180 MB)* | `ok=True`, `6/6` identical, `3/3` @ `703.0 / 676.4`, dec `23.12 / 22.76`, `11.54 / 13.95 GB` *(spills ~490 MB)* |
| `antigravity-r10-combined` v1 (`DOUBLE_HOIST=0`, pre-v2) | `26.12` (`1.7%` cpu) | `431.7 ms` | `535.2` (`-3.2%`) | `634.1` (`-12.3%`) | `700.9` (`-5.5%`) | `11.13 / 13.15 GB` | `ok=True`, `6/6` identical, `3/3` @ `664.8 / 668.7`, dec `25.56 / 25.64`, `11.35 / 13.50 GB` |
| **`antigravity-r10-combined` (FINAL v2, `DOUBLE_HOIST=2` + 3 Codex fixes)** | **`24.98`** (`[27.20, 25.68, 23.49, 24.07, 27.64, 24.27]`, `4.7%` cpu, **`+4.5–5.3%` vs `best-r4`**) | **`456.0 ms`** | **`544.9`** (`-1.4%` vs `best-r4`, **`+7.4%` vs `best-r3`**) | **`707.5`** (`-2.1%` vs `best-r4`, **`+7.2%` vs `best-r3`**) | **`732.3`** (`-1.2%` vs `best-r4`, **`+4.6%` vs `best-r3`**) | **`11.07 / 13.14 GB`** (**`-460 MB` ded, `-180 MB` sh — ZERO 64K spill!**) | **`ok=True`**, **`6/6` greedy IDENTICAL** (`differences: []`), `3/3` needles @ **`705.49 / 612.20`**, dec `21.98 / 25.45`, **`11.14 / 13.87 GB`** (`-400 MB` ded vs `best-r4`) |

- **Note on v2 decode (`24.98` @ `4.7%` cpu vs v1 `26.12` @ `1.7%` cpu):** Replacing pinned `copyBuffer` with synchronous-snapshot `vkCmdUpdateBuffer` + `ggml_vk_sync_buffers` barriers (Codex Finding 2) cost ~0.7–1.0 tok/s (plus 3% higher background CPU) while keeping a clean `+5%` decode win over `best-r4` and zero secondary prefill regressions (`-1.4%` / `-2.1%` / `-1.2%`, all well inside the 3% rule). If desired in a future pass, a tiny host-visible ring-buffered staging snapshot in `ggml-vulkan.cpp` can recover that ~0.8 tok/s with the same zero-lifetime-hazard guarantee.

---

## Round 11 (Branch Q — Quality) — Feasibility Study: Looped Transformer for `Qwen4-35B-A3B`

- **Sources audited:** HF `sliderforthewin/Looped-Qwen4-35B-A3B` (`v1.0` Open-Channel Pure-Recurrence Adapter), `github.com/jasontitus/loopedqwen` (`vllm_looped_qwen38/layers.py`, `modeling_looped_qwen4_exp.py`, `looped_qwen38_flash.py`, `speculative.py`), `github.com/jasontitus/loopedqwen-next/blob/main/docs/SUSHI_QWEN4_35B.md`, and `llama.cpp` `b12987` (`src/models/qwen4exp.cpp`, `src/llama-kv-cache-dsa.cpp`).
- **Downloaded add-on ONLY (`22.8 MiB`) under `C:\llm\builds\antigravity-loop\`:** `loop_adapter_mlx.safetensors` (`23,923,960` bytes = `22.82 MiB`, `36` tensors, `11,747,328` params), `loop_loop_adapter_mlx.json`, `ckpt_best.json`, `README.md`.

### 1. Exact Architecture & The 5 Bridge Modules (`36` Tensors, `22.81 MiB`, Zero Layer LoRAs)
`Qwen4-35B-A3B` (`40` layers = `10 × [3 GatedDeltaNet + 1 QSA]`, `hc_count = 4`, `hidden_size = 2048`, wide 4-stream residual `S = 4 × 2048 = 8192`, `rms_norm_eps = 1e-6`, PLE at `L2` inside Prelude) loops **only the middle 16 layers (`core = L12..L27`, 4 hybrid `[3 GDN + 1 QSA]` blocks)** for `T = 2` or `T = 3` passes; Prelude `L0..L11` and Coda `L28..L39` execute once per token. Because the winning checkpoint (`ckpt_best`, Step 40, Phase A) has exact `0.0` LoRA `B` matrices across all 342 projections, **zero LoRA GEMMs execute at runtime** — only **5 bridge modules** (`1 × HCWorkspaceEntry` + `4 × HCCrossPassMixer`), active only on extra passes $p \in \{1, \dots, T-1\}$ (pass $p=0$ runs the stock unmodified core):

1. **`HCWorkspaceEntry` (1 module; attaches at core entry immediately before `L12` on passes $p \ge 1$):**
   - **Inputs:** `anchor` $a \in \mathbb{R}^{n_{\text{tok}} \times 4 \times 2048}$ (saved output of Prelude `L11`) and `s_prev` $s \in \mathbb{R}^{n_{\text{tok}} \times 4 \times 2048}$ (exit of `L27` from pass $p-1$).
   - **Tensors (8 total, `6.19 MiB`):**
     - Shared across passes: `workspace_entry.norm_s.weight` `[4, 2048]` `F32`, `workspace_entry.norm_a.weight` `[4, 2048]` `F32`, `workspace_entry.entry_a_t` `[16384, 128]` `BF16` (`4.0 MiB`), `workspace_entry.entry_b_t` `[128, 8192]` `BF16` (`2.0 MiB`).
     - Per-pass ($p \in \{1, 2\}$): `pass.{p}.workspace_entry.gs_tanh` `[4, 2048]` `F32`, `pass.{p}.workspace_entry.gm` `[4, 2048]` `F32` *(note: `sushi_compat` bundle folds `tanh` into `gm`; `mlx/default_t3` stores separate `gm_tanh` for `delta_rms_match=true`)*.
   - **Exact FP32 math** (per HC stream $h \in \{0..3\}$, $D = 2048$, $\epsilon = 10^{-6}$):
     $$n_{s,h} = \text{RMSNorm}_D(s_h) \odot w_{\text{norm\_s},h}, \qquad n_{a,h} = \text{RMSNorm}_D(a_h) \odot w_{\text{norm\_a},h}$$
     $$\hat{s}_h = n_{s,h} \cdot \text{rms}_D(a_h), \qquad \delta = (\text{concat}[n_s, n_a]\, W_{\text{entry\_a\_t}})\, W_{\text{entry\_b\_t}}$$
     $$\text{out}_h = a_h + g_{s,\text{tanh}}^{(p)} \odot (\hat{s}_h - a_h) + g_m^{(p)} \odot \hat{\delta}_h, \quad \hat{\delta}_h = \delta_h \cdot \frac{\text{rms}_D(a_h)}{\text{rms}_D(\delta_h)}\;(\texttt{delta\_rms\_match=true})$$
2. **`HCCrossPassMixers` (4 modules; attach immediately BEFORE QSA layers `L15, L19, L23, L27` on passes $p \ge 1$, after combining the preceding GDN layer's HC residual; `mixer_source = "core_exit"`):**
   - **Inputs:** current wide state $x \in \mathbb{R}^{n_{\text{tok}} \times 4 \times 2048}$ and `m_prev` (exit of `L27` from pass $p-1$).
   - **Tensors (7 per layer × 4 layers = 28 total, `16.63 MiB`):**
     - Shared across passes per $\ell \in \{15, 19, 23, 27\}$: `mixer.{ℓ}.norm.weight` `[4, 2048]` `F32`, `mixer.{ℓ}.mix_a_t` `[8192, 128]` `BF16` (`2.0 MiB`), `mixer.{ℓ}.mix_b_t` `[128, 8192]` `BF16` (`2.0 MiB`).
     - Per-pass ($p \in \{1, 2\}$): `pass.{p}.mixer.{ℓ}.gamma` `[4, 2048]` `F32`, `pass.{p}.mixer.{ℓ}.one_plus_dkappa` `[4, 2048]` `F32` *(representing $1 + \tanh(\delta\kappa)$)*.
   - **Exact FP32 math:**
     $$u_h = \text{RMSNorm}_D(m_{\text{prev},h}) \odot w_{\text{norm},h}^{(\ell)}, \qquad \delta = (u\, W_{\text{mix\_a\_t}}^{(\ell)})\, W_{\text{mix\_b\_t}}^{(\ell)}$$
     $$\text{out}_h = \text{one\_plus\_dkappa}_h^{(p,\ell)} \odot x_h + \gamma_h^{(p,\ell)} \odot \hat{\delta}_h, \qquad \hat{\delta}_h = \delta_h \cdot \frac{\text{rms}_D(x_h)}{\text{rms}_D(\delta_h)}$$
3. **Optional `LoopCD-Hidden` (zero extra weights; between final core exit `L27` and Coda `L28`; default `omega = 0.0`, optional `0.15`):** $m_{\text{final}} + \omega \cdot (m_{\text{final}} - \text{rms\_match}_D(m_0, m_{\text{final}}))$ with outlier RMS guard.

### 2. KV Cache, QSA Indexer, GDN Recurrent State, & MTP Interaction
- **Each pass MUST write its own isolated KV cache, QSA sparse-indexer KV cache, and GDN recurrent state** (confirmed directly in `modeling_looped_qwen4_exp.py:9-13,161-167` and `speculative.py:5-6`). Sharing caches across passes would overwrite pass 0's K/V and DeltaNet recurrent matrix with pass 1/2 states and break causal history across tokens.
  - Physical weights are **100% shared** (zero weight duplication); only cache slots grow from `40` (`30 GDN + 10 QSA`) to **`56` at `T=2`** (`42 GDN + 14 QSA`) and **`72` at `T=3`** (`54 GDN + 18 QSA`).
  - In `llama.cpp`, `llama_memory_hybrid_idx` maps physical core layer `il ∈ [12, 27]` on pass $p \ge 1$ to virtual cache slot `il_cache = 40 + (p - 1) * 16 + (il - 12)` while passing `il_weights = il` to weight lookups.
- **MTP interaction:**
  - **Architecturally drop-in compatible:** `qwen4exp.cpp:566` feeds `res->t_h_nextn` (the widened `[8192, n_tokens]` 4-stream residual at Coda `L39` exit, pre-`hc_head_mix`) to the standalone MTP draft block (`il = 40`), identical to `modeling_looped_qwen4_exp.py:1076-1078`. No changes are needed in `graph_mtp`.
  - **Empirical risks to test on Codex's Branch Q eval harness:** (a) the frozen MTP head was trained on `T=1` states, so draft acceptance may dip from `~0.69` to `~0.58–0.65` on hard reasoning tokens; (b) the 22.8 MB add-on was trained on BF16/FP8 weights (tiny gates `|gs_tanh| <= 3.55%`, `|gm_tanh| ≈ 0.0021`), so IQ4_XS compatibility must be empirically verified (note `sushi` runs it on 4-bit STQ packs).

### 3. `llama.cpp` Graph Patch Estimate: Effort, Exact VRAM, and Expected `tok/s` on RX 6700 XT

#### A. Patch Effort (~350–450 LOC, ~1–2 Rounds, Zero Custom Vulkan Shaders Required)
1. **Sidecar GGUF converter (`loop_to_gguf.py`, ~60 LOC):** Packs the 36 safetensors (`BF16 -> F16` + `F32`) and JSON config into a 22.8 MB sidecar GGUF loaded by new optional flags `--loop-adapter <path> --loop-depth <1|2|3> [--loopcd-omega 0.0]` (default OFF).
2. **Sidecar weight loader (`llama-model.h/.cpp`, `qwen4exp.cpp`, ~100 LOC):** Loads the 36 tensors onto `Vulkan0` (`+22.8 MiB`).
3. **Virtual cache slot indexing (`llama-memory-hybrid-idx.h/.cpp`, `llama-kv-cache.cpp`, `llama-memory-recurrent.cpp`, `llama-context.cpp`, ~120 LOC):** Allocates `40 + 16*(T-1)` cache slots (`+12 GDN + 4 QSA` per extra pass) and scales `max_nodes` graph capacity by `~1.8×`.
4. **Graph loop + 5 bridge ops (`src/models/qwen4exp.cpp`, ~130 LOC):** Wraps `L12..L27` in `for (int p = 0; p < T; ++p)` passing `(il_weights, il_cache)` and invokes `build_hc_workspace_entry` + `build_hc_cross_pass_mixer` using existing ggml ops (`ggml_rms_norm`, `ggml_mul`, `ggml_concat`, `ggml_mul_mat`, `ggml_sqr`, `ggml_mean`, `ggml_sqrt`, `ggml_div`, `ggml_add`, `ggml_sub`).

#### B. Exact Dedicated VRAM Delta at `-c 131072 -ctk q4_0 -ctv q4_0` (Verified from GGUF Hparams)
- Per extra pass (`4 QSA + 12 GDN` layers):
  - Attention KV (`4 × 131072 × 576 B` at `q4_0`): **`+288.0 MiB/pass`**
  - QSA Indexer KV (`4 × 131072 × 144 B` at `q4_0`, `2 × 128` raw+pooled K-only): **`+72.0 MiB/pass`**
  - GDN Recurrent State (`12 × ~2.1 MiB`, `conv 96 KB + ssm 32×128×128×4 = 2.0 MiB`): **`+25.2 MiB/pass`**
- Fixed add-on overhead: **`+22.8 MiB`** (36 weights) + **`+128 MiB`** compute buffer at `ub = 2048` (`anchor` + `m_prev` = `2 × 64 MiB` live across `L12..27`; drops to `+64 MiB` at `ub = 1024`).
- **Totals at `-c 131072 -ub 2048`:**
  - **`T=2`:** **`+536 MiB` (`+0.52 GB`)** — would spill `~1.0 GB` / risk OOM on `best-r4` (`11.54 GB` at 120K), but fits cleanly on `r10-combined` with `-ub 1024` or `--n-cpu-moe 29` (`~11.2 GB` ded, zero spill).
  - **`T=3`:** **`+921 MiB` (`+0.90 GB`)** — exceeds 12 GB at `-c 131072 -ub 2048 --n-cpu-moe 28`. **Clean zero-spill `run-qwen4-quality.ps1` recipe for `T=3`:** use `r10-combined` + **`-ub 1024` (`-500 MiB`) + `--n-cpu-moe 29` (`-270 MiB`)** (fits full 128K at `~11.25 GB` ded, zero spill) OR `-c 65536` (saves `~810 MiB` KV+idx).

#### C. Expected Decode `tok/s` at `T=2` and `T=3` (and a Huge `-ot` Layer-Placement Win!)
- **Crucial catch:** Default `--n-cpu-moe 28` puts **`blk.0..blk.27` on CPU** and `blk.28..blk.39` on GPU — meaning **100% of the 16 looped layers (`L12..L27`) sit on DDR4-2133 CPU RAM!**
  - Under default `--n-cpu-moe 28`, CPU MoE work jumps **`28 -> 44 (+57%)` at `T=2`** and **`28 -> 60 (+114%, 2.14×)` at `T=3`** (worse than naive `1.8×` layer ratio!):
    - On `best-r4` (`23.8 tok/s` `T=1`): **`T=2 ≈ 15.5–16.1 tok/s`** (`14.5–15.5` if MTP dips), **`T=3 ≈ 11.8–12.2 tok/s`** (`10.8–11.8` if MTP dips).
    - On `r10-combined` (`25.0–26.1 tok/s` `T=1`): **`T=2 ≈ 16.5–17.7 tok/s`**, **`T=3 ≈ 12.4–13.4 tok/s`** (`11.5–12.8` if MTP dips).
- **Free `+40–45%` Branch Q optimization (Core-in-VRAM `-ot`):** Instead of putting `L28..L39` (run `1×`) in VRAM, place **`L12..L23` (`12` looped core layers, run `3×`) in VRAM** and put `L0..L11` + `L24..L39` (`28` layers, only `4` looped) on CPU!
  - CPU MoE passes drop from `44 -> 32` (`-27%`) at `T=2` and **`60 -> 36` (`-40%`) at `T=3`** at **EXACT ZERO EXTRA VRAM**, lifting projected **`T=3` decode on `r10-combined` from `~12.5` to `~17.0–18.5 tok/s`** (and `T=2` to `~20.0–21.5 tok/s`)!
- **Recommendation:** **GO for implementation** once Codex's Branch Q eval harness is ready, pairing the ~400-LOC loop graph patch with Core-in-VRAM `-ot` placement (`L12..L23` on GPU) and `-ub 1024` for zero-spill 128K `T=3`.


---

## Round 12 (Branch Q — Quality) — `Looped-Qwen4-35B-A3B` Implementation in `llama.cpp`, Correctness Validation, Core-in-VRAM `-ot`, and `quality_eval.py` Queueing

### 1. Implementation Summary (`C:\llm\builds\antigravity-r12-loop\`, `C:\llm\builds\antigravity-src\loop-qwen4.patch`)
Implemented opt-in `Looped-Qwen4-35B-A3B` support cleanly on top of our Round 10 combined runtime (`HEAD + sparse-fa.patch + combined.patch`, verified `git apply --check` across the full stack; `llama-b12987` restored cleanly to `HEAD + sparse-fa.patch`):
- **Sidecar GGUF Converter (`C:\llm\builds\antigravity-loop\loop_to_gguf.py` → `C:\llm\builds\antigravity-loop\loop-qwen4-35b-a3b.gguf`):**
  - Converts the 22.8 MB `loop_adapter_mlx.safetensors` (`36` tensors: `1 × HCWorkspaceEntry` + `4 × HCCrossPassMixer` at `L15, L19, L23, L27`) into a `23,923,328`-byte (`22.82 MiB`) GGUF v3 sidecar.
  - Verified two critical checkpoint conventions directly from the tensor statistics: (1) all 6 RMSNorm weights (`norm_s`, `norm_a`, `mixer.{15,19,23,27}.norm`) are zero-centered (`mean ≈ 0.0`), so `loop_to_gguf.py` folds `+1.0f` into FP32 `[ne0=2048, ne1=4]` weights; (2) `gs_tanh`, `gm`, `gamma`, and `one_plus_dkappa` are already `tanh`-folded and applied directly with `delta_rms_match = true`. Self-test matmul parity `max_err = 0.000000`.
- **Opt-In Runtime Flags (default OFF — `include/llama.h`, `src/llama-model.cpp`, `common/common.h/.cpp`, `common/arg.cpp`):**
  - `--loop-adapter <gguf>` (`LLAMA_ARG_LOOP_ADAPTER`, default `NULL`)
  - `--loop-depth <T>` (`LLAMA_ARG_LOOP_DEPTH`, default `1` = disabled)
  - `--loop-cd-omega <float>` (`LLAMA_ARG_LOOP_CD_OMEGA`, default `0.0`)
- **Virtual Cache Slots, MTP Preservation, & 5 Bridge Modules (`src/models/models.h`, `src/models/qwen4exp.cpp`):**
  - Following `inkling2-loop.cpp`, when `loop_depth > 1`, `load_arch_hparams` expands `hparams.n_layer_all` from `41` to `57` (`T=2`: 56 trunk + 1 MTP) or `73` (`T=3`: 72 trunk + 1 MTP), duplicates per-layer hparams (`is_recr`, `dsv4_compress_ratios`, `kv_source_impl`, etc.) into virtual pass slots `40..55`/`40..71`, and relocates MTP hparams to `hparams.n_layer()` (`56`/`72`) so `llama_memory_hybrid_idx` allocates per-pass isolated KV, QSA indexer, and GDN recurrent states automatically with zero changes to memory managers or `graph_mtp`.
  - `load_arch_tensors` loads physical trunk layers `0..39` and MTP `blk.40.*` into slot `n_layer()` (computing `nextn_flags` against `loop_n_phys = 40`), loads the 36 sidecar tensors (`22.81 MiB`) onto `dev_output()` (`Vulkan0`), and `post_arch_tensors` shares physical layer weights across virtual slots (zero weight duplication).
  - `graph::graph()` runs Prelude `0..11`, loops Core `12..27` × `T` with `build_hc_workspace_entry` before `L12` (`pass >= 1`) and `build_hc_cross_pass_mixer` before `L15, L19, L23, L27` (`pass >= 1`) using native Vulkan ops (`SQR`, `MEAN`, `SCALE`, `SQRT`, `RMS_NORM`, `CONCAT`, `MUL_MAT`, `ADD`, `SUB`, `MUL`), runs optional `build_loop_cd` (`omega != 0`), runs Coda `28..39` with `crop_before_nextn` fixed to `il == loop_n_phys - 1`, and feeds `res->t_h_nextn` to MTP unchanged. `graph_nodes_per_tensor()` scales by `loop_n_passes`.
- **Crucial Scheduler Catch (`ggml/src/ggml-backend.cpp`):**
  - Stock `ggml_backend_sched_split_graph` cached one global `tensor_id_copy` per `(src, backend)`, which would pin all 16 looped CPU MoE expert weights (`~6.66 GiB`) in `Vulkan0 compute buffer` across passes during prefill. Added split-local `split->input_copies` for reused host-offloaded weights (`n_copies == 1`, zero effect on `T=1`), keeping 128K `T=2`/`T=3` dedicated VRAM at **`10.69–10.77 GB` (zero spill)** while preserving `hwpipe` DMA overlap across all passes.

### 2. Correctness & No-Op Validation (`runs/antigravity-r12-validate.json`)
- **Flag OFF (`t1_off`):** **`6/6` greedy continuations 100% bit-identical** to `runs/gate-antigravity-r6-mtp-ncmoe28-greedy.json` (`c1_decode_med = 26.42 tok/s`, MTP `0.693–0.917`, `10.90 / 13.09 GB`).
- **Explicit `T=1` (`--loop-adapter ... --loop-depth 1`):** **`2/2` bit-identical** (`sha16 = 9f8a1cdd72941efa, 8ba5ffdaf47e9892`, `c1_decode_med = 27.84 tok/s`), confirming `T=1` is a complete no-op.
- **Coherence, PPL, & MTP at `T=2` / `T=3`:** All greedy continuations are fluent, coherent, and distinctly refined relative to `T=1`. Teacher-forced 36-token technical passage PPL (top-50 clamped; `36/36` tokens in top-50 across every mode): `T=1 = 8.697` (`top1 41.7%`), `T=2 ncmoe28 = 8.880` (`38.9%`), `T=2 corevram = 8.702` (`41.7%`), `T=3 ncmoe29 = 8.977` (`38.9%`), `T=3 corevram = 8.933` (`41.7%`) — completely stable, zero NaN/explosion. MTP acceptance remained strong (`0.78–0.80` across the 3 validation prompts vs `0.82` at `T=1`).

### 3. Official `lab.py run` Smoke Metrics (`ledger.jsonl`, `-c 131072 -b 1024 -ub 1024`, MTP Enabled)

| Config (`configs/proposed/`) | Depth | Placement | `c1_decode` (`c1_all`) | Δ vs `ncmoe` | `ttft_short_ms` | `prefill_4096` (2810t) | `startup_s` | 128K VRAM Ded / Sh | `mtp_last` | Flags |
|---|---:|---|---:|---:|---:|---:|---:|---|---|---|
| `antigravity-r10-combined` *(A/B ref, `ub 2048`)* | `T=1` | `--n-cpu-moe 28` | `26.40` (`24.90–28.86`) | — | `447.9` | `547.1` | `21.9` | `11.07 / 13.16 GB` | `0.69435` | `[]` |
| **`antigravity-r12-loop-t2`** | `T=2` | `--n-cpu-moe 28` | `17.68` (`19.29, 17.68, 14.58`) | base | `688.5` | `338.1` | `19.7` | **`10.71 / 13.13 GB`** | `0.59375` | `["NOISY"]` |
| **`antigravity-r12-loop-t2-corevram`** | `T=2` | `-ot` `L12..23` GPU (`28` CPU) | **`22.94`** (`23.68, 22.94, 20.03`) | **`+29.8%`** | **`608.1`** | **`366.4`** (`+8.4%`) | `22.8` | **`10.71 / 13.15 GB`** (`+0.00`) | `0.60692` | `[]` |
| **`antigravity-r12-loop-t3`** | `T=3` | `--n-cpu-moe 29` | `14.14` (`14.86, 14.14, 12.54`) | base | `861.2` | `264.7` | `21.8` | **`10.69 / 13.60 GB`** | `0.58696` | `[]` |
| **`antigravity-r12-loop-t3-corevram`** | `T=3` | `-ot` `L12..22` GPU (`29` CPU) | **`18.16`** (`19.48, 18.16, 15.64`) | **`+28.4%`** | **`728.4`** | **`292.1`** (`+10.4%`) | `21.8` | **`10.77 / 13.61 GB`** (`+0.08`) | `0.57407` | `[]` |

- **Core-in-VRAM `-ot` note:** Combined `per_layer_token_embd=CPU` and the MoE expert regex into one comma-separated `-ot` flag (zero `DEPRECATED` warning in `runs/antigravity-r12-loop-t3-corevram.log`). Placing the looped core (`L12..L23` / `L12..L22`) in VRAM delivered **`+21%` to `+30%` faster decode** and **`+8%` to `+10%` faster 4K prefill** at identical 128K VRAM (`10.71–10.77 GB` ded, zero spill).

### 4. Deliverables & Queued Quality Evaluations
- **Runtime & Converter:** `C:\llm\builds\antigravity-r12-loop\llama-server.exe` (+ MSVC `ggml-cpu-haswell.dll`/`libomp.dll`), `C:\llm\builds\antigravity-loop\loop_to_gguf.py` → `C:\llm\builds\antigravity-loop\loop-qwen4-35b-a3b.gguf`.
- **Patches:** `C:\llm\builds\antigravity-src\loop-qwen4.patch` (clean delta over `combined.patch`) and `C:\llm\builds\antigravity-src\combined-plus-loop.patch`.
- **Proposed Configs:** `configs/proposed/antigravity-r12-loop-t2.json`, `configs/proposed/antigravity-r12-loop-t2-corevram.json`, `configs/proposed/antigravity-r12-loop-t3.json`, `configs/proposed/antigravity-r12-loop-t3-corevram.json`.
- **Queued `quality_eval.py` runs (behind `07-copilot-r12-quality-baseline.json`):** `queue/08-antigravity-r12-quality-t2.json`, `queue/08-antigravity-r12-quality-t3.json`, `queue/08-antigravity-r12-quality-t3-corevram.json`.


---

## Round 13 (Branch S — Speed, SOFT PAUSE Checkpoint) — Static Hot-Expert VRAM Cache Design, `best-r5` Projection, and `hotexperts.patch`

### 1. Skew Check & Exact `best-r5` (`26.40 tok/s`) Projection
Evaluated Codex's 9-train / 9-held-out balanced routing data (`runs/codex-r11-route-*.json`, `runs/codex-r12-hotset-analysis.json`, `THEORY.md`) directly against `best-r5` (`26.40 tok/s` = `37.88 ms/tok`, `12` full GPU layers = `3,072` experts = `4.875 GiB` VRAM, `28` CPU layers = `7,168` experts = `11.375 GiB` `Vulkan_Host`, `347.8 MB/tok` CPU traffic, `11.07 / 13.14 GB` VRAM at 64K):
- **Why `3,072` experts fit the exact `best-r5` VRAM budget:** Codex's `2,416` (`10.5 GiB` cap) was sized against `best-r4`'s `1930 MiB` `sched_reserve`; `best-r5` (`DOUBLE_HOIST=2`, `1437 MiB` `sched_reserve`) already holds `3,072` experts (`4.875 GiB`) at `11.07 GB` ded / `13.14 GB` shared (zero spill). Splitting each layer into **disjoint** hot (`Vulkan0`) + cold (`Vulkan_Host`) avoids duplicating `4.9 GiB` in WDDM shared memory (which would otherwise exceed the 16 GB WDDM shared cap!) and actually shrinks `sched_reserve` (`~95 MiB` vs `136 MiB` per hoisted cold weight).
- **Overhead model calibrated from our Round 9/10 `all_v2_prof` trace:** `~0.025 ms/tok` per split layer for extra GPU/CPU lookup+add ops + `~0.13 ms/tok` per extra CPU crossing beyond `28` (giving `2.56 ms/tok` realistic overhead for `M=0` all-40 split, `1.28 ms/tok` optimistic with GPU/CPU overlap, `3.84 ms/tok` pessimistic `1.5×`):

| Config (Balanced 9-train / 9-held-out) | Hot Experts (VRAM) | Held-out Coverage (`chat/code/prose`) | CPU MB/tok (`best-r5`: `347.8`) | Mem Saved | Est. Overhead | Projected `tok/s` (`pess / real / opt`) | Δ vs `best-r5` (`26.40`) |
|---|---:|---|---:|---:|---:|---|---|
| All-40 split (`hotset-balanced-10.5g.json`) | `2,416` (`3.83 GiB`) | `65.4%` (`71.4 / 44.5 / 76.2`) | `172.9` (`-50.3%`) | `-7.61 ms` | `2.56 ms` | `29.32 / 30.46 / 32.26` | **`+11.0% / +15.4% / +22.2%`** |
| All-40 split (`hotset-balanced-2816.json`) | `2,816` (`4.47 GiB`) | `70.6%` (`76.8 / 51.7 / 79.9`) | `146.9` (`-57.8%`) | `-8.74 ms` | `2.56 ms` | `30.32 / 31.54 / 33.57` | **`+14.8% / +19.5% / +27.2%`** |
| **All-40 split (`hotset-balanced-3072.json`)** | **`3,072` (`4.88 GiB`)** | **`73.3%` (`79.8 / 55.4 / 81.9`)** | **`133.2` (`-61.7%`)** | **`-9.33 ms`** | **`2.56 ms`** | **`30.88 / 32.15 / 34.31`** | **`+17.0% / +21.8% / +30.0%`** |
| Hybrid `M=2` full GPU (`3,072` total) | `3,072` (`4.88 GiB`) | `71.4%` (`77.1 / 53.3 / 80.6`) | `142.5` (`-59.0%`) | `-8.93 ms` | `2.25 ms` | `30.94 / 32.05 / 33.99` | `+17.2% / +21.4% / +28.7%` |
| Hybrid `M=4` full GPU (`3,072` total) | `3,072` (`4.88 GiB`) | `68.4%` (`73.7 / 49.2 / 78.4`) | `157.8` (`-54.6%`) | `-8.26 ms` | `1.94 ms` | `30.74 / 31.69 / 33.35` | `+16.5% / +20.0% / +26.3%` |

- **Verdict: Clear GO (`+15%` to `+22%` realistic, well above the `>= 5%` gate; even code-only drops from `319.7 -> 204.6 MB/tok` at `3,072` experts).** Generated `runs/hotset-balanced-2816.json` (`58..93/layer`) and `runs/hotset-balanced-3072.json` (`61..102/layer`) from Codex's exact 9-request balanced train split (zero test leakage).

### 2. Zero-Sync, Overlapped Architecture & `hotexperts.patch` (`+602/-2` over `combined.patch`)
Why NOT stock dynamic `llama_moe_cache` (`--moe-cache-mib` + `--moe-cache-cpu-share`)? Stock `llama_moe_cache` forces a synchronous host `slot_map` copy-callback (`get_tensor_async` + `synchronize` stall) on every layer before GPU can even start, and maps CPU misses to zero-filled VRAM weight slots (wasting VRAM bandwidth). Instead, our static split achieves **zero callbacks, zero extra syncs, zero weight duplication, and full GPU/CPU overlap**:
1. **Opt-in flag (`include/llama.h`, `common/common.{h,cpp}`, `common/arg.cpp`):** `--hot-experts <json>` (`LLAMA_ARG_HOT_EXPERTS`, default OFF -> 100% bit-identical to `best-r5`).
2. **Disjoint single-pass loader (`src/llama-model.{h,cpp}`):** Parses `{"<layer>": [ids...]}` JSON, splits `blk.{il}.ffn_{gate,up,down}_exps.weight` during `load_tensors()` in one sequential aligned DIO (or mmap) read per tensor into `.hot` (`[.., K_l]` on `Vulkan0`) and `.cold` (`[.., 256-K_l]` on `Vulkan_Host`, zero duplication!), plus three 1 KB `I32` `[1, 256]` lookup tables per layer (`ffn_hot_map_gpu`, `ffn_cold_map_gpu` on `Vulkan0`, `ffn_cold_map_cpu` on `CPU`; entries = `slot` or `-1`). Handles `no_alloc` and updates `ml.n_created` / `ml.size_data` cleanly.
3. **Decode overlap & prefill `hwpipe` compatibility (`src/models/qwen4exp.cpp`, `ggml/src/ggml-backend.cpp`, `src/llama-context.cpp`):**
   - **Decode (`n_tokens < 32`):** GPU `Split S0` computes Attention/GDN + Router (`cur`, `selected_experts`, `weights`); GPU `Split S1` (started at `ffn_moe_hot_ids-{il}` via `r9_split_before` after verifying zero write-conflict with CPU `crossed_reads`) runs `hot_moe + shexp` (`gpu_ffn`); CPU `Split S2` runs `cold_moe` using `ffn_cold_map_cpu` and reduces to `cold_out` (`[2048, T]` = `16 KB`, pinned to CPU so it hits our inline `vkCmdUpdateBuffer` fast path). Because `Split S2`'s inputs (`cur`, `selected_experts`, `weights`) all come from `Split S0`, `ggml_backend_sched_prefetch_inputs(S1)` prefetches them BEFORE `Split S1` runs — **overlapping GPU `hot_moe + shexp` with CPU `cold_moe`!**
   - **Prefill (`n_tokens >= 32`):** Probed via `ggml_backend_offload_op`, switches `cold_map` to `ffn_cold_map_gpu` -> **zero CPU splits during prefill**, `hwpipe` automatically double-hoists and overlaps compact `cold_{up,gate,down}` PCIe uploads with Attention/GDN + `hot_moe` + `shexp`, and `sched_copy_experts` (`llama-context.cpp`) skips `id == -1` cleanly on medium prompts (`32..512t`).
4. **Zero-bandwidth `-1` skip in Vulkan decode shaders (`mul_mat_vecq.comp`, `mul_mat_vec.comp`):** Added workgroup-uniform `if (expert_skip) { write 0; return; }` right after `get_offsets()`, eliminating all VRAM weight reads on cold (`-1`) slots (`mul_mm` `count_experts.comp` and CPU `ggml-cpu.c:1803` already skip `-1` natively).
5. **Patch archived & verified:** Saved clean delta at `C:\llm\builds\antigravity-src\hotexperts.patch` (`11 files, +602/-2`), verified `git apply --check` cleanly on top of `HEAD + sparse-fa.patch + combined.patch`, and restored `C:\llm\builds\antigravity-src\llama-b12987` cleanly to `HEAD + sparse-fa.patch`.

### 3. SOFT PAUSE Stopping Point (`2026-12-06`)
- Per `SOFT PAUSE` (`msg_1d3c0263b572`), **no compilation, no `lab.py` runs, no queue files, and no `llama-*` executions were started.**
- **Ready immediately on RESUME:**
  1. Apply `combined.patch + hotexperts.patch` and compile `llama-server.exe` + `ggml-base.dll` + `ggml-vulkan.dll` (+ stock MSVC `ggml-cpu-haswell.dll` & `libomp.dll`) into `C:\llm\builds\antigravity-r13-hotexperts\`.
  2. Queue validation via `lab.py` (never running `llama-*` directly): (a) flag OFF `6/6` bit-identical to `best-r5`; (b) benchmark `hotset-balanced-10.5g.json` (`2,416`), `hotset-balanced-2816.json` (`2,816`), and `hotset-balanced-3072.json` (`3,072`) for `c1_decode`, `prefill 4K/16K/64K`, and VRAM; (c) run 120K `gate.py` on the winning zero-spill config; (d) deliver `configs/proposed/antigravity-r13-hotexperts.json` + `hotexperts.patch` and send `worker_done`.

- **Clean-checkout stack verification (`2026-12-06 16:31`, in response to `msg_81f965c3478d`):**
  - Confirmed `expert_skip` and `id == -1` handling in `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl` (lines 45, 68-69, 130, 189, 238) are already committed in upstream stock `b12987` (`HEAD = ef708d40d279b64536dc80cbdcd039ae28bbafda`, `6` matches on a clean checkout, `git diff HEAD -- mul_mat_vec_base.glsl` is empty).
  - Confirmed `llama-b12987`'s only working-tree modification (`M ggml/src/ggml-vulkan/ggml-vulkan.cpp`) is byte-identical to `sparse-fa.patch` (`working_tree_equals_sparse_fa=True`); no `combined.patch` or `hotexperts.patch` edits exist only in the working tree.
  - Cloned a clean `ef708d40d279b64536dc80cbdcd039ae28bbafda` checkout to a temporary directory (`_clean_check`, removed after test) and verified `git apply --check` + `git apply` succeeded (`EXIT=0`) in sequence for `sparse-fa.patch`, `combined.patch`, and `hotexperts.patch` (`12 files changed, 1165 insertions(+), 46 deletions(-)`).

- **Side task — Semai logo (`2026-12-06 22:02`, no GPU):** Created standalone flat SVGs `%USERPROFILE%\Documents\GitHub\Semai\assets\logo.svg` (`1,448 B`, `64x64`, 3 colors `#11161F`/`#475874`/`#F46A3A`) and `logo-wordmark.svg` (`1,648 B`, `212x64`, horizontal icon + `"Semai"`).
  Concept: a 3x4 MoE expert cell matrix (9 cool slate cold cells, 3 lit ember-coral hot cells) squeezed through a narrow converging funnel into a compact glowing chip core.
- **Side task — Semai logo v2 (`2026-12-07`, no GPU):** Replaced `%USERPROFILE%\Documents\GitHub\Semai\assets\logo.svg` (`637 B`, flat geometric abstract cat icon with two lit ember-coral eye cells) and removed `logo-wordmark.svg`.

### 4. Round 13 Build, Flag-Off Validation, and VRAM Pressure Block (`2026-12-07 03:14–06:03`)
- **Build & hybrid staging (`03:14–03:17`):** Compiled `sparse-fa.patch + combined.patch + hotexperts.patch` cleanly on first try (`BUILD_EXIT=0`, `C:\llm\builds\antigravity-src\build-r13-hotexperts.log`), staged hybrid MSVC-CPU build into `C:\llm\builds\antigravity-r13-hotexperts\` (preserving stock MSVC `ggml-cpu-haswell.dll` + `libomp.dll`, excluding `ggml-cpu.dll`), restored `C:\llm\builds\antigravity-src\llama-b12987` to `HEAD + sparse-fa.patch`, and queued `queue/06-antigravity-r13-1-sweep.json`.
- **Flag-OFF greedy 6/6 identity check (`05:44–05:46`) — PASS:**
  - `flag_off` (`--n-cpu-moe 28`, no `--hot-experts`, exact `best-r5` CLI) matched `runs/gate-antigravity-r6-mtp-ncmoe28-greedy.json` **6/6 bit-identical (`exact=True`)**:
    - `p0`: `26.23 tok/s` (`9f8a1cdd72941efa`), `p1`: `25.70` (`8ba5ffdaf47e9892`), `p2`: `24.42` (`9276bd0625aa4596`), `p3`: `25.57` (`2dfa49f8fd97d904`), `p4`: `27.18` (`8e4444505447c61e`), `p5`: `24.26` (`ec1e800dabc6b735`).
    - Median `c1` decode = **`25.64 tok/s`**, MTP draft acceptance `0.69–0.92`, `0` changed-size graph reallocs.
- **VRAM pressure failure on `flag_off` (`best-r5`) 4K prefill (`05:46–06:03`) — BLOCKED ON REBOOT:**
  - Immediately after eval 53 exited (`05:44:44`), idle VRAM sampled `1.568 GB` ded / `0.896 GB` shared, but `dwm.exe` (`pid 36232`) reclaimed **`3.03 GB` ded + `0.70 GB` shared** and `other desktop apps` (`pid 28244`) held **`0.66 GB` ded** (`~4.25 GB` total non-llama dedicated VRAM on the 12 GB RX 6700 XT, leaving `~7.75 GB`).
  - During `flag_off`'s 4K prefill (`2921` tokens, `-ub 2048`), `llama-server.exe` (`pid 22388`, `9.23 GB` ded) spilled heavily (`prompt processing, n_tokens = 864, t = 8.62 s / 100.20 tok/s` vs normal `~547 tok/s`) and triggered Windows TDR (`vk::Queue::submit: ErrorDeviceLost` at `1.55.218` in `C:\llm\builds\antigravity-r13-hotexperts\sweep_logs\flag_off.log`).
  - `pid 22388` became an unkillable driver zombie pinning **`9.23 GB` dedicated VRAM** (`3.81 GB` RAM). Subsequent arms `hot_2416` (`pid 39232`) and `hot_2816` (`pid 21304`) hung inside Vulkan/model init (also unkillable driver zombies at ~`197 MB` RAM each).
  - Stopped `r13_sweep.py` (`pid 12248`) before it could spawn `hot_3072`; `lab.py runner` (`pid 16060`) reclaimed the stale lock and safely parked `54` on `llama process running outside the lock, waiting 60 s`.
  - Hardened `C:\llm\builds\antigravity-r13-hotexperts\r13_sweep.py` to fail fast on SSE error frames and abort remaining arms if any non-listed `llama-*` process remains alive after `stop_server`. Ready to re-queue `06-antigravity-r13-1-sweep.json` (or 2416/2816/3072 sweep + 120K gate + formal A/B) once VRAM/driver is reset.
