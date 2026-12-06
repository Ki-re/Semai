# Copilot research and proposals

Updated: 2026-12-05 02:02 +01:00

## Scope and baseline

- Read `AGENTS.md`, `PLAN.md`, the inference-optimisation skill, `references/levers.md`, and `references/gotchas.md`.
- Target remains c1 decode first, then prefill at 4K/16K; keep 128K context, VRAM under 12 GB dedicated, and changes lossless. Best config is `configs/qwen4-base-server.json`; `-t 6` is retained because prior work found other generation thread counts worse.
- `python lab.py show` initially failed because `ledger.jsonl` did not exist yet; after the baseline work created it, `show` succeeded. The ledger currently has a quick `qwen4-base-bench` line at 02:00 with `n-cpu-moe` 30/32: `tg128` 17.99/17.66 tok/s, `pp2048` 586.64/568.89 tok/s; this is not a six-rep server A/B for these proposals.
- `llama-server.exe --version`: 1.1.1-dev, build 12987, commit `ef708d40d`. No model was loaded, no GPU job or `lab.py run` was started, no weights were downloaded, and no system settings were changed.

## Speculative decoding findings

Exact option names and defaults below were checked against this build's `llama-server --help`; behavior details were checked in the version-matched [speculative.md at ef708d40d](https://github.com/ggml-org/llama.cpp/blob/ef708d40d/docs/speculative.md).

| Type | Requirement and practical fit |
|---|---|
| `none` | Disables speculation. |
| `draft-simple` | Separate small draft model via `--spec-draft-model`/`-md` or `--spec-draft-hf`; it must be compatible with the target, especially tokenizer/vocabulary. It competes for memory and adds draft compute. |
| `draft-eagle3` | Target-specific EAGLE-3 draft that consumes target hidden states; convert with `--target-model-dir`, which supplies target tokenizer and hidden-state layer indices. No Qwen4-compatible EAGLE3 sidecar was verified. |
| `draft-mtp` | Target's native MTP head or its sidecar. The current Qwen4 GGUF already has MTP, so this is the current low-overhead path. |
| `draft-dflash` | Separate target-specific block-diffusion drafter using target hidden states; `--spec-draft-n-max` is clamped to its trained block width. |
| `draft-dflash2` | DFlash with local convolution and a candidate-selector head. Requires the matching trained head and target hooks. |
| `draft-dspark` | DFlash backbone plus the matching semi-autoregressive Markov head. |
| `draft-lilicorr` | DFlash backbone plus the matching candidate-scorer head. |
| `ngram-simple` | No model; drafts continuations after matching a prior n-gram in token history. Defaults: key N=12, continuation M=48, min hits=1. |
| `ngram-map-k` | No model; hashes/history-maps keys and continuations, with a configurable minimum hit count (default 1). |
| `ngram-map-k4v` | No model; experimental map retaining up to four continuation values per key; useful only when longer repetitions recur. |
| `ngram-mod` | No model; rolling LCG n-gram hash with a shared pool (~16 MB), variable draft length. Defaults: match=24, min=48, max=64; docs caution that MoEs need long drafts. |
| `ngram-cache` | No model; uses n-gram occurrence statistics to propose tokens; external statistics files are optional. |

`--spec-type` accepts comma-separated methods. The b12987 docs explicitly allow mixing one model-backed method with a draftless method and say the draftless method has precedence. Thus n-gram can complement/fallback alongside MTP; do not assume two neural draft models (e.g. MTP+EAGLE) run together. Proposal `copilot-mtp-ngram-mod.json` tests the MTP + `ngram-mod` combination; likely upside is workload-specific (repetitive code/reasoning), with possible regression on ordinary prose.

Parameter distinctions:

- `--spec-draft-n-min` defaults to 0; current `--spec-draft-n-max 1` leaves only 0-vs-1 as a possible lower-bound experiment. Setting it to 1 could force the single MTP draft even on poor-acceptance turns, so I did not force it without acceptance evidence.
- `--spec-draft-p-min` defaults to 0 and this build's help describes it as a greedy-only probability threshold. Current bench sampling uses temperature 0.6, so it is not a promising first knob. DFlash2/LiliCorr docs describe it as confidence-based truncation of their block draft; that does not make it the ordinary sampler's `--min-p`.
- `--min-p` is the output sampler filter, currently 0.0 (disabled) in the config. Changing it changes the sampling distribution, so it is not a lossless speed control.

### Qwen4 draft-model availability

- Hugging Face has `RadixArk/Qwen4-35B-A3B-Dflash2`: 395,158,784 BF16 parameters, `model.safetensors` 790,326,352 bytes (under 1 GB). GGUF conversions also exist: `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` has Q8_0 431,124,512 bytes and BF16 801,484,832 bytes.
- These are small, target-specific DFlash2 drafts, but are not a safe plug-in for this stock b12987 binary. The GGUF card at [dzannotti](https://huggingface.co/dzannotti/Qwen4-35B-A3B-DFlash2-GGUF) says serving needs unmerged Qwen4 target hidden-state hooks; another card at [foobarbif](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) documents a converter fix and results on a different build. I did not download either model. Treat DFlash2 as a future build/compatibility investigation, not a current config proposal.

## CPU findings and ranked proposals

- Help confirms `-tb/--threads-batch` is independent of `-t/--threads` and defaults to the same value. Proposal 1 leaves generation at the prior-best `-t 6` and sets only `-tb 12`; expected benefit is prompt/batch processing (4K/16K prefill), not c1 decode.
- Windows `GetLogicalProcessorInformationEx(RelationCache)` reports two 8 MiB L3 domains: logical CPUs 0–5 have mask `0x3f`, and CPUs 6–11 have mask `0xfc0`. Each mask contains three physical cores with SMT siblings. `--cpu-mask` takes hex and `--cpu-strict 1` enforces placement; the draft CPU mask/strict defaults inherit the main CPU settings. Proposal 2 pins to `0x3f`; locality could help CPU-resident experts, but restricting work to three physical cores could reduce throughput. It is an experiment, not an assumed win.
- `--prio` is supported at -1 low, 0 normal, 1 medium, 2 high, 3 realtime; batch and draft also have priority controls. Avoid realtime because it risks starving Windows. `--poll` accepts 0–100 (default 50); batch/draft polling are 0/1. Lower polling may reduce idle spin but add wake latency. Neither priority nor poll is proposed ahead of affinity/batch split because current decode is believed memory-bandwidth-bound and these can hurt responsiveness.
- Ranked by expected gain against the primary c1 goal, then secondary prefill: (1) CCX-local affinity, exploratory decode candidate; (2) MTP + ngram-mod, potentially material on repetition-heavy output but lower general-workload likelihood; (3) `-tb 12`, likely prefill-only improvement.

## Files and validation

- `configs/proposed/copilot-ccx-local.json`
- `configs/proposed/copilot-mtp-ngram-mod.json`
- `configs/proposed/copilot-batch-threads12.json`
- Parsed all three as JSON and compared them to `qwen4-base-server.json`: each changes only its intended argument(s); retained all other model/server settings. The affinity mask and strict flag are treated as one placement policy.
- All added flags/types appear in the exact build's help, so no new flag/build/environment variable is required. No runtime smoke test was run while the coordinator's baseline/queue was active; in particular, the combined MTP+ngram startup remains unverified. Run candidates through `python lab.py run <config>` and the coordinator's control/candidate/control protocol before accepting any.
- Did not edit `PLAN.md`, `best-config.json`, `lab.py`, or another agent's files; did not commit.

## 2026-12-05 03:03 — Taking over Antigravity's round-1 Vulkan work

- Continued Antigravity's task after its quota ended. Read sections 4–7 of `logs/agents/antigravity.md` fully.
- Ledger check: batch-2 names `smoke-*-r3` and `smoke-ub*-p4096` were absent. Their configs existed under `C:\llm\builds\antigravity-smoke\`; queued all five through `LAB_AGENT=copilot python lab.py run ...`, so they wait serially behind the GPU lock rather than starting directly.
- At queue start, the lock belonged to orchestrator run `configs/abl-base-ncmoe35-nomtp-server.json` (pid 4992 / child 8224), since 02:57:47. The smoke command is still waiting, and no batch-2 model load or second GPU job was started.
- Antigravity batch-1 r1 smoke numbers are retained as evidence:
  - control: pp512 425.76, tg32 19.10
  - `GGML_VK_DISABLE_ASYNC=1`: pp512 461.69 (+8.4%), tg32 19.61 (+2.7%)
  - `GGML_VK_ALLOW_GRAPHICS_QUEUE=1`: pp512 462.87 (+8.7%), tg32 19.29 (+1.0%)
  - `--no-host` and `--no-host --repack 0` were rejected: pp512 fell to 143.17 and 218.93 while tg32 stayed roughly neutral.
- Created and JSON-validated the two exact server proposals:
  - `configs/proposed/antigravity-disable-async.json`
  - `configs/proposed/antigravity-gfx-queue.json`
  Each copy of the base config changes only the new top-level `"env"` object; no arguments change. Both remain lossless-at-the-Kernel-scheduling level and need server/correctness A/Bs.
- No ub4096 proposal is created until `smoke-ub4096-p4096` and `smoke-ub2048-p4096` return. The candidate should become prefill-only with `"metric": "prefill_16384"` only if ub4096 increases 4096 prefill and the 128K server load still fits dedicated VRAM.
- Newer-build check:
  - GitHub compare from b12987 to b13002: 15 commits. The sole Vulkan change, `vulkan: tune Flash Attention flip shader for RDNA3/4 large ubatch (#33683)`, is in `FA_COOPMAT1` tuning. Antigravity measured this RX 6700 XT (`gfx1031`) as `FA_SCALAR`, so it does not apply here.
  - `llama-b13002-bin-win-vulkan-x64.zip` exists and is 38,612,643 bytes (36.8 MiB), under 2 GB, but it is not relevant to this workload. No build was downloaded.
  - v1.1.1 is a stable tag predating b12987 in this release sequence and exposes no asset bundle, so it was not selected.

## 2026-12-05 03:15 — Batch-2 smoke results

- Batch-2 did run through the independently queued Antigravity shell and appeared in `ledger.jsonl`; it was not necessary to duplicate the run.
- Exact r3 p512/n32 control vs env candidates:
  - control: pp512 418.65 +/- 1.63, tg32 18.60 +/- 0.10
  - `GGML_VK_DISABLE_ASYNC=1`: pp512 460.898801, tg32 18.510733
  - `GGML_VK_ALLOW_GRAPHICS_QUEUE=1`: pp512 461.299858, tg32 18.057552
- Relative to r3 control, `disable-async` improved pp512 by 10.1% and changed tg32 by -0.5%; `gfx-queue` improved pp512 by 10.2% and changed tg32 by -2.9%. The r3 env runs did not confirm the earlier r1 decode gains, so the two env proposals should be ranked as prefill/combined candidates, not assumed c1 decode winners. Both showed clean prefill gains but must pass server A/B and no-regression checks.
- ubatch r1 p4096/n32:
  - `-b 2048 -ub 2048`: pp4096 504.64, tg32 19.03
  - `-b 4096 -ub 4096`: pp4096 583.19, tg32 18.76
  - Gain 15.6% for pp4096; tg32 tradeoff -1.4%.
- Added `configs/proposed/antigravity-ub4096.json`, marked `"metric": "prefill_16384"` because the result is a prefill-only smoke. It changes only `-b` and `-ub` from 2048 to 4096. It retains MTP depth 1 and 128K context. The ub4096 smoke used 7.52 GB dedicated / 14.44 GB shared VRAM, versus the 128K server baseline 10.52 / 14.72 GB; a 128K server load is still needed to confirm the final VRAM/scratch allocation.
- The exact b12987 build remains the valid test baseline. No build or model download was performed.

## 2026-12-05 03:58 — 128K server-load smoke status

- Queued `lab.py run configs/proposed/antigravity-ub4096.json`, but stopped that waiter because the lab lock progressed through multiple unrelated round-1 orchestrator A/B runs and did not release within this task window.
- The ub4096 proposal is therefore evidence-qualified by llama-bench, with a remaining 128K server load/OOM check. It is lossless and has a 15.6% 4096-prompt smoke gain, but it is not marked passed until a 128K server run completes cleanly.

## 2026-12-05 05:55 — Round 4 whole-layer split

- The exact help distinguishes `-ngl` from `--n-cpu-moe/-ncmoe` and supports tensor-first-match overrides with `-ot/--override-tensor`. In this build, `-ngl 99` with early-block CPU overrides is the safest way to represent a contiguous whole-layer split: explicit early block tensors go to CPU, while later target layers, block 40 MTP, and the output remain Vulkan. This differs from `--n-cpu-moe 32`, which keeps only routed experts from the first 32 blocks on CPU while attention/GDN/shared tensors stay split.
- THEORY.md weights support the VRAM-bound model: each target routed layer is 416 MiB, plus a 40–82 MiB dense remainder depending on GDN/QSA, MTP block 40 is 594 MiB, and 128K target+draft KV/indexer allocation is about 1.22 GiB. Moving an entire early block CPU removes both its routed and dense weights plus any KV/attention residency for that block.
- Model-aware bracket:
 - 8 GPU tail target blocks (CPU blocks 0–31): ~8 × 416 MiB = 3.33 GiB routed plus ~0.4 GiB dense, MTP 594 MiB and 1.22 GiB KV/base; likely fit with headroom.
 - 12 GPU tail blocks (CPU blocks 0–27): ~4.99 GiB routed plus ~0.6 GiB dense; MTP and KV raise it above 7 GiB, likely fit.
 - 16 GPU tail blocks (CPU blocks 0–23): ~6.64 GiB routed plus ~0.9 GiB dense; MTP and KV give roughly 9.4–10.5 GiB before runtime, probably the largest safe of the three tested candidates.
- Added three lossless placement configs derived from `qwen4-base-server.json`:
 - `configs/proposed/copilot-ngl8.json`: CPU blocks 0–31, Vulkan tail blocks 32–39 + MTP/output.
 - `configs/proposed/copilot-ngl12.json`: CPU blocks 0–27, Vulkan tail blocks 28–39 + MTP/output.
 - `configs/proposed/copilot-ngl16.json`: CPU blocks 0–23, Vulkan tail blocks 24–39 + MTP/output.
 Each replaces the baseline expert split (`--n-cpu-moe 32`) with a whole-block tensor override. It retains MTP d1, 128K context, dio, lazy mode, q4_0 KV, -b/-ub 2048, and -t 6.
- No server smoke completed. The first lab queue attempt saw a llama-server process outside the lock and refused; later active PIDs continued changing as the orchestrator queue ran. All three waits were stopped rather than killing a process owned by the coordinator.

## 2026-12-05 06:16 — Round 5 gate qualification

- Added `gate.py`, a stdlib-only qualification gate that does not modify `lab.py`. It imports `lab.Lock`, `lab.envof`, `lab.health_ok`, `lab.PORT`, and starts/stops the server with the same host/port and CTRL_BREAK/taskkill pattern used by `lab.run_server`.
- CLI: `python gate.py CONFIG.json [--compare other-name]`.
- Greedy mode runs vendor_bench.PROMPTS through the six fixed prompts with temperature 0, seed 42, thinking off, and max_tokens 256. It writes `runs/gate-<name>-greedy.json`. Comparison with `--compare` reports identical count and the first differing whitespace/punctuation token index.
- Long-context mode calls vendor_bench.document at ~64K and ~120K nominal targets, calibrates the vendor's 1.6-word filler to this model's reported prompt token counts, and reports prompt tokens, found/needles, prefill, decode, TTFT, and errors.
- Baseline run `configs/qwen4-base-server.json`:
  - startup 22.8 s
  - VRAM peak 10.94 GB dedicated / 14.95 GB shared
  - greedy prompts: 256 completion tokens each
  - decode: 23.33, 22.43, 20.58, 21.78, 23.27, 20.54 tok/s
  - self-comparison helper verified 6/6 identical
  - ~64K document: 63,950 prompt tokens, 81.57 prefill tok/s, 20.29 decode tok/s, 3/3 needles found
  - ~120K document: device lost during prompt/decode servicing near 81,920 prompt tokens; 0 needles completed, no clean output/usage result
  - overall baseline gate: `ok=false`, due to the 120K Vulkan device-loss failure
- The failure is recorded in `gates.jsonl` and `runs/gate-qwen4-base-server.log`. A separate active llama-server on the abliterated model was confirmed outside the gate and belongs to the current Codex lock; the gate server itself was stopped after its run.
- Ranking before measurement: ngl16 first for more GPU tail compute but higher VRAM risk; ngl12 second for balanced VRAM and CPU attention; ngl8 third for maximum handoff reduction and VRAM headroom. No result is promoted until 128K load and 4K decode/prefill smoke returns.

## 2026-12-05 04:00 — Round 2 DFlash2 verification

- Checked b12987/commit ef708d40d `docs/speculative.md`, `common/speculative.cpp`, `src/models/dflash.cpp`, `src/models/dflash2.cpp`, and `src/models/qwen4exp.cpp`.
- b12987 registers `draft-dflash2` and `draft-dflash` in `common_speculative.cpp`; `src/models/dflash.cpp` detects DFlash2 by `selector_hidden.weight` metadata and requires `target_layers`, while `src/models/dflash2.cpp` loads the DFlash2 conv/selector tensors and builds the candidate lattice.
- Qwen4 target support: commit/tag history showed `model : fix qwen4exp layer inputs for DFlash drafters (#30927)`, included before b12987. At ef708d40d, `src/models/qwen4exp.cpp` loads the 40-trunk + MTP architecture and exposes target layer inputs; the runtime smoke confirms DFlash target features are read from a device buffer. No separate target hidden-state hook or file patch was needed.
- Converter caveat: GitHub issue #33728 reports that conversion of a Qwen4 DFlash/DFlash2 draft fails under some master converters at `Qwen4ExpTextModel.set_vocab` (open at 2026-12-04 17:56). It does not prevent use of an already-converted compatible GGUF. We did not modify/convert weights.
- Alongside vs instead MTP: b12987 docs say a draft-model implementation can be mixed with a draftless implementation, but do not document combining MTP with a second neural draft model. The runtime smoke replaced MTP by using `draft-dflash2` and successfully initialized DFlash2; the target's blk.40 MTP tensors were listed as unused. This proposal is replacement, not MTP+DFlash2 stacking.
- Downloaded `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/dflash2-Qwen4-35B-A3B-Q8_0.gguf` through `lab.py kind:cmd` to `C:\llm\builds\copilot-dflash2\`.
  - size: 431,124,512 bytes
  - SHA-256: `1E439E77BC50BABC765E0797434F5B30856005E05D64AD2CE21759BC5409704A`
- DFlash2 smoke server config: target b12987, `-m` Qwen4 UD-IQ4_XS, `-md` DFlash2 Q8, `--spec-type draft-dflash2`, `--spec-draft-n-max 3`, `-ngld 99`, `-t 6`, `-np 1`, 128K context, ncmoe32, `-lm dio`, `-lzm on`, `-ot per_layer_token_embd=CPU`.
- Smoke result:
  - startup: 33.1 s
  - c1: 21.65 tok/s (r1 only)
  - prefill 4096: 535.9 tok/s
  - prefill 16384: 306.3 tok/s
  - acceptance: 322/567 = 56.79%, mean speculative length 2.70
  - VRAM peak: 10.75 GB dedicated / 13.85 GB shared
  - server log initialized `common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dflash2'`, block_size 8, n_extract 5, and `DFlash target features via device buffer`.
- Added `configs/proposed/copilot-dflash2-n3.json`. It changes only the speculation mechanism from MTP d1 to DFlash2 n3 and adds `-md`/`-ngld`; it retains base 128K, ncmoe32, load mode, KV type, batch settings, and sampling. It is lossless under target-verification semantics but has not yet passed greedy-output equivalence or formal 6-rep control/candidate/control.

## 2026-12-05 05:30 — Round 3 DFlash2 step-cost sweep

- Source: b12987 `common/speculative.cpp` tracks DFlash draft time in `t_draft_us`, target/accumulation time in `t_accept_us`, and refresh time in `t_begin_us`. `common_speculative_print_stats` prints `dur(b,g,a)` with those cumulative values. The server log has to be run at trace verbosity (`-lv 4`) to expose the per-implementation trace line; no direct separate GPU-ms and CPU-ms split is guaranteed, because `t_draft_us` covers the draft call and `t_accept_us` covers target accumulation only.
- Placement: the n=3 smoke used `-md` and `-ngld 99`, so the 431 MB Q8 draft ran on Vulkan GPU0. The log reports `DFlash target features via device buffer`, not host copies. `-ngld 0` or `-devd` can move/avoid GPU offload, but no CPU-draft smoke completed. At n=3 the server peak was 10.75 GB dedicated / 13.85 GB shared; MTP baseline was 10.23–10.52 GB dedicated in recent/early controls.
- n=2/n=3/n=4 server configs were created under `C:\llm\builds\copilot-dflash2\smoke-server-n*.json` with the same target, ncmoe32, 128K context, q4_0 KV, -b/-ub 2048, seed 42 thinking-off settings and `-lv 4`.
- The n=2/n=4 trace sweep was blocked by a long-lived lab owner `ab:copilot-ccx-local` (owner remained live from 04:29:48 through repeated checks). The waiter was stopped rather than bypassing the lock or killing the orchestrator's llama process.
- Known local n=3 result: c1 21.65 (r1), mean len 2.70, acceptance 56.79%, 512-decode eval 23.5972 s / 512 = 46.18 ms per emitted token in that run. MTP c1 21.51 in a later control, per-emitted wall cannot be compared directly until the formal same-prompt A/B returns; in the initial smoke n=3 was 0.14 tok/s above MTP's later control and showed no strong cost advantage.
- b12987 DFlash2 docs allow `--spec-draft-p-min`; the local/source behavior is a greedy confidence threshold at or below 0.0 default. The public Qwen4 DFlash2 card explicitly says never set p-min above zero because it discards free bonus tokens. No p-min proposal is added.
- Proposals:
  - `configs/proposed/copilot-dflash2-n2.json`: ranked conservatively first; only n-max changes from n=3 to n=2. Predicted lower draft/verify cost and host expert union. External Qwen4 card describes n=2 as the strict-workload/high-coverage option.
  - `configs/proposed/copilot-dflash2-n4.json`: exploratory second; wider block may raise acceptance but also verify union and draft cost. External card describes n=4 as peak-average on a 256-expert model, not yet measured on this DDR4/RX6700XT.
  - No p-min variant: p-min=0 is the evidence-backed setting for DFlash2.

## 2026-12-05 07:29 — Round 6 TDR/long-context diagnosis

- Read-only TDR check: `HKLM\System\CurrentControlSet\Control\GraphicsDrivers` has no TdrDelay/TdrDdiDelay/TdrLevel/TdrLimitCount/TdrLimitTime values in this machine. No registry change was made.
- System/Application event searches around the gate run did not find a matching AMD Display/amdkmdag/LiveKernelEvent/TDR record. The gate server log is the direct evidence: at ~82K prompt tokens it recorded `ggml_vulkan: device fault on Vulkan0: No fault detected`, `device lost on Vulkan0`, and `ErrorDeviceLost`.
- The server log did not show a Windows timeout/TDR event; it showed a Vulkan queue submit/device loss while processing a 120K-class prompt. Registry TdrDelay would be the wrong first fix until this is reproduced with smaller submissions or a timeout-free / device-loss-only distinction.
- Active Vulkan knobs found in `C:\llm\llama\ggml-vulkan.dll`: `GGML_VK_MAX_NODES_PER_SUBMIT` and `GGML_VK_SERIALIZE_SUBMISSIONS`. Source patch logic showed max-nodes-per-submit changes graph submission chunking. These are cheaper than a registry change and can be tested through `env` in lab configs.
- Long-prompt 64K explanation: prefill fell from ~280 tok/s at 16K to 81.57 at 63,950 prompt tokens in the gate. This is consistent with QSA attention cost growth plus hybrid recurrent/QSA graph size and MTP draft catch-up, but the gate reached only 10.94 GB dedicated / 14.95 GB shared and no VRAM-spill sample found a hard OOM; the result is likely not solely VRAM spill.
- Added `configs/proposed/copilot-ub1024.json` and `configs/proposed/copilot-ub512.json`. Both derive from `configs/best-r1.json`; the only args change is `-b/-ub` from 2048 to 1024 or 512, preserving MTP d1, ncmoe32, 128K, q4_0 KV and `KMP_BLOCKTIME=1`.
  - ub1024: smaller attention/prefill submissions; expected lower 64K/120K submit risk, with a likely prefill tradeoff.
  - ub512: strongest submit splitting; expected largest stability benefit, but also the lowest chance of faster 16K/64K throughput.
- The actual ub1024/ub512 gate smoke did not run: the GPU lock remained owned by Codex's active abliterated ub512/extend smoke sequence. No candidate is marked passed or failed, and no 120K/64K/16K numbers are claimed for it.

## 2026-12-05 07:37 — Round 7 long-prefill diagnosis

- Exact b12987 source findings:
  - `src/models/qwen4exp.cpp` builds 30 GDN/linear-attention layers plus 10 QSA/QSA-indexer layers; prefill creates the full 40-layer graph, then MTP block 40 is a separate catch-up graph.
  - QSA attention/indexer work scales with context and KV rows; it is not just a fixed linear-attention cost. 64K prefill therefore accumulates growing K/V/indexer traffic and attention work.
  - GDN recurrent layers use ubatch-sized chunk processing for prefill; `GGML_VK_DISABLE_GDN_CHUNKED` exists in the active Vulkan binary and is a binary-specific test knob, while source chunking is primarily the recurrent-state path rather than the host MoE transfer.
  - MTP prefill has a separate block-40 catch-up graph in `graph_mtp`, so there is a small but real extra graph and output/hidden-state pass. Removing speculation via `--spec-type none` removes that block, but exact-output equivalence still needs a gate.
  - CPU-resident routed experts are touched by `MUL_MAT_ID` per ubatch. ubatch 2048 moves more rows and can touch more expert traffic per graph, while ub512 creates more graph boundaries and shorter submissions.
- Queue jobs:
  - `queue/07-copilot-smoke-long-prefill.json`: llama-bench p512/16384/32768/65536, n0, best-r1 flags.
  - `queue/07-copilot-smoke-no-mtp-long.json`: server prefill gate at 4K/16K/64K with `--spec-type none`.
  - `queue/07-copilot-gate-q8kv.json`: 64K/120K gate, q8 K/V instead of q4.
  - `queue/07-copilot-gate-submit25.json`: 64K/120K gate, `GGML_VK_MAX_NODES_PER_SUBMIT=25`.
  - `queue/07-copilot-gate-ub512.json`: 64K/120K gate, -b/-ub 512.
- Added proposals:
  - `configs/proposed/copilot-prefill-nomtp.json`: exact one-change draft-MTP -> none. Derived from best-r1. Predicted modest prefill gain, known prior 16% decode loss. Preflight only.
  - `configs/proposed/copilot-prefill-q8kv.json`: exact one-change target q4 K/V -> q8 K/V. Uses q8 KV in both attention cache and MTP cache. Long-context cache bytes rise; q8 kernel cost/dequant cost may hurt throughput even though dequantization is lower bit pressure.
  - `configs/proposed/copilot-prefill-ub512.json`: exact one-change -b/-ub 2048 -> 512. This splits GDN/QSA/MoE graph work; likely lower VRAM scratch and submit size, but more graph boundaries.
  - `configs/proposed/copilot-prefill-submit25.json`: exact one-change env add `GGML_VK_MAX_NODES_PER_SUBMIT=25` to best-r1. Source/binary indicate submit chunking; predicted lower one-submit GPU timeout risk and possible submission overhead.
- Evidence pending: the active GPU lock remains with Codex's abliterated ub512-extend smoke. The queue runner will execute these jobs in order after the lock releases; no fake 64K/120K numbers or pass/fail verdicts are claimed.

## 2026-12-05 10:12 — Round 8 ub512 expert VRAM/VRAM decode split

- Existing ub512 result is already gate-qualified: stable at 120K, 6/6 greedy identical, and dedicated VRAM 8.75 GB versus 10.9 GB for the existing 2048 base.
- Theory.md adds ~416 MiB of full-routed target layer VRAM per layer moved from CPU to GPU. It also removes CPU expert stage traffic and its per-token RAM reads; Codex models +2.28% decode for ncmoe31 in VRAM-headroom conditions.
- Added queue smoke configs in `configs/smoke/` for ncmoe30, 29, and 28, all derived one change from `configs/proposed/copilot-prefill-ub512.json`:
  - ncmoe30: first two GPU expert layers beyond ub512's known safe floor
  - ncmoe29: expected dedicated VRAM ~9.59 GB, below ~11.3 GB ceiling
  - ncmoe28: expected dedicated VRAM ~10.01 GB, still below ~11.3 GB ceiling before runtime margin
- Queue payloads: `queue/08-copilot-ncmoe30-smoke.json`, `08-copilot-ncmoe29-smoke.json`, `08-copilot-ncmoe28-smoke.json`.
- No proposal or gate file was created yet because no ncmoe30/29/28 smoke entries exist in the ledger and no A/B accepted a result. The current active smoke is `configs/smoke/copilot-long-prefill.json`, so Antigravity-prefill work is not overlapped.
- Lowest ncmoe will be chosen only from measured 128K startup plus dedicated VRAM and 3-rep c1/prefill4K. Expected first gate candidate is ncmoe28 or 29 if they stay under 11.3 GB and pass 120K; a 120K gate will follow, but only after the measured smoke winner is known.

## 2026-12-05 14:43 — Round 9 UB and CPU-MoE sweep

- Read `AGENTS.md`, shared guidelines, `inference-optimisation/SKILL.md`, `references/levers.md`, `references/gotchas.md`, `PLAN.md`, and the ledger/best config. No rejected experiment is repeated without a new reason; this round tests sparse-FA buffer sizing and then CPU-expert offload on the new best.
- Confirmed baseline `configs/best-r2.json`: stock b12987 plus Antigravity sparse-FA `C:/llm/llama-sparsefa/ggml-vulkan.dll`, `KMP_BLOCKTIME=1`, c1 22.66 tok/s, 4K/16K/64K prefill 496.1/648.8/683.7 tok/s, 10.63 GB dedicated VRAM, and a passed 120K gate.
- Created exact one-change UB proposals derived from `best-r2`:
  - `configs/proposed/copilot-r2-ub1024.json`: `-b 2048`, `-ub 1024`.
  - `configs/proposed/copilot-r2-ub512.json`: `-b 2048`, `-ub 512`.
  Both use 3 reps, prefill lengths 4096/16384, the sparse-FA executable, and `KMP_BLOCKTIME=1`; thinking-off smoke behavior remains the lab harness default.
- Queued `queue/07-copilot-r2-ub1024.json` and `queue/08-copilot-r2-ub512.json` behind the active GPU lock rather than starting a direct llama process. No GPU load or kill was performed in this worker.

- 15:37 — `copilot-r2-ub1024` completed three-rep server smoke on sparse-FA: c1 22.96 tok/s, 4K/16K prefill 305.2/486.6 tok/s, startup 20.8 s, dedicated/shared VRAM 9.17/14.64 GB. Relative to `best-r2`, 16K prefill was 486.6 vs 648.8 tok/s, a 25.0% regression; 4K was 305.2 vs 496.1, a 38.5% regression. C1 increased 1.3%, from 22.66 to 22.96.
- 15:39 — `copilot-r2-ub512` completed three-rep server smoke: c1 22.90 tok/s, 4K/16K prefill 352.7/413.2 tok/s, startup 20.8 s, dedicated/shared VRAM 8.61/14.54 GB. Relative to `best-r2`, 16K prefill was 413.2 vs 648.8, a 36.3% regression; 4K was 352.7 vs 496.1, a 28.9% regression. C1 increased 1.1%, from 22.66 to 22.90.
- Neither UB setting met the requested 16K threshold of staying within ~10% of 648.8. UB1024 is selected as the step-2 fallback because it retained 486.6/648.8 = 75.0% of 16K prefill and reached the higher c1 22.96; UB512 has lower memory and 352.7/413.2 prefill but worse 16K.

- 16:04 — `copilot-r2-ncmoe31`, fallback UB1024: c1 22.35 tok/s, 4K/16K prefill 449.7/550.2 tok/s, startup 20.7 s, dedicated/shared VRAM 9.58/14.23 GB. c1 was 1.4% below `best-r2` 22.66.
- 16:06 — `copilot-r2-ncmoe30`, fallback UB1024: c1 23.83 tok/s, 4K/16K prefill 452.8/558.9 tok/s, startup 22.8 s, dedicated/shared VRAM 9.98/13.83 GB. c1 was 5.2% above `best-r2`; prefill remained below the requested UB-quality baseline but VRAM stayed under 11.3 GB.
- 16:13 — `copilot-r2-ncmoe29`, fallback UB1024: c1 23.81 tok/s, 4K/16K prefill 460.6/566.1 tok/s, startup 20.8 s, dedicated/shared VRAM 10.39/13.42 GB. c1 was 5.1% above `best-r2`, and the config started successfully at 128K while staying under ~11.3 GB.
- Smoke winner among CPU-MoE choices: ncmoe30 by 0.02 c1 tok/s over ncmoe29, but ncmoe29 is the lowest tested setting and has slightly better 16K prefill. ncmoe31 was below baseline and is rejected. Because the 128K UB1024 fallback is outside the original UB prefill threshold, the gains are not a formal promotion until the 120K gate passes.
- Queued a 120K gate for `configs/proposed/copilot-r2-ncmoe29.json` as the lowest 128K-starting candidate under the VRAM ceiling. Queue payload is `queue/07-copilot-r2-ncmoe29-gate.json` with `{"argv":["python","-u","gate.py","configs/proposed/copilot-r2-ncmoe29.json"]}`.

- 16:27 — 120K gate passed for `configs/proposed/copilot-r2-ncmoe29.json`: `ok=true`, startup 20.9 s, 6/6 greedy prompts completed, 64K/120K long-context needles 3/3 each, 64K prefill 611.85 tok/s / decode 23.63 tok/s, 120K prefill 597.68 tok/s / decode 23.77 tok/s, peak dedicated/shared VRAM 10.81/13.84 GB. The gate proves 128K-context stability and 120K retrieval for this fallback UB1024/ncmoe29 combination.

## 2026-12-05 16:36 — Round 10 divergence isolation and prefill recovery

- Starting from `configs/best-r2.json`, the combined fallback `-ub 1024 --n-cpu-moe 29` was known to pass 120K retrieval but had 0/6 greedy equivalence versus `qwen4-base-server`: prompts 1, 2, 3, 5 and 6 diverged after hundreds to thousands of characters, while prompt 4 matched.
- Queuing two separate one-change 120K-capable gate diagnostics: UB1024 only, and ncmoe29/UB2048 only. This identifies whether microbatch sizing or routed-expert placement changed the deterministic greedy path.

- 16:54 — UB1024-only gate completed at 16:54/16:56 with greedy 6/6 identical to `qwen4-base-server`. Both 64K and 120K needles passed 3/3. UB1024 peak dedicated VRAM was 9.59 GB. Therefore UB1024 alone did not cause the combined candidate divergence.
- The exact ncmoe29-only/UB2048 gate was queued, but the lab was paused at 00:01:46 before it executed. Supporting evidence from independent ncmoe29/UB2048 gates is that ncmoe29 changes greedy output versus baseline (1/6 identical in the 17:07-style gate); ncmoe28, ncmoe27 and ncmoe26 continued to show route-sensitive divergence. This supports `--n-cpu-moe 29` as the divergence cause, but the exact requested 29-only gate remains unexecuted, so label it "strongly supported, not isolated by this exact gate".
- The combined ncmoe29+UB1024 outputs remain coherent and correct for the benchmark domains. Prompt 1 remained a valid LRU implementation, prompt 2 a coherent TCP explanation, prompt 3 a coherent lighthouse story, prompt 5 a usable bash backup script, and prompt 6 an accurate stock-crash summary. They are not byte-identical/lossless.
- Formal control/candidate/control for ncmoe29+UB1024: candidate 22.47 c1 versus best-r2 controls 22.64 and 22.80. This rejected formal promotion and there was no 2% candidate win.
- Restored Round 10 deliverables: `configs/proposed/copilot-r3-diagnostic-ncmoe29.json`, `configs/proposed/copilot-r3-ub1536-ncmoe32.json`, `configs/proposed/copilot-r3-ncmoe30-ub1536.json`, and `configs/proposed/copilot-r3-ncmoe29-ub1536.json`. The 1536 ncmoe30/ncmoe29 queue jobs are present and waiting behind the paused runner. No 1536 16K prefill or c1 result is claimed until the lab resumes.

## 2026-12-06 00:19 — Round 11 pause

- The coordinator paused all GPU/CPU-heavy work and instructed no builds, lab.py runs, or queue files. The GPU lock remains paused and no llama-server or llama-bench job owned by this worker is running.
- Stopped at Round 10. UB1024-only was confirmed 6/6 greedy-identical to the baseline and passed 64K/120K needles. CPU-expert placement (ncmoe29) is the identified route-drift source; the exact isolated ncmoe29-only gate was not completed before the pause.
- New target on resumption: DFlash2 n2/n3/n4 rebased onto `configs/best-r3.json` (`n-cpu-moe 28`, UB2048, q4_0 target/draft KV, draft-ubatch 256). No configs or queue entries were created during this pause. Existing old DFlash2 proposal/queue files were not found in this checkout.

## 2026-12-06 03:39 +01:00 — Round 12 resume: DFlash2 and Branch Q baseline

- Read the current `AGENTS.md`, the `PLAN.md` state and TWO BRANCHES section, `python lab.py show`, and the earlier DFlash2 findings in this log. Current best is `configs/best-r4.json` on `C:/llm/llama-hwpipe`; the already-downloaded Q8_0 DFlash2 drafter is `C:/llm/builds/copilot-dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf` (SHA256 `1E439E77BC50BABC765E0797434F5B30856005E05D64AD2CE21759BC5409704A`).
- Created `configs/smoke/copilot-r12-best-r4-control.json` plus `copilot-r12-dflash2-n2/n3/n4.json`. Each candidate keeps best-r4 `--n-cpu-moe 28`, hwpipe, target and draft q4_0 KV, draft ubatch 256, 128K context, and all other launch settings; it replaces native MTP with `draft-dflash2`, sets the tested draft depth, and supplies the existing drafter path / `-ngld 99`. The panel uses three reps and 4K/16K prefill on the first three fixed mixed vendor prompts.
- The GPU was already occupied by another queued llama-server when this work resumed, so no direct model process was started. `queue/07-copilot-r12-dflash2-smokes.json` invokes `tasks/copilot-r12-dflash2-batch.py`; after the control and three candidates finish through `lab.py run`, the script queues `gate.py` only for a valid candidate whose c1 is at least 3% above the same-batch control. No Round 12 GPU measurement or 128K VRAM result is available yet; if ncmoe28 does not fit, test a 29/30 fallback before drawing a conclusion.
- Added `quality_eval.py` and the fixed offline `evals/branch-q-v1.jsonl` set (20 original coding items with structured unit cases and 20 original exact-integer math items). Per-item sources cite HumanEval/LiveCodeBench and MAA AIME format references; the questions themselves are original and not copied from those benchmarks. Code answers are checked in an isolated `python -I -S` subprocess with import/name restrictions and a 5-second timeout.
- The evaluator takes the config through `lab.Lock`, starts its own server, forces thinking on / temperature 0 / seed 42 / max 8192 tokens, reports per-item prompt/completion tokens and wall time plus accuracy (overall and by category), and appends the run record to `quality.jsonl`. It was syntax-checked; streaming request options were verified with a local mock server; valid/fenced code, disallowed imports, and timeout cases were exercised; all 20 integer answer keys were independently recomputed. The baseline invocation is queued as `queue/07-copilot-r12-quality-baseline.json` and has not run yet.
- Shared-worktree changes by other agents appeared during this task, including Antigravity config/queue changes and Codex queue work; they were left untouched.

## 2026-12-06 06:46 +01:00 — Round 13 Branch Q hardening

- The r12 DFlash2 smoke result is rejected for decode: n=2, n=3, and n=4 measured c1 21.05, 18.75, and 17.67 tok/s, below MTP's 23.4 tok/s control-level speed. VRAM was 11.01 GB dedicated for all three. Prefill improved on the mixed smoke: n=2/n=3/n=4 all measured 599-604 tok/s at 4K and 800-803 at 16K, versus best-r4 512/667; this is consistent with replacing the MTP prefill/catch-up work. DFlash2 therefore is not a decode winner, while retaining a possible prefill tradeoff to be labelled explicitly rather than promoted.
- Audited v1 `quality.jsonl`: best-r4 and the first loop modes all scored code-13/16 at incorrectness. Two separate issues were found:
  - `code-13` had a wrong reference expectation: for `[[0,1],[0,0]]`, `(0,0)->(1,0)->(1,1)` is a valid 2-step shortest path, so the old expected `-1` was faulty. It is corrected to `2`.
  - `code-16` was not a faulty mathematical prompt: its old Unicode palindrome task was valid, but the response/checker path consistently rejected the generated module-level code shape in these runs. It is replaced by `count_primes(n)` with four deterministic tests, avoiding a checker-format artifact.
- Added `evals/branch-q-v2.jsonl`: 30 competition-math items and 20 hard coding items, plus a JSONL header noting that 2024/2025 AIME text may be contaminated and that comparisons are relative. The math set covers 2024 AIME I/II and 2025 AIME I/II with per-item AoPS source URLs and exact three-digit-integer answers. The coding set is original LiveCodeBench/Codeforces-D-style material with hidden unit-test cases and brute-force-cross-check labels.
- Updated `quality_eval.py` to accept `--dataset`, `--limit`, and `--resume [QUALITY_JSONL]`; resume loads the latest matching config/dataset record and only processes unfinished items, while limit bounds one run. Dataset header lines are skipped and `dataset_version` is derived from the filename. Thinking ON, temperature 0, seed 42, and request max-token controls remain explicit.
- Queued `queue/07-copilot-r13-quality-v2-best-r5.json` to run 50 items on `configs/best-r5.json` at 16384 tokens per item. No v2 GPU baseline run exists yet; the file is waiting on the serial lab runner.

- Validation completed before queueing: `quality_eval.py` compiles, `--help` exposes `--dataset`, `--limit`, and `--resume`, the v2 JSONL parses with 20 code/30 math/one header and 50 unique item IDs, all 50 item records have sources, and 30 AIME answers are within 000-999. Selected v2 coding test expectations were also checked against independent brute-force implementations for exact-distinct, prefix remainder, minimum window, shortest grid paths, grid cost, trapping rain, coin combinations, Josephus, and all-one rectangles; no mismatch remained after correcting the dataset expectations.

## 2026-12-06 06:58 +01:00 — Round 14 abliterated combined-build retune

- Read `AGENTS.md`, the shared guidelines, `PLAN.md`, the ledger, `configs/abl-best-r3.json`, and `configs/proposed/orch-abl-combined.json`. The combined-build candidate changes only the executable from sparse-FA to `C:/llm/llama-combined/llama-server.exe`; the control state remains 128K, cache RAM 0, ncmoe29, ub768, draft q4_0 KV, and draft ubatch64.
- Existing evidence: abl-r3 sparse-FA measured c1 23.28, 4K/16K prefill 403/472, while the combined-build control run on the current sparse checkout measured c1 21.14 and 4K/16K 367.7/435.5, 11.14/14.78 GB dedicated/shared, before formal combined-build re-tuning.
- Created the control and four one-change smoke configs derived from `orch-abl-combined`: ub1024, ub1536, ub2048, and ncmoe28. Each run uses three reps, 128K context, and 4K/16K prefill.
- Added `configs/proposed/copilot-r14-abl-ub1024.json`, `copilot-r14-abl-ub1536.json`, `copilot-r14-abl-ub2048.json`, and `copilot-r14-abl-ncmoe28.json`.
- Added `tasks/copilot-r14-abl-batch.py` and queued `queue/07-copilot-r14-abl-smokes.json`. After all smokes finish through `lab.py run`, the script selects the highest c1 run with dedicated VRAM <11.3 GB and shared VRAM <15.5 GB, writes a `copilot-r14-abl-*` proposed config, queues a 120K gate, and writes `C:/llm/run-qwen4-abliterated.ps1` only with a DRAFT header.
- GPU smoke results are pending. The 120K gate, winning config, and final launcher values have not been produced or approved yet.

## 2026-12-06 07:20 +01:00 — Round 14 prefill-qualified winner

- The formal combined-build A/B was control/candidate/control c1 23.70 / 25.81 / 23.59 tok/s (+9.2%). Candidate prefill was only 269 tok/s at 4K and 347 tok/s at 16K versus the baseline 400/468, with 11.28 GB dedicated and 14.79 GB shared VRAM; these reported values are also present in the recent ledger rows.
- Tightened the queued smoke-batch selector: a winning arm must attain c1 plus 4K prefill >=400 and 16K prefill >=468, as well as dedicated VRAM <11.3 GB and shared <15.5 GB. The earlier c1-only rule would have promoted the prefill-regressed combined control.
- Added `configs/smoke/copilot-r14-abl-hoist0.json` and the matching proposed config; the batch runs this ub768/ncmoe29 arm only if none of ub1024/1536/2048 reaches both prefill floors. It changes only `GGML_SCHED_HW_DOUBLE_HOIST=0` from the combined-build control.
- The original smoke batch remains queued as `queue/07-copilot-r14-abl-smokes.json`; no Round 14 candidate smokes, conditional hoist-off smoke, qualifying winner, or gate result had completed at the time of this update.

## 2026-12-06 09:12:11 — Round 14 abliterated combined-build smoke batch
- `copilot-r14-abl-control`: c1=26.23, prefill4k=370.9, prefill16k=363.7, VRAM ded/shared=11.23/14.76 GB, ok=True.
- `copilot-r14-abl-ub1024`: c1=26.58, prefill4k=422.0, prefill16k=429.5, VRAM ded/shared=11.25/14.92 GB, ok=True.
- `copilot-r14-abl-ub1536`: c1=26.55, prefill4k=411.4, prefill16k=450.4, VRAM ded/shared=11.28/15.36 GB, ok=True.
- `copilot-r14-abl-ub2048`: c1=26.56, prefill4k=None, prefill16k=None, VRAM ded/shared=11.23/15.65 GB, ok=True.
- `copilot-r14-abl-ncmoe28`: c1=21.02, prefill4k=91.2, prefill16k=99.3, VRAM ded/shared=11.1/14.9 GB, ok=True.
- `copilot-r14-abl-hoist0`: c1=26.57, prefill4k=382.5, prefill16k=404.8, VRAM ded/shared=11.21/14.76 GB, ok=True.
- No smoke met both prefill floors (4K >= 400 and 16K >= 468) and the dedicated <11.3 GB / shared <15.5 GB limits; no gate or launcher was generated.

## 2026-12-06 13:31 +01:00 — Soft pause

- Read the later ledger and gate entries without starting a lab run. The conditional `hoist0` smoke ran and did not recover 4K prefill; no original smoke met both prefill floors.
- Subsequent qualification records show 64K and 120K needles found (3/3) for ub1536 and ub1024, but their gate memory readings were respectively 11.28/15.57 GB and 11.30/15.12 GB dedicated/shared. The later ub1536 proposal run reached c1 26.36 and 4K/16K prefill 480.7/562.1, but dedicated VRAM reported 11.30 GB, so the strict <11.3 GB requirement is not established.
- The launcher is present with the later ub1536 profile; it and other agents' queue state were left untouched. No new jobs were queued or started; remaining queued work is `08-orch-quality-v2-loop-t3-corevram.json`. Stop here until the coordinator resumes work.
