# RX 6700 XT inference hill-climb: experiment log

Orchestrator: Claude (Opus 5.5). Method: `inference-optimisation` skill (sybil-solutions, commit `fda968e`),
installed in `~/.claude/skills`, `~/.codex/skills`, `~/.agents/skills`.
Workers: Codex, Antigravity, Copilot (Orca workers). Each writes `logs/agents/<agent>.md`.

## STATE (update every round; read this first on resume)
- Resumed 2026-12-06 03:30. Closed other desktop apps, Task Manager and Settings. Runner restarted.
- Round: 6. Best config: `configs/best-r5.json` (combined build `C:/llm/llama-combined`) = c1 ~26.4, prefill 547/710, 11.07 GB, no spill. Previous: `configs/best-r4.json` (best-r3 args on hwpipe build `C:\llm\llama-hwpipe`) = c1 ~23.9, prefill 555/724. Previous: `configs/best-r3.json` (best-r2 + draft KV q4_0 + draft ubatch 256 + ncmoe28) = c1 23.34, prefill 508/662. Previous: `configs/best-r2.json` = best-r1 args + KMP_BLOCKTIME=1 on stock b12987 with Antigravity's
  sparse-FA `ggml-vulkan.dll` (installed as `C:\llm\llama-sparsefa\`). c1 22.66, prefill 4K 496 / 16K 649 / 64K 684, 120K OK.
  Baseline: c1 21.4, prefill 495/280/~82, 120K failed (device lost). User launcher `C:\llm
un-qwen4.ps1` now uses best-r2 (backup .bak-20261205).
- Running: detached `lab.py runner` (pid in runs/runner.pid) over `queue/`; wake-up via tasks/wait-verdict.sh.
- Workers (Orca Run `run_<id>`): codex `ctx_<id>` (r5 decode on hybrid), antigravity `ctx_<id>` (r4 ub4096/abliterated on hybrid),
  copilot `ctx_<id>` (needs a hybrid-era task).
- Queue rebased onto best-r2; ub512/long-prefill-profile items retired to queue/done/obsolete-*.
- Pending: reboot to clear zombie PID 33916 (user, no rush).

## TWO BRANCHES (user decision 2026-12-06)
- **Branch S (speed):** the hill-climb so far. Configs `best-rN`. Rule: lossless or labelled; greedy/gate checks.
- **Branch Q (quality):** better answers within the same hardware. First item: Looped Transformer (backlog item 4). Later: other quality levers (e.g. a better quant of the same size, reasoning budget, sampler settings).
  - Needs a quality eval harness first (Codex): a fixed, small, offline set of coding problems with tests (LiveCodeBench-style, auto-checked) plus math with exact answers (AIME-style). About 30-60 items, run at temperature 0 / fixed seed through lab.py. Report accuracy, tokens used, and wall time.
  - Joint metric for comparing the branches: **accuracy and median time-to-correct-answer** (tokens/answer / tok/s + prefill). A slower mode that answers right sooner, or answers more problems right, wins for hard tasks.
  - Every Branch S winner also runs the quality eval once (no regression allowed beyond noise), so speed never silently costs quality.
  - Deliverable for the user: two launcher profiles, `run-qwen4.ps1` (fast) and `run-qwen4-quality.ps1` (looped/quality), each the best of its branch.

## Targets and constraints
- Primary metric: **c1 decode tok/s** (single user, median of 6, thinking off) on the llama-server.
- Secondary: prefill tok/s at ~4K and ~16K tokens, TTFT, startup.
- Must stay: ≥128K context usable, VRAM dedicated < 12 GB with no growing shared spill, PC responsive.
- Quality: lossless changes preferred. Lossy ones (a different quant, smaller KV type) must be labelled as such.
- Accept rule: candidate beats **both** neighbouring controls (ctl, cand, ctl) on the target metric and
  regresses nothing by more than 3%. Surprising wins are repeated.

## Machine
- GPU: RX 6700 XT 12 GB (RDNA2 gfx1031), driver 32.0.21045.29003, Vulkan llama.cpp b12987 (`C:\llm\llama`).
- CPU: the host CPU (6C/12T). RAM: 4×8 GB DDR4 at 2133 MT/s (dual channel, ~34 GB/s theoretical).
- Disk: C: an NVMe SSD (models in `C:\llm`).
- Windows 11, power plan "vendor Balanced plan" (unchanged).

## Prior work (other session, 2026-12-04), not to be re-run without a new reason
- `--load-mode dio`: pp ~260 → ~690 tok/s (llama-bench pp2048), tg 17.5 → 18.4.
- MTP self-speculation depth 1: +35% gen on prose, +38% on code. Needs ~2 GB VRAM → ncmoe 32, 128K.
- Rejected: ROCm lemonade build (7.6 tok/s), IQ4_NL (≈same), MTP depth 2 (slower on prose, crash bug #33673),
  threads ≠ 6, f16 KV (slightly slower), mmap+mlock (froze the PC).
- Speed drifted 18.8 → 7.9 tok/s in that session with other desktop apps running.

## Harness
- `lab.py`: GPU lock (`gpu.lock` dir), server runs via the skill's `bench.py` (`vendor_bench.py`),
  llama-bench runs, `cmd` runs. Every run → `ledger.jsonl` (+ VRAM dedicated/shared peaks). Port 8090.
- Configs: `configs/*.json`, one change per config, derived from the current best.

## Log
(newest at the bottom; times are local)

### 2026-12-05 01:45 — setup
- Installed the skill. Closed other desktop apps (graceful window close).
  Task Manager would not close (elevated). Free RAM 19.5 GB after.
- Abliterated model chosen: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, quant `UD-Q4_K_M` (35.2 GB). It comes
  from the same Unsloth UD pipeline as the baseline. There is no IQ4_XS, so it is ~3 GB larger than the
  baseline's IQ4_XS (32.0 GB); a decode gap is expected from size alone. Alternatives seen: `dmognie/...-OBLITERATED-GGUF`
  (Q4_K_M only), `orcarouter/...-abliterated-GGUF` (custom mixes).

### 2026-12-05 02:00–02:25 — baselines (orchestrator)
**Qwen4 UD-IQ4_XS, `configs/qwen4-base-server.json` (prior session's launcher), A/A ×3** — c1 decode median of 6, thinking off, seed 42:

| run | c1 decode | prefill ~4K | prefill ~16K | startup | VRAM ded / shared | other CPU |
|---|---|---|---|---|---|---|
| 1 (cold disk cache) | 20.31 | 376.8 | 276.9 | 30.0 s | 10.52 / 14.72 GB | 6% |
| 2 | 21.67 | 496.0 | 280.2 | 23.8 s | 10.52 / 14.72 | 4% |
| 3 | 21.38 | 494.3 | 280.3 | 23.8 s | 10.52 / 14.72 | 6% |

- **Baseline = 21.4 tok/s c1 decode (MTP d1, acceptance 0.68, mean len 1.68), prefill 495 / 280 tok/s.**
- Noise floor: runs 2–3 differ by 1.4%. Run 1 is 5% lower, which looks like a cold page cache, so the first run of a session is a warm-up.
  Per-prompt spread inside a run is 18.2–23.5 because MTP acceptance depends on content; the median is stable.
- No MTP (`qwen4-base-nomtp-server`): 18.37 decode (very flat, 18.2–18.5), prefill 547 / 310. MTP = +16% decode, −10% prefill.
- llama-bench aligned with the prior sweep (pp2048/tg128 r3, dio): ncmoe 30 → pp 586.6, tg 17.99; ncmoe 32 → pp 568.9, tg 17.66.
  The prior session reported pp ~689 / tg 18.4 at ncmoe 30. pp is 15% lower today; the cause is unknown (driver state, or
  background load in that session). tg matches.
- "Shared" ≈ 14.7 GB is the CPU-resident experts in GPU-visible host memory, not a VRAM overflow (same as the prior session).

**Abliterated SC117 UD-Q4_K_M**
- llama-bench (same flags): ncmoe 30 → pp 591.7, tg 18.87; ncmoe 32 → pp 582.9, tg 17.87. Same as Qwen4 within noise.
- Server, same args (ncmoe 32 + MTP): **OOM at MTP context creation** (Vulkan ErrorOutOfDeviceMemory). The model has the MTP head.
- Server, no MTP, ncmoe 32: decode 17.76 (vs 18.37 Qwen4), then **OOM during the 4K prefill** (VRAM 9.81 vs 8.36 GB for Qwen4).
  Q4_K_M needs ~1.45 GB more VRAM at the same split → re-baselining at ncmoe 35 (equal VRAM).

### 2026-12-05 ~02:40 — agent quota event
- Antigravity hit its usage limit (resets 2026-12-12 00:56 UTC; Orca resumes it automatically then).
  Its log has Vulkan env-var findings + smoke tests (GGML_VK_DISABLE_ASYNC +2.7% tg32 / +8% pp512, GGML_VK_ALLOW_GRAPHICS_QUEUE +1% / +9%,
  --no-host rejected −66% pp). Copilot took over the rest (dispatch ctx_<id>).
- lab.py: configs accept `"env"` for the llama process.

### 2026-12-05 ~02:45 — abliterated at ncmoe 35 (equal VRAM)
- MTP: **2.56 tok/s** (acceptance 0.72, so MTP itself works), prefill 266 / 243. No MTP: 12.15 tok/s, prefill 40 / 108.
- Cause: RAM, not VRAM. The Q4_K_M experts are ~17% larger, so 35 CPU layers + MTP exceed 32 GB RAM. The pagefile was used
  (peak 1.47 GB) and memory compression was active. A worker's llama-bench alone holds 19 GB private for Qwen4.
- The abliterated Q4_K_M has no setting that matches the baseline: ncmoe 32 OOMs VRAM, 35 thrashes RAM. Trying 34 and 33.
- lab.py now records `ram_free_min_gb` and flags `LOW_RAM` below 1 GB.

### 2026-12-05 03:35 — abliterated at ncmoe 34 / 33
- ncmoe 34 + MTP: 2.66 tok/s (acceptance 0.69), RAM free min 1.9 GB, then VRAM OOM in the 4K prefill. ncmoe 33 + MTP: VRAM OOM at load.
- Every abliterated log has `ggml_vulkan: Failed to allocate pinned memory`: the larger CPU expert buffer misses pinned (Vulkan_Host) memory.
  Suspected cause of the collapse; root cause handed to codex (tasks/r1b-codex.md).
- **Abliterated baseline as of now:** llama-bench pp2048 591.7 / tg128 18.87 (ncmoe 30) = Qwen4 within noise; server no MTP ncmoe 32 decode
  17.76 tok/s (Qwen4: 18.37), but it is not usable at 128K (prefill OOM). No working MTP config yet.

### 2026-12-05 ~04:00 — codex quota
- Codex hit its session limit; it resets at 06:56 local (05:56 UTC) and Orca resumes it automatically.
  Its pending items: host expert path profiling (round 1) and the abliterated collapse (tasks/r1b-codex.md).
- lab.py: the orchestrator A/B queue now yields to registered waiting worker jobs (gpu.waiters/), which fixes the lock starvation codex reported.
- Codex's host profiling (logs/agents/codex.md, 04:10): of 5.18 s request time, 2.03 s were CPU expert graphs, 0.80 s Vulkan dispatch,
  and 1.35 s spent in 9,804 Vulkan synchronize callbacks. CPU and GPU strictly alternate (no overlap). The CPU expert graphs alone run
  at ~25 GB/s, close to RAM bandwidth, so the earlier "8–11 GB/s" whole-path figure was overhead, not slow kernels. The process used
  29.7 CPU-s in 5.2 s: OpenMP workers spin (KMP_BLOCKTIME default 200 ms) and steal cycles. KMP_BLOCKTIME=1 ms smoke: 18.34 → 19.46 tok/s
  (+6.1%), same output hash; 0 ms: −8.8%. Queued as an env-var A/B (`orch-kmp-blocktime1`).
- Copilot (DFlash2): a 431 MB Q8 DFlash2 draft for Qwen4 works in b12987 as an MTP replacement (`copilot-dflash2-n3`). Smoke: c1 21.65,
  prefill 536 / 306, mean speculative length 2.70 (MTP 1.68), VRAM 10.75 GB. Same decode as MTP despite far higher acceptance, so
  per-step cost is the limiter. Formal A/B queued; copilot round 3 = draft-length sweep and draft/verify cost split.

### 2026-12-05 03:36–04:30 — round 1 verdicts (ctl / cand / ctl, c1 decode unless noted)
| candidate | ctl A | cand | ctl B | Δ | verdict |
|---|---|---|---|---|---|
| codex-ncmoe31 (one more expert layer on GPU) | 21.12 | 21.12 | 21.49 | −0.9% | REJECT |
| copilot-mtp-ngram-mod (MTP + ngram-mod) | 21.30 | 21.53 | 21.51 | +0.6% | NOISE (the harness said ACCEPT; the rule is now ≥2%) |
| orch-mask-1perCore (--cpu-mask 0x555 --cpu-strict 1) | 19.43 | 19.99 | 21.13 | −1.4% | REJECT |
| copilot-batch-threads12 (-tb 12), metric prefill_16384 | 280.8 | 280.6 | 280.4 | 0.0% | REJECT |

- Control spread within one A/B reached 19.4–21.5 while worker jobs ran in between, so the noise is larger than in the quiet A/A.
  lab.py now requires ≥2% over the mean of the controls (`MIN_GAIN`); smaller wins are `NOISE`.
- codex-layer31-gate-up-vulkan dropped: predicted +1.5%, below the noise, and the bigger version (ncmoe31) showed nothing.
- The round-1 queue hit the 2 h background limit while waiting for the lock; the copilot-ccx-local A/B is still finishing on its own.
- Copilot: DFlash2 n=3 costs 46.2 ms per emitted token (mean length 2.70); it runs on the GPU (-ngld 99); p-min should stay 0.
  The n2/n4 variants went into the orchestrator queue. Copilot round 4: whole-layer CPU split (partial -ngl) to cut the ~64
  CPU↔GPU handoffs per token found in codex's profile.

### 2026-12-05 ~06:00 — queue breakdown and harness fix
- copilot-ccx-local (--cpu-mask 0x3f --cpu-strict 1): the candidate server crawled for 90 min (the first request took ~86 min),
  so it is a clear **REJECT** (strict pinning of 6 threads onto 3 physical cores starves llama.cpp).
- Several orchestrator queues raced for the lock and hit the 2 h shell background limit. At 06:00 a second A/B took the lock while the
  slow server still ran, probably from a misread owner file. All orchestrator A/B processes and that server were stopped (no worker job touched).
- lab.py fixes: atomic owner writes; stale-lock reclaim needs two dead checks 30 s apart; per-run watchdog (`max_run_s`, default
  1200 s) kills the server and flags TIMEOUT; `lab.py runner` = one detached FIFO over `queue/*.json` (pid in runs/runner.pid,
  log runs/runner.out). Queued, in order: kmp-blocktime1, dflash2-n3, disable-async, gfx-queue, ub4096, dflash2-n2, dflash2-n4.

### 2026-12-05 06:17 — ACCEPT: KMP_BLOCKTIME=1
| ctl A | cand | ctl B | Δ |
|---|---|---|---|
| 21.11 | **22.42** | 21.29 | **+5.8%** |
- All 6 per-prompt samples of the candidate beat the matching control samples. Prefill unchanged (496.5 / 280.0).
  The log confirms `KMP_BLOCKTIME=1ms`. Codex's smoke showed byte-identical greedy output.
- **New best `configs/best-r1.json`** (`best-config.json`). All queued candidates were rebased onto it (env KMP_BLOCKTIME=1 added,
  ctl = best-r1). Gate (long-context + greedy equivalence) pending copilot's gate.py.
- Codex round 1 done: per token 21.3 ms CPU graphs, 14.2 ms Vulkan waits, 8.4 ms host submissions, strictly serial.
  Rejected by codex: the ggml-cpu `piledriver` variant (changed greedy output, slower); selective Q4_K requant of the CPU experts
  (projected +1.8%, below noise, 32.6 GB file; dry-run only). Codex round 2 = abliterated collapse (tasks/r2-codex.md).

### 2026-12-05 — qualification gate (copilot, gate.py)
- `gate.py` (greedy reference, 64K/120K needles) → `gates.jsonl`. Greedy reference: runs/gate-qwen4-base-server-greedy.json.
- **The baseline (the prior session's launcher, 128K ctx) fails at 120K**: the Vulkan device was lost after 81,920 prompt tokens.
  64K passes (3/3 needles), but prefill is only 81.6 tok/s at 64K (vs 280 at 16K); decode 20.3.
  So the existing `run-qwen4.ps1` is not stable beyond ~80K despite `-c 131072`. Suspect: Windows TDR (2 s GPU timeout) on long
  attention kernels. Copilot round 6 = diagnose + mitigation (smaller ub, submit splitting); registry TDR changes need the user's OK.
- Copilot round 6/7: no custom TdrDelay set and no TDR event in the Windows log; device loss only in the server log at ~82K.
  Proposals: ub1024/ub512 (shorter submissions), and for the 64K prefill collapse (attributed to QSA attention/indexer growth,
  ubatch-sized GDN/MoE graphs, MTP catch-up): submit25 (GGML_VK_MAX_NODES_PER_SUBMIT=25), q8 KV, ub512, no-MTP. All queued.
- Harness: the runner runs `argv` jobs (gate.py). Agents queue jobs in `queue/07-<agent>-*.json` when the lock is busy.
  The orchestrator queue yields to worker jobs for at most 10 min per item (codex's back-to-back jobs starved it for 50 min).
- Codex (abliterated): the OOM was the device-local MTP compute buffer at -ub 2048, not RAM or pinned memory. With `-ub 512 --n-cpu-moe 31`
  MTP works at 128K: smoke 18.63 tok/s decode, prefill 306 / 189 (4K / 16K). The no-host fallback cuts shared GPU memory to 0.9 GiB.
  Formal 2-run baseline queued (`configs/abl-best-ub512-ncmoe31.json`). Codex round 3: abliterated gate + overlapping the serial CPU/GPU chain.

### 2026-12-05 06:17–07:46 — whole-layer CPU split smokes (3 reps, vs best-r1 at 22.4 decode)
| config | c1 decode | prefill 4K | VRAM ded |
|---|---|---|---|
| copilot-ngl12 (-ot blocks 0–27 CPU) | 8.44 | 449 | 10.60 |
| copilot-ngl16 (-ot blocks 0–23 CPU) | 10.01 | 450 | 10.94 |
| orch-ngl13 (true partial -ngl 13) | 10.75 | 443 | 10.18 |
| copilot-ngl8 | failed to start | | |
- **REJECT (whole idea): decode roughly halves.** Running attention/GDN/shared experts on the 6-core Zen+ costs far more than the
  ~64 handoffs per token it removes. The expert-only split (`--n-cpu-moe`) stays.
- Codex round 3: `codex-backend-sampling` (GPU-side sampling; readback 121 → 2 MB; smoke 20.34 vs 19.60, +3.8%, identical greedy) and
  `codex-vk-submit192` (smoke 20.00, +2%) queued for A/B at the front. Abliterated gate: 64K passes, 120K hits a 506 MiB Vulkan OOM.
  Codex round 4: source-level work on the serial chain (own build of b12987; toolchain installs need my OK).
- Decision (orchestrator): for codex's source builds, use the portable MinGW toolchain under C:\llm\builds\codex-src (~60 MB). No
  system-wide installs; VS Build Tools and the Vulkan SDK were declined. Patches are judged against an unpatched build from the same toolchain.

### 2026-12-05 ~09:00 — gates
| config | greedy vs baseline | 64K needles / prefill / decode | 120K needles / prefill / decode | VRAM ded |
|---|---|---|---|---|
| qwen4-base-server (2nd gate) | identical | 3/3, 81.6, 20.3 | **device lost at ~82K** | 10.94 |
| copilot-prefill-submit25 | 6/6 identical | 3/3, 81.6, 19.2 | fail | 10.58 |
| **copilot-prefill-ub512** (`-b 512 -ub 512` on best-r1) | **6/6 identical** | 3/3, 77.8, **23.3** | **3/3**, 54.4, 22.6 (TTFT 37 min) | **8.75** |
| abl-best-ub512-ncmoe31 | n/a | 3/3 (codex) | 506 MiB Vulkan OOM at 120K setup | |
| copilot-prefill-q8kv | n/a | connection reset (crash) | | |
- ub512 is the first config that is stable at 120K. Its A/B (judged on c1 decode, prefill regressions >3% reported) is moved to the front.
  The ~2 GB of VRAM it frees allows the next candidate: fewer CPU expert layers (ncmoe 29–30) on top of ub512.
- Long-context prefill (54–80 tok/s at 64–120K vs a ~530 tok/s ceiling) is now the largest gap in usability terms.

### 2026-12-05 10:12 — Antigravity back
- User reported Antigravity quota is back. Fresh worker ctx_<id> (task: long-context prefill on Vulkan); the old stalled dispatch ctx_<id> was stopped.

### 2026-12-05 10:38 — REJECT (as a speed change): copilot-prefill-ub512
| | ctl A | cand | ctl B (NOISY, 14% other CPU) |
|---|---|---|---|
| c1 decode | 22.49 | 21.58 | 18.65 |
| prefill 4K / 16K | 482 / 279 | **354 / 236** | 484 / 278 |
- −4% decode vs the clean control and −27% / −15% prefill. Its value is stability (the only config that passes 120K), not speed.
  Decision: best-r1 stays the speed best. ub512 is kept as the **long-context-stable profile** until the ub1024 gate (queued) shows
  whether a middle setting is both stable and faster.
- Noise source found: other desktop apps was running again (it had restarted on its own), so it was closed. AMDInstallManager has been in the tray since 03 Dec; left alone.

### 2026-12-05 ~11:00 — antigravity: long-context prefill root cause
- GGML_VK_PERF_LOGGER at 33K depth: **FLASH_ATTN_EXT = 92% of GPU time** (5,857 of 7,025 ms; 0.48 TFLOP/s). The lightning indexer,
  top-k, GDN and the MTP catch-up (~6% at 64K) are minor.
- Root cause: ggml-vulkan.cpp:9581, 9617–9622 disables `use_sparse` (QSA sparse attention) when N > 8, so prefill runs near-dense FA
  over masked tiles, which is also the single ~2 s dispatch that trips the Windows TDR at ~82K with ub 2048. The shaders already support N > 8.
- Stock options plateau: -ctv f16 MMQ −5.6%, q4_1/f16 0.0%, f16/f16 +0.7%, -fa off −38.9%.
- Proposals queued vs the ub512 profile: antigravity-ub512-disable-async, antigravity-ub512-ub768. Antigravity round 2: the
  ~10-line sparse-FA patch on codex's portable toolchain, with greedy-equivalence and needle checks before speed.
- 11:00: Codex hit its session limit again (resets 11:57 local; Orca resumes it). Its queued build jobs (queue/07-codex-*-retry2) still run in the runner.

### 2026-12-05 12:14 — antigravity: sparse-FA patch (C:\llm\builds\antigravity-src\sparse-fa.patch, 85 lines)
- Enables gqa_ratio = qk_ratio + use_sparse for prefill (N > 8, KV ≥ 4102) in ggml-vulkan.cpp. Built with codex's portable MinGW toolchain.
- vs the unpatched MinGW control (same toolchain, ub512, KMP_BLOCKTIME env): **greedy 6/6 identical; gate 64K 3/3 at 457.9 tok/s
  (was 77.8), 120K 3/3 at 450.9 tok/s (was 54.4; TTFT 36.7 min → 4.4 min)**. Server prefill 4K 354.3 vs 354.6, 16K 415.8 vs 235.7 (+76%),
  64K 455.4 vs 99.0 (4.6×); c1 19.79 vs 18.93; VRAM 8.62 GB in both. Verified in gates.jsonl / ledger.jsonl by the orchestrator.
- MinGW's libgomp ignores KMP_BLOCKTIME, so this build decodes at ~19.8 vs 22.4 stock. Next (antigravity round 3): the patched
  ggml-vulkan.dll in a copy of the stock release, then ub2048 at 120K. Formal A/B queued first (queue/03).

### 13:22 — runner recovery
- A MinGW-built llama-server (pid 33916) hung in the driver after exit (unkillable, HasExited=True, no VRAM held) and wedged the runner
  (old code waited forever). The runner was restarted. lab.py now: bounded wait after a forced kill; unkillable servers are added to
  `zombies.txt` and ignored by the lock's stray-llama check. **A reboot will clear the zombie**; deferred, not urgent.

### 2026-12-05 13:49 — ACCEPT: antigravity-sparse-fa (prefill)
| prefill 16K | ctl A | cand | ctl B |
|---|---|---|---|
| tok/s | 236.1 | **415.9** | 236.4 |
- +76%. The harness flagged ACCEPT?-REPEAT (a >15% gain); three independent measurements agree (415.8 antigravity, 416.0 cut-off run,
  415.9 here), so it is accepted. No regression >3%. Greedy identical; 120K gate passed (12:05).
- Not adopted as the overall best yet: it is a MinGW build (decode ~19.8 without the KMP_BLOCKTIME effect). Adoption waits for the
  hybrid (stock release + patched ggml-vulkan.dll) gate now running (queue/07-antigravity-1).

### 2026-12-05 ~14:00 — antigravity: hybrid build (stock release + patched ggml-vulkan.dll)
- C:\llm\builds\antigravity-hybrid = stock b12987 with only ggml-vulkan.dll replaced by the MinGW sparse-FA build (+3 MinGW runtime
  DLLs). It keeps libomp, so KMP_BLOCKTIME works. Manifest: C:\llm\builds\antigravity-hybrid\hybrid-manifest.json.
- Gate with best-r1's args (b/ub 2048): **6/6 greedy identical vs the baseline; 64K 3/3 at 643 tok/s; 120K 3/3 at 652 tok/s (TTFT 3.1 min);
  decode 22.6–23.1; VRAM 10.96 GB; no TDR.** Antigravity's bench: c1 22.68, prefill 16K 610, 64K 684.
- Formal A/B vs best-r1 queued first (queue/02). Antigravity round 4: ub4096 on the hybrid; the abliterated model on the hybrid.
- Codex round 4 (MinGW source track): clean MinGW 16.84 vs release 19.73 tok/s (same smoke). Patches vs MinGW: vk-stack-submit 16.35,
  batch-readback 16.80 (19.4% fewer syncs), greedy identical. **REJECT both** (no gain). Codex round 5: decode plateau analysis on the
  hybrid; implement only levers estimated ≥5%, as hybrid DLLs.

## 2026-12-05 14:40 — Hybrid sparse-FA formal A/B: ACCEPT (adopted as best-r2)
ctl/cand/ctl on prefill_16384: 280.3 / **648.8** / 280.7 (+131%). Cand row: c1 22.66 (ctl 21.68/22.45), prefill 4K 496.1, 64K 683.7 (ctl 106.3/106.0), VRAM 10.63.
Runner flagged ACCEPT?-REPEAT (gain >15%); the repeat is covered by Antigravity's independent runs (610-684) and the gate
(greedy 6/6 identical vs baseline, 64K 643, 120K 652 tok/s pass). Lossless. Adopted: `configs/best-r2.json`,
`best-config.json`, user launcher updated. Remaining queued decode candidates rebased onto best-r2; ub512-era prefill items retired.

## 2026-12-05 ~15:10 — Codex r5: decode plateau on best-r2 (trace)
Per token at 20.0 tok/s (traced, so slower than the bench): CPU experts 19.0 ms, Vulkan waits 14.5 ms (GPU active for 12.5 of them), Vulkan dispatch 7.0 ms, MTP draft 2.8 ms, sampling 0.6 ms, all serial.
No Vulkan-only lever was estimated at ≥5%. The backend-sampling A/B is still queued. Round 6 (codex): CPU expert stage achieved-bandwidth gap and repack/codegen levers; estimate CPU/GPU overlap but don't build it.

## 2026-12-05 ~15:30 — Antigravity r4
- UD-IQ4_XS on the hybrid: ub4096/3072/2560 all run out of VRAM at 128K with MTP. ub2048 (10.96 GB at 120K) is the ceiling, so best-r2 is unchanged.
- Abliterated UD-Q4_K_M on the hybrid (`configs/proposed/antigravity-abl-hybrid.json`: ncmoe30, b/ub384, cache-ram 0) passes the 120K gate (64K 404 tok/s, 120K 398 tok/s). Smoke: c1 22.62, prefill 316/367/404, 11.05 GB dedicated, 14.99 GB shared.
  This is the abliterated profile and differs from the old one in several ways. It is queued as a formal A/B against `abl-best-ub512-ncmoe31` (old: c1 18.63, prefill 306/189).
- Round 5 (antigravity): decode on the GPU side (per-op kernel time vs bandwidth bound; dispatch/record overhead).
- Codex has hit its usage limit; Orca resumes it automatically at 16:58.

## 2026-12-05 15:54 — codex-backend-sampling vs best-r2: NOISE
c1 22.73 / 22.95 / 22.29 (+2.0%, at the noise floor). Not adopted.

## 2026-12-05 ~16:20 — Antigravity r5: GPU side is at the roofline
Decode GPU time is 13.42 ms/token over 1,405 ops/token. The heavy matvecs run at 88-110% of measured VRAM bandwidth (315 GB/s).
Descriptor caching saved 0.6-1.3%. Halving the submits lost 0.3%. Wave32/rm tuning gained +0.36% but broke greedy equivalence. Nothing reached 3%, so nothing was proposed.
Conclusion: per-pass decode is CPU-expert-bound (Codex r6) and GPU-bandwidth-bound. Remaining levers are more tokens per pass (speculation: Antigravity r6 MTP depth, Copilot DFlash2) and CPU/GPU overlap (Codex estimate).

## 2026-12-05 16:27 — codex-vk-submit192 vs best-r2: REJECT
c1 22.32 / 22.09 / 22.68 (-1.8%).
Copilot r9 smokes on best-r2 with ub1024: ncmoe31 22.35, **ncmoe30 23.83**, **ncmoe29 23.81** c1 (best-r2 ctl 22.3-22.7). This is about +5% decode, but prefill 16K drops 649 -> 559-566 (-13%).
That is a trade-off: it would fail the 3% secondary rule as a straight replacement. Waiting for the ncmoe29 gate (120K) and a formal A/B, then deciding a "decode-max" profile vs best-r2.
The Antigravity r6 queue job had the wrong format (KeyError) and was re-queued as 07-antigravity-1b.

## 2026-12-05 ~16:50 — Copilot r9 done
ncmoe29 + ub1024 passed 64K/120K (120K prefill 598 tok/s). Its greedy output is NOT identical to the baseline (5/6 prompts diverge after 320-1000 characters; same weights, numerics drift from the ub or CPU-to-GPU kernel change).
Formal A/B queued (10-ab-copilot-r2-ncmoe29, metric c1). Copilot r10: isolate the cause of the drift, and try ub1536 to recover prefill.

## 2026-12-05 ~17:20 — Codex r6: CPU expert stage near bound
Routed experts read 412 MB per emitted token at 21.4-21.7 GB/s, 84% of the 25.57 GB/s streaming bandwidth. Overlapping the shared expert with CPU work is estimated at 1.2-1.8%, so it's not worth building.
Both halves of decode are now near their bandwidth bounds. Remaining levers: fewer bytes (lossy smaller quant; Codex r7), faster RAM (XMP 2133 -> 2933/3200, user's BIOS decision; Codex projects it), better speculation (Antigravity r6, Copilot DFlash2).

## 2026-12-05 ~17:40 — Antigravity r6: MTP depth is no gain; draft-VRAM trick unlocks ncmoe28 at ub2048
- Bug #33673 is fixed in b12987. Depth 2/3 with any p_min trails depth 1 (best d3 21.80, d2 21.36, d1 22.96-23.10). Depth 1 stays.
- MTP draft KV defaulted to FP16 and the draft ubatch to 2048. `-ctkd/-ctvd q4_0` + `--spec-draft-n-ubatch 256/512` frees ~1.14 GB of dedicated VRAM.
- `antigravity-r6-mtp-ncmoe28` (ncmoe28, ub2048 kept): 120K gate passes (64K 690, 120K 672 tok/s, 11.09 GB dedicated, 13.46 GB shared).
  Smoke c1 23.48 median, prefill 509/659/700. This dominates Copilot's ub1024 variants, which lose prefill.
- Greedy findings: ub1024 alone 6/6 identical. Moving experts to the GPU (ncmoe 29/28) diverges, 1-2/6 identical. Same weights, different CPU vs GPU kernel numerics. Labelled as "numerics differ", not lossy.
- Queued formal A/B 09-ab-antigravity-r6-ncmoe28 (ahead of copilot's ncmoe29). Antigravity r7: more VRAM -> ncmoe 27/26; port the trick to abliterated.

## 2026-12-05 ~18:30 — Codex r7: lossy quants are slower; XMP is not available
- IQ3_XXS (ncmoe30): c1 20.41, KL 0.105, top-1 86.6%. Q3_K_XL (ncmoe31): c1 20.21, KL 0.066, top-1 89.4%. Both are SLOWER than IQ4_XS (22.7), probably because CPU dequant cost exceeds the bytes saved. REJECT.
- RAM: 4 DDR4-2133 DIMMs, rated 2133 (no XMP profile). Projection: 2933 would give +10-12% decode, but that means overclocking past the DIMM rating. User's call; not recommended without stability testing.
- Codex r8: CPU scheduling levers (-t, --prio, --poll, -td, OMP binding) on the ncmoe28 candidate.

## 2026-12-05 18:34 — antigravity-r6-mtp-ncmoe28 vs best-r2: ACCEPT -> best-r3
c1 22.27 / **23.34** / 22.56 (+4.1%). Prefill 4K 508, 16K 662 (no regression). VRAM 10.82 GB dedicated, 13.1 GB shared. 120K gate passes.
Greedy: 2/6 identical (CPU vs GPU expert numerics, same weights). Adopted as `configs/best-r3.json`; user launcher updated.
Copilot's ncmoe29/ub1024 A/B is retired (dominated: it loses prefill).

## 2026-12-05 18:45 — copilot-r2-ncmoe29 (ub1024) vs best-r2: REJECT
c1 22.64 / 22.47 / 22.80 (-1.1%), prefill regressed. The 23.8 smoke did not replicate (single smokes are noisy). The ub1536 follow-ups are retired; Copilot r11 = DFlash2 on best-r3.

## 2026-12-05 ~19:35 — Antigravity r7 + runner fix
- Smokes, gated at 120K (Antigravity runs): ncmoe27 + draft ubatch 64 = c1 24.30, 11.38 GB dedicated, zero spill. ncmoe26 + draft ubatch 32 = c1 25.32, 11.54 GB dedicated, ~290 MB prefill spill, 120K prefill 607.
  Abliterated with the draft trick: ncmoe29-ub768 c1 23.63, 120K 525. ncmoe30-ub1024 c1 22.74, 120K 568.
- The runner crashed at 18:45: I moved a queue item while it ran and os.replace raised. Fixed (tolerates a missing item) and restarted.
- Queued formal A/Bs: 06a ncmoe27-dub64 vs best-r3, 06b ncmoe26-dub32 vs best-r3, 17 abl-ncmoe29-ub768 vs abl-hybrid.
- Antigravity r8: short-prompt TTFT/prefill and startup.

## 2026-12-05 19:46 — ncmoe27-dub64 vs best-r3: REJECT
c1 23.58 / 23.12 / 22.08. The candidate falls between the controls. Control spread is 6.6% with other-CPU at 6-7% (agents working in parallel), so this A/B is noisy. The ncmoe26 A/B runs next.

## 2026-12-05 19:58 — ncmoe26-dub32 vs best-r3: REJECT under the rule; kept as a profile
c1 24.05 / **25.10** / 23.91 (+4.7%), but prefill 16K 629 vs 661 (-4.8%) and 4K 491 vs 508 (-3.4%) break the 3% secondary rule. It also has 11.56 GB dedicated with a small prefill spill, so less margin.
best-r3 stays the default. The candidate is saved as `configs/profile-decode-max.json` (120K gate passes) for decode-heavy use.

## 2026-12-05 21:57 — abl-hybrid vs old abliterated profile: ACCEPT
prefill 16K 101.7 / **366.1** / 101.3 (3.6x), c1 22.5 vs ~22.0, 120K gate passed earlier. Adopted as `configs/abl-best-r2.json`. A repeat is built in: the next A/B (17, abl-ncmoe29-ub768) uses it as the control.

## 2026-12-05 ~22:10 — Antigravity r8: hwpipe (prefill overlap patch)
TTFT on best-r3: 512t 1.48 s, 1K 2.05 s, 2K 3.60 s, 4K 8.50 s. Startup 20.6-22 s (SSD read; dio + lazy is already the fastest lossless). OFFLOAD_MIN_BATCH=32 is already optimal.
hwpipe patch to ggml-base.dll: with tensor overrides, pipeline_parallel is disabled and each ubatch forces 84 CPU-to-Vulkan syncs. The patch overlaps them using timeline-semaphore events.
Gated at 120K, greedy 6/6 identical vs best-r3. Smoke prefill 4K 507 -> 553 (+8.9%), 64K 700 -> 742, c1 the same (23.52). Dedicated VRAM 11.52 vs 10.83 GB, to be checked.
Formal A/B queued (06, prefill_4096). Antigravity r9: VRAM check + decode overlap.

## 2026-12-05 22:28 — hwpipe vs best-r3: ACCEPT -> best-r4
prefill 4K 504.7 / **555.3** / 504.8 (+10%), 16K 724 vs 652-660, c1 23.95 vs 22.79/22.88. The NOISY flag is on one control (other CPU 12%), but the prefill controls agree within 0.1%, and the gain repeats Antigravity's own runs (553). Greedy 6/6 identical, 120K gate passes.
Adopted: build copied to `C:\llm\llama-hwpipe`, launcher updated.

## 2026-12-05 ~22:45 — Codex r8: scheduling levers, no gain
26 three-rep smoke arms on ncmoe28 (-t, --prio, --poll, OMP binding). None gave a reproducible 2% gain. -td is unused by the internal MTP draft. Closed.
Codex r9: independent code review of hwpipe.patch plus a 40-min soak of best-r4.

## 2026-12-05 23:06 — abl-ncmoe29-ub768 vs abl-best-r2: ACCEPT -> abl-best-r3
c1 22.66 / **23.28** / 22.80 (+2.4%), prefill 4K 403 vs 317 (+27%), 16K 472 vs 367 (+29%). 120K gate passed earlier (11.29 GB dedicated, 14.5 GB shared). This also confirms abl-best-r2 (the repeat). Candidate for the hwpipe build next.

## 2026-12-05 ~23:20 — Antigravity r9: decode overlap (+10-14% smoke)
hwpipe VRAM: +0.69 GB comes from the ub2048 sched_reserve. It spills ~180 MB at 64K and ~490 MB at 120K (passes the gate anyway). GGML_SCHED_HW_DOUBLE_HOIST=0 removes the spill.
Decode: best-r3 had 52,878 blocking fenced submits per 400 steps. Six scheduler/Vulkan levers (shared-expert overlap, async small uploads, batched copies, fast fence sync) cut them by 88%.
Smoke c1 26.01 (+10-14%), greedy 6/6 identical, 120K gate passes, no extra VRAM. Formal A/B vs best-r4 queued (06). Antigravity r10: combined build without spill.

## 2026-12-05 ~23:45 — Codex r9: hwpipe review + soak
Soak of best-r4 passed: 18 min, 20 requests (510 to 102K tokens), 16/16 exact greedy repeats, no Display/TDR events, VRAM plateau 11.50 GiB dedicated / 13.76 GiB shared.
The review found a static race (a missing DMA dependency when a hoisted weight split follows a CPU split, hw_wait_split=-1). It cannot trigger on the shipped single-slot graph according to the soak, but it blocks reuse on other graphs. The fix (keep the destination sync when hw_wait_split<0) goes into the combined build (Antigravity r10). Codex r10 reviews and soaks the combined patch.

## 2026-12-05 23:46 — decode-overlap vs best-r4: decode confirmed, REJECT only on prefill
c1 23.91 / **26.17** / 23.73 (+9.9%, confirms the smoke). Prefill is at the best-r3 level (510/665 vs 553/723) because this build lacks hwpipe. The combined build (Antigravity r10) should keep both gains.

## 2026-12-06 — Backlog agreed with the user (do these after resume)
1. **Hot-expert VRAM cache (PolyStrata idea; user wants this in the plan).** PolyStrata (github.com/VecSzn/PolyStrata) keeps the most-used individual experts in VRAM and the rest in RAM. We place whole layers (ncmoe).
   a) Codex: measure expert-routing skew on real prompts (per-layer routing histograms). What share of routes do the top 10/20/30% of experts serve?
   b) If the skew is strong, Antigravity: patch llama.cpp to split each layer's expert tensor into hot (VRAM) and cold (RAM) parts, with routing remapped. Borrow the idea, not the engine (PolyStrata has no Vulkan backend, and gfx1031 is not supported).
2. **Driver/OS-side research** (anything that changes the system needs the user's OK first):
   - Hardware-accelerated GPU scheduling (HAGS) on/off. Decode makes thousands of submits per token. Needs a reboot.
   - Adrenalin driver version A/B (Vulkan driver changes can move perf). Needs a driver install.
   - Windows power plan (vendor Balanced plan vs High performance). Core parking and boost latency.
   - VRAM memory clock / fast timings in Adrenalin. The GPU decode share is VRAM-bandwidth-bound.
   - Check the PCIe link (Gen3 x16 expected). Resizable BAR is not available on Zen+/the chipset.
   - Tighter DRAM timings at 2133 (the CPU expert stage is RAM-bandwidth-bound).
3. Copilot: DFlash2 draft rebased onto the current best.

## 2026-12-06 — User instructions for the resume (autonomous)
- On "continue": run everything that needs neither the user nor a reboot. From backlog item 2, that is the power plan A/B (restore the original plan afterwards) and the PCIe link check. HAGS, driver installs, VRAM/DRAM tweaks and BIOS wait for the user.
- Then the rest of the plan: Antigravity r10 combined build + Codex review/soak, hot-expert VRAM cache (skew measurement first), DFlash2 on the best config, abliterated on hwpipe.
4. **Looped Transformer for Qwen4-35B-A3B (user request; a QUALITY lever, not speed).** Source: x.com/NFT_Chen/status/2129175779389178268. HF `sliderforthewin/Looped-Qwen4-35B-A3B`, github.com/jasontitus/loopedqwen, blog.tiltastech.com.
   A 22.8 MB add-on (5 bridge modules) loops frozen layers 12-27 three times (T=3). Self-reported: LiveCodeBench 48.3 -> 66.7, AIME24 86.7 -> 93.3, ~14% fewer tokens on AIME25 (n=30-60 per suite).
   Runs on sushi (Apple), vLLM (CUDA) and Strata. Not in llama.cpp, so it needs a graph patch (loop layers 12-27 plus the bridge modules) and GGUF conversion of the add-on.
   Expected cost here: 16 extra layer passes per pass, 2 loops x 16 = 32 on top of 40, so ~1.8x work per token (the CPU experts in those layers run 3x too). That means roughly 13-15 tok/s at T=3, ~18 at T=2. Also check MTP acceptance, since the draft head was trained on unlooped states, and whether the add-on holds up on IQ4_XS weights (it was trained on FP8/BF16).
   Plan: first verify the claim cheaply. Codex reads the code and blog and checks how the bridge modules work. If portable, Antigravity patches it as an optional "quality mode" (a flag, default off). Measure on our own eval set (a small LiveCodeBench/AIME subset) at T=2 and T=3, plus speed.

## 2026-12-06 — Considered and parked: rewriting llama.cpp (or parts) in Rust
The user asked about fast-anything / rust-anything (agent tools that port hot functions to Rust with record/replay checks).
Their gains come from replacing interpreted or naive code (Python 116x; C/C++ examples 2.7-3.4x on unoptimized code).
llama.cpp's hot paths are already hand-written SIMD and GPU shaders running at the hardware limit: CPU experts at 84% of RAM bandwidth (Codex r6), GPU matvecs at 88-110% of VRAM bandwidth (Antigravity r5).
A language change cannot reduce bytes moved, and our wins came from scheduling/overlap design (hwpipe, decode-overlap), which C++ already expresses.
Prior art: Rust engines (candle, mistral.rs, burn; rustformers/llm, archived) document CUDA/Metal, with no Vulkan or AMD-Windows path, and none are faster than llama.cpp on comparable hardware.
Verdict: not a branch. Revisit only if a profile shows host-side C++ overhead (not kernels, not waits) taking >10% of a token.

## 2026-12-06 ~04:30 — Antigravity r10 combined build + r11 loop feasibility
- Combined build (hwpipe without spill + decode-overlap + Codex's three review fixes): smoke c1 24.98 (+5.3% over best-r4), prefill 545/708/732, 11.07 GB dedicated, no spill at 64K, 120K gate passes, greedy 6/6 identical.
  The source-lifetime fix costs ~0.8-1.0 tok/s of decode. Formal A/B vs best-r4 queued (06). Codex will review combined.patch and soak it.
- Loop feasibility: 5 bridge modules (36 tensors). Each pass keeps its own KV/indexer/GDN cache: +536 MiB at T=2, +921 MiB at T=3, at 128K. MTP is compatible. About 350-450 LOC, no custom shaders.
  Placing layers 12-23 on the GPU instead of 28-39 cuts T=3 CPU-MoE passes from 60 to 36, for a projected ~17-18.5 tok/s at T=3. Antigravity r12 implements it as an opt-in flag.

## 2026-12-06 04:26 — combined vs best-r4: ACCEPT?-REPEAT (noisy)
c1 23.21 / **25.98** / 21.88 (+15%). Candidate row NOISY (other CPU 18.7%), and the best-r4 controls are also low on prefill (522/668 vs 553/723 earlier). Agents were busy on the CPU. A repeat is queued (06-...-repeat).
Also seen: Copilot DFlash2 n4 smoke gives c1 17.67 (much worse than MTP) but prefill 599/801.

## 2026-12-06 04:54 — combined vs best-r4 (repeat): ACCEPT -> best-r5
c1 22.47 / **26.40** / 23.44 (+15%, clean). It repeats the noisy first run (25.98). Prefill 547/710 vs best-r4 controls 499-522/650-670. Launcher updated to `C:\llm\llama-combined`.

## 2026-12-06 ~05:10 — best-r5 qualified by Codex (review + soak)
The V2 combined.patch review is clean with the production defaults: all three V1 counterexamples are fixed. One conditional issue remains: GGML_R9_ASYNC_C2G=1 combined with GGML_R9_VK_INLINE_C2G=0 brings back the source-lifetime hazard. Never set those overrides.
Soak passed: 19 min, 20 requests, 16/16 repeats and 20/20 identical to best-r4, 60/60 retrieval codes, no Display events. Plateau 11.05/13.88 GiB.
Other notes: Codex hit its quota until 08:31, and its queued route captures still run. More driver-teardown zombies are in zombies.txt (6348, 35456). A reboot clears them.

## 2026-12-06 ~05:30 — Antigravity r12: Looped quality mode implemented (Branch Q)
Patch `C:\llm\builds\antigravity-src\loop-qwen4.patch` on top of combined; add-on GGUF `C:\llm\builds\antigravity-loop\loop-qwen4-35b-a3b.gguf` (22.8 MiB). Flags: --loop-adapter, --loop-depth (default 1 = off), --loop-cd-omega.
Validation: flag OFF is bit-identical (6/6), T=1 is bit-identical, T=2/3 output is coherent, PPL 8.70-8.98 (vs 8.70), MTP acceptance 0.57-0.80.
Smokes (b/ub1024, 128K, no spill):
| config | c1 | pf4K | VRAM |
|---|---|---|---|
| loop-t2 (ncmoe28) | 17.68 (noisy) | 338 | 10.71 |
| **loop-t2-corevram** (L12-23 on GPU) | **22.94** | 366 | 10.71 |
| loop-t3 (ncmoe29) | 14.14 | 265 | 10.69 |
| **loop-t3-corevram** | **18.16** | 292 | 10.77 |
Quality evals queued (t2, t3, t3-corevram) behind the best-r5... actually behind the best-r4 baseline. Antigravity r13: hot-expert VRAM cache.

## 2026-12-06 ~06:50 — First quality results (eval v1) saturate
| config | score | code | math | median tokens | median wall |
|---|---|---|---|---|---|
| best-r4 | 38/40 | 18 | 20 | 318 | 13.1 s |
| loop-t2-corevram | 38/40 | 18 | 20 | 323 | 14.3 s |
| loop-t2 | 38/40 | 18 | 20 | 333 | 17.8 s |
| loop-t3-corevram | 39/40 | 19 | 20 | 346 | 18.6 s |
v1 is too easy to judge the loop mode. No quality regression from the loop. Copilot r13 builds a hard v2 set (AIME 2024/25 + hard code; baseline target 40-60%).
DFlash2 on best-r4: decode 21.05/18.75/17.67 (n2/3/4) vs MTP 23.4, so REJECT. Prefill is +15-20% (604/803). Idea: the MTP prefill work costs ~15% of prefill; a lossless "skip/defer MTP work in prefill" could be a lever (Antigravity/Codex).

## 2026-12-06 07:04 — abl on hwpipe (best-r4 runtime) vs abl-best-r3: REJECT
prefill 4K 367.7 / 383.3 / 401.5, 16K regressed (409 vs 435/469), c1 22.0 vs 21.1/23.4. Shared VRAM is near 15 GB. Controls are noisy (other CPU 3-7%). abl on the combined build is next (06-ab-abl-combined).

## 2026-12-06 07:19 — abl on combined build vs abl-best-r3: REJECT (trade-off)
c1 23.70 / **25.81** / 23.59 (+9.2%), but prefill collapses: 4K 269 vs 400, 16K 347 vs 468 (-33%/-26%). Likely the hwpipe path at ub768 near the 15 GB shared limit. Copilot r14 (ub 1024-2048 on combined) should show whether prefill recovers.

## 2026-12-06 ~07:40 — Codex r11: routing skew, PCIe, power plan
- Skew: the median layer's top-52 (20%) experts serve 63.7% of decode routes and 58.2% of prefill routes. The hot set drifts slowly over time (Jaccard 0.72) but is genre-specific: code vs prose Jaccard 0.05.
  A static 10.5 GiB set of 2,416 hot experts holds 64.9% of held-out routed bytes, CPU traffic 347.8 -> 175.4 MB/token, -7.5 ms modelled. That projects **29.2 / 27.6 / 26.1 tok/s** from the 23.95 best-r4 base at +0/+2/+4 ms overhead (roughly +9 to +22%).
  Coverage: chat 74%, code 42%, prose 76%. The set must be learned on a balanced mix (Codex r12), and Antigravity r13 implements it.
- PCIe: the GPU link is Gen4 x16 on the card side (the chipset/Zen+ host is Gen3, so effectively Gen3 x16).
- Power plan: High performance gave c1 22.91 / prefill 522/660, within the Balanced controls. No gain; original GUID restored and verified.

## 2026-12-06 ~09:10 — Quality v2 baseline; abliterated re-tune in progress
- Hard eval v2 on best-r5: **41/50** (code 14/20, AIME math 27/30). Median 1,273 tokens per item, 96 min total, 1 item capped at 16K.
  The math is high, maybe because AIME 2024/25 is in training data, so the comparison leans on code. The loop-mode v2 runs are queued next (08-orch-*).
- Copilot r14 abl smokes on the combined build: ub1024 c1 26.58 with prefill 422/430; ub1536 26.55, 411/450; ub2048 prefill failed (None); ncmoe28 collapses (21.0, 91/99).
  None meets the 16K floor of 468, so the conditional hoist-off ub768 smoke is running.

## 2026-12-06 ~11:10 — abl r14: no arm meets both prefill floors
hoist0 (ub768): c1 26.57, prefill 383/405. Best trade-offs: ub1536 (c1 26.55, +12.5%; 4K 411 = +2.8%; 16K 450 = -3.8%; shared 15.36 GB) and ub1024 (26.58; 422/430). Queued 120K gates for both and a formal A/B of ub1536 vs abl-best-r3. Shared memory is close to the 16 GB WDDM cap, so the gate decides.

## 2026-12-06 11:47 — abl ub1536 (combined build) vs abl-best-r3: ACCEPT -> abl-best-r4
c1 23.29 / **26.36** / 23.77 (+12%). Prefill 4K 481 vs 401, 16K 562 vs 469 (the smoke prefill was noisy). The 120K gate passes: 64K 443 tok/s, shared 15.57 GB at 120K (close to the 16 GB cap).
Adopted `configs/abl-best-r4.json`. New user launcher `C:\llm\run-qwen4-abliterated.ps1`.

## 2026-12-06 — Quality v2: loop T=2-corevram shows no gain
best-r5 41/50 (code 14, math 27), median 1,273 tokens, 96 min. loop-t2-corevram 40/50 (code 12, math 28), median 1,510 tokens, 123 min.
Within noise (n=50, about ±3). The T=2 loop is slower with no measurable quality gain. T=3 is still running.

## 2026-12-06 14:16 — Quality v2: loop T=3-corevram, no gain; SOFT PAUSE
loop-t3-corevram scored 41/50 (code 13, math 28), median 1,210 tokens, 148 min, vs best-r5 41/50 (14/27) in 96 min. The loop shows no measurable quality gain on our 4-bit model; the post's claims do not reproduce here at n=50.
Loop mode is parked. Branch Q moves to other levers next (reasoning budget, sampler settings, a better quant at the same size).
**SOFT PAUSE at 14:16:** gpu.lock is held (explorer pid). The remaining queue is in queue/hold/. All three agents were told to pause.
To resume: delete gpu.lock, move queue/hold/* back to queue/, message the agents (codex ctx_<id> (WEEKLY LIMIT until 2026-12-10 15:51), copilot ctx_<id> (MONTHLY QUOTA EXHAUSTED), antigravity ctx_<id>: hotexperts.patch written 16:10, build+validation ready to run).

## 2026-12-06 — Backlog item 5 (user request): GSQ-RCO 3.25-bpw quant (ISTA-DASLab)
Source: x.com/DogukanUrker/status/2129542368403845427, quoting M. Helcig (GSQ paper arXiv:2604.18556, Alistarh's group, which also made GPTQ).
Claim: Qwen4-35B-A3B GSQ-RCO at 3.25 bpw is 15.5 GB in standard GGUF types (IQ3_XXS-based mix, plus a separate --ple file) with >99% of base quality (self-reported).
On an RTX 3060 12 GB: 47 tok/s at 262K (--n-cpu-moe 20, ub1024), 39 at 524K, 33 at 1M (ncmoe 40, ub64).
Why it matters here (both branches):
- Speed: 15.5 GB vs ~19.5 GB, so far fewer expert layers on the CPU (maybe ncmoe ~16-20 at 128K vs 28). It also combines with the hot-expert cache. Caveat: Codex r7 found Unsloth IQ3_XXS SLOWER on our Zen+ CPU (20.4 vs 22.7, CPU dequant cost), so this must be measured, not assumed.
- Quality: Unsloth IQ3_XXS had KL 0.105 / top-1 86.6% vs our IQ4_XS. GSQ-RCO claims near-lossless.
Plan, no code needed (stock GGUF types; our builds should load it):
1. When the Qwen4 repo is public (ISTA-DASLab on HF; the Qwen3.8-27B GSQ-RCO repo exists already), download it to C:\llm\gsq\. Check the --ple flag exists in b12987; if not, port it.
2. KLD/top-1 vs IQ4_XS (Codex r7 method), then quality v2 eval (50 items).
3. ncmoe sweep on the best-r5 runtime at 128K, then A/B vs best-r5. Also try 256K context, since the smaller model frees KV room.

## 2026-12-06 ~16:40 — Quotas
Codex: weekly limit until 2026-12-10 15:51. Copilot: monthly quota exhausted. The hotexperts.patch review moved to a free OpenCode farm worker (ctx_<id>, free-model farm, read-only); output goes to logs/agents/opencode-review.md. Antigravity remains for implementation.

## 2026-12-06 ~17:00 — hotexperts.patch review (OpenCode farm, tier-context)
One valid finding: `expert_skip` (id==-1 skip, defined in mul_mat_vec_base.glsl) exists only in the Antigravity working tree and is missing from every .patch, so the archived stack does not rebuild from clean b12987. Antigravity is regenerating the patch and checking it with git apply on a clean tree.
The reviewer's other checks (id remap, join order, lifetimes, overhead) were shallow, so a deeper review is still owed before adoption (Codex after Dec 10, or the orchestrator).

**Correction (~17:15):** the expert_skip finding was false. expert_skip and the id==-1 handling are in upstream b12987 HEAD (ef708d40d, 6 matches in mul_mat_vec_base.glsl, verified). Codex's review tree only contains the files Codex reconstructed. The stack sparse-fa + combined + hotexperts passes git apply --check and applies cleanly on a clean b12987 (Antigravity). The patch is complete. The deep review is still owed before adoption.

## 2026-12-06 — Backlog item 6 (user request): ideas from Extensa (github.com/dialectmaterial/extensa)

Extensa is a from-scratch C++20/CUDA engine for Qwen4-35B-A3B on an 8 GB RTX 5060 Laptop (NVFP4 + DFlash2). It claims 112-128 tok/s decode and ~1.8K tok/s prefill. It needs Linux, CUDA and Blackwell or sm_86/89 (NVFP4), so it cannot run on our AMD GPU under Windows. The repo is two days old and the numbers are unverified. Its llama.cpp baseline (10-15 tok/s on the same class of GPU) is far below our 26.4, so the "8-10x" claim compares against a badly tuned llama.cpp. The GPU bandwidth is the same as ours (315 GB/s), but their host RAM is DDR5 (~3x our DDR4), and that is where our CPU-expert stage is bound. Do not port the engine. Take these ideas, in priority order:

1. **Dynamic hot-expert cache (LRFU) as phase 2 of item 1.** Extensa keeps 3,184 of 10,240 experts in VRAM and promotes or evicts them at run time (an indexed min-heap with LRFU scores, plus a "warm cache" file saved across restarts). Our static hot set is genre-specific (code vs prose Jaccard 0.05), so a dynamic or per-session cache should hold the hit rate better. Run this only after the static hotexperts.patch is validated and A/B'd. Cheaper first step: save the observed route counts at shutdown, then load them as the next start's hot set.
2. **Requantize dense tensors to free VRAM for experts.** Extensa stores lm_head and the dense/attention weights at ~6.25 bpw and reuses the saved VRAM for 246 more expert slots. Test: `llama-quantize --output-tensor-type` (and token_embd) on our GGUF. Measure the freed MB, then KLD/top-1 (Codex r7 method), then an ncmoe sweep. If it frees at least one more layer of experts, A/B it against best-r5 and run the Branch Q eval.
3. **Speculation that costs nothing to draft.** Extensa adds a suffix automaton over the context (up to 16 tokens accepted on verbatim code edits) and grammar-forced tokens for JSON schemas. llama.cpp already has n-gram/lookup drafting. The MTP+ngram test (copilot-mtp-ngram-mod) was on an older best. Re-test MTP + ngram on best-r5 with a code-edit prompt added to the bench set; the 6-prompt mean hides this win.
4. **Better DFlash2 acceptance.** Extensa gets high acceptance from DFlash2 with block verification (Sun et al.) and a two-branch tree. Our DFlash2 (llama.cpp chain drafting) gave 17.7-21 tok/s and was rejected. Revisit only if upstream llama.cpp adds block or tree verification. Parked.
5. Not applicable or not a speed lever: NVFP4 tensor-core kernels, io_uring PLE streaming (Linux), CUDA idle sleep, demand-paged INT8 KV (we use q4_0 KV with no spill at 128K). An idle-unload UX feature could come later through llama-server's own sleep option, if this build has one.

## 2026-12-06 — Public mirror "Semai" (private for now) and logo
- `publish.py` (lab) exports a scrubbed snapshot to ..\Semai: tracked files, plus patches/ (from builds\antigravity-src) and launchers/. It leaves out tasks/, queue/ and zombies.txt. It redacts user paths, account names, session ids, GUIDs, PCI ids, and the CPU, board and DIMM model names (only the GPU stays named). It refuses to commit if any denylist pattern remains. The lab repo itself is still never pushed.
- github.com/Ki-re/Semai is created as PRIVATE. The initial snapshot is pushed, with the commit author set to the GitHub noreply address.
- To re-publish after each accepted round: `python publish.py`, review the diff, then `git -C ..\Semai commit -am "<round>" && git -C ..\Semai push`. Do not change the visibility until the user says so.
- Logo: the side task was sent to Antigravity (no GPU). It writes assets/logo.svg and assets/logo-wordmark.svg in Semai. I review them, then commit them and add them to the README.

## 2026-12-07 — User request: README speed-vs-quality for both models; cat logo
- The Semai README is now centered. It has the speed/quality table and the round-by-round progression for the classic and abliterated models. The logo is icon-only; Antigravity is redrawing it as an abstract cat.
- **On the next go, queue Branch Q v2 evals (50 items, about 1.5-2 h each) to fill the README's "pending" cells:** (1) the classic stock baseline (configs/qwen4-base-server.json), (2) the abliterated stock baseline (configs/abl-base-server.json), (3) abl-best-r4. Order: abl-best-r4 first, since it is the user's daily abliterated profile. Then run publish.py and update the README table.

## 2026-12-07 03:04 — RESUMED (user: the PC is ours; close what is not needed)
- Closed the game client, chat, LM Studio, the updater/sync helpers and two stale grep pipelines. The zombie llama-servers (33916, 6348) still need a reboot.
- Retired the held queue items 30/40 (stale: their control was best-r2). Released gpu.lock. The runner (pid 16060) picked up the work.
- Queue: 51 abl-best-r4, 52 abl stock baseline, 53 classic stock baseline (quality v2, for the README's pending cells).
- Antigravity has round 13 (hotexperts build, then flag-off identity check, hot-set sweep, gate and A/B; jobs named 06-*). Codex returns 2026-12-10; Copilot has no quota left.

## 2026-12-07 03:10 — Evals 51/52 (abliterated) failed at load: VRAM out of memory
- Both died in about 40 s: "ErrorOutOfDeviceMemory" while creating the MTP context. Their records in quality.jsonl say 0/50, but no items ran; they are failures, not scores.
- Cause: other processes hold ~4 GB of dedicated VRAM: dwm 3.1 GB (abnormal; probably left over from the game client), other desktop apps 0.7 GB, and Radeon Software 1.9 GB (stopped; it restarted without the buffer). abl-best-r4 needs ~11.3 GB.
- 53 (the classic baseline, ncmoe 32) fits and is running. 51/52 are re-queued as 54/55. A sign-out or reboot would reset dwm and clear the zombies; that needs the user's OK.
- The same pressure affects r13 speed numbers. Antigravity has been told to check dedicated VRAM before any timing run.

## 2026-12-07 05:44 — Quality v2: classic stock baseline 41/50 = best-r5
- qwen4-base-server: 41/50 (math 29, code 12), median 1,162 tokens, median generation 74.5 s. best-r5: 41/50 (math 27, code 14), 1,273 tokens, 47.0 s.
- The speed work did not cost accuracy (equal totals; per-kind moves are within n=50 noise). Median time per answer fell 37%. The baseline ran with dwm holding ~3 GB of VRAM, so its time is slightly pessimistic.
- README updated. Next: r13 sweep (running), then the abliterated evals 54/55.

## 2026-12-07 ~06:05 — r13 flag-off passes; then a TDR wedges the GPU. Lab paused until a reboot
- hotexperts build, flag off: greedy 6/6 bit-identical to best-r5, decode median 25.64 (24.26-27.18). The patch is inert when off.
- Flag-off 4K prefill under VRAM pressure (dwm 3.03 GB + other desktop apps 0.66 GB of other dedicated VRAM) spilled to 100 tok/s, then vk::Queue::submit ErrorDeviceLost (TDR). pid 22388 became an unkillable zombie pinning 9.23 GB of VRAM. hot_2416 and hot_2816 then hung at init (zombies 39232, 21304). Antigravity stopped the sweep and hardened r13_sweep.py to abort on stream errors or leftover zombie pids.
- Dedicated VRAM is 11.06 GB used with no live work. Nothing more can run on the GPU until a reboot. The zombies are added to zombies.txt, and gpu.lock is held as PAUSED so eval 54 does not start into a wedged driver.
- After the reboot: delete gpu.lock, check that dedicated VRAM is near baseline and dwm is under 1 GB, re-queue r13 (sweep: flag-off prefill + 3 hot sets), then evals 54/55.
- Lesson: a TDR under VRAM pressure can wedge the GPU, not only slow it. lab.py should refuse to start a run when non-lab dedicated VRAM is over ~1.5 GB (backlog for the harness).

- 2026-12-07: user approved reboot; rebooting now to clear TDR zombies. Resume with the after-reboot steps above.
- 09:55 after reboot: VRAM clean, zombies gone, lock cleared, runner restarted (pid 3972). Evals 54/55 were dequeued at 09:50 and killed by the reboot; re-queued as 56/57. r13 sweep queued as job 58 (Antigravity worker exited in the reboot), with a new guard: abort if idle non-lab VRAM > 1.5 GB.
- 12:22 eval 56 abl-best-r4: 38/50 (math 27, code 11), median 79.1 s/item, 0 service errors. Eval 57 (abl stock baseline) running.
- 13:5x eval 57 abl-base-server INVALID: server OOM (ErrorOutOfDeviceMemory, 188 MB alloc during prompt-cache churn) after code-v2-15 hit 16384 tokens at 12.5 tok/s; 15/50 items valid (12/15 code), 35 connection errors. Queued 59 = --resume (reruns the 35). r13 sweep (58) running; idle VRAM 0.83 GB.
- 15:15 r13 sweep (58): flag_off 25.30 tok/s, p4k 525, p16k 639, 6/6 exact (2nd confirmation). hot_2416 server hung before first log line (started 5 s after flag_off stop), unkillable ghost pid 4868 (0 VRAM, no TDR; WER BEX64 ucrtbase at 13:54), blocked runner ~1.7 h. Fix in r13_sweep.py: wait_llama_gone() before each start (all llama procs exited + 10 s). 4868 added to zombies.txt; sweep re-queued as 60 after resume eval 59.
- 15:15 user: pause after job 59. Job 60 moved to held/; move it back to queue/ on the user's go.
- 15:23 user needs the PC: cancelled job 59 mid-run (stopped runner 3972, eval 11872, server 11816). Partial 59 result not objective; rerun 59 then 60 from held/ later (restart runner first).
- 18:42 PC free again: closed other desktop apps/Settings; adapter VRAM 887 MB; ghost 4868 gone, zombies cleared; runner restarted (pid 10464); 59 then 60 back in queue.
- 18:45 job 59 failed at load (OOM 1.23 GB MTP compute buffer, idle VRAM 0.96 GB): stock abl config (ncmoe 32) is too tight for evals. Queued 61 = full 50 on configs/abl-base-quality.json (ncmoe 34, otherwise identical). r13 sweep (60) running, idle 0.96 GB.
- 20:45 r13 sweep (60): flag_off 25.45 / p4k 519 / p16k 715, 6/6 exact (3rd). hot_2416 again never healthy in 240 s -> ghost 16704 (zombies.txt). Not timing: all 3 hot attempts (06:02, 13:18, 18:45) stopped after load_model. Log level hides llama-internal lines (flag_off also silent for 21 s). Hypothesis: hot/cold split load is slow (>240 s) and the kill mid-DIO-read leaves an unkillable ghost. Probe = job 62: hot_2416 only, health limit 1800 s, -lv 4. Runs after eval 61.
- 21:15 ROOT CAUSES found:
  (a) Hot arms do not load slowly: with -lv 4, hot_2416 stops 0.2 s in at "common_params_fit_impl: getting device memory data" (the -fit dry run), 1 thread, ~0 CPU. With the earlier WER BEX64/ucrtbase (abort), most likely the --hot-experts path aborts inside the fit dry run, then the exit hangs in the driver, leaving a ghost.
  (b) The ghosts keep their LISTEN socket on 8090 (llama-server binds HTTP before loading). Eval 61's server bound 8090 too, but health checks hit the ghost: "not healthy in 1800 s", 0/50 invalid.
  Fixes: lab.PORT now = first non-LISTENING port 8090-8109 (lab._free_port). Stopped job 62's sweep; ghost 22996 is in zombies.txt.
  Queued 63 (abl-base-quality rerun) and 64 (hot_2416 probe with -fit off, 600 s limit).
- 23:05 eval 63 (ncmoe 34) killed: RAM thrash (server 30 GB private on a 32 GB box, shared VRAM 16.6 GB at the WDDM cap), 0.6 tok/s, 4 items in 1h45. abl-base-quality is now the stock args with -c 32768 (ncmoe 32); requeued as 65, after probe 64.
- 23:05 -fit off FIXES the hot-experts hang: hot_2416 loaded in 19 s ("hot-experts split 40 layers: 2416 hot (3926 MiB Vulkan0), 7824 cold (12714 MiB Vulkan_Host)"). The bug is only in common_fit's dry run with --hot-experts (patch todo: skip or handle hot plans in fit). My poll loop matched a stale "FINAL R13" line, so I killed the working probe after 1 min; the runner's stale-lock reclaim then left ghost 11408 (port 8092, in zombies.txt). Eval 65 (abl -c 32K) runs next, then 66 = the hot_2416 -fit off measurement.
- 2026-12-08 01:17 eval 65 abl-base-quality (stock args, -c 32K): 41/50 (math 26, code 15), median 79.6 s. abl-best-r4 38/50: 9 flips (6 against, 3 for, sign test p≈0.5). The same stock model flipped code-v2-01 between ncmoe 32 and 34 (540 tok right vs 527 tok wrong). Verdict: noise, no regression. README updated.
- 01:17 job 66 (hot arms, -fit off) ABORTED by the VRAM guard: ghost 11408 holds 1.75 GB dedicated (it loaded its hot set before the reclaim kill). Needs a reboot before the hot-arm measurement. Ghosts 16704/22996/11408 also hold ~1 GB RAM each.

## 2026-12-08 12:30 — r13 hot arms, attempt 4: driver wedged again
- Ghosts from 12-07 were gone by 12:13 without a reboot (no llama procs, 0.61 GB VRAM). Runner restarted, job 66 queued.
- hot_2416 with `-fit off` got past load this time (hot/cold split logged at 0:38) but hung at `sched_reserve` (0:48) and never became healthy in 600 s. Ghost pid 2184 holds 7.34 GB VRAM.
- Afterwards even `llama-server --help` (Vulkan device init) hangs as a 1-thread ghost (pid 28484): the driver is wedged; reboot needed.
- Memory picture of the hot arm: Vulkan0 2.58+3.93 GB, Vulkan_Host 0.33+12.71 GB pinned, AND CPU_Mapped 10.99 GB still resident (expert data duplicated: mapped original + host copy). The stock nc28 config pins 14.1 GB Vulkan_Host without trouble, so pinned size alone is not the cause; the duplicated 11 GB mapping is the obvious difference.
- r13_sweep idle-VRAM guard fixed: it slept 4.5 s and read lab.Monitor defaults (0.0 GB / 99 GB). Now waits up to 60 s for a real sample, aborts if none.
- Decision: stop hardware probing of the hot-experts build until the patch is fixed (drop the CPU_Mapped duplicate after the split; handle hot plans in the fit dry run). Every failed probe costs a reboot.

## 2026-12-08 — reboot approved by user
- One-shot HKCU RunOnce `LabResume` -> tools/resume_after_reboot.ps1: starts Orca at next sign-in, waits for runtime ready, then `orca agent send` wakes the lab chat. Log: runs/resume_after_reboot.log. Auto-login is off, so it fires when the user signs in.
- After resume: dispatch Antigravity for the hot-experts patch fix (drop CPU_Mapped duplicate after split; fit dry run).

## 2026-12-08 17:20 — after reboot: r14 fix in, dense requant rq5 rejected
- RunOnce resume did not fire (user started Orca by hand); entry removed. Reboot 13:19, VRAM clean, runner restarted.
- Antigravity r14 (ctx_<id>) root-caused the hot-experts hang: `qwen4exp.cpp:1255` used graph `n_tokens` (2048) instead of `cur->ne[1]` after `crop_before_nextn` on layer 39 -> `GGML_ASSERT` at ggml.c:3875 in sched_reserve (both the fit dry run and -fit off). abort() with 7.3 GB live Vulkan allocations wedged the driver. Fixed + CPU-only parity tests (max logit diff 2.7e-7). CORRECTION to 12:30 entry: CPU_Mapped 10987 MiB is the PLE table (same as stock), not duplicated experts. Build: C:\llm\builds\antigravity-r14-hotexperts (R14-REPORT.md). Expected hot_2416: ~8.9 GB dedicated.
- Dense requant (Extensa idea): tools/requant_types.py pins every tensor to its type except dense targets.
  - rq5 (Q8_0->Q5_K, output Q6_K->Q5_K, attn_qkv_gate Q5_K->Q4_K): -451 MiB on disk, dedicated 10.32 vs 11.07 GB at nc28.
    KLD 0.0629, top-1 89.88%, PPL ratio 1.012 vs saved IQ4_XS logits. Noise floor (unchanged IQ4_XS through the same job): KLD 0.000000, top-1 99.98%. As bad as Q3_K_XL (0.066). REJECTED.
  - rq6 (Q8_0->Q6_K only, -191 MiB) queued (74 quantize, 75 KLD). With hot experts any freed MiB becomes hot experts, so a small trim can still pay.
- Queue: 72 rq5-nc27 speed (value of one more GPU layer), 73 r14 hot sweep (flag_off parity + hot_2416/2816/3072, default -fit).

## 2026-12-08 17:30 — r14 hot-expert sweep: fix works, balanced hot sets REJECTED
| arm | c1 | p4k | p16k | VRAM ded/shared | greedy |
|---|---|---|---|---|---|
| flag_off (nc28) | 23.02 | 309* | 645 | 10.63/12.25 | 6/6 |
| hot_2416 | 17.23 | 487 | 640 | 9.79/13.32 | 0/6 |
| hot_2816 | 17.87 | 493 | 638 | 10.42/12.69 | 0/6 |
| hot_3072 | 17.68 | 496 | 649 | 10.82/12.28 | 0/6 |
(*flag_off 4K = first-request warm-up.) All arms loaded with default -fit: no hang, no ghost. The r14 fix is confirmed.
Absolute decode is ~10% below yesterday (post-reboot apps: other desktop apps); the comparison is within one session.
- Balanced hot sets give all 40 layers a CPU cold path (the 12 GPU-only layers now sync with the CPU every token): -25% decode, flat from 2816 to 3072 -> overhead-bound, not coverage-bound. REJECT.
- rq5 nc27 (quality-rejected weights) decoded 25.3 vs nc28 23.95: one more GPU layer is worth about +5%.
- Next: Antigravity r15 (ctx_<id>, CPU only): hybrid hot sets in layers 0..27 only (keep 28..39 full GPU), budgets 256/384/512, coverage + per-layer overhead analysis, r15_sweep.py.

## 2026-12-08 17:55 — dense requant closed; r16 overlap fix in progress
- rq6 (only Q8_0->Q6_K, 302 tensors, -191 MiB; log shows no other conversion): KLD 0.0403, top-1 91.88%, PPL ratio 1.004 (noise floor 0.000 / 99.98%). Even the mildest dense trim moves the model a lot; the dense Q8_0 tensors (hyper-connection injects, SSM out, shared experts, attention) are sensitive. Backlog item "requantize dense tensors" CLOSED: REJECT. Files in C:\llm\qwen4\UD-IQ4_XS-rq5 / -rq6 can be deleted (~60 GB).
- R15 (Antigravity) hybrid hot sets for layers 0..27: held-out coverage 20.3/26.3/31.3% at 256/384/512 experts. It found a scheduler bug (ggml-backend.cpp:1839,1911): split layers never get the r9_split_before overlap (r14 hot logs: 82 splits/token = 0/40 layers overlapped), so hot_moe+shexp sit on the critical path. Break-even coverage ~41-59% as built, ~15-22% once fixed. Split layers also add ~190-240 MiB compute VRAM, so only hyb_256 fits today.
- R16 (Antigravity, ctx_<id>, CPU only): fix the overlap bug, shrink the compute delta, parity + split-count checks, r16_sweep.py (flag_off, hyb_256, hyb_384).

- 2026-12-08 17:54: job 76 (ledger names best-r5-codeedit / -ngram) ran on the OLD runner code, i.e. the standard 6-prompt panel, NOT the code-edit panel. Code-edit A/B = job 77 with names best-r5-ce / best-r5-ce-ngram (lab.py prompts_file).

## 2026-12-08 18:17 — MTP + ngram-mod: +125% on code edits
- lab.py: optional config key `prompts_file` swaps the bench panel for one run (evals/codeedit-prompts.json: 2 prompts that embed a real ~1-1.8K-token source file and ask for the whole file back with a small edit).
- Code-edit A/B (77): best-r5-ce 27.42 / best-r5-ce-ngram **61.87** / 27.59 -> +124.9% (rename edit 74-77 tok/s, acceptance 0.90, mean draft len 57; docstring edit 35-50 tok/s, acceptance 0.56-0.71). Lossless (target-verified). Harness: ACCEPT?-REPEAT -> repeat queued (79).
- Standard panel (76, old runner code): 25.20 / 24.77 / 25.92 -> -3.1% REJECT on general prompts. Clean re-run queued (80) to see whether that cost is real.
- R16 (Antigravity): overlap fix + compute -439..-587 MiB, CPU parity OK; sweep (78) running: flag_off, hyb_256, hyb_384.

## 2026-12-08 18:24 — r16 hybrid sweep: hot experts CLOSED
| arm | c1 | p4k | p16k | VRAM ded/shared | greedy |
|---|---|---|---|---|---|
| flag_off (nc28) | 23.63 | 317* | 646 | 10.63/12.25 | 6/6 |
| hyb_256 (layers 0..27) | 20.70 | 457 | 607 | 10.85/11.81 | 0/6 |
| hyb_384 | 20.76 | 461 | 610 | 11.05/11.61 | 0/6 |
- Overlap fix halved the penalty (-25% -> -12%), VRAM matched Antigravity's projection (10.84/11.05), but decode is flat from 256 to 384 hot experts: still overhead-bound (extra GET_ROWS/MUL_MAT_ID dispatches per split layer, CPU MUL_MAT_ID setup on all cold experts). Coverage cannot win at the VRAM we have. Backlog item 1 (hot-expert cache, static and dynamic LRFU) CLOSED: REJECT. Builds kept: antigravity-r14/r16-hotexperts.

## 2026-12-08 18:46 — MTP + ngram-mod confirmed: candidate best-r6
- Code-edit repeat (79): 27.51 / **61.41** / 27.67 -> +122.6% (first run +124.9%).
- Standard panel, clean configs (80): best-r5 26.05 / best-r5-ngram 26.13 / 25.99 -> +0.4% NOISE. The -3.1% of job 76 was noise. Prefill 549/708 and VRAM 10.77/12.30 identical.
- So `--spec-type draft-mtp,ngram-mod` costs nothing on general prompts and more than doubles code edits. Queued: 81 gate (120K) vs best-r5 greedy, 82 quality v2 eval. If both pass -> best-r6 + run-qwen4.ps1 + README/Semai.
- 18:52 gate (81) best-r5-ngram: PASS. Greedy 6/6 identical to best-r5's gate reference (gate-antigravity-r10-combined-greedy.json; the --compare name lookup missed it). Needles 3/3 at 64K and 120K, prefill 727/698, decode 25.3/25.0, VRAM 11.06/12.66 GB. Quality v2 eval (82) running.

## 2026-12-08 20:34 — best-r5-ngram quality v2: 37/50 vs best-r5 41/50 -> NOT promoted
- code 13/20 (best-r5 14), math 24/30 (27). Flips: 4 lost (code-v2-06, math 2024II-10, 2025I-07 (hit the 16K cap), 2025II-07), 0 won; sign test p=0.125. 26/50 answers token-identical. Other classic-model runs on v2: 40-41. So likely a small real cost, not noise.
- Mechanism hypothesis: ngram-mod drafts up to 64 tokens are verified in big batches that use the batched (prefill) matmul kernels instead of the decode mat-vec path: systematic numeric change over long reasoning chains. Greedy 256-token gate outputs were identical, so the effect only shows over long generations.
- Test queued (83): drafts capped at 16 (--spec-ngram-mod-n-max 16). If it returns to 40-41 with two-way flips, the capped profile is safe; check its code-edit speed after.
- Until then: best-r5 stays the default. MTP+ngram is a documented opt-in for code editing (+122%).

## 2026-12-08 22:11 — ngram quality: probable ~2-point cost -> opt-in only
- best-r5-ngram16 (drafts <=16): 39/50 (code 14, math 25); lost c06, c07, m2024II-10, m2025II-07; won c05, c20 (p=0.69).
- Fragility table over classic v2 runs: c06, m2024II-10, c05, c20 flip in non-ngram runs too (loop variants). m2025II-07 is right in all 4 non-ngram runs and wrong in both ngram runs. Non-ngram mean 40.75 (40-41), ngram 37 / 39 (mean 38).
- Verdict: not proven, but a probable ~2/50 cost; with the quality-first rule, best-r5 stays the default. MTP+ngram-mod = opt-in profile for code editing (+122% there), caveat documented.

## 2026-12-08 22:50 — user OK for the rest of the backlog
- Branch Q evals queued (quality_eval.py now takes config `eval_body`, merged into each request): 85 `--reasoning-budget 8192` (+forced-answer message), 86 budget 4096, 87 the user's real sampler (temp 1.0/top-p 0.95/top-k 20, seed 42), 88 reasoning_effort=xhigh, 89 reasoning_effort=low (template default is high). Budget flag verified inert below the budget (code-v2-01 identical, 574 tokens).
- GSQ-RCO is public: ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF. Downloaded IQ3_XXS (15.54 GB; experts 12.0 GB vs our 17.2 GB, mostly IQ3_S + IQ2) + ngram table Q8_0 (21.76 GB, linked as shard 2) to C:\llm\gsq. Card: IQ3_XXS = 100.2% of BF16 task avg at reasoning_effort xhigh; includes Qwen's updated (2026-12-07) MTP layer at Q4_K. Speed smokes queued at ncmoe 24/22/20 (85a-c).
- Driver A/B: no known Adrenalin/Vulkan regression or fix for RDNA2 found -> skipped (blind, hard-to-reverse change). DFlash2: already rejected twice. Power plan: done (no gain). HAGS currently OFF (HwSchMode=1): A/B with ON after the evals (needs a reboot).

## 2026-12-09 00:30 — GSQ speed: REJECT for speed; rb8k neutral
- GSQ-RCO IQ3_XXS with best-r5 args: nc24 17.94 (10.66 GB), nc22 18.90 (11.25 GB, p4k 581, p16k 752), nc20 20.89 (11.61 GB, prefill collapsed to 423/454 = spill). best-r5 ~26. CPU dequant of IQ3_S/IQ2 experts is slower than IQ4_XS (same as r7). Quality eval queued (90) at nc22 in case it is a slower-but-better option.
- best-r5-rb8k: 41/50 (code 15, math 26) = best-r5. Mean wall/item 115.6 -> 102.7 s. Median wall not comparable (overlapped the GSQ download).
- best-r5-rb4k: 37/50 (math 23): loses 4 hard math items (2024II-05, 2025I-07, 2025II-05, 2025II-15), wins none; mean wall 74 s. Too tight. rb8k (41/50, worst case capped) is the sweet spot. tools/qcompare.py compares runs vs best-r5.
- best-r5-samp (temp 1.0/top-p 0.95/top-k 20, seed 42): 39/50 (code 14, math 25), 6 lost / 4 won (p=0.75, noise), but median tokens 1272 -> 1792 and median wall 47 -> 65 s. Sampling is not better than greedy here, and slower.
- best-r5-effort-xhigh: 39/50 (5 lost / 3 won, p=0.73, noise); median tokens 1303 vs 1272: effort barely changes behaviour on this set.

## 2026-12-09 05:56 — reasoning_effort=low: 46/50 AND faster
- best-r5-effort-low: **46/50** (code 18, math 28) vs best-r5 41/50 (default effort high). Won 5 (code-v2-01, -05, -15, -20, math 2024I-06), lost 0, p=0.062. Median tokens 1272 -> 920, median wall 47.1 -> 34.2 s (-27%), mean wall 115.6 -> 71.1 s (-38%).
- Mechanism: the template only adds the system line "Reasoning effort is set to low." The model was trained on it; at default "high" it overthinks (several 16K-cap runaways).
- Confirmation queued: 91 v1 set (40 items) with low; 92 abliterated abl-best-r4 with low on v2 (vs 38/50). Server flag `--reasoning-effort low` exists in the build -> one-line change in run-qwen4.ps1 if confirmed.
- 07:45 GSQ-RCO IQ3_XXS nc22: 43/50 (code 16, math 27), 5 won / 3 lost (p=0.73), median wall 54 s (slower decode). Not worth -27% decode. GSQ CLOSED. Caution: 4 of low-effort's 5 wins (c01, c15, c20, m2024I-06) also flip in GSQ and other runs (fragile items); confirmation runs 91/92 decide.
- 07:53 v1 confirmation: best-r5-effort-low 40/40 (all earlier runs 38-39/40), median tokens 318 -> 228, median wall 13.1 -> 8.7 s.
- 08:53 abliterated confirmation: abl-best-r4-effort-low 45/50 (code 17, math 28) vs 38/50; won 8, lost 1 (p=0.039); median wall 79 -> 34 s, mean 177 -> 70 s. CONFIRMED on both models and both sets. New configs best-r6 / abl-best-r5 = + `--reasoning-effort low`; 93 checks that the server flag equals the per-request kwarg (v1 must reproduce 40/40, median 228 tokens).
- 09:05 server flag check (93): best-r6 (server `--reasoning-effort low`, no request kwarg) on v1 = 40/40 with all 40 token counts identical to the per-request run. PROMOTED: best-r6 / abl-best-r5. run-qwen4.ps1 and run-qwen4-abliterated.ps1 now pass `--reasoning-effort low` (backups *.bak-20261209). Decode/prefill unchanged (prompt-side change only).

## 2026-12-09 — best-r6 regression: `--reasoning-effort low` vs `enable_thinking=false`

- HAGS-off baseline (jobs 94a/b) failed with HTTP 500. The Qwen4 chat template raises
  "Conflicting thinking settings: enable_thinking=false with reasoning_effort=low" when a
  client turns thinking off while the server default effort is `low`. vendor_bench (and any
  client sending `chat_template_kwargs.enable_thinking=false`) broke under best-r6/abl-best-r5.
- Fix: `templates/qwen4-effort-default.jinja` = embedded template (identical in both GGUFs,
  saved as `templates/qwen4-original.jinja`) minus that one raise, so thinking-off wins and
  renders effort `off`. `tools/check_template.py` proves every combination the original
  accepts renders byte-identical; the old conflict case renders as plain thinking-off.
- Added `--chat-template-file C:/llm/templates/qwen4-effort-default.jinja` to best-r6,
  abl-best-r5 and both launch scripts. Re-verify: jobs 95a/b/c (speed), 96 (quality v1).
- Re-verify results: speed best-r6 25.48 / 25.62 tok/s (best-r5 yesterday 26.05 / 25.99; VRAM in use +0.14 GB,
  likely ambient), prefill 548 / 710 unchanged; abl-best-r5 26.42. Quality v1 40/40, mean completion 325.95 tokens =
  identical to the run before the template change. HTTP 500 gone. These two best-r6 runs are the HAGS-off baseline.
- Job 96 server pid 9752 became a 1-thread ghost after the eval (holds no VRAM); added to zombies.txt, the HAGS reboot clears it.
- README: 4 charts (tools/readme_charts.py -> Semai/assets/chart-*-{light,dark}.svg), dataviz palette validated both modes.
- Reviewed A-z-i-z-z/qwen4-strata-studio: WebUI on the Strata engine (CUDA). Nothing portable to llama.cpp (sampling =
  our rejected temp-1.0 run; MTP acceptance no better than ours). Lead: Strata ships a Windows rdna2 (gfx1030/1031)
  HIP package, untested on Windows; no Qwen4-on-AMD data. Awaiting user go to trial it. Keep C:\llm\gsq (Strata needs it).
