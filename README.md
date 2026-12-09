<div align="center">

<img src="assets/logo.svg" alt="Semai" width="96" height="96">

# Semai

Faster local inference of **Qwen4-35B-A3B** (MoE, 256 experts, top-8) with llama.cpp on an
**AMD Radeon RX 6700 XT 12 GB** (RDNA2, gfx1031, Vulkan) and a desktop CPU with dual-channel DDR4.

The model does not fit in VRAM, so most routed experts run on the CPU.
Decode is memory-bound on both sides.
A fast model that gives bad answers is useless, so every speed change is also checked for answer quality.

## Speed and quality at a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/chart-gains-dark.svg">
  <img alt="Gain over stock llama.cpp: decode +23% / +42%, prefill 4K +11% / +57%, prefill 16K +154% / +197%" src="assets/chart-gains-light.svg" width="820">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/chart-quality-dark.svg">
  <img alt="Eval v2 score and median answer time: best-r6 46/50 in 34 s, abl-best-r5 45/50 in 34 s" src="assets/chart-quality-light.svg" width="820">
</picture>

| Model | Setup | Decode (tok/s) | Prefill 4K | Prefill 16K | Quality (eval v2) | Median answer |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | stock llama.cpp b12987 | 21.4 | 495 | 280 | 41/50 (82%) | 74.5 s |
| Qwen4-35B-A3B UD-IQ4_XS | best-r5 | 26.4 (+23%) | 547 (+11%) | 710 (+154%) | 41/50 (82%) | 47.1 s |
| Qwen4-35B-A3B UD-IQ4_XS | **best-r6** (best-r5 + low reasoning effort) | **26.4** (+23%) | **547** (+11%) | **710** (+154%) | **46/50** (92%) | **34.2 s** (−54%) |
| Abliterated UD-Q4_K_M | stock llama.cpp b12987 | 18.6 | 306 | 189 | 41/50 (82%)¹ | — |
| Abliterated UD-Q4_K_M | abl-best-r4 | 26.4 (+42%) | 481 (+57%) | 562 (+197%) | 38/50 (76%) | 79.1 s |
| Abliterated UD-Q4_K_M | **abl-best-r5** (abl-best-r4 + low reasoning effort) | **26.4** (+42%) | **481** (+57%) | **562** (+197%) | **45/50** (90%) | **34.4 s** |

**Low reasoning effort is the biggest quality and latency win.** The chat template accepts a reasoning effort
(`xhigh`, `high`, `low`, `off`) and defaults to `high`, which only adds the system line "Reasoning effort is set to high."
At `low` (`llama-server --reasoning-effort low`) the model thinks about 28% less and answers better: classic 41 → 46/50
(5 problems gained, none lost), abliterated 38 → 45/50 (8 gained, 1 lost, sign test p = 0.04), and the saturated
40-item eval v1 goes from 38 to 40/40. At `high` the model overthinks: several answers ran into the 16K-token cap.
`xhigh` changed nothing (39/50, noise). Decode and prefill are unchanged, since only the prompt differs.
One catch: with a server-wide effort set, the stock template rejects any request that turns thinking off
(`enable_thinking: false` raises "Conflicting thinking settings", HTTP 500). The launchers therefore load
`templates/qwen4-effort-default.jinja` with `--chat-template-file`. It is the model's own template minus that one check,
so turning thinking off wins. `tools/check_template.py` shows every request the original accepts renders byte-identical.

Eval v2 has 50 problems: 30 AIME 2024/25 math problems and 20 hard coding tasks. Greedy, thinking on,
16K-token budget. Same score before and after the speed work: stock 41/50 (math 29/30, code 12/20) vs best-r5 41/50 (math 27/30, code 14/20),
within the noise of a 50-item set. The median answer took 74.5 s on the stock build and 47.0 s on best-r5 (37% less time).
Abliterated: stock 41/50 (math 26/30, code 15/20) vs abl-best-r4 38/50 (math 27/30, code 11/20). The 3-point gap is noise:
9 problems flip, 6 one way and 3 the other (sign test p ≈ 0.5). The stock model itself flips code-v2-01 (right in 540 tokens, wrong
in 527) when only two more expert layers move to the CPU, so tiny numeric differences between setups change individual answers.

¹ Measured with `-c 32768` instead of 131072: at the full context the stock abliterated setup runs out of VRAM during long answers.
Every eval prompt plus its 16K answer fits in 32K, so the answers are unaffected, but its answer times are not comparable.

All numbers are at 128K context, 1 client, with the same prompts. Before the work, a 120K-token prompt
crashed with a GPU timeout. Now it completes without spilling into shared memory.

## Progression

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/chart-decode-dark.svg">
  <img alt="Decode tok/s per round: classic 21.4 to 26.4, abliterated 18.6 to 26.4" src="assets/chart-decode-light.svg" width="820">
</picture>

### Qwen4-35B-A3B UD-IQ4_XS

| Round | Change | Decode | Prefill 4K | Prefill 16K | Output vs previous |
|---|---|---:|---:|---:|---|
| baseline | stock build, MTP depth 1, `--n-cpu-moe 32` | 21.4 | 495 | 280 | — |
| r1 | `KMP_BLOCKTIME=1` (OpenMP threads stop spinning) | 22.4 | 497 | 280 | identical |
| r2 | sparse flash-attention for Vulkan (`patches/sparse-fa.patch`) | 22.7 | 496 | 649 | identical |
| r3 | draft KV in q4_0 + small draft ubatch frees ~1.1 GB, so `--n-cpu-moe 28` | 23.3 | 508 | 662 | same weights, small numeric drift |
| r4 | prefill upload/compute overlap (`patches/hwpipe.patch`) | 24.0 | 555 | 724 | identical |
| r5 | decode sync batching + shared-expert overlap, no VRAM spill (`patches/combined.patch`) | **26.4** | 547 | 710 | identical |

### Abliterated UD-Q4_K_M

| Round | Change | Decode | Prefill 4K | Prefill 16K |
|---|---|---:|---:|---:|
| baseline | stock build | 18.6 | 306 | 189 |
| abl-r2 | sparse-FA build + tuned offload | 22.5 | 317 | 366 |
| abl-r3 | draft KV q4_0, `--n-cpu-moe 29`, ubatch 768 | 23.3 | 403 | 472 |
| abl-r4 | combined build, ubatch 1536 | **26.4** | **481** | **562** |

## Quality experiments

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/chart-experiments-dark.svg">
  <img alt="Eval v2 score per quality experiment; only low reasoning effort (46/50) beats the 41/50 reference" src="assets/chart-experiments-light.svg" width="820">
</picture>

| Config | Eval v1 (40, saturated) | Eval v2 (50) | Verdict |
|---|---:|---:|---|
| best-r4 / best-r5 | 38/40 | 41/50 | reference |
| Looped layers 12-27, T=2 | 38/40 | 40/50 | no gain, slower |
| Looped layers 12-27, T=3 | 39/40 | 41/50 | no gain, slower |
| best-r5 + n-gram drafting (`ngram-mod`) | — | 37/50 | probable small cost, opt-in only |
| same, drafts capped at 16 tokens | — | 39/50 | probable small cost, opt-in only |
| **reasoning effort `low`** | **40/40** | **46/50** | **adopted (best-r6)**; median answer −27% |
| reasoning effort `xhigh` | — | 39/50 | noise, no change in length |
| thinking budget 8192 tokens, then forced answer | — | 41/50 | same score, caps runaway answers (mean −11%) |
| thinking budget 4096 tokens | — | 37/50 | too tight: loses 4 hard math problems |
| sampling temp 1.0 / top-p 0.95 / top-k 20 instead of greedy | — | 39/50 | noise, but answers 40% longer |
| GSQ-RCO IQ3_XXS (3.25 bpw, `--n-cpu-moe 22`) | — | 43/50 | noise; decode 18.9 tok/s (−27%): 3-bit experts dequantize slowly on the CPU |

## Opt-in: code-edit profile

Adding n-gram drafting next to MTP (`--spec-type draft-mtp,ngram-mod`) reuses text already in the context.
When the model returns a file with a small edit, most of the answer is copied, and decode goes from **27.4 to 61.4 tok/s (+122%)**.
On general prompts it changes nothing (+0.4%, noise), and VRAM is the same. Greedy output on the 6 gate prompts is identical.
Over long reasoning chains, though, the large draft batches change the numerics: eval v2 scored 37/50 (drafts capped at 16 tokens:
39/50, +43% on code edits) against 40–41 for every other setup of this model. One problem that every other setup solves
fails in both n-gram runs. So it stays an opt-in profile for code editing, not the default.

## Tried and rejected

| Idea | Result |
|---|---|
| Static hot-expert cache (frequent experts of every layer in VRAM, the rest on the CPU) | −25% decode: every layer now waits on the CPU |
| Same, only in the CPU layers, with a scheduler overlap fix | −12% decode, flat from 256 to 384 hot experts: overhead-bound |
| Re-quantize the dense Q8_0 tensors to free VRAM | Q5_K: KLD 0.063, top-1 89.9% (as bad as a 3-bit quant); Q6_K: KLD 0.040 |
| 3-bit quants (IQ3_XXS, Q3_K_XL) to fit more experts on the GPU | slower (CPU dequant cost) and KLD 0.07–0.10 |

## Method

Every change goes through one harness (`lab.py`) holding a single GPU lock.
To be adopted, a candidate must beat **both** controls in a control/candidate/control A/B by at least 2%,
with no other metric more than 3% worse. Gains over 15% are repeated.
Then it must pass a gate: greedy output on 6 prompts, plus needle retrieval at 64K and 120K.
One orchestrating agent plans the work. Coding agents from several vendors build, review and measure it.

## Repository layout

| Path | Contents |
|---|---|
| `patches/` | llama.cpp b12987 patches (apply in order: sparse-fa, combined; hotexperts is under test) |
| `launchers/` | PowerShell launchers in daily use |
| `configs/` | every measured configuration. `best-config.json` points to the current best |
| `PLAN.md` | the main log: state, backlog, every round and verdict, including rejected ideas |
| `THEORY.md` | bandwidth ceilings, projections, routing analysis |
| `logs/agents/` | each agent's own log |
| `*.jsonl` | raw results: ledger, verdicts, gates, quality |
| `lab.py`, `gate.py`, `quality_eval.py`, `evals/` | harness, gates, quality eval and eval sets |

Host details other than the GPU are generalized in this snapshot.

</div>
