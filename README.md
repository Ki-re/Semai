<img src="assets/logo-wordmark.svg" alt="Semai" height="64">

# Semai

Speeding up local inference of Qwen4-35B-A3B (MoE, 256 experts, top-8) with llama.cpp on an
**AMD Radeon RX 6700 XT 12 GB** (RDNA2, gfx1031, Vulkan) plus a desktop CPU with dual-channel DDR4.
The model does not fit in VRAM, so most routed experts run on the CPU. Decode is memory-bound on
both sides.

This repo is a sanitized snapshot of a private lab notebook. One orchestrating agent plans the
work, and coding agents from several vendors build and measure it. Every change goes through the
same harness (`lab.py`) on one GPU lock and must pass a control/candidate/control A/B and a
quality gate.

## Results so far (Qwen4-35B-A3B UD-IQ4_XS, 128K context)

| | Baseline (stock llama.cpp b12987) | Now (`configs/best-r5.json`) |
|---|---:|---:|
| Decode, 1 client | 21.4 tok/s | 26.4 tok/s |
| Prefill, 4K prompt | 495 tok/s | ~547 tok/s |
| Prefill, 16K prompt | 280 tok/s | ~710 tok/s |
| Prefill, 64K prompt | ~82 tok/s | ~730 tok/s |
| 120K prompt | crashed (GPU timeout) | works, no shared-memory spill |

The abliterated Q4_K_M variant went from 18.6 to 26.4 tok/s decode.

## What changed

- `patches/sparse-fa.patch`: sparse flash-attention path for Vulkan. It fixes the long-prompt
  GPU timeout and gives most of the prefill gain.
- `patches/hwpipe.patch`: overlaps host-weight upload with compute during prefill.
- `patches/r9-decode-overlap.patch`: batches syncs and overlaps the shared expert during decode.
- `patches/combined.patch`: the two overlaps together, with review fixes and no VRAM spill.
- Runtime flags: MTP self-speculation depth 1, draft KV in q4_0, `--spec-draft-n-ubatch 256`
  (frees ~1.1 GB VRAM, so two more expert layers fit on the GPU), `KMP_BLOCKTIME=1`.
- `launchers/`: the PowerShell launchers in daily use.

Being tested: `patches/hotexperts.patch`, a static hot-expert VRAM cache. Route statistics show
that the top 20% of experts in the median layer carry 63.7% of decode routes. Rejected
experiments are kept in `PLAN.md` with their numbers.

## Layout

- `PLAN.md`: the main log. It holds the state, the backlog, every round and every verdict.
- `THEORY.md`: bandwidth ceilings, projections and routing analysis.
- `logs/agents/*.md`: each agent's own log.
- `configs/`: every measured configuration. `best-config.json` points to the current best.
- `ledger.jsonl`, `verdicts.jsonl`, `gates.jsonl`, `quality.jsonl`: raw results.
- `lab.py` (harness, A/B, queue runner), `gate.py` (greedy and needle gates),
  `quality_eval.py` (Branch Q accuracy eval), `evals/` (eval sets).

Host details other than the GPU are generalized in this snapshot.
