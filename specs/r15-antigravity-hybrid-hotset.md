# R15 (Antigravity): hybrid hot set — hot experts only in the CPU layers

## Result that motivates this (r14 sweep, 2026-12-08, same session)
| arm | c1 decode | p4k | p16k | VRAM ded |
|---|---|---|---|---|
| flag_off (`--n-cpu-moe 28`) | 23.02 | 309* | 645 | 10.64 GB |
| hot_2416 (balanced over all 40 layers) | 17.23 | 487 | 640 | 9.79 GB |
| hot_2816 | 17.87 | 493 | 638 | 10.42 GB |
(*first-request warm-up). Balanced hot sets give every one of the 40 layers a CPU cold path, so the 12 layers
that were GPU-only now also wait on the CPU every token. That costs ~25% decode.

## Idea
Keep `--n-cpu-moe 28` semantics (layers 28..39 fully on GPU, no CPU path) and add hot experts ONLY in
layers 0..27 (the CPU-MoE layers), using the VRAM flag_off leaves free (~0.4-0.6 GB of the 11.2 GB budget).
In the r14 patch, layers absent from the hot plan take the normal path (`create_split_moe_exps` returns false),
and explicit `-ot`/`--n-cpu-moe` overrides take precedence over the split — check which of these two
mechanisms gives layers 0..27 a hot/cold split and layers 28..39 full GPU, and whether `--n-cpu-moe 28`
must be dropped (replace it with a hot plan where layers 28..39 are simply absent, if absent layers default to GPU).

## Task (CPU only — NO GPU runs, NO llama-server with the 35B model; a GPU hang costs a reboot)
1. From the Codex r11 routing traces (`C:\llm\builds\codex-r11\*.bin`, metadata in
   `%USERPROFILE%\Documents\GitHub\rx6700xt-inference-lab\runs\codex-r11-route-*.json`,
   analysis in `runs\codex-r11-expert-skew.json` and `runs\codex-r12-hotset-analysis.json`) build per-layer
   decode routing counts. Use the r12 train/test split.
2. Write hot sets for layers 0..27 only, choosing per-layer top experts by decode route count with a global
   greedy (largest marginal routed-weight share first), at budgets of 256, 384 and 512 hot experts
   (expert_bytes 1703936 -> ~0.42/0.62/0.83 GiB). Files: `runs\hotset-hybrid-256.json`, `-384`, `-512`
   (same JSON format as `runs\hotset-balanced-10.5g.json`).
3. For each budget, report held-out weight coverage by genre (chat/code/prose) and projected CPU MB/token
   vs flag_off, like r12 did.
4. Read the r14 code path and confirm (file:line) what the cold/hot split adds per CPU layer per token
   (extra dispatches, syncs, copies) compared to the plain n-cpu-moe layer, so we know the overhead the
   coverage must beat. If the hot path adds a sync per layer that flag_off does not have, say so and
   estimate the break-even coverage.
5. Write `C:\llm\builds\antigravity-r14-hotexperts\r15_sweep.py` (copy of r14_sweep.py) with arms:
   flag_off, hyb_256, hyb_384, hyb_512, using the exact args you determined in step 2's mechanism check.
   Keep the idle VRAM guard and the zombie checks.

## Constraints
- Do not run the sweep; the coordinator queues it. Do not modify the r14 build or other builds.
- No system installs. No AI attribution anywhere.

## Deliverable
The three hot-set files, r15_sweep.py, and a short report `C:\llm\builds\antigravity-r14-hotexperts\R15-REPORT.md`
(coverage table, overhead analysis with file:line, expected VRAM per arm, exact args).
