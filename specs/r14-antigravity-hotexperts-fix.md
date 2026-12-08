# R14 (Antigravity): make the --hot-experts build load safely

You wrote `C:\llm\builds\antigravity-r13-hotexperts\hotexperts.patch` (round 13; static hot/cold MoE expert split,
hot experts on Vulkan0, cold on host). Rebuild its source tree (base + `C:\llm\llama-combined\combined.patch` +
`hotexperts.patch`) if your old tree is gone. Output build dir: `C:\llm\builds\antigravity-r14-hotexperts\`.

## Observed failures (RX 6700 XT 12 GB, Windows 11, Vulkan, 32 GB RAM; logs in `C:\llm\builds\antigravity-r13-hotexperts\sweep_logs\hot_2416.log`)
1. Without `-fit off`: hangs inside `common_fit` dry run ("getting device memory data").
2. With `-fit off` (2026-12-08): split succeeds at 0:38 ("2416 hot experts (3926 MiB on Vulkan0), 7824 cold (12714 MiB on Vulkan_Host)"),
   then hangs at `sched_reserve` (0:48) and never becomes healthy. The process ends up stuck in the driver
   (1 thread, unkillable, 7.3 GB VRAM held) and afterwards every Vulkan init on the machine hangs. Only a reboot clears it.
3. Buffers at load: Vulkan0 2582+3926 MiB, Vulkan_Host 333+12714 MiB, **CPU_Mapped 10987 MiB still resident**.
   The stock `--n-cpu-moe 28` config pins 14.1 GB Vulkan_Host and works fine, so the duplicated ~11 GB of
   expert data (mapped original + split copy) is the prime suspect, together with whatever sched_reserve allocates
   for the hot/cold graph.

## Task
- Find the root cause by reading code (NOT by running the GPU). Fix it:
  a. Do not keep the original full expert tensors resident after the split (no CPU_Mapped duplicate; with
     `--load-mode dio` there should be no mapping at all for split tensors).
  b. Make the `common_fit` dry run handle hot plans (or skip hot-split tensors there) so `-fit` default works.
  c. Check `sched_reserve`: what the hot/cold graph reserves per backend (worst-case ubatch 2048, ctx 131072,
     MTP draft), and that nothing allocates beyond VRAM/WDDM shared cap (16 GB). Print the reserved sizes in the log.
- Add a CPU-only or tiny-model check if possible (e.g. a small MoE GGUF, `-ngl 0` paths, or unit-level dry run)
  that exercises the split code without the 35B model.

## Hard constraints
- **Do NOT launch llama-server/llama-bench with the 35B model or any Vulkan GPU job.** A hang costs a reboot.
  The coordinator runs all GPU tests through the lab queue after reviewing your fix.
- Do not touch `C:\llm\builds\antigravity-r13-hotexperts\` or other builds; write only the new build dir and your source tree.
- No system installs, no driver changes. No AI attribution in any commit or file.

## Deliverable
- `C:\llm\builds\antigravity-r14-hotexperts\` with llama-server.exe + DLLs and `hotexperts-r14.patch` (full diff vs base).
- A short report: root cause (file:line evidence), what changed, expected buffer sizes for hot_2416 at ctx 131072
  (Vulkan0 / Vulkan_Host / CPU), and the exact args the coordinator should queue for the first GPU probe.
