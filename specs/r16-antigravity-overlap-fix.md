R16 follow-up to your R15 report (accepted). CPU-only again: do NOT run llama-server/llama-bench with the 35B model or any Vulkan job.

1. Fix the r9_split_before bug you found (ggml-backend.cpp:1839 and 1911-1913): check the hot-path nodes only against the
   CPU reads in [c_start, c_end) so ffn_moe_hot_ids enters r9_split_before and hot_moe + shexp overlap cold_moe like
   flag_off's shexp overlap. Keep flag_off (no --hot-experts) bit-identical: the change must not alter graphs without a hot plan.
2. Try to remove or shrink the +190-240 MiB Vulkan0 compute delta of split layers (double-hoisted prefill staging for
   cold experts). Example: skip the double hoist for split layers' cold MUL_MAT_ID during prefill if that is where the
   delta comes from. Report the before/after compute sizes from your CPU mock dry run (hybrid-256 and hybrid-384 plans, ub 2048, ctx 131072, MTP).
3. Verify on your CPU harness: tiny-model numerical parity (hot split vs unsplit, nt=1/2/40) and the split count for
   tg bs=1 (expect 3 splits per split layer, like flag_off's CPU layers).
4. Build to C:\llm\builds\antigravity-r16-hotexperts\ (llama-server.exe + DLLs + hotexperts-r16.patch full diff vs base),
   and write r16_sweep.py there (copy of r15_sweep.py pointed at the r16 exe and its own OUT_JSON/LOG_DIR), arms flag_off, hyb_256, hyb_384
   (drop hyb_384 if your dry run puts it above 11.2 GiB dedicated).
5. Report: R16-REPORT.md with file:line changes, dry-run compute sizes, expected dedicated VRAM per arm, parity results.
No system installs, no AI attribution anywhere.
