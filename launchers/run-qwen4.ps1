# Qwen4-35B-A3B on RX 6700 XT (Vulkan) + 32 GB DDR4. OpenAI-compatible API at http://127.0.0.1:8080/v1
# Tuned 2026-12-04: --load-mode dio (2.5x prefill vs mmap) + MTP self-speculation depth 1
# (+35% gen vs no MTP in same-run A/B; needs ~2 GB VRAM headroom, hence --n-cpu-moe 32 and 128K ctx).
# No-MTP alternative for full 262K ctx: drop the --spec-* flags, use --n-cpu-moe 28 -c 262144.
# Tested worse: ROCm (lemonade gfx103X) 7.6 tok/s, IQ4_NL ~same, MTP depth 2 (slower on prose + open crash bug #33673),
# --n-cpu-moe 30 with MTP (VRAM full), mmap+mlock (hangs the PC).
# If dedicated VRAM hits 12 GB (Task Manager), raise --n-cpu-moe or lower -c.
# 2026-12-05 lab (rx6700xt-inference-lab best-r2): sparse-FA ggml-vulkan.dll => prefill 16K 280->649 tok/s, 64K 106->684,
# 120K prompts no longer hit the 2 s GPU timeout; KMP_BLOCKTIME=1 => +5.8% decode. Old build: .\llama\
# 2026-12-05 best-r3: draft KV q4_0 + draft ubatch 256 frees ~1.1 GB VRAM -> --n-cpu-moe 28 (+4.1% decode, 23.3 tok/s).
# 2026-12-05 best-r4: hwpipe build (CPU/GPU overlap in prefill) => prefill 4K +10%, 16K 724 tok/s; greedy identical.
# 2026-12-09 best-r6: --reasoning-effort low (template default is high) => hard eval 41 -> 46/50, median answer time -27%.
# Per request you can still send chat_template_kwargs {"reasoning_effort": "high"|"xhigh"} for problems that need long thinking.
$env:KMP_BLOCKTIME = "1"
# 2026-12-06 best-r5: combined build (prefill overlap without spill + decode overlap + review fixes) => ~26 tok/s decode, 11.1 GB VRAM.
# 2026-12-08 opt-in code-edit profile: --spec-type draft-mtp,ngram-mod => returning a file with small edits 27 -> 61 tok/s
# (+122%), general prompts unchanged, same VRAM. Probable small quality cost on long reasoning (37/50 vs 41/50 on the hard set);
# middle ground: add --spec-ngram-mod-n-max 16 --spec-ngram-mod-n-min 4 (+43%, 39/50). Default below stays MTP-only.
& "$PSScriptRoot\llama-combined\llama-server.exe" `
  -m "$PSScriptRoot\qwen4\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" `
  --mmproj "$PSScriptRoot\qwen4\mmproj-F16.gguf" --no-mmproj-offload `
  --load-mode dio --lazy-mode on --cache-ram 2048 `
  -ot "per_layer_token_embd=CPU" -ngl 99 --n-cpu-moe 28 `
  --spec-type draft-mtp --spec-draft-n-max 1 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 256 `
  -c 131072 -fa on --jinja -np 1 -ctk q4_0 -ctv q4_0 -b 2048 -ub 2048 -t 6 `
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 `
  --reasoning on --reasoning-effort low --chat-template-file C:/llm/templates/qwen4-effort-default.jinja --host 127.0.0.1 --port 8080 @args
