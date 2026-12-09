# Qwen4-35B-A3B abliterated (UD-Q4_K_M) on RX 6700 XT (Vulkan) + 32 GB DDR4. OpenAI-compatible API at http://127.0.0.1:8080/v1
# 2026-12-09 abl-best-r5: --reasoning-effort low => hard eval 38 -> 45/50, median answer time 79 -> 34 s.
# 2026-12-06 lab profile abl-best-r4 (rx6700xt-inference-lab): combined build, ncmoe 29, b/ub 1536, draft KV q4_0, draft ubatch 64,
# cache-ram 0. A/B vs the previous abliterated best: decode 23.3/23.8 -> 26.4 tok/s, prefill 4K 401 -> 481, 16K 469 -> 562.
# 120K gate passes, but shared GPU memory reaches ~15.6 GB (WDDM cap 16 GB): keep other GPU-heavy apps closed with long prompts.
$env:KMP_BLOCKTIME = "1"
& "$PSScriptRoot\llama-combined\llama-server.exe" `
  -m "$PSScriptRoot\abliterated\Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf" `
  --mmproj "$PSScriptRoot\qwen4\mmproj-F16.gguf" --no-mmproj-offload `
  --load-mode dio --lazy-mode on --cache-ram 0 `
  -ot "per_layer_token_embd=CPU" -ngl 99 --n-cpu-moe 29 `
  --spec-type draft-mtp --spec-draft-n-max 1 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 64 `
  -c 131072 -fa on --jinja -np 1 -ctk q4_0 -ctv q4_0 -b 1536 -ub 1536 -t 6 `
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 `
  --reasoning on --reasoning-effort low --chat-template-file C:/llm/templates/qwen4-effort-default.jinja --host 127.0.0.1 --port 8080 @args
