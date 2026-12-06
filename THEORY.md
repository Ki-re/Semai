# Qwen4 hybrid inference ceilings

The baseline puts the first 32 blocks' routed experts in host RAM. At a 4K working context, a depth-1 MTP step has a modeled floor of **33.6 ms on the host plus 9.6 ms on the GPU**. That gives **37.04 tok/s for prose** at 1.60 emitted tokens per step and **45.14 tok/s for code** at 1.95. The host accounts for 78% of modeled step time before dispatch, synchronization, sampling and quantized matvec overhead. The prior 14–18 tok/s baseline reaches 38–49% of the prose ceiling or 31–40% of the code ceiling. The three current lab controls returned six-sample c1 medians of 20.31, 21.67 and 21.38 tok/s. That spans 55–58% of the prose ceiling or 45–48% of the code ceiling. [Lab ledger](ledger.jsonl).

## Hardware

| Probe | Result | Interpretation |
|---|---:|---|
| DDR4-2133 dual channel, nominal | 34.13 GB/s | 2,133 MT/s × 8 bytes × 2 channels |
| 512 MiB AVX2 read, 6 threads | **25.57 GB/s** median, 24.97–25.98 | Used for the decode model, matching the server thread count |
| Same read, 12 threads | 27.18 GB/s median, 26.84–27.53 | Host bandwidth reference |
| 256 MiB OpenCL device-to-device copy | **315.34 GB/s** median, 313.34–318.16 | 20 timed copies, counting reads and writes. Proxy for Vulkan streaming reads |
| RX 6700 XT nominal GDDR6 | 384 GB/s | Using the spec changes the 4K baseline ceilings to about 38.6 / 47.0 tok/s |

The locked command was `python lab.py run C:/llm/builds/codex-bw/bandwidth.json` with `LAB_AGENT=codex`. The harness flagged 20% other CPU use because its monitor counts non-llama work, including this probe. It cannot distinguish that work from background load. Routed expert gathers and quantized kernels can realize lower rates than these streaming probes. [Bandwidth log](runs/codex-bandwidth.log), [GPU specifications](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6700-xt.html).

## GGUF weight directory

The two shards contain 912 unique tensors and 32,025,533,952 bytes of tensor payload. Blocks 0–39 are the target (30 GDN and 10 QSA attention blocks). Block 40 is the MTP predictor and uses QSA. All 41 blocks have 256 routed experts, top-8 routing, and one shared expert. Each expert has FFN width 512 and hidden width 2,048.

| Resident component | Exact size |
|---|---:|
| Target routed gate or up, IQ4_XS, each per layer | 142,606,336 B (136 MiB) |
| Target routed down, Q4_K, per layer | 150,994,944 B (144 MiB) |
| Target routed total, every layer 0–39 | 436,207,616 B (416 MiB) each, 17,448,304,640 B in all |
| Target GDN, QSA projections and indexer | 1,110,479,360 B |
| Target shared experts and their gates | 134,021,120 B (3,350,528 B per layer) |
| Target routers, hyper-connections and PLE matrices | 447,283,200 B |
| Final target hyper-connection mixer | 4,489,216 B |
| Target dense total including the final mixer | **1,696,272,896 B** |
| Output matrix, Q6_K (2,048 × 248,320) | **417,177,600 B**, shared by target and MTP |
| MTP-specific nextn projections, norms and mixer | 8,724,480 B |
| MTP block 40, all non-routed weights including nextn | 40,238,080 B |
| MTP routed weights, Q5_K, all three matrices | 184,549,376 B each, 553,648,128 B total |
| Whole MTP block 40 on disk | 593,886,208 B |
| Token embedding lookup, Q5_K | 349,634,560 B resident, 1,408 B/read row |
| Per-layer hashed embedding lookup, IQ4_NL | 11,520,258,048 B resident in host RAM, 16 × 72 B per target token |

Non-routed block sizes are 39,965,440 B for a plain GDN layer, 82,072,320 B for GDN layer 1 with PLE, and 45,071,360 B for a target QSA layer. The MTP draw reads about **474.72 MB of weights** at top-8, including the shared 417.18 MB output matrix. Only the selected embedding rows enter per-token traffic. The multimodal projector is outside this text-path calculation. [Pinned model graph](https://github.com/ggml-org/llama.cpp/blob/ef708d40d/src/models/qwen4exp.cpp).

### KV and recurrent state

- QSA K+V consumes **576 B per layer per token** at q4_0. There are two 256-wide KV heads and q4_0 uses 18 B per 32 values. The indexer allocates **144 B per layer per token** for the raw and pooled 128-wide keys packed in one q4_0 row. The target allocates **7,200 B/token**, or 720 MiB for K/V plus 180 MiB for the indexer at 131,072 cells. The draft context defaults to FP16 K, V and indexer keys even with target q4_0 enabled. It adds **2,560 B/token**, or 256 MiB for K/V plus 64 MiB for the indexer. Combined capacity is **9,760 B/token and 1,220 MiB** at 131,072 cells before other overhead. The smoke server confirmed all four allocations. [Allocation log](runs/codex-layer31-gate-up-vulkan-smoke-server.log).
- The 30 recurrent layers have fixed FP32 state per sequence. One logical plane is **66,158,592 B** with GDN convolution history and the PLE history. The replay-enabled smoke server allocated 66.45 MiB of recurrent buffers. The model budgets one read and one write of the logical plane per verify batch.
- The main QSA path gathers up to 2,048 K/V rows plus up to three tail cells, while the indexer scores one pooled key per four context cells. Allocation grows much faster than the q4_0 reads counted for one step. The estimate omits score/top-k traffic, gather expansion to float intermediates, repeated kernel reads and extra rollback copies. [QSA allocation and pooling](https://github.com/ggml-org/llama.cpp/blob/ef708d40d/src/llama-memory-hybrid-idx.cpp).

## Decode model

With top-8 of 256 experts and R target verification rows, expected routed weights read are stored expert bytes × **u(R) = 1 − (1 − 8/256)^R**. Depth-1 MTP verifies two rows, so u(2) = 63/1024, or 15.75 distinct experts on average under independent routing. Actual overlap between successive tokens can lower traffic. Ordinary decode has u(1) = 1/32.

- **CPU step bytes** = u(R) × routed weight bytes of the first N target layers, plus selected input embedding rows. Add draft routed traffic when N=41.
- **GPU step bytes** = complementary routed traffic + target dense weights + output matrix + QSA and recurrent reads/writes. MTP adds one logits-bearing draft pass and a batched catch-up of its separate KV. The catch-up reads the block's weights again with a two-row expert union and has no output rows. Target and draft each read the same output matrix once. The estimate shares QSA reads across rows within each batch. Charging these reads per row changes the 128K estimate by less than 0.2 tok/s under this traffic model. [MTP process and draft](https://github.com/ggml-org/llama.cpp/blob/ef708d40d/common/speculative.cpp).
- **Emitted tok/s** = accepted length ÷ (CPU step bytes ÷ 25.565 GB/s + GPU step bytes ÷ 315.34 GB/s). Equivalently, divide both traffic totals by accepted length to get bytes per emitted token. At N=32 this is 536.75 MB host plus 1,892.53 MB GPU at 1.60, or 440.41 MB host plus 1,552.84 MB GPU at 1.95. The sum models alternating CPU and GPU stages. Perfect overlap would raise the model to 47.6 / 58.0 tok/s at N=32.

| --n-cpu-moe | Host MB per MTP step | GPU MB per MTP step | Host + GPU ms | No MTP tok/s | Prose 1.60 tok/s | Code 1.95 tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.01 | 3,886.82 | 0.00 + 12.33 | 112.5 | 129.8 | 158.2 |
| 24 | 644.10 | 3,242.74 | 25.19 + 10.28 | 48.4 | 45.1 | 55.0 |
| 28 | 751.45 | 3,135.39 | 29.39 + 9.94 | 44.2 | 40.7 | 49.6 |
| 30 | 805.12 | 3,081.72 | 31.49 + 9.77 | 42.4 | 38.8 | 47.3 |
| 31 | 831.96 | 3,054.88 | 32.54 + 9.69 | 41.5 | 37.9 | 46.2 |
| **32** | **858.79** | **3,028.04** | **33.59 + 9.60** | **40.7** | **37.0** | **45.1** |
| 34 | 912.47 | 2,974.37 | 35.69 + 9.43 | 39.1 | 35.5 | 43.2 |
| 36 | 966.14 | 2,920.69 | 37.79 + 9.26 | 37.7 | 34.0 | 41.4 |
| 40 | 1,073.49 | 2,813.35 | 41.99 + 8.92 | 35.1 | 31.4 | 38.3 |
| 41 | 1,124.85 | 2,761.98 | 44.00 + 8.76 | 35.1 | 30.3 | 37.0 |

The table uses a 4K working context. Using the 10.52 GiB control peak and adding 416 MiB per offloaded block puts N=29 near 11.74 GiB and N=28 near 12.15 GiB if runtime allocations stay fixed. Actual graph reservations and residency need measurement. At N=32 the 16K figures are 37.03 / 45.13 and the 128K estimates are 36.94 / 45.01. Real QSA throughput at long context still needs measurement. Under independent routing, MTP can almost double RAM traffic per target verify step. MTP can still win by reusing experts, amortizing fixed costs and executing verification more efficiently. The table gives memory ceilings, while the actual MTP gain needs a controlled measurement.

The no-MTP llama-bench result at N=32 was 17.66 tok/s for tg128 on 2026-12-05, about 43% of the 40.7 single-row estimate. A server control with MTP disabled measured 18.37 tok/s, about 45% of that estimate. The three MTP control medians were 11–18% higher on these workloads. [Lab ledger](ledger.jsonl). For the 14–18 tok/s prose range, subtracting the modeled 9.6 ms GPU floor leaves enough wall time for about 8–11 GB/s effective host service, including CPU execution and cross-device overhead. The difference from the 25.57 GB/s read probe indicates headroom in the full CPU expert path. Stage-level profiling would be needed to separate DDR4 reads, quantized matvecs and synchronization. [Bench CSV](runs/qwen4-base-bench.log).

### Achieved CPU expert bandwidth on best-r2

The locked round-six smoke counted the routed expert IDs presented to each CPU `MUL_MAT_ID` before execution. Over 60 two-row verifies and 95 post-first emitted tokens, the 32 CPU layers executed 1,920 expert graphs and 5,760 routed matrix operations. The two rows averaged **11.978 distinct experts per layer per verify** out of 16 visits. Each expert across gate, up and down accounts for `416 MiB / 256 = 1,703,936 B`. The measured routes select `39,185,416,192 B / 95 = 412.48 MB` of distinct active weights per emitted token. That is 24.0% below the independent-routing estimate of 542.39 MB/token for this window. [Smoke log](runs/codex-r6-route-bandwidth-smoke.log).

| CPU expert timing | Effective active-weight bandwidth | Deficit vs 25.57 GB/s streaming |
|---|---:|---:|
| Round-five trace, 19.013 ms/token | 21.69 GB/s | 15.2% |
| Round-six paired measurement, 19.248 ms/token | **21.43 GB/s** | **16.2%** |

The paired result is close to the 21.02 GB/s two-row Haswell microbenchmark. The numerator counts distinct encoded weight bytes within each matrix operation. CPU caches can serve repeat reads, and the graph time also includes activation quantization, dot products and thread coordination. The effective rate does not measure DDR bus traffic directly. The earlier 8–11 GB/s estimate included host-side execution and cross-device handoffs in the full decode path. [Routed matvec probe](runs/codex-r1-routed-matvec.log), [Round-six route profile](runs/codex-r6-routes-profile.json).

The gap is below the 20% threshold for CPU tuning in this round. The round-five packet trace found zero GPU packet time overlapping routed CPU graphs. The shared FFN can run on Vulkan once its common input and the CPU route inputs are ready. Timing the up/gate, down and scalar-gate projection groups gives about `34 µs × 32 × 60 / 95 = 0.69 ms/token`. Including elementwise work raises the work available to hide to roughly 0.8–1.0 ms/token. Allowing for the extra submission and join, 0.6–0.9 ms/token saved would improve the 50.01 ms/token control by about **1.2–1.8%**. The next layer's attention consumes the residual formed from both expert branches, so its compute has to wait for the routed result. A prototype would take several engineering days across graph ordering and the GGML scheduler, followed by output and full-context checks. It would need a copy-ready event, separate live CPU staging and a join before the residual can be reused. [Packet-trace analysis](logs/agents/codex.md#round-5--decode-critical-path-on-the-antigravity-hybrid), [Pinned model graph](https://github.com/ggml-org/llama.cpp/blob/ef708d40d/src/models/qwen4exp.cpp), [Pinned scheduler](https://github.com/ggml-org/llama.cpp/blob/ef708d40d/ggml/src/ggml-backend.cpp).

### Projection for DDR4-2933 and DDR4-3200

The best-r2 trace took 50.011 ms per emitted token, including 19.013 ms in routed CPU expert graphs. At 2,133 MT/s the RAM probe measured 25.57 GB/s. The projection scales that rate by `new MT/s / 2133` and holds acceptance, GPU work, submission and transfers fixed. One estimate scales only the 16.13 ms needed to stream the measured 412.48 MB/token at 25.57 GB/s. The more optimistic estimate scales the whole 19.013 ms CPU expert interval. For either estimate, `T(new) = 50.011 − scaled_CPU_ms × (1 − 2133 / new_rate)`. The best-r2 c1 column applies the resulting speed ratio to the measured 22.66 tok/s six-prompt median.

| DDR4 rate | Projected RAM read | Projected trace tok/s | Projected best-r2 c1 tok/s | Change |
|---|---:|---:|---:|---:|
| 2133 MT/s | 25.57 GB/s measured | 20.00 measured | 22.66 measured | — |
| 2933 MT/s | 35.16 GB/s | 21.92–22.31 | **24.85–25.28** | **+9.6–11.6%** |
| 3200 MT/s | 38.36 GB/s | 22.41–22.90 | **25.39–25.95** | **+12.1–14.5%** |

Windows reports four 4 DDR4-2133 DIMMs on the the board vendor the motherboard. the DIMM vendor lists both the tested and SPD speed as 2133 MT/s for this exact part. Either higher rate would exceed the DIMMs' rating, and 3200 MT/s also exceeds AMD's 2933 MT/s the host CPU specification. The projections assume the machine can sustain the higher bandwidth with stable memory and similar timings. They do not model changes in fabric speed, latency, or driver behavior. [the DIMM vendor DIMM specification](<link removed>), [AMD CPU specification](<link removed>).

## Prefill

Counting active matrix dimensions gives 5.62 GFLOP/row for target linears, or 5.82 with the outputless MTP catch-up. The target LM head is amortized across the prompt. Add about 0.096 GFLOP/row for GDN and PLE convolution, plus QSA attention and pooled indexer scoring. For prompt length L the average causal QSA key count is L/2 up to 2,048, then about 2,048 − 2,048²/(2L). The average number of scored pooled keys is L/8 per QSA layer. The server estimates are **6.20 GFLOP/row at 4K** and **6.28 at 16K**.

Vulkan can offload host-weight operations for large batches. A 2,048-token microbatch touches essentially all experts under the independent-routing model. Charging one copy of the 32 host layers' routed tensors per microbatch gives **6.816 MB/token** of host-to-device traffic (13.96 GB per full microbatch). PCIe 3.0 ×16 has a 15.75 GB/s one-way signaling ceiling after line coding. Actual transfer volume depends on routing imbalance, graph splits and staging. [Pinned Vulkan backend](https://github.com/ggml-org/llama.cpp/blob/ef708d40d/ggml/src/ggml-vulkan/ggml-vulkan.cpp), [expert-copy scheduler](https://github.com/ggml-org/llama.cpp/blob/ef708d40d/src/llama-context.cpp), [CPU specifications](<link removed>).

A second locked OpenCL probe measured **6.65 TFLOP/s** for a tiled 4096³ FP32 GEMM (five timed samples, 6.55–6.65) and **7.39 GB/s** for blocking 64 MiB host-to-device writes (six timed samples, 7.10–7.52). The GEMM checked three output elements. The upload uses a pageable host array, so it includes staging costs that can differ from llama.cpp's Vulkan_Host path. The harness flagged 14.0% other CPU use, including the probe. [Prefill hardware log](runs/codex-prefill-hardware.log).

| Server prompt | FP32 compute only, spec / measured | Serial at 50% FP32 spec and PCIe spec | Serial at measured upload and full / half measured GEMM |
|---|---:|---:|---:|
| 4K | 2,131 / 1,073 tok/s | 729 tok/s | **539 / 359 tok/s** |
| 16K | 2,102 / 1,058 tok/s | 722 tok/s | **536 / 356 tok/s** |
| 128K | 2,043 / 1,028 tok/s | 708 tok/s | **528 / 349 tok/s** |

The GPU advertises 26.43 TFLOP/s in FP16 vector arithmetic. The table uses FP32 as the compute reference for mixed quantized kernels. Their actual throughput depends on dequantization, integer dots, grouping and GEMM efficiency. The bench at N=32 measured 568.89 pp2048 without MTP. Server TTFT-based prefill includes the draft catch-up, first-token latency and request overhead. The three server controls measured 376.8–496.0 tok/s over 2,810 evaluated tokens and 276.9–280.3 tok/s over 10,856. Compare server and bench within their respective harnesses. [Lab ledger](ledger.jsonl).

## Ranked experiments

1. **Place one full routed layer on Vulkan.** [codex-ncmoe31.json](configs/proposed/codex-ncmoe31.json) changes N from 32 to 31. Costs 416 MiB of static Vulkan weights and removes 26.84 MB of expected RAM reads per two-row verify. The model gives +2.28% decode before scheduler effects. It also removes that block's CPU expert stage and potential prefill uploads. Choose this when the 128K server has the VRAM headroom.
2. **Place the gate/up pair of block 31 on Vulkan.** [codex-layer31-gate-up-vulkan.json](configs/proposed/codex-layer31-gate-up-vulkan.json) extends the existing -ot value with a first-match Vulkan0 override. It costs 272 MiB of static Vulkan weights, keeps the paired projections together and removes 17.55 MB of expected RAM reads per two-row verify. The model gives +1.48% decode before scheduler effects. The down weights remain host-resident, so short decode still passes the gated intermediate across the backend boundary.

The MTP server controls peaked at 10.52 GiB dedicated, versus 8.36 GiB for the no-MTP control. The 2.16 GiB difference includes runtime allocations in addition to the 566 MiB of MTP block weights and 320 MiB of MTP KV. Both proposals preserve quantization, KV types, batch sizes and the 128K allocation. Backend placement may change rounding, so greedy equivalence and long-context stability need separate validation. The predicted gains are small against lab variance. A 384 MiB dynamic cache would hold about 236 complete trunk expert slots for 8,192 possible host slots. Under uniform routing its hit rate would be around 2.9%. With default CPU miss share of zero the miss path would upload weights. Even at peak PCIe bandwidth, roughly 38% hits would be needed to beat the 25.57 GB/s RAM term before counting cache and synchronization costs. Static placement is the first test.

### Smoke tests

Both candidates loaded with a 131,072-token context allocation and completed the same 384-token prompt with 32 generated tokens. Both returned the same sampled greedy text. The 3 s adapter monitor recorded 10.51 GiB dedicated / 14.25 GiB shared for ncmoe31 and 10.50 GiB dedicated / 14.25 GiB shared for the gate/up override. The gate/up debug log confirmed the two 136 MiB weights on Vulkan0 and the down matrix on Vulkan_Host. The same run logged 13,373.44 MiB of Vulkan_Host model buffers, which explains most of its shared adapter usage. These short tests confirm startup, placement and decode. Formal speed A/B, a matched comparison of shared-memory trends, full-context retrieval and base-versus-candidate greedy equivalence remain separate checks. [ncmoe31 smoke](runs/codex-ncmoe31-smoke.log), [gate/up smoke](runs/codex-layer31-gate-up-vulkan-smoke.log), [placement log](runs/codex-layer31-gate-up-vulkan-smoke-server.log).

The local metadata reader and adaptation of the skill's calculator are in `C:/llm/builds/codex-bw/catalog.py` and `C:/llm/builds/codex-bw/ceiling_hybrid.py`. The reader uses gguf 0.19.0 and touches only fields and tensor directory metadata through memory mapping.


## Expert routing skew on best-r4

The locked trace covers 18 requests, 16,830 evaluated prompt tokens and 20,701 emitted tokens (6,877 chat, 6,912 code, 6,912 prose). All 40 target layers supplied eight router IDs for each input row. The target processed 24,329 post-prompt rows in 12,169 complete verification groups. Decode route counts include speculative verification rows, including drafts that the target rejected. The first evaluated prompt rows of each request form the prefill sample. [Per-request trace summary](runs/codex-r11-expert-skew.json).

The tracer reads each router tensor at its evaluation boundary, which changes Vulkan graph splitting. A 128-token greedy smoke matched the uninstrumented server through token 102 and diverged at token 103. A CPU-only trace preserved greedy parity without changing graph boundaries. Its top-52 sets across the first 40 verifies had median Jaccard 0.91 with the full tracer across the first 28 layers on that prompt. This supports the pooled ranking on one comparison. The latency projection uses the uninstrumented best-r4 throughput. [Capture smoke](runs/codex-r11-route-smoke.json), [CPU-only comparison](runs/codex-r11-route-crosscheck-compare.json).

The top 10%, 20%, 30% and 50% columns use 26, 52, 77 and 128 experts. Each Jaccard score is intersection divided by union for the top 52 IDs. Prompt compares individual requests, genre compares pooled chat, code and prose, and time compares the first and second halves of requests in collection order. Within compares the two decode halves of each request. The prompt, genre and within columns use median pair scores. Chance overlap for independent top-52 sets is about 0.11.

| Target layer | Decode top 10/20/30/50% share | Prefill top 10/20/30/50% share | Decode Jaccard prompt/genre/time/within | Prefill Jaccard prompt/genre/time |
|---:|---:|---:|---:|---:|
| 00 | 31.2/50.5/63.7/82.5 | 27.1/45.5/59.5/80.8 | 0.33/0.07/0.86/0.76 | 0.39/0.09/0.68 |
| 01 | 37.8/57.6/71.5/88.4 | 33.8/51.7/65.5/84.5 | 0.35/0.05/0.79/0.70 | 0.33/0.11/0.60 |
| 02 | 38.8/59.3/72.6/88.5 | 33.3/51.5/65.4/85.1 | 0.41/0.07/0.89/0.73 | 0.35/0.11/0.68 |
| 03 | 48.2/67.8/79.2/92.6 | 35.6/55.6/69.8/87.6 | 0.35/0.07/0.70/0.82 | 0.42/0.08/0.60 |
| 04 | 37.8/58.8/73.1/90.0 | 33.4/52.7/66.9/85.5 | 0.44/0.09/0.73/0.76 | 0.33/0.09/0.68 |
| 05 | 41.1/63.2/76.4/91.2 | 35.2/53.8/67.5/86.4 | 0.42/0.14/0.79/0.78 | 0.33/0.09/0.60 |
| 06 | 41.3/60.9/73.8/90.7 | 39.7/59.8/72.7/89.1 | 0.30/0.04/0.49/0.66 | 0.27/0.07/0.55 |
| 07 | 38.9/59.6/73.5/89.5 | 43.7/63.1/74.8/89.7 | 0.28/0.06/0.53/0.69 | 0.24/0.14/0.62 |
| 08 | 39.2/59.1/72.4/89.0 | 35.4/54.8/68.0/86.0 | 0.32/0.07/0.65/0.68 | 0.30/0.11/0.62 |
| 09 | 41.2/60.5/74.3/91.3 | 34.7/53.7/67.9/87.0 | 0.39/0.03/0.62/0.69 | 0.35/0.09/0.65 |
| 10 | 44.7/64.8/77.4/92.6 | 40.3/59.4/72.4/89.6 | 0.27/0.07/0.65/0.68 | 0.27/0.07/0.58 |
| 11 | 43.3/63.9/77.4/92.3 | 36.3/54.7/68.2/86.8 | 0.32/0.11/0.70/0.65 | 0.30/0.06/0.62 |
| 12 | 42.3/62.8/77.0/92.9 | 38.0/56.2/68.9/86.5 | 0.37/0.08/0.76/0.70 | 0.35/0.13/0.68 |
| 13 | 42.6/61.8/74.7/91.6 | 38.1/56.2/68.0/85.2 | 0.39/0.06/0.76/0.69 | 0.32/0.22/0.76 |
| 14 | 32.7/50.7/63.8/82.5 | 27.7/44.4/57.3/77.3 | 0.33/0.04/0.73/0.68 | 0.30/0.11/0.65 |
| 15 | 40.9/61.5/75.0/90.6 | 39.2/59.2/72.5/88.0 | 0.22/0.06/0.60/0.64 | 0.27/0.13/0.60 |
| 16 | 44.6/65.3/77.6/91.7 | 40.9/59.2/71.6/88.0 | 0.27/0.07/0.73/0.65 | 0.35/0.11/0.60 |
| 17 | 50.1/66.8/77.5/91.8 | 45.8/65.9/78.0/92.3 | 0.27/0.08/0.76/0.62 | 0.46/0.25/0.76 |
| 18 | 36.0/55.1/68.4/86.4 | 38.9/55.0/67.0/84.7 | 0.51/0.05/0.86/0.73 | 0.39/0.22/0.68 |
| 19 | 41.7/64.3/79.2/93.3 | 41.2/59.5/72.7/89.9 | 0.18/0.05/0.51/0.66 | 0.27/0.14/0.49 |
| 20 | 42.7/63.6/77.1/92.0 | 39.5/58.5/71.9/88.7 | 0.22/0.02/0.51/0.68 | 0.27/0.13/0.51 |
| 21 | 42.4/61.7/74.0/89.8 | 35.7/54.8/68.2/85.6 | 0.25/0.02/0.70/0.62 | 0.32/0.14/0.73 |
| 22 | 43.8/61.8/74.8/90.9 | 48.1/66.2/77.0/91.3 | 0.41/0.06/0.70/0.66 | 0.41/0.32/0.82 |
| 23 | 48.8/65.0/76.1/90.1 | 49.3/69.8/81.1/94.2 | 0.32/0.05/0.73/0.68 | 0.44/0.39/0.82 |
| 24 | 44.5/65.8/78.7/93.1 | 40.3/57.9/70.4/87.8 | 0.27/0.05/0.65/0.66 | 0.25/0.13/0.53 |
| 25 | 44.2/63.8/76.6/91.7 | 41.3/59.4/70.7/86.9 | 0.30/0.06/0.60/0.68 | 0.35/0.20/0.73 |
| 26 | 40.9/61.7/76.2/92.0 | 44.8/65.9/77.6/92.2 | 0.49/0.05/0.76/0.75 | 0.42/0.39/0.82 |
| 27 | 47.3/67.6/79.3/91.5 | 37.6/56.8/69.8/87.2 | 0.27/0.05/0.60/0.66 | 0.30/0.22/0.53 |
| 28 | 46.5/68.4/81.3/94.2 | 38.8/58.9/71.5/89.5 | 0.44/0.07/0.73/0.75 | 0.32/0.25/0.70 |
| 29 | 48.6/69.0/80.6/93.5 | 44.1/64.5/76.4/92.1 | 0.41/0.06/0.73/0.78 | 0.42/0.32/0.76 |
| 30 | 47.7/68.9/81.1/93.4 | 37.6/57.0/70.9/88.4 | 0.41/0.08/0.68/0.75 | 0.39/0.22/0.62 |
| 31 | 48.4/69.5/80.7/93.3 | 36.6/56.3/69.8/87.8 | 0.28/0.07/0.62/0.68 | 0.28/0.20/0.65 |
| 32 | 52.1/72.9/83.7/94.1 | 36.7/58.0/72.0/89.6 | 0.33/0.08/0.68/0.72 | 0.35/0.24/0.60 |
| 33 | 49.8/71.2/82.5/93.6 | 35.5/55.1/69.5/87.2 | 0.35/0.13/0.76/0.70 | 0.37/0.21/0.53 |
| 34 | 52.6/70.5/81.1/92.5 | 40.6/60.4/74.0/90.5 | 0.37/0.07/0.68/0.70 | 0.39/0.30/0.70 |
| 35 | 49.8/68.8/81.3/92.9 | 39.2/58.6/72.1/90.3 | 0.44/0.13/0.70/0.79 | 0.41/0.24/0.73 |
| 36 | 51.7/69.8/80.1/91.9 | 44.5/62.7/75.1/90.8 | 0.44/0.09/0.79/0.73 | 0.41/0.42/0.65 |
| 37 | 50.4/71.1/83.0/93.9 | 55.0/72.8/83.3/94.2 | 0.51/0.16/0.73/0.78 | 0.51/0.44/0.76 |
| 38 | 45.7/63.5/75.4/90.3 | 44.4/64.0/77.0/92.5 | 0.46/0.09/0.73/0.72 | 0.49/0.39/0.82 |
| 39 | 40.8/60.9/73.0/88.9 | 46.3/64.0/75.5/90.9 | 0.49/0.05/0.79/0.79 | 0.53/0.39/0.73 |

The median layer's top-52 set serves **63.7% of decode routes** and **58.2% of prefill routes**. Across layers, the median top-52 Jaccard is **0.35** between individual decode prompts, **0.07** across genres, **0.72** between the early and late request halves and **0.70** within requests. Prefill-to-decode overlap is **0.25**. The median decode overlap is 0.55 for chat/prose, 0.06 for chat/code and 0.05 for code/prose. A hot set learned from a prose-heavy workload will cover different experts in code.

MTP layer 40 has top 10/20/30/50% shares of 29.5/46.5/60.1/80.6% before the first target verify and 32.7/53.4/68.1/86.7% from the first target verify onward. These windows include draft catch-up work. The placement estimate leaves this head resident.

### Held-out placement estimate

Use the observed 11.54 GiB best-r4 peak minus 12 fully resident target layers at 416 MiB each to reserve 6.665 GiB for dense weights, MTP, KV, scratch and other adapter allocations. A 10.5 GiB peak places about 2,416 complete experts of 1,703,936 B each in the remaining budget. Rank layer/expert pairs by how often they appear in a unique verification group in the first 9 requests. Evaluate that fixed set on the remaining 9 requests and 10,359 post-first emitted tokens. This counts encoded weights once per expert per target verify. It does not measure DDR bus traffic.

| Peak cap | Hot experts | Held-out routed bytes resident | CPU expert MB per emitted token | Projected tok/s at +0 / +2 / +4 ms overhead |
|---|---:|---:|---:|---:|
| 10.5 GiB | 2,416 | 64.9% | 347.8 to 175.4 | 29.19/27.58/26.14 |
| 10.5 GB decimal | 1,962 | 58.1% | 347.8 to 209.2 | 27.99/26.51/25.17 |

In the held-out requests, the 10.5 GiB set covers 73.9% of chat routed bytes, 41.8% of code routed bytes and 75.6% of prose routed bytes. The matching CPU weights per emitted token are 362.3 to 134.9 MB for chat, 319.7 to 267.2 MB for code and 361.6 to 126.9 MB for prose. The time split has two chat, three code and four prose requests in the holdout.

The 10.5 GiB placement changes the modeled memory service time by **-7.50 ms/token** using 21.43 GB/s effective routed CPU service and 315.34 GB/s measured GPU copy bandwidth. Apply that change to the uninstrumented 23.95 tok/s best-r4 control, then charge extra copies, launches and joins. The +2 and +4 ms columns illustrate overhead sensitivity. Fixed GPU allocation, decode bandwidth and MTP acceptance are assumptions. The estimate does not include a placement implementation or full-context qualification. [Best-r4 control](verdicts.jsonl), [Selected IDs and full statistics](runs/codex-r11-expert-skew.json).


### Balanced static and prefill-based placement

Reuse the chronological split above. For each of chat, code and prose, divide the training histogram of unique expert uses per verification group by its own total. Average the three histograms and rank all target layer/expert pairs by that score. The first nine requests contain four chat, three code and two prose samples. The last nine contain two chat, three code and four prose samples. The earlier count-weighted policy ranks by raw totals. Both policies use the 6.665 GiB reserve and 1,703,936 B per complete expert above. The exported sets cover layers 0–39 and leave MTP layer 40 resident.

| Cap | Placement | Experts | Chat coverage | Code coverage | Prose coverage | Equal-genre mean | Pooled coverage | CPU expert MB per emitted token | Projected tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10.5 GiB | Count-weighted | 2,416 | 73.87% | 41.78% | 75.64% | 63.76% | 64.85% | 175.4 | 29.19 |
| 10.5 GiB | Balanced | 2,416 | 71.44% | 44.45% | 76.16% | 64.02% | 65.36% | 172.9 | 29.29 |
| 10.0 GiB | Count-weighted | 2,101 | 69.46% | 35.64% | 72.03% | 59.05% | 60.29% | 198.2 | 28.37 |
| 10.0 GiB | Balanced | 2,101 | 66.59% | 38.85% | 72.66% | 59.37% | 60.90% | 195.1 | 28.48 |

At 10.5 GiB, balancing gains 2.67 percentage points of code coverage and gives up 2.43 points of chat coverage. The set still covers less than half of code's routed weight bytes. The 10.0 GiB list is a strict subset and buys 0.5 GiB of memory margin at a modeled cost of 0.81 tok/s before new scheduler costs. [10.5 GiB hot set](runs/hotset-balanced-10.5g.json), [10.0 GiB hot set](runs/hotset-balanced-10.0g.json).

For each held-out request, replay selecting a fresh hot set from its target prefill histogram, or from a fixed blend of 75% balanced training score and 25% normalized prompt score. Score only the subsequent decode routes. Assume every request starts with the balanced set and only uploads additions. Transfer time uses an optimistic 12.5 GiB/s and the original host and GPU bandwidth model. Graph rebuilds, binding updates, evictions, synchronization and restoring the static set would cost additional time.

| Cap | Selection | Chat coverage | Code coverage | Prose coverage | Pooled coverage | CPU expert MB per emitted token | Mean upload per request | Projected tok/s after transfer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10.5 GiB | Prompt only | 50.69% | 52.85% | 60.51% | 55.91% | 220.1 | 2,513 MiB | 27.50 |
| 10.5 GiB | 25% prompt blend | 71.27% | 48.83% | 79.32% | 68.13% | 159.1 | 687 MiB | 29.77 |
| 10.0 GiB | Prompt only | 45.75% | 48.40% | 55.94% | 51.29% | 243.1 | 2,299 MiB | 26.77 |
| 10.0 GiB | 25% prompt blend | 66.96% | 43.35% | 75.78% | 63.81% | 180.6 | 616 MiB | 28.97 |

Prompt-only placement falls about 6% below static at both caps. The blend projects about 1.7% above static at 10.5 GiB for these approximately 1,150-token completions. It adds about 54 ms of transfer per request at that cap and saves about 0.60 ms per emitted token before the transfer. Break-even is about 90 emitted tokens at that average transfer volume, even with zero rebinding and synchronization costs. Using the future decode routes to pick each set after the fact gives a 33.37 tok/s upper bound after estimated transfer at 10.5 GiB. The prefill-only and blended results use routes available before decode. The held-out sample has only nine requests, and none of these rates measure a placement implementation. [Per-genre results and assumptions](runs/codex-r12-hotset-analysis.json).
