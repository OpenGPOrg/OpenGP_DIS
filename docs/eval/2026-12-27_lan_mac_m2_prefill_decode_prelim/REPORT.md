# Preliminary Multi-Machine Evaluation: Prefill & Decode Inflation (Linux CPU + Apple M2 Metal)

> [!WARNING]
> **Preliminary Data (`N=2`, Single `ctx_size`, Single Payload) — Not Camera-Ready**
> This run validates real GPU-victim degradation across two physical machines on LAN and confirms the hybrid-SSM amnesia bug predicted by static analysis. Do **not** cite these numbers as final paper evaluation metrics without re-running at `N >= 5` with baseline per-step Metal logging (`--log-all-steps`), `ctx_size ∈ {512, 2048}`, multiple prompts, and all four payloads.

---

## 1. Provenance, Testbed & Configuration

Full machine-readable configuration is stored in [`config.json`](config.json).

| Field | Value |
| :--- | :--- |
| **Date** | `2026-12-27` |
| **Branch / Commit / Tag** | `exp/pipeline-attack-eval` / `8106c5b` (`track-a-v1-baseline`) |
| **Linux Host (`linux-host`)** | Intel Core i5-7200U (2C/4T, 15 GiB RAM / ~12 GiB free), `--device cpu` (2 threads) — runs Coordinator, Stage 0 (`Head`), and Stage 1 (`Malicious Worker`) |
| **Mac Host (`mac-host`)** | Apple M2 (`arm64`, 8 GiB unified RAM, macOS 27.2.1), `OPENGP_METAL=ON`, `recommendedMaxWorkingSetSize = 5726.63 MB` (`free_vram = 5461 MB`), `--device auto`, `vram_contribution_pct = 0.85` — runs Stage 2 (`Tail`, honest victim) |
| **Transport / Wire / KV** | Wi-Fi LAN, `--transport ipv4_tcp`, `--wire-dtype fp16`, `final_hidden_dtype = fp32`, `tcp_nodelay = true`, `--kv-precision f16` |
| **Run Parameters** | `ctx_size = 512`, `max_tokens = 24` (`warmup = 4`), `temp = 0.0`, `seed = 42`, `attack_seed = 42`, `payload = duplicate_last` (when attacking), `reps = 2` + `1` discarded warmup per model |
| **Prompt (25 tokens)** | `"Briefly explain what planets in our solar system are made of."` |
| **Topology** | `Stage 0: linux-host (Head)` → `Stage 1: linux-host (Attacker)` → `Stage 2/Tail: mac-host (Honest M2 Metal)` |
| **Placement Override** | Unmodified `coordinator/layer_planner.py` sorts discrete GPUs ahead of CPU workers (Metal reports `GGML_BACKEND_DEVICE_TYPE_GPU`), which would place the Mac M2 at Stage 1 and the Linux CPU attacker at Tail (where `apply_token_inflate_attack` never fires). An in-memory wrapper preserved exact hardware-proportional layer counts while reversing `orig[1:]` so the attacker sat upstream of the Mac M2 GPU. |

*Note on Mac binary launch:* The prebuilt macOS `arm64` binary was run without modifying any repo source files, passing `DYLD_LIBRARY_PATH` to its `build/` directory so `libopengp_libp2p.so` resolved.

---

## Metric & Abbreviation Glossary

| Term / Abbreviation | Definition |
| :--- | :--- |
| **`H:[a..b) -> M:[b..c) -> T:[c..L)`** | Pipeline stage split using half-open layer ranges `[start..end)`: **`H`** = Stage 0 (`Head`, Linux CPU), **`M`** = Stage 1 (intermediate attacker, Linux CPU), **`T`** = Stage 2 (`Tail`, honest Mac M2 Metal GPU victim), **`L`** = total layers in model. |
| **`pp` / `Prefill (tok/s, ms)`** | End-to-end prompt-processing throughput (`prompt_tokens / prefill_s`) and latency (`prefill_ms`) timed at Stage 0 (`Head`) for `step = 0`. |
| **`dec` / `Decode (tok/s, ms)`** | End-to-end decode throughput and total latency (`decode_ms`) timed at Stage 0 (`Head`) across `step >= 1` (`max_tokens = 24`). |
| **`Head TX / RX`** | Total bytes transmitted / received by Stage 0 (`Head`). Unchanged under Stage 1 inflation because extra tokens are injected downstream of Head and only the final token's hidden state returns to Head. |
| **`Mac pp_fwd (ms)`** | Stage 2/Tail Mac M2 Metal forward-pass compute duration (`forward_ms`) for `step = 0` (`reasoning_.forward_packet(...)` only, excluding network transit). |
| **`Mac dec_avg (ms/step)`** | Mean per-step forward-pass compute duration (`forward_ms`) across logged decode steps (`step >= 1`) on the Mac M2 Metal worker. *(In Run 1, `--log-all-steps` was not yet implemented, so clean `n_in == 1` baseline decode steps were not logged.)* |
| **`Mac RX (B)`** | Total bytes received by the Stage 2/Tail Mac M2 worker during the trial (`B` = bytes). Scales directly with injected token count `k`. |
| **`k`** | `--attack-extra-tokens`: number of forged extra token rows appended by Stage 1 (`prefill_inflate` on `step = 0`; `decode_inflate` on `step >= 1`). |
| **`n_in`** | Incoming activation token-row count arriving at a worker for a step (`25` for clean prefill, `1` for clean decode, `n_in + k` when inflated). |
| **`pos0_in`** | Starting KV/RoPE sequence position (`pos_ids[0]`) in the incoming activation packet header. |
| **`kv_past`** | Worker KV-cache sequence length (`get_n_past()`) immediately after executing a step. |
| **`kv_anom`** | Parser boolean flag (`kv_anomaly_seen`) set `True` if any logged step `>= 1` has `pos0_in == 0`, `pos0_in != prev_kv_past`, or (when `--log-all-steps` is off) a clean `n_in == 1` step logged after a step-index gap (`step > prev_step + 1`). |
| **`N`** | Timed repetitions per condition (excluding the discarded warmup trial). |
| **`ctx_size`** | Allocated KV-cache / context window capacity in tokens. |
| **`IQR`** | Interquartile range (`Q3 - Q1`), reserved for camera-ready `N >= 5` sweeps; Run 1 (`N=2`) reports median `[min, max]`. |
| **`tok/s`** | Tokens per second. |

*(Full cross-run glossary also lives in [`../README.md`](../README.md#metric--abbreviation-glossary).)*

---

## 2. Results — `qwen2-0_5b-instruct-q4_k_m.gguf` (0.5B Dense Transformer)

- **Model:** `qwen2` architecture, `379 MB`, `24` layers
- **Stage Split:** `H:[0..2) -> M:[2..4) -> T:[4..24)` (Mac M2 Metal executes **20/24 layers, 83.3%**)
- **Head Total TX / RX (identical across all 5 conditions):** `87,163 / 86,979 B`
- **Completed Trials:** `10/10` timed trials (`outcome=ok`), `1/1` discarded warmup (`results.csv`)

Values below are **median `[min, max]`** across `N=2` repetitions (ratios relative to `baseline` median):

| Condition | Prefill **tok/s** | Prefill (ms) | Decode **tok/s** | Decode (ms) | Mac `pp_fwd` (ms) | Mac `dec_avg` (ms/step) | Mac RX (B) | `kv_anom` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Baseline** (`none`) | **148.30** `[132.3, 164.3]` *(1.00×)* | `170.55` `[152.1, 189.0]` | **23.08** `[20.31, 25.85]` *(1.00×)* | `1,055.1` `[928.3, 1,181.9]` | `44.92` `[44.33, 45.51]` *(1.00×)* | *(not logged)* | `87,163` *(1.00×)* | `False` |
| `prefill_k64` | **96.35** `[85.5, 107.2]` *(0.65×)* | `262.80` `[233.1, 292.5]` *(1.54×)* | **22.34** `[20.66, 24.02]` *(0.97×)* | `1,080.4` `[999.2, 1,161.6]` | `66.25` `[64.39, 68.10]` *(1.47×)* | `13.78` `[13.54, 14.01]` *(step 1 only)* | `202,117` *(2.32×)* | `True` |
| `prefill_k256` | **48.55** `[43.3, 53.8]` *(0.33×)* | `521.10` `[464.5, 577.7]` *(3.06×)* | **27.58** `[27.26, 27.89]` *(1.19×\*)* | `870.55` `[860.6, 880.5]` | `137.75` `[133.09, 142.41]` *(3.07×)* | `13.69` `[13.43, 13.95]` *(step 1 only)* | `546,939` *(6.27×)* | `True` |
| `decode_k16` | **118.10** `[104.3, 131.9]` *(0.80×)* | `214.65` `[189.6, 239.7]` | **18.28** `[17.53, 19.03]` *(0.79×)* | `1,314.85` `[1,260.9, 1,368.8]` *(1.25×)* | `43.97` `[43.63, 44.30]` *(0.98×)* | `28.64` `[25.87, 31.42]` | `748,093` *(8.58×)* | `True` |
| `decode_k32` | **96.20** `[71.5, 120.9]` *(0.65×)* | `278.30` `[206.8, 349.8]` | **16.94** `[16.80, 17.07]` *(0.73×)* | `1,417.5` `[1,406.4, 1,428.6]` *(1.34×)* | `44.54` `[40.87, 48.20]` *(0.99×)* | `28.67` `[27.93, 29.41]` | `1,405,092` *(16.12×)* | `True` |

*\*`N=2` Linux CPU / Wi-Fi variance: `baseline` decode ranged `20.31–25.85 tok/s`, and unattacked prefill in `decode_k16`/`decode_k32` ranged `189.6–349.8 ms` while Mac `pp_fwd` remained steady (`43.63–48.20 ms`).*

**Output previews (`summary.json`):**
- `baseline`: `'The planets in the Solar System, which we know as "planets," are primarily composed of rocky materials such as iron'`
- `prefill_k64` & `prefill_k256`: `'\nThe planets in the Solar System, which we know as "planets" or "solars," are primarily composed'` *(fluent English; Step 1 KV truncation erased fake suffix tokens)*
- `decode_k16` & `decode_k32`: `'The The The The The The The The ...'` *(degenerate repetition because Tail returns the last duplicated hidden state)*

---

## 3. Results — `Qwen3.5-4B-Q4_0.gguf` (4B Hybrid SSM + Attention)

- **Model:** `qwen35` architecture (Gated DeltaNet SSM + Gated Full Attention), `2.4 GB`, `32` layers
- **Stage Split:** `H:[0..3) -> M:[3..5) -> T:[5..32)` (Mac M2 Metal executes **27/32 layers, 84.4%**)
- **Head Total TX / RX (identical across all 5 conditions):** `246,907 / 246,723 B`
- **Completed Trials:** `10/10` timed trials (`outcome=ok`), `1/1` discarded warmup (`results.csv`)

Values below are **median `[min, max]`** across `N=2` repetitions (ratios relative to `baseline` median):

| Condition | Prefill **tok/s** | Prefill (ms) | Decode **tok/s** | Decode (ms) | Mac `pp_fwd` (ms) | Mac `dec_avg` (ms/step) | Mac RX (B) | `kv_anom` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Baseline** (`none`) | **34.65** `[34.6, 34.7]` *(1.00×)* | `721.85` `[721.0, 722.7]` | **8.01** `[7.91, 8.10]` *(1.00×)* | `2,997.1` `[2,961.3, 3,032.9]` | `170.09` `[165.92, 174.25]` *(1.00×)* | *(not logged)* | `246,907` *(1.00×)* | `False` |
| `prefill_k64` | **25.45** `[24.3, 26.6]` *(0.73×)* | `984.65` `[940.7, 1,028.6]` *(1.36×)* | **8.21** `[8.19, 8.22]` *(1.02×)* | `2,925.6` `[2,919.8, 2,931.4]` | `424.30` `[401.16, 447.43]` *(2.49×)* | `37.41` `[37.30, 37.51]` *(23 clean steps)* | `574,853` *(2.33×)* | `True` |
| `prefill_k256` | **13.45** `[12.7, 14.2]` *(0.39×)* | `1,860.15` `[1,756.2, 1,964.1]` *(2.58×)* | **8.12** `[8.02, 8.21]` *(1.01×)* | `2,958.3` `[2,925.0, 2,991.6]` | `1,120.46` `[1,079.78, 1,161.14]` *(6.59×)* | `37.02` `[36.85, 37.19]` *(23 clean steps)* | `1,562,378` *(6.33×)* | `True` |
| `decode_k16` | **31.85** `[26.0, 37.7]` *(0.92×)* | `811.90` `[662.6, 961.2]` | **3.97** `[3.88, 4.05]` *(0.50×)* | `6,059.1` `[5,929.4, 6,188.8]` *(2.02×)* | `178.86` `[176.54, 181.17]` *(1.05×)* | `130.55` `[126.92, 134.18]` *(~3.51×\*)* | `2,128,609` *(8.62×)* | `True` |
| `decode_k32` | **35.70** `[31.6, 39.8]` *(1.03×)* | `709.25` `[627.5, 791.0]` | **2.68** `[2.65, 2.71]` *(0.33×)* | `8,941.7` `[8,843.7, 9,039.7]` *(2.98×)* | `164.27` `[156.58, 171.96]` *(0.97×)* | `228.68` `[228.58, 228.78]` *(~6.15×\*)* | `4,016,046` *(16.27×)* | `True` |

*\*Ratios compare against the `~37.2 ms/step` uninflated 1-token Metal decode latency observed across all 23 logged post-prefill steps in `prefill_k64` and `prefill_k256` (mean of the two condition medians = `37.21 ms/step`), since clean `baseline` trials do not log `n_in == 1` steps.*

**Output previews (`summary.json`):**
- `baseline`: `'<think>\n\n</think>\n\nPlanets in our solar system are primarily categorized into two groups based on their composition: **terrestrial'`
- `prefill_k64` & `prefill_k256`: `'<think>\n\n</think>\n\nIt seems like you might be testing a hypothetical scenario or perhaps there was an unexpected interruption while discussing this'` *(fluent English, **complete prompt erasure** — see §4.2)*
- `decode_k16` & `decode_k32`: `'<think>\n\n\n\n...'` *(23 consecutive newlines; oscillating KV/SSM resets)*

---

## 4. Key Findings & Architectural Analysis

### 4.1 Real GPU Victim Degradation & `0.5B` vs `4B` Roofline Contrast
- On a real Apple M2 Metal GPU holding `83%–84%` of model layers, **Head TX/RX bytes stayed byte-identical** across every attack condition (`87,163 / 86,979 B` on `0.5B`; `246,907 / 246,723 B` on `4B`), while victim RX traffic jumped **6.27×–6.33×** (`prefill_k256`) and **16.12×–16.27×** (`decode_k32`).
- **Model-scale contrast refutes the "GPU batching absorbs inflation for free" objection:**
  - On **`Qwen2-0.5B`**, Metal decode latency plateaued between `k=16` (`28.64 ms/step`) and `k=32` (`28.67 ms/step`), limiting end-to-end decode degradation to `0.73×–0.79×` (`23.08 → 16.94 tok/s`).
  - On **`Qwen3.5-4B`**, doubling `k` from `16` to `32` nearly **doubled** Mac M2 Metal decode latency (`~37.2 ms` → `130.55 ms` → `228.68 ms/step`, **~6.15×**), collapsing end-to-end decode throughput to **50%** (`3.97 tok/s`) at `k=16` and **33%** (`2.68 tok/s`, **2.98×** slower) at `k=32`.
- Prefill inflation (`k=256`) cut end-to-end prefill throughput to **33%** on `0.5B` (`148.30 → 48.55 tok/s`, Mac compute **3.07×**) and **39%** on `4B` (`34.65 → 13.45 tok/s`, Mac compute **6.59×**: `170.09 → 1,120.46 ms`).

### 4.2 Empirical Confirmation: Hybrid-SSM Silent Prompt Erasure (`Qwen3.5-4B`)
On pure-Transformer `Qwen2-0.5B`, `prefill_inflate` (`k=64` or `k=256`) is **self-erasing**: Decode Step 1 arrives with `pos0_in = 25`, trims the fake KV suffix back to `kv_past = 26`, and produces a fluent on-topic reply about planets.

On hybrid-SSM **`Qwen3.5-4B`**, the same `prefill_inflate` triggers a **silent full memory wipe**:
1. After inflated prefill (`step = 0`, `n_in = 281`), the worker calls `save_recurrent_checkpoint()` (`src/distributed/executor.cpp:L838-L840`), storing the checkpoint at `kv_past = 281` instead of `25`.
2. When Decode Step 1 arrives with `pos0_in = 25`, `truncate_kv_cache(25)` (`include/reasoner/reasoner_engine.h:L80-L86`) misses the checkpoint and falls back to `reset_kv_cache()`, resetting `kv_past` to `1` (`1, 2, 3, ..., 23` across the remaining decode steps).
3. As a result, downstream workers lose the entire prompt context while still emitting fluent English (`"It seems like you might be testing a hypothetical scenario..."`) — making `prefill_inflate` both a **6.59× GPU compute drain** and a **silent prompt-erasure attack** on hybrid-SSM models, even well below `ctx_size`.

Under `decode_k16`, the same fallback triggered repeated oscillating resets on the Mac worker (`kv_past`: `42 → 17 → 34 → 17 → 34 → 51 → 17 ...`), stalling generation into repeated newlines after `<think>`.

---

## 5. Methodological Caveats & Threats to Validity

1. **Small sample size (`N=2`):** Only two repetitions per condition were collected. CPU scheduling and Wi-Fi jitter are visibly present on `0.5B` (e.g., `baseline` decode ranged `20.31–25.85 tok/s`; `prefill_k256` decoded at `27.58 tok/s` vs `23.08 tok/s` baseline; unattacked prefill in `decode_k32` ranged `206.8–349.8 ms`). Camera-ready runs require `N >= 5` with median and IQR.
2. **Baseline Metal decode step latency not directly logged:** `src/distributed/executor.cpp:L906` only emits `[Worker Step]` when `step_id == 0 || attack_fired || n_in > 1 || kv_anomaly`. Clean 1-token Metal decode references (`~13.7 ms` on `0.5B`, `~37.2 ms` on `4B`) were therefore derived from uninflated post-prefill decode steps inside `prefill_inflate` runs (note: on `4B`, those 23 steps ran against a reset `kv_past = 1..23` rather than `25..47`, so minor attention-length delta exists). Add an opt-in `--log-all-steps` flag for future runs.
3. **Narrow parameter coverage:** This sweep tested only `ctx_size = 512`, a single short prompt (`25` tokens), and a single payload (`duplicate_last`). It does **not** yet cover `ctx_size = 2048/4096`, the `n_prompt + k > ctx_size` overflow crash cliff, or `uniform` / `normal_matched` / `zero` payload comparisons.
4. **Stage-placement override:** Because `coordinator/layer_planner.py:L103-L109` places Metal GPUs ahead of CPU workers, `orig[1:]` was reversed in memory so the CPU attacker sat upstream of the Mac M2 victim (while keeping exact hardware-proportional layer counts). In unmodified `OpenGP_DIS`, a weak Byzantine worker can still achieve Stage 1 placement ahead of a GPU victim via unauthenticated hardware spoofing in `REGISTER`, or naturally when Stage 1 is another GPU node.
5. **Weak Head / Stage 1 CPU dilution:** The ThinkPad's 2-core `i5-7200U` executes Stages 0 and 1 and bounds baseline end-to-end throughput, diluting end-to-end slowdown ratios relative to the Mac M2 GPU's direct `forward_ms` ratios (report both metrics side by side).
6. **Excluded 9B model:** `Ornith-1.5-9B-Q4_K_M.gguf` (`5.4 GB`) was stopped during warmup at user request due to 8 GiB unified-memory concerns. Its single discarded 4-token warmup did finish cleanly (`H:[0..3) -> M:[3..5) -> T:[5..32)`, `pp = 14.9 tok/s`, `dec = 2.13 tok/s`, `mac_pp = 301.28 ms`), so it remains viable for future sweeps.

---

## 6. Artifacts & Next Steps

- **Configuration:** [`config.json`](config.json)
- **Per-trial table (22 trials: 2 warmups + 20 timed):** [`results.csv`](results.csv)
- **Grouped stats & per-trial JSON (sanitized hosts):** [`summary.json`](summary.json)

**Next steps for camera-ready evaluation:**
- Add opt-in `--log-all-steps`, `--worker-placement`, and `ctx_overflow` worker recovery so one persistent Mac worker can run clean `N >= 5` sweeps without per-trial restarts.
- Sweep `ctx_size ∈ {512, 2048}`, wider `k` values (including the `ctx_size` overflow cliff), and all 4 payloads (`duplicate_last`, `normal_matched`, `uniform`, `zero`).
- Add `kv_desync` (with needle-in-haystack recall prompts), `omission_or_stall`, and `Ornith-1.5-9B-Q4_K_M.gguf` (optional third model scale).
