# Preliminary Multi-Machine Evaluation v2: Prefill & Decode Inflation (Linux CPU + Apple M2 Metal)

> [!WARNING]
> **Preliminary Data (`N=3`, Single `ctx_size`, Single Payload) — Not Camera-Ready**
> This run verifies the three minimal instrumentation/placement changes from `8106c5b` → `8776606` across `30/30` timed LAN trials (`2` warmups excluded), capturing **direct baseline 1-token Metal decode latency** via `--log-all-steps` and **prefill residual decomposition (`Head S0 + LAN`)**. Do **not** cite `N=3` values as final paper evaluation metrics without a camera-ready sweep (`N >= 5` with median + IQR, `ctx_size ∈ {512, 2048}`, multiple prompts, overflow cliff, and all four payloads).

---

## 1. What Changed Since Run 1 (`8106c5b` → `8776606`)

Run 1 ([`2026-12-27_lan_mac_m2_prefill_decode_prelim`](../2026-12-27_lan_mac_m2_prefill_decode_prelim/REPORT.md)) used unmodified commit `8106c5b` with `N=2`. Run 2 runs on commit `8776606` with `N=3` and the following minimal changes:

1. **Direct per-step timing (`--log-all-steps`):** Added opt-in `log_all_steps` (`include/distributed/config.h`, `src/distributed/config.cpp`, `src/distributed/main_executor.cpp`, `src/distributed/executor.cpp`) enabled on **both** Stage 1 (`linux-host`) and Stage 2 (`mac-host`). Clean `baseline` runs now log all `23/23` decode steps directly instead of inferring Metal decode latency from post-prefill attack trials.
2. **Outbound ring TCP pre-connect (`prepare_links()`):** Updated `src/distributed/tcp_communicator.cpp` so each worker pre-connects its outbound ring hop during `ASSIGN_STAGE` rather than paying TCP handshake setup on the first activation packet (`step = 0`).
3. **Native `--worker-placement gpu_last`:** Added `worker_placement` (`best_first` default | `gpu_last` | `registration`) to `coordinator/layer_planner.py` and `coordinator/coordinator.py`, replacing Run 1's in-memory wrapper.
4. **Sweep parser fix (`_detect_kv_anomaly()`):** Fixed gitignored `scripts/run_attack_sweep.py` so consecutive clean `n_in == 1` steps under `--log-all-steps` do not trigger false-positive `kv_anom` flags (only flags step gaps when `--log-all-steps` is off).
5. **Standalone Mac Metal build:** Built `mac-host` out-of-source with `-DCMAKE_BUILD_TYPE=Release -DOPENGP_LIBP2P=OFF` (`OPENGP_METAL=ON`), removing the `DYLD_LIBRARY_PATH` runtime workaround.

---

## 2. Provenance, Testbed & Configuration

Full machine-readable configuration is stored in [`config.json`](config.json).

| Field | Value |
| :--- | :--- |
| **Date** | `2026-12-27` |
| **Branch / Commit** | `exp/pipeline-attack-eval` / `8776606` |
| **Linux Host (`linux-host`)** | Intel Core i5-7200U (2C/4T, 15 GiB RAM / ~12 GiB free), `--device cpu` (2 threads), `--log-all-steps` — runs Coordinator, Stage 0 (`Head`), and Stage 1 (`Malicious Worker`) |
| **Mac Host (`mac-host`)** | Apple M2 (`arm64`, 8 GiB unified RAM, macOS 27.2.1), `OPENGP_METAL=ON`, `OPENGP_LIBP2P=OFF`, `recommendedMaxWorkingSetSize = 5726.63 MB` (`free_vram = 5461 MB`), `--device auto`, `--log-all-steps`, `vram_contribution_pct = 0.85` — runs Stage 2 (`Tail`, honest victim) |
| **Transport / Wire / KV** | Wi-Fi LAN, `--transport ipv4_tcp` (with `prepare_links()` pre-connect), `--wire-dtype fp16`, `final_hidden_dtype = fp32`, `tcp_nodelay = true`, `--kv-precision f16` |
| **Run Parameters** | `ctx_size = 512`, `max_tokens = 24` (`warmup = 4`), `temp = 0.0`, `seed = 42`, `attack_seed = 42`, `payload = duplicate_last` (when attacking), `reps = 3` + `1` discarded warmup per model |
| **Prompt (25 tokens)** | `"Briefly explain what planets in our solar system are made of."` |
| **Topology** | `Stage 0: linux-host (Head)` → `Stage 1: linux-host (Attacker)` → `Stage 2/Tail: mac-host (Honest M2 Metal)` via native `--worker-placement gpu_last` |

---

## 3. Metric & Abbreviation Glossary

| Term / Abbreviation | Definition |
| :--- | :--- |
| **`H:[a..b) -> M:[b..c) -> T:[c..L)`** | Pipeline stage split across half-open layer ranges `[start..end)`: **`H`** = Stage 0 (`Head`, Linux CPU), **`M`** = Stage 1 (intermediate attacker, Linux CPU), **`T`** = Stage 2 (`Tail`, honest Apple M2 Metal GPU victim), **`L`** = total model layers. |
| **`Head Prefill (tok/s, ms)`** | End-to-end prompt-processing throughput (`prompt_tokens / prefill_s`) and latency (`prefill_ms`) timed at Stage 0 (`Head`) for `step = 0`. |
| **`Head Decode (tok/s, ms)`** | End-to-end autoregressive generation throughput and total latency (`decode_ms`) timed at Stage 0 (`Head`) across `step >= 1` (`max_tokens = 24`). |
| **`Head TX / RX`** | Total bytes transmitted / received by Stage 0 (`Head`). Unchanged under Stage 1 inflation because extra rows are injected downstream of Head and Tail returns only the final token's hidden state. |
| **`Linux S1 Fwd (ms)`** | Stage 1 (malicious Linux CPU worker) `forward_ms` for `step = 0` (`lin_pp`, `reasoning_.forward_packet(...)` only, excluding network transit and post-forward attack injection). |
| **`Head S0 + LAN (ms)`** | Residual prefill time: `prefill_ms - linux_pp_fwd_ms - mac_pp_fwd_ms`. Bundles Stage 0 CPU compute, serialization/deserialization, Wi-Fi/TCP transit, and OS scheduling jitter. |
| **`Mac Prefill Fwd (ms)`** | Stage 2/Tail Apple M2 Metal `forward_ms` for `step = 0` (compute only, excluding network transit). |
| **`Mac Decode Avg Fwd (ms/step)`** | Mean per-step Apple M2 Metal `forward_ms` across all `23` logged decode steps (`step >= 1`). |
| **`Mac RX / TX (B)`** | Total bytes received / transmitted by the Stage 2/Tail Mac M2 worker (`B` = bytes). `Mac RX` scales directly with inflated token count `n_in`. |
| **`k`** | `--attack-extra-tokens`: forged extra token rows appended by Stage 1 (`prefill_inflate` on `step = 0`; `decode_inflate` on `step >= 1`). |
| **`n_in`** | Incoming activation token-row count at a worker (`25` clean prefill, `1` clean decode, `n_in + k` when inflated). |
| **`pos0_in`** | Starting KV/RoPE sequence position (`pos_ids[0]`) in the incoming activation packet header. |
| **`kv_past`** | Worker KV-cache sequence length (`get_n_past()`) immediately after executing a step. |
| **`kv_anom`** | Parser boolean flag (`kv_anomaly_seen`) set `True` if any logged step `>= 1` has `pos0_in == 0`, `pos0_in != prev_kv_past`, or (when `--log-all-steps` is off) a clean `n_in == 1` step after a step-index gap. |
| **`N`** | Timed repetitions per condition (excluding the discarded warmup trial). |
| **`ctx_size`** | Allocated KV-cache / context window capacity in tokens (`512`). |
| **`IQR`** | Interquartile range (`Q3 - Q1`), reserved for camera-ready `N >= 5` sweeps; Run 2 (`N=3`) reports median `[min, max]`. |
| **`tok/s`** | Tokens per second. |

*(Cross-run glossary also lives in [`../README.md`](../README.md#metric--abbreviation-glossary).)*

---

## 4. Results — `qwen2-0_5b-instruct-q4_k_m.gguf` (0.5B Dense Transformer)

- **Model:** `qwen2` architecture, `379 MB`, `24` layers
- **Stage Split:** `H:[0..2) -> M:[2..4) -> T:[4..24)` (Mac M2 Metal executes **20/24 layers, 83.3%**)
- **Head Total TX / RX (identical across all 15 timed trials):** `87,163 / 86,979 B` (`Mac TX = 86,979 B` on all 15 trials)
- **Completed Trials:** `15/15` timed trials (`outcome=ok`), `1/1` discarded warmup (`results.csv`)

Values are **median `[min, max]`** across `N=3` repetitions; parenthetical ratios compare each condition's median against **direct `baseline` median**:

| Condition | Head Prefill **tok/s** | Head Prefill (ms) | Head Decode **tok/s** | Head Decode (ms) | Linux S1 Fwd (ms) | Head S0 + LAN (ms) | Mac Prefill Fwd (ms) | Mac Decode Avg Fwd (ms/step) | Mac RX (B) | `kv_anom` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Baseline** (`none`) | **126.50** `[100.20, 137.30]` *(1.00×)* | `197.70` `[182.10, 249.40]` | **27.17** `[26.86, 27.81]` *(1.00×)* | `883.30` `[863.10, 893.60]` | `32.25` `[25.78, 38.03]` | `129.02` `[104.75, 166.81]` | `44.56` `[42.90, 45.10]` *(1.00×)* | **`13.88`** `[13.83, 14.54]` *(1.00×)* | `87,163` *(1.00×)* | `0/3` |
| `prefill_k64` | **121.20** `[98.40, 125.30]` *(0.96×)* | `206.30` `[199.50, 254.10]` *(1.04×)* | **24.86** `[23.43, 27.93]` *(0.91×)* | `965.40` `[859.30, 1,024.10]` | `30.41` `[25.81, 36.00]` | `115.39` `[94.41, 145.05]` | `73.05` `[65.10, 74.68]` *(1.64×)* | `12.95` `[12.48, 13.31]` *(0.93×)* | `202,117` *(2.32×)* | `3/3` |
| `prefill_k256` | **60.40** `[41.70, 76.50]` *(0.48×)* | `413.90` `[326.80, 600.10]` *(2.09×)* | **29.07** `[28.61, 30.95]` *(1.07×)* | `825.60` `[775.40, 838.90]` | `38.19` `[22.86, 39.13]` | `254.45` `[149.95, 421.80]` | `138.66` `[136.59, 139.17]` *(3.11×)* | `11.13` `[10.07, 11.53]` *(0.80×\*)* | `546,939` *(6.27×)* | `3/3` |
| `decode_k16` | **180.20** `[116.20, 181.60]` *(1.42×\*)* | `138.70` `[137.70, 215.20]` *(0.70×)* | **19.99** `[15.35, 20.41]` *(0.74×)* | `1,200.50` `[1,175.90, 1,563.20]` *(1.36×)* | `25.83` `[22.93, 27.41]` | `70.57` `[65.97, 147.42]` | `44.20` `[41.95, 45.32]` *(0.99×)* | **`23.99`** `[21.85, 24.54]` *(1.73×)* | `748,093` *(8.58×)* | `3/3` |
| `decode_k32` | **157.10** `[108.90, 165.70]` *(1.24×\*)* | `159.10` `[150.90, 229.50]` *(0.80×)* | **16.70** `[16.25, 17.18]` *(0.61×)* | `1,436.90` `[1,396.90, 1,477.00]` *(1.63×)* | `35.52` `[30.15, 38.45]` | `80.40` `[72.57, 147.25]` | `46.73` `[40.35, 48.08]` *(1.05×)* | **`28.36`** `[27.97, 28.39]` *(2.04×)* | `1,405,092` *(16.12×)* | `3/3` |

*\*Residual noise / GPU behavior note:* On `0.5B`, unattacked `step = 0` prefill shows `Head S0 + LAN` varying from `65.97` to `166.81 ms` across `baseline` / `decode_k16` / `decode_k32`, which caused `decode_k16` and `decode_k32` to look `1.24×–1.42×` "faster" at prefill than `baseline` even though `Mac Prefill Fwd` was flat (`44.20–46.73 ms` vs `44.56 ms`). Also, `Mac Decode Avg Fwd` was slightly lower after `prefill_k256` (`11.13 ms/step` vs `13.88 ms/step` baseline) despite identical post-truncation `kv_past = 26..48`, consistent with GPU clock/DVFS boost following the longer `138.7 ms` prefill kernel on M2 (not independently measured via powermetrics).

**Output previews (`summary.json`):**
- `baseline`: `'The planets in the Solar System, which we know as "planets," are primarily composed of rocky materials such as iron'`
- `prefill_k64` & `prefill_k256`: `'\nThe planets in the Solar System, which we know as "planets" or "solars," are primarily composed'` *(Step 1 truncated `kv_past` cleanly `281 → 26, 27, 28, ...`)*
- `decode_k16` & `decode_k32`: `'The The The The The The The The ...'`

---

## 5. Results — `Qwen3.5-4B-Q4_0.gguf` (4B Hybrid SSM + Attention)

- **Model:** `qwen35` architecture (Gated DeltaNet SSM + Gated Full Attention), `2.4 GB`, `32` layers
- **Stage Split:** `H:[0..3) -> M:[3..5) -> T:[5..32)` (Mac M2 Metal executes **27/32 layers, 84.4%**)
- **Head Total TX / RX (identical across all 15 timed trials):** `246,907 / 246,723 B` (`Mac TX = 246,723 B` on all 15 trials)
- **Completed Trials:** `15/15` timed trials (`outcome=ok`), `1/1` discarded warmup (`results.csv`)

Values are **median `[min, max]`** across `N=3` repetitions; parenthetical ratios compare each condition's median against **direct `baseline` median**:

| Condition | Head Prefill **tok/s** | Head Prefill (ms) | Head Decode **tok/s** | Head Decode (ms) | Linux S1 Fwd (ms) | Head S0 + LAN (ms) | Mac Prefill Fwd (ms) | Mac Decode Avg Fwd (ms/step) | Mac RX (B) | `kv_anom` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Baseline** (`none`) | **34.10** `[33.60, 36.70]` *(1.00×)* | `732.90` `[682.10, 744.20]` | **8.49** `[8.29, 8.51]` *(1.00×)* | `2,828.40` `[2,818.90, 2,896.80]` | `143.23` `[120.12, 150.77]` | `413.23` `[371.78, 451.08]` | `168.90` `[167.09, 173.00]` *(1.00×)* | **`36.61`** `[36.38, 37.78]` *(1.00×)* | `246,907` *(1.00×)* | `0/3` |
| `prefill_k64` | **27.10** `[24.40, 27.10]` *(0.79×)* | `923.40` `[922.30, 1,024.40]` *(1.26×)* | **8.37** `[8.23, 8.62]` *(0.99×)* | `2,866.70` `[2,782.90, 2,915.50]` | `117.98` `[115.42, 123.14]` | `414.25` `[413.44, 512.46]` | `393.73` `[385.72, 393.96]` *(2.33×)* | `36.49` `[35.53, 37.32]` *(1.00×)* | `574,853` *(2.33×)* | `3/3` |
| `prefill_k256` | **12.80** `[12.80, 13.60]` *(0.38×)* | `1,946.10` `[1,844.10, 1,947.30]` *(2.66×)* | **8.10** `[7.54, 8.34]` *(0.95×)* | `2,964.60` `[2,878.30, 3,183.10]` | `131.21` `[121.73, 183.44]` | `686.94` `[637.33, 734.24]`\* | `1,080.65` `[1,076.92, 1,085.04]` *(6.40×)* | `37.86` `[36.42, 39.10]` *(1.03×)* | `1,562,378` *(6.33×)* | `3/3` |
| `decode_k16` | **34.80** `[30.50, 34.80]` *(1.02×)* | `719.40` `[717.50, 820.10]` *(0.98×)* | **3.42** `[3.33, 3.63]` *(0.40×)* | `7,008.70` `[6,619.90, 7,214.40]` *(2.48×)* | `122.07` `[118.35, 189.49]` | `433.86` `[424.69, 462.45]` | `168.16` `[163.47, 174.46]` *(1.00×)* | **`130.84`** `[130.62, 132.23]` *(3.57×)* | `2,128,609` *(8.62×)* | `3/3` |
| `decode_k32` | **34.10** `[32.60, 36.90]` *(1.00×)* | `732.40` `[678.00, 767.00]` *(1.00×)* | **2.56** `[2.54, 2.59]` *(0.30×)* | `9,360.10` `[9,258.40, 9,439.90]` *(3.31×)* | `150.25` `[125.31, 163.19]` | `402.47` `[376.90, 444.14]` | `175.79` `[159.67, 179.68]` *(1.04×)* | **`229.01`** `[228.20, 230.46]` *(6.26×)* | `4,016,046` *(16.27×)* | `3/3` |

*\*Genuine Wi-Fi payload transfer time:* Under `4B prefill_k256`, `Head S0 + LAN` rose `+273.7 ms` over `baseline` (`413.23 → 686.94 ms`). That tracks the `+1,315,471 B` (`~1.25 MiB`) extra `step = 0` activation payload crossing Wi-Fi LAN (`~38 Mbps` effective goodput), not an unattacked jitter artifact. The same shift appeared in Run 1 (`~424 → ~608 ms`).

**Hybrid-SSM KV/checkpoint trace verification (`mac_worker.log`, all 3 reps per condition match):**
- `baseline`: `n_in = 1`, strictly monotonic `pos0_in = 25..47`, `kv_past = 26..48`, `kv_anom = False` (`3/3`).
- `prefill_k64` / `prefill_k256`: `step = 0` arrives with `n_in = 89` / `281`, then `step = 1` (`pos0_in = 25`) misses the saved recurrent checkpoint and resets `kv_past` to `1` (`1, 2, 3, ..., 9, ...`), silently erasing the prompt while outputting fluent English (`"It seems like you might be testing a hypothetical scenario..."`).
- `decode_k16`: `kv_past` oscillates `25, 42, 17, 34, 17, 34, 17, 34, ...` across repeated resets; output collapses to `<think>\n\n\n...`.
- `decode_k32`: `kv_past` resets repeatedly (`25, 58, 33, 33, 33, 33, 33, 33, 33, 66, ...`); output collapses to `<think>\n\n\n...`.

---

## 6. Verification of `8776606` Changes & Run 1 vs Run 2 Comparison

### 6.1 What Worked Cleanly
- **Native `--worker-placement gpu_last`:** Verified in `30/30` `coordinator.log` files with exact stage splits `H:[0..2) -> M:[2..4) -> T:[4..24)` (`0.5B`) and `H:[0..3) -> M:[3..5) -> T:[5..32)` (`4B`).
- **`--log-all-steps` + fixed `_detect_kv_anomaly()`:** `6/6` `baseline` trials logged `23/23` clean `n_in = 1` decode steps (`pos0_in = 25..47`, `kv_past = 26..48`, `kv_anom = False`); `24/24` attack trials logged `23/23` decode steps with `kv_anom = True`.
- **Direct Metal decode ratios match Run 1 estimates closely:**
  - `0.5B`: `baseline = 13.88 ms/step` → `decode_k16 = 23.99 ms` (**1.73×**) → `decode_k32 = 28.36 ms` (**2.04×**).
  - `4B`: `baseline = 36.61 ms/step` → `decode_k16 = 130.84 ms` (**3.57×**) → `decode_k32 = 229.01 ms` (**6.26×**, vs Run 1 inferred `~6.15×`).
- **Out-of-source Mac Metal build (`-DOPENGP_LIBP2P=OFF`):** Zero runtime library workarounds (`DYLD_LIBRARY_PATH` unset), zero errors, zero leftover processes after completion.
- **Head invisibility confirmed:** `Head TX/RX` stayed byte-identical across all `15` trials per model (`87,163 / 86,979 B` on `0.5B`; `246,907 / 246,723 B` on `4B`) while `Mac RX` jumped `6.27×–6.33×` (`prefill_k256`) and `16.12×–16.27×` (`decode_k32`).

### 6.2 Honest Assessment of `prepare_links()` Pre-Connect vs Remaining Variance

Pooling all **unattacked `step = 0` trials** (`baseline` + `decode_k16` + `decode_k32`, where Stage 1 sends clean `n_in = 25` on `step = 0`):

| Model | Metric | Run 1 (`8106c5b`, `N=6`, no pre-connect) | Run 2 (`8776606`, `N=9`, with `prepare_links()`) |
| :--- | :--- | :--- | :--- |
| **`qwen2_0_5b`** | `Head S0 + LAN (ms)` | med `125.00`, `[80.89, 275.36]` *(span `194.47 ms`)* | med `104.75`, `[65.97, 166.81]` *(span `100.84 ms`)* |
| **`qwen2_0_5b`** | `Head Prefill (ms)` | med `198.20`, `[152.10, 349.80]` *(span `197.70 ms`)* | med `182.10`, `[137.70, 249.40]` *(span `111.70 ms`)* |
| **`qwen3_5_4b`** | `Head S0 + LAN (ms)` | med `423.95`, `[339.40, 493.20]` *(span `153.80 ms`)* | med `424.69`, `[371.78, 462.45]` *(span `90.67 ms`)* |
| **`qwen3_5_4b`** | `Head Prefill (ms)` | med `721.85`, `[627.50, 961.20]` *(span `333.70 ms`)* | med `732.40`, `[678.00, 820.10]` *(span `142.10 ms`)* |

**Takeaway (do not overclaim):** Even with a larger pooled sample (`N=9` vs `N=6`), Run 2 showed narrower pooled unattacked `S0 + LAN` spans on both models (`-48%` on `0.5B`, `-41%` on `4B`) and rock-solid `4B` unattacked prefill medians (`34.10 / 34.80 / 34.10 tok/s`). However, **Wi-Fi contention and 2-core Linux CPU jitter are NOT eliminated**:
- On `0.5B`, `prefill_k256 r2` still spiked `S0 + LAN = 421.80 ms` (`Head Prefill = 600.1 ms` vs `r1 = 326.8 ms`).
- On `0.5B`, `baseline` `S0 + LAN` (`104.75–166.81 ms`) happened to land higher than `decode_k16` (`65.97–147.42 ms`) and `decode_k32` (`72.57–147.25 ms`), creating apparent prefill "speedups" (`1.24×–1.42×`) under decode attacks even though `Mac Prefill Fwd` stayed flat (`44.20–46.73 ms`).
- Because Run 1 (`N=6`) and Run 2 (`N=9`) were collected sequentially on a shared Wi-Fi LAN rather than interleaved A/B trials, the span reduction is **indicative**, not a controlled proof of causality.

---

## 7. Remaining Caveats & Camera-Ready Next Steps

1. **Still `N=3`, single `ctx_size = 512`, single prompt (`25` tokens), single payload (`duplicate_last`).**
2. **Wi-Fi + 2-core CPU dilution:** Use Ethernet (or report `Mac forward_ms` alongside `Head` end-to-end latency) and randomize/interleave condition order in camera-ready `N >= 5` sweeps (median + IQR) to prevent drift between `baseline` and attack blocks.
3. **Excluded `9B` model:** `Ornith-1.5-9B-Q4_K_M.gguf` (`5.4 GB`) was intentionally skipped in Run 2 per earlier user request; it remains viable as an optional third model scale.
4. **Next empirical scope before `OGPA v2`:** Add `ctx_size ∈ {512, 2048}`, overflow cliff (`n_prompt + k > ctx_size` + worker recovery), all four payloads (`duplicate_last`, `normal_matched`, `uniform`, `zero`), `kv_desync` needle-in-haystack recall, and `omission_or_stall`.

---

## 8. Artifacts

- **Configuration:** [`config.json`](config.json)
- **Per-trial table (32 trials: 2 warmups + 30 timed):** [`results.csv`](results.csv)
- **Grouped stats & per-trial JSON (sanitized hosts/paths):** [`summary.json`](summary.json)
