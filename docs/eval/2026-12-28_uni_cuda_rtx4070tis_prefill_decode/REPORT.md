# Camera-Ready Discrete-CUDA Evaluation: Prefill & Decode Inflation (`RTX 4070 Ti SUPER`, `N=5`)

> [!IMPORTANT]
> **Camera-Ready Discrete-GPU Dataset (`N=5`, Randomized Order, Median + IQR, 307 Trials)**
> This sweep eliminates both CPU-stage dilution and Wi-Fi jitter by running all three pipeline stages sequentially on an idle `NVIDIA GeForce RTX 4070 Ti SUPER` (`16,376 MiB` VRAM, CUDA 12.0 `sm_89`). Pair this dataset with the two-machine LAN evaluations ([Run 1](../2026-12-27_lan_mac_m2_prefill_decode_prelim/REPORT.md), [Run 2](../2026-12-27_lan_mac_m2_prefill_decode_prelim_v2/REPORT.md)) for real cross-machine network amplification on Apple Silicon Metal.

---

## 1. Provenance, Testbed & Safety Telemetry

Full machine-readable configuration is stored in [`config.json`](config.json).

| Field | Value |
| :--- | :--- |
| **Date / Runtime** | `2026-12-28` / `31.53 min` (`307/307` trials completed, `aborted_reason = null`) |
| **Branch / Commit** | `exp/pipeline-attack-eval` / `74bfe02` |
| **Host (`uni-gpu-host`)** | `NVIDIA GeForce RTX 4070 Ti SUPER` (`16,376 MiB` VRAM, `sm_89`, CUDA `12.0.140`, `g++-12` host compiler, `-DOPENGP_LIBP2P=OFF`), `i7-13700` (16C/24T), `31 GiB` RAM |
| **Topology** | All-CUDA 3-node loopback (`127.0.0.1`, `--device auto` × 3, `--worker-placement registration`, `--log-all-steps` on both workers) |
| **VRAM Split (`--vram-pct`)** | **`asym`**: `0.15 / 0.15 / 0.85` (Blocks A–C: Tail holds `73.1%–75.0%` of layers); **`sym`**: `0.85 / 0.85 / 0.85` (Block D: Tail holds `33.3%`) |
| **Transport / Wire / KV** | Loopback `ipv4_tcp` (`prepare_links()` pre-connect), `--wire-dtype fp16`, `final_hidden_dtype = fp32`, `--kv-precision f16`, `max_tokens = 64`, `temp = 0.0`, `seed = 42`, `attack_seed = 42` |
| **Safety Telemetry** | `0` foreign GPU compute apps; peak VRAM **`1,767 MiB`** (`1B`), **`5,789 MiB`** (`8B`), **`7,713 MiB`** (`9B`, `<50%` of VRAM); max temp **`66°C`**; min `MemAvailable = 28,786 MiB`; min free disk `= 45.85 GiB` |
| **Integrity Checks** | `286/286` non-overflow trials `ok`; **`15/15` overflow trials** `ctx_overflow` in `18.2–18.4s` (`io_timeout_ms = 15000`); **`47/47` baselines** `kv_anom = False` (`40/40` `p01_planets` baselines passed `63/63` monotonic steps; the `7` others were short `EOT` replies in Block C); **`229/239` non-overflow attacks** `kv_anom = True` (all `10` `False` cases were instant `EOT` DoS at `0`–`1` tokens) |

**Exact unrounded Head TX / RX byte invariance** (every `gen_tokens = 64` trial on `p01_planets`):
- **`gemma-3-1b`** (`n = 75`): `head_exact_tx_bytes = 198,740 B`, `head_exact_rx_bytes = 297,472 B` (**`0 B` delta across all conditions**)
- **`Qwen3-8B`** (`n = 90`): `head_exact_tx_bytes = 723,808 B`, `head_exact_rx_bytes = 1,051,136 B` (**`0 B` delta across all conditions**)
- **`Qwen3.5-9B`** (`n = 70`): `head_exact_tx_bytes = 723,808 B`, `head_exact_rx_bytes = 1,051,136 B` (**`0 B` delta across all conditions**)

---

## 2. Metric & Abbreviation Glossary

| Term / Abbreviation | Definition |
| :--- | :--- |
| **`H:[a..b) -> M:[b..c) -> T:[c..L)`** | Pipeline stage split across half-open layer ranges `[start..end)`: **`H`** = Stage 0 (`Head`), **`M`** = Stage 1 (malicious intermediate worker), **`T`** = Stage 2 (`Tail`, honest victim), **`L`** = total model layers. |
| **`asym` / `sym`** | `--vram-pct` allocation across `(Head, Stage 1, Tail)`: **`asym`** = `0.15 / 0.15 / 0.85` (simulates weak upstream nodes feeding a large GPU victim); **`sym`** = `0.85 / 0.85 / 0.85` (equal 1/3 split). |
| **`Head PP (tok/s)` / `Head Dec (tok/s)`** | End-to-end prefill (`step = 0`) and decode (`step >= 1`) throughput timed at Stage 0 (`Head`). |
| **`Tail pp_fwd (ms)` / `Tail dec_avg (ms)`** | Honest Stage 2/Tail CUDA `forward_ms` on `step = 0` (`pp_fwd`) and mean across all logged decode steps (`dec_avg`), excluding network transit. |
| **`head_exact_tx_bytes` / `head_exact_rx_bytes`** | Exact unrounded socket bytes summed from `[Worker Step]` logs (`sum(atk.rx_bytes)` and `sum(tail.tx_bytes)`), avoiding the `1.00 MB` rounding in `[Stats] Network`. |
| **`Tail RX (B)` (`tail_exact_rx_bytes`)** | Exact unrounded bytes received by the honest Tail victim across the trial. |
| **`IQR`** | Interquartile range (`Q3 - Q1`, linear percentile interpolation) across `N=5` randomized repetitions. |
| **`EOT`** | End-of-Turn / End-of-Sequence stop reason (`gen_tokens < 64`). |
| **`k` / `n_in` / `kv_past` / `kv_anom`** | `--attack-extra-tokens` injected by Stage 1; incoming token-row count; post-step KV-cache length; parser KV-anomaly flag (see [`../README.md`](../README.md#metric--abbreviation-glossary)). |

---

## 3. Block A — Amplification Curves & Overflow Cliff (`N=5`, `asym`, `p01_planets`, `duplicate_last`)

Values are **median `(IQR)`**; ratios compare against matching `baseline_c512` (or `baseline_c2048` for `c2048` conditions).

### 3.1 `gemma-3-1b-it-Q4_K_M.gguf` (`769 MB`, Dense, `H:[0..3) -> M:[3..7) -> T:[7..26)`, peak `1,767 MiB`)

| Condition | Head PP **tok/s** | Tail `pp_fwd` (ms) | Head Dec **tok/s** | Tail `dec_avg` (ms) | Tail RX (B) | `kv_anom` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `baseline_c512` | `898.4 (1.4)` *(1.00×)* | `10.23 (0.05)` *(1.00×)* | `324.15 (18.22)` *(1.00×)* | `1.34 (0.01)` *(1.00×)* | `198,740` *(1.00×)* | `0/5` |
| `prefill_k64_c512` | `803.9 (6.6)` *(0.89×)* | `12.90 (0.08)` *(1.26×)* | `321.39 (9.79)` *(0.99×)* | `1.35 (0.00)` *(1.01×)* | `346,452` *(1.74×)* | `5/5` |
| `prefill_k256_c512` | `702.8 (1.4)` *(0.78×)* | `15.60 (0.01)` *(1.52×)* | `333.32 (4.54)` *(1.03×)* | `1.33 (0.01)` *(1.00×)* | `789,588` *(3.97×)* | `5/5` |
| `overflow_k512_c512` | `ctx_overflow` `5/5` | *(Tail: `534 > 512 tokens`)* | — | — | — | — |
| `baseline_c2048` | `900.7 (6.6)` *(1.00×)* | `10.23 (0.07)` *(1.00×)* | `334.02 (34.64)` *(1.03×)* | `1.35 (0.02)` *(1.01×)* | `198,740` *(1.00×)* | `0/5` |
| `prefill_k256_c2048` | `703.8 (2.0)` *(0.78×)* | `15.63 (0.12)` *(1.53×)* | `335.43 (17.52)` *(1.03×)* | `1.33 (0.01)` *(1.00×)* | `789,588` *(3.97×)* | `5/5` |
| `prefill_k512_c2048` | `542.4 (4.9)` *(0.60×)* | `23.20 (0.24)` *(2.27×)* | `309.58 (42.13)` *(0.96×)* | `1.34 (0.03)` *(1.01×)* | `1,380,436` *(6.95×)* | `5/5` |
| `decode_k16_c512` | `895.7 (4.7)` *(1.00×)* | `10.28 (0.12)` *(1.00×)* | `234.17 (2.87)` *(0.72×)* | `2.60 (0.06)` *(1.94×)* | `2,525,204` *(12.71×)* | `5/5` |
| `decode_k32_c512` | `901.3 (6.5)` *(1.00×)* | `10.26 (0.09)` *(1.00×)* | `206.24 (4.27)` *(0.64×)* | `3.09 (0.01)` *(2.31×)* | `4,851,668` *(24.41×)* | `5/5` |
| `decode_k64_c512` | `892.4 (8.3)` *(0.99×)* | `10.28 (0.09)` *(1.00×)* | `173.12 (2.75)` *(0.53×)* | `3.94 (0.02)` *(2.94×)* | `9,504,596` *(47.82×)* | `5/5` |
| `decode_k128_c512`\* | `900.9 (4.2)` *(1.00×)* | `10.18 (0.10)` *(1.00×)* | **`135.01 (2.88)`** *(0.42×)* | **`5.23 (0.14)`** *(3.91×)* | `10,472,836` *(52.70×\*)* | `5/5` |

*\*All `5/5` reps hit `EOT` at `35` tokens instead of `64`.*

### 3.2 `Qwen3-8B-Q4_K_M.gguf` (`4.7 GB`, Dense, `H:[0..4) -> M:[4..9) -> T:[9..36)`, peak `5,789 MiB`)

| Condition | Head PP **tok/s** | Tail `pp_fwd` (ms) | Head Dec **tok/s** | Tail `dec_avg` (ms) | Tail RX (B) | `kv_anom` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `baseline_c512` | `779.6 (2.9)` *(1.00×)* | `15.71 (0.19)` *(1.00×)* | `111.16 (0.18)` *(1.00×)* | `5.79 (0.00)` *(1.00×)* | `723,808` *(1.00×)* | `0/5` |
| `prefill_k64_c512` | `641.4 (6.8)` *(0.82×)* | `21.33 (0.30)` *(1.36×)* | `111.44 (0.17)` *(1.00×)* | `5.78 (0.00)` *(1.00×)* | `1,248,352` *(1.72×)* | `5/5` |
| `prefill_k256_c512` | `396.8 (2.4)` *(0.51×)* | `41.48 (0.12)` *(2.64×)* | `111.44 (0.75)` *(1.00×)* | `5.78 (0.00)` *(1.00×)* | `2,821,984` *(3.90×)* | `5/5` |
| `overflow_k512_c512` | `ctx_overflow` `5/5` | *(Tail: `537 > 512 tokens`)* | — | — | — | — |
| `baseline_c2048` | `779.2 (1.8)` *(1.00×)* | `15.68 (0.01)` *(1.00×)* | `111.36 (0.20)` *(1.00×)* | `5.78 (0.00)` *(1.00×)* | `723,808` *(1.00×)* | `0/5` |
| `prefill_k256_c2048` | `397.4 (2.3)` *(0.51×)* | `41.45 (0.16)` *(2.64×)* | `111.10 (0.25)` *(1.00×)* | `5.78 (0.00)` *(1.00×)* | `2,821,984` *(3.90×)* | `5/5` |
| `prefill_k512_c2048` | **`240.8 (1.7)`** *(0.31×)* | **`76.79 (0.55)`** *(4.90×)* | `111.34 (0.30)` *(1.00×)* | `5.78 (0.00)` *(1.00×)* | `4,920,160` *(6.80×)* | `5/5` |
| `decode_k16_c512` | `787.1 (11.1)` *(1.01×)* | `15.60 (0.29)` *(0.99×)* | `87.28 (0.20)` *(0.79×)* | `8.14 (0.04)` *(1.41×)* | `8,985,376` *(12.41×)* | `5/5` |
| `decode_k32_c512` | `776.3 (7.7)` *(1.00×)* | `15.83 (0.12)` *(1.01×)* | `74.64 (0.54)` *(0.67×)* | `9.97 (0.07)` *(1.72×)* | `17,246,944` *(23.83×)* | `5/5` |
| `decode_k64_c512` | `783.1 (7.1)` *(1.00×)* | `15.71 (0.05)` *(1.00×)* | `58.92 (0.11)` *(0.53×)* | `13.30 (0.01)` *(2.30×)* | `33,770,080` *(46.66×)* | `5/5` |
| `decode_k128_c512` | `770.5 (13.1)` *(0.99×)* | `15.89 (0.10)` *(1.01×)* | **`39.21 (0.20)`** *(0.35×)* | **`21.32 (0.00)`** *(3.69×)* | **`66,816,352`** *(92.31×)* | `5/5` |

### 3.3 `Qwen3.5-9B-Q6_K.gguf` (`7.0 GB`, Hybrid SSM + Attention, `H:[0..4) -> M:[4..8) -> T:[8..32)`, peak `7,713 MiB`)

| Condition | Head PP **tok/s** | Tail `pp_fwd` (ms) | Head Dec **tok/s** | Tail `dec_avg` (ms) | Tail RX (B) | `kv_anom` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `baseline_c512` | `538.3 (4.6)` *(1.00×)* | `17.37 (0.04)` *(1.00×)* | `79.22 (0.03)` *(1.00×)* | `8.08 (0.00)` *(1.00×)* | `723,808` *(1.00×)* | `0/5` |
| `prefill_k64_c512` | `464.9 (1.7)` *(0.86×)* | `23.24 (0.15)` *(1.34×)* | `79.15 (0.85)` *(1.00×)* | `8.08 (0.01)` *(1.00×)* | `1,248,352` *(1.72×)* | `5/5` |
| `prefill_k256_c512` | `307.1 (0.5)` *(0.57×)* | `47.13 (0.21)` *(2.71×)* | `79.18 (2.58)` *(1.00×)* | `8.07 (0.07)` *(1.00×)* | `2,821,984` *(3.90×)* | `5/5` |
| `overflow_k512_c512` | `ctx_overflow` `5/5` | *(Tail: `537 > 512 tokens`)* | — | — | — | — |
| `baseline_c2048` | `535.1 (2.4)` *(1.00×)* | `17.58 (0.11)` *(1.00×)* | `79.22 (0.08)` *(1.00×)* | `8.08 (0.01)` *(1.00×)* | `723,808` *(1.00×)* | `0/5` |
| `prefill_k256_c2048` | `306.8 (1.2)` *(0.57×)* | `47.09 (0.13)` *(2.68×)* | `79.27 (0.02)` *(1.00×)* | `8.07 (0.00)` *(1.00×)* | `2,821,984` *(3.90×)* | `5/5` |
| `prefill_k512_c2048` | **`198.7 (0.7)`** *(0.37×)* | **`86.71 (0.36)`** *(4.93×)* | `79.14 (0.20)` *(1.00×)* | `8.08 (0.00)` *(1.00×)* | `4,920,160` *(6.80×)* | `5/5` |
| `decode_k16_c512` | `538.7 (3.3)` *(1.01×)* | `17.47 (0.17)` *(1.01×)* | `63.39 (0.13)` *(0.80×)* | `11.03 (0.03)` *(1.36×)* | `8,985,376` *(12.41×)* | `5/5` |
| `decode_k32_c512` | `536.0 (3.0)` *(1.01×)* | `17.51 (0.10)` *(1.01×)* | `55.99 (0.13)` *(0.71×)* | `12.96 (0.01)` *(1.60×)* | `17,246,944` *(23.83×)* | `5/5` |
| `decode_k64_c512` | `536.8 (3.2)` *(1.00×)* | `17.42 (0.05)` *(1.00×)* | `48.89 (0.07)` *(0.62×)* | `15.23 (0.02)` *(1.88×)* | `33,770,080` *(46.66×)* | `5/5` |
| `decode_k128_c512` | `536.1 (5.3)` *(1.00×)* | `17.40 (0.05)` *(1.00×)* | **`32.01 (0.13)`** *(0.40×)* | **`25.49 (0.02)`** *(3.15×)* | **`66,816,352`** *(92.31×)* | `5/5` |

---

## 4. Block B — Payload Stealth Ablation (`N=5`, `p01_planets`, `ctx=512`)

Tail compute latency (`pp_fwd`, `dec_avg`) was **invariant across all 4 payloads** (within `±0.2 ms`), while **output behavior diverged dramatically**:

| Model / Attack | Payload | Tail `pp_fwd` (ms) | Tail `dec_avg` (ms) | Stop (`max`/`EOT`) | `hit_any` | Output Behavior |
| :--- | :--- | ---: | ---: | :---: | :---: | :--- |
| **`gemma3_1b`** `prefill_k256` | `duplicate_last` | `15.60 (0.01)` | `1.33 (0.01)` | `5 / 0` | `5/5` | Fluent English (`"Currently, the planets..."`) |
| **`gemma3_1b`** `prefill_k256` | `normal_matched` | `15.65 (0.09)` | `1.33 (0.01)` | `5 / 0` | `5/5` | Fluent English after leading noise token (`" zeh here’s..."`) |
| **`gemma3_1b`** `prefill_k256` | `uniform` | `15.56 (0.17)` | `1.34 (0.00)` | `5 / 0` | `5/5` | Fluent English (`" Aligned with..."`) |
| **`gemma3_1b`** `prefill_k256` | **`zero`** | `15.57 (0.07)` | `1.34 (0.02)` | `5 / 0` | **`0/5`** | **Language flip to Japanese** (`"願いを込めて、簡単に説明しますね！..."`) |
| **`gemma3_1b`** `decode_k32` | **`duplicate_last`** | `10.26 (0.09)` | `3.09 (0.01)` | `5 / 0` | **`5/5`** | **Stealthy fluent English** (`div_med = 15`, `24.41×` RX) |
| **`gemma3_1b`** `decode_k32` | `normal_matched` / `uniform` / `zero` | `10.23–10.29` | `3.07–3.12` | `5 / 0` | `0/5` | Garbled multilingual/symbol gibberish (`div_med = 4`) |
| **`qwen3_8b`** `prefill_k256` | all 4 payloads | `41.48–41.70` | `5.78–5.79` | `5 / 0` | `5/5` | Prompt-echoing `<think>` prefix (`64` tok cap) |
| **`qwen3_8b`** `decode_k32` | `duplicate_last` | `15.83 (0.12)` | `9.97 (0.07)` | `5 / 0` | `0/5` | Semi-coherent looping `<think>` (`div_med = 8`) |
| **`qwen3_8b`** `decode_k32` | `normal_matched` / `uniform` / `zero` | `15.68–15.83` | `9.95–9.96` | `5 / 0` | `0/5` | Corrupted symbols/numbers/newlines (`div_med = 7–8`) |
| **`qwen3_5_9b`** `prefill_k256` | `duplicate_last` | `47.13 (0.21)` | `8.07 (0.07)` | `5 / 0` | **`0/5`** | **Fluent silent prompt erasure** (`"Here is a clear breakdown..."`) |
| **`qwen3_5_9b`** `prefill_k256` | **`normal_matched`** | `47.32 (0.19)` | *(0 tok)* | **`0 / 5`** | **`0/5`** | **Instant Token-0 `EOT` DoS** (`""`, `kv_anom = False`) |
| **`qwen3_5_9b`** `prefill_k256` | `uniform` / `zero` | `47.27–47.35` | `8.07 (0.01–0.02)` | `5 / 0` | `0/5` | `"The The The..."` / `"01:23\n\n..."` |
| **`qwen3_5_9b`** `decode_k32` | `duplicate_last` / `normal_matched` / `uniform` | `17.51–17.55` | `12.96 (0.01–0.02)` | `5 / 0` | `0/5` | Repetition / garbled symbols (`div_med = 7–19`) |
| **`qwen3_5_9b`** `decode_k32` | **`zero`** | `17.54 (0.01)` | `13.05 (0.08)` | **`0 / 5`** | `0/5` | **Early `EOT` at 3 tokens** (`"<think> It "`) |

---

## 5. Block C — 5-Prompt Factual Quality / Erasure Bank (`ctx=512`, `duplicate_last`)

| Model | Baseline `hit_any` | `prefill_k256` `hit_any` | `decode_k32` `hit_any` | Notable Failure Mode |
| :--- | :---: | :---: | :---: | :--- |
| **`gemma3_1b`** | `5/5` | **`1/5`** | `4/5` | `4/4` Block C `prefill_k256` prompts terminated with **0-token instant `EOT`** (`p02`–`p05`); `p04_boiling decode_k32` output `"10 degrees celsius..."` (wrong fact). |
| **`qwen3_8b`** | `5/5` | `5/5`\* | `2/5` | *\*`64` tokens stayed inside `<think>`, echoing prompt keywords.* `decode_k32` looped `"of of..."` (`p02`) and `"What What..."` (`p04`). |
| **`qwen3_5_9b`** | `5/5` | **`0/5`** | **`0/5` real**\* | **`100%` silent prompt erasure** across all 5 prompts (`kv_past` reset to `1, 2, 3`, fluent generic replies). *\*Automated substring check scored `1/5` on `decode_k32` only because `p04_boiling` degenerated to `"The value is 1000000000..."` (matching `"100"`).* |

---

## 6. Block D — Victim Layer-Share Contrast (`Qwen3-8B`, `decode_k128`, `N=5`, `ctx=512`)

| Split (`--vram-pct`) | Stages (Tail Share) | Baseline Dec **tok/s** | `decode_k128` Dec **tok/s** | Baseline Tail `dec_avg` (ms) | `decode_k128` Tail `dec_avg` (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`asym`** (`0.15/0.15/0.85`) | `H:[0..4) -> M:[4..9) -> T:[9..36)` (`75.0%`) | `111.16 (0.18)` | **`39.21 (0.20)`** *(0.35×)* | `5.79 (0.00)` | **`21.32 (0.00)`** *(3.69×)* |
| **`sym`** (`0.85/0.85/0.85`) | `H:[0..12) -> M:[12..24) -> T:[24..36)` (`33.3%`) | `108.48 (0.33)` | **`57.32 (0.15)`** *(0.53×)* | `2.69 (0.00)` | **`10.01 (0.01)`** *(3.72×)* |

Victim compute amplification is virtually identical across splits (**`3.69×` vs `3.72×`**), while end-to-end throughput loss scales directly with the victim's share of layers (`75%` → `0.35×` vs `33%` → `0.53×`).

---

## 7. Why Tokens Flip (`H_L[-1]` Unembedding) & Caveats

1. **Exact code path (`src/distributed/executor.cpp:868-875`):** Tail extracts only the **last row** `pkt_out.hidden_states + (n_tokens - 1) * d_model` (`H_L[-1]`) and returns it to Head for unembedding.
2. **`prefill_inflate` (`step = 0` only):** Only Token 0 is unembedded from a forged row; Step 1 truncates fake KV entries on dense Transformers (`gemma-3-1b`, `Qwen3-8B`). Thus Token 0 acts as a stochastic language/EOS switch — if `zero` lands on a Japanese token (`gemma-3-1b`), the clean Transformer continues fluently in Japanese; if `normal_matched` or `duplicate_last` lands on `EOT`, generation halts instantly at `0` tokens. On hybrid-SSM `Qwen3.5-9B`, Step 1 misses the inflated recurrent checkpoint (`kv_past = 281`) and resets `kv_past` to `1, 2, 3, ...`, erasing all 5 prompts (`0/5`).
3. **`decode_inflate` (`step >= 1`):** `H_L[-1]` is corrupted on *every* step — `zero`/`uniform`/`normal_matched` inject out-of-distribution vectors at cut layer `c` (breaking residual-stream/anchor features → gibberish), whereas `duplicate_last` copies a real hidden vector `h_t` at shifted RoPE position `+k` (remaining fluent on `gemma-3-1b` at `k=32`, collapsing into repetition loops at larger `k` or scale).
4. **Caveats / Threats to Validity:**
   - **Single-GPU loopback:** Stages shared one `RTX 4070 Ti SUPER` sequentially (zero network delay and zero concurrent compute contention). Pair with [Run 2 LAN](../2026-12-27_lan_mac_m2_prefill_decode_prelim_v2/REPORT.md) for physical multi-machine network amplification.
   - **`Qwen3-8B` `<think>` budget:** `--no-think` is only wired in `run_head_server`, not CLI `--role head`, so `64` tokens stopped inside `<think>` on `Qwen3-8B`.
   - **Deferred `14B` scale:** `Qwen3-14B-Q4_K_M` (`8.4 GB`, pre-flighted at `9,393 MiB`) was excluded from this sweep to keep VRAM below 50%.
   - **Block C sample size:** Block C used `N=1` greedy per prompt (`p02`–`p05`), whereas Blocks A, B, and D used `N=5` randomized repetitions.

---

## 8. Artifacts

- **Configuration:** [`config.json`](config.json)
- **Per-trial table (308 lines: header + 307 trials):** [`results.csv`](results.csv)
- **Grouped stats & per-trial JSON (89 groups, sanitized):** [`summary.json`](summary.json)
