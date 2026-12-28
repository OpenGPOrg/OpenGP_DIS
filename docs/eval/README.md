# Track A Evaluation Archive (`docs/eval/`)

Structured archive for empirical Track A pipeline-security evaluations on `exp/pipeline-attack-eval` (and later `exp/pipeline-auth-defense` `OGPA v2` 2×2 comparisons).

## Directory Convention

Each evaluation run lives in its own dated, self-contained folder:

```text
docs/eval/<YYYY-MM-DD>_<env>_<scope>/
├── REPORT.md       # Findings, tables, caveats, and threats to validity
├── config.json     # Exact hardware, commit, topology, model, and CLI parameters
├── results.csv     # Per-trial flat metrics
└── summary.json    # Grouped statistics and per-trial telemetry (no private IPs/paths)
```

Keep raw logs out of git (under gitignored `logs/`). Sanitize LAN IPs and local usernames/home paths before committing JSON/CSV artifacts.

---

## Metric & Abbreviation Glossary

Reports inside `docs/eval/` are written to be read standalone. The table below defines every column header, log field, and shorthand used across runs.

| Term / Abbreviation | Definition |
| :--- | :--- |
| **`H:[a..b) -> M:[b..c) -> T:[c..L)`** | Pipeline stage split across half-open transformer layer ranges `[start..end)`. **`H`** = Stage 0 (`Head`, Linux CPU: tokenizer, embeddings, layers `[a..b)`, final LM head/sampler); **`M`** = Stage 1 (Middle/intermediate malicious worker, Linux CPU: layers `[b..c)` + attack injection); **`T`** = Stage 2 (`Tail`, honest Apple M2 Metal GPU victim: layers `[c..L)`). **`L`** is the model's total layer count. |
| **`pp` / `Head Prefill (ms / tok/s)`** | End-to-end prompt-processing latency (`prefill_ms`) and throughput (`prompt_tokens / prefill_s`, reported as `prefill_tps`) measured at Stage 0 (`Head`) from sending the prefill activation (`step = 0`) until receiving the Tail's prefill hidden state. |
| **`dec` / `Head Decode (ms / tok/s)`** | End-to-end autoregressive generation latency (`decode_ms`) and throughput (`decode_tps`) measured at Stage 0 (`Head`) across decode steps (`step >= 1`, `max_tokens = 24`). |
| **`Head TX / RX`** | Total activation/hidden-state bytes transmitted (`tx_bytes`) and received (`rx_bytes`) by Stage 0 (`Head`) over the entire trial. Under inflation attacks, Stage 1 appends tokens downstream of Head and Tail sends only the final token's hidden state back, so Head TX/RX stays unchanged. |
| **`pp_fwd` / `Mac pp_fwd (ms)` / `Mac Prefill Fwd (ms)`** | Worker forward-pass compute duration (`forward_ms`) logged by the Stage 2/Tail Mac M2 Metal worker for `step = 0` (`reasoning_.forward_packet(...)` only, excluding network transit). |
| **`dec_avg` / `Mac dec_avg (ms/step)` / `Mac Decode Avg Fwd (ms/step)`** | Mean per-step forward-pass compute duration (`forward_ms`) across logged decode steps (`step >= 1`) on the Stage 2/Tail Mac M2 Metal worker. Without `--log-all-steps`, clean `n_in == 1` steps are skipped; with `--log-all-steps`, all `23` decode steps are averaged. |
| **`Linux S1 Fwd (ms)` (`lin_pp`, `linux_pp_fwd_ms`, `linux_dec_avg_fwd_ms`)** | Stage 1 (malicious Linux CPU worker) forward-pass compute time (`forward_ms`) for `step = 0` (`lin_pp`) and mean across `step >= 1` (`linux_dec_avg_fwd_ms`). Excludes network transit and post-forward attack injection. |
| **`Head S0 + LAN (ms)` (`head_s0_plus_lan_ms`)** | Residual prefill latency outside Stage 1 and Stage 2 forward passes: `prefill_ms - linux_pp_fwd_ms - mac_pp_fwd_ms`. Captures Stage 0 CPU compute, serialization/deserialization, Wi-Fi/TCP transit, and OS scheduling jitter. |
| **`Mac RX / TX`** | Total bytes received (`rx_bytes`) and transmitted (`tx_bytes`) by the Stage 2/Tail Mac M2 worker during the trial. `Mac RX` scales directly with inflated token count `n_in`. |
| **`k` (`--attack-extra-tokens`)** | Number of forged extra token rows appended to the activation packet by the malicious Stage 1 worker during an inflation attack (`prefill_inflate` on `step = 0`, `decode_inflate` on `step >= 1`). |
| **`n_in`** | Number of input token rows in an incoming activation tensor at a worker for a step (`25` for clean prefill, `1` for clean decode, `n_in + k` when inflated). |
| **`pos0_in`** | Starting KV/RoPE sequence position (`pos_ids[0]`) carried in the incoming activation header for a step. |
| **`kv_past`** | Worker's KV-cache sequence length (`get_n_past()`) immediately after executing a step. |
| **`kv_anom` (`kv_anomaly_seen`)** | Boolean parser flag set to `True` if any logged decode step (`step >= 1`) exhibits `pos0_in == 0`, `pos0_in != prev_kv_past`, or (only when `--log-all-steps` is disabled) a clean `n_in == 1` step appearing after a step-index gap (`step > prev_step + 1`). |
| **`N`** | Number of timed repetitions per condition (excluding the discarded warmup trial). |
| **`ctx_size`** | Allocated KV-cache / context window capacity in tokens (`512` in preliminary runs). |
| **`IQR`** | Interquartile range (`Q3 - Q1`), a robust spread metric planned for camera-ready `N >= 5` sweeps (preliminary `N=2` and `N=3` runs report median `[min, max]`). |
| **`tok/s`** | Tokens per second. |
| **`wire_dtype` / `kv_precision`** | Network activation dtype (`fp16` on intermediate hops; `final_hidden_dtype = fp32` on Tail→Head) and worker KV-cache storage dtype (`f16`). |

---

## Completed Runs

| Run ID | Status | Testbed | Models | Attacks | Key Takeaway |
| :--- | :---: | :--- | :--- | :--- | :--- |
| [`2026-12-27_lan_mac_m2_prefill_decode_prelim`](2026-12-27_lan_mac_m2_prefill_decode_prelim/REPORT.md) | **Preliminary (`N=2`)** | Linux i5-7200U (Head + Attacker) → Mac M2 Metal (Tail) over Wi-Fi LAN | `Qwen2-0.5B-Q4_K_M`, `Qwen3.5-4B-Q4_0` | `prefill_inflate` (`k=64,256`), `decode_inflate` (`k=16,32`) | On `4B`, `decode_k32` cuts decode to **33%** (`8.01 → 2.68 tok/s`, Mac **~6.15×** latency, **16.27×** RX) with `0 B` Head delta; `prefill_k256` cuts prefill to **39%** (**6.59×** Mac compute) and confirms hybrid-SSM silent prompt erasure via Step-1 `reset_kv_cache()`. |
| [`2026-12-27_lan_mac_m2_prefill_decode_prelim_v2`](2026-12-27_lan_mac_m2_prefill_decode_prelim_v2/REPORT.md) | **Preliminary v2 (`N=3`, `8776606`)** | Same 2-machine LAN testbed; native `--worker-placement gpu_last`, `prepare_links()` pre-connect, `--log-all-steps` | `Qwen2-0.5B-Q4_K_M`, `Qwen3.5-4B-Q4_0` | `prefill_inflate` (`k=64,256`), `decode_inflate` (`k=16,32`) | Direct baseline Metal decode measured (`0.5B`: `13.88 ms`, `k=32` **2.04×**; `4B`: `36.61 ms`, `k=32` **6.26×**, Head decode **30%** `8.49 → 2.56 tok/s`); `6/6` baselines `kv_anom=False`, `24/24` attacks `kv_anom=True`; pooled unattacked `S0+LAN` span narrower (`-41%` to `-48%`), but Wi-Fi/CPU jitter remains on `0.5B`. |
| [`2026-12-28_uni_cuda_rtx4070tis_prefill_decode`](2026-12-28_uni_cuda_rtx4070tis_prefill_decode/REPORT.md) | **Camera-Ready CUDA (`N=5`, `74bfe02`, 307 trials)** | All-CUDA 3-node loopback on `RTX 4070 Ti SUPER` (`16 GiB`, `asym` `0.15/0.15/0.85` + `sym` contrast) | `gemma-3-1b-it-Q4_K_M`, `Qwen3-8B-Q4_K_M`, `Qwen3.5-9B-Q6_K` | `prefill_inflate` (`k=64,256,512`, `ctx=512/2048` + overflow cliff), `decode_inflate` (`k=16..128`), 4 payloads, 5 prompts | `decode_k128` cuts decode to **35%–42%** (**3.15×–3.91×** Tail compute, **92.31×** RX / `66.8 MB` on `8B`/`9B`, **`0 B`** exact Head delta); `15/15` overflow cliffs caught in `18.2–18.4s`; `Qwen3.5-9B` `prefill_k256` gives **`0/5`** silent prompt erasure; `gemma-3-1b` `zero` flips to Japanese and `normal_matched` causes `5/5` Token-0 `EOT` on `9B`. |

---

## Planned Runs

| Planned Scope | Requirements |
| :--- | :--- |
| **Camera-ready `prefill_inflate` + `decode_inflate` sweep** | `N >= 5` (median + IQR), `--log-all-steps` for direct baseline Metal decode timing, `ctx_size ∈ {512, 2048}`, overflow cliff (`n_prompt + k > ctx_size`), all 4 payloads (`duplicate_last`, `normal_matched`, `uniform`, `zero`), optional `Ornith-1.5-9B-Q4_K_M`. |
| **`kv_desync` recall evaluation** | Long-context needle-in-haystack prompts (`pos_ids[0] = 0`, `16`), demonstrating recall collapse with zero byte/latency anomaly. |
| **`omission_or_stall` & framing** | Drop/stall latency baseline on `OGPA v1` and eviction/TTR evaluation under `OGPA v2`. |
| **`OGPA v2` 2×2 matrix** | Q1–Q4 comparison (`attack × --security none|strict`) across `0.5B` and `4B`+ models. |
