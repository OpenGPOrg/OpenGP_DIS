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

## Completed Runs

| Run ID | Status | Testbed | Models | Attacks | Key Takeaway |
| :--- | :---: | :--- | :--- | :--- | :--- |
| [`2026-12-27_lan_mac_m2_prefill_decode_prelim`](2026-12-27_lan_mac_m2_prefill_decode_prelim/REPORT.md) | **Preliminary (`N=2`)** | Linux i5-7200U (Head + Attacker) → Mac M2 Metal (Tail) over Wi-Fi LAN | `Qwen2-0.5B-Q4_K_M`, `Qwen3.5-4B-Q4_0` | `prefill_inflate` (`k=64,256`), `decode_inflate` (`k=16,32`) | On `4B`, `decode_k32` cuts decode to **33%** (`8.01 → 2.68 tok/s`, Mac **~6.15×** latency, **16.27×** RX) with `0 B` Head delta; `prefill_k256` cuts prefill to **39%** (**6.59×** Mac compute) and confirms hybrid-SSM silent prompt erasure via Step-1 `reset_kv_cache()`. |

---

## Planned Runs

| Planned Scope | Requirements |
| :--- | :--- |
| **Camera-ready `prefill_inflate` + `decode_inflate` sweep** | `N >= 5` (median + IQR), `--log-all-steps` for direct baseline Metal decode timing, `ctx_size ∈ {512, 2048}`, overflow cliff (`n_prompt + k > ctx_size`), all 4 payloads (`duplicate_last`, `normal_matched`, `uniform`, `zero`), optional `Ornith-1.5-9B-Q4_K_M`. |
| **`kv_desync` recall evaluation** | Long-context needle-in-haystack prompts (`pos_ids[0] = 0`, `16`), demonstrating recall collapse with zero byte/latency anomaly. |
| **`omission_or_stall` & framing** | Drop/stall latency baseline on `OGPA v1` and eviction/TTR evaluation under `OGPA v2`. |
| **`OGPA v2` 2×2 matrix** | Q1–Q4 comparison (`attack × --security none|strict`) across `0.5B` and `4B`+ models. |
