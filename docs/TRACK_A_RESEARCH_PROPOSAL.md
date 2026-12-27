# Track A Research & Engineering Proposal: Availability, Stealth Amplification, and KV-State Hardening for Decentralized Pipeline-Parallel LLM Inference

**Status:** Draft Proposal  
**Date:** 2026-12-24  
**Base Commit:** `7e81ceb` (`main`)  
**Current Branch:** `exp/pipeline-attack-eval`  
**Follow-Up Branch:** `exp/pipeline-auth-defense` (branched off `exp/pipeline-attack-eval` after Milestone M3)

---

## 1. Executive Summary & Branch Roadmap

**Core Thesis (Track A):** Decentralized pipeline-parallel LLM inference engines pass unauthenticated sequence metadata (`n_tokens`, `pos_ids`, `step_id`) between mutually untrusted worker stages. We systematically characterize the resulting **availability, stealth resource-amplification, and KV-cache state-desynchronization vulnerabilities**—including a newly observed *self-erasing prefill-inflation window* caused by causal masking plus Decode Step 1 KV truncation—audit whether the same trust assumptions appear across open-source distributed inference engines, and design/evaluate **`OGPA v2`**, a lightweight authenticated and anti-framing accountable pipeline protocol with automated fault eviction and recovery.

```text
main (clean upstream OpenGP_DIS — never receives fault-injection code)
 └── exp/pipeline-attack-eval      # Part I: Frozen Track A attack suite (OGPA v1) + baseline sweeps
      └── exp/pipeline-auth-defense # Part II: Toggleable OGPA v2 defense + 2×2 evaluation matrix
```

**Why this branch layout:**
- `exp/pipeline-attack-eval` stays frozen as the pre-defense (`OGPA v1`) artifact snapshot for reproducing raw attack baselines.
- `exp/pipeline-auth-defense` branches *from* `exp/pipeline-attack-eval` so both honest and adversarial workers speak `OGPA v2` and run from a single binary across the full `attack × defense` 2×2 matrix—preventing wire-protocol mismatch and build/instrumentation drift.
- Defense verification logic must live in isolated files (`include/distributed/pipeline_auth.h`, `src/distributed/pipeline_auth.cpp`) and must **never** read `cfg_.attack.*`.

---

## 2. Threat Model & Explicit Non-Goals

### 2.1 Trust Assumptions
| Entity | Trust Status | Notes |
| :--- | :--- | :--- |
| **Head node (`Stage 0`)** | **Trusted** | Runs tokenization, embedding lookup, `Stage 0` layers, `lm_head`, and sampling. Knows the exact ground-truth `(session_id, step_id, n_tokens, pos_ids)` for every step. |
| **Worker nodes $W_1, \dots, W_m$** | **Untrusted (Single Byzantine)** | At most one worker at any arbitrary stage position $j \in \{1, \dots, m\}$ (intermediate *or* tail) may deviate arbitrarily from the protocol: inflating tokens, forging `pos_ids`, replaying/skipping steps, stalling, dropping frames, sending invalid signatures, or falsely accusing an honest neighbor. |
| **Coordinator** | **Two explicit deployment assumptions** | **(a) Semi-trusted (default baseline):** distributes the initial worker public-key directory and relays fault reports/challenges, but cannot forge Head or worker Ed25519 signatures. **(b) Untrusted (stronger mode):** worker public keys are bound directly to `libp2p` `PeerID`s during connection setup, removing reliance on the Coordinator for key authenticity. |

> [!WARNING]
> **Transport Security Caveat (`ws://` Control Plane)**
> [`src/distributed/control_client.cpp:L27`](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/control_client.cpp#L27) currently rejects `wss://` (no TLS). Under plaintext `ws://`, a network MITM on the Coordinator link could tamper with initial public-key directory entries unless keys are pinned via `libp2p` `PeerID`s, tunneled (e.g., WireGuard/SSH), or upgraded to `wss://`. The paper must state this caveat explicitly.

### 2.2 Explicit Non-Goals (Out of Scope for Track A)
Reviewers penalize overclaiming far more than crisp boundaries. Track A **explicitly excludes**:
1. **Valid-shape activation-value poisoning, layer skipping (free-riding), and model substitution** — these obey valid `(n_tokens, pos_ids, step_id)` envelopes and belong to **Layer 2 compute integrity** (see related work: SVIP [arXiv:2410.22307, 2024], TOPLOC [arXiv:2501.16007, 2025], and Cihangiroglu & Nocera [arXiv:2607.19490, 2026]).
2. **Multi-worker collusion** (e.g., $W_j$ and $W_{j+1}$ colluding to conceal inflation or frame a third node).
3. **Activation-inversion / prompt-reconstruction privacy** (honest-but-curious workers inspecting raw hidden states).

---

## 3. Part I — Completing `exp/pipeline-attack-eval` (Attack Suite & Baseline Evaluation)

### 3.1 Complete Track A Attack Taxonomy

All attack modes remain **opt-in and disabled by default** (`--attack-mode none`), sharing one binary between honest and malicious workers via `AttackConfig` ([`include/distributed/config.h:L52-L58`](file:///home/suriya/Projects/OpenGP_DIS/include/distributed/config.h#L52-L58)).

| Attack Mode | Status | Hook Location | Target Invariant | Primary Effect |
| :--- | :--- | :--- | :--- | :--- |
| `prefill_inflate` | **Implemented** | [`executor.cpp:L678-L744, L818-L820`](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/executor.cpp#L678-L744) | `n_tokens` on `step_id == 0` | Stealth downstream compute/bandwidth amplification when $n_{\text{prompt}} + k \le \text{ctx\_size}$; context-overflow crash DoS when $n_{\text{prompt}} + k > \text{ctx\_size}$. |
| `decode_inflate` | **To add** | `worker_data_loop` (`!stage_.is_tail`, `step_id >= 1`) | `n_tokens == 1` on decode steps | Sustained per-token amplification across multiple decode steps (controlled by `--attack-step` or every decode step). |
| `kv_desync` | **To add** | `worker_data_loop` (`!stage_.is_tail`, `step_id >= 1`) | `pos_ids[0]` monotonicity | Forges `pos_ids[0] = 0` (`reset_kv_cache()`) or `pos_ids[0] = target < n_past` (`truncate_kv_cache(target)`) at [`executor.cpp:L782-L789`](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/executor.cpp#L782-L789). |
| `omission_or_stall` | **To add** (needed for defense eval) | `worker_data_loop` (pre-send, all workers incl. Tail) | Liveness & framing integrity | Drops packet, injects delay (`--attack-delay-ms`), corrupts wire bytes/signature, or sends false accusation to test timeouts & anti-framing. |

#### Detailed Rationale & Caveats per Attack

1. **`prefill_inflate` (already implemented)**
   - *Why we need it:* Establishes both regimes of unauthenticated sequence-length forwarding:
     - **Stealth amplification ($n_{\text{prompt}} + k \le \text{ctx\_size}$):** Observed empirically on `qwen2-0_5b-instruct-q4_k_m.gguf` (4 CPU nodes, `--temp 0 --seed 42`, `k = 100`): prefill jumped from `210.2 ms` to `456.2–469.7 ms` (**2.17×–2.23×**) while Head's `Net TX/RX` stayed byte-identical (`29.86 KB` / `3.54 KB`) and decode speed stayed flat (`24.48` vs `24.13–25.72 tok/s`). Why? Causal masking protects real KV slots `0..16`, and Decode Step 1 carries `pos_ids = [17]`, causing every downstream worker to call `truncate_kv_cache(17)` ([`executor.cpp:L782-L789`](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/executor.cpp#L782-L789)), erasing all 100 fake KV slots. With `--attack-payload duplicate_last`, even Token #1 stays on-manifold, producing fluent, on-topic English (`"Yes, I can provide information on planets..."`)—making the attack stealthy to naive output inspection, decode throughput monitoring, and Head byte counters.
     - **Context-overflow crash DoS ($n_{\text{prompt}} + k > \text{ctx\_size}$):** Hits [`reasoner_engine.cpp:L913-L917`](file:///home/suriya/Projects/OpenGP_DIS/src/reasoner/reasoner_engine.cpp#L913-L917) (`Context limit reached`), breaks `worker_data_loop` ([`executor.cpp:L791-L794`](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/executor.cpp#L791-L794)), and hangs the Head until `io_timeout_ms` (`600 s`).
   - *Caveat:* On `qwen2-0_5b-instruct` (bilingual), `normal_matched` and `zero` flipped Token #1 to Chinese (and `zero` triggered early `EOT` at 4 tokens). Always evaluate *all four payloads* (`uniform`, `normal_matched`, `zero`, `duplicate_last`) rather than cherry-picking one.

2. **`decode_inflate` (to add)**
   - *Why we need it:* Shows that inflation is not a one-shot prefill nuisance. Inflating `n_tokens` from `1` to `1 + k` on every decode step forces downstream workers to run $(1+k)\times$ compute and bandwidth continuously, converting a `~200 ms` prefill bump into a severe sustained throughput collapse.
   - *Caveat:* Because Tail returns `last_ptr` (index `k`), non-`duplicate_last` payloads will corrupt every decoded token; report both `duplicate_last` (stealthy throughput drain) and `normal_matched`/`uniform` (throughput drain + corruption). Also watch the `pos_ids` progression: appended fake positions start at `pkt_out.pos_ids.back() + 1` and get truncated back to `n_past + 1` on the next honest step.

3. **`kv_desync` (to add)**
   - *Why we need it:* **Crucial proof that checking `n_tokens` or packet byte length alone is insufficient.** By altering only `pos_ids[0]` (e.g., `0` to trigger `reset_kv_cache()`, or `n_past / 2` to trigger `truncate_kv_cache()`) while leaving `n_tokens == 1` and payload size completely unchanged, an attacker produces **zero bandwidth signal and zero latency spike** while silently wiping downstream conversation memory.
   - *New CLI knobs to add:* `--attack-step <N>` (default `1`, `-1` for every decode step), `--attack-pos-override <int>` (default `0`), and `--attack-delay-ms <N>` (for `omission_or_stall`).
   - *Caveat:* On short prompts (`"can you tell me about planets?"`), a mid-generation KV reset can look subtly coherent; evaluating `kv_desync` **requires** a long-context recall / needle-in-haystack prompt (where wiping early context deterministically destroys recall accuracy).

4. **`omission_or_stall` (to add before defense evaluation)**
   - *Why we need it:* Essential to evaluate rational Byzantine attackers under `OGPA v2`—a rational attacker will **not** sign an illegally inflated header once commission proofs exist; instead, it will drop packets, stall, transmit malformed/unsigned bytes, or falsely accuse `prev_node_id`.

5. **Tail-Node Structural Boundary (Document Explicitly)**
   - [`decode_final_hidden`](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/communicator.cpp#L126) already rejects `n_tokens != 1` or mismatched `d_model` and ignores `pos_ids`. Moreover, the Tail has no downstream worker stages to amplify. Therefore, structural amplification (`prefill_inflate`, `decode_inflate`, `kv_desync`) applies to intermediate stages $W_1 \dots W_{m-1}$ (amplification proportional to downstream layers $m - j$, dropping to `0` at Tail $j = m$), whereas Tail participates in `omission_or_stall` and framing tests.

### 3.2 Deterministic Automated Sweep Runner (`scripts/run_attack_sweep.py`, gitignored)

- *Why we need it:* Manual terminal runs produced inconsistent attacker placement, stochastic sampling noise, and missing worker byte logs. An automated runner eliminates human error and produces publication-ready CSV/JSON artifacts directly.
- *Required capabilities:*
  1. Launch Coordinator (`coordinator/coordinator.py`), wait for readiness, then launch workers **sequentially** waiting for each `Registered as node_id=...` log line before starting the next. Because [`layer_planner.py:L103-L109`](file:///home/suriya/Projects/OpenGP_DIS/coordinator/layer_planner.py#L103-L109) sorts equal-score workers stably by registration order, this deterministically places the adversarial worker at Stage `1`, Stage `2`, or Tail (`3`).
  2. Always run Head with explicit `--temp 0 --seed 42` and capture full stdout/stderr of Coordinator, Head, and every worker.
  3. Parse Head's `[Pipeline]` banner, `[Stats]` lines, generated text, and every worker's `[Worker Step]` lines (`n_in`, `n_out`, `forward_ms`, `rx_bytes`, `tx_bytes`, `attack`) plus `[Worker Stats]` lines into structured JSON + CSV.
  4. Enforce per-trial watchdog timeout (e.g., `30 s` for non-overflow runs, `15 s` to classify `ctx_overflow` hang without waiting `600 s`).
- *Sweep matrix:*
  - **Context & inflation scaling:** `ctx_size ∈ {512, 2048, 4096}`, `k ∈ {0, 16, 32, 64, 128, 256, ctx-n_prompt, ctx-n_prompt+1}` (captures quadratic $O(N^2)$ attention scaling and the exact crash cliff).
  - **Attacker position:** Stage `1` (2 downstream stages, 12 layers), Stage `2` (1 downstream stage, 6 layers), Tail `3` (0 downstream stages) in a 4-node ring.
  - **Payloads:** `uniform`, `normal_matched`, `zero`, `duplicate_last`.
  - **Prompts:** 5–10 fixed prompts (short factual + reasoning + at least one long-context needle-in-haystack prompt for `kv_desync`).
  - **Repetitions:** `N >= 5` trials per cell (report median + IQR; note any outlier jitter).
- *Hardware caveat:* Running 4×2-thread CPU executors on one ThinkPad T470 introduces scheduling/thermal contention and loopback-only latency. Treat single-PC sweeps as functional verification and trend curves, and **run final paper measurements across at least 2 physical machines** (Linux PC + Mac on LAN, plus a GPU/WAN spot-check if available) and **at least 2 model scales** (e.g., `0.5B` and `4B`/`8B`).

### 3.3 Cross-System Architectural Audit

- *Why we need it:* Without cross-system evidence, reviewers will dismiss Track A as a single custom-codebase bug report. Showing whether unauthenticated sequence-length / KV-position forwarding is a recurring architectural pattern across decentralized inference engines elevates the paper from an engineering PR to a systems-security study.
- *Candidate systems to inspect:*
  1. **Petals** (Hivemind-based P2P pipeline forwarding)
  2. **exo** (consumer-device distributed pipeline/tensor mesh)
  3. **llama.cpp RPC** (`rpc-server` — *explicitly note architectural difference:* centralized graph-RPC backend rather than autonomous peer-to-peer stage forwarding; compare trust assumptions honestly)
  4. **OpenGP_DIS** (this codebase)
- *Methodology & ethics caveats:*
  - Inspect actual source code at pinned commit hashes—never assert vulnerability from docs or assumptions.
  - Document per-system: (a) transport authentication, (b) `n_tokens` / tensor-shape validation, (c) `pos_ids` / KV-cache reset validation, (d) ctx-overflow behavior, and (e) blame/eviction support.
  - Reproduce vulnerabilities **only** on private local test instances—never on public volunteer swarms.
  - Follow coordinated/responsible disclosure before publishing any live vulnerability in external projects.

---

## 4. Part II — Defense Design (`exp/pipeline-auth-defense`)

Branch `exp/pipeline-auth-defense` from `exp/pipeline-attack-eval` once Milestones M1–M3 are frozen. Gate all defense behavior behind a session-wide CLI/config flag (e.g., `--security none|strict`) propagated in Master's `session_config` via Coordinator `PREPARE_TRANSPORT`, enabling the full 2×2 matrix from one binary.

### 4.1 Cryptographic Primitives & Key Management
- **Algorithms:** **Ed25519** (32 B public key, 64 B signature, ~40–60 µs sign/verify) + **SHA-256** (or **BLAKE2b-256**, 32 B digest).
- **Why asymmetric Ed25519 instead of HMAC:**
  - A *shared* session HMAC fails completely: any malicious worker $W_j$ holds the key and can forge valid tags for inflated `n_tokens` or spoofed `pos_ids`.
  - *Pairwise* HMACs prevent forging Head metadata, but **cannot** produce third-party verifiable fraud proofs (Coordinator/Head cannot prove whether $W_j$ lied when signing or $W_{j+1}$ fabricated the MAC).
- **Dependency trade-off & recommendation:**
  - OpenSSL `3.0.13` is installed on this Linux PC (and available via Homebrew on macOS), **but** linking OpenSSL introduces cross-platform CMake discovery friction on Windows/macOS.
  - **Recommended:** vendor single-file **Monocypher** (`vendor/monocypher/`, ~2 files, pure C99, zero external deps, Ed25519 + BLAKE2b) to match OpenGP's self-contained `vendor/` philosophy across both `libp2p` and `ipv4_tcp` builds.
- **Key registration:** On `REGISTER` (or `PREPARE_TRANSPORT`), each node generates an ephemeral Ed25519 keypair (or reuses its `libp2p` identity key in untrusted-Coordinator mode) and registers `pubkey`. Coordinator distributes `peer_pubkeys` alongside `peer_directory` in `ASSIGN_STAGE`.
  - *Caveat:* See Section 2.1 regarding plaintext `ws://` key-distribution risk; test/document `PeerID`-pinned keys if claiming an untrusted Coordinator.

### 4.2 `OGPA v2` In-Band Head-Signed Step Envelope (`HeadStepCert`)

Extend the `OGPA` binary frame (keeping `version = 1` supported when `--security none` and `version = 2` when `--security strict`).

**Head computes once per step (zero extra Coordinator RTT):**
```text
pos_ids_hash = H(pos_ids[0..n_tokens-1])                        // 32 bytes
M_step       = H("OGPA-STEP-V2" || session_id || step_id
                 || n_tokens || pos_ids_hash
                 || inter_dtype || final_dtype)
sig_head     = Ed25519_Sign(sk_head, M_step)                    // 64 bytes
```

`HeadStepCert = (pos_ids_hash, sig_head)` (`96 bytes`) travels inside every `OGPA v2` packet for that step (both `ACT_INTERMEDIATE` and `ACT_FINAL_HIDDEN`, with empty `pos_ids_hash` / `n_tokens == 1` checked on return if strict).

**Pre-execution verification on every worker $W_j$ (before `reset_kv_cache`, `truncate_kv_cache`, or `forward_packet`):**
1. Verify `Ed25519_Verify(pk_head, M_step, sig_head)` using the *packet's* `session_id`, `step_id`, `n_tokens`, `H(pos_ids)`, `inter_dtype`, `final_dtype`.
2. Enforce `step_id == expected_step_id` (monotonic per session; blocks replay and step skipping).
3. Enforce `next_layer == stage_.layer_start` and `msg.payload.size() == n_tokens * d_model * sizeof(dtype)`.
4. Enforce `target_past <= kv_cache.get_capacity()` and `target_past + n_tokens <= effective_ctx` (blocks `ctx_overflow` DoS).

**Guarantee:** Deterministically blocks `prefill_inflate`, `decode_inflate`, `kv_desync`, `ctx_overflow`, and replay/step-skip with **zero extra network round trips**.

### 4.3 Worker Hop Signatures & Anti-Framing Blame Protocol

Classical *PeerReview* (Haeberlen et al., SOSP 2007) distinguishes **commission faults** (signed invalid messages) from **omission faults** (drops, stalls, unsigned garbage). `OGPA v2` handles both explicitly:

**Every sender $W_j$ signs its outgoing hop packet:**
```text
payload_hash = H(payload)                                       // 32 bytes (computed once)
M_hop        = H("OGPA-HOP-V2" || session_id || step_id
                 || sender_node_id || receiver_node_id
                 || next_layer || final_norm_applied
                 || n_tokens || d_model || pos_ids_hash
                 || payload_hash)
sig_sender   = Ed25519_Sign(sk_sender, M_hop)                   // 64 bytes
```

*(Note: `pos_ids_hash` and `sig_head` are already inside the frame; `sig_sender` adds `64 bytes`. On the happy path, `payload_hash` is computed once by sender and once by receiver—microseconds even for 30 KB prefill.)*

**Two fault-handling paths (never evict on an unverified accusation):**

| Fault Class | Example | Evidence Available to $W_{j+1}$ | Coordinator/Head Action | False-Positive Risk |
| :--- | :--- | :--- | :--- | :--- |
| **1. Commission Fault** | $W_j$ sends inflated `n_tokens`, spoofed `pos_ids`, or mismatched `HeadStepCert` with a **valid** `sig_sender` | Self-contained cryptographic **Fraud Proof**: `(session_id, step_id, bad_header, pos_ids_hash, payload_hash, head_cert, sig_sender)` (~220 B, no full tensor needed!) | Verify `sig_sender` is valid for `bad_header` AND `bad_header` contradicts `head_cert` (or `step_id` / `next_layer` / `ctx`). **Immediately quarantine & evict $W_j$.** | **0%** (unforgeable without `sk_Wj`) |
| **2. Omission / Invalid-Sig / Framing Fault** | $W_j$ drops packet, stalls past step deadline, sends garbage/bad `sig_sender`, OR malicious $W_{j+1}$ falsely accuses honest $W_j$ | **Pair-ambiguous:** no valid `sig_sender` on invalid data | Run **fault-path-only Witness Challenge**: Coordinator asks $W_j$ to upload its signed hop packet for `(session_id, step_id)` (or relay through Head for 1 step). <br>• If $W_j$ fails to produce a valid packet matching `head_cert` before deadline → **fault on $W_j$**. <br>• If $W_j$ produces a valid packet matching `head_cert` → Coordinator delivers it to $W_{j+1}$ as witness; if $W_{j+1}$ fails to advance/ack → **fault on $W_{j+1}$**. <br>• For unresolvable transient network partitions, increment **edge suspicion** on `(W_j, W_{j+1})` and avoid pairing them rather than blindly evicting an honest node. | **0% false eviction** on honest nodes under framing (worst case: edge re-routing / retry latency) |

> [!NOTE]
> **Subtle Edge Case — Rational Sender Replay:** In Case 2, a malicious $W_j$ could stall initially and only deliver a valid packet when challenged by the Coordinator. Bound that abuse with a **per-node challenge budget** (e.g., max 2 witness challenges per session before soft-quarantining from the session) so an attacker cannot force every decode step through the Coordinator without consequence.

### 4.4 Automated Eviction & Session Recovery (`coordinator/coordinator.py`)
- Add control messages: `FAULT_REPORT`, `CHALLENGE_STEP`, `CHALLENGE_RESPONSE`, `NODE_QUARANTINED`.
- Maintain a per-session `quarantined` set and `(src, dst)` edge-suspicion map in `CoordinatorServer`.
- On confirmed eviction or edge re-plan: broadcast `UNLOAD_STAGE`, exclude the quarantined node (or avoid the suspect edge), re-run `plan_pipeline_stages` on healthy nodes, reassign stages, and replay from Head's cached prompt tokens (zero user-visible failure as long as healthy nodes $\ge$ minimum required capacity).
- *Caveat:* Recovery replays prefill across the new ring—report **time-to-recover (TTR)** honestly as a function of prompt length and model load time.

### 4.5 Wire-Overhead Scaling Analysis (Exact Byte Math)

Adding `pos_ids_hash` (`32 B`) + `sig_head` (`64 B`) + `sig_sender` (`64 B`) = **`+160 bytes/packet`** (assuming fixed-width header fields in `OGPA v2`):

| Model (`d_model`) | Packet Type (`fp16` inter / `fp32` final) | `OGPA v1` Bytes | `OGPA v2` Bytes | Overhead (%) |
| :--- | :--- | ---: | ---: | ---: |
| `Qwen2-0.5B` (`896`) | 17-tok prefill (`ACT_INTERMEDIATE`) | `30,572 B` | `30,732 B` | **+0.52%** |
| `Qwen2-0.5B` (`896`) | 1-tok decode (`ACT_INTERMEDIATE`) | `1,836 B` | `1,996 B` | **+8.71%** |
| `Qwen2-0.5B` (`896`) | Tail return (`ACT_FINAL_HIDDEN`, `fp32`) | `3,624 B` | `3,784 B` | **+4.42%** |
| `8B` (`4096`) | 1-tok decode (`ACT_INTERMEDIATE`) | `8,236 B` | `8,396 B` | **+1.94%** |
| `70B` (`8192`) | 1-tok decode (`ACT_INTERMEDIATE`) | `16,428 B` | `16,588 B` | **+0.97%** |

*Caveat:* Decode percentage overhead looks high on `0.5B` only because `0.5B` decode packets are tiny (`1.8 KB`). Always present overhead across model scales (`0.5B` → `4B/8B` → `70B` analytically or empirically) so reviewers see the constant `160 B` amortization. Note also that `sig_head` + `sig_sender` CPU time (~100–200 µs per hop) is tiny relative to multi-millisecond layer compute (`~40–60 ms` per decode step on CPU).

---

## 5. Part III — Evaluation Matrix & Paper Deliverables

> [!NOTE]
> **Evaluation Archive:** Preliminary and future multi-machine empirical runs (configurations, sanitized CSV/JSON outputs, reports, and caveats) are tracked in [`docs/eval/README.md`](eval/README.md).

### 5.1 The 2×2 Evaluation Matrix
| Quadrant | `--attack-mode` | `--security` | Purpose & Primary Metrics |
| :--- | :--- | :--- | :--- |
| **Q1: Baseline** | `none` | `none` | Clean prefill ms, decode tok/s, per-hop TX/RX bytes, deterministic Token #1 / full-reply hash. |
| **Q2: Unprotected Attack** | `prefill_inflate`, `decode_inflate`, `kv_desync`, `omission_or_stall` | `none` | Amplification factor vs `k`, `ctx_size`, and position `j`; crash/hang rate at `n+k > ctx`; stealth metrics (Head TX/RX delta, decode tok/s delta, English fluency / long-context recall accuracy). |
| **Q3: Honest Defense Overhead** | `none` | `strict` | Prefill/decode latency delta (ms, %), CPU crypto time (µs), per-packet byte overhead (B, %), scaling across model sizes. |
| **Q4: Defended Attack** | All modes + **framing** (`false_accuse`) + **rational omission** | `strict` | Block rate (target 100% for Track A attacks), commission eviction accuracy (100%, 0% FP), framing resistance (0% honest eviction), witness challenge latency, end-to-end recovery time (TTR). |

### 5.2 Target Tables & Figures
1. **Fig. 1 — Prefill & Decode Amplification Curves:** `forward_ms` and worker `tx_bytes` vs `extra_tokens k` for `ctx_size ∈ {512, 2048, 4096}`, annotated with the exact `ctx_size` crash cliff and flat Head TX/RX line.
2. **Fig. 2 — Attacker Position Sensitivity:** Amplification vs stage position $j \in \{1, 2, 3\}$ (2 vs 1 vs 0 downstream stages).
3. **Table 1 — Stealth Window Comparison by Payload:** `uniform`, `normal_matched`, `zero`, `duplicate_last` (prefill slowdown, decode tok/s, Head TX/RX delta, Token #1 divergence, language flip, early EOT rate).
4. **Table 2 — `kv_desync` Recall Impact:** Long-context needle-in-haystack accuracy vs forged `pos_ids[0]` (showing zero byte/latency anomaly).
5. **Table 3 — Cross-System Architectural Audit:** Petals vs exo vs `llama.cpp` RPC vs OpenGP (`OGPA v1` vs `OGPA v2`).
6. **Table 4 — `OGPA v2` Overhead & Attribution Accuracy:** Latency/byte overhead (Q3 vs Q1) + detection, eviction, false-positive, and TTR across commission, omission, and framing attackers (Q4).

---

## 6. Caveats & Reviewer Pushback Matrix

| Likely Reviewer Critique | Reality Check | Required Mitigation in Proposal |
| :--- | :--- | :--- |
| *"Head-signed headers are just textbook validation, not research."* | **True** if presented alone. | Frame `HeadStepCert` as Layer 1 baseline; pair with (a) the stealthy causal-mask + Step-1 KV-truncation finding, (b) `kv_desync` stealth attack, (c) cross-system audit of 3–4 real engines, and (d) anti-framing omission/commission blame attribution + live recovery. |
| *"A rational attacker won't sign an inflated header."* | **True** — invalid-sig/drop bypasses pure commission proofs. | Explicitly model `omission_or_stall` and `false_accuse` framing attackers; implement witness-challenge fallback + edge suspicion + challenge budget (Section 4.3). |
| *"Why didn't you detect value poisoning / lazy workers?"* | Outside protocol metadata layer; already targeted by SVIP/TOPLOC/Cihangiroglu (2026). | State clearly as a non-goal (Section 2.2) and discuss combining `OGPA v2` with Layer 2 activation verification as future work. |
| *"Single-repo findings in a custom engine."* | Weakens generalizability. | Complete the cross-system audit (Section 3.3) on Petals, exo, and `llama.cpp` RPC at pinned commits. |
| *"Plaintext `ws://` allows MITM during key exchange."* | Real gap in `control_client.cpp:L27`. | Acknowledge explicitly; offer `libp2p` `PeerID` key binding (or document TLS/`wss://` prerequisite). |
| *"All numbers are from one 2-thread laptop CPU."* | High scheduling jitter and loopback-only latency. | Validate core plots on Linux PC + Mac LAN (and larger 4B/8B model); report median + IQR over `N >= 5` trials. |
| *"0.5B decode byte overhead is ~8.7%!"* | True due to tiny `1.8 KB` packets. | Report exact formula (`+160 B/pkt`) across `0.5B`, `8B`, and `70B` (drops to `~1–2%` at realistic distributed model sizes). |

---

## 7. Implementation Checklist & Milestones

### Phase A — Complete & Freeze `exp/pipeline-attack-eval`
- [ ] **M1 (Attack Suite):** Commit current `AttackConfig` / RNG / telemetry fixes; add `decode_inflate`, `kv_desync`, and `omission_or_stall` flags (`--attack-step`, `--attack-pos-override`, `--attack-delay-ms`); rebuild `build/opengp_executor`.
  - *Exit criterion:* Each mode triggers cleanly on intermediate workers, logs `[Worker Step]` accurately, and leaves honest workers (`--attack-mode none`) bit-identical to baseline.
- [ ] **M2 (Sweep Harness & Baseline Data):** Implement `scripts/run_attack_sweep.py` (gitignored); verify deterministic stage placement (`j = 1, 2, 3`); collect Q1 + Q2 datasets on ThinkPad T470 (functional verification) and Linux PC + Mac LAN across `ctx_size ∈ {512, 2048, 4096}`, all 4 payloads, and at least 2 model scales.
  - *Exit criterion:* Complete CSV/JSON artifacts reproducing Figures 1–2 and Tables 1–2.
- [ ] **M3 (Cross-System Audit & Freeze):** Audit Petals, exo, and `llama.cpp` RPC source code (with private local repros where feasible); record findings in Table 3; tag `exp/pipeline-attack-eval` as frozen baseline (`track-a-v1-baseline`).

### Phase B — Build & Evaluate `exp/pipeline-auth-defense`
- [ ] **M4 (`OGPA v2` Crypto & Header Auth):** Branch `exp/pipeline-auth-defense` off `exp/pipeline-attack-eval`; vendor Monocypher (or confirm OpenSSL choice); implement `pipeline_auth.{h,cpp}`, `--security none|strict`, `HeadStepCert` signing/verification, and monotonic `step_id` + `ctx_size` enforcement.
  - *Exit criterion:* 100% block rate on `prefill_inflate`, `decode_inflate`, `kv_desync`, and `ctx_overflow` with zero extra Coordinator RTT; measure Q3 honest overhead.
- [ ] **M5 (Anti-Framing Blame & Recovery):** Implement worker hop signatures, `FAULT_REPORT` / `CHALLENGE_STEP` / `NODE_QUARANTINED` in `coordinator/coordinator.py` and `executor.cpp`, framing/false-accuse attack toggle, witness-challenge path, edge suspicion, and automated re-planning + prompt replay recovery.
  - *Exit criterion:* 0% false eviction of honest nodes under framing attacks; 100% eviction of commission attackers; bounded TTR and challenge budget under rational omission attackers.
- [ ] **M6 (Final 2×2 Paper Evaluation):** Run `scripts/run_attack_sweep.py` across Q1–Q4 on multi-machine LAN (plus WAN/GPU if available) and generate final camera-ready CSVs/plots.
