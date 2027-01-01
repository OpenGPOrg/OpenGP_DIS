# OGPA v2 Protocol Specification (Revision 3 — Post-Audit Hardened & Phased)
## Authenticated Pipeline Metadata, KV-State Hardening, and Anti-Framing Blame Attribution for OpenGP_DIS

- **Branch:** `exp/pipeline-auth-defense` (branched from `exp/pipeline-attack-eval` tag `track-a-v1-baseline`, commit `8106c5b`)
- **Status:** Post-audit specification — ready for phased implementation (Phase 1 Detection → Phase 2 Identification → Phase 3 Recovery)
- **Crypto Baseline:** Algorithm-agile `OGPA v2` defaulting to **RFC 8032 / FIPS 186-5 `Ed448` + FIPS 180-4 `SHA-384`** via shared **OpenSSL `libcrypto` (C++) ↔ Python `cryptography` (OpenSSL)**, aligned with NIST's late-December 2026 accelerated transition schedule (deprecating `< 384`-bit curves such as `Ed25519`/`P-256`, disallowed after Dec 31, 2027).
- **Verification Basis:** Golden `Ed448` + `SHA-384` transcripts, RFC 8032 Section 7.4 TV1–TV3 keys, Edwards448 4-point small-order & non-canonical negative vectors, `ECDSA-P384` compressed-key + low-`s` round-trips, wire-overhead math, and local `OpenSSL 3.0.13` sign/verify benchmarks all machine-verified against live `OpenGP_DIS` source files.

---

## 1. Scope, Threat Model, and Exact Attribution Guarantees

### 1.1 Security Goals (Layer 1 — Metadata, Liveness, and Blame Integrity)
When `--security strict` is enabled (propagated session-wide from Head via Coordinator `PREPARE_TRANSPORT`), **OGPA v2** provides:
1. **Zero-RTT Pre-Execution Structural & KV Authentication (Phase 1):** Every worker deterministically blocks `prefill_inflate`, `decode_inflate`, `kv_desync` (reset/truncation/forward-jump), `ctx_overflow`, header/dtype/layer/Tail tampering, cross-session replay, cross-turn replay, `RESET_SESSION` replay, and step skipping **before** mutating KV cache or invoking `forward_packet()`, with **zero extra Coordinator round-trips on the happy path**.
2. **Unconditional 0% False Eviction on Cryptographic Proofs (Phase 2 — Path 1):**
   - Any worker signing a packet that violates objective stateless invariants (`V1`–`V7`) produces a compact (`< 1 KB`, zero tensor payload) `COMMISSION_FRAUD_PROOF` → **hard quarantine** (0% false positive over arbitrary asynchronous/lossy networks).
   - Any worker reporter signing a `COMMISSION_FRAUD_PROOF` whose embedded packet is `V1`–`V7`-compliant produces a non-repudiable anti-framing counter-proof → **hard quarantine of the reporter** (0% false positive).
3. **Qualified Anti-Framing & Omission Attribution (Phase 2 — Path 2):**
   - **Direct Witness Failure (`CHALLENGE_STEP` / `DELIVER_WITNESS_STEP` / `"COMPUTING"` timeout or invalid signature to Coordinator):** **0% false eviction** assuming the honest node's control WebSocket responds within `challenge_deadline_ms` and its legitimate `forward_packet()` completes within `witness_exec_deadline_ms = max(step_watchdog_ms, challenge_deadline_ms)` → **hard quarantine**.
   - **Pair-Ambiguous Witness Compliance (Pigeonhole Attribution, $m \ge 3$ workers, $f = 1$):** When both endpoints of a stalled P2P hop `(u, v)` comply under Coordinator witness relay, **0% false eviction holds under reliable honest-to-honest P2P links**. To protect honest nodes against transient WAN/Wi-Fi packet loss on real networks, `edge_suspicion[(u, v)]` decays to `0` after `EDGE_DECAY_CLEAN_STEPS = 32` consecutive clean steps, and pigeonhole attribution applies **session-scoped soft quarantine**.
4. **Automated Recovery Without Corrupting Output (Phase 3):** Clean abort of stalled TCP/`libp2p` I/O, edge-separating memory-budget-checked re-planning, and seamless mid-decode continuation in `run_head_prompt` (preserving `SamplerConfig`, `Detokenizer` UTF-8 state, clean `stdout`, and traffic stats), with clean between-request recovery in `run_head_server`.
5. **Backward Compatibility for 2×2 Evaluation:** `--security none` keeps `OGPA v1` (`version = 1`, 40-byte header) and `OGPH v1` byte-identical to `track-a-v1-baseline`.

### 1.2 Threat Model & Explicit Boundaries
- **Trusted Principals:** The **Head** (Stage `0`, runs Perception, Stage 0 layers, `lm_head`, and Sampler; **never** subject to quarantine) and the **Coordinator** (matchmaking, key directory distribution, fault adjudication, and re-planning).
- **Adversary ($f = 1$ Single Byzantine Worker):** At most one participating worker $W^* \in \{W_1, \dots, W_m\}$ is arbitrarily Byzantine: it may inflate `n_tokens`, forge `pos_ids`, alter header fields, send partial-body slowloris TCP frames, drop or stall packets (single-side or dual-side), stop reading TCP/QUIC streams, open slowloris TCP handshakes, replay prior packets, spoof Coordinator JSON control messages, impersonate peers on `ipv4_tcp`, or file false fault reports.
- **Out-of-Band Identity & Sybil Boundary (Explicit):** Persistent user/node admission and long-term account banning (e.g., email/account verification) are handled **out-of-band** outside `OGPA v2`. Within `OGPA v2`, `HARD_QUARANTINE` evicts the offending registered `node_id` / `pubkey` from current and future sessions and emits a third-party verifiable `COMMISSION_FRAUD_PROOF` that an external account/reputation layer can ban on. To prevent an evicted worker from reconnecting mid-recovery of the *active* user request, Coordinator freezes the `eligible_pool` snapshot at `INFERENCE_REQUEST` for any subsequent `RECOVER_SESSION`.
- **Control-Plane Transport Boundary (Explicit):** `WsControlClient` ([control_client.cpp](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/control_client.cpp#L27)) currently speaks plaintext `ws://`. Under `OGPA v2`, key registration (`REGISTER`) and stage/pubkey distribution (`ASSIGN_STAGE`) assume a trusted control network (localhost, private LAN, WireGuard/SSH tunnel, or TLS-terminating `wss://` reverse proxy).
- **Async Liveness Trade-Offs (Explicit):**
  - *Sub-watchdog slowdown:* A worker delaying every step by `< step_watchdog_ms` (e.g., `14 s` when `step_watchdog_ms = 15 s`) stays under the timeout threshold; catching slow-but-honest vs. slow-malicious nodes requires per-stage hardware SLO calibration (out of scope for Layer 1).
  - *Decay farming:* Resetting `edge_suspicion` after `EDGE_DECAY_CLEAN_STEPS = 32` prevents transient WAN glitches from accumulating into false evictions, at the known trade-off that an attacker dropping 1 packet every 33 steps stays below `MAX_EDGE_CHALLENGES = 2`.
- **Explicit Non-Goals (Out of Scope for Track A):**
  1. Valid-shape activation-value poisoning, lazy/free-riding layer skipping, or model weight substitution (Layer 2 compute integrity — e.g., SVIP, TOPLOC).
  2. Multi-worker collusion ($f \ge 2$).
  3. Activation-inversion / prompt-reconstruction privacy.

---

## 2. Pre-Implementation Audit Ledger (34 Concrete Flaws Resolved Across Rev 1–3)

Inspecting the live `OpenGP_DIS` codebase and red-teaming Revisions 1 and 2 caught **34 concrete defects** before implementation:

| # | Rev | Flaw Discovered | Root Cause in Codebase / Earlier Draft | Resolution in OGPA v2 (Rev 3) |
|---:|:---:|---|---|---|
| 1 | R1 | **Multi-turn `step_id` reset breaks monotonic `step_id`** | `run_head_server` (`executor.cpp:1602`) reuses `session_id` and resets `step_id = 0` each turn. | Add monotonic `uint32_t turn_id` (`4 B`) to `OGPA v2`, `M_step`, and `M_hop` with lexicographical `(turn_id, step_id)` transitions. |
| 2 | R1 | **`Ipv4TcpCommunicator` bypasses `communicator.cpp` framing** | `tcp_communicator.cpp:258,360` hardcodes 40 B `v1` headers inline. | Unify `OGPA v1` & `OGPA v2` framing helpers across `Ipv4TcpCommunicator` and `Libp2pCommunicator`. |
| 3 | R1 | **Cross-hop impersonation via unauthenticated `OGPH` on `ipv4_tcp`** | `tcp_communicator.cpp:335-346` trusts plaintext `peer_id` and overwrites `inbound_fds_[peer_id]`. | Add 1-RTT challenge-response **`OGPH v2`** (`OGPC` 32 B CSPRNG nonce + signature over `"OGPA-HELLO-V2"`) before touching `inbound_fds_`. |
| 4 | R1 | **`recv_packet` boolean conflates poll timeout with malformed frame** | `executor.cpp:793` treats `false` from `recv_packet(..., 200)` as idle timeout. | Add `enum class RecvStatus { OK, TIMEOUT, MALFORMED_FRAME, TRANSPORT_ERROR }`. |
| 5 | R1 | **Workers do not receive `effective_ctx` in `ASSIGN_STAGE`** | `coordinator.py:377-398` sends `effective_ctx_size` only to Head in `PIPELINE_READY`. | Bind `session_ctx_hash` to `requested_ctx_size`; enforce local `pos0 + n_tokens <= reasoning_.get_ctx_size()` on workers and `p_out.n_tokens < effective_ctx` on Head. |
| 6 | R1→R3 | **Monocypher `crypto_eddsa_*` != RFC 8032 & lacks NIST ≥384-bit curves** | Core `monocypher.c` uses BLAKE2b-512 EdDSA and has no `Ed448`/`P-384`. | Drop Monocypher; use shared **OpenSSL `libcrypto`** (C++) and **`cryptography`** (Python) with **`Ed448` + `SHA-384`** default. |
| 7 | R1 | **Auxiliary `pos0` framing vector & Tail `ACT_FINAL_HIDDEN` verification** | Unauthenticated auxiliary fields let reporters frame senders; Tail returns `n_tokens=1, pos_ids=[]` even during prefill. | Include `cert_n_tokens (4 B)` inside `HeadStepCert` and sign all `M_step` inputs inside `M_hop`. |
| 8 | R1 | **Stale replay cannot be a stateless commission proof** | Replayed old packets pass `V1`–`V7`; treating them as commission proofs lets receivers frame senders. | Restrict `COMMISSION_FRAUD_PROOF` strictly to `V1`–`V7`; silently drop stale `(turn, step) < expected`. |
| 9 | R1 | **Per-node sender challenge budget is vulnerable to receiver framing** | Penalizing sender $W_j$ alone lets malicious $W_{j+1}$ drop P2P and comply on witness. | Use symmetric pairwise directed `edge_suspicion[(u, v)]` + edge-separating re-plan + pigeonhole attribution. |
| 10 | R1 | **`run_head_prompt`'s `hb_thread` discards incoming WS messages** | `executor.cpp:1028-1031` reads WS messages into `dummy` and drops them. | Dispatch read-only/abort control messages (`QUERY_ACTIVE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP`, `SESSION_ABORTED`) in `hb_thread`. |
| 11 | R1 | **Slow-link `DELIVER_WITNESS_STEP` double-execution race** | Late witness arrival after P2P completion would double-append to KV cache. | Check 1-slot `last_sent_msg_` keyed by `(turn_id, step_id)` and return `already_completed = true` idempotently. |
| 12 | R1→R3 | **Large prefill witness frames bloat WS & exceed 32 MiB cap** | `coordinator.py:435` caps WS frames at `32 MiB`; `16 MiB` base64 JSON (`21.3 MiB`) chokes `mini_json`/`WsControlClient` on WAN. | Lower cap to **`MAX_WS_WITNESS_BYTES = 2 MiB`** (covers 100% of decode steps through 70B); see Flaw #28 for `> 2 MiB` recovery. |
| 13 | R1 | **48-bit `session_id` entropy & multiplication overflow edge cases** | `coordinator.py:273` truncates UUID4 to 48 bits; `communicator.cpp:98` multiplies `size_t` shapes directly. | Use full 128-bit UUID4 `session_id` and overflow-safe `uint64_t` shape bounds. |
| 14 | R2 | **C++ UAF on Head if `hb_thread` runs `UNLOAD_STAGE` / `ASSIGN_STAGE`** | `executor.cpp:368,522,1086,1322`: Head's main thread uses `comm_` and `responding_` without `engine_mu_`. | Coordinator sends `UNLOAD_STAGE` **only to workers** and `SESSION_ABORTED` to Head. `hb_thread` sets `session_aborted_ = true`; Head joins `hb_thread` and recovers on main thread. |
| 15 | R2 | **C++ deadlock on TCP zero-window stall during `UNLOAD_STAGE`** | `tcp_communicator.cpp:32-45` blocks in `::send()` without `POLLOUT` timeout; `executor.cpp:614` joins `data_thread_` before `close_all()`. | Add `200 ms` `POLLOUT` timeout + `io_aborted_` check to `send_all`, and call `comm_->abort_active_io()` **before** `data_thread_.join()`. |
| 16 | R2 | **Tail step-replay self-contradiction quarantining `Head`** | Rev 1 emitted `COMMISSION_FRAUD_PROOF` on Tail cert-echo mismatch; replayed Step 0 passes `V1`–`V7`. | Head drops stale `(turn, step) < active_step_` on `ACT_FINAL_HIDDEN` (`IGNORED_STALE`); never emit commission proof if `V1`–`V7` passes; never quarantine `head_id`. |
| 17 | R2→R3 | **C++ vs Python EdDSA verifier split-brain (cofactored vs cofactorless)** | A black-box wrapper around cofactored `crypto_ed25519_check` cannot reject order-$2L$ $R' = [r]B + T_2$, and custom Python curve math adds high bug risk. | Eliminate split-brain by executing the **exact same OpenSSL `libcrypto` C verifier** in both C++ and Python (`cryptography`), tested against Section 8 vectors. |
| 18 | R2 | **Zero-crypto slowloris framing in `accept_until_peer`** | `tcp_communicator.cpp:328-339` blocks `5,000 ms` on a single accepted socket's hello. | Restrict `peer_directory` to adjacent peers only, and multiplex `listen_fd_` + bounded `pending_handshakes_` concurrently via `::poll()` (see Flaw #30). |
| 19 | R2 | **Mid-decode recovery duplicates already-streamed tokens** | Replaying only prompt tokens re-emits tokens `1..s` to stdout on mid-decode faults. | Track `committed_tokens = prompt_tokens || emitted_gen_tokens[0..s-1]`, run one prefill (`turn_id = 0, step_id = 0`) on recovered ring, resume at token $s + 1$. |
| 20 | R2 | **Unqualified "0% FP" overclaim for Path 2 pigeonhole on lossy WANs** | 1 attacker-broken edge + 1 natural WAN timeout gives an honest node 2 broken neighbors. | Qualify reliable-honest-link assumption; decay `edge_suspicion` after `32` clean steps; make pigeonhole **session-scoped soft quarantine**. |
| 21 | R2 | **`layer_planner.py` hard-sorts scores & lacks budget-checked edge constraints** | `layer_planner.py:103-109` unconditionally sorts by score; permuting heterogeneous nodes can exceed VRAM. | Add constrained permutation search avoiding `broken_edges` while validating `stage_est_bytes <= budget`, returning `no_feasible_separating_permutation` cleanly if infeasible. |
| 22 | R2 | **`OMISSION_REPORT` step-boundary race & tight-loop WS flood** | Dead stream returning `TRANSPORT_ERROR` in `0 ms` floods WS; step-boundary `active == false` window could penalize honest reporters. | Deduplicate `OMISSION_REPORT` to at most **1 per `(session_id, turn_id, expected_step)`** + `100 ms` backoff; Coordinator silently ignores non-active reports (token-bucketed). |
| 23 | **R3** | **NIST Dec 2026 deprecation of `Ed25519` (`< 384`-bit curves disallowed Dec 31, 2027)** | Rev 2 hardcoded `Ed25519` with no `sig_alg` field; `ECDSA-P384` measured **9.3× slower** (`14.34 ms/tok` on OpenSSL `3.0.13`) than `Ed25519`. | Add `uint8_t sig_alg` + `uint16_t sig_len` agility to `OGPA v2`; default to **`Ed448`** (`3.56 ms/tok` — **4× faster than P-384**, NIST ≥384-bit acceptable through Dec 31, 2028) + **`SHA-384`** (`534 MB/s`), with optional `ECDSA-P384`, legacy `Ed25519` ablation, and reserved `ML-DSA-44` PQC slot. |
| 24 | **R3** | **Partial-body TCP slowloris in `recv_all` frames honest `W2` into `HARD_QUARANTINE`** | `tcp_communicator.cpp:400-411` uses `body_timeout = io_timeout_ms` (`120 s`) and resizes `payload` up to `64 MiB` before auth. Sender sends 208 B header + 0 body bytes → `W2` blocks `120 s`, misses `5 s` `DELIVER_WITNESS_STEP` → permanent false `HARD_QUARANTINE(W2)`! | Slice `recv_all` in `200 ms` chunks checking `io_aborted_ \|\| witness_pending_`; enforce tight bounded `body_timeout` (`min(step_watchdog_ms / 2, 5000 ms)` scaled only for large valid prefills); validate header `payload_bytes` against `session` max before allocating. |
| 25 | **R3** | **4 existing `coordinator.py` control-plane auth bypasses + missing `d_model`** | `coordinator.py:116-200,400-426`: `REGISTER` overwrites active `node_id`; any worker can send `UNLOAD_STAGE`/`RESET_SESSION`, spoof `HEARTBEAT` (`state="BUSY"`), or spoof `INFERENCE_REQUEST`; `coordinator.py:258` ignores `d_model` from `MODEL_INFO`. | Bind every control message strictly to socket-authenticated `ws_node_id`; forbid overwriting an active `node_id` on `REGISTER`; enforce `ws_node_id == session.head_id` on `RESET_SESSION`/`UNLOAD_STAGE`/`STEP_STALLED`/`RECOVER_SESSION`; parse `d_model = int(inspect_resp["d_model"])`. |
| 26 | **R3** | **Undefined `PROBE_STEP` `"COMPUTING"` state & `5 s` witness deadline false eviction** | Rev 2 §6.2 never handled `status == "COMPUTING"` (attacker bypass), and `5,000 ms` `DELIVER_WITNESS_STEP` deadline is shorter than legitimate CPU/streamed-GPU prefill `forward_packet()`. | Explicitly handle `"COMPUTING"` (confirm upstream sent, then enforce bounded execution deadline) and set `witness_exec_deadline_ms = max(step_watchdog_ms, challenge_deadline_ms)` for worker execution. |
| 27 | **R3** | **Single-shot `STEP_STALLED` + dual-side drop kills Step 1 with zero recovery** | Malicious `W2` pretends `WAITING_FOR_PREV` on `(W1, W2)`, complies on `DELIVER_WITNESS_STEP` (`edge_suspicion = 1 < 2`), and drops P2P to `W3`; Head sent `STEP_STALLED` only once and dies after `10 s`. | Loop witness adjudication across downstream hops on the same stalled step (Coordinator re-probes / Head may re-send `STEP_STALLED` up to `num_stages` rounds per step) until the step completes or aborts. |
| 28 | **R3** | **`> 16 MiB` header-only witness deadlocks Step 0 + `last_sent_msg_` wastes `33–134 MiB` RAM** | Above witness cap, `v` never receives Step 0 while `edge_suspicion = 1 < 2` triggers no abort; `last_sent_msg_` copied entire `33–134 MiB` payloads never sent over WS. | Lower `MAX_WS_WITNESS_BYTES = 2 MiB`; cache **header+hashes only** in `last_sent_msg_` when `raw_len > 2 MiB`; on a `> 2 MiB` stall passing `CHALLENGE_STEP`, increment `edge_suspicion` **and immediately abort & edge-separate** (`SESSION_ABORTED`) so the step never deadlocks. |
| 29 | **R3** | **`RESET_SESSION` resetting `turn_id = 0` enables pre-reset cert replay** | Rev 2 §5.1 reset `turn_id = 0` on `RESET_SESSION` under the identical `session_ctx_hash`. | Keep `turn_id` **strictly monotonic** across `RESET_SESSION` (only reset `turn_id = 0` on a brand-new `session_id` / `session_ctx_hash` in `ASSIGN_STAGE`). |
| 30 | **R3** | **`OGPH v2` oldest-eviction FIFO enables WAN handshake starvation** | Evicting oldest pending socket when `pending_handshakes_` reaches 8 lets an attacker knowing `listen_port` continuously evict honest `W1`. | Stop accepting on `listen_fd_` once `inbound_fds_[prev_node_id]` is authenticated; reject new accepts when pool is full (max `8` total, max `2` per source IP) instead of evicting in-progress handshakes. |
| 31 | **R3** | **Mid-decode recovery wipes `SamplerConfig`/`Detokenizer`, corrupts `stdout`/sweep parser, & leaves stale `sess_hash`** | `executor.cpp:523,550-566` resets `responding_` to default `temp=0.7, seed=0` & wipes `Detokenizer::pending_bytes_`; `executor.cpp:444,514` log to `std::cout` breaking `run_attack_sweep.py:811-817`; `executor.cpp:1051,1365` capture `const sess_hash`; `comm_` reset zeros `tg_tx_bytes`. | Save/restore `SamplerConfig` + `Detokenizer` (`pending_bytes_`, `first_token_`) across recovery; route recovery logs to `stderr`; compute `hash_session_id(stage_.session_id)` dynamically; accumulate `CommTrafficStats` across `comm_` recreations. |
| 32 | **R3** | **`run_head_prompt` missing `effective_ctx` guard risks honest-worker eviction** | Unlike `run_head_server` (`executor.cpp:1526`), `run_head_prompt` (`executor.cpp:1131`) doesn't reject `p_out.n_tokens >= effective_ctx` when a GPU worker halved `actual_ctx_size` (`reasoner_engine.cpp:479-498`). | Enforce `p_out.n_tokens < effective_ctx` in `run_head_prompt` before dispatching prefill. |
| 33 | **R3** | **`Libp2pCommunicator` `UNLOAD_STAGE` deadlock & `WsControlClient` FD race** | `bridge.go:618-636` retries `opengp_libp2p_send` for `2 × 120 s = 240 s` and `reset_streams` calls `s.Close()` instead of `s.Reset()` without cancelling `NewStream`; `control_client.cpp:254-257` closes plain `int fd_` while another thread polls it. | Add per-session cancel context + `s.Reset()` in `bridge.go` for `Libp2pCommunicator::abort_active_io()`; make `WsControlClient::fd_` atomic and use `::shutdown(fd, SHUT_RDWR)` on send failure instead of closing under `recv_text`. |
| 34 | **R3** | **Mid-recovery rejoin hijack & `run_head_server` live SSE recovery complexity** | Evicted worker reconnecting in `< 50 ms` enters `RECOVER_SESSION` for the same request; live mid-SSE recovery in `run_head_server` adds fragile `hb_thread`/`pp_keepalive_thread`/`stop_seqs` races. | Freeze `eligible_pool` at `INFERENCE_REQUEST` for `RECOVER_SESSION`; scope live mid-decode recovery to `run_head_prompt`, and have `run_head_server` recover cleanly between HTTP requests. |

---

## 3. Cryptographic Primitives, Algorithm Agility, & Shared OpenSSL Parity

### 3.1 Algorithms & Local OpenSSL `3.0.13` Benchmarks
Both C++ (`pipeline_auth.cpp` linked against OpenSSL `libcrypto`) and Python (`coordinator/ogpa_crypto.py` via `cryptography`, backed by OpenSSL) execute the **exact same OpenSSL C implementation** — eliminating custom pure-Python elliptic-curve code and vendored crypto patching.

| `sig_alg` ID | Algorithm | Standard / NIST Dec 2026 Status | `pk_len` | `sig_len` | Local Sign / Verify (`OpenSSL 3.0.13`) | 4-Node Ring Cost / Token (5s + 7v) | Role in OGPA v2 |
|---:|---|---|---:|---:|---:|---:|---|
| **`1` (Default)** | **`Ed448`** | RFC 8032 / FIPS 186-5 — **Acceptable** (≥384-bit; deprecated Dec 31, 2028) | `57 B` | `114 B` | `294 µs` / `298 µs` | **`3.56 ms`** | **Default strict profile** (deterministic, zero malleability/nonce bugs, 4× faster than P-384 locally) |
| **`2`** | **`ECDSA-P384`** (`SHA-384`, raw `r \|\| s` low-`s`) | FIPS 186-5 / CNSA — **Acceptable** (≥384-bit; deprecated Dec 31, 2028) | `49 B` (SEC1 compressed) | `96 B` | `1,347 µs` / `1,087 µs` | **`14.34 ms`** | Optional FIPS/CNSA profile (`--sig-alg ecdsa-p384`) |
| **`3`** | **`Ed25519`** | RFC 8032 — **Deprecated** (disallowed Dec 31, 2027) | `32 B` | `64 B` | `64 µs` / `160 µs` | **`1.44 ms`** | Legacy / Q3 overhead ablation profile only (`--sig-alg ed25519`) |
| **`4`** | **`ML-DSA-44`** | FIPS 204 — **PQC Target** (no deprecation cliff) | `1,312 B` | `2,420 B` | Requires OpenSSL 3.5+ / `liboqs` | ~`1–3 ms` | Reserved PQC migration slot (wire-ready via `sig_alg` + `sig_len`) |

- **Hash Function:** **FIPS 180-4 `SHA-384` (`48 B` digest)** via `EVP_sha384()` (C++) and `hashlib.sha384` (Python). Measured at **`534 MB/s`** on this host (1.5× faster than `SHA-256` on 64-bit x86-64, 192-bit collision resistance matching ≥384-bit curves, approved long-term under NIST guidelines).
- **CSPRNG:** OpenSSL `RAND_bytes()` (C++) / `os.urandom()` (Python). Never `std::mt19937`.

### 3.2 Mandatory Key & Signature Validation Rules (C++ ↔ Python Identical)
1. **At `REGISTER` and `ASSIGN_STAGE` (Public Key Canonicality):**
   - Exact byte length matching `sig_alg` (`57 B` for `Ed448`, `49 B` SEC1 compressed `0x02`/`0x03` prefix for `ECDSA-P384`, `32 B` for `Ed25519`).
   - **`Ed448`:** `(pk[56] & 0x7F) == 0`, `uint448_le(pk[0..55]) < p_448 = 2^448 - 2^224 - 1`, valid Edwards448 curve point, and **not** one of the 4 canonical small-order points (`(0,1)`, `(0,-1)`, `(1,0)`, `(-1,0)` in Section 8.2).
   - **`ECDSA-P384`:** Valid SEC1 compressed point on `secp384r1` (`EVP_PKEY_public_check` / `EllipticCurvePublicKey.from_encoded_point`).
   - **`Ed25519` (ablation):** `uint255_le(pk) < 2^255 - 19`, valid curve point, not one of the 8 small-order points.
2. **At Verification:**
   - Both C++ and Python call OpenSSL `EVP_DigestVerify` / `cryptography` over the exact 48-byte `SHA-384` transcript (`M_step`, `M_hop`, `M_hello`, or `M_report`):
     - `Ed448` / `Ed25519`: single-shot `EVP_DigestVerify(ctx, sig, sig_len, M, 48)` (`md = nullptr`), matching `pk.verify(sig, M)`.
     - `ECDSA-P384`: decode raw 96 B big-endian `r (48 B) || s (48 B)`, enforce **`1 <= r < n_384` and `1 <= s <= n_384 // 2` (strict low-`s` non-malleability)**, convert to ASN.1 DER, and verify with `EVP_sha384()` (`ec.ECDSA(hashes.SHA384())`). On signing, normalize `if (s > n_384 / 2) s = n_384 - s` before serializing raw 96 B `r || s`.
3. **Key Lifecycle & Least-Privilege Directory:**
   - At startup (`init_and_register`), each node generates its keypair(s) (or loads the configured algorithm keypair) using OS/OpenSSL CSPRNG and registers `"pubkeys": { "<alg>": "<lowercase hex>", ... }` (or `"sig_alg"` + `"pubkey"`) in `REGISTER`.
   - In `ASSIGN_STAGE`, Coordinator distributes the full ordered `stages` roster (`node_id`, `pubkey`, `layer_start`, `layer_end`, `is_head`, `is_tail`) for identical `session_ctx_hash`, and a **least-privilege `peer_directory`** containing **only** endpoints for `prev_node_id`, `next_node_id`, and (if `is_tail`) `head_node_id`.
   - Private keys are wiped (`OPENSSL_cleanse`) on destructor / shutdown.

---

## 4. Binary Wire Protocol (`OGPA v1` / `OGPA v2`) & Canonical Transcripts

All multi-byte integers are **little-endian** (except `ECDSA-P384` big-endian `r || s`). `OGPA v1` (`version = 1`, 40-byte header) is unchanged when `--security none`.

### 4.1 `OGPA v2` Frame Layout (`--security strict`, `version = 2`)
Header = **`104 + 2 * sig_len` bytes** (`332 B` for default `Ed448`, `296 B` for `ECDSA-P384`, `232 B` for legacy `Ed25519`, 8-byte aligned preamble):

| Offset | Size (B) | Type | Field | Constraints (`--security strict`) |
|---:|---:|---|---|---|
| `0` | 4 | `uint32_le` | `magic` | `0x4150474F` (`"OGPA"`) |
| `4` | 1 | `uint8` | `version` | `2` (reject `!= 2` in `strict` mode; reject `!= 1` in `none` mode) |
| `5` | 1 | `uint8` | `msg_type` | `1` (`ACT_INTERMEDIATE`) or `2` (`ACT_FINAL_HIDDEN`) |
| `6` | 1 | `uint8` | `dtype` | `0` (`FP32`) or `1` (`FP16`) |
| `7` | 1 | `uint8` | `flags` | Bit 0 = `final_norm_applied`; **bits 1..7 MUST be `0`** (`(flags & ~1) != 0` → `MALFORMED_FRAME`) |
| `8` | 8 | `uint64_le` | `session_id_hash` | FNV-1a 64-bit hash of `session_id` (fast early demux only) |
| `16` | 4 | `uint32_le` | `step_id` | `0` = prefill, `>= 1` = decode step |
| `20` | 4 | `uint32_le` | `n_tokens` | Token count carried in this packet |
| `24` | 4 | `uint32_le` | `d_model` | Hidden dimension |
| `28` | 4 | `uint32_le` | `next_layer` | Layer boundary index (`sender.layer_end`) |
| `32` | 4 | `uint32_le` | `n_pos` | Number of `int32_le` entries in `pos_ids` (`<= session_max_n_pos`) |
| `36` | 4 | `uint32_le` | `payload_bytes` | Byte length of `payload` (`<= session_max_payload_bytes`, checked **before** allocating) |
| `40` | 4 | `uint32_le` | `turn_id` | Strictly monotonic request counter within session (`0, 1, 2, ...`; never resets on `RESET_SESSION`) |
| `44` | 4 | `uint32_le` | `cert_n_tokens` | Head's authorized `n_tokens` for `(turn_id, step_id)` (`HeadStepCert` field 1) |
| `48` | 1 | `uint8` | `sig_alg` | Negotiated session signature algorithm (`1=Ed448`, `2=ECDSA-P384`, `3=Ed25519`, `4=ML-DSA-44`) |
| `49` | 1 | `uint8` | `reserved0` | MUST be `0` (else `MALFORMED_FRAME`) |
| `50` | 2 | `uint16_le` | `sig_len` | MUST equal canonical signature byte length for `sig_alg` (`114` / `96` / `64` / `2420`) |
| `52` | 4 | `uint32_le` | `reserved1` | MUST be `0` (else `MALFORMED_FRAME`) |
| `56` | 48 | `uint8[48]` | `cert_pos_ids_hash` | Head's authorized `SHA-384(pos_ids_le_bytes)` (`HeadStepCert` field 2) |
| `104` | `sig_len` | `uint8[]` | `sig_head` | Signature by `sk_head` over `M_step` (`HeadStepCert` field 3) |
| `104 + sig_len` | `sig_len` | `uint8[]` | `sig_sender` | Signature by `sk_sender` over `M_hop` |
| `104 + 2*sig_len` | `4 * n_pos` | `int32_le[]` | `pos_ids` | Token position indices (empty for `ACT_FINAL_HIDDEN`) |
| `104 + 2*sig_len + 4*n_pos` | `payload_bytes` | `uint8[]` | `payload` | Contiguous tensor bytes |

**Transport Unification, Interruptible I/O, Pre-Allocation Bounds, & `abort_active_io()`:**
- Both `Ipv4TcpCommunicator` and `Libp2pCommunicator` route through shared `OGPA v1/v2` serializers and report `enum class RecvStatus { OK, TIMEOUT, MALFORMED_FRAME, TRANSPORT_ERROR }`.
- **Pre-allocation frame bound (Fixes Flaw #24):** Before `out_msg.pos_ids.resize(n_pos)` or `out_msg.payload.resize(payload_bytes)`, `recv_packet` validates `n_pos <= requested_ctx_size` and `payload_bytes <= min(max_message_bytes, uint64_t(requested_ctx_size) * d_model * sizeof(float))` (and on Head receiving from Tail, `n_pos == 0 && payload_bytes == d_model * sizeof(final_dtype)`), immediately dropping oversized unauthenticated headers as `MALFORMED_FRAME`.
- **Interruptible `recv_all` & bounded `body_timeout` (Fixes Flaw #24):** `Ipv4TcpCommunicator::recv_all` polls `POLLIN` in `200 ms` slices checking `io_aborted_ || recv_interrupted_` (set whenever `witness_inbox_` / `head_witness_inbox_` or `session_aborted_` triggers!). Body reads use a tight bounded timeout (`min(step_watchdog_ms / 2, 5000 ms)` for frames `<= 2 MiB`, scaled up to `step_watchdog_ms` only for larger valid frames) — **never** `120 s` blind blocking.
- **Interruptible `send_all` & `abort_active_io()` (Fixes Flaws #15 & #33):**
  - `Ipv4TcpCommunicator::send_all` polls `POLLOUT` in `200 ms` slices checking `io_aborted_` (also checked inside `get_or_connect_outbound` and retry loops). `abort_active_io()` sets `io_aborted_ = true` and calls `::shutdown(fd, SHUT_RDWR)` on active sockets before `data_thread_.join()`.
  - `Libp2pCommunicator::abort_active_io()` invokes a new `opengp_libp2p_abort_session(handle)` export in [bridge.go](file:///home/suriya/Projects/OpenGP_DIS/vendor/libp2p_bridge/bridge.go) that cancels the per-session context (unblocking `NewStream` / `recv`) and calls **`s.Reset()`** (not `s.Close()`) on active streams so `UNLOAD_STAGE` never blocks `240 s`.

### 4.2 Non-Blocking Authenticated `OGPH v2` TCP Handshake (`ipv4_tcp` + `--security strict`, Phase 2)
1. **Single-inbound-peer accept gating (Fixes Flaw #30):** Because every node in the pipeline ring has at most one inbound peer (`stage_.prev_node_id`), once `inbound_fds_[expected_inbound_peer_id]` is authenticated and alive, `accept_until_peer` stops polling `listen_fd_`.
2. While awaiting the inbound peer, `Ipv4TcpCommunicator` multiplexes `listen_fd_` + `pending_handshakes_` (max `8` sockets total, max `2` per remote IPv4 address, `1,000 ms` deadline) in one `::poll()` loop. If the pool or per-IP quota is full, new connections are **immediately closed** (never evicting an existing in-progress handshake).
3. On `::accept()`, listener queues 36 bytes: `le32(0x4350474F)` (`"OGPC"`) `|| N_srv[32]` (fresh OpenSSL `RAND_bytes` nonce).
4. Connector reads `"OGPC" || N_srv` (interruptibly via `io_aborted_`), signs:
   ```text
   M_hello = SHA384(
       "OGPA-HELLO-V2"                    // 13 B
       || session_ctx_hash                // 48 B
       || le16(len(sender_id))   || sender_id
       || le16(len(receiver_id)) || receiver_id
       || N_srv                           // 32 B
   )
   sig_hello = Sign(sig_alg, sk_sender, M_hello)
   ```
   and sends `le32(0x4850474F)` (`"OGPH"`) `|| u8(2) || u8(sig_alg) || le16(sig_len) || le16(len(sender_id)) || sender_id || sig_hello[sig_len]`.
5. Listener verifies `sender_id == expected_inbound_peer_id`, `sig_alg == session.sig_alg`, and `Verify(sig_alg, pk_sender, M_hello, sig_hello) == true` before binding `inbound_fds_[sender_id] = client_fd`.

### 4.3 Canonical `SHA-384` Transcripts
All strings are UTF-8, length-prefixed with `le16(len)`. All digests are **FIPS 180-4 `SHA-384` (`48 B`)**:

```text
session_ctx_hash = SHA384(
    "OGPA-SESSION-V2"                     // 15 B
    || u8(sig_alg)                        // 1 B  (1=Ed448, 2=ECDSA-P384, 3=Ed25519, 4=ML-DSA-44)
    || le16(len(session_id)) || session_id
    || le16(len(model_id))   || model_id
    || le32(d_model)
    || le32(n_layers)
    || le32(requested_ctx_size)
    || u8(inter_dtype)
    || u8(final_dtype)
    || le32(num_stages)
    || for s in 0..num_stages-1:
         le16(len(stages[s].node_id)) || stages[s].node_id
         || le16(len(stages[s].pubkey)) || stages[s].pubkey
         || le32(stages[s].layer_start)
         || le32(stages[s].layer_end)
         || u8(role_flags)                // bit0=is_head, bit1=is_tail, bits2..7=0
)

actual_pos_hash = SHA384(pos_ids[0..n_pos-1] as packed int32_le bytes)  // empty => SHA384("")
payload_hash    = SHA384(payload[0..payload_bytes-1])

M_step = SHA384(
    "OGPA-STEP-V2"                        // 12 B
    || session_ctx_hash                   // 48 B
    || le32(turn_id)                      // 4 B
    || le32(step_id)                      // 4 B
    || le32(cert_n_tokens)                // 4 B
    || le32(d_model)                      // 4 B
    || cert_pos_ids_hash                  // 48 B
)

M_hop = SHA384(
    "OGPA-HOP-V2"                         // 11 B
    || session_ctx_hash                   // 48 B
    || le16(len(sender_id))   || sender_id
    || le16(len(receiver_id)) || receiver_id
    || u8(msg_type) || u8(dtype) || u8(flags) || u8(sig_alg)
    || le32(turn_id)        || le32(step_id)
    || le32(n_tokens)       || le32(d_model)
    || le32(next_layer)     || le32(n_pos)
    || le32(payload_bytes)  || le32(cert_n_tokens)
    || actual_pos_hash                    // 48 B
    || payload_hash                       // 48 B
    || cert_pos_ids_hash                  // 48 B
    || le16(len(sig_head))  || sig_head
)

M_report = SHA384(
    "OGPA-REPORT-V2"                      // 14 B
    || session_ctx_hash                   // 48 B
    || le16(len(reporter_id)) || reporter_id
    || le16(len(report_kind)) || report_kind
    || SHA384(canonical_body_bytes)       // 48 B
)
```

### 4.4 Verified Wire-Overhead Scaling (`Ed448` `+292 B` / `ECDSA-P384` `+256 B`)
| Model (`d_model`) | Packet Type | `OGPA v1` Bytes | `OGPA v2` (`Ed448`, `+292 B`) | `OGPA v2` (`P-384`, `+256 B`) |
|---|---|---:|---:|---:|
| `Qwen2-0.5B` (`896`) | 25-tok prefill (`ACT_INTERMEDIATE`, `fp16`) | `44,940` | `45,232` (**+0.65%**) | `45,196` (**+0.57%**) |
| `Qwen2-0.5B` (`896`) | 17-tok prefill (`ACT_INTERMEDIATE`, `fp16`) | `30,572` | `30,864` (**+0.96%**) | `30,828` (**+0.84%**) |
| `Qwen2-0.5B` (`896`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `1,836` | `2,128` (**+15.90%**) | `2,092` (**+13.94%**) |
| `Qwen2-0.5B` (`896`) | Tail return (`ACT_FINAL_HIDDEN`, `fp32`) | `3,624` | `3,916` (**+8.06%**) | `3,880` (**+7.06%**) |
| `Qwen3.5-4B` (`2560`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `5,164` | `5,456` (**+5.65%**) | `5,420` (**+4.96%**) |
| `8B` (`4096`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `8,236` | `8,528` (**+3.55%**) | `8,492` (**+3.11%**) |
| `70B` (`8192`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `16,428` | `16,720` (**+1.78%**) | `16,684` (**+1.56%**) |

*(On standard 1500 B Ethernet MTU, `1,836 B -> 2,128 B` stays within 2 TCP segments — 0 extra IP packets.)*

---

## 5. Execution, Concurrency, and Verification State Machines

### 5.1 Head State Machine (`run_head_prompt` and `run_head_server`)
- **Pre-Flight Context Guard (Fixes Flaw #32):** Both `run_head_prompt` and `run_head_server` reject `p_out.n_tokens >= effective_ctx` before dispatching prefill, preventing false eviction of a memory-constrained worker that halved `actual_ctx_size`.
- **Monotonic Turn Tracking (Fixes Flaw #29):** `turn_id = 0` **only** on a fresh `session_id` (`ASSIGN_STAGE`). Increment `turn_id` before every subsequent HTTP request prefill AND on `RESET_SESSION` (never reset `turn_id` back to `0` under the same `session_ctx_hash`).
- **Dynamic Session Hash (Fixes Flaw #31):** Compute `hash_session_id(stage_.session_id)` dynamically per step (never cache `const sess_hash` across recoveries).
- **Dispatch Step:**
  1. Sign `M_step` (`sig_head`), record `active_step_ = {active: true, turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head, started_at}` under `step_state_mu_`.
  2. Sign `M_hop` (`sig_sender`), cache compact metadata (plus raw bytes only if `raw_len <= MAX_WS_WITNESS_BYTES = 2 MiB`) in `last_sent_msg_`, and transmit to `stage_.next_node_id`.
- **Sliced Non-Blocking Wait for Tail (`200 ms` poll slices):**
  - Loop in `200 ms` increments until `step_watchdog_ms` (default `15,000 ms`):
    1. If `session_aborted_.load()` or `stop_requested_.load()` → exit `run_distributed_step` within `<= 200 ms`.
    2. Check `head_witness_inbox_` (under `step_state_mu_`) before calling `comm_->recv_packet(stage_.prev_node_id, final_msg, 200, &recv_status)`.
    3. On `RecvStatus::OK` (or witness frame):
       - Verify `Verify(sig_alg, pk_tail, M_hop, final_msg.sig_sender)` → if false, trigger Path 2 `STEP_STALLED`.
       - Evaluate stateless predicates **`V1`–`V7`** → if **non-empty**, emit `COMMISSION_FRAUD_PROOF` naming Tail (Path 1) and wait for `session_aborted_`.
       - Check `(final_msg.turn_id, final_msg.step_id)` against `active_step_`:
         - If `< (active_step_.turn_id, active_step_.step_id)`: silently ignore (`IGNORED_STALE`, never emit `COMMISSION_FRAUD_PROOF` when `V1`–`V7` passes) and keep polling.
         - Verify exact match to `active_step_`'s `(turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head)` → clear `active_step_.active = false` and advance to token sampling.
    4. **Multi-Hop Stall Handling (Fixes Flaw #27):** On `MALFORMED_FRAME`, `TRANSPORT_ERROR`, or `step_watchdog_ms` expiry, send `STEP_STALLED(round)` to Coordinator and keep polling in `200 ms` slices up to `witness_exec_deadline_ms + challenge_deadline_ms` for either `head_witness_inbox_`, valid P2P `ACT_FINAL_HIDDEN`, or `session_aborted_`. If Coordinator reports `STEP_WITNESS_ADVANCED` (an upstream hop advanced via witness) yet the step still stalls downstream, Head may send up to `num_stages` `STEP_STALLED` rounds for that step.
- **Race-Free `hb_thread` Isolation Rule:**
  - `hb_thread` handles **only** `QUERY_ACTIVE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP` (pushing into `head_witness_inbox_` and signalling `comm_->interrupt_recv()`), `NODE_QUARANTINED`, `STEP_WITNESS_ADVANCED`, and `SESSION_ABORTED` (setting `session_aborted_ = true` and calling `comm_->interrupt_recv()`).
  - `hb_thread` **NEVER** calls `handle_unload_stage`, `handle_prepare_transport`, or `handle_assign_stage`, and **NEVER** mutates `comm_`, `stage_`, `reasoning_`, or `responding_`.

### 5.2 Worker State Machine (Intermediate Workers & Tail)
Each worker maintains under `step_state_mu_`:
- `bool has_started = false; uint32_t last_turn = 0; uint32_t next_step = 0;`
- `enum class WorkerStepPhase { WAITING_FOR_PREV, COMPUTING, RECEIVED_AND_SENT } phase_ = WAITING_FOR_PREV;` + `uint32_t phase_turn_ = 0, phase_step_ = 0;`
- `std::optional<CachedSentStep> last_sent_msg_;` (1-slot cache storing header + hashes + sigs, plus raw frame bytes **only if** `raw_len <= MAX_WS_WITNESS_BYTES = 2 MiB` — Fixes Flaw #28!)
- `std::optional<WireActivationMsg> witness_inbox_;`
- `std::optional<std::pair<uint32_t, uint32_t>> last_omission_reported_step_;`

**Exact Pre-Execution Verification Order (strictly BEFORE any KV mutation or `forward_packet`):**
1. **Receive:** Pop `witness_inbox_` if present (`via_witness = true`), else `comm_->recv_packet(stage_.prev_node_id, in_msg, 200, &recv_status)`.
   - `TIMEOUT`: `continue;`
   - `MALFORMED_FRAME` or `TRANSPORT_ERROR`: emit `OMISSION_REPORT` **at most once** for `(last_turn, next_step)`, sleep `100 ms` interruptibly, `continue;`.
2. **Fast Session & Algorithm Filter:** If `in_msg.session_id_hash != hash_session_id(stage_.session_id)` or `in_msg.sig_alg != session_.sig_alg` or `in_msg.sig_len != session_.sig_len` → deduplicated `OMISSION_REPORT` + `100 ms` backoff, `continue;`.
3. **Sender Signature Verification:** Compute `actual_pos_hash`, `payload_hash`, `M_hop`, and verify `Verify(sig_alg, pk_prev, M_hop, in_msg.sig_sender)`.
   - If **FALSE** → deduplicated `OMISSION_REPORT("invalid_sig_sender")` + `100 ms` backoff (Path 2), `continue;`.
4. **Stateless Commission Predicates (`V1`–`V7`):** Evaluate Section 6.1 predicates.
   - If **non-empty** → emit compact signed `COMMISSION_FRAUD_PROOF` (Path 1), do **NOT** touch KV cache or call `forward_packet`, `continue;`.
5. **Witness Idempotency Check:** If `via_witness` and `last_sent_msg_` matches `(in_msg.turn_id, in_msg.step_id)` → reply `DELIVER_WITNESS_RESULT(ok=true, already_completed=true, cached_header, cached_sig)` without re-executing `forward_packet`, `continue;`.
6. **Stale / Duplicate Replay Check:** If `has_started && (turn_id < last_turn || (turn_id == last_turn && step_id < next_step))` → silently drop (`IGNORED_STALE`, zero KV mutation, zero fault report).
7. **Lexicographical Transition & Local KV Bounds:**
   - Must satisfy `(!has_started && turn_id == 0 && step_id == 0)` OR `(has_started && turn_id == last_turn && step_id == next_step)` OR `(has_started && turn_id > last_turn && step_id == 0)`.
   - `pos_ids[0] >= 0`, contiguous `pos_ids[i] == pos_ids[0] + i`.
   - `step_id == 0`: `pos_ids[0] <= n_past_before`; `step_id >= 1`: `pos_ids[0] == n_past_before`.
   - `uint64_t(pos_ids[0]) + uint64_t(n_tokens) <= reasoning_.get_ctx_size()`.
8. **Execute & Forward:**
   - Set `(phase_ = COMPUTING, phase_turn_ = turn_id, phase_step_ = step_id)` under `step_state_mu_`.
   - Under `engine_mu_`: apply KV reset/truncation (`step_id == 0` only), run `reasoning_.forward_packet()`, save Hybrid SSM checkpoint on `step_id == 0`.
   - Construct outgoing `WireActivationMsg` (echoing `turn_id, cert_n_tokens, cert_pos_ids_hash, sig_head` verbatim), sign `M_hop` (`sig_sender`), update `(has_started=true, last_turn=turn_id, next_step=step_id+1, phase_=RECEIVED_AND_SENT, last_sent_msg_=...)` under `step_state_mu_` **before** `comm_->send_packet(...)`.
   - Transmit over P2P, and reply `DELIVER_WITNESS_RESULT` if `via_witness`.

---

## 6. Blame Attribution, Anti-Framing, Control-Plane Auth, & Recovery

### 6.0 Hardened Coordinator Control-Plane Authorization (Fixes Flaws #25 & #34)
Every WebSocket handler in `coordinator/coordinator.py` enforces strict socket-bound identity:
1. **`REGISTER`:** Reject if the client requests a `node_id` that already exists in `self._nodes` (never overwrite an active node/pubkey) or if `pubkey` fails Section 3.2 Rule 1. Assign `ws_node_id` immutably to that connection.
2. **`HEARTBEAT` & `INFERENCE_REQUEST`:** Require `ws_node_id` is registered and ignore/reject mismatched payload `node_id` (always key by `ws_node_id`).
3. **Head-Only Session Controls (`RESET_SESSION`, `UNLOAD_STAGE`, `STEP_STALLED`, `RECOVER_SESSION`):** Verify `ws_node_id == session.head_id`; silently reject/log unauthorized worker attempts.
4. **Recovery Pool Snapshot:** At `INFERENCE_REQUEST`, snapshot `eligible_pool` (`{n.node_id for n in eligible}`) in the `recovery_group` record; `RECOVER_SESSION` only selects from `eligible_pool \ (hard_quarantined ∪ soft_quarantined)`.
5. **`INSPECT_MODEL`:** Read `d_model = int(inspect_resp["d_model"])` (already returned by [executor.cpp](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/executor.cpp#L315)) and pass `d_model`, `n_layers`, and `sig_alg` into `ASSIGN_STAGE`.

### 6.1 Path 1 — Stateless Commission Predicates (`V1`–`V7`) & Anti-Framing Counter-Proof (Phase 2)
**Universal Emission Invariant:** No node (Head or Worker) may emit `COMMISSION_FRAUD_PROOF` unless `Verify(sig_alg, pk_sender, M_hop, sig_sender) == true` **AND** at least one predicate in `V1`–`V7` fails.

| Rule | Applies To | Violation Condition |
|---|---|---|
| **V1** | All | `Verify(sig_alg, pk_head, M_step, sig_head) == false`, **OR** (`!sender.is_tail` and (`n_tokens != cert_n_tokens` or `actual_pos_hash != cert_pos_ids_hash`)) |
| **V2** | All | `receiver_id != expected_receiver(sender_id)`, **OR** (`sender.is_tail` and `msg_type != 2`), **OR** (`!sender.is_tail` and `msg_type != 1`) |
| **V3** | All | `sig_alg != session.sig_alg` **OR** `sig_len != canonical_sig_len(session.sig_alg)` **OR** (`sender.is_tail` and (`dtype != final_dtype` or `flags != 1`)) **OR** (`!sender.is_tail` and (`dtype != inter_dtype` or `flags != 0`)) |
| **V4** | All | `next_layer != sender.layer_end` **OR** `d_model != session.d_model` |
| **V5** | All | (`sender.is_tail` and (`n_tokens != 1` or `n_pos != 0` or `actual_pos_hash != SHA384("")` or `payload_bytes != d_model * sizeof(final_dtype)`)), **OR** (`!sender.is_tail` and (`n_tokens == 0` or `n_pos != n_tokens` or `payload_bytes != uint64_t(n_tokens) * d_model * sizeof(inter_dtype)`)) |
| **V6** | All | `n_tokens > requested_ctx_size` **OR** `cert_n_tokens > requested_ctx_size` |
| **V7** | Non-Tail | `step_id >= 1` **AND** `n_tokens != 1` |

**Coordinator Adjudication:**
1. Verify `ws_node_id == reporter_id` and `Verify(sig_alg, pk_reporter, M_report, sig_reporter)`. If false → `INVALID_PROOF`.
2. Verify `Verify(sig_alg, pk_sender, M_hop, sig_sender)`. If false → `INVALID_PROOF`.
3. Evaluate `V1`–`V7`:
   - **Non-empty violations** → **`HARD_QUARANTINE(sender_id, reason="commission")`** and abort session for recovery.
   - **Empty violations:** If `reporter_id == head_id`, log warning and return `INVALID_PROOF`. Otherwise → **`HARD_QUARANTINE(reporter_id, reason="framing")`** and abort session for recovery.

### 6.2 Path 2 — Head-Gated Omission / Witness Challenge, `"COMPUTING"`, & Large-Frame Handling (Phase 2)
1. **Race-Safe Head Gating & Deduplication:**
   - Serialize fault adjudication per session. On worker `OMISSION_REPORT`, query Head via `QUERY_ACTIVE_STEP`; if `!active` or `(turn, step) != active`, silently ignore (per-socket token bucket `5 / 10 s`).
2. **Stalled Hop Localization (`PROBE_STEP`, Fixes Flaw #26):**
   - Probe all workers for `(turn_id, step_id)`. Walk stages in pipeline order `s_0 (Head) -> s_1 -> ... -> s_m -> s_0`:
     - **Case A — Earliest worker `v` replies `"COMPUTING"` (while `prev(v)` reports `RECEIVED_AND_SENT` or is Head):** Do *not* blindly exempt or immediately ban `v`. Grant `v` a single bounded execution grace window (`witness_exec_deadline_ms = max(step_watchdog_ms, challenge_deadline_ms)`) by issuing `CHALLENGE_STEP` to `v` with deadline `witness_exec_deadline_ms`. If `v` still fails to produce a valid signed outgoing hop before deadline → **`HARD_QUARANTINE(v, reason="computing_stall_timeout")`**. If `v` succeeds, re-probe downstream hop `(v, next(v))`.
     - **Case B — Earliest directed hop `(u, v)` where `u` claims `RECEIVED_AND_SENT` (or `u == Head`) and `v` claims `WAITING_FOR_PREV` (or fails to answer):** Proceed to Step 3.
3. **Sender Witness Challenge (`CHALLENGE_STEP` → `CHALLENGE_RESPONSE`):**
   - `u` must return its cached frame for `(turn_id, step_id)` within `challenge_deadline_ms` (`5,000 ms`): full frame base64 if `raw_len <= MAX_WS_WITNESS_BYTES (2 MiB)`, compact header+hashes+sigs if `raw_len > 2 MiB`.
   - Coordinator verifies `sig_sender` under `pk_u`, `V1`–`V7`, and exact match to Head's active `HeadStepCert`. Failure or timeout → **`HARD_QUARANTINE(u, reason="omission_challenge_failed")`**.
4. **Receiver Witness Delivery (`<= 2 MiB`) OR Immediate Edge-Separating Abort (`> 2 MiB`, Fixes Flaws #26–#28):**
   - **If `raw_len <= 2 MiB`:** Deliver verified frame via `DELIVER_WITNESS_STEP` to `v` with execution deadline **`witness_exec_deadline_ms = max(step_watchdog_ms, challenge_deadline_ms)`**.
     - If worker `v` times out or returns an invalid outgoing header/sig → **`HARD_QUARANTINE(v, reason="witness_delivery_failed")`**.
     - If both `u` and `v` comply → increment `edge_suspicion[(u, v)] += 1` (`edge_clean_streak[(u, v)] = 0`). If `edge_suspicion[(u, v)] < MAX_EDGE_CHALLENGES`, notify Head `STEP_WITNESS_ADVANCED` and allow re-probe if a downstream hop `(v, next(v))` also stalls on the same step (Fixes Flaw #27).
   - **If `raw_len > 2 MiB`:** Do *not* deadlock waiting for `v`. Increment `edge_suspicion[(u, v)] += 1` (`edge_clean_streak[(u, v)] = 0`); if `edge_suspicion[(u, v)] < MAX_EDGE_CHALLENGES`, add `(u, v)` to `temp_avoid_edges` for the upcoming re-plan and immediately trigger `SESSION_ABORTED(reason="large_frame_edge_replan")` so the request recovers cleanly instead of hanging.
5. **Sliding-Window Decay, Trusted-Head Boundary, & Pigeonhole Soft Quarantine:**
   - Every clean step increments `edge_clean_streak[(u, v)]`; reaching `EDGE_DECAY_CLEAN_STEPS = 32` resets `edge_suspicion[(u, v)] = 0`.
   - Once `edge_suspicion[(u, v)] >= MAX_EDGE_CHALLENGES` (default `2`), promote `(u, v)` to `broken_edges`:
     - If `u == head_id` → **`HARD_QUARANTINE(v)`**; if `v == head_id` → **`HARD_QUARANTINE(u)`**.
     - If any worker `c in {u, v}` has `>= 2` distinct non-Head neighbors across `broken_edges` → **`SOFT_QUARANTINE(c, reason="pigeonhole_soft")`**.
     - Otherwise abort session for edge-separating re-plan (`SESSION_ABORTED` to Head, `UNLOAD_STAGE` to workers).

### 6.3 Race-Free Teardown, Budget-Checked Re-Planning, & Clean Recovery (Phase 3)
1. **Race-Free Teardown:** Coordinator sends `UNLOAD_STAGE` **only to non-Head workers** (`data_stop_ = true` → `comm_->abort_active_io()` → `data_thread_.join()` → `comm_->close_all()`), and `SESSION_ABORTED` to Head.
2. **Constrained Budget-Checked `plan_pipeline_stages` (`coordinator/layer_planner.py`):**
   - Selects only from `eligible_pool \ (hard_quarantined ∪ soft_quarantined)`.
   - Searches candidate worker permutations from descending `(gpu_tier, score)` order:
     - Pass 1: avoids `broken_edges ∪ temp_avoid_edges` (both directed and undirected adjacency) while verifying `stage_est_bytes(i, start, end) <= budget`.
     - Pass 2 (fallback for $m = 2$ or tight heterogeneous VRAM): avoids directed `broken_edges ∪ temp_avoid_edges` while satisfying all stage memory budgets.
     - If none is budget-feasible, returns `PIPELINE_ERROR("no_feasible_separating_permutation")` cleanly.
3. **Head Recovery & State Preservation (Fixes Flaws #31 & #34):**
   - **`run_head_prompt` (Full Mid-Decode Seamless Continuation, capped at `max_session_recoveries = 3`):**
     - Save `SamplerConfig`, `Detokenizer` state (`pending_bytes_`, `first_token_`), and accumulated `CommTrafficStats` before re-running `handle_prepare_transport` / `handle_assign_stage`.
     - Route recovery `[Executor]` diagnostics to **`stderr`** so `stdout` and `scripts/run_attack_sweep.py` `generated_text` remain byte-clean.
     - Exit `run_distributed_step` within `<= 200 ms`, join `hb_thread`, close old `comm_`, send `RECOVER_SESSION(recovery_group_id)` on main thread, restore `SamplerConfig` + `Detokenizer` state, restart `hb_thread`.
     - For `committed_tokens = prompt_tokens || emitted_gen_tokens[0..s-1]`: verify `committed_tokens.size() < new_effective_ctx`, run one prefill (`turn_id = 0, step_id = 0`) over `pos_ids = [0 .. n_prompt + s - 1]` (calling `reasoning_.save_recurrent_checkpoint()` on Hybrid SSM), and resume decoding directly at token $s + 1$.
   - **`run_head_server` (Between-Request Recovery):** On `SESSION_ABORTED` mid-HTTP-request, abort cleanly, return HTTP 503 (`"Pipeline recovering; retry request"`), join `hb_thread`, execute `RECOVER_SESSION` on the main loop, restart `hb_thread`, reset `cached_tokens`, and serve the next request on the healthy ring. *(Avoids fragile live mid-SSE `pp_keepalive_thread` / `stop_seqs` recovery complexity while keeping server availability intact.)*

---

## 7. Control-Plane JSON Schemas & Concurrency Contract

### 7.1 Extended Existing Control Messages
- **`REGISTER` (Node → Coordinator):** adds `"sig_alg": "ed448"|"ecdsa-p384"|"ed25519"` and `"pubkey": "<lowercase hex>"`.
- **`INFERENCE_REQUEST` / `RECOVER_SESSION` (Head → Coordinator):** optional `"recovery_group_id": "<str>"`.
- **`PREPARE_TRANSPORT` (`session_config`):** adds `"security": { "mode": "none"|"strict", "sig_alg": "ed448", "step_watchdog_ms": 15000, "challenge_deadline_ms": 5000, "witness_exec_deadline_ms": 15000, "max_ws_witness_bytes": 2097152, "max_edge_challenges": 2, "edge_decay_clean_steps": 32, "max_session_recoveries": 3 }`.
- **`ASSIGN_STAGE` (Coordinator → Node):** adds `"d_model": int`, `"n_layers": int`, `"sig_alg": str`, `"stages": [{"node_id", "pubkey", "layer_start", "layer_end", "is_head", "is_tail"}, ...]`, and least-privilege `"peer_directory"` (adjacent peers only).

### 7.2 New OGPA v2 Control Messages
| Message | Phase | Direction | Key Fields |
|---|:---:|---|---|
| `FAULT_REPORT` | P2 | Node → Coordinator | `session_id`, `reporter_id`, `report_kind` (`"COMMISSION_FRAUD_PROOF"` \| `"OMISSION_REPORT"`), `body`, `sig_reporter` |
| `QUERY_ACTIVE_STEP` / `_ACK` | P2 | Coordinator ↔ Head | `session_id` → `active`, `turn_id`, `step_id`, `cert_n_tokens`, `cert_pos_ids_hash`, `sig_head`, `elapsed_ms` |
| `STEP_STALLED` | P2 | Head → Coordinator | `session_id`, `turn_id`, `step_id`, `round`, `cert_n_tokens`, `cert_pos_ids_hash`, `sig_head`, `reason` |
| `PROBE_STEP` / `_ACK` | P2 | Coordinator ↔ Worker | `session_id`, `turn_id`, `step_id` → `status` (`"WAITING_FOR_PREV"` \| `"COMPUTING"` \| `"RECEIVED_AND_SENT"`), optional `out_header` + `sig_sender` |
| `CHALLENGE_STEP` / `CHALLENGE_RESPONSE` | P2 | Coordinator ↔ Node | `session_id`, `turn_id`, `step_id`, `deadline_ms` → `ok`, `mode` (`"full_frame"` \| `"header_only"`), `frame_b64` (`<= 2 MiB`) or compact header+hashes+sigs |
| `DELIVER_WITNESS_STEP` / `DELIVER_WITNESS_RESULT` | P2 | Coordinator ↔ Node | `session_id`, `turn_id`, `step_id`, `frame_b64`, `deadline_ms` → `ok`, `already_completed`, `out_header`, `sig_sender` |
| `STEP_WITNESS_ADVANCED` | P2 | Coordinator → Head | `session_id`, `turn_id`, `step_id`, `edge_u`, `edge_v` |
| `SESSION_ABORTED` | P3 | Coordinator → Head | `session_id`, `recovery_group_id`, `reason`, `quarantined_node`, `quarantine_tier` (`"hard"` \| `"soft"` \| `"none_edge_replan"`) |
| `NODE_QUARANTINED` | P2 | Coordinator → Broadcast | `session_id`, `node_id`, `tier` (`"hard"` \| `"soft"`), `reason`, `violations` |

### 7.3 C++ Locking & Shutdown Ordering Contract
1. `WsControlClient`: make `fd_` `std::atomic<int>`, serialize `send_text` with `send_mu_`, and on send failure call `::shutdown(fd, SHUT_RDWR)` (leaving `::close()` exclusively to `close()` after reader exit — Fixes Flaw #33).
2. **Mutex hierarchy:** never acquire `engine_mu_` while holding `step_state_mu_`. Control handlers (`PROBE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP`, `QUERY_ACTIVE_STEP`, `SESSION_ABORTED`) touch **only** `step_state_mu_` and atomics (`session_aborted_`).
3. **Worker shutdown sequence:** `data_stop_ = true` → `if (comm_) comm_->abort_active_io()` (TCP `::shutdown` / libp2p `s.Reset()` + context cancel) → `data_thread_.join()` → `comm_->close_all()`.
4. **Head recovery sequence:** `hb_thread` sets `session_aborted_ = true` + `comm_->interrupt_recv()` → main thread exits `200 ms` `recv_packet` loop → `hb_stop = true; hb_thread.join()` → `comm_->close_all()` → save `SamplerConfig`/`Detokenizer`/stats → main thread runs `RECOVER_SESSION` → restore state & restart `hb_thread`.

---

## 8. Deterministic Positive & Negative Golden Vectors (Phase 1 Unit-Test Contract)

Phase 1's C++ `opengp_ogpa_test` and Python `coordinator/ogpa_crypto.py` MUST both pass all vectors below bit-for-bit on `OpenSSL 3.0.13`:

### 8.1 Positive Golden Vectors (`sig_alg = 1` / `Ed448` + `SHA-384`)
- **Seeds (RFC 8032 Section 7.4 TV1/TV2/TV3, 57 B each):**
  - `head`: `6c82a562cb808d10d632be89c8513ebf6c929f34ddfa8c9f63c9960ef6e348a3528c8a3fcc2f044e39a3fc5b94492f8f032e7549a20098f95b`
    → `pk` (57 B): `5fd7449b59b461fd2ce787ec616ad46a1da1342485a70e1f8a0ea75d80e96778edf124769b46c7061bd6783df1e50f6cd1fa1abeafe8256180`
  - `node-01`: `c4eab05d357007c632f3dbb48489924d552b08fe0c353a0d4a1f00acda2c463afbea67c5e8d2877c5e3bc397a659949ef8021e954e0a12274e`
    → `pk` (57 B): `43ba28f430cdff456ae531545f7ecd0ac834a55d9358c0372bfa0c6c6798c0866aea01eb00742802b8438ea4cb82169c235160627b4c3a9480`
  - `node-02`: `cd23d24f714274e744343237b93290f511f6425f98e64459ff203e8985083ffd616305de868a0c534702f40b50d60f47b78c7d416a5e474208`
    → `pk` (57 B): `c06e5addef21ab27e887eac27b55afac648f0e18254d2a34d7ac8c417376eca2b2aaaacb46b7916623cc19a1d05a2dfcf69ad4cecd94338f80`
- **Session:** `sig_alg = 1 (Ed448)`, `session_id = "sess-golden-ogpa-v2"`, `model_id = "qwen2-0_5b.gguf"`, `d_model = 896`, `n_layers = 24`, `requested_ctx_size = 512`, `inter_dtype = FP16 (1)`, `final_dtype = FP32 (0)`, stages: `head [0..8)`, `node-01 [8..16)`, `node-02 [16..24) tail`.
- **Step:** `turn_id = 0`, `step_id = 0`, `pos_ids = [0, 1, 2, 3]`, `payload = 0x00 0x3c` repeated `4 * 896` times (`7,168 B`), `sender = "head"`, `receiver = "node-01"`, `next_layer = 8`, `msg_type = 1`, `dtype = 1`, `flags = 0`.
- **Digests & Signatures:**
  - `session_id_hash (FNV-1a)`: `0x875df589ea1ed092`
  - `session_ctx_hash (SHA-384)`: `de13594687f7283f1f23d33e1aa1f2518311ca182deb1678c1f93126542a757371e96544081bff2f22cce113df23ce6c`
  - `pos_ids_hash([0..3])`: `004604894bea38d959600db829f6e34fefdf09fd271c0184b0dfa4e35615282bfea7818484c46c468ef390126c7d92f0`
  - `M_step`: `1fce5f20e067daef2b215ab6ab870539f73d8c3cd077d0e77f13b2901dfabaaab6a46cfaa611fbcd7ae6efa501b83228`
  - `sig_head (114 B)`: `a1b242f3e962d89c3959431a77670b05c515bf47128f8e7b00581e6503df91c925c1e33dbcdd75ee5cfd04666bbef85880f13a4c90f50f3c806fe12c1d90e141d920ac2a36c847b7993195b9f75396c150a8be9639bfeaea4edce51dccc00d2d3879b82e64cf7ed7fe80ff6f1a3ec17d2c00`
  - `payload_hash`: `2a12e3bd054de8b4c0df4dc7d549962efbaff960386ce9d3cfa02ccc530edc6b4de2e1d2c1bfe24b7fb3aa752211280c`
  - `M_hop`: `5ac10aa0ad7c1a087c847baecd88e3d63e5f4d537e675af7788c72e173a89fb64e51b78dab7aa3d15f742c34c846901c`
  - `sig_sender (114 B)`: `80a15a40dca33d35129e890ea2afd5f82be00afa2693edf5c211d5872b7935785e553e749c54a3c0fc4c2e24a7c982eb2738f0e1c672a71480e1e3d6f3e897daf1ace79ae811e14ec8e4e1032fc99bf94dab3cb72a19c10291ff8625db6243c27c451b28a95a5cdcd0660dfba9d12deb3500`

### 8.2 Mandatory Negative Consensus Vectors (MUST Reject in Both C++ and Python)
1. **4 Edwards448 Small-Order Public Keys (cofactor = 4):**
   - `(0, 1)`: `010000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000`
   - `(0, -1)`: `fefffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffffffffffffffffffffffffffffffffffffffffffffffffff00`
   - `(1, 0)`: `000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080`
   - `(-1, 0)`: `000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000`
2. **Non-Canonical `Ed448` Public Key `y = p_448`:**
   - `fffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffffffffffffffffffffffffffffffffffffffffffffffffff00`
3. **Non-Canonical `Ed448` Scalar `S = L_448` (with `pk_head`, `M_step` above):**
   - `a1b242f3e962d89c3959431a77670b05c515bf47128f8e7b00581e6503df91c925c1e33dbcdd75ee5cfd04666bbef85880f13a4c90f50f3c80f34458ab92c27823558fc58d72c26c219036d6ae49db4ec4e923ca7cffffffffffffffffffffffffffffffffffffffffffffffffffffff3f00`
4. **`ECDSA-P384` High-`s` Malleability Rejection:**
   - Any raw 96 B signature with `s > 0x7fffffffffffffffffffffffffffffffffffffffffffffffe3b1a6c0fa1b96efac0d06d9245853bd76760cb5666294b9` (`n_384 // 2`) MUST be rejected even if mathematically valid under ASN.1 DER.

---

## 9. Phased Implementation Blueprint (Detection → Identification → Recovery)

Build and verify each phase independently before moving to the next:

### Phase 1 — Detection & Pre-Execution Prevention (Milestone M4)
- **Goal:** Lock the final wire format once (`sig_alg` + `HeadStepCert` + `sig_sender` included from day 1 so wire framing and Q3 benchmarks never churn), harden control-plane auth, and block 100% of structural/KV attacks before `forward_packet()`.
- **Deliverables:**
  1. Link OpenSSL `libcrypto` in `CMakeLists.txt`; implement `include/distributed/pipeline_auth.h`, `src/distributed/pipeline_auth.cpp`, and `coordinator/ogpa_crypto.py` supporting `Ed448` (default), `ECDSA-P384`, and `Ed25519` (ablation) + `SHA-384`.
  2. Add `opengp_ogpa_test` (C++) and Python test verifying all Section 8 positive & negative vectors bit-for-bit.
  3. Add `--security none|strict`, `--sig-alg ed448|ecdsa-p384|ed25519`, and `--step-watchdog-ms <N>`; unify `OGPA v1/v2` framing + `RecvStatus` + pre-allocation frame bounds across `communicator.cpp`, `tcp_communicator.cpp`, and `libp2p_communicator.cpp`.
  4. Harden `coordinator/coordinator.py` control auth (Section 6.0: non-overwriting `REGISTER` with pubkey check, `ws_node_id` binding on all messages, Head-only `RESET_SESSION`/`UNLOAD_STAGE`, read `d_model` from `MODEL_INFO`, 128-bit `session_id`, least-privilege `peer_directory` + `stages` roster).
  5. Wire `HeadStepCert` + `sig_sender` + `V1`–`V7` + monotonic `(turn_id, step_id)` + local KV bounds + `run_head_prompt` `effective_ctx` guard into `executor.cpp`.
- **Exit Gate:** `--security none` stays bit-identical to baseline; `--security strict` blocks 100% of `prefill_inflate`, `decode_inflate`, `kv_desync`, `ctx_overflow`, and replay with 0 extra Coordinator RTT; measure Q3 honest overhead (`Ed448` vs `ECDSA-P384` vs `Ed25519`).

### Phase 2 — Identification & Anti-Framing Blame (Milestone M5a)
- **Goal:** Accurately attribute both commission and omission/framing faults with 0% false eviction, without yet wiring live mid-decode recovery.
- **Deliverables:**
  1. Implement `OGPH v2` non-blocking single-inbound-peer handshake + `200 ms`-sliced interruptible `recv_all` with bounded `body_timeout` in `tcp_communicator.cpp`.
  2. Implement Path 1 (`COMMISSION_FRAUD_PROOF` + anti-framing reporter counter-proof → `HARD_QUARANTINE`).
  3. Implement Path 2 (`OMISSION_REPORT` dedup, `QUERY_ACTIVE_STEP`, `STEP_STALLED` multi-hop loop, `PROBE_STEP` incl. `"COMPUTING"`, `CHALLENGE_STEP`, `<= 2 MiB` `DELIVER_WITNESS_STEP` with `witness_exec_deadline_ms`, `> 2 MiB` immediate edge-separating abort, `edge_suspicion` + `32`-step decay, Trusted-Head boundary, and pigeonhole `SOFT_QUARANTINE`).
  4. Add constrained VRAM-budget-checked edge-avoiding permutation search to `coordinator/layer_planner.py`.
  5. Add Q4 adversarial modes (`corrupt_sig`, `false_accuse_commission`, `false_accuse_omission`, `rational_sender`, `rational_receiver`, `partial_body_slowloris`) to `AttackConfig`.
- **Exit Gate:** 100% commission & direct-omission attribution, 0% false eviction under framing and partial-body slowloris, and verified pigeonhole identification across two sequential prompts (`m = 3, 4`).

### Phase 3 — Automated Recovery & Seamless Continuation (Milestone M5b)
- **Goal:** Recover automatically from mid-prefill and mid-decode faults with bounded TTR and zero corrupted tokens or deadlocks.
- **Deliverables:**
  1. Implement `abort_active_io()` on both `Ipv4TcpCommunicator` (`POLLOUT` slicing + `::shutdown`) and `Libp2pCommunicator` (`bridge.go` `s.Reset()` + per-session cancel context), plus atomic `fd_` + `::shutdown` in `WsControlClient`.
  2. Implement `SESSION_ABORTED` → main-thread `RECOVER_SESSION` with `eligible_pool` snapshot freezing and `recovery_group_id` tracking.
  3. Wire `run_head_prompt` mid-decode `committed_tokens` prefill continuation preserving `SamplerConfig`, `Detokenizer` (`pending_bytes_`, `first_token_`), `stderr`-only recovery logs, dynamic `sess_hash`, Hybrid SSM checkpoint re-save, and accumulated `CommTrafficStats`.
  4. Wire `run_head_server` clean between-request recovery (`HTTP 503` on mid-request abort, join/recover/restart `hb_thread` cleanly).
  5. Extend `scripts/run_attack_sweep.py` to run the complete Q1–Q4 2×2 matrix and record TTR, block rate, eviction accuracy, and false-positive rate.
- **Exit Gate:** Mid-prefill and mid-decode faults in `run_head_prompt` recover automatically within `max_session_recoveries = 3` producing exact deterministic `--temp 0 --seed 42` text with zero duplicated/corrupted tokens and clean `run_attack_sweep.py` parsing.
