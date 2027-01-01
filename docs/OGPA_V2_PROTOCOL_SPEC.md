# OGPA v2 Protocol Specification (Revision 4 — Final Pre-Implementation Freeze)
## Authenticated Pipeline Metadata, KV-State Hardening, and Anti-Framing Blame Attribution for OpenGP_DIS

- **Branch:** `exp/pipeline-auth-defense` (branched from `exp/pipeline-attack-eval` tag `track-a-v1-baseline`, commit `8106c5b`)
- **Status:** Final dual-audited pre-implementation freeze — ready for phased implementation (Phase 1 Detection → Phase 2 Identification → Phase 3 Recovery)
- **Crypto Baseline:** Algorithm-agile `OGPA v2` defaulting to **RFC 8032 / FIPS 186-5 `Ed448` + FIPS 180-4 `SHA-384`** via shared **OpenSSL `libcrypto` (C++) ↔ Python `cryptography` (OpenSSL)** plus explicit ~15-line modular-field `validate_public_key()`, aligned with NIST's late-December 2026 accelerated transition schedule (deprecating `< 384`-bit curves such as `Ed25519`/`P-256`, disallowed after Dec 31, 2027).
- **Verification Basis:** Golden `Ed448` + `SHA-384` transcripts, RFC 8032 Section 7.4 TV1–TV3 keys, Edwards448 & Ed25519 Euler curve checks, small-order `S = 0` & off-curve (`y = 2`) negative vectors, `ECDSA-P384` compressed-key + low-`s` round-trips, wire-overhead math, and local `OpenSSL 3.0.13` sign/verify benchmarks all machine-verified against live `OpenGP_DIS` source files.

---

## 1. Scope, Threat Model, and Exact Attribution Guarantees

### 1.1 Security Goals (Layer 1 — Metadata, Liveness, and Blame Integrity)
When `--security strict` is enabled (propagated session-wide from Head via Coordinator `PREPARE_TRANSPORT`), **OGPA v2** provides:
1. **Zero-RTT Pre-Execution Structural & KV Authentication (Phase 1):** Every worker deterministically blocks `prefill_inflate`, `decode_inflate`, `kv_desync` (reset/truncation/forward-jump), `ctx_overflow`, header/dtype/layer/Tail tampering, cross-session replay, cross-turn replay, `RESET_SESSION` replay, and step skipping **before** mutating KV cache or invoking `forward_packet()`, with **zero extra Coordinator round-trips on the happy path**.
2. **Unconditional 0% False Eviction on Cryptographic Proofs (Phase 2 — Path 1):**
   - Any worker signing a packet that violates objective stateless invariants (`V1`–`V7`) produces a compact (`< 1 KB`, zero tensor payload) `COMMISSION_FRAUD_PROOF` → **hard quarantine** (0% false positive over arbitrary asynchronous/lossy networks).
   - Any worker reporter signing a `COMMISSION_FRAUD_PROOF` whose embedded packet is `V1`–`V7`-compliant produces a non-repudiable anti-framing counter-proof → **hard quarantine of the reporter** (0% false positive).
3. **Qualified Anti-Framing & Omission Attribution (Phase 2 — Path 2):**
   - **Direct Witness / Control Liveness Failure (`PROBE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP`, or `"COMPUTING"` timeout / invalid signature to Coordinator, gated by Head `QUERY_ACTIVE_STEP`):** **0% false eviction** assuming the honest node's control WebSocket responds within `challenge_deadline_ms` and its legitimate `forward_packet()` completes within the step-aware execution window `witness_exec_deadline_ms(step_id) = max(active_watchdog_ms(step_id), challenge_deadline_ms)` → **hard quarantine**.
   - **Pair-Ambiguous Witness Compliance & Large-Frame Pigeonhole ($m \ge 3$ workers, $f = 1$):** When both endpoints of a stalled P2P hop `(u, v)` comply under Coordinator witness relay (or on `> 4 MiB` prefills routed through `large_frame_edges`), **0% false eviction holds under reliable honest-to-honest and honest-to-Head P2P links**. To protect honest nodes against transient WAN/Wi-Fi packet loss on real networks, `edge_suspicion[(u, v)]` decays to `0` after `EDGE_DECAY_CLEAN_STEPS = 32` consecutive clean steps, and pigeonhole attribution applies **session-scoped soft quarantine**.
4. **Automated Recovery Without Corrupting Output (Phase 3):** Clean abort of stalled TCP/`libp2p` I/O, edge-separating minimum-overflow re-planning, and seamless mid-decode continuation in `run_head_prompt` (preserving `Sampler` config+RNG, `Detokenizer` UTF-8 state, independent `session_step_id`, clean `stdout`, and traffic stats), with clean between-request recovery in `run_head_server`.
5. **Backward Compatibility for 2×2 Evaluation:** `--security none` keeps `OGPA v1` (`version = 1`, 40-byte header) and `OGPH v1` byte-identical to `track-a-v1-baseline`.

### 1.2 Threat Model & Explicit Boundaries
- **Trusted Principals:** The **Head** (Stage `0`, runs Perception, Stage 0 layers, `lm_head`, and Sampler; **never** subject to quarantine) and the **Coordinator** (matchmaking, key directory distribution, fault adjudication, and re-planning).
- **Adversary ($f = 1$ Single Byzantine Worker):** At most one participating worker $W^* \in \{W_1, \dots, W_m\}$ is arbitrarily Byzantine: it may inflate `n_tokens`, forge `pos_ids`, alter header fields, send partial-body slowloris TCP frames, stall downstream `send_packet` / `OGPC` windows, release late P2P packets to race witness delivery, drop or stall packets (single-side or dual-side), stop reading TCP/QUIC streams, open slowloris TCP handshakes, replay prior packets, spoof Coordinator JSON control messages, impersonate peers on `ipv4_tcp`, or file false fault reports.
- **Out-of-Band Identity & Sybil Boundary (Explicit):** Persistent user/node admission and long-term account banning (e.g., email/account verification) are handled **out-of-band** outside `OGPA v2`. Within `OGPA v2`, `HARD_QUARANTINE` evicts the offending registered `node_id` / `pubkey` from current and future sessions and emits a third-party verifiable `COMMISSION_FRAUD_PROOF` suitable for external account banning. To prevent an evicted worker from reconnecting mid-recovery of the *active* user request, Coordinator freezes the `eligible_pool` snapshot at `INFERENCE_REQUEST` for any subsequent `RECOVER_SESSION`.
- **Control-Plane Transport Boundary (Explicit):** `WsControlClient` ([control_client.cpp](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/control_client.cpp#L27)) currently speaks plaintext `ws://`. Under `OGPA v2`, key registration (`REGISTER`) and stage/pubkey distribution (`ASSIGN_STAGE`) assume a trusted control network (localhost, private LAN, WireGuard/SSH tunnel, or TLS-terminating `wss://` reverse proxy). Untrusted-Coordinator `libp2p` `PeerID` key pinning is explicitly deferred as future work and **not** claimed here.
- **Async Liveness Trade-Offs (Explicit):**
  - *Sub-watchdog slowdown:* Split watchdogs (`--prefill-watchdog-ms 15000`, `--decode-watchdog-ms 5000`) bound unpunished decode delays to `< 5 s/step` rather than `< 15 s/step`; catching delays strictly below the active watchdog requires hardware-calibrated per-stage SLOs (out of scope for Layer 1).
  - *Decay farming:* Resetting `edge_suspicion` after `EDGE_DECAY_CLEAN_STEPS = 32` prevents transient WAN glitches from accumulating into false evictions, at the known trade-off that an attacker dropping 1 packet every 33 steps stays below `MAX_EDGE_CHALLENGES = 2`.
- **Explicit Non-Goals (Out of Scope for Track A):**
  1. Valid-shape activation-value poisoning, lazy/free-riding layer skipping, or model weight substitution (Layer 2 compute integrity — e.g., SVIP, TOPLOC).
  2. Multi-worker collusion ($f \ge 2$).
  3. Activation-inversion / prompt-reconstruction privacy.

---

## 2. Pre-Implementation Audit Ledger (44 Concrete Flaws Resolved Across Rev 1–4)

Inspecting the live `OpenGP_DIS` codebase and running dual independent audits across Revisions 1–3 caught **44 concrete defects** before writing implementation code:

| # | Rev | Flaw Discovered | Root Cause in Codebase / Earlier Draft | Resolution in OGPA v2 (Rev 4) |
|---:|:---:|---|---|---|
| 1 | R1 | **Multi-turn `step_id` reset breaks monotonic `step_id`** | `run_head_server` (`executor.cpp:1602`) reuses `session_id` and resets `step_id = 0` each turn. | Add monotonic `uint32_t turn_id` (`4 B`) to `OGPA v2`, `M_step`, and `M_hop` with lexicographical `(turn_id, step_id)` transitions. |
| 2 | R1 | **`Ipv4TcpCommunicator` bypasses `communicator.cpp` framing** | `tcp_communicator.cpp:258,360` hardcodes 40 B `v1` headers inline. | Unify `OGPA v1` & `OGPA v2` framing helpers across `Ipv4TcpCommunicator` and `Libp2pCommunicator`. |
| 3 | R1 | **Cross-hop impersonation via unauthenticated `OGPH` on `ipv4_tcp`** | `tcp_communicator.cpp:335-346` trusts plaintext `peer_id` and overwrites `inbound_fds_[peer_id]`. | Add 1-RTT challenge-response **`OGPH v2`** (`OGPC` 32 B CSPRNG nonce + signature over `"OGPA-HELLO-V2"`) before touching `inbound_fds_`. |
| 4 | R1 | **`recv_packet` boolean conflates poll timeout with malformed frame** | `executor.cpp:793` treats `false` from `recv_packet(..., 200)` as idle timeout. | Add `enum class RecvStatus { OK, TIMEOUT, MALFORMED_FRAME, TRANSPORT_ERROR }`. |
| 5 | R1 | **Workers do not receive `effective_ctx` in `ASSIGN_STAGE`** | `coordinator.py:377-398` sends `effective_ctx_size` only to Head in `PIPELINE_READY`. | Bind `session_ctx_hash` to `requested_ctx_size`; enforce local `pos0 + n_tokens <= reasoning_.get_ctx_size()` on workers and `p_out.n_tokens < effective_ctx` on Head. |
| 6 | R1→R3 | **Monocypher `crypto_eddsa_*` != RFC 8032 & lacks NIST ≥384-bit curves** | Core `monocypher.c` uses BLAKE2b-512 EdDSA and has no `Ed448`/`P-384`. | Drop Monocypher; use shared **OpenSSL `libcrypto`** (C++) and **`cryptography`** (Python) with **`Ed448` + `SHA-384`** default. |
| 7 | R1 | **Auxiliary `pos0` framing vector & Tail `ACT_FINAL_HIDDEN` verification** | Unauthenticated auxiliary fields let reporters frame senders; Tail returns `n_tokens=1, pos_ids=[]` even during prefill. | Include `cert_n_tokens (4 B)` inside `HeadStepCert` and sign all `M_step` inputs inside `M_hop`. |
| 8 | R1 | **Stale replay cannot be a stateless commission proof** | Replayed old packets pass `V1`–`V7`; treating them as commission proofs lets receivers frame senders. | Restrict `COMMISSION_FRAUD_PROOF` strictly to `V1`–`V7`; drop stale P2P `(turn, step) < expected`. |
| 9 | R1 | **Per-node sender challenge budget is vulnerable to receiver framing** | Penalizing sender $W_j$ alone lets malicious $W_{j+1}$ drop P2P and comply on witness. | Use symmetric pairwise directed `edge_suspicion[(u, v)]` + edge-separating re-plan + pigeonhole attribution. |
| 10 | R1 | **`run_head_prompt`'s `hb_thread` discards incoming WS messages** | `executor.cpp:1028-1031` reads WS messages into `dummy` and drops them. | Dispatch read-only/abort control messages (`QUERY_ACTIVE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP`, `STEP_WITNESS_ADVANCED`, `SESSION_ABORTED`) in `hb_thread`. |
| 11 | R1 | **Slow-link `DELIVER_WITNESS_STEP` double-execution race** | Late witness arrival after P2P completion would double-append to KV cache. | Check 2-slot `last_sent_msgs_[2]` keyed by `(turn_id, step_id)` and return `already_completed = true` idempotently. |
| 12 | R1→R4 | **Large prefill witness frames bloat WS & exceed 32 MiB cap** | `coordinator.py:435` caps WS frames at `32 MiB`; `16 MiB` base64 JSON (`21.3 MiB`) chokes `mini_json`/`WsControlClient` on WAN. | Set single-frame **`MAX_WS_WITNESS_BYTES = 4 MiB`** (`5.33 MiB` base64 JSON, bumping `control_client.cpp:296` read timeout to `20,000 ms`) + persistent `large_frame_edges` pigeonhole (Flaw #40). |
| 13 | R1 | **48-bit `session_id` entropy & multiplication overflow edge cases** | `coordinator.py:273` truncates UUID4 to 48 bits; `communicator.cpp:98` multiplies `size_t` shapes directly. | Use full 128-bit UUID4 `session_id` and overflow-safe `uint64_t` shape bounds. |
| 14 | R2 | **C++ UAF on Head if `hb_thread` runs `UNLOAD_STAGE` / `ASSIGN_STAGE`** | `executor.cpp:368,522,1086,1322`: Head's main thread uses `comm_` and `responding_` without `engine_mu_`. | Coordinator sends `UNLOAD_STAGE` **only to workers** and `SESSION_ABORTED` to Head. `hb_thread` sets `session_aborted_ = true`; Head joins `hb_thread` and recovers on main thread. |
| 15 | R2 | **C++ deadlock on TCP zero-window stall during `UNLOAD_STAGE`** | `tcp_communicator.cpp:32-45` blocks in `::send()` without `POLLOUT` timeout; `executor.cpp:614` joins `data_thread_` before `close_all()`. | Add `200 ms` `POLLOUT` slicing + `io_aborted_` + bounded `send_timeout_ms` to `send_all`, and call `comm_->abort_active_io()` **before** `data_thread_.join()`. |
| 16 | R2 | **Tail step-replay self-contradiction quarantining `Head`** | Rev 1 emitted `COMMISSION_FRAUD_PROOF` on Tail cert-echo mismatch; replayed Step 0 passes `V1`–`V7`. | Head drops stale `(turn, step) < active_step_` on `ACT_FINAL_HIDDEN` (`IGNORED_STALE`); never emit commission proof if `V1`–`V7` passes; never quarantine `head_id`. |
| 17 | R2→R4 | **C++ vs Python EdDSA verifier split-brain** | Black-box wrapper around cofactored `crypto_ed25519_check` cannot reject order-$2L$ $R' = [r]B + T_2$. | Execute the **exact same OpenSSL `libcrypto` C verifier** in both C++ and Python (`cryptography`), paired with identical explicit `validate_public_key()` (Flaw #37). |
| 18 | R2 | **Zero-crypto slowloris framing in `accept_until_peer`** | `tcp_communicator.cpp:328-339` blocks `5,000 ms` on a single accepted socket's hello. | Restrict `peer_directory` to adjacent peers only, and multiplex `listen_fd_` + persistent bounded `pending_handshakes_` via `::poll()` (Flaws #30, #44). |
| 19 | R2 | **Mid-decode recovery duplicates already-streamed tokens** | Replaying only prompt tokens re-emits tokens `1..s` to stdout on mid-decode faults. | Track `committed_tokens = prompt_tokens || emitted_gen_tokens[0..s-1]`, run one prefill (`turn_id = 0, step_id = 0`) on recovered ring, resume at token $s + 1$. |
| 20 | R2 | **Unqualified "0% FP" overclaim for Path 2 pigeonhole on lossy WANs** | 1 attacker-broken edge + 1 natural WAN timeout gives an honest node 2 broken neighbors. | Qualify reliable-honest-link assumption; decay `edge_suspicion` after `32` clean steps; make pigeonhole **session-scoped soft quarantine**. |
| 21 | R2→R4 | **`layer_planner.py` hard-sorts scores & lacks budget-aware edge separation** | `layer_planner.py:103-109` unconditionally sorts by score; hard budget rejection breaks streamed-GPU fallback. | Add constrained permutation search avoiding `broken_edges ∪ large_frame_edges`, preferring `0`-overflow plans and falling back to minimum-overflow plans (Flaw #39). |
| 22 | R2 | **`OMISSION_REPORT` step-boundary race & tight-loop WS flood** | Dead stream returning `TRANSPORT_ERROR` in `0 ms` floods WS; step-boundary `active == false` window could penalize honest reporters. | Deduplicate `OMISSION_REPORT` to at most **1 per `(session_id, turn_id, expected_step)`** + `100 ms` backoff; Coordinator silently ignores non-active / aborted-session reports (token-bucketed). |
| 23 | R3 | **NIST Dec 2026 deprecation of `Ed25519` (`< 384`-bit curves disallowed Dec 31, 2027)** | Rev 2 hardcoded `Ed25519` with no `sig_alg` field; `ECDSA-P384` measured **9.3× slower** (`14.34 ms/tok`) on `OpenSSL 3.0.13`. | Add `uint8_t sig_alg` + `uint16_t sig_len` agility; default to **`Ed448`** (`3.56 ms/tok` — **4× faster than P-384**, NIST ≥384-bit acceptable through Dec 31, 2028) + **`SHA-384`** (`534 MB/s`), with optional `ECDSA-P384`, legacy `Ed25519` ablation, and reserved `ML-DSA-44` PQC slot. |
| 24 | R3 | **Partial-body TCP slowloris in `recv_all` frames honest `W2` into `HARD_QUARANTINE`** | `tcp_communicator.cpp:400-411` uses `body_timeout = 120 s` and resizes `payload` up to `64 MiB` before auth. | Slice `recv_all` in `200 ms` chunks checking `io_aborted_ \|\| recv_interrupted_`; enforce tight bounded `body_timeout`; validate header `payload_bytes` against session bounds **before** allocating. |
| 25 | R3 | **4 existing `coordinator.py` control-plane auth bypasses + missing `d_model`** | `coordinator.py:116-200,400-426`: `REGISTER` overwrites active `node_id`; any worker can send `UNLOAD_STAGE`/`RESET_SESSION`, spoof `HEARTBEAT`, or spoof `INFERENCE_REQUEST`; `coordinator.py:258` ignores `d_model`. | Bind every control message strictly to socket-authenticated `ws_node_id`; forbid overwriting an active `node_id`; enforce `ws_node_id == session.head_id` on Head-only messages; parse `d_model = int(inspect_resp["d_model"])`. |
| 26 | R3→R4 | **Undefined `PROBE_STEP` `"COMPUTING"` state & fixed `5 s` prefill witness deadline** | Rev 2 never handled `"COMPUTING"`, and `5 s` deadline is shorter than legitimate CPU/streamed-GPU prefill. | Explicitly handle `"COMPUTING"` and use step-aware **`witness_exec_deadline_ms(step_id) = max(active_watchdog_ms(step_id), challenge_deadline_ms)`**. |
| 27 | R3 | **Single-shot `STEP_STALLED` + dual-side drop kills Step 1 with zero recovery** | Malicious `W2` complies on `(W1, W2)` witness (`edge_suspicion = 1 < 2`) and drops P2P to `W3`; Head sent `STEP_STALLED` once and dies. | Loop witness adjudication across downstream hops on the same stalled step (up to `num_stages` rounds per step) until step completes or aborts. |
| 28 | R3→R4 | **Large prefill witness deadlock & `last_sent_msg_` RAM waste** | Above witness cap, `v` never receives Step 0 while `edge_suspicion = 1 < 2` triggers no abort; `last_sent_msg_` copied `33–134 MiB` payloads. | Cache raw bytes in `last_sent_msgs_` **only if `raw_len <= 4 MiB`**; above `4 MiB`, immediately abort & record `large_frame_edges` (Flaw #40). |
| 29 | R3→R4 | **`RESET_SESSION` resetting `turn_id = 0` enables pre-reset cert replay** | Resetting `turn_id = 0` under same `session_ctx_hash` makes pre-reset certs replayable. | Keep `turn_id` strictly monotonic across `RESET_SESSION` with explicit `min_next_turn_id` / `min_accepted_turn_` worker fence (Flaw #38). |
| 30 | R3 | **`OGPH v2` oldest-eviction FIFO enables WAN handshake starvation** | Evicting oldest pending socket lets an attacker flood `connect()` and evict honest `W1`. | Stop accepting on `listen_fd_` once `inbound_fds_[prev_node_id]` is authenticated; reject overflow (max `8` total, max `2` per source IP) instead of evicting. |
| 31 | R3→R4 | **Mid-decode recovery wipes `Sampler`/`Detokenizer`, corrupts `stdout`, & leaves stale `sess_hash`** | `executor.cpp:523,550-566` resets `responding_`; `executor.cpp:444,514` & `reasoner_engine.cpp:495` log to `stdout`; `executor.cpp:1051,1365` capture `const sess_hash`; `comm_` reset zeros `tg_tx_bytes`. | Copy full `Sampler` (`config_` + `rng_`) + `Detokenizer` (`pending_bytes_`, `first_token_`); route recovery logs + `reasoner_engine.cpp:495` to `stderr`; separate `stdout`/`stderr` in `run_attack_sweep.py` (Flaw #43); compute `sess_hash` dynamically; accumulate `CommTrafficStats`. |
| 32 | R3 | **`run_head_prompt` missing `effective_ctx` guard risks honest-worker eviction** | Unlike `run_head_server:1526`, `run_head_prompt:1131` doesn't reject `p_out.n_tokens >= effective_ctx` after GPU KV halving. | Enforce `p_out.n_tokens < effective_ctx` in `run_head_prompt` before dispatching prefill. |
| 33 | R3 | **`Libp2pCommunicator` `UNLOAD_STAGE` deadlock & `WsControlClient` FD race** | `bridge.go:618-636` blocks `2 × 120 s = 240 s` and `reset_streams` calls `s.Close()` instead of `s.Reset()`; `control_client.cpp:254-257` closes plain `int fd_` while polled. | Add `bridge.go` per-session cancel context + inbound/outbound `s.Reset()` (Phase 3); make `WsControlClient::fd_` atomic + `::shutdown()` on send error. |
| 34 | R3 | **Mid-recovery rejoin hijack & `run_head_server` live SSE recovery complexity** | Evicted worker reconnecting in `< 50 ms` enters `RECOVER_SESSION`; live mid-SSE recovery adds fragile `pp_keepalive_thread`/`stop_seqs` races. | Freeze `eligible_pool` at `INFERENCE_REQUEST` for `RECOVER_SESSION`; scope live mid-decode recovery to `run_head_prompt`, and recover `run_head_server` cleanly between requests. |
| 35 | **R4** | **Downstream `send_packet` freeze & `DELIVER_WITNESS_RESULT` ordering frames honest workers** | Rev 3 §5.2 Step 8 sent P2P *before* replying `DELIVER_WITNESS_RESULT` and lacked bounded `send_timeout_ms` / `send_interrupted_`; `Head -> W1` send failure aborted instead of stalling. | Reply `DELIVER_WITNESS_RESULT` **before** `comm_->send_packet(...)`; enforce step/size-aware `send_timeout_ms` (`2,000 ms` decode up to `min(prefill_watchdog_ms / 2, 7500 ms)` prefill) + `send_interrupted_` on `witness_inbox_` arrival; treat `Head -> W1` send failure as `STEP_STALLED`. |
| 36 | **R4** | **Late P2P release overwrites 1-slot `last_sent_msg_` & silent stale drop frames honest `W2`** | Malicious `W1` releases Step `s` + `s+1` over P2P right before answering `CHALLENGE_STEP(0, s)`; `W2` overwrites 1-slot cache and silently drops `DELIVER_WITNESS_STEP(0, s)` → false `HARD_QUARANTINE(W2)`. | Use 2-slot `last_sent_msgs_[2]` ring buffer; always reply `DELIVER_WITNESS_RESULT(ok=true, already_completed=true)` on stale `via_witness`; re-check `QUERY_ACTIVE_STEP` right before `DELIVER_WITNESS_STEP` and Path 2 `HARD_QUARANTINE`. |
| 37 | **R4** | **`OpenSSL 3.0.13` accepts off-curve / small-order `Ed448` & `Ed25519` keys and `S = 0` forgeries** | Empirically verified: `EVP_PKEY_public_check` returns `1` on off-curve (`y=2`) and small-order keys, and `ED448_verify` accepts `sig = pk \|\| 0^57` (`S = 0`) for *any* message on `(1,0)/(-1,0)` (and `Ed25519` accepts `S = 0` on `(0,1)` unconditionally and `(0,-1)` parity-dependently). | Implement explicit ~15-line modular-field `validate_public_key()` in both `pipeline_auth.cpp` (`BN_*`) and `ogpa_crypto.py` (`int`/`pow`) with exact untwisted (`d*y^2 - 1` for `Ed448`) vs. twisted (`d*y^2 + 1` for `Ed25519`) Euler checks + small-order table rejection at `REGISTER` & `ASSIGN_STAGE`. |
| 38 | **R4** | **Mid-decode post-recovery `step_id` mismatch (`step + 1`) & `RESET_SESSION` `!has_started` bug** | `executor.cpp:1172` sends `step + 1` (`6`) instead of `1` after recovery prefill (`step_id = 0`), causing 100% mid-decode deadlock; `RESET_SESSION` before Turn 0 broke `!has_started && turn_id == 0`. | Track independent per-session `uint32_t session_step_id` (`0` on prefill, `1, 2, ...` on decode); send `min_next_turn_id` in `RESET_SESSION`, advance worker `min_accepted_turn_` + clear `last_sent_msgs_`, and allow `(!has_started && turn_id >= min_accepted_turn_ && step_id == 0)`. |
| 39 | **R4** | **`RECOVER_SESSION` `min_nodes` failure, `PROBE_STEP` silence loophole, & hard VRAM rejection** | `run_attack_sweep.py:1130` sets `--min-nodes 4` (failing 100% of 4-node recoveries after 1 eviction); silent `PROBE_STEP` avoided eviction; hard `stage_est_bytes <= budget` broke OpenGP streamed-GPU mode. | Set `recovery_min_nodes = max(1, initial_min_nodes - len(quarantined_in_group))`; `HARD_QUARANTINE` any worker failing `PROBE_STEP` (gated by `QUERY_ACTIVE_STEP`, binding `_rpc` futures to `node_id` for immediate disconnect cancellation); prefer `0`-overflow separating permutations with minimum-overflow fallback. |
| 40 | **R4** | **`> 2 MiB` prefill recovery exhaustion with `0` quarantine** | `W2*` bounces `> cap` prefill drops across edges, exhausting `max_session_recoveries = 3` without any edge hitting `2`. | Bump `MAX_WS_WITNESS_BYTES = 4 MiB` (`control_client.cpp:296` read timeout `20,000 ms`) + persist `large_frame_edges` on `recovery_group`, triggering pigeonhole `SOFT_QUARANTINE` once any worker has `>= 2` distinct neighbors (**including `Head`**) across `broken_edges ∪ large_frame_edges`. |
| 41 | **R4** | **`libp2p` `bridge.go` pre-auth `512 MiB` OOM, untracked inbound streams, & `fmt.Printf` stdout** | `bridge.go:34,96-121` accepts arbitrary PeerIDs up to `512 MiB` with no read deadline, doesn't track inbound streams for `s.Reset()`, and logs to `stdout`; `CMakeLists.txt:111-114` auto-enables `OPENGP_HAS_LIBP2P=1`. | Phase 1 updates `libp2p_communicator.cpp` signature for `RecvStatus` compilation; Phase 3 hardens `bridge.go` with `(expected_prev_peer_id, session_max_frame_bytes, read_deadline_ms)`, inbound+outbound `s.Reset()` under per-session `sessCtx`, and `fmt.Fprintf(os.Stderr, ...)`. |
| 42 | **R4** | **Undefined `M_report` `canonical_body_bytes` & `UNLOAD_STAGE` EOF `OMISSION_REPORT` storm** | Hashing JSON across `mini_json.cpp` and Python `json.dumps` breaks canonical parity; parallel `UNLOAD_STAGE` socket closes trigger EOF `OMISSION_REPORT` floods. | Define fixed binary `canonical_body_bytes` sent as `"body_b64"` (never hash JSON); set `session.aborted = True` **before** dispatching `UNLOAD_STAGE`/`SESSION_ABORTED` and ignore `OMISSION_REPORT` (and skip re-abort) on aborted sessions. |
| 43 | **R4** | **`run_attack_sweep.py` merged `stderr`, `15 s` hang timeout, & `.venv` missing `cryptography`** | `run_attack_sweep.py:1144` sets `stderr=subprocess.STDOUT`, `L941-948` kills Q4 omission trials at `15 s`, `L730` assumes single session, and `coordinator/.venv` lacks `cryptography`. | Add `cryptography>=41.0` to `coordinator/requirements.txt` & install in `.venv` (Phase 1); split `head_stdout.log`/`head_stderr.log`, disable `hang_timeout_sec` in strict mode, and support multi-session logs in `run_attack_sweep.py` (Phase 3). |
| 44 | **R4** | **Ephemeral `pending_handshakes_`, SSE `HTTP 503` after `200 OK`, & uniform `15 s` decode watchdog** | Local `pending_handshakes_` dies every `200 ms` poll; `run_head_server` sends `HTTP 200` in `begin_sse()` before prefill; uniform `15 s` watchdog allows `14.5 s` decode stalls (`360×` slowdown). | Keep `pending_handshakes_` as a persistent member on `Ipv4TcpCommunicator` (`2,500 ms` deadline); emit SSE error + `[DONE]` if `conn.has_responded()` else HTTP `503` (and check `session_aborted_` at top of `handle_request`); split `--prefill-watchdog-ms 15000` and `--decode-watchdog-ms 5000`. |

---

## 3. Cryptographic Primitives, Algorithm Agility, & Shared OpenSSL Parity

### 3.1 Algorithms & Local OpenSSL `3.0.13` Benchmarks
Both C++ (`pipeline_auth.cpp` linked against OpenSSL `libcrypto`) and Python (`coordinator/ogpa_crypto.py` via `cryptography`, backed by OpenSSL) execute the **exact same OpenSSL C implementation** for signing and verification, paired with identical ~15-line modular-field `validate_public_key()` checks at registration and stage assignment.

| `sig_alg` ID | Algorithm | Standard / NIST Dec 2026 Status | `pk_len` | `sig_len` | Local Sign / Verify (`OpenSSL 3.0.13`) | 4-Node Ring Cost / Token (5s + 7v) | Role in OGPA v2 |
|---:|---|---|---:|---:|---:|---:|---|
| **`1` (Default)** | **`Ed448`** | RFC 8032 / FIPS 186-5 — **Acceptable** (≥384-bit; deprecated Dec 31, 2028) | `57 B` | `114 B` | `294 µs` / `298 µs` | **`3.56 ms`** | **Default strict profile** (deterministic, zero malleability/nonce bugs, 4× faster than P-384 locally) |
| **`2`** | **`ECDSA-P384`** (`SHA-384`, raw `r \|\| s` low-`s`) | FIPS 186-5 / CNSA — **Acceptable** (≥384-bit; deprecated Dec 31, 2028) | `49 B` (SEC1 compressed) | `96 B` | `1,347 µs` / `1,087 µs` | **`14.34 ms`** | Optional FIPS/CNSA profile (`--sig-alg ecdsa-p384`) |
| **`3`** | **`Ed25519`** | RFC 8032 — **Deprecated** (disallowed Dec 31, 2027) | `32 B` | `64 B` | `64 µs` / `160 µs` | **`1.44 ms`** | Legacy / Q3 overhead ablation profile only (`--sig-alg ed25519`) |
| **`4`** | **`ML-DSA-44`** | FIPS 204 — **PQC Target** (no deprecation cliff) | `1,312 B` | `2,420 B` | Requires OpenSSL 3.5+ / `liboqs` | ~`1–3 ms` | Reserved PQC migration slot (wire-ready via `sig_alg` + `sig_len`) |

- **Hash Function:** **FIPS 180-4 `SHA-384` (`48 B` digest)** via `EVP_sha384()` (C++) and `hashlib.sha384` (Python). Measured at **`534 MB/s`** on this host (1.5× faster than `SHA-256` on 64-bit x86-64, 192-bit collision resistance matching ≥384-bit curves, approved long-term under NIST guidelines).
- **CSPRNG:** OpenSSL `RAND_bytes()` (C++) / `os.urandom()` (Python). Never `std::mt19937`.

### 3.2 Mandatory `validate_public_key()` & Signature Verification Rules (C++ ↔ Python Identical)
Because `OpenSSL 3.0.13`'s `EVP_PKEY_public_check` returns `1` on off-curve and small-order EdDSA keys and `ED448_verify` / `ED25519_verify` accept `S = 0` forgeries on small-order keys (Flaw #37), **both C++ (`BN_*`) and Python (`int`/`pow`) MUST enforce `validate_public_key()` at `REGISTER` and `ASSIGN_STAGE`**:

1. **`Ed448` (`sig_alg = 1`, untwisted Edwards $x^2 + y^2 = 1 + d_{448} x^2 y^2$, $p_{448} = 2^{448} - 2^{224} - 1$, $d_{448} = -39081 \bmod p_{448}$):**
   - Exact length `57 B`, unused high bits clear `(pk[56] & 0x7F) == 0`, `sign = pk[56] >> 7`.
   - `y = uint448_le(pk[0..55]) < p_448`.
   - Reject the 4 canonical small-order encodings (Section 8.2) and `(y == 1 || y == p_448 - 1) && sign == 1`.
   - Curve membership via Euler's criterion (note **`- 1`** denominator for untwisted $a = +1$):
     $$u = (y^2 - 1) \cdot (d_{448} y^2 - 1)^{-1} \bmod p_{448}, \qquad u \equiv 0 \;\lor\; u^{(p_{448} - 1)/2} \equiv 1 \pmod{p_{448}}.$$
2. **`ECDSA-P384` (`sig_alg = 2`):**
   - Exact length `49 B` SEC1 compressed (`pk[0] ∈ {0x02, 0x03}`), valid point on `secp384r1` (`EVP_PKEY_public_check` / `EllipticCurvePublicKey.from_encoded_point`).
3. **`Ed25519` (`sig_alg = 3`, twisted Edwards $-x^2 + y^2 = 1 + d_{25519} x^2 y^2$, $p_{25519} = 2^{255} - 19$, $d_{25519} = -121665 \cdot 121666^{-1} \bmod p_{25519}$):**
   - Exact length `32 B`, `sign = pk[31] >> 7`, `y = uint255_le(pk) < p_25519`.
   - Reject the 8 canonical RFC 8032 small-order encodings (Section 8.2) and `(y == 1 || y == p_25519 - 1) && sign == 1`.
   - Curve membership via Euler's criterion (note **`+ 1`** denominator for twisted $a = -1$):
     $$u = (y^2 - 1) \cdot (d_{25519} y^2 + 1)^{-1} \bmod p_{25519}, \qquad u \equiv 0 \;\lor\; u^{(p_{25519} - 1)/2} \equiv 1 \pmod{p_{25519}}.$$
4. **Signature Verification:**
   - Both C++ and Python call OpenSSL `EVP_DigestVerify` / `cryptography` over the exact 48-byte `SHA-384` transcript (`M_step`, `M_hop`, `M_hello`, or `M_report`):
     - `Ed448` / `Ed25519`: single-shot `EVP_DigestVerify(ctx, sig, sig_len, M, 48)` (`md = nullptr`), matching `pk.verify(sig, M)`.
     - `ECDSA-P384`: decode raw 96 B big-endian `r (48 B) || s (48 B)`, enforce **`1 <= r < n_384` and `1 <= s <= n_384 // 2` (strict low-`s` non-malleability)**, convert to ASN.1 DER, and verify with `EVP_sha384()` (`ec.ECDSA(hashes.SHA384())`). On signing, normalize `if (s > n_384 / 2) s = n_384 - s` before serializing raw 96 B `r || s`.
5. **Key Lifecycle & Least-Privilege Directory:**
   - At startup (`init_and_register`), each node generates its keypair via OpenSSL `RAND_bytes` and registers `"sig_alg"` + `"pubkey"` in `REGISTER`.
   - In `ASSIGN_STAGE`, Coordinator distributes the full ordered `stages` roster (`node_id`, `pubkey`, `layer_start`, `layer_end`, `is_head`, `is_tail`) and a **least-privilege `peer_directory`** containing **only** endpoints for `prev_node_id`, `next_node_id`, and (if `is_tail`) `head_node_id`.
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
| `16` | 4 | `uint32_le` | `step_id` | `0` = prefill, `>= 1` = decode step within current session |
| `20` | 4 | `uint32_le` | `n_tokens` | Token count carried in this packet |
| `24` | 4 | `uint32_le` | `d_model` | Hidden dimension |
| `28` | 4 | `uint32_le` | `next_layer` | Layer boundary index (`sender.layer_end`) |
| `32` | 4 | `uint32_le` | `n_pos` | Number of `int32_le` entries in `pos_ids` (`<= session_max_n_pos`) |
| `36` | 4 | `uint32_le` | `payload_bytes` | Byte length of `payload` (`<= session_max_payload_bytes`, checked **before** allocating) |
| `40` | 4 | `uint32_le` | `turn_id` | Strictly monotonic request counter within session (`0, 1, 2, ...`; fenced by `min_accepted_turn_` on `RESET_SESSION`) |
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

**Transport Unification, Bounded Interruptible I/O, Pre-Allocation Caps, & `abort_active_io()`:**
- Both `Ipv4TcpCommunicator` and `Libp2pCommunicator` route through shared `OGPA v1/v2` serializers and report `enum class RecvStatus { OK, TIMEOUT, MALFORMED_FRAME, TRANSPORT_ERROR }`. *(Note: `CMakeLists.txt` auto-enables `OPENGP_HAS_LIBP2P=1` when Go is installed, so Phase 1 updates `libp2p_communicator.cpp`'s `RecvStatus` / serializer signature while leaving `bridge.go` changes for Phase 3.)*
- **Tiered pre-allocation frame bound (Flaw #24 + §6.1 `V5`/`V6` reachability):** Before `out_msg.pos_ids.resize(n_pos)` or `out_msg.payload.resize(payload_bytes)`, `recv_packet` enforces physical anti-OOM caps that remain strictly above legitimate session bounds so signed `ctx_overflow` (`V6`) and bad-shape Tail (`V5`) packets can still be read, verified against `sig_sender`, and emitted as Path 1 `COMMISSION_FRAUD_PROOF`s rather than silently demoted to `MALFORMED_FRAME`:
  - **Workers (intermediate & Tail):** `n_pos <= min(65536, max(4096, 4 * requested_ctx_size))` and `payload_bytes <= min(max_message_bytes, max(16 MiB, 2 * uint64_t(requested_ctx_size) * d_model * sizeof(float)))`.
  - **Head (receiving `ACT_FINAL_HIDDEN` from Tail):** `n_pos <= 1024` and `payload_bytes <= max(256 KiB, 4 * d_model * sizeof(final_dtype))`.
  - Headers exceeding these physical caps are immediately dropped as `MALFORMED_FRAME` prior to allocation.
- **Interruptible `recv_all` & single cumulative per-frame deadline (Flaw #24):** `Ipv4TcpCommunicator::recv_all` polls `POLLIN` in `200 ms` slices checking `io_aborted_ || recv_interrupted_` (set whenever `witness_inbox_` / `head_witness_inbox_` or `session_aborted_` triggers). Once the initial 40-byte preamble arrives, `recv_packet` sets **one single cumulative `frame_deadline`** (`min(decode_watchdog_ms / 2, 2500 ms)` for frames `<= 256 KB`, `min(prefill_watchdog_ms / 2, 7500 ms)` for larger frames) shared across all remaining reads (`rem_preamble`, `sig_head`, `sig_sender`, `pos_ids`, `payload`) — preventing stacked per-field slowloris stalls and `120 s` blind blocking.
- **Step/size-aware `send_timeout_ms` & interruptible `send_all` (Flaws #15 & #35):**
  - `Ipv4TcpCommunicator::send_all` (and `get_or_connect_outbound` / `OGPH v2` client handshake) polls in `200 ms` slices checking `io_aborted_ || send_interrupted_` (set whenever `witness_inbox_` delivers a newer step) with a bounded deadline: **`2,000 ms`** for `<= 256 KB` decode frames, scaled up to **`min(prefill_watchdog_ms / 2, 7500 ms)`** for large prefills.
  - `Ipv4TcpCommunicator::abort_active_io()` sets `io_aborted_ = true` and calls `::shutdown(fd, SHUT_RDWR)` on active sockets before `data_thread_.join()`.
- **Phase 3 `bridge.go` hardening (Flaws #33 & #41):** Pass `(expected_prev_peer_id, session_max_frame_bytes, read_deadline_ms)` into `bridge.go`; reject streams from unexpected PeerIDs; apply per-frame read & bounded write deadlines; track both inbound and outbound streams under a per-session `sessCtx` so `opengp_libp2p_abort_session(handle)` calls **`s.Reset()`** on all active streams and cancels `sessCtx` (preserving host `inst.ctx`); route all `bridge.go` logs to `os.Stderr`.

### 4.2 Non-Blocking Authenticated `OGPH v2` TCP Handshake (`ipv4_tcp` + `--security strict`, Phase 2)
1. **Single-inbound-peer accept gating (Flaw #30):** Once `inbound_fds_[expected_inbound_peer_id]` is authenticated and alive, `accept_until_peer` stops polling `listen_fd_`.
2. **Persistent pending pool (Flaw #44):** `Ipv4TcpCommunicator` holds `pending_handshakes_` as a **persistent class member** across `200 ms` `recv_packet` poll calls (max `8` sockets total, max `2` per remote IPv4 address, **`2,500 ms`** per-socket handshake deadline). If the pool or per-IP quota is full, new connections are **immediately closed** (never evicting an existing in-progress handshake).
3. On `::accept()`, listener queues 36 bytes: `le32(0x4350474F)` (`"OGPC"`) `|| N_srv[32]` (fresh OpenSSL `RAND_bytes` nonce).
4. Connector reads `"OGPC" || N_srv` (interruptibly via `io_aborted_ || send_interrupted_` within `send_timeout_ms`), signs:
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

### 4.3 Canonical `SHA-384` Transcripts & Binary `M_report` Body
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

// Fixed binary canonical_body_bytes (carried verbatim as base64 in JSON "body_b64" — never hash JSON!):
// 1. report_kind == "COMMISSION_FRAUD_PROOF":
canonical_body_bytes =
    raw_ogpa_v2_header                    // exact 104 + 2*sig_len bytes from wire
    || actual_pos_hash                    // 48 B
    || payload_hash                       // 48 B
    || le16(len(sender_id))   || sender_id
    || le16(len(receiver_id)) || receiver_id

// 2. report_kind == "OMISSION_REPORT":
canonical_body_bytes =
    le32(turn_id) || le32(expected_step)
    || le16(len(prev_node_id)) || prev_node_id
    || le16(len(reason))       || reason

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
- **Pre-Flight Context Guard (Flaw #32):** Both `run_head_prompt` and `run_head_server` reject `p_out.n_tokens >= effective_ctx` before dispatching prefill.
- **Per-Session `session_step_id` & Monotonic `turn_id` (Flaws #29 & #38):**
  - Track an independent `uint32_t session_step_id`: `0` on each session's prefill (including post-recovery prefill), then `1, 2, ...` on subsequent decode steps of that session — **never** reusing total `generated_tokens` / loop `step + 1`.
  - `turn_id = 0` **only** on a fresh `session_id` (`ASSIGN_STAGE`). Only increment `turn_id` when actually dispatching a new prefill or `RESET_SESSION` (carrying `"min_next_turn_id": turn_id` so workers advance their turn floor).
- **Dynamic Session Hash & Split Watchdogs (Flaws #31 & #44):**
  - Compute `hash_session_id(stage_.session_id)` dynamically per step (never capture `const sess_hash`).
  - Active watchdog per step: `active_watchdog_ms(step_id) = (step_id == 0) ? prefill_watchdog_ms : decode_watchdog_ms` (defaults: `15,000 ms` prefill, `5,000 ms` decode).
- **Dispatch Step (Flaw #35):**
  1. Sign `M_step` (`sig_head`), record `active_step_ = {active: true, turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head, started_at}` under `step_state_mu_`.
  2. Sign `M_hop` (`sig_sender`), store in 2-slot `last_sent_msgs_[2]` (retaining raw frame bytes only if `raw_len <= MAX_WS_WITNESS_BYTES = 4 MiB`), and transmit to `stage_.next_node_id`.
  3. **If `comm_->send_packet(stage_.next_node_id, ...)` fails or times out:** do **NOT** return `false` immediately — enter the `STEP_STALLED` stall-handling path below so Coordinator challenges `(Head, W1)` and recovers cleanly!
- **Sliced Non-Blocking Wait for Tail (`200 ms` poll slices):**
  - Loop in `200 ms` increments until `active_watchdog_ms(step_id)`:
    1. If `session_aborted_.load()` or `stop_requested_.load()` → exit `run_distributed_step` within `<= 200 ms`.
    2. Check `head_witness_inbox_` (under `step_state_mu_`) before calling `comm_->recv_packet(stage_.prev_node_id, final_msg, 200, &recv_status)`.
    3. On `RecvStatus::OK` (or witness frame):
       - Verify `Verify(sig_alg, pk_tail, M_hop, final_msg.sig_sender)` → if false, trigger Path 2 `STEP_STALLED`.
       - Evaluate stateless predicates **`V1`–`V7`** → if **non-empty**, emit `COMMISSION_FRAUD_PROOF` naming Tail (Path 1) and wait for `session_aborted_`.
       - Check `(final_msg.turn_id, final_msg.step_id)` against `active_step_`:
         - If `< (active_step_.turn_id, active_step_.step_id)`: silently ignore (`IGNORED_STALE`, never emit `COMMISSION_FRAUD_PROOF` when `V1`–`V7` passes) and keep polling.
         - Verify exact match to `active_step_`'s `(turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head)` → clear `active_step_.active = false` and advance to token sampling.
    4. **Multi-Hop Stall Handling (Flaw #27):** On `send_packet` failure, `MALFORMED_FRAME`, `TRANSPORT_ERROR`, or `active_watchdog_ms(step_id)` expiry, send `STEP_STALLED(round)` to Coordinator and keep polling in `200 ms` slices up to `witness_exec_deadline_ms(step_id) + challenge_deadline_ms` for `head_witness_inbox_`, valid P2P `ACT_FINAL_HIDDEN`, or `session_aborted_`. If Coordinator sends `STEP_WITNESS_ADVANCED` yet the step stalls again downstream, Head may send up to `num_stages` `STEP_STALLED` rounds for that step.
- **Race-Free `hb_thread` Isolation Rule:**
  - `hb_thread` handles **only** `QUERY_ACTIVE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP` (pushing into `head_witness_inbox_` + `comm_->interrupt_recv()`), `NODE_QUARANTINED`, `STEP_WITNESS_ADVANCED`, and `SESSION_ABORTED` (setting `session_aborted_ = true` + `comm_->interrupt_recv()`).
  - `hb_thread` **NEVER** calls `handle_unload_stage`, `handle_prepare_transport`, or `handle_assign_stage`, and **NEVER** mutates `comm_`, `stage_`, `reasoning_`, or `responding_`.

### 5.2 Worker State Machine (Intermediate Workers & Tail)
Each worker maintains under `step_state_mu_`:
- `bool has_started = false; uint32_t last_turn = 0; uint32_t next_step = 0; uint32_t min_accepted_turn_ = 0;`
- `enum class WorkerStepPhase { WAITING_FOR_PREV, COMPUTING, RECEIVED_AND_SENT } phase_ = WAITING_FOR_PREV;` + `uint32_t phase_turn_ = 0, phase_step_ = 0;`
- **2-slot ring buffer `CachedSentStep last_sent_msgs_[2]` (Flaw #36):** each slot stores `(turn_id, step_id, header, hashes, sigs)` plus raw frame bytes **only if `raw_len <= MAX_WS_WITNESS_BYTES = 4 MiB`**.
- `std::optional<WireActivationMsg> witness_inbox_;` (populating `witness_inbox_` sets `comm_->interrupt_recv()` AND `comm_->interrupt_send()` so blocked P2P I/O yields immediately — Flaws #24 & #35).
- `std::optional<std::pair<uint32_t, uint32_t>> last_omission_reported_step_;`
- On `RESET_SESSION(min_next_turn_id)`: under `engine_mu_` then `step_state_mu_`, call `reasoning_.reset_kv_cache()`, set `min_accepted_turn_ = max(min_accepted_turn_, min_next_turn_id)`, clear `last_sent_msgs_` and `witness_inbox_`.

**Exact Pre-Execution Verification Order (strictly BEFORE any KV mutation or `forward_packet`):**
1. **Receive:** Pop `witness_inbox_` if present (`via_witness = true`), else `comm_->recv_packet(stage_.prev_node_id, in_msg, 200, &recv_status)`.
   - `TIMEOUT`: `continue;`
   - `MALFORMED_FRAME` or `TRANSPORT_ERROR`: emit `OMISSION_REPORT` **at most once** for `(last_turn, next_step)`, sleep `100 ms` interruptibly, `continue;`.
2. **Fast Session & Algorithm Filter:** If `in_msg.session_id_hash != hash_session_id(stage_.session_id)` or `in_msg.sig_alg != session_.sig_alg` or `in_msg.sig_len != session_.sig_len` → deduplicated `OMISSION_REPORT` + `100 ms` backoff, `continue;`.
3. **Sender Signature Verification:** Compute `actual_pos_hash`, `payload_hash`, `M_hop`, and verify `Verify(sig_alg, pk_prev, M_hop, in_msg.sig_sender)`.
   - If **FALSE** → deduplicated `OMISSION_REPORT("invalid_sig_sender")` + `100 ms` backoff (Path 2), `continue;`.
4. **Stateless Commission Predicates (`V1`–`V7`):** Evaluate Section 6.1 predicates.
   - If **non-empty** → emit compact signed `COMMISSION_FRAUD_PROOF` (Path 1), do **NOT** touch KV cache or call `forward_packet`, `continue;`.
5. **Witness Idempotency Check (2-Slot Cache):** If `via_witness` and either slot of `last_sent_msgs_[2]` matches `(in_msg.turn_id, in_msg.step_id)` → reply `DELIVER_WITNESS_RESULT(ok=true, already_completed=true, cached_header, cached_sig)` without re-executing `forward_packet`, `continue;`.
6. **Stale / Duplicate Replay Check (Flaw #36):** If `has_started && (turn_id < last_turn || (turn_id == last_turn && step_id < next_step))`:
   - If `via_witness`: reply `DELIVER_WITNESS_RESULT(ok=true, already_completed=true)` (never silently drop a witness RPC!) and `continue;`.
   - Else (P2P): silently drop (`IGNORED_STALE`, zero KV mutation, zero fault report) and `continue;`.
7. **Lexicographical Transition, `RESET_SESSION` Fence, & Local KV Bounds (Flaw #38):**
   - Must satisfy `turn_id >= min_accepted_turn_` **AND** one of:
     - `(!has_started && step_id == 0)`
     - `(has_started && turn_id == last_turn && step_id == next_step)`
     - `(has_started && turn_id > last_turn && step_id == 0)`
   - `pos_ids[0] >= 0`, contiguous `pos_ids[i] == pos_ids[0] + i`.
   - `step_id == 0`: `pos_ids[0] <= n_past_before`; `step_id >= 1`: `pos_ids[0] == n_past_before`.
   - `uint64_t(pos_ids[0]) + uint64_t(n_tokens) <= reasoning_.get_ctx_size()`.
8. **Execute, Witness-Reply, & Forward (Flaw #35):**
   - Set `(phase_ = COMPUTING, phase_turn_ = turn_id, phase_step_ = step_id)` under `step_state_mu_`.
   - Under `engine_mu_`: apply KV reset/truncation (`step_id == 0` only), run `reasoning_.forward_packet()`, save Hybrid SSM checkpoint on `step_id == 0`.
   - Construct outgoing `WireActivationMsg` (echoing `turn_id, cert_n_tokens, cert_pos_ids_hash, sig_head` verbatim), sign `M_hop` (`sig_sender`), and update `(has_started=true, last_turn=turn_id, next_step=step_id+1, phase_=RECEIVED_AND_SENT, last_sent_msgs_[slot]=...)` under `step_state_mu_`.
   - **If `via_witness`: send `DELIVER_WITNESS_RESULT(ok=true, already_completed=false, out_header, sig_sender)` BEFORE calling `comm_->send_packet(...)`** (eliminating downstream send-stall framing!).
   - Transmit over P2P via `comm_->send_packet(...)` with bounded `send_timeout_ms`.

---

## 6. Blame Attribution, Anti-Framing, Control-Plane Auth, & Recovery

### 6.0 Hardened Coordinator Control-Plane Authorization (Flaws #25, #34, & #39)
Every WebSocket handler in `coordinator/coordinator.py` enforces strict socket-bound identity:
1. **`REGISTER`:** Reject if the client requests a `node_id` that already exists in `self._nodes` (never overwrite an active node/pubkey) or if `pubkey` fails Section 3.2 `validate_public_key()`. Assign `ws_node_id` immutably to that connection.
2. **`HEARTBEAT` & `INFERENCE_REQUEST`:** Require `ws_node_id` is registered and ignore/reject mismatched payload `node_id` (always key by `ws_node_id`).
3. **Head-Only Session Controls (`RESET_SESSION`, `UNLOAD_STAGE`, `STEP_STALLED`, `RECOVER_SESSION`):** Verify `ws_node_id == session.head_id`; silently reject/log unauthorized worker attempts.
4. **Per-Node `_rpc` Disconnect Cancellation:** Bind every pending `_rpc` future to `node_id`; on WebSocket close, immediately fail all pending futures for that `node_id` instead of waiting up to `120 s`.
5. **Recovery Pool Snapshot & `min_nodes`:** At `INFERENCE_REQUEST`, snapshot `eligible_pool` and `initial_min_nodes` in `recovery_group`; `RECOVER_SESSION` selects only from `eligible_pool \ (hard_quarantined ∪ soft_quarantined)` with `recovery_min_nodes = max(1, initial_min_nodes - len(quarantined_in_group))`.
6. **`INSPECT_MODEL`:** Read `d_model = int(inspect_resp["d_model"])` (already returned by [executor.cpp](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/executor.cpp#L315)) and pass `d_model`, `n_layers`, and `sig_alg` into `ASSIGN_STAGE`.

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
1. Decode `canonical_body_bytes = base64_decode(msg["body_b64"])`; verify `ws_node_id == reporter_id` and `Verify(sig_alg, pk_reporter, M_report, sig_reporter)`. If false → `INVALID_PROOF`.
2. Parse `raw_ogpa_v2_header`, `actual_pos_hash`, `payload_hash`, `sender_id`, `receiver_id` from `canonical_body_bytes`; verify `Verify(sig_alg, pk_sender, M_hop, sig_sender)`. If false → `INVALID_PROOF`.
3. Evaluate `V1`–`V7`:
   - **Non-empty violations** → **`HARD_QUARANTINE(sender_id, reason="commission")`** (and abort session if `!session.aborted`).
   - **Empty violations:** If `reporter_id == head_id`, log warning and return `INVALID_PROOF`. Otherwise → **`HARD_QUARANTINE(reporter_id, reason="framing")`** (and abort session if `!session.aborted`).

### 6.2 Path 2 — Head-Gated Omission / Witness Challenge, `"COMPUTING"`, & Large-Frame Handling (Phase 2)
1. **Race-Safe Head Gating, Teardown Guard, & Deduplication (Flaw #42):**
   - Serialize fault adjudication per session. Set `session.aborted = True` **before** dispatching `UNLOAD_STAGE` / `SESSION_ABORTED`; immediately ignore any `OMISSION_REPORT` for an already-aborted session (prevents parallel socket-close EOF floods).
   - On worker `OMISSION_REPORT`, query Head via `QUERY_ACTIVE_STEP`; if `!active` or `(turn, step) != active`, silently ignore (per-socket token bucket `5 / 10 s`).
2. **Stalled Hop Localization (`PROBE_STEP`, Flaws #26 & #39):**
   - Probe all workers for `(turn_id, step_id)` with deadline `challenge_deadline_ms` (`5,000 ms`).
   - **Direct Control-Liveness Failure:** If any worker `v` fails to answer `PROBE_STEP` (timeout or WS disconnect), re-check `QUERY_ACTIVE_STEP`; if still active → **`HARD_QUARANTINE(v, reason="probe_timeout")`**.
   - Walk stages in pipeline order `s_0 (Head) -> s_1 -> ... -> s_m -> s_0`:
     - **Case A — Earliest worker `v` replies `"COMPUTING"` (while `prev(v)` reports `RECEIVED_AND_SENT` or is Head):** Grant `v` a single step-aware bounded execution grace window `witness_exec_deadline_ms(step_id) = max(active_watchdog_ms(step_id), challenge_deadline_ms)` by issuing `CHALLENGE_STEP` to `v` with that deadline. Re-check `QUERY_ACTIVE_STEP` before quarantining; if still active and `v` failed → **`HARD_QUARANTINE(v, reason="computing_stall_timeout")`**. If `v` succeeds, re-probe downstream hop `(v, next(v))`.
     - **Case B — Earliest directed hop `(u, v)` where `u` claims `RECEIVED_AND_SENT` (or `u == Head`) and `v` claims `WAITING_FOR_PREV`:** Proceed to Step 3.
3. **Sender Witness Challenge (`CHALLENGE_STEP` → `CHALLENGE_RESPONSE`):**
   - `u` must return its cached frame for `(turn_id, step_id)` within `challenge_deadline_ms` (`5,000 ms`): full frame base64 if `raw_len <= MAX_WS_WITNESS_BYTES (4 MiB)`, compact header+hashes+sigs if `raw_len > 4 MiB`.
   - Coordinator verifies `sig_sender` under `pk_u`, `V1`–`V7`, and exact match to Head's active `HeadStepCert`. Re-check `QUERY_ACTIVE_STEP` before quarantining; if still active and `u` failed → **`HARD_QUARANTINE(u, reason="omission_challenge_failed")`**.
4. **Receiver Witness Delivery (`<= 4 MiB`) OR Immediate Large-Frame Abort (`> 4 MiB`, Flaws #26–#28, #36, #40):**
   - **Pre-delivery liveness check:** Re-check `QUERY_ACTIVE_STEP` right before `DELIVER_WITNESS_STEP`. If Head already moved past `(turn_id, step_id)`, cancel adjudication with zero quarantine.
   - **If `raw_len <= 4 MiB`:** Deliver verified frame via `DELIVER_WITNESS_STEP` to `v` with step-aware execution deadline **`witness_exec_deadline_ms(step_id) = max(active_watchdog_ms(step_id), challenge_deadline_ms)`**.
     - If worker `v` times out or returns an invalid outgoing header/sig: re-check `QUERY_ACTIVE_STEP`; if still active → **`HARD_QUARANTINE(v, reason="witness_delivery_failed")`**.
     - If both `u` and `v` comply (`ok == true`): increment `edge_suspicion[(u, v)] += 1` (`edge_clean_streak[(u, v)] = 0`). If `edge_suspicion[(u, v)] < MAX_EDGE_CHALLENGES`, notify Head `STEP_WITNESS_ADVANCED` and allow downstream re-probe if `(v, next(v))` also stalls on the same step.
   - **If `raw_len > 4 MiB`:** Do *not* deadlock waiting for `v`. Record `(u, v)` in persistent `recovery_group.large_frame_edges`, increment `edge_suspicion[(u, v)] += 1` (`edge_clean_streak[(u, v)] = 0`), check Step 5 quarantine rules immediately, and if no quarantine yet fired, trigger `SESSION_ABORTED(reason="large_frame_edge_replan")` so the request recovers on an edge-separated ring.
5. **Sliding-Window Decay, Trusted-Head Boundary, & Pigeonhole Soft Quarantine (Flaw #40):**
   - Every clean step increments `edge_clean_streak[(u, v)]`; reaching `EDGE_DECAY_CLEAN_STEPS = 32` resets `edge_suspicion[(u, v)] = 0`.
   - Once `edge_suspicion[(u, v)] >= MAX_EDGE_CHALLENGES` (default `2`), promote `(u, v)` to `broken_edges`:
     - **Trusted-Head Boundary:** If `u == head_id` → **`HARD_QUARANTINE(v)`**; if `v == head_id` → **`HARD_QUARANTINE(u)`**.
   - **Pigeonhole Soft Quarantine (checked on every `broken_edges` OR `large_frame_edges` addition):** If any worker `c in {u, v}` (excluding `head_id`) now has **`>= 2` distinct neighbors (including `head_id`)** across `broken_edges ∪ large_frame_edges` → **`SOFT_QUARANTINE(c, reason="pigeonhole_soft")`**.
   - Otherwise, if `(u, v)` reached `broken_edges` or `large_frame_edges`, abort session for edge-separating re-plan (`SESSION_ABORTED` to Head, `UNLOAD_STAGE` to workers).

### 6.3 Race-Free Teardown, Minimum-Overflow Re-Planning, & Clean Recovery (Phase 3)
1. **Race-Free Teardown:** Coordinator sets `session.aborted = True`, sends `UNLOAD_STAGE` **only to non-Head workers** (`data_stop_ = true` → `comm_->abort_active_io()` → `data_thread_.join()` → `comm_->close_all()`), and sends `SESSION_ABORTED` to Head.
2. **Constrained Budget-Aware `plan_pipeline_stages` (`coordinator/layer_planner.py`, Flaw #39):**
   - Selects only from `eligible_pool \ (hard_quarantined ∪ soft_quarantined)` using `recovery_min_nodes = max(1, initial_min_nodes - len(quarantined_in_group))`.
   - Let `avoid_edges = broken_edges ∪ large_frame_edges`. Searches candidate worker permutations from descending `(gpu_tier, score)` order:
     - Pass 1 (undirected separation, zero overflow): avoids both directed and undirected adjacency of every pair in `avoid_edges` with `total_budget_overflow == 0`.
     - Pass 2 (undirected separation, minimum overflow): avoids undirected adjacency of `avoid_edges`, picking the permutation with minimum `sum(max(0, stage_est_bytes - budget))` (preserves OpenGP's streamed-layer GPU fallback!).
     - Pass 3 (directed separation fallback for $m = 2$): avoids directed `avoid_edges`, picking minimum overflow.
     - If no separating permutation exists at all, returns `PIPELINE_ERROR("no_feasible_separating_permutation")` cleanly.
3. **Head Recovery & State Preservation (Flaws #31, #34, #38, #43, #44):**
   - **`run_head_prompt` (Full Mid-Decode Seamless Continuation, capped at `max_session_recoveries = 3`):**
     - Copy full **`Sampler`** (`config_` + `rng_`), `Detokenizer` state (`pending_bytes_`, `first_token_`), and accumulated `CommTrafficStats` before re-running `handle_prepare_transport` / `handle_assign_stage`.
     - Route recovery `[Executor]` diagnostics and [reasoner_engine.cpp:495](file:///home/suriya/Projects/OpenGP_DIS/src/reasoner/reasoner_engine.cpp#L495) KV-halving warning to **`stderr`** (and split `head_stdout.log` / `head_stderr.log` in `scripts/run_attack_sweep.py`).
     - Exit `run_distributed_step` within `<= 200 ms`, join `hb_thread`, close old `comm_`, send `RECOVER_SESSION(recovery_group_id)` on main thread, restore `Sampler` + `Detokenizer` state, restart `hb_thread`.
     - Reset `session_step_id = 0` and `turn_id = 0` for the new session. For `committed_tokens = prompt_tokens || emitted_gen_tokens[0..s-1]`: verify `committed_tokens.size() < new_effective_ctx`, run one prefill (`turn_id = 0, session_step_id = 0`) over `pos_ids = [0 .. n_prompt + s - 1]` (saving Hybrid SSM checkpoint), set `session_step_id = 1`, and resume decoding directly at token $s + 1$.
   - **`run_head_server` (Between-Request Recovery):** Check `session_aborted_` at the top of `handle_request` before starting a new turn. On `SESSION_ABORTED` mid-HTTP-request: if `conn.has_responded()` (SSE already sent `HTTP 200 OK`), emit an SSE error chunk + `[DONE]`; else send `HTTP 503` (`"Pipeline recovering; retry request"`). Join `hb_thread`, execute `RECOVER_SESSION` on the main loop, restart `hb_thread`, reset `cached_tokens`, and serve the next request on the healthy ring.

---

## 7. Control-Plane JSON Schemas & Concurrency Contract

### 7.1 Extended Existing Control Messages
- **`REGISTER` (Node → Coordinator):** adds `"sig_alg": "ed448"|"ecdsa-p384"|"ed25519"` and `"pubkey": "<lowercase hex>"`.
- **`INFERENCE_REQUEST` / `RECOVER_SESSION` (Head → Coordinator):** optional `"recovery_group_id": "<str>"`.
- **`RESET_SESSION` (Head → Coordinator → Workers):** adds `"min_next_turn_id": int`.
- **`PREPARE_TRANSPORT` (`session_config`):** adds `"security": { "mode": "none"|"strict", "sig_alg": "ed448", "prefill_watchdog_ms": 15000, "decode_watchdog_ms": 5000, "challenge_deadline_ms": 5000, "max_ws_witness_bytes": 4194304, "max_edge_challenges": 2, "edge_decay_clean_steps": 32, "max_session_recoveries": 3 }`.
- **`ASSIGN_STAGE` (Coordinator → Node):** adds `"d_model": int`, `"n_layers": int`, `"sig_alg": str`, `"stages": [{"node_id", "pubkey", "layer_start", "layer_end", "is_head", "is_tail"}, ...]`, and least-privilege `"peer_directory"` (adjacent peers only).

### 7.2 New OGPA v2 Control Messages
| Message | Phase | Direction | Key Fields |
|---|:---:|---|---|
| `FAULT_REPORT` | P2 | Node → Coordinator | `session_id`, `reporter_id`, `report_kind` (`"COMMISSION_FRAUD_PROOF"` \| `"OMISSION_REPORT"`), `body_b64` (exact binary `canonical_body_bytes`), `sig_reporter` |
| `QUERY_ACTIVE_STEP` / `_ACK` | P2 | Coordinator ↔ Head | `session_id` → `active`, `turn_id`, `step_id`, `cert_n_tokens`, `cert_pos_ids_hash`, `sig_head`, `elapsed_ms` |
| `STEP_STALLED` | P2 | Head → Coordinator | `session_id`, `turn_id`, `step_id`, `round`, `cert_n_tokens`, `cert_pos_ids_hash`, `sig_head`, `reason` |
| `PROBE_STEP` / `_ACK` | P2 | Coordinator ↔ Worker | `session_id`, `turn_id`, `step_id` → `status` (`"WAITING_FOR_PREV"` \| `"COMPUTING"` \| `"RECEIVED_AND_SENT"`), optional `out_header` + `sig_sender` |
| `CHALLENGE_STEP` / `CHALLENGE_RESPONSE` | P2 | Coordinator ↔ Node | `session_id`, `turn_id`, `step_id`, `deadline_ms` → `ok`, `mode` (`"full_frame"` \| `"header_only"`), `frame_b64` (`<= 4 MiB`) or compact header+hashes+sigs |
| `DELIVER_WITNESS_STEP` / `DELIVER_WITNESS_RESULT` | P2 | Coordinator ↔ Node | `session_id`, `turn_id`, `step_id`, `frame_b64`, `deadline_ms` → `ok`, `already_completed`, `out_header`, `sig_sender` |
| `STEP_WITNESS_ADVANCED` | P2 | Coordinator → Head | `session_id`, `turn_id`, `step_id`, `edge_u`, `edge_v` |
| `SESSION_ABORTED` | P3 | Coordinator → Head | `session_id`, `recovery_group_id`, `reason`, `quarantined_node`, `quarantine_tier` (`"hard"` \| `"soft"` \| `"none_edge_replan"`) |
| `NODE_QUARANTINED` | P2 | Coordinator → Broadcast | `session_id`, `node_id`, `tier` (`"hard"` \| `"soft"`), `reason`, `violations` |

### 7.3 C++ Locking & Shutdown Ordering Contract
1. **`WsControlClient` ([control_client.cpp](file:///home/suriya/Projects/OpenGP_DIS/src/distributed/control_client.cpp)):** make `fd_` `std::atomic<int>`, serialize `send_text` with `send_mu_`, bump payload read timeout at `L296` from `10000` to **`20000` ms** (for `4 MiB` base64 witness frames on `< 5 Mbps` WAN links), and on send failure call `::shutdown(fd, SHUT_RDWR)` instead of `::close()` under `recv_text`.
2. **Mutex hierarchy:** never acquire `engine_mu_` while holding `step_state_mu_`. Control handlers (`PROBE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP`, `QUERY_ACTIVE_STEP`, `SESSION_ABORTED`) touch **only** `step_state_mu_` and atomics (`session_aborted_`).
3. **Worker shutdown sequence:** `data_stop_ = true` → `if (comm_) comm_->abort_active_io()` (TCP `::shutdown` / Phase 3 `bridge.go` `s.Reset()` + `sessCtx` cancel) → `data_thread_.join()` → `comm_->close_all()`.
4. **Head recovery sequence:** `hb_thread` sets `session_aborted_ = true` + `comm_->interrupt_recv()` + `comm_->interrupt_send()` → main thread exits `200 ms` loop → `hb_stop = true; hb_thread.join()` → `comm_->close_all()` → save `Sampler`/`Detokenizer`/stats → main thread runs `RECOVER_SESSION` → restore state, reset `session_step_id = 0`, & restart `hb_thread`.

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
1. **4 Edwards448 Small-Order Public Keys (cofactor = 4; MUST fail `validate_public_key()`):**
   - `(0, 1)`: `010000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000`
   - `(0, -1)`: `fefffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffffffffffffffffffffffffffffffffffffffffffffffffff00`
   - `(1, 0)`: `000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080`
   - `(-1, 0)`: `000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000`
2. **Off-Curve & Non-Canonical `Ed448` Public Keys (MUST fail `validate_public_key()`):**
   - Off-curve `y = 2`: `020000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000`
   - Non-canonical `y = p_448`: `fffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffffffffffffffffffffffffffffffffffffffffffffffffff00`
3. **Non-Canonical `Ed448` Scalar `S = L_448` (with `pk_head`, `M_step` above):**
   - `a1b242f3e962d89c3959431a77670b05c515bf47128f8e7b00581e6503df91c925c1e33dbcdd75ee5cfd04666bbef85880f13a4c90f50f3c80f34458ab92c27823558fc58d72c26c219036d6ae49db4ec4e923ca7cffffffffffffffffffffffffffffffffffffffffffffffffffffff3f00`
4. **8 Ed25519 Small-Order & Off-Curve Public Keys (for `--sig-alg ed25519` ablation; MUST fail `validate_public_key()`):**
   - Small-order: `00..00`, `00..0080`, `0100..00`, `26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05`, `26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85`, `c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a`, `c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa`, `ecffff..ff7f`.
   - Off-curve `y = 2`: `0200000000000000000000000000000000000000000000000000000000000000`.
5. **`ECDSA-P384` High-`s` Malleability Rejection:**
   - Any raw 96 B signature with `s > 0x7fffffffffffffffffffffffffffffffffffffffffffffffe3b1a6c0fa1b96efac0d06d9245853bd76760cb5666294b9` (`n_384 // 2`) MUST be rejected even if mathematically valid under ASN.1 DER.

---

## 9. Phased Implementation Blueprint (Detection → Identification → Recovery)

Build and verify each phase independently before moving to the next:

### Phase 1 — Detection & Pre-Execution Prevention (Milestone M4)
- **Goal:** Lock the final wire format once (`sig_alg` + `HeadStepCert` + `sig_sender` included from day 1 so wire framing and Q3 benchmarks never churn), harden control-plane auth, and block 100% of structural/KV attacks before `forward_packet()`.
- **Deliverables:**
  1. Add `cryptography>=41.0` to `coordinator/requirements.txt` and install it in `coordinator/.venv`; link OpenSSL `libcrypto` in `CMakeLists.txt`.
  2. Implement `include/distributed/pipeline_auth.h`, `src/distributed/pipeline_auth.cpp`, and `coordinator/ogpa_crypto.py` supporting `Ed448` (default), `ECDSA-P384`, and `Ed25519` (ablation) + `SHA-384` + explicit modular-field `validate_public_key()`.
  3. Add `opengp_ogpa_test` (C++) and Python test verifying all Section 8 positive & negative vectors bit-for-bit.
  4. Add `--security none|strict`, `--sig-alg ed448|ecdsa-p384|ed25519`, `--prefill-watchdog-ms`, and `--decode-watchdog-ms`; unify `OGPA v1/v2` framing + `RecvStatus` + pre-allocation frame bounds across `communicator.cpp`, `tcp_communicator.cpp`, and `libp2p_communicator.cpp` (compile-compatible with `OPENGP_HAS_LIBP2P=1`; `bridge.go` unchanged in Phase 1).
  5. Harden `coordinator/coordinator.py` control auth (Section 6.0: non-overwriting `REGISTER` with `validate_public_key()`, `ws_node_id` binding on all messages, Head-only `RESET_SESSION`/`UNLOAD_STAGE`, `_rpc` disconnect cancellation, read `d_model` from `MODEL_INFO`, 128-bit `session_id`, least-privilege `peer_directory` + `stages` roster).
  6. Wire `HeadStepCert` + `sig_sender` + `V1`–`V7` + per-session `session_step_id` + monotonic `turn_id` + `RESET_SESSION` `min_accepted_turn_` fence + local KV bounds + `run_head_prompt` `effective_ctx` guard into `executor.cpp`.
- **Exit Gate:** `--security none` stays bit-identical to baseline; `--security strict` blocks 100% of `prefill_inflate`, `decode_inflate`, `kv_desync`, `ctx_overflow`, and replay with 0 extra Coordinator RTT; measure Q3 honest overhead (`Ed448` vs `ECDSA-P384` vs `Ed25519`).

### Phase 2 — Identification & Anti-Framing Blame (Milestone M5a)
- **Goal:** Accurately attribute both commission and omission/framing faults with 0% false eviction, without yet wiring live mid-decode recovery.
- **Deliverables:**
  1. Implement persistent `OGPH v2` non-blocking single-inbound-peer handshake (`2,500 ms` deadline) + `200 ms`-sliced interruptible `recv_all` (bounded `body_timeout`) + step/size-aware `send_timeout_ms` / `send_interrupted_` in `tcp_communicator.cpp`; bump `control_client.cpp:296` payload read timeout to `20,000 ms`.
  2. Implement Path 1 (`COMMISSION_FRAUD_PROOF` with binary `body_b64` + anti-framing reporter counter-proof → `HARD_QUARANTINE`).
  3. Implement Path 2 (`OMISSION_REPORT` dedup + `session.aborted` guard, `QUERY_ACTIVE_STEP` re-checks before `DELIVER_WITNESS_STEP` & Path 2 eviction, `Head -> W1` send-stall escalation, `STEP_STALLED` multi-hop loop, `PROBE_STEP` incl. `"COMPUTING"` & direct silence eviction, `CHALLENGE_STEP`, 2-slot `last_sent_msgs_[2]`, `<= 4 MiB` `DELIVER_WITNESS_STEP` replying **before** P2P send with step-aware `witness_exec_deadline_ms`, `> 4 MiB` persistent `large_frame_edges` pigeonhole counting `Head`, `edge_suspicion` + `32`-step decay, Trusted-Head boundary, and pigeonhole `SOFT_QUARANTINE`).
  4. Add constrained edge-avoiding permutation search (zero-overflow preferred, minimum-overflow fallback) to `coordinator/layer_planner.py`.
  5. Add Q4 adversarial modes (`corrupt_sig`, `false_accuse_commission`, `false_accuse_omission`, `rational_sender`, `rational_receiver`, `partial_body_slowloris`) to `AttackConfig`.
- **Exit Gate:** 100% commission & direct-omission attribution, 0% false eviction under framing, late-P2P race, downstream send-freeze, and partial-body slowloris, plus verified pigeonhole identification across sequential prompts (`m = 3, 4`).

### Phase 3 — Automated Recovery & Seamless Continuation (Milestone M5b)
- **Goal:** Recover automatically from mid-prefill and mid-decode faults with bounded TTR and zero corrupted tokens or deadlocks.
- **Deliverables:**
  1. Implement `abort_active_io()` on both `Ipv4TcpCommunicator` (`POLLOUT` slicing + `::shutdown`) and `Libp2pCommunicator` (`bridge.go`: `(expected_prev_peer_id, session_max_frame_bytes, read_deadline_ms)`, inbound+outbound `s.Reset()` under per-session `sessCtx`, and `os.Stderr` logging), plus atomic `fd_` + `::shutdown` in `WsControlClient`.
  2. Implement `SESSION_ABORTED` → main-thread `RECOVER_SESSION` with frozen `eligible_pool`, `recovery_min_nodes`, and persistent `recovery_group` (`broken_edges`, `large_frame_edges`, `soft_quarantined`).
  3. Wire `run_head_prompt` mid-decode `committed_tokens` prefill continuation preserving full `Sampler` (`config_` + `rng_`), `Detokenizer` (`pending_bytes_`, `first_token_`), independent `session_step_id`, `stderr`-only recovery logs (including `reasoner_engine.cpp:495`), dynamic `sess_hash`, Hybrid SSM checkpoint re-save, and accumulated `CommTrafficStats`.
  4. Wire `run_head_server` clean between-request recovery (`session_aborted_` check at top of `handle_request`, SSE error + `[DONE]` if `conn.has_responded()` else `HTTP 503`, join/recover/restart `hb_thread` cleanly).
  5. Update `scripts/run_attack_sweep.py` to separate `head_stdout.log` / `head_stderr.log`, disable `15 s` `hang_timeout_sec` in strict mode, parse multi-session coordinator stage logs, and collect the full Q1–Q4 2×2 matrix.
- **Exit Gate:** Mid-prefill and mid-decode faults in `run_head_prompt` recover automatically within `max_session_recoveries = 3` producing exact deterministic `--temp 0 --seed 42` text with zero duplicated/corrupted tokens and clean `run_attack_sweep.py` parsing.
