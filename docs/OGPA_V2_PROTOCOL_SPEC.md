# OGPA v2 Protocol Specification (Revision 2 — Red-Team Hardened)
## Authenticated Pipeline Metadata, KV-State Hardening, and Anti-Framing Blame Attribution for OpenGP_DIS

- **Branch:** `exp/pipeline-auth-defense` (branched from `exp/pipeline-attack-eval` tag `track-a-v1-baseline`, commit `8106c5b`)
- **Status:** Red-team verified specification — pre-implementation freeze (Milestones M4–M5 blueprint)
- **Verification Artifact:** Machine-checked against RFC 8032 TV1–TV3, RFC 7693 BLAKE2b-256, live OpenSSL `3.0.13` Ed25519 sign/verify parity, order-$2L$ torsion & non-canonical negative vectors, binary framing round-trips, and 24 adversarial, concurrency, and recovery state-machine scenarios.

---

## 1. Scope, Threat Model, and Exact Attribution Guarantees

### 1.1 Security Goals (Layer 1 — Metadata, Liveness, and Blame Integrity)
When `--security strict` is enabled (propagated session-wide from Head via Coordinator `PREPARE_TRANSPORT`), **OGPA v2** provides:
1. **Zero-RTT Pre-Execution Structural & KV Authentication:** Every worker deterministically blocks `prefill_inflate`, `decode_inflate`, `kv_desync` (reset/truncation/forward-jump), `ctx_overflow`, header/dtype/layer/Tail tampering, cross-session replay, cross-turn replay, and step skipping **before** mutating KV cache or invoking `forward_packet()`, with **zero extra Coordinator round-trips on the happy path**.
2. **Unconditional 0% False Eviction on Cryptographic Proofs (Path 1):**
   - Any worker signing a packet that violates objective stateless invariants (`V1`–`V7`) produces a compact (`< 1 KB`, zero tensor payload) `COMMISSION_FRAUD_PROOF` → **hard quarantine** (0% false positive over arbitrary asynchronous/lossy networks).
   - Any worker reporter signing a `COMMISSION_FRAUD_PROOF` whose embedded packet is `V1`–`V7`-compliant produces a non-repudiable anti-framing counter-proof → **hard quarantine of the reporter** (0% false positive).
3. **Qualified Anti-Framing & Omission Attribution (Path 2):**
   - **Direct Witness Failure (`CHALLENGE_STEP` / `DELIVER_WITNESS_STEP` timeout or invalid signature to Coordinator):** **0% false eviction** assuming the honest node's control WebSocket to Coordinator responds within `challenge_deadline_ms` → **hard quarantine**.
   - **Pair-Ambiguous Witness Compliance (Pigeonhole Attribution, $m \ge 3$ workers, $f = 1$):** When both endpoints of a stalled P2P hop `(u, v)` comply under Coordinator witness relay, **0% false eviction holds under reliable honest-to-honest P2P links**. To protect honest nodes against transient WAN/Wi-Fi packet loss on real networks, `edge_suspicion[(u, v)]` decays to `0` after `EDGE_DECAY_CLEAN_STEPS = 32` consecutive clean steps, and pigeonhole attribution applies **session-scoped soft quarantine** (excluding the suspect from the active session rather than a permanent global ban).
4. **Backward Compatibility for 2×2 Evaluation:** `--security none` keeps `OGPA v1` (`version = 1`, 40-byte header) byte-identical to `track-a-v1-baseline`.

### 1.2 Threat Model & Explicit Assumptions
- **Trusted Principals:** The **Head** (Stage `0`, runs Perception, Stage 0 layers, `lm_head`, and Sampler; **never** subject to quarantine) and the **Coordinator** (matchmaking, key directory distribution, fault adjudication, and re-planning).
- **Adversary ($f = 1$ Single Byzantine Worker):** At most one participating volunteer worker $W^* \in \{W_1, \dots, W_m\}$ is arbitrarily Byzantine: it may inflate `n_tokens`, forge `pos_ids`, alter header fields, craft torsion-tweaked signatures, drop or stall packets, stop reading TCP sockets (`recv` zero-window stall), open slowloris TCP connections, replay prior packets, impersonate peers on `ipv4_tcp`, or file false fault reports.
- **Control-Plane Transport Boundary (Explicit):** `WsControlClient` (`src/distributed/control_client.cpp`) currently speaks plaintext `ws://`. Under `OGPA v2`, key registration (`REGISTER`) and stage/pubkey distribution (`ASSIGN_STAGE`) assume a trusted control network (localhost, private LAN, SSH tunnel, or TLS-terminating `wss://` reverse proxy). Full untrusted-Coordinator / `libp2p` `PeerID`-pinned Ed25519 identity sharing is explicitly deferred as future work and **not** claimed here.
- **Explicit Non-Goals (Out of Scope for Track A):**
  1. Valid-shape activation-value poisoning, lazy/free-riding layer skipping, or model weight substitution (Layer 2 compute integrity — e.g., SVIP, TOPLOC).
  2. Multi-worker collusion ($f \ge 2$).
  3. Activation-inversion / prompt-reconstruction privacy.

---

## 2. Pre-Implementation Design & Red-Team Audit (22 Flaws Caught & Resolved)

Inspecting the live `OpenGP_DIS` codebase and red-teaming Revision 1 of this spec caught **22 concrete defects** before writing implementation code:

| # | Flaw Discovered | Root Cause in Codebase / Rev 1 Draft | Resolution in OGPA v2 (Rev 2) |
|---:|---|---|---|
| 1 | **Multi-turn `step_id` reset breaks naive monotonic `step_id`** | `run_head_server` (`executor.cpp:1602`) reuses `session_id` across HTTP requests and resets `step_id = 0` each turn. | Add monotonic `uint32_t turn_id` (`4 B`) to `OGPA v2`, `M_step`, and `M_hop` with lexicographical `(turn_id, step_id)` transitions. |
| 2 | **`Ipv4TcpCommunicator` bypasses `communicator.cpp` framing** | `tcp_communicator.cpp:258,360` hardcodes 40 B `v1` headers inline instead of calling `serialize_wire_msg` / `deserialize_wire_msg`. | Unify `OGPA v1` & `OGPA v2` framing helpers across `Ipv4TcpCommunicator` and `Libp2pCommunicator`. |
| 3 | **Cross-hop impersonation via unauthenticated `OGPH` on `ipv4_tcp`** | `tcp_communicator.cpp:335-346` trusts plaintext `peer_id` and overwrites `inbound_fds_[peer_id]`, letting $W_3$ hijack $W_1$'s socket into $W_2$. | Add 1-RTT challenge-response **`OGPH v2`** (`OGPC` 32 B CSPRNG nonce + Ed25519 signature over `"OGPA-HELLO-V2"`) before touching `inbound_fds_`. |
| 4 | **`recv_packet` boolean conflates poll timeout with malformed frame** | `executor.cpp:785` treats `false` from `recv_packet(..., 200)` as idle timeout, swallowing corrupted frames. | Add `enum class RecvStatus { OK, TIMEOUT, MALFORMED_FRAME, TRANSPORT_ERROR }`. |
| 5 | **Workers do not receive `effective_ctx` in `ASSIGN_STAGE`** | `coordinator.py:377-398` sends `effective_ctx_size` only to Head in `PIPELINE_READY`. | Bind `session_ctx_hash` to `requested_ctx_size` (known to all nodes at `ASSIGN_STAGE`); enforce local `pos0 + n_tokens <= reasoning_.get_ctx_size()`. |
| 6 | **Monocypher `crypto_eddsa_*` is NOT RFC 8032 Ed25519** | Core `monocypher.c` uses BLAKE2b-512 inside EdDSA instead of SHA-512. | Vendor `monocypher.{c,h}` (BLAKE2b-256) + `src/optional/monocypher-ed25519.{c,h}` (RFC 8032 SHA-512 Ed25519). |
| 7 | **Auxiliary `pos0` framing vector & Tail `ACT_FINAL_HIDDEN` verification** | Unauthenticated auxiliary fields let reporters frame senders; Tail returns `n_tokens=1, pos_ids=[]` even during prefill. | Include `cert_n_tokens (4 B)` inside `HeadStepCert` (`168 B` 8-byte aligned auth block) and sign all `M_step` inputs inside `M_hop`. |
| 8 | **Stale replay cannot be a stateless commission proof** | Replayed old packets pass `V1`–`V7`; treating them as commission proofs lets receivers frame senders. | Restrict `COMMISSION_FRAUD_PROOF` strictly to `V1`–`V7`; silently drop stale `(turn, step) < expected`. |
| 9 | **Per-node sender challenge budget is vulnerable to receiver framing** | Draft Proposal Section 4.3 penalized sender $W_j$ alone when $W_{j+1}$ dropped P2P and complied on witness. | Replace with symmetric pairwise directed `edge_suspicion[(u, v)]` + edge-separating re-plan + pigeonhole attribution. |
| 10 | **`run_head_prompt`'s `hb_thread` discards incoming WS messages** | `executor.cpp:990-993` reads WS messages into `dummy` and drops them. | Dispatch read-only/abort control messages (`QUERY_ACTIVE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP`, `SESSION_ABORTED`) in `hb_thread`. |
| 11 | **Slow-link `DELIVER_WITNESS_STEP` double-execution race** | Late witness arrival after P2P completion would double-append to KV cache. | Check 1-slot `last_sent_msg_` keyed by `(turn_id, step_id)` and return `already_completed = true` idempotently. |
| 12 | **Large prefill witness frames exceed Coordinator's 32 MiB WS cap** | `coordinator.py:435` caps WS frames at `32 MiB` (`8B` 4096-tok fp16 prefill is `33.6 MiB` raw / `44.8 MiB` base64). | Cap full-frame WS witness relay at `MAX_WS_WITNESS_BYTES = 16 MiB`; fall back to header-only witness + edge suspicion above `16 MiB`. |
| 13 | **48-bit `session_id` entropy & multiplication overflow edge cases** | `coordinator.py:273` truncates UUID4 to 48 bits; `communicator.cpp:98` multiplies `size_t` shapes directly. | Use full 128-bit UUID4 `session_id` and overflow-safe `uint64_t` shape bounds. |
| 14 | **[Rev 2] C++ Use-After-Free on Head if `hb_thread` runs `UNLOAD_STAGE` / `ASSIGN_STAGE`** | `executor.cpp:368,522,628,1086`: Head's main thread uses `comm_` and `responding_` without `engine_mu_`; `hb_thread` calling `comm_.reset()` crashes Head. | Coordinator sends `UNLOAD_STAGE` **only to workers** and sends `SESSION_ABORTED` to Head. `hb_thread` only sets `session_aborted_ = true`; Head polls `recv_packet` in `200 ms` slices, joins `hb_thread`, and runs recovery single-threaded on the main thread. |
| 15 | **[Rev 2] C++ Deadlock on TCP zero-window stall during `UNLOAD_STAGE`** | `tcp_communicator.cpp:32-45` blocks in `::send()` without `POLLOUT` timeout, and `executor.cpp:614` calls `data_thread_.join()` **before** `comm_->close_all()`. | Add `poll(POLLOUT)` timeout + abort flag to `send_all`, and call `comm_->abort_active_io()` (`::shutdown(fd, SHUT_RDWR)`) **before** `data_thread_.join()`. |
| 16 | **[Rev 2] Tail step-replay self-contradiction quarantining `Head`** | Rev 1 Section 5.1 told Head to emit `COMMISSION_FRAUD_PROOF` on Tail cert-echo mismatch; replayed Step 0 passes `V1`–`V7`, triggering `QUARANTINE_REPORTER_FRAMING` on `Head`! | Head drops stale `(turn, step) < active_step_` on `ACT_FINAL_HIDDEN` (`IGNORED_STALE` → Path 2 timeout challenge). **No node** may emit `COMMISSION_FRAUD_PROOF` unless `V1`–`V7` fails, and Coordinator never quarantines `head_id`. |
| 17 | **[Rev 2] Ed25519 cofactored vs. cofactorless split-brain on order-$2L$ $R'$** | $R' = [r]B + T_2$ has order $2L$ (passes 8-point small-order filter): cofactored / `PyNaCl` accepts (`True`), while cofactorless / OpenSSL / `cryptography` rejects (`False`), breaking fraud-proof consensus; Monocypher also reduces `y mod p` unless `y < p` is checked. | Mandate **one** identical verifier in both C++ and Python: **strict cofactorless `[S]B == R + [k]A`** with explicit `y < p` (on `pk` and `R`), `S < L`, and 8-point small-order rejection. Use a single deterministic Python verifier (no `cryptography` vs. `nacl` switching) and test negative vectors (`R' = [r]B + T_2`, `y = p`, `S = L`) in `opengp_ogpa_test`. |
| 18 | **[Rev 2] Zero-crypto slowloris framing in `accept_until_peer`** | `tcp_communicator.cpp:328-339` blocks `5,000 ms` on a single accepted socket's hello; $W_3$ can open 3 silent sockets to $W_2$ (`15 s`) and stall `(W_1, W_2)` past `step_watchdog_ms`. | Restrict `peer_directory` in `ASSIGN_STAGE` to adjacent peers only, and multiplex `listen_fd_` + bounded pending-handshake sockets (max 8, `1,000 ms` deadline) concurrently via `::poll()`. |
| 19 | **[Rev 2] Mid-decode recovery duplicates already-streamed tokens** | Rev 1 Section 6.3 replayed only prompt tokens from `step_id = 0`, re-emitting tokens `1..s` to stdout / HTTP SSE on mid-decode faults. | Head tracks `committed_tokens = prompt_tokens || emitted_gen_tokens[0..s-1]`, runs one prefill (`turn_id = 0, step_id = 0`) over all `n_prompt + s` tokens on the recovered ring, and resumes decoding directly at token $s + 1$ (capped at `max_session_recoveries = 3`). |
| 20 | **[Rev 2] Unqualified "0% FP" overclaim for Path 2 pigeonhole on lossy WANs** | 1 attacker-broken edge `(W1, W2)` + 1 natural WAN timeout edge `(W3, W2)` gives honest `W2` 2 broken neighbors. | Qualify network assumption explicitly; decay `edge_suspicion[(u, v)]` after `32` consecutive clean steps; make pigeonhole attribution **session-scoped soft quarantine** rather than permanent hard ban. |
| 21 | **[Rev 2] `layer_planner.py` hard-sorts scores & lacks budget-checked edge constraints** | `layer_planner.py:103-109` unconditionally sorts by score; permuting heterogeneous nodes on hybrid MoE/dense models can exceed a small node's VRAM budget. | Add constrained permutation search to `plan_pipeline_stages` that avoids `broken_edges` **and** validates per-stage memory budgets (`stage_est_bytes <= budget`), returning `no_feasible_separating_permutation` cleanly if infeasible. |
| 22 | **[Rev 2] `OMISSION_REPORT` step-boundary race & tight-loop WS flood** | Dead stream returning `TRANSPORT_ERROR` in `0 ms` floods thousands of WS reports/sec; step-boundary `active == false` window could penalize honest reporters. | Deduplicate `OMISSION_REPORT` per worker to at most **1 per `(session_id, turn_id, expected_step)`** + `100 ms` error backoff; Coordinator silently ignores non-active reports (zero penalty to either node) with token-bucket rate limiting. |

---

## 3. Cryptographic Primitives & Consensus Verification Rules

### 3.1 Algorithms (Mandatory Standards)
| Primitive | Standard | Parameters | C++ (`pipeline_auth.cpp`) | Python (`coordinator/ogpa_crypto.py`) |
|---|---|---|---|---|
| **Signature** | **RFC 8032 Pure Ed25519** (SHA-512, **cofactorless** verify) | 32 B pubkey, 64 B sig | Vendored Monocypher 4.x `vendor/monocypher/monocypher-ed25519.{c,h}` + strict canonical/cofactorless wrapper | Single deterministic pure-stdlib strict cofactorless RFC 8032 verifier (`hashlib.sha512`, ~2 ms, fault-path only — **no** dynamic switching between `cryptography` and `PyNaCl`) |
| **Hash** | **RFC 7693 BLAKE2b-256** (unkeyed) | 32 B digest | Vendored Monocypher 4.x `vendor/monocypher/monocypher.{c,h}` (`crypto_blake2b`, digest size 32) | Python stdlib `hashlib.blake2b(data, digest_size=32).digest()` |
| **CSPRNG** | OS Entropy | 32 B seeds & nonces | `getrandom()` / `/dev/urandom` (Linux), `arc4random_buf()` (macOS), `BCryptGenRandom()` (Windows). **Never** `std::mt19937`. | `os.urandom(32)` |

### 3.2 Strict Cofactorless Verification Rules (Exact C++ ↔ Python Parity)
Both C++ and Python MUST enforce **all four** checks identically so no signature is ever accepted by a Worker and rejected by Coordinator (or vice versa):
1. **Canonical Public Key `pk` (32 B, checked at `REGISTER`, `ASSIGN_STAGE`, and verify):**
   - `y = uint255_le(pk) < p = 2^255 - 19` (explicitly checked before `ge_frombytes` so `y >= p` is never silently reduced `mod p`).
   - Valid Edwards25519 curve point (`(y^2 - 1)/(d y^2 + 1)` is a quadratic residue `mod p`, and `!(x == 0 && sign == 1)`).
   - **Not** in the 8-element torsion subgroup (`[8]A != O`, equivalently `pk` is not one of the 8 canonical hex encodings listed in Section 9).
2. **Canonical Signature `sig = R_enc || S_enc` (64 B):**
   - `R_enc` (`sig[0..31]`): `y < p`, valid canonical curve point, and `[8]R != O`.
   - `S_enc` (`sig[32..63]`): `S = uint256_le(S_enc) < L = 2^252 + 27742317777372353535851937790883648493`.
3. **Challenge Scalar:** `k = uint512_le(SHA512(R_enc || pk || msg)) mod L`.
4. **Exact Cofactorless Group Equation:** **`[S]B == R + [k]A`** (rejects order-$2L$/$4L$/$8L$ torsion-tweaked $R' = [r]B + T_i$, matching OpenSSL `3.x` and verified against the negative torsion vector in Section 9). *(If upstream `monocypher-ed25519.c` multiplies by 8 internally, our vendored copy or `pipeline_auth.cpp` wrapper MUST enforce cofactorless `[S]B == R + [k]A` and pass all positive and negative golden vectors in `opengp_ogpa_test`.)*

### 3.3 Key Lifecycle & Least-Privilege Directory
1. At startup (`init_and_register`), each node generates a 32-byte OS CSPRNG seed, derives `(sk, pk)`, and includes `"pubkey": "<64 lowercase hex>"` in `REGISTER`.
2. Coordinator rejects `REGISTER` if `pubkey` fails Section 3.2 Rule 1.
3. In `ASSIGN_STAGE`, Coordinator distributes:
   - The full ordered `stages` roster (`node_id`, `pubkey`, `layer_start`, `layer_end`, `is_head`, `is_tail`) so all nodes compute identical `session_ctx_hash`.
   - A **least-privilege `peer_directory`** containing **only** network endpoints for `prev_node_id`, `next_node_id`, and (if `is_tail`) `head_node_id`.
4. Private keys and seeds are wiped (`crypto_wipe`) on destructor / shutdown.

---

## 4. Binary Wire Protocol (`OGPA v1` / `OGPA v2`) & Canonical Transcripts

All multi-byte integers are **little-endian**. `OGPA v1` (`version = 1`, 40-byte header) is unchanged when `--security none`.

### 4.1 `OGPA v2` Frame Layout (`--security strict`, `version = 2`)
Fixed header = **208 bytes** (`40 B` base header + `168 B` authentication block, 8-byte aligned):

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
| `32` | 4 | `uint32_le` | `n_pos` | Number of `int32_le` entries in `pos_ids` (`<= max_payload_bytes / 4`) |
| `36` | 4 | `uint32_le` | `payload_bytes` | Byte length of `payload` (`<= max_payload_bytes`) |
| `40` | 4 | `uint32_le` | `turn_id` | Monotonic request/turn counter within session (`0, 1, 2, ...`) |
| `44` | 4 | `uint32_le` | `cert_n_tokens` | Head's authorized `n_tokens` for `(turn_id, step_id)` (`HeadStepCert` field 1) |
| `48` | 32 | `uint8[32]` | `cert_pos_ids_hash` | Head's authorized `BLAKE2b-256(pos_ids_le_bytes)` (`HeadStepCert` field 2) |
| `80` | 64 | `uint8[64]` | `sig_head` | RFC 8032 Ed25519 signature by `sk_head` over `M_step` (`HeadStepCert` field 3) |
| `144` | 64 | `uint8[64]` | `sig_sender` | RFC 8032 Ed25519 signature by `sk_sender` over `M_hop` |
| `208` | `4 * n_pos` | `int32_le[]` | `pos_ids` | Token position indices (empty for `ACT_FINAL_HIDDEN`) |
| `208 + 4*n_pos` | `payload_bytes` | `uint8[]` | `payload` | Contiguous tensor bytes |

**Transport Unification, Non-Blocking Send, & `abort_active_io()`:**
- Both `Ipv4TcpCommunicator` and `Libp2pCommunicator` route through shared `OGPA v1/v2` header/frame serializers and report `enum class RecvStatus { OK, TIMEOUT, MALFORMED_FRAME, TRANSPORT_ERROR }`.
- `Ipv4TcpCommunicator::send_all` polls `POLLOUT` in `200 ms` slices up to `io_timeout_ms` while checking `std::atomic<bool> io_aborted_`.
- `ICommunicator::abort_active_io()` sets `io_aborted_ = true` and calls `::shutdown(fd, SHUT_RDWR)` on active sockets **before** `data_thread_.join()`, eliminating blocking-`::send()` deadlocks on `UNLOAD_STAGE`.

### 4.2 Non-Blocking Authenticated `OGPH v2` TCP Handshake (`ipv4_tcp` + `--security strict`)
1. `Ipv4TcpCommunicator` maintains a bounded `pending_handshakes_` pool (max `8` sockets, `1,000 ms` total handshake deadline per socket; oldest evicted if full) multiplexed alongside `listen_fd_` in a single `::poll()` loop so silent/slowloris connections never block legitimate peers.
2. On `::accept()`, listener queues 36 bytes to the pending socket: `le32(0x4350474F)` (`"OGPC"`) `|| N_srv[32]` (fresh OS CSPRNG nonce).
3. Connector signs:
   ```text
   M_hello = BLAKE2b_256(
       "OGPA-HELLO-V2"                    // 13 B
       || session_ctx_hash                // 32 B
       || le16(len(sender_id))   || sender_id
       || le16(len(receiver_id)) || receiver_id
       || N_srv                           // 32 B
   )
   sig_hello = Ed25519_Sign(sk_sender, M_hello)
   ```
   and sends `le32(0x4850474F)` (`"OGPH"`) `|| u8(2) || u8(0) || le16(len(sender_id)) || sender_id || sig_hello[64]`.
4. Listener verifies `sender_id == expected_inbound_peer_id` and `Ed25519_Verify_Strict(pk_sender, M_hello, sig_hello) == true` **before** binding `inbound_fds_[sender_id] = client_fd`; invalid handshakes close `client_fd` immediately without disturbing existing sockets.

### 4.3 Canonical Hash Transcripts
All strings are UTF-8, length-prefixed with `le16(len)`. All digests are **BLAKE2b-256 (32 B)**:

```text
session_ctx_hash = BLAKE2b_256(
    "OGPA-SESSION-V2"                     // 15 B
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
         || stages[s].pubkey              // 32 B
         || le32(stages[s].layer_start)
         || le32(stages[s].layer_end)
         || u8(role_flags)                // bit0=is_head, bit1=is_tail, bits2..7=0
)

actual_pos_hash = BLAKE2b_256(pos_ids[0..n_pos-1] as packed int32_le bytes)  // empty => BLAKE2b_256("")
payload_hash    = BLAKE2b_256(payload[0..payload_bytes-1])

M_step = BLAKE2b_256(
    "OGPA-STEP-V2"                        // 12 B
    || session_ctx_hash                   // 32 B
    || le32(turn_id)                      // 4 B
    || le32(step_id)                      // 4 B
    || le32(cert_n_tokens)                // 4 B
    || le32(d_model)                      // 4 B
    || cert_pos_ids_hash                  // 32 B
)

M_hop = BLAKE2b_256(
    "OGPA-HOP-V2"                         // 11 B
    || session_ctx_hash                   // 32 B
    || le16(len(sender_id))   || sender_id
    || le16(len(receiver_id)) || receiver_id
    || u8(msg_type) || u8(dtype) || u8(flags)
    || le32(turn_id)        || le32(step_id)
    || le32(n_tokens)       || le32(d_model)
    || le32(next_layer)     || le32(n_pos)
    || le32(payload_bytes)  || le32(cert_n_tokens)
    || actual_pos_hash                    // 32 B
    || payload_hash                       // 32 B
    || cert_pos_ids_hash                  // 32 B
    || sig_head                           // 64 B
)

M_report = BLAKE2b_256(
    "OGPA-REPORT-V2"                      // 14 B
    || session_ctx_hash                   // 32 B
    || le16(len(reporter_id)) || reporter_id
    || le16(len(report_kind)) || report_kind
    || BLAKE2b_256(canonical_body_bytes)  // 32 B
)
```

### 4.4 Verified Wire-Overhead Scaling (`+168 B/packet`)
| Model (`d_model`) | Packet Type | `OGPA v1` Bytes | `OGPA v2` Bytes | Delta | Overhead (%) |
|---|---|---:|---:|---:|---:|
| `Qwen2-0.5B` (`896`) | 25-tok prefill (`ACT_INTERMEDIATE`, `fp16`) | `44,940` | `45,108` | `+168 B` | **+0.37%** |
| `Qwen2-0.5B` (`896`) | 17-tok prefill (`ACT_INTERMEDIATE`, `fp16`) | `30,572` | `30,740` | `+168 B` | **+0.55%** |
| `Qwen2-0.5B` (`896`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `1,836` | `2,004` | `+168 B` | **+9.15%** |
| `Qwen2-0.5B` (`896`) | Tail return (`ACT_FINAL_HIDDEN`, `fp32`) | `3,624` | `3,792` | `+168 B` | **+4.64%** |
| `Qwen3.5-4B` (`2560`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `5,164` | `5,332` | `+168 B` | **+3.25%** |
| `8B` (`4096`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `8,236` | `8,404` | `+168 B` | **+2.04%** |
| `70B` (`8192`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `16,428` | `16,596` | `+168 B` | **+1.02%** |

---

## 5. Execution, Concurrency, and Verification State Machines

### 5.1 Head State Machine (`run_head_prompt` and `run_head_server`)
- **Turn Tracking:** `turn_id = 0` on `ASSIGN_STAGE` / `RESET_SESSION`; incremented (`1, 2, ...`) before each subsequent HTTP request prefill (`step_id = 0`) in `run_head_server`.
- **Dispatch Step:**
  1. Sign `M_step` (`sig_head`), record `active_step_ = {active: true, turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head, started_at}` under `step_state_mu_`.
  2. Sign `M_hop` (`sig_sender`), cache in `last_sent_msg_`, and transmit to `stage_.next_node_id`.
- **Sliced Non-Blocking Wait for Tail (`200 ms` poll slices):**
  - Loop in `200 ms` increments until `step_watchdog_ms` (default `15,000 ms`):
    1. If `session_aborted_.load()` or `stop_requested_.load()` → exit `run_distributed_step` immediately (`<= 200 ms` reaction time on upstream commission eviction!).
    2. Check `head_witness_inbox_` (under `step_state_mu_`) before calling `comm_->recv_packet(stage_.prev_node_id, final_msg, 200, &recv_status)`.
    3. On `RecvStatus::OK` (or witness frame):
       - Verify `Ed25519_Verify_Strict(pk_tail, M_hop, final_msg.sig_sender)` → if false, break to `STEP_STALLED` (Path 2).
       - Evaluate stateless predicates **`V1`–`V7`** → if **non-empty**, emit `COMMISSION_FRAUD_PROOF` naming Tail (Path 1) and wait for `session_aborted_`.
       - Check `(final_msg.turn_id, final_msg.step_id)` against `active_step_`:
         - If `< (active_step_.turn_id, active_step_.step_id)`: **silently ignore stale/replayed `ACT_FINAL_HIDDEN`** (`IGNORED_STALE` — **never** emit `COMMISSION_FRAUD_PROOF` when `V1`–`V7` is empty!) and keep polling until `step_watchdog_ms`.
         - Verify exact match to `active_step_`'s `(turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head)` → clear `active_step_.active = false` and advance to token sampling.
    4. On `MALFORMED_FRAME`, `TRANSPORT_ERROR`, or `step_watchdog_ms` expiry: send `STEP_STALLED` once to Coordinator and continue `200 ms` polling up to `challenge_deadline_ms * 2` for either `head_witness_inbox_` delivery or `session_aborted_`.
- **Race-Free `hb_thread` Isolation Rule:**
  - `hb_thread` (in **both** `run_head_prompt` and `run_head_server`) handles **only** `QUERY_ACTIVE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP` (pushing into `head_witness_inbox_`), `NODE_QUARANTINED`, and `SESSION_ABORTED` (setting `session_aborted_ = true`).
  - `hb_thread` **NEVER** calls `handle_unload_stage`, `handle_prepare_transport`, or `handle_assign_stage`, and **NEVER** mutates `comm_`, `stage_`, `reasoning_`, or `responding_`. All teardown and recovery matchmaking run single-threaded on Head's main thread after `hb_thread.join()`.

### 5.2 Worker State Machine (Intermediate Workers & Tail)
Each worker maintains under `step_state_mu_`:
- `bool has_started = false; uint32_t last_turn = 0; uint32_t next_step = 0;`
- `std::optional<WireActivationMsg> last_sent_msg_;` (1-slot cache)
- `std::optional<WireActivationMsg> witness_inbox_;`
- `std::optional<std::pair<uint32_t, uint32_t>> last_omission_reported_step_;` (deduplicates `OMISSION_REPORT` to at most **1** per `(turn_id, expected_step)`)

**Exact Pre-Execution Verification Order (strictly BEFORE any KV mutation or `forward_packet`):**
1. **Receive:** Pop `witness_inbox_` if present (`via_witness = true`), else `comm_->recv_packet(stage_.prev_node_id, in_msg, 200, &recv_status)`.
   - `TIMEOUT`: `continue;`
   - `MALFORMED_FRAME` or `TRANSPORT_ERROR`: emit `OMISSION_REPORT` **at most once** for `(last_turn, next_step)`, sleep `100 ms` interruptibly via `::poll` (anti-flood backoff), `continue;`.
2. **Fast Session Filter:** If `in_msg.session_id_hash != hash_session_id(stage_.session_id)` → deduplicated `OMISSION_REPORT("session_mismatch")` + `100 ms` backoff, `continue;`.
3. **Sender Signature Verification:** Compute `actual_pos_hash`, `payload_hash`, `M_hop`, and verify `Ed25519_Verify_Strict(pk_prev, M_hop, in_msg.sig_sender)`.
   - If **FALSE** → deduplicated `OMISSION_REPORT("invalid_sig_sender")` + `100 ms` backoff (Path 2), `continue;`.
4. **Stateless Commission Predicates (`V1`–`V7`):** Evaluate Section 6.1 predicates.
   - If **non-empty** → emit compact signed `COMMISSION_FRAUD_PROOF` (Path 1), do **NOT** touch KV cache or call `forward_packet`, `continue;`.
5. **Witness Idempotency Check:** If `via_witness` and `last_sent_msg_` already matches `(in_msg.turn_id, in_msg.step_id)` → reply `DELIVER_WITNESS_RESULT(ok=true, already_completed=true, cached_header, cached_sig)` without re-executing `forward_packet`, `continue;`.
6. **Stale / Duplicate Replay Check:** If `has_started && (turn_id < last_turn || (turn_id == last_turn && step_id < next_step))` → silently drop (`IGNORED_STALE`, zero KV mutation, zero fault report).
7. **Lexicographical Transition & Local KV Bounds:**
   - Must satisfy `(!has_started && turn_id == 0 && step_id == 0)` OR `(has_started && turn_id == last_turn && step_id == next_step)` OR `(has_started && turn_id > last_turn && step_id == 0)`.
   - `pos_ids[0] >= 0`, contiguous `pos_ids[i] == pos_ids[0] + i`.
   - `step_id == 0`: `pos_ids[0] <= n_past_before`; `step_id >= 1`: `pos_ids[0] == n_past_before`.
   - `uint64_t(pos_ids[0]) + uint64_t(n_tokens) <= reasoning_.get_ctx_size()`.
8. **Execute & Forward:**
   - Apply KV reset/truncation (`step_id == 0` only), run `reasoning_.forward_packet()`, save Hybrid SSM checkpoint on `step_id == 0`, advance `(has_started=true, last_turn=turn_id, next_step=step_id+1)`.
   - Construct outgoing `WireActivationMsg` (echoing `turn_id, cert_n_tokens, cert_pos_ids_hash, sig_head` verbatim), sign `M_hop` (`sig_sender`), store in `last_sent_msg_` **before** `comm_->send_packet(...)`, transmit, and reply `DELIVER_WITNESS_RESULT` if `via_witness`.

---

## 6. Blame Attribution, Anti-Framing, and Seamless Recovery

### 6.1 Path 1 — Stateless Commission Predicates (`V1`–`V7`) & Anti-Framing Counter-Proof

**Universal Emission Invariant:** No node (Head or Worker) may ever emit `COMMISSION_FRAUD_PROOF` unless `Ed25519_Verify_Strict(pk_sender, M_hop, sig_sender) == true` **AND** at least one predicate in `V1`–`V7` fails.

| Rule | Applies To | Violation Condition |
|---|---|---|
| **V1** | All | `Ed25519_Verify_Strict(pk_head, M_step, sig_head) == false`, **OR** (`!sender.is_tail` and (`n_tokens != cert_n_tokens` or `actual_pos_hash != cert_pos_ids_hash`)) |
| **V2** | All | `receiver_id != expected_receiver(sender_id)`, **OR** (`sender.is_tail` and `msg_type != 2`), **OR** (`!sender.is_tail` and `msg_type != 1`) |
| **V3** | All | (`sender.is_tail` and (`dtype != final_dtype` or `flags != 1`)), **OR** (`!sender.is_tail` and (`dtype != inter_dtype` or `flags != 0`)) |
| **V4** | All | `next_layer != sender.layer_end` **OR** `d_model != session.d_model` |
| **V5** | All | (`sender.is_tail` and (`n_tokens != 1` or `n_pos != 0` or `actual_pos_hash != BLAKE2b_256("")` or `payload_bytes != d_model * sizeof(final_dtype)`)), **OR** (`!sender.is_tail` and (`n_tokens == 0` or `n_pos != n_tokens` or `payload_bytes != uint64_t(n_tokens) * d_model * sizeof(inter_dtype)`)) |
| **V6** | All | `n_tokens > requested_ctx_size` **OR** `cert_n_tokens > requested_ctx_size` |
| **V7** | Non-Tail | `step_id >= 1` **AND** `n_tokens != 1` |

**Coordinator Adjudication:**
1. Verify `ws_node_id == reporter_id` and `Ed25519_Verify_Strict(pk_reporter, M_report, sig_reporter)`. If false → `INVALID_PROOF`.
2. Verify `Ed25519_Verify_Strict(pk_sender, M_hop, sig_sender)`. If false → `INVALID_PROOF`.
3. Evaluate `V1`–`V7`:
   - **Non-empty violations** → **`HARD_QUARANTINE(sender_id, reason="commission")`** and trigger Section 6.3 recovery.
   - **Empty violations:** If `reporter_id == head_id`, log internal warning and return `INVALID_PROOF` (trusted Head is never quarantined). Otherwise (`reporter_id` is a worker) → **`HARD_QUARANTINE(reporter_id, reason="framing")`** and trigger Section 6.3 recovery.

### 6.2 Path 2 — Head-Gated Omission / Witness Challenge, Decay, & Soft Quarantine

1. **Race-Safe Head Gating & Deduplication:**
   - Coordinator serializes fault handling per session and deduplicates by `(session_id, turn_id, step_id, u, v)`.
   - On worker `OMISSION_REPORT`, Coordinator queries Head via `QUERY_ACTIVE_STEP`. If `!active` or `(reported_turn, reported_step) != (active_turn, active_step)` (which can occur benignly right at step completion boundaries), Coordinator **silently ignores** the report (zero penalty to either accused or reporter, bounded by a per-socket token bucket of `5` ignored reports / `10 s`).
2. **Stalled Hop Localization (`PROBE_STEP`):**
   - On `STEP_STALLED` (or active `OMISSION_REPORT`), Coordinator probes workers to locate the earliest directed hop `(u, v)` where `u` claims `RECEIVED_AND_SENT` (or `u == Head`) and `v` claims `WAITING_FOR_PREV` (or fails to answer).
3. **Sender Witness Challenge (`CHALLENGE_STEP` → `CHALLENGE_RESPONSE`):**
   - `u` must return its cached `OGPA v2` frame for `(turn_id, step_id)` within `challenge_deadline_ms` (`5,000 ms`; full frame base64 if `<= 16 MiB`, compact header+hashes if `> 16 MiB`).
   - Coordinator verifies `sig_sender` under `pk_u`, `V1`–`V7`, and exact match to Head's active `(turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head)`.
   - Failure or timeout → **`HARD_QUARANTINE(u, reason="omission_challenge_failed")`**.
4. **Receiver Witness Delivery (`DELIVER_WITNESS_STEP` → `DELIVER_WITNESS_RESULT`):**
   - If `raw_len <= 16 MiB`, Coordinator delivers the verified frame to `v` (worker `witness_inbox_` or Head `head_witness_inbox_`) with deadline `challenge_deadline_ms`.
   - If worker `v` times out or fails to return a valid signed outgoing hop header (`sig_v` + `V1`–`V7`) → **`HARD_QUARANTINE(v, reason="witness_delivery_failed")`**.
5. **Pair-Ambiguous Resolution, Sliding-Window Decay, & Pigeonhole Soft Quarantine:**
   - Every step that completes without a witness challenge increments `edge_clean_streak[(u, v)]` on all edges; reaching `EDGE_DECAY_CLEAN_STEPS = 32` resets `edge_suspicion[(u, v)] = 0` (preventing rare transient WAN glitches from accumulating across long sessions).
   - When both `u` and `v` comply on witness relay, `edge_clean_streak[(u, v)] = 0` and `edge_suspicion[(u, v)] += 1`.
   - Once `edge_suspicion[(u, v)] >= MAX_EDGE_CHALLENGES` (default `2`), add `(u, v)` to `broken_edges`:
     - **Trusted-Head Boundary:** If `u == head_id` → **`HARD_QUARANTINE(v)`**; if `v == head_id` → **`HARD_QUARANTINE(u)`**.
     - **Pigeonhole Soft Quarantine ($m \ge 3$):** If any worker `c in {u, v}` now has `>= 2` distinct non-Head neighbors across `broken_edges` → **`SOFT_QUARANTINE(c, reason="pigeonhole_soft")`** (excluded from the active session, not permanently banned globally).
     - **Constrained Budget-Checked Edge Separation:** Otherwise, abort session for re-plan (`SESSION_ABORTED` to Head, `UNLOAD_STAGE` to workers) so `plan_pipeline_stages` separates `u` and `v`.

### 6.3 Race-Free Session Teardown, Budget-Checked Re-Planning, & Seamless Mid-Decode Recovery

1. **Race-Free Teardown:**
   - Coordinator sends `UNLOAD_STAGE` **only to non-Head workers** (`comm_->abort_active_io()` → `data_thread_.join()` → `comm_->close_all()`), and sends `SESSION_ABORTED(session_id, reason, quarantined_node)` to Head.
2. **Constrained Budget-Checked `plan_pipeline_stages` (`coordinator/layer_planner.py`):**
   - Excludes `hard_quarantined ∪ session_soft_quarantined` nodes.
   - Searches candidate worker permutations starting from descending `(gpu_tier, score)` order:
     - Pass 1: avoids all `broken_edges` (directed) **and** avoids undirected adjacency of any broken pair `{u, v}`, while running the full layer-count + VRAM/RAM budget check (`stage_est_bytes(i, start, end) <= budget`).
     - Pass 2 (fallback for $m = 2$ or tight heterogeneous VRAM): avoids directed `broken_edges` while satisfying all stage memory budgets.
     - If no budget-feasible permutation exists, returns `PIPELINE_ERROR("no_feasible_separating_permutation")` cleanly without OOMing any worker or falsely evicting an honest node.
3. **Main-Thread Re-Matchmaking & Mid-Decode Seamless Continuation (capped at `max_session_recoveries = 3`):**
   - Head exits `run_distributed_step` within `<= 200 ms` of `SESSION_ABORTED`, joins `hb_thread`, closes old `comm_`, and sends `RECOVER_SESSION` (carrying the prior `recovery_group_id` so Coordinator preserves `session_soft_quarantined` and `broken_edges`) on the main thread, receiving fresh `PREPARE_TRANSPORT` → `ASSIGN_STAGE` (new 128-bit `session_id` and `session_ctx_hash`) → `PIPELINE_READY`.
   - Let `committed_tokens = prompt_tokens || emitted_generated_tokens[0..s-1]` ($s = 0$ if fault occurred during prefill; $s \ge 1$ if $s$ tokens were already printed to stdout or sent over HTTP SSE):
     - Require `committed_tokens.size() < new_effective_ctx` (else fail closed with `recovery_ctx_insufficient`).
     - Run **one prefill (`turn_id = 0, step_id = 0`)** over all `n_prompt + s` tokens (`pos_ids = [0 .. n_prompt + s - 1]`) on the recovered ring to reconstruct exact KV and Hybrid SSM state, then **resume sampling directly at token $s + 1$** without re-emitting tokens `1..s`.

---

## 7. Control-Plane JSON Schemas & Concurrency Contract

### 7.1 Extended Existing Control Messages
- **`REGISTER` (Node → Coordinator):** adds `"pubkey": "<64 lowercase hex>"`.
- **`INFERENCE_REQUEST` / `RECOVER_SESSION` (Head → Coordinator):** optional `"recovery_group_id": "<str>"` preserving `soft_quarantined` and `broken_edges` across re-plans of the same user request.
- **`PREPARE_TRANSPORT` (`session_config`):** adds `"security": { "mode": "none"|"strict", "step_watchdog_ms": 15000, "challenge_deadline_ms": 5000, "max_edge_challenges": 2, "edge_decay_clean_steps": 32, "max_session_recoveries": 3 }`.
- **`ASSIGN_STAGE` (Coordinator → Node):** adds `"d_model": int`, `"n_layers": int`, `"stages": [{"node_id", "pubkey", "layer_start", "layer_end", "is_head", "is_tail"}, ...]`, and least-privilege `"peer_directory"` (adjacent peers only).

### 7.2 New OGPA v2 Control Messages
| Message | Direction | Key Fields |
|---|---|---|
| `FAULT_REPORT` | Node → Coordinator | `session_id`, `reporter_id`, `report_kind` (`"COMMISSION_FRAUD_PROOF"` \| `"OMISSION_REPORT"`), `body`, `sig_reporter` |
| `QUERY_ACTIVE_STEP` / `_ACK` | Coordinator ↔ Head | `session_id` → `active`, `turn_id`, `step_id`, `cert_n_tokens`, `cert_pos_ids_hash`, `sig_head`, `elapsed_ms` |
| `STEP_STALLED` | Head → Coordinator | `session_id`, `turn_id`, `step_id`, `cert_n_tokens`, `cert_pos_ids_hash`, `sig_head`, `reason` |
| `PROBE_STEP` / `_ACK` | Coordinator ↔ Worker | `session_id`, `turn_id`, `step_id` → `status` (`"WAITING_FOR_PREV"` \| `"COMPUTING"` \| `"RECEIVED_AND_SENT"`), optional `out_header` + `sig_sender` |
| `CHALLENGE_STEP` / `CHALLENGE_RESPONSE` | Coordinator ↔ Node | `session_id`, `turn_id`, `step_id`, `deadline_ms` → `ok`, `mode` (`"full_frame"` \| `"header_only"`), `frame_b64` (if `<= 16 MiB`) or compact header+hashes+sigs |
| `DELIVER_WITNESS_STEP` / `DELIVER_WITNESS_RESULT` | Coordinator ↔ Node | `session_id`, `turn_id`, `step_id`, `frame_b64`, `deadline_ms` → `ok`, `already_completed`, `out_header`, `sig_sender` |
| `SESSION_ABORTED` | Coordinator → Head | `session_id`, `recovery_group_id`, `reason`, `quarantined_node`, `quarantine_tier` (`"hard"` \| `"soft"` \| `"none_edge_replan"`) |
| `NODE_QUARANTINED` | Coordinator → Log / Broadcast | `session_id`, `node_id`, `tier` (`"hard"` \| `"soft"`), `reason`, `violations` |

### 7.3 C++ Locking & Shutdown Ordering Contract
1. `WsControlClient::send_text` is serialized by `send_mu_`.
2. **Mutex hierarchy:** never acquire `engine_mu_` while holding `step_state_mu_`. Control handlers (`PROBE_STEP`, `CHALLENGE_STEP`, `DELIVER_WITNESS_STEP`, `QUERY_ACTIVE_STEP`, `SESSION_ABORTED`) touch **only** `step_state_mu_` and atomics (`session_aborted_`).
3. **Worker shutdown sequence:** `data_stop_ = true` → `if (comm_) comm_->abort_active_io()` (`::shutdown(fd, SHUT_RDWR)`) → `data_thread_.join()` → `comm_->close_all()`.
4. **Head recovery sequence:** `hb_thread` sets `session_aborted_ = true` → main thread exits `200 ms` `recv_packet` loop → `hb_stop = true; hb_thread.join()` → `comm_->close_all()` → main thread runs `RECOVER_SESSION` matchmaking.

---

## 8. Red-Team Verification Matrix (24 Machine-Checked Scenarios)

Verified via `verify_ogpa_v2.py` prior to writing any C++/Python defense code:

| # | Scenario | Result |
|---:|---|---|
| 1–3 | RFC 8032 TV1–TV3, RFC 7693 BLAKE2b-256, live OpenSSL `3.0.13` parity, 8 small-order keys, `S >= L` | **PASS** |
| 4 | Order-$2L$ torsion signature $R' = [r]B + T_2$ and non-canonical `y = p` (`edff...7f`) rejected | **PASS** |
| 5 | `OGPA v1` (`40 B`) & `OGPA v2` (`208 B`, `+168 B`) round-trip, reserved flags rejected, scaling table | **PASS** |
| 6 | Multi-turn `run_head_server` (`turn_id 0 -> 1 -> 2`), Zero-RPC prefix reuse, Hybrid SSM checkpointing | **PASS** |
| 7–11 | `prefill_inflate` (stealth & `ctx_overflow`), `decode_inflate`, `kv_desync`, header & Tail tampering | **PASS** |
| 12 | Same-turn stale replay (`IGNORED_STALE`), cross-session replay, forged step-skip | **PASS** |
| 13 | **Tail replays valid Step 0 `ACT_FINAL_HIDDEN` during Step 1:** dropped as `IGNORED_STALE`; Head is **never** quarantined | **PASS** |
| 14–15 | Framing A (`W2` submits honest `W1` valid packet → `W2` hard-quarantined) & A2 (`W2` mutates `n_tokens` → `INVALID_PROOF`) | **PASS** |
| 16–17 | Corrupted bytes / invalid `sig_sender` → Path 2; slow-link `DELIVER_WITNESS_STEP` race → idempotent, 0 KV double-exec | **PASS** |
| 18 | Rational sender & rational framing receiver across `m = 3, 4` workers (100% attacker caught, 0% honest eviction) | **PASS** |
| 19 | Sliding-window decay (`32` clean steps resets transient `edge_suspicion` to `0`) & soft vs. hard quarantine tiers | **PASS** |
| 20 | Mid-decode recovery at Step $s = 5$ prefills `prompt (10) + emitted (5) = 15` tokens and resumes at pos `15` | **PASS** |
| 21 | Heterogeneous non-uniform layer memory-budget check during edge-separating permutation search (prevents OOM) | **PASS** |
| 22–24 | `m = 2` boundary, `> 16 MiB` witness cap, `OGPH v2` TCP impersonation/nonce replay, per-step `OMISSION_REPORT` flood dedup | **PASS** |

---

## 9. Deterministic Positive & Negative Golden Vectors (M4 Unit-Test Contract)

Milestone M4's `opengp_ogpa_test` and `coordinator/ogpa_crypto.py` MUST both pass all vectors below bit-for-bit:

### 9.1 Positive Golden Vectors
- **Seeds (RFC 8032 TV1/TV2/TV3):**
  - `head`: `9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60` → `pk`: `d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a`
  - `node-01`: `4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb` → `pk`: `3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c`
  - `node-02`: `c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7` → `pk`: `fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025`
- **Session:** `session_id = "sess-golden-ogpa-v2"`, `model_id = "qwen2-0_5b.gguf"`, `d_model = 896`, `n_layers = 24`, `requested_ctx_size = 512`, `inter_dtype = FP16 (1)`, `final_dtype = FP32 (0)`, stages: `head [0..8)`, `node-01 [8..16)`, `node-02 [16..24) tail`.
- **Step:** `turn_id = 0`, `step_id = 0`, `pos_ids = [0, 1, 2, 3]`, `payload = 0x00 0x3c` repeated `4 * 896` times (`7,168 B`), `sender = "head"`, `receiver = "node-01"`, `next_layer = 8`, `msg_type = 1`, `dtype = 1`, `flags = 0`.
- **Digests & Signatures:**
  - `session_id_hash (FNV-1a)`: `0x875df589ea1ed092`
  - `session_ctx_hash`: `caff12da13299342fd238ae8625caab69d75b59ba59a1e10584a0dfb8a641c5e`
  - `pos_ids_hash([0..3])`: `82432720abe56be8b09a5475f75d2cdd34119f859ea92d8c04beaf7e973b705c`
  - `M_step`: `cd850f2bae93481be3e37194e0176b29c1136b42495bce50376626e3a9a84193`
  - `sig_head`: `940f74efb062b7961a3e943e95c1fa5db910a4b9d75b5dd8790d2ff2265b5909bdc3f0634ac0d8a555c20995b73bb3ba7300fdb1d9054218c2fca6ca67e2f900`
  - `payload_hash`: `3d2182a113e40f6d6856cc04793c3fb86f527df4fc72ee3cce7a4ecd6bcc6227`
  - `M_hop`: `de73528810acf323660489d926ab19e22846cea0cfa1e0324317faf57b4b2472`
  - `sig_sender`: `0dc62b3055c9f10df28c4c3a42a4305a3c999be82c0588db85c653d6bb5ab58544fa618d524a1bb2354698e757cd6090cca5b8827720fb6803ad2dfa22ddd20e`

### 9.2 Mandatory Negative Consensus Vectors (MUST Reject in Both C++ and Python)
1. **8 Edwards25519 Small-Order Public Keys:**
   - `0000000000000000000000000000000000000000000000000000000000000000`
   - `0000000000000000000000000000000000000000000000000000000000000080`
   - `0100000000000000000000000000000000000000000000000000000000000000`
   - `26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05`
   - `26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85`
   - `c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a`
   - `c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa`
   - `ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f`
2. **Order-$2L$ Torsion-Tweaked Signature (`R' = [123456789]B + T_2`, passes cofactored `[8]`, MUST FAIL cofactorless):**
   - `pk`: `d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a`
   - `msg` (`"torsion-test"`): `746f7273696f6e2d74657374`
   - `sig`: `d600527f9723f2166ca2c99c90c52e4a21921cbec4edc771bac4fa0d5b3e2c241d79c53aa73134649e4fbf2d05c9c2358cae1439d450b55782a7e93a3292ed0d`
3. **Non-Canonical Public Key `y = p = 2^255 - 19` (catches `mod p` reduction bugs):**
   - `pk`: `edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f`
4. **Non-Canonical Scalar `S = L`:**
   - `pk`: `d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a`, `msg = M_step` above
   - `sig`: `940f74efb062b7961a3e943e95c1fa5db910a4b9d75b5dd8790d2ff2265b5909edd3f55c1a631258d69cf7a2def9de1400000000000000000000000000000010`

---

## 10. Staged Implementation Blueprint (Milestones M4 & M5)

- **Milestone M4 (`OGPA v2` Crypto, Framing, Non-Blocking TCP/Handshake, & Zero-RTT Pre-Execution Verification):**
  - Vendor Monocypher 4.x (`vendor/monocypher/{monocypher.c,monocypher.h,monocypher-ed25519.c,monocypher-ed25519.h}`) with strict canonical + cofactorless wrapper in `include/distributed/pipeline_auth.h` & `src/distributed/pipeline_auth.cpp`.
  - Add `coordinator/ogpa_crypto.py` and C++ `opengp_ogpa_test` asserting all Section 9 positive and negative vectors.
  - Add `--security none|strict` and `--step-watchdog-ms <N>`; unify `OGPA v1/v2` framing + `RecvStatus` + `POLLOUT` timeout + `abort_active_io()` + non-blocking multi-FD `OGPH v2` handshake across `communicator.cpp`, `tcp_communicator.cpp`, and `libp2p_communicator.cpp`.
  - Wire `pubkey` in `REGISTER`, least-privilege `peer_directory` + `stages` roster in `ASSIGN_STAGE`, 128-bit `session_id`, and `HeadStepCert` + `sig_sender` + `V1`–`V7` + `(turn_id, step_id)` pre-execution verification into `executor.cpp` and `coordinator.py`.
- **Milestone M5 (Anti-Framing Blame, Witness Challenge, Budget-Checked Re-Planning, & Seamless Mid-Decode Recovery):**
  - Implement `FAULT_REPORT`, `QUERY_ACTIVE_STEP`, `STEP_STALLED`, `PROBE_STEP`, `CHALLENGE_STEP`, `CHALLENGE_RESPONSE`, `DELIVER_WITNESS_STEP`, `DELIVER_WITNESS_RESULT`, `SESSION_ABORTED`, `RECOVER_SESSION`, and `NODE_QUARANTINED` (with isolated `hb_thread`, `200 ms` Head slice polling, `witness_inbox_` idempotency, per-step `OMISSION_REPORT` dedup, `32`-step suspicion decay, soft vs. hard quarantine, budget-checked permutation search in `layer_planner.py`, and `prompt + committed_generated_tokens` mid-decode prefill recovery).
  - Add Q4 adversarial modes (`corrupt_sig`, `false_accuse_commission`, `false_accuse_omission`, `rational_sender`, `rational_receiver`) to `AttackConfig` and `scripts/run_attack_sweep.py`.
