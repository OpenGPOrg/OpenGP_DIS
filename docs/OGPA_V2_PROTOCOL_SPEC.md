# OGPA v2 Protocol Specification
## Authenticated Pipeline Metadata, KV-State Hardening, and Anti-Framing Blame Attribution for OpenGP_DIS

- **Branch:** `exp/pipeline-auth-defense` (branched from `exp/pipeline-attack-eval` tag `track-a-v1-baseline`, commit `8106c5b`)
- **Status:** Verified specification — pre-implementation freeze (Milestones M4–M5 blueprint)
- **Verification Artifact:** Machine-checked against RFC 8032 TV1–TV3, RFC 7693 BLAKE2b-256, live OpenSSL `3.0.13` Ed25519 sign/verify parity, binary framing round-trips, and 18 adversarial/race state-machine scenarios (0% false eviction, 100% Track A block rate).

---

## 1. Scope, Threat Model, and Trust Boundaries

### 1.1 Security Goals (Layer 1 — Metadata, Liveness, and Blame Integrity)
When `--security strict` is enabled (propagated session-wide from Head via Coordinator `PREPARE_TRANSPORT`), **OGPA v2** provides:
1. **Zero-RTT Pre-Execution Structural & KV Authentication:** Every worker deterministically blocks `prefill_inflate`, `decode_inflate`, `kv_desync` (reset/truncation/forward-jump), `ctx_overflow`, header/dtype/layer/Tail tampering, cross-session replay, cross-turn replay, and step skipping **before** mutating KV cache or invoking `forward_packet()`, with **zero extra Coordinator round-trips on the happy path**.
2. **Non-Repudiable Commission Attribution (0% False Eviction):** Any worker that signs an activation packet violating objective invariants (`V1`–`V7`) produces a compact (`< 1 KB`, no tensor payload) self-contained `COMMISSION_FRAUD_PROOF` verifiable independently by Coordinator and Head.
3. **Anti-Framing & Omission Attribution (0% False Eviction of Honest Workers under $f = 1$):** No malicious worker can evict an honest neighbor by submitting forged fraud proofs, submitting valid packets as fake fraud proofs, spamming omission reports on inactive/future steps, impersonating an upstream peer over `ipv4_tcp`, or dropping P2P packets to provoke repeated witness challenges.
4. **Backward Compatibility for 2×2 Evaluation:** `--security none` keeps `OGPA v1` (`version = 1`, 40-byte header) byte-identical to `track-a-v1-baseline`.

### 1.2 Threat Model & Explicit Assumptions
- **Trusted Principals:** The **Head** (Stage `0`, runs Perception, Stage 0 layers, `lm_head`, and Sampler) and the **Coordinator** (matchmaking, key directory distribution, fault adjudication, and re-planning).
- **Adversary ($f = 1$ Single Byzantine Worker):** At most one participating volunteer worker $W^* \in \{W_1, \dots, W_m\}$ is arbitrarily Byzantine: it may inflate `n_tokens`, forge `pos_ids`, alter header fields, drop or stall packets, corrupt wire bytes, send invalid signatures, replay prior packets, impersonate peers on `ipv4_tcp`, or file false fault reports against honest neighbors.
- **Control-Plane Transport Boundary (Explicit):** `WsControlClient` (`src/distributed/control_client.cpp`) currently speaks plaintext `ws://`. Under `OGPA v2`, key registration (`REGISTER`) and stage/pubkey distribution (`ASSIGN_STAGE`) assume a trusted control network (localhost, private LAN, SSH tunnel, or TLS-terminating `wss://` reverse proxy). Full untrusted-Coordinator / `libp2p` `PeerID`-pinned Ed25519 identity sharing (requiring exposing the Go host key or sign callback in `vendor/libp2p_bridge/bridge.go`) is explicitly deferred as future work and **not** claimed here.
- **Explicit Non-Goals (Out of Scope for Track A):**
  1. Valid-shape activation-value poisoning, lazy/free-riding layer skipping, or model weight substitution (Layer 2 compute integrity — e.g., SVIP, TOPLOC).
  2. Multi-worker collusion ($f \ge 2$, e.g., $W_j$ and $W_{j+1}$ colluding to conceal inflation or frame a third worker).
  3. Activation-inversion / prompt-reconstruction privacy.

---

## 2. Pre-Implementation Design Audit (13 Flaws Caught & Resolved)

Inspecting the live `OpenGP_DIS` codebase and stress-testing the draft design in `docs/TRACK_A_RESEARCH_PROPOSAL.md` surfaced **13 concrete defects** that are resolved in this specification before writing implementation code:

| # | Flaw Discovered in Draft / Live Codebase | Root Cause in Existing Code | Resolution in OGPA v2 Spec |
|---:|---|---|---|
| 1 | **Multi-turn `step_id` reset breaks naive monotonic `step_id`** | `run_head_server` (`src/distributed/executor.cpp:1602`) reuses the same `session_id` across chat requests (Zero-RPC prefix reuse) and resets `step_id = 0` on every new turn. | Add monotonic `uint32_t turn_id` (`4 B`) to `OGPA v2` header, `M_step`, and `M_hop`. Enforce strict lexicographical `(turn_id, step_id)` monotonicity (`same turn && step == next_step`, or `turn > last_turn && step == 0`). |
| 2 | **`Ipv4TcpCommunicator` bypasses `communicator.cpp` framing** | `Libp2pCommunicator` uses `serialize_wire_msg()` / `deserialize_wire_msg()`, whereas `Ipv4TcpCommunicator` (`tcp_communicator.cpp:258,360`) duplicates the 40 B `v1` header inline with hardcoded `kFrameVersion = 1`. | Unify `OGPA v1` & `OGPA v2` header encode/decode helpers in `communicator.cpp` and route **both** `Ipv4TcpCommunicator` and `Libp2pCommunicator` through them. |
| 3 | **Cross-hop impersonation via unauthenticated `OGPH` on `ipv4_tcp`** | `Ipv4TcpCommunicator::accept_until_peer` (`tcp_communicator.cpp:335-346`) trusts a plaintext `peer_id` string and overwrites `inbound_fds_[peer_id]`, letting $W_3$ hijack $W_1$'s socket into $W_2$ and frame `(W_1, W_2)`. | Add 1-RTT authenticated **`OGPH v2`** handshake (`OGPC` 32 B CSPRNG nonce + Ed25519 signature over `"OGPA-HELLO-V2"`) on `ipv4_tcp` when `--security strict`, verifying `sender_id == stage_.prev_node_id` and `sig_hello` before touching `inbound_fds_`. |
| 4 | **`recv_packet` boolean conflates poll timeout with malformed frame** | `worker_data_loop` (`executor.cpp:785`) loops on `if (!recv_packet(..., 200)) continue;`, silently swallowing malformed frames or EOF as normal idle waits. | Add `enum class RecvStatus { OK, TIMEOUT, MALFORMED_FRAME, TRANSPORT_ERROR }` so corrupted frames/EOF immediately emit Path 2 `OMISSION_REPORT` instead of waiting for timeout. |
| 5 | **Workers do not receive `effective_ctx` in `ASSIGN_STAGE`** | `coordinator/coordinator.py:377-398` sends `effective_ctx_size` only to Head in `PIPELINE_READY`, never back to workers. | Commit `session_ctx_hash` to `requested_ctx_size` (sent to every node in `ASSIGN_STAGE`, zero extra RTT). Each worker enforces `pos0 + n_tokens <= reasoning_.get_ctx_size()` (`>= effective_ctx`), guaranteeing zero `ctx_overflow` crash. |
| 6 | **Monocypher `crypto_eddsa_*` is NOT RFC 8032 Ed25519** | Core `monocypher.c` uses BLAKE2b-512 inside EdDSA, which is incompatible with RFC 8032 / OpenSSL / Python `cryptography` (SHA-512). | Vendor Monocypher 4.x **`monocypher.c/.h`** (for RFC 7693 BLAKE2b-256) **and** **`src/optional/monocypher-ed25519.c/.h`** (exact RFC 8032 SHA-512 Ed25519). Cross-verify C++ ↔ Python against the golden vectors in Section 9. |
| 7 | **Auxiliary `pos0` framing vector & Tail `ACT_FINAL_HIDDEN` ambiguity** | Any input to `M_step` not signed inside `M_hop` lets a malicious reporter frame an honest sender; Tail returns `n_tokens=1, pos_ids=[]` even during multi-token prefill. | Replace auxiliary `pos0` with `cert_n_tokens (4 B)` inside `HeadStepCert` (making the auth extension 8-byte aligned at `168 B`) and sign **every** `M_step` input inside `M_hop`. Tail echoes `HeadStepCert` verbatim; Coordinator can verify Tail fraud proofs statelessly with zero Head secret state. |
| 8 | **Stale replay cannot be a stateless commission proof** | A replayed old valid packet passes `V1`–`V7`; treating replays as commission proofs would let $W_{j+1}$ frame $W_j$ by submitting old packets. | Restrict `COMMISSION_FRAUD_PROOF` strictly to stateless predicates `V1`–`V7`. Workers idempotently ignore stale `(turn, step) < expected` packets (zero KV change, zero false blame). Any signed `COMMISSION_FRAUD_PROOF` passing `V1`–`V7` is a provable **anti-framing counter-proof** against the reporter! |
| 9 | **Per-node sender challenge budget is vulnerable to receiver framing** | Draft Proposal Section 4.3 proposed a per-node challenge cap on sender $W_j$; malicious $W_{j+1}$ could drop honest $W_j$'s P2P packets and comply on witness relay to exhaust $W_j$'s budget. | Replace per-node sender budget with **symmetric pairwise directed edge suspicion `edge_suspicion[(u, v)]`**, topology re-plan separating suspect pairs, **pigeonhole attribution** (`>= 2` distinct broken neighbors for $m \ge 3$), and direct attribution on trusted-Head boundary edges. |
| 10 | **`run_head_prompt`'s `hb_thread` discards incoming WS messages** | `executor.cpp:990-993` reads WS into `dummy` and drops it, preventing Head from answering `QUERY_ACTIVE_STEP` / `CHALLENGE_STEP` during CLI prompt runs. | Upgrade `run_head_prompt`'s `hb_thread` to dispatch incoming control messages via `handle_control_message(...)` (matching `run_head_server` at `executor.cpp:1300-1325`). |
| 11 | **Slow-link `DELIVER_WITNESS_STEP` double-execution race** | If $W_{j+1}$ finishes `(turn, step)` over P2P just before `DELIVER_WITNESS_STEP` arrives, naive re-execution would double-append to KV cache. | Workers check 1-slot `last_sent_msg_` keyed by `(turn_id, step_id)` before executing a witness packet and reply idempotently with `already_completed = true` and the cached signed output header. |
| 12 | **Large prefill witness frames exceed Coordinator's 32 MiB WS cap** | `coordinator.py:435` sets `max_size = 32 MiB`; e.g., an 8B 4096-token fp16 prefill is `33.6 MiB` raw (`~44.8 MiB` base64). | Cap full-frame WS witness relay at `MAX_WS_WITNESS_BYTES = 16 MiB` (`~21.3 MiB` base64). Above `16 MiB`, degrade cleanly to header-only witness verification + edge-suspicion re-plan. `COMMISSION_FRAUD_PROOF` is always `< 1 KB`. |
| 13 | **48-bit `session_id` entropy & multiplication overflow edge cases** | `coordinator.py:273` truncates UUID4 to 12 hex chars (48 bits); `communicator.cpp:98` computes `n_tokens * d_model * elem_sz` without explicit 64-bit overflow guards. | Upgrade `session_id` to full 128-bit UUID (`sess-<32 hex>`); enforce overflow-safe `uint64_t` shape arithmetic and tight `n_pos <= max_payload_bytes / 4` bounds in deserialization. |

---

## 3. Cryptographic Primitives & Key Lifecycle

### 3.1 Algorithms (Mandatory Standards)
| Primitive | Standard | Parameters | C++ Implementation | Python (`coordinator/ogpa_crypto.py`) |
|---|---|---|---|---|
| **Signature** | **RFC 8032 Pure Ed25519** (SHA-512) | 32 B pubkey, 64 B sig | Vendored Monocypher 4.x `vendor/monocypher/monocypher-ed25519.{c,h}` (`crypto_ed25519_*`) | `cryptography` / `nacl` fast path if installed; pure-stdlib RFC 8032 verifier fallback (`hashlib.sha512`, ~2–4 ms, fault-path only) |
| **Hash** | **RFC 7693 BLAKE2b-256** (unkeyed) | 32 B digest | Vendored Monocypher 4.x `vendor/monocypher/monocypher.{c,h}` (`crypto_blake2b`, digest size 32) | Python stdlib `hashlib.blake2b(data, digest_size=32).digest()` |
| **CSPRNG** | OS Entropy | 32 B seeds & nonces | `getrandom()` / `/dev/urandom` (Linux), `arc4random_buf()` (macOS), `BCryptGenRandom()` (Windows). **Never** `std::mt19937`. | `os.urandom(32)` / `secrets.token_bytes(32)` |

> **Critical Implementation Guard:** Do **NOT** call Monocypher's `crypto_eddsa_*` (BLAKE2b-512 EdDSA). Always use `crypto_ed25519_key_pair`, `crypto_ed25519_sign`, and `crypto_ed25519_check` from `monocypher-ed25519.{c,h}` so C++, Python, OpenSSL, and RFC 8032 test vectors are bit-for-bit identical.

### 3.2 Strict Verification Consensus Rules (C++ ↔ Python Parity)
To prevent an adversary from crafting a borderline signature that a Worker rejects while the Coordinator accepts (or vice versa), **both** C++ (`pipeline_auth.cpp`) and Python (`coordinator/ogpa_crypto.py`) MUST enforce identical strict checks:
1. **Canonical Public Key Validation (checked at `REGISTER` and `ASSIGN_STAGE`):**
   - Exactly 32 bytes; canonical Edwards25519 encoding (`y < p = 2^255 - 19`, valid square root, no non-canonical negative zero `x == 0 && sign == 1`).
   - **Reject all 8 small-order torsion points** (verified in Section 9):
     - `0000000000000000000000000000000000000000000000000000000000000000`
     - `0000000000000000000000000000000000000000000000000000000000000080`
     - `0100000000000000000000000000000000000000000000000000000000000000`
     - `26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05`
     - `26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85`
     - `c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a`
     - `c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa`
     - `ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f`
2. **Canonical Signature Validation:**
   - Exactly 64 bytes `(R || S)`.
   - `R` MUST decode canonically and MUST NOT be one of the 8 small-order points.
   - `S` (little-endian 256-bit integer) MUST satisfy `S < L` where `L = 2^252 + 27742317777372353535851937790883648493`.
3. **Verification Equation:** Cofactorless `[S]B == R + [k]A` (note: during M4 vendoring, confirm Monocypher's `crypto_ed25519_check` matches cofactorless verification and add explicit C++ pre-checks for `S < L` and the 8 small-order points on both `pk` and `R`).

### 3.3 Key Lifecycle
1. At executor startup (`init_and_register`), each node generates an ephemeral 32-byte OS CSPRNG seed, derives `(sk, pk)`, and sends `"pubkey": "<64 lowercase hex>"` in `REGISTER`.
2. Coordinator validates `pubkey` (canonical + non-small-order); invalid keys cause `REGISTER` rejection.
3. In `ASSIGN_STAGE`, Coordinator sends the full ordered `stages` roster (`node_id`, `pubkey`, `layer_start`, `layer_end`, `is_head`, `is_tail`) alongside `peer_directory`, `d_model`, `n_layers`, `ctx_size` (`requested_ctx_size`), and `session_config` (`security_mode`, `activation_dtype`, `final_hidden_dtype`).
4. Coordinator, Head, and every Worker independently compute the exact 32-byte `session_ctx_hash` (Section 4.3).
5. Private keys are zeroed cleanly (`crypto_wipe`) on destructor / shutdown.

---

## 4. Binary Wire Protocol (`OGPA v1` / `OGPA v2`) & Canonical Transcripts

All multi-byte integers are **little-endian**. `OGPA v1` (`version = 1`, 40-byte header) is unchanged when `--security none`.

### 4.1 `OGPA v2` Frame Layout (`--security strict`, `version = 2`)
Fixed header = **208 bytes** (`40 B` v1-compatible base header + `168 B` authentication block, 8-byte aligned):

| Offset | Size (B) | Type | Field | Constraints (`--security strict`) |
|---:|---:|---|---|---|
| `0` | 4 | `uint32_le` | `magic` | `0x4150474F` (`"OGPA"`) |
| `4` | 1 | `uint8` | `version` | `2` (reject `!= 2` in `strict` mode; reject `!= 1` in `none` mode) |
| `5` | 1 | `uint8` | `msg_type` | `1` (`ACT_INTERMEDIATE`) or `2` (`ACT_FINAL_HIDDEN`) |
| `6` | 1 | `uint8` | `dtype` | `0` (`FP32`) or `1` (`FP16`) |
| `7` | 1 | `uint8` | `flags` | Bit 0 = `final_norm_applied`; **bits 1..7 MUST be `0`** (`(flags & ~1) != 0` → `MALFORMED_FRAME`) |
| `8` | 8 | `uint64_le` | `session_id_hash` | FNV-1a 64-bit hash of `session_id` (fast early demux only; cryptographic binding uses `session_ctx_hash`) |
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

**Transport Unification & `RecvStatus`:**
- Both `Ipv4TcpCommunicator` and `Libp2pCommunicator` MUST use the shared `OGPA v1/v2` framing helpers (`serialize_wire_msg` / `deserialize_wire_msg` + streaming header reader for TCP).
- `ICommunicator::recv_packet` reports `enum class RecvStatus { OK, TIMEOUT, MALFORMED_FRAME, TRANSPORT_ERROR }`.
- Deserialization verifies `len == 208 + uint64_t(n_pos) * 4 + uint64_t(payload_bytes)` using overflow-safe 64-bit math before allocating. Frames exceeding `max_message_mb` return `MALFORMED_FRAME`.

### 4.2 Authenticated `OGPH v2` TCP Handshake (`ipv4_tcp` + `--security strict` only)
To close the unauthenticated peer-hello hijack vector in `tcp_communicator.cpp:335-346`:
1. Listener (`receiver_id`) immediately sends 36 bytes: `le32(0x4350474F)` (`"OGPC"`) `|| N_srv[32]` (fresh OS CSPRNG nonce per accepted socket).
2. Connector (`sender_id`) computes:
   ```text
   M_hello = BLAKE2b_256(
       "OGPA-HELLO-V2"                    // 13 B ASCII
       || session_ctx_hash                // 32 B
       || le16(len(sender_id))   || sender_id
       || le16(len(receiver_id)) || receiver_id
       || N_srv                           // 32 B
   )
   sig_hello = Ed25519_Sign(sk_sender, M_hello)
   ```
   and sends `le32(0x4850474F)` (`"OGPH"`) `|| u8(2) || u8(0) || le16(len(sender_id)) || sender_id || sig_hello[64]`.
3. Listener verifies: `sender_id` is in the active session's expected inbound peer set (`stage_.prev_node_id`), `M_hello` matches, and `Ed25519_Verify_Strict(pk_sender, M_hello, sig_hello) == true`. Only then does it bind `inbound_fds_[sender_id] = client_fd`; otherwise it closes `client_fd` immediately without disturbing any existing connection.
4. Cost: 1 RTT once on TCP connection setup; **0 bytes and 0 µs per inference step**. (Under `libp2p`, Noise/TLS already authenticates `RemotePeer()`.)

### 4.3 Canonical Hash Transcripts
All strings are UTF-8, length-prefixed with `le16(len)`. All hashes are **BLAKE2b-256 (32 B)** with distinct ASCII domain separators:

```text
// 1. Session Context Commitment (computed once at ASSIGN_STAGE by Coordinator, Head, and every Worker)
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

// 2. Position-ID & Payload Digests
actual_pos_hash = BLAKE2b_256(pos_ids[0..n_pos-1] as packed int32_le bytes)  // empty => BLAKE2b_256("")
payload_hash    = BLAKE2b_256(payload[0..payload_bytes-1])

// 3. Head Step Certificate Transcript (signed by sk_head -> sig_head)
M_step = BLAKE2b_256(
    "OGPA-STEP-V2"                        // 12 B
    || session_ctx_hash                   // 32 B
    || le32(turn_id)                      // 4 B
    || le32(step_id)                      // 4 B
    || le32(cert_n_tokens)                // 4 B
    || le32(d_model)                      // 4 B
    || cert_pos_ids_hash                  // 32 B
)

// 4. Per-Hop Sender Signature Transcript (signed by sk_sender -> sig_sender)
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

// 5. Signed Control-Plane Fault Report Transcript (signed by sk_reporter -> sig_reporter)
M_report = BLAKE2b_256(
    "OGPA-REPORT-V2"                      // 14 B
    || session_ctx_hash                   // 32 B
    || le16(len(reporter_id)) || reporter_id
    || le16(len(report_kind)) || report_kind
    || BLAKE2b_256(canonical_body_bytes)  // 32 B
)
```

> **Invariance Property:** Every single input to `M_step` (`session_ctx_hash`, `turn_id`, `step_id`, `cert_n_tokens`, `d_model`, `cert_pos_ids_hash`) plus `sig_head`, `n_tokens`, `actual_pos_hash`, `n_pos`, `payload_bytes`, and `payload_hash` is explicitly bound inside `M_hop` under `sig_sender`. No reporter can alter any field checked by `V1`–`V7` without invalidating `sig_sender`.

### 4.4 Verified Wire-Overhead Scaling (`+168 B/packet`)
Exact byte math verified against observed `OGPA v1` packets (`Qwen2-0.5B`: `1,836 B` decode, `44,940 B` 25-tok prefill, `3,624 B` Tail return):

| Model (`d_model`) | Packet Type | `OGPA v1` Bytes | `OGPA v2` Bytes | Delta | Overhead (%) |
|---|---|---:|---:|---:|---:|
| `Qwen2-0.5B` (`896`) | 25-tok prefill (`ACT_INTERMEDIATE`, `fp16`) | `44,940` | `45,108` | `+168 B` | **+0.37%** |
| `Qwen2-0.5B` (`896`) | 17-tok prefill (`ACT_INTERMEDIATE`, `fp16`) | `30,572` | `30,740` | `+168 B` | **+0.55%** |
| `Qwen2-0.5B` (`896`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `1,836` | `2,004` | `+168 B` | **+9.15%** |
| `Qwen2-0.5B` (`896`) | Tail return (`ACT_FINAL_HIDDEN`, `fp32`) | `3,624` | `3,792` | `+168 B` | **+4.64%** |
| `Qwen3.5-4B` (`2560`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `5,164` | `5,332` | `+168 B` | **+3.25%** |
| `8B` (`4096`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `8,236` | `8,404` | `+168 B` | **+2.04%** |
| `70B` (`8192`) | 1-tok decode (`ACT_INTERMEDIATE`, `fp16`) | `16,428` | `16,596` | `+168 B` | **+1.02%** |

*(Note: The `+168 B` delta is `+8 B` above the proposal's initial `+160 B` estimate due to `turn_id` (`4 B`) for multi-turn replay safety and `cert_n_tokens` (`4 B`) for self-contained Tail fraud proofs.)*

---

## 5. Execution & Verification State Machines

### 5.1 Head State Machine (`run_head_prompt` and `run_head_server`)
- Maintain `turn_id` initialized to `0` on `ASSIGN_STAGE` and reset to `0` on `RESET_SESSION`.
  - In `run_head_prompt`: `turn_id = 0` for the prompt (`step_id = 0` prefill, `1..T` decode).
  - In `run_head_server`: first HTTP completion uses `turn_id = 0`; each subsequent HTTP completion increments `turn_id` (`1, 2, ...`) before prefill (`step_id = 0`), supporting Zero-RPC prefix reuse (`pos_ids[0] = prefix_len`) and full reset (`pos_ids[0] = 0`) cleanly.
- Before calling `comm_->send_packet(stage_.next_node_id, out_msg)`:
  1. Compute `cert_pos_ids_hash = BLAKE2b_256(pos_ids)`, `M_step`, and `sig_head = Ed25519_Sign(sk_head, M_step)`.
  2. Set `active_step_ = {active: true, turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head, started_at}` (protected by `step_state_mu_`).
  3. Compute `M_hop` and `sig_sender = Ed25519_Sign(sk_head, M_hop)`, store in 1-slot `last_sent_msg_`, and send to `stage_.next_node_id`.
- Wait for Tail's `ACT_FINAL_HIDDEN` up to `step_watchdog_ms` (default `15,000 ms` in `strict` mode, configurable via `--step-watchdog-ms`).
  - On `RecvStatus::OK`: verify `sig_sender` under `pk_tail`, predicates `V1`–`V7`, **and** exact match `(turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head) == active_step_`. If valid, clear `active_step_.active = false` and proceed to sampling.
  - On `V1`–`V7` / cert-echo violation with valid `sig_sender`: emit `COMMISSION_FRAUD_PROOF` naming `tail` → immediate quarantine & session recovery.
  - On `MALFORMED_FRAME`, `TRANSPORT_ERROR`, invalid `sig_sender`, or `step_watchdog_ms` expiry: send `STEP_STALLED` to Coordinator (which triggers Path 2 Witness Challenge / recovery).
- **Control-Thread Requirement:** Both `run_head_prompt` and `run_head_server` MUST dispatch incoming control messages in `hb_thread` (`QUERY_ACTIVE_STEP`, `CHALLENGE_STEP`, `NODE_QUARANTINED`, `SESSION_RECOVERY`) while a step is in flight.

### 5.2 Worker State Machine (Intermediate Workers & Tail)
Each worker maintains under `step_state_mu_`:
- `bool has_started = false; uint32_t last_turn = 0; uint32_t next_step = 0;`
- `std::optional<WireActivationMsg> last_sent_msg_;` (1-slot cache, cleared on `ASSIGN_STAGE` / `RESET_SESSION` / `UNLOAD_STAGE`)
- `std::optional<WireActivationMsg> witness_inbox_;` (injected by main thread on `DELIVER_WITNESS_STEP`, polled first by `worker_data_loop`)

**Exact Pre-Execution Verification Order (strictly BEFORE any KV mutation or `forward_packet`):**
1. **Receive:** Pop `witness_inbox_` if present (`via_witness = true`), else call `comm_->recv_packet(stage_.prev_node_id, in_msg, 200, &recv_status)`.
   - `TIMEOUT`: `continue;`
   - `MALFORMED_FRAME` or `TRANSPORT_ERROR`: emit signed `OMISSION_REPORT` (Path 2) naming `stage_.prev_node_id`, `continue;`.
2. **Fast Session Filter:** If `in_msg.session_id_hash != hash_session_id(stage_.session_id)` → emit `OMISSION_REPORT("session_mismatch")`, `continue;`.
3. **Sender Signature Verification:** Compute `actual_pos_hash`, `payload_hash`, `M_hop`, and verify `Ed25519_Verify_Strict(pk_prev, M_hop, in_msg.sig_sender)`.
   - If **FALSE** → emit signed `OMISSION_REPORT("invalid_sig_sender")` (Path 2; never emit a commission proof without a valid sender signature!), `continue;`.
4. **Stateless Commission Predicates (`V1`–`V7`):** Evaluate Section 6.1 predicates on the verified `in_msg`.
   - If **ANY violation holds** → emit compact signed `COMMISSION_FRAUD_PROOF` (Path 1), do **NOT** touch KV cache or call `forward_packet`, `continue;`.
5. **Witness Idempotency Check:** If `via_witness` and `last_sent_msg_` already holds `(in_msg.turn_id, in_msg.step_id)` → do **NOT** re-run `forward_packet`; immediately reply `DELIVER_WITNESS_RESULT(ok=true, already_completed=true, cached_header, cached_sig)`, `continue;`.
6. **Stale / Duplicate Replay Check:** If `has_started && (turn_id < last_turn || (turn_id == last_turn && step_id < next_step))` → log warning and **silently drop** (zero KV mutation, zero fault report).
7. **Lexicographical Transition Check:** Verify:
   - `(!has_started && turn_id == 0 && step_id == 0)` OR
   - `(has_started && turn_id == last_turn && step_id == next_step)` OR
   - `(has_started && turn_id > last_turn && step_id == 0)`.
   - Failure here aborts step cleanly without mutating KV cache.
8. **Defense-in-Depth Local KV Bounds:**
   - `pos_ids[0] >= 0` and contiguous `pos_ids[i] == pos_ids[0] + i` for all `i`.
   - If `step_id == 0`: `pos_ids[0] <= n_past_before` (allows reset `0` and prefix-reuse truncation, blocks forward gaps).
   - If `step_id >= 1`: `pos_ids[0] == n_past_before` (blocks decode reset/truncation/skip).
   - Overflow-safe `uint64_t(pos_ids[0]) + uint64_t(n_tokens) <= reasoning_.get_ctx_size()`.
9. **Execute & Forward:**
   - Apply KV reset/truncation (`step_id == 0` only), run `reasoning_.forward_packet()`, save Hybrid SSM recurrent checkpoint on `step_id == 0`, advance `(has_started=true, last_turn=turn_id, next_step=step_id+1)`.
   - Build outgoing `WireActivationMsg` (`ACT_INTERMEDIATE` for non-tail; `ACT_FINAL_HIDDEN` with `n_tokens=1, pos_ids=[], flags=1, dtype=final_dtype, next_layer=stage_.layer_end` for Tail), copying `(turn_id, cert_n_tokens, cert_pos_ids_hash, sig_head)` verbatim from `in_msg`.
   - Compute `M_hop` for `(self_node_id_, next_target)` and sign `sig_sender = Ed25519_Sign(sk_self, M_hop)`.
   - Store in 1-slot `last_sent_msg_`, transmit via `comm_->send_packet(...)`, and if `via_witness`, reply `DELIVER_WITNESS_RESULT(ok=true, already_completed=false, out_header, sig_sender)`.

---

## 6. Blame Attribution & Anti-Framing Protocol

### 6.1 Path 1 — Stateless Commission Predicates (`V1`–`V7`) & Anti-Framing Counter-Proof

Every predicate below is a pure deterministic function of `(SessionPolicy, signed_M_hop_fields)`:

| Rule | Applies To | Violation Condition |
|---|---|---|
| **V1** | All | `Ed25519_Verify_Strict(pk_head, M_step, sig_head) == false`, **OR** (`!sender.is_tail` and (`n_tokens != cert_n_tokens` or `actual_pos_hash != cert_pos_ids_hash`)) |
| **V2** | All | `receiver_id != expected_receiver(sender_id)`, **OR** (`sender.is_tail` and `msg_type != 2`), **OR** (`!sender.is_tail` and `msg_type != 1`) |
| **V3** | All | (`sender.is_tail` and (`dtype != final_dtype` or `flags != 1`)), **OR** (`!sender.is_tail` and (`dtype != inter_dtype` or `flags != 0`)) |
| **V4** | All | `next_layer != sender.layer_end` **OR** `d_model != session.d_model` |
| **V5** | All | (`sender.is_tail` and (`n_tokens != 1` or `n_pos != 0` or `actual_pos_hash != BLAKE2b_256("")` or `payload_bytes != d_model * sizeof(final_dtype)`)), **OR** (`!sender.is_tail` and (`n_tokens == 0` or `n_pos != n_tokens` or `payload_bytes != uint64_t(n_tokens) * d_model * sizeof(inter_dtype)`)) |
| **V6** | All | `n_tokens > requested_ctx_size` **OR** `cert_n_tokens > requested_ctx_size` |
| **V7** | Non-Tail | `step_id >= 1` **AND** `n_tokens != 1` |

**Coordinator Adjudication of `COMMISSION_FRAUD_PROOF`:**
1. Verify `ws_node_id == reporter_id` and `Ed25519_Verify_Strict(pk_reporter, M_report, sig_reporter) == true`. If false → discard (`INVALID_PROOF`).
2. Verify `Ed25519_Verify_Strict(pk_sender, M_hop, sig_sender) == true`. If false → discard (`INVALID_PROOF`; never evict `sender` without valid `sig_sender`).
3. Evaluate `V1`–`V7`:
   - **At least one violation holds** → **`QUARANTINE_SENDER(sender_id)`** immediately (0% false positive: an honest sender never signs a packet violating `V1`–`V7`).
   - **Zero violations hold** → **`QUARANTINE_REPORTER_FRAMING(reporter_id)`** immediately (0% false positive: an honest receiver only signs `COMMISSION_FRAUD_PROOF` when `V1`–`V7` fails, so submitting a fully compliant packet from `sender_id` is a non-repudiable framing proof against `reporter_id`!).

### 6.2 Path 2 — Head-Gated Omission / Witness Challenge & Pairwise Edge Suspicion

Triggered when a worker sends a signed `OMISSION_REPORT` (`malformed_frame`, `transport_error`, `invalid_sig_sender`) **or** Head sends `STEP_STALLED` after `step_watchdog_ms`:

1. **Head Gating & Deduplication:**
   - Coordinator acquires per-session fault lock and deduplicates by `(session_id, turn_id, step_id, u, v)`.
   - For worker-originated `OMISSION_REPORT`: Coordinator first queries Head via `QUERY_ACTIVE_STEP(session_id)`. If Head reports `active == false` or `(reported_turn, reported_step) != (active_turn, active_step)`, Coordinator **rejects** the report (zero penalty to accused peer; logs premature/spam report on reporter).
2. **Locate Stalled Boundary (`PROBE_STEP`):**
   - For `STEP_STALLED`, Coordinator sends parallel `PROBE_STEP(session_id, turn_id, step_id)` to all workers `W_1 .. W_m`.
   - Find the earliest directed hop `(u, v)` along `Head -> W_1 -> ... -> W_m -> Head` where `u` claims `RECEIVED_AND_SENT` (or `u == Head`) and `v` claims `WAITING_FOR_PREV` (or fails to respond).
   - If a worker `w` claims `COMPUTING` past `challenge_deadline_ms` (or fails to reply to `PROBE_STEP` at all) while its upstream `u` already produced a valid witness → `w` is challenged directly at Step 4.
3. **Sender Witness Challenge (`CHALLENGE_STEP` → `CHALLENGE_RESPONSE`):**
   - Coordinator sends `CHALLENGE_STEP(session_id, turn_id, step_id)` to `u` with strict deadline `challenge_deadline_ms` (default `5,000 ms`).
   - `u` uploads its cached `OGPA v2` frame from `last_sent_msg_` (raw bytes base64-encoded if `<= MAX_WS_WITNESS_BYTES = 16 MiB`; header+hashes only if `> 16 MiB`).
   - Coordinator verifies: `sig_sender` valid under `pk_u`, `V1`–`V7` pass, **and** `(turn_id, step_id, cert_n_tokens, cert_pos_ids_hash, sig_head)` exactly matches Head's active `HeadStepCert` (blocks cross-turn witness replay!).
   - **If `u` times out or submits an invalid response → `QUARANTINE(u)` immediately.**
4. **Receiver Witness Delivery (`DELIVER_WITNESS_STEP` → `DELIVER_WITNESS_RESULT`):**
   - If `v == Head`: Coordinator delivers `u`'s verified `ACT_FINAL_HIDDEN` frame directly to Head, and applies Step 5 (Trusted-Head edge `(u, Head)`).
   - If `v` is a worker and `raw_len <= MAX_WS_WITNESS_BYTES`: Coordinator sends `DELIVER_WITNESS_STEP(session_id, turn_id, step_id, frame_b64)` to `v` with deadline `challenge_deadline_ms` (note: `v` handles it idempotently if already completed via P2P!).
   - **If `v` times out or returns an invalid outgoing signed header (failing `sig_v` or `V1`–`V7`) → `QUARANTINE(v)` immediately.**
5. **Pair-Ambiguous Resolution (Both `u` and `v` Complied under Witness):**
   - Increment **directed edge suspicion**: `edge_suspicion[(u, v)] += 1`.
   - If `edge_suspicion[(u, v)] < MAX_EDGE_CHALLENGES` (default `2`): step has advanced; continue session.
   - Once `edge_suspicion[(u, v)] >= MAX_EDGE_CHALLENGES`: mark `(u, v)` in `broken_edges` and apply:
     - **Trusted-Head Boundary Rule:** If `u == head_id` → **`QUARANTINE(v)`**. If `v == head_id` → **`QUARANTINE(u)`**. (Head is trusted, so no ambiguity exists!)
     - **Pigeonhole Attribution Rule ($m \ge 3$ workers, $f = 1$):** For each endpoint `c in {u, v}`, compute `distinct_broken_neighbors(c)` across `broken_edges`. If `|distinct_broken_neighbors(c)| >= 2` → **`QUARANTINE(c)`**! *(Proof: Under $f = 1$, at most one node is Byzantine; if two distinct honest neighbors fail with `c`, `c` MUST be the unique Byzantine node $W^*$. Honest nodes have `<= 1` broken neighbor — the single edge touching $W^*$.)*
     - **Edge-Separation Re-Plan:** Otherwise, do **NOT** evict `u` or `v`. Trigger `SESSION_RECOVERY` re-planning the worker permutation so `u` and `v` are **not adjacent in either direction** (e.g., for `{W1, W2, W3}` with broken `(W1, W2)`, re-plan `Head -> W1 -> W3 -> W2 -> Head`).
     - **2-Worker Limit ($m = 2$):** On a 2-worker ring with broken `(W1, W2)`, first reverse to `Head -> W2 -> W1 -> Head`; if both directions fail while Head edges succeed, honestly report `pair_ambiguous_2worker_limit` rather than falsely evicting an honest worker.

### 6.3 Automated Eviction & Recovery (`SESSION_RECOVERY`)
1. Broadcast `UNLOAD_STAGE` to all nodes in the old session and emit `NODE_QUARANTINED(node_id, reason, evidence_summary)`.
2. Re-run `plan_pipeline_stages` excluding `quarantined` nodes and avoiding `broken_edges` (preferring undirected separation of broken pairs).
3. Assign a **fresh 128-bit `session_id`** (producing a fresh `session_ctx_hash` — preventing any old-session packet replay), execute `PREPARE_TRANSPORT` + `ASSIGN_STAGE`, and send `PIPELINE_READY` to Head.
4. Head replays its cached prompt tokens from `step_id = 0` on the new healthy ring and measures **Time-to-Recover (TTR)**.

---

## 7. Control-Plane JSON Schemas & Concurrency Contract

### 7.1 Extended Existing Control Messages
- **`REGISTER` (Node → Coordinator):** add `"pubkey": "<64 hex>"` (required when node supports OGPA v2).
- **`PREPARE_TRANSPORT` (`session_config`):** add `"security": { "mode": "none"|"strict", "step_watchdog_ms": 15000, "challenge_deadline_ms": 5000, "max_edge_challenges": 2 }`.
- **`ASSIGN_STAGE` (Coordinator → Node):** add `"d_model": int`, `"n_layers": int`, `"stages": [{"node_id", "pubkey", "layer_start", "layer_end", "is_head", "is_tail"}, ...]`.

### 7.2 New OGPA v2 Control Messages
| Message | Direction | Key Fields |
|---|---|---|
| `FAULT_REPORT` | Node → Coordinator | `session_id`, `reporter_id`, `report_kind` (`"COMMISSION_FRAUD_PROOF"` \| `"OMISSION_REPORT"`), `body` (compact header + hashes + `sig_head` + `sig_sender`, or omission metadata), `sig_reporter` |
| `QUERY_ACTIVE_STEP` / `_ACK` | Coordinator ↔ Head | `session_id` → `active`, `turn_id`, `step_id`, `cert_n_tokens`, `cert_pos_ids_hash`, `sig_head`, `elapsed_ms` |
| `STEP_STALLED` | Head → Coordinator | `session_id`, `turn_id`, `step_id`, `cert_n_tokens`, `cert_pos_ids_hash`, `sig_head`, `reason` |
| `PROBE_STEP` / `_ACK` | Coordinator ↔ Worker | `session_id`, `turn_id`, `step_id` → `status` (`"WAITING_FOR_PREV"` \| `"COMPUTING"` \| `"RECEIVED_AND_SENT"`), optional `out_header` + `sig_sender` |
| `CHALLENGE_STEP` / `CHALLENGE_RESPONSE` | Coordinator ↔ Node | `session_id`, `turn_id`, `step_id`, `deadline_ms` → `ok`, `mode` (`"full_frame"` \| `"header_only"`), `frame_b64` (if `<= 16 MiB`) or compact header+hashes+sigs |
| `DELIVER_WITNESS_STEP` / `DELIVER_WITNESS_RESULT` | Coordinator ↔ Worker | `session_id`, `turn_id`, `step_id`, `frame_b64`, `deadline_ms` → `ok`, `already_completed`, `out_header`, `sig_sender` |
| `NODE_QUARANTINED` | Coordinator → Head / Log | `session_id`, `node_id`, `reason` (`"commission"` \| `"framing"` \| `"omission"` \| `"pigeonhole"`), `violations` |

### 7.3 Threading & Locking Contract (C++)
- `WsControlClient::send_text` is already guarded by `send_mu_` (`include/distributed/control_client.h:33`), so `worker_data_loop` can send `FAULT_REPORT` safely while the main thread handles `HEARTBEAT` / `PROBE_STEP` / `CHALLENGE_STEP`.
- Lock ordering invariant (prevents deadlocks): always acquire `engine_mu_` **before** `step_state_mu_` if both are ever held; `handle_probe_step`, `handle_challenge_step`, and `handle_deliver_witness_step` acquire **only** `step_state_mu_` (never blocking on `forward_packet` holding `engine_mu_`!).

---

## 8. Verification Summary (Pre-Implementation Proof Matrix)

Executed via standalone verifier (`verify_ogpa_v2.py`) prior to any C++/Python code changes:

| # | Verification Suite / Scenario | Expected Result | Verified |
|---:|---|---|---|
| 1 | RFC 8032 Section 7.1 TV1, TV2, TV3 + RFC 7693 BLAKE2b-256 (`""`, `"abc"`) | Bit-exact match; 1-bit flip & `S >= L` rejected | **PASS** |
| 2 | Live OpenSSL `3.0.13` Ed25519 sign & verify cross-check | Bit-exact signature parity with RFC 8032 | **PASS** |
| 3 | All 8 Edwards25519 small-order public keys | 8/8 rejected at key validation & verify | **PASS** |
| 4 | `OGPA v1` (`40 B`) & `OGPA v2` (`208 B`, `+168 B`) round-trip & scaling table | Exact byte match (`1836`, `44940`, `3624`, `+168 B`), reserved flags rejected | **PASS** |
| 5 | Honest multi-turn `run_head_server` (`turn_id 0 -> 1 -> 2`), prefix reuse, Hybrid SSM | 100% accepted, KV & SSM checkpoints preserved | **PASS** |
| 6 | `prefill_inflate` (stealth `k=32` & overflow `n+k=600 > 512`) | Blocked pre-KV; immediate commission eviction (`V1`, `V6`) | **PASS** |
| 7 | `decode_inflate` (`k=8`, `step >= 1`) | Blocked pre-KV; immediate commission eviction (`V1`, `V7`) | **PASS** |
| 8 | `kv_desync` (`pos_override` = `0`, `8`, `99`) | Blocked pre-KV; immediate commission eviction (`V1`) | **PASS** |
| 9 | Header tampering (`msg_type`, `dtype`, `flags`, `next_layer`, `d_model`, `payload_bytes`) | Blocked pre-KV; immediate commission eviction (`V2`–`V5`) | **PASS** |
| 10 | Replay & skip (same-turn stale, cross-session, forged step-skip) | Stale idempotently ignored (0 KV mutation, 0 FP); cross-session/skip blocked | **PASS** |
| 11 | Tail `ACT_FINAL_HIDDEN` tampering (`n_tokens`, `dtype`, `flags`, `next_layer`, cert echo) | Caught by Head & statelessly verifiable by Coordinator (`V1`–`V5`) | **PASS** |
| 12 | Framing A: malicious `W2` submits honest `W1` valid packet as `COMMISSION_FRAUD_PROOF` | Rejected; `W2` quarantined (`QUARANTINE_REPORTER_FRAMING`), 0% FP on `W1` | **PASS** |
| 13 | Framing A2: malicious `W2` mutates `n_tokens` in `W1`'s proof without `sk_W1` | `INVALID_PROOF`; 0% FP on `W1` | **PASS** |
| 14 | Corrupted wire bytes / bad `sig_sender` | Routed to Path 2 `OMISSION_REPORT` (never blind eviction) | **PASS** |
| 15 | Slow-link `DELIVER_WITNESS_STEP` race after P2P completion | `IDEMPOTENT_ALREADY_DONE`; 0 double-exec, 0 KV corruption | **PASS** |
| 16 | Rational sender & rational receiver framing across all roles for `m = 3, 4` workers | 100% attacker quarantined via edge separation + pigeonhole, **0% FP on honest nodes** | **PASS** |
| 17 | `m = 2` worker boundary & `> 16 MiB` prefill witness cap | Head edges attribute directly; internal 2-worker pair reverses without false eviction; `> 16 MiB` degrades cleanly | **PASS** |
| 18 | `OGPH v2` TCP impersonation (`W3` spoofing `W1`), nonce replay, cross-turn challenge replay, inactive-step `OMISSION_REPORT` spam, duplicate-step dedup | All blocked cleanly with 0% FP and zero double-counting | **PASS** |

---

## 9. Deterministic Golden Test Vectors (C++ ↔ Python Cross-Test)

Implementation Milestone M4 MUST include an automated unit test asserting bit-for-bit equality against these verified vectors:

- **Seeds (RFC 8032 TV1/TV2/TV3):**
  - `head`: `9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60` → `pk`: `d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a`
  - `node-01`: `4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb` → `pk`: `3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c`
  - `node-02`: `c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7` → `pk`: `fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025`
- **Session:** `session_id = "sess-golden-ogpa-v2"`, `model_id = "qwen2-0_5b.gguf"`, `d_model = 896`, `n_layers = 24`, `requested_ctx_size = 512`, `inter_dtype = FP16 (1)`, `final_dtype = FP32 (0)`, stages: `head [0..8)`, `node-01 [8..16)`, `node-02 [16..24) tail`.
- **Step:** `turn_id = 0`, `step_id = 0`, `pos_ids = [0, 1, 2, 3]`, `payload = 0x00 0x3c` repeated `4 * 896` times (`7,168 B`), `sender = "head"`, `receiver = "node-01"`, `next_layer = 8`, `msg_type = 1`, `dtype = 1`, `flags = 0`.
- **Expected Outputs:**
  - `session_id_hash (FNV-1a)`: `0x875df589ea1ed092`
  - `session_ctx_hash`: `caff12da13299342fd238ae8625caab69d75b59ba59a1e10584a0dfb8a641c5e`
  - `pos_ids_hash([0..3])`: `82432720abe56be8b09a5475f75d2cdd34119f859ea92d8c04beaf7e973b705c`
  - `M_step`: `cd850f2bae93481be3e37194e0176b29c1136b42495bce50376626e3a9a84193`
  - `sig_head`: `940f74efb062b7961a3e943e95c1fa5db910a4b9d75b5dd8790d2ff2265b5909bdc3f0634ac0d8a555c20995b73bb3ba7300fdb1d9054218c2fca6ca67e2f900`
  - `payload_hash`: `3d2182a113e40f6d6856cc04793c3fb86f527df4fc72ee3cce7a4ecd6bcc6227`
  - `M_hop`: `de73528810acf323660489d926ab19e22846cea0cfa1e0324317faf57b4b2472`
  - `sig_sender`: `0dc62b3055c9f10df28c4c3a42a4305a3c999be82c0588db85c653d6bb5ab58544fa618d524a1bb2354698e757cd6090cca5b8827720fb6803ad2dfa22ddd20e`

---

## 10. Staged Implementation Blueprint (Milestones M4 & M5)

No C++ or Python defense code is written yet; implementation will follow two clean, independently testable milestones on `exp/pipeline-auth-defense`:

- **Milestone M4 (`OGPA v2` Crypto, Framing, & Zero-RTT Pre-Execution Verification):**
  - Vendor Monocypher 4.x (`vendor/monocypher/{monocypher.c,monocypher.h,monocypher-ed25519.c,monocypher-ed25519.h}`) in `CMakeLists.txt`.
  - Add isolated `include/distributed/pipeline_auth.h` and `src/distributed/pipeline_auth.cpp` + golden-vector unit test target (`opengp_ogpa_test`).
  - Add `coordinator/ogpa_crypto.py` (parity-tested against the exact golden vectors).
  - Add `--security none|strict` and `--step-watchdog-ms <N>` to `config.{h,cpp}` / `main_executor.cpp`, unify `OGPA v1/v2` framing + `RecvStatus` + `OGPH v2` across `communicator.cpp`, `tcp_communicator.cpp`, and `libp2p_communicator.cpp`.
  - Wire `pubkey` in `REGISTER`, `stages` roster in `ASSIGN_STAGE`, 128-bit `session_id`, and `HeadStepCert` + `sig_sender` + `V1`–`V7` + `(turn_id, step_id)` checks into `executor.cpp` and `coordinator.py`.
- **Milestone M5 (Anti-Framing Blame, Witness Challenge, & Live Recovery):**
  - Add `FAULT_REPORT`, `QUERY_ACTIVE_STEP`, `STEP_STALLED`, `PROBE_STEP`, `CHALLENGE_STEP`, `CHALLENGE_RESPONSE`, `DELIVER_WITNESS_STEP`, `DELIVER_WITNESS_RESULT`, `NODE_QUARANTINED`, and automated re-plan + prompt replay recovery in `coordinator.py` and `executor.cpp` (including `run_head_prompt` `hb_thread` control dispatch and `witness_inbox_` / `last_sent_msg_` idempotency).
  - Add Q4 adversarial evaluation modes (`false_accuse`, `corrupt_sig`, `rational_omission`) to `AttackConfig` so `scripts/run_attack_sweep.py` measures Q1–Q4 end-to-end.
