# Distributed OpenGP Architecture Blueprint (Control Plane, Executor & P2P Communicator)

> **Baseline:** Built on top of the standalone OpenGP C++ Inference System (`main` @ `6a4b247`), combining ideas from **`VSI_P2P`** (WebSocket signaling + direct IPv6 P2P reliable UDP transport) and **`active-node`** (BOINC-style hardware/VRAM-aware pipeline slicing, last-token Tail return optimization, and `ctx_size` alignment).

---

## 1. Vision & Locked Design Decisions

OpenGP enables volunteer peer-to-peer nodes to pool heterogeneous GPU/CPU compute across LANs and the public Internet to run LLMs via **layer-wise pipeline parallelism**. Every machine runs the **exact same stateless C++ Executor binary** (`opengp_executor`) with the full `.gguf` model on disk; no weights move over the network.

| Design Area | Locked Decision | Rationale |
| :--- | :--- | :--- |
| **Embed & LM Head Placement** | **Option A — Head owns BOTH `Perception` (`EmbedTable`) and `Responder` (`LmHead` + `Sampler`)** | • Volunteer workers never see raw prompt text or decoded output tokens.<br>• Tied embeddings (`token_embd == output.weight`) work naturally on Head.<br>• All volunteer workers are 100% uniform layer-only executors.<br>• Tail returns only `H_L[-1]` (`[1 × d_model]` FP32 = **10 KB** for Qwen3-4B) instead of `[P × d_model]` or `[vocab_size]`. |
| **Control Plane Protocol** | **WebSocket + JSON** | • Zero heavy C++ dependencies (POSIX/lightweight WS client in C++; Python `websockets` on server).<br>• Directly unifies with `VSI_P2P/server/signaling_server.py`. |
| **Coordinator Language** | **Python Coordinator** (`asyncio` + `websockets`) + **C++ Executor** (`opengp_executor`) | • Rapid scheduling/matchmaking iteration in Python and clean future integration with `VSI_P2P` signaling.<br>• Zero Python runtime required on C++ compute nodes (`opengp_executor` is pure C++). |
| **Communicator Config** | **Configurable via `config.json`** | • Activation wire precision (`fp16` / `fp32`), transport backend (`ipv4_tcp` vs. `vsi_p2p`), ports, timeouts, and socket tuning are externalized cleanly. |

---

## 2. End-to-End Architecture & Execution Sequence

### 2.1 Dual-Plane Topology (Control Plane vs. Data Plane)

```mermaid
flowchart TB
    subgraph CP["Control Plane — Python Coordinator (Cloud / 3rd PC, WebSocket :8765)"]
        REG["Node Registry & Heartbeats\n(node_id, HardwareProfile, Models, IP/Addr)"]
        MATCH["Matchmaker & LayerPlanner\n(Filter -> Rank -> Partition LayerRange)"]
    end

    subgraph VSI_SIG["Independent VSI_P2P Signaling Server (Phase 2, Configurable URL)"]
        SIG["signaling_server.py (Separate Host or Port)\n(IPv6 Candidate Exchange & UDP Hole Punching)"]
    end

    subgraph RING["Data Plane — Direct Peer-to-Peer Ring (C++ ICommunicator, No Coordinator Hops)"]
        HEAD["Head Node (node-0)\nPerception + Stage 0 [0..L1) + Responder (LmHead/Sampler)"]
        MID["Volunteer Node (node-1)\nStateless Executor -> Assigned [L1..L2)"]
        TAIL["Tail Volunteer (node-2)\nStateless Executor -> Assigned [L2..N) + Final RMSNorm"]

        HEAD == "H_A [n_tokens x d_model]\n(FP16 or FP32 per config.json)" ==> MID
        MID == "H_B [n_tokens x d_model]\n(FP16 or FP32 per config.json)" ==> TAIL
        TAIL == "H_L[-1] ONLY [1 x d_model]\n(FP32 = ~10 KB for Qwen3-4B)" ==> HEAD
    end

    HEAD -. "WS/JSON (Control Only)" .-> CP
    MID -. "WS/JSON (Control Only)" .-> CP
    TAIL -. "WS/JSON (Control Only)" .-> CP
```

**Strict Separation:** The Python Coordinator **never touches `ActivationPacket` tensors**. It assigns `node_id`s, performs matchmaking, publishes virtual topology links, and provides address resolution (IPv4 LAN in Phase 1; IPv6 UDP hole-punching signaling in Phase 2).

### 2.2 Full Inference Lifecycle Sequence

```mermaid
sequenceDiagram
    participant H as "Head Executor (node-0)"
    participant C as "Python Coordinator (:8765)"
    participant W1 as "Worker 1 (node-1)"
    participant W2 as "Worker 2 (node-2)"

    Note over H,W2: 1. Node Startup & Stateless Registration (0 MB VRAM locked)
    W1->>C: WS REGISTER (models, hardware, ipv4_endpoint, contribution_pct)
    C-->>W1: WS REGISTER_OK (node_id="node-a1")
    W2->>C: WS REGISTER (...)
    C-->>W2: WS REGISTER_OK (node_id="node-b2")
    H->>C: WS REGISTER (...)
    C-->>H: WS REGISTER_OK (node_id="node-h0")

    Note over H,C: 2. Project Owner / Head Requests Inference Pipeline
    H->>C: WS INFERENCE_REQUEST (model_id, requested_ctx_size)
    C->>W1: WS INSPECT_MODEL (model_id) [if Coordinator has no local GGUF]
    W1-->>C: WS MODEL_INFO (n_layers, d_model, layer_weight_bytes[], kv_bytes_per_tok)
    Note over C: Matchmaker ranks nodes, crops excess, computes LayerRange slices

    Note over C,W2: 3. Virtual Topology Publish & Stage Load
    par Parallel Stage Assignment
        C->>H:  WS ASSIGN_STAGE (session_id, [0..L1), final_norm=false, prev="node-b2", next="node-a1", peers)
        C->>W1: WS ASSIGN_STAGE (session_id, [L1..L2), final_norm=false, prev="node-h0", next="node-b2", peers)
        C->>W2: WS ASSIGN_STAGE (session_id, [L2..N),  final_norm=true,  prev="node-a1", next="node-h0", peers)
    end
    H-->>C:  WS STAGE_READY (actual_ctx_size)
    W1-->>C: WS STAGE_READY (actual_ctx_size)
    W2-->>C: WS STAGE_READY (actual_ctx_size)
    Note over H,W2: During ASSIGN_STAGE -> STAGE_READY: ICommunicator::prepare_links() runs<br/>(Phase 1: IPv4 TCP endpoint bind/connect; Phase 2: VSI_P2P peer discovery & UDP hole punch)
    Note over C: effective_ctx = min(actual_ctx_size across ring)
    C-->>H:  WS PIPELINE_READY (session_id, effective_ctx, stages[])

    Note over H,W2: 4. Direct P2P Inference (Prefill step=0, then Decode step=1..T)
    loop step = 0 (Prefill: n_tokens=P) .. step = T (Decode: n_tokens=1)
        H->>W1: P2P ACT_DATA (session_id, step_id, H_A, pos_ids, next_layer=L1)
        W1->>W2: P2P ACT_DATA (session_id, step_id, H_B, pos_ids, next_layer=L2)
        W2-->>H: P2P ACT_FINAL_HIDDEN (session_id, step_id, H_L[-1] FP32)
        Note over H: Head runs LmHead + Sampler + Detokenizer -> next_id (or EOT stop)
    end

    Note over H,W2: 5. Next Turn / Cleanup
    H->>C: WS RESET_SESSION (session_id)
    C->>W1: WS RESET_SESSION
    C->>W2: WS RESET_SESSION
```

---

## 3. Component 1: Stateless C++ Executor (`opengp_executor`)

All nodes run the same binary (`opengp_executor`). The binary itself holds **zero static model state** until assigned a session by the Coordinator.

### 3.1 Executor State Machine

```text
  [BOOT] --> Scan models/ headers + probe_hardware() (0 MB VRAM locked)
    │
    ▼
  [REGISTERED] <-- WS REGISTER_OK (assigned node_id) + background Heartbeat loop
    │
    ├──(WS ASSIGN_STAGE)──> Open local GGUF via mmap for [layer_start..layer_end)
    │                       Allocate KVCache / RecurrentStateCache (+ LmHead if Head)
    ▼
  [ASSIGNED / READY] <-- Emit WS STAGE_READY(actual_ctx_size, n_resident, n_streamed)
    │
    ├──(Role == HEAD)──> Accept user prompt / OpenAI HTTP -> Phase 1 Perception -> P2P Ring Loop -> Phase 3 Responder
    ├──(Role == WORKER)─> Loop: recv(prev_node_id) -> ReasoningEngine::forward_packet() -> send(next_node_id)
    │
    ├──(WS RESET_SESSION)──> reasoning.reset_kv_cache() (keeps model weights pinned in VRAM)
    └──(WS UNLOAD_STAGE)───> Release WeightStore + KVCache -> return to [REGISTERED]
```

### 3.2 Reusing & Extending Existing OpenGP Modules

1. **`ReasoningEngine` (Already Slice-Ready):**
   * Uses existing `LayerRange { start, end, apply_final_norm }`, `WeightStore` (mmaps GGUF, loads only `blk.<l>.*` for `[start, end)`), `KVCache` / `RecurrentStateCache`, and `ReasoningEngine::forward_packet(in, out)` — supporting Attention, GQA, Hybrid SSM (`GATED_DELTANET_SSM`), CUDA (`256`-padded FA + chunked prefill), Vulkan, Metal, and CPU identically.
2. **New Lightweight `system_probe` Module (`include/distributed/system_probe.h`):**
   *(Pattern inspired by `active-node`'s `system_probe.cpp`, adapted for pure C++):*
   * `probe_hardware()`: Probes `CUDA` / `Metal` / `Vulkan` / `CPU`, reads `free_vram_bytes`, `total_vram_bytes`, `free_ram_bytes`, `is_gpu`, `is_igpu`, `cpu_threads`, applies user `contribution_pct` (from `config.json` or CLI), and **immediately frees temporary probe handles** so 0 MB VRAM stays locked while idle.
   * `inspect_model(gguf_path)`: Parses GGUF metadata headers **without allocating weights**, returning `n_layers`, `d_model`, `n_kv_heads`, `is_hybrid_ssm`, per-layer tensor byte sizes `layer_weight_bytes[]`, and `kv_bytes_per_token_per_attn_layer`.
3. **Head Role vs. Worker Role (`Option A`):**
   * **Head (`enable_head = true`, Stage 0):** Runs `PerceptionPipeline` (`H_0`), `ReasoningEngine` for `[0 .. L1)` (or `[0..0)` if Head contributes CPU-only / minimal VRAM), receives `H_L[-1]` back from Tail, and executes `RespondingEngine` (`LmHead` + `Sampler` + `Detokenizer`).
   * **Middle Worker (`is_tail = false`):** Receives `ActivationPacket` from `prev_node_id`, runs `forward_packet()`, sends outgoing `ActivationPacket` to `next_node_id`.
   * **Tail Worker (`is_tail = true`):** Sets `apply_final_norm = 1`, runs `forward_packet()`, slices **only the last token vector** (`H_L.back()` = `[1 × d_model]` FP32) and sends `ACT_FINAL_HIDDEN` directly back to `head_node_id`.

---

## 4. Component 2: Python Coordinator (`coordinator/`)

Runs as an `asyncio` WebSocket server (e.g., on the 3rd machine or cloud VM, default port `8765`).

### 4.1 Control-Plane Message Schemas (WS / JSON)

| Message `type` | Direction | Key Fields |
| :--- | :--- | :--- |
| `REGISTER` | Node $\rightarrow$ Coord | `available_models[]`, `hardware { backend, is_gpu, is_igpu, free_vram, total_vram, free_ram, threads, contribution_pct }`, `listen_endpoint` (`ip:port` for Phase 1 LAN) |
| `REGISTER_OK` | Coord $\rightarrow$ Node | `node_id` (unique assigned ID, e.g. `"node-01"`), `heartbeat_interval_sec` |
| `HEARTBEAT` | Node $\rightarrow$ Coord | `node_id`, `session_id`, `vram_used_bytes`, `state` (`IDLE\|ASSIGNED\|BUSY`) |
| `INFERENCE_REQUEST` | Head $\rightarrow$ Coord | `node_id`, `model_id`, `requested_ctx_size`, `kv_precision` (`f16\|q8_0\|q4_0`) |
| `INSPECT_MODEL` / `MODEL_INFO` | Coord $\leftrightarrow$ Node | Allows Coordinator to hold **0 GGUF files** by querying any matching node for `layer_weight_bytes[]` and `kv_bytes_per_token` |
| `ASSIGN_STAGE` | Coord $\rightarrow$ Nodes | `session_id`, `model_id`, `layer_start`, `layer_end`, `is_tail`, `enable_head`, `ctx_size`, `kv_precision`, `prev_node_id`, `next_node_id`, `head_node_id`, `peer_directory` (`{ node_id: endpoint }` for Phase 1, or signaling trigger for Phase 2) |
| `STAGE_READY` | Nodes $\rightarrow$ Coord | `session_id`, `node_id`, `actual_ctx_size`, `n_resident`, `n_streamed`, `backend` |
| `PIPELINE_READY` | Coord $\rightarrow$ Head | `session_id`, `effective_ctx_size`, `stages[]` (summary of ring) |
| `RESET_SESSION` / `UNLOAD_STAGE` | Coord $\leftrightarrow$ Nodes | Resets per-session KV cache between turns or tears down the pipeline |

### 4.2 Matchmaking & Layer-Slicing Algorithm

Borrowed and refined from `active-node`'s `LayerPlanner`:
1. **Filter:** Keep only live nodes (heartbeat `< stale_timeout_sec`) that have `model_id` in `available_models[]`.
2. **Score & Order (Best-to-Least):**
   * **Tier 1 — Discrete GPU (`CUDA` / `Metal` / `Vulkan dGPU`):** `usable = free_vram * contribution_pct - 512 MiB headroom`.
   * **Tier 2 — Integrated GPU (`Vulkan iGPU`):** `usable = min(free_vram * contribution_pct, free_ram * 0.50)` (protects shared OS/mmap memory).
   * **Tier 3 — CPU Only:** `usable = free_ram * 0.65`. **Critical `active-node` lesson:** when CPU nodes are mixed with GPU nodes, throttle CPU layer weight budget to `<= 20%` of the strongest GPU's score so slow CPU stages don't bottleneck fast GPUs.
3. **Crop & Slice:**
   * Keep top $K$ nodes (`K <= n_layers`), holding remaining nodes as idle standbys.
   * Allocate layers greedily/proportionally by `(layer_weight_bytes[l] + ctx_size * kv_bytes_per_tok)`, ensuring `Head` runs at least Stage 0 (or pure Gateway if Head has low VRAM) and `Tail` receives `is_tail = true`.
4. **Context Alignment:** Collect `actual_ctx_size` from every `STAGE_READY` reply and enforce `effective_ctx_size = min(actual_ctx_size)` across all stages.

---

## 5. Component 3: Pluggable Communicator (`ICommunicator`) & `config.json`

### 5.1 `node_id`-Only Abstract Interface

The Executor **never** handles raw IPs, TCP sockets, or VSI-P2P hole-punching directly. It calls `ICommunicator` strictly using `node_id`:

```cpp
class ICommunicator {
public:
    virtual ~ICommunicator() = default;
    virtual bool init(const CommunicatorConfig & cfg, const std::string & self_node_id) = 0;
    virtual bool update_peer_directory(const std::unordered_map<std::string, std::string> & id_to_addr) = 0;
    virtual bool send_packet(const std::string & peer_node_id, const WireActivationMsg & msg) = 0;
    virtual bool recv_packet(const std::string & expected_peer_id, WireActivationMsg & out_msg, int timeout_ms) = 0;
    virtual void close_peer(const std::string & peer_node_id) = 0;
};
```

### 5.2 Binary Wire Framing (`WireActivationMsg`)

All transports share the exact same compact binary envelope (little-endian):

| Field | Size | Description |
| :--- | :---: | :--- |
| `magic` | `4 B` | `"OGPA"` (`0x4150474F`) |
| `version` | `1 B` | `1` |
| `msg_type` | `1 B` | `0x01 = ACT_INTERMEDIATE`, `0x02 = ACT_FINAL_HIDDEN` (last token only) |
| `dtype` | `1 B` | `0 = FP32` (`4 B/elem`), `1 = FP16` (`2 B/elem`, 50% bandwidth savings) |
| `flags` | `1 B` | Bit 0: `final_norm_applied` |
| `session_id` | `8 B` | 64-bit session hash |
| `step_id` | `4 B` | `0` = prefill, `1..T` = decode step |
| `n_tokens` | `4 B` | Number of tokens (`P` for prefill, `1` for decode/final) |
| `d_model` | `4 B` | Hidden dimension |
| `next_layer` | `4 B` | Global layer index expected by receiver |
| `pos_ids` | `4 * n_tokens B` | `int32_t` RoPE position IDs (omitted for `ACT_FINAL_HIDDEN`) |
| `payload` | `N * elem_bytes` | Contiguous `[n_tokens * d_model]` (`FP16` or `FP32` per `config.json`) |

### 5.3 Configurable `config.json` Schema (`config/executor_config.json`)

```json
{
  "coordinator": {
    "ws_url": "ws://192.168.1.100:8765",
    "heartbeat_interval_sec": 5.0,
    "reconnect_backoff_ms": 2000
  },
  "node": {
    "models_dir": "./models",
    "device": "auto",
    "gpu_id": -1,
    "vram_contribution_pct": 0.85,
    "kv_precision": "f16"
  },
  "communicator": {
    "transport": "ipv4_tcp",
    "activation_dtype": "fp16",
    "final_hidden_dtype": "fp32",
    "listen_host": "0.0.0.0",
    "listen_port": 9001,
    "advertise_host": "192.168.1.101",
    "connect_timeout_ms": 5000,
    "io_timeout_ms": 120000,
    "tcp_nodelay": true,
    "max_message_mb": 64,
    "vsi_p2p": {
      "signaling_ws_url": "ws://140.245.231.0:8765",
      "cc_profile": "wan",
      "config_path": "p2p_config.json",
      "auto_accept": true
    }
  }
}
```

### 5.4 Two-Phase Transport Roadmap

| Feature | Phase 1: `Ipv4TcpCommunicator` (Local 3-PC Testbed) | Phase 2: `VsiP2pCommunicator` (WAN IPv6 / NAT Traversal) |
| :--- | :--- | :--- |
| **Underlying Wire** | Persistent TCP sockets (`AF_INET`, `TCP_NODELAY`) | Direct `AF_INET6` UDP + `VSI-QUIC` (`BBR` / `SACK` / `MAX_DATA` pacing) |
| **Peer Addressing** | Coordinator resolves `node_id -> ipv4:port` | Separate `vsi_p2p.signaling_ws_url` (`signaling_server.py`, deployed independently or co-located on a separate port) performs `CONNECT_REQ` / `ACCEPT` + UDP hole punch during `prepare_links()` (`ASSIGN_STAGE -> STAGE_READY`) |
| **Pre-requisites** | None — uses standard POSIX sockets | 2 planned upgrades to `VSI_P2P`:<br>1. **In-memory buffer TX/RX API** (`vsi_transfer_send_buf`/`recv_buf`, avoiding disk I/O)<br>2. **Dual concurrent links per middle node** (`prev_node` + `next_node` sockets in one process) |
| **Executor Impact** | **Zero code changes** outside `ICommunicator` factory | **Zero code changes** outside switching `"transport": "vsi_p2p"` in `config.json` |

---

## 6. Proposed Repository Layout (Additions to `opengp/`)

```text
opengp/
├── config/
│   ├── executor_config.json       # Default Phase 1 LAN config (transport, activation_dtype, WS URL)
│   └── coordinator_config.json    # Stale timeouts, VRAM headroom, mixed CPU/GPU weighting
├── coordinator/
│   ├── coordinator.py             # Asyncio WebSocket server + matchmaking + session manager
│   ├── layer_planner.py           # Hardware ranking + LayerRange + overflow redistribution
│   └── requirements.txt           # websockets
├── include/distributed/
│   ├── config.h                   # JSON config loader (using existing mini_json)
│   ├── system_probe.h             # probe_hardware() + header-only inspect_model()
│   ├── control_client.h           # Lightweight WebSocket + JSON client for Coordinator
│   ├── communicator.h             # ICommunicator interface + WireActivationMsg codec (fp16/fp32)
│   ├── tcp_communicator.h         # Phase 1 Ipv4TcpCommunicator
│   └── executor.h                 # DistributedExecutor state machine (Head + Worker)
└── src/distributed/
    ├── config.cpp
    ├── system_probe.cpp
    ├── control_client.cpp
    ├── communicator.cpp
    ├── tcp_communicator.cpp
    ├── executor.cpp
    └── main_executor.cpp          # New CMake target: opengp_executor
```

---

## 7. Phased Implementation Roadmap

| Milestone | Scope | Verification Target |
| :--- | :--- | :--- |
| **M1: Probe & Config** | Implement `system_probe` (`probe_hardware`, `inspect_model`) and `config.json` loader (`fp16`/`fp32`, transport settings) | Verify 0 MB VRAM locked after probe and exact GGUF byte breakdown on `Qwen3-4B-Q5_K_M.gguf` |
| **M2: `ICommunicator` + IPv4 TCP** | Implement binary `WireActivationMsg` (`FP16`/`FP32` conversion) and `Ipv4TcpCommunicator` (`node_id -> ipv4:port`) | Standalone C++ loopback test streaming `[512 x 2560]` prefill & `[1 x 2560]` decode tensors |
| **M3: Python Coordinator** | Build WebSocket server (`REGISTER`, `HEARTBEAT`, `INSPECT_MODEL`, `LayerPlanner`, `ASSIGN_STAGE`, `RESET_SESSION`) | Unit tests for heterogeneous GPU/iGPU/CPU slicing and `effective_ctx_size` min-clamping |
| **M4: `opengp_executor` & 3-PC LAN E2E** | Build unified `opengp_executor` binary (Head + Worker roles) | 1) Localhost 2-node split (`--verify` parity against `opengp_infer`)<br>2) 3 physical LAN PCs (Coordinator + 2 compute nodes) |
| **M5: `VsiP2pCommunicator` (WAN IPv6)** | Add in-memory buffer API & dual-link support to `VSI_P2P`; implement `VsiP2pCommunicator` + unified WS signaling | WAN P2P inference across separate ISPs using `"transport": "vsi_p2p"` in `config.json` |
