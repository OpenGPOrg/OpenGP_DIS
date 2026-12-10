# OpenGP Distributed Phase 1 (3-PC IPv4 LAN) Setup & Deployment Guide

Exact step-by-step commands for your 3 machines on the `192.168.8.x` LAN:
* **PC 1 (This PC — Head):** `192.168.8.161` — Already has `/media/vithurshan/vithu/opengp/ggml/opengp` and `build/opengp_executor` compiled! P2P port **`9001`** (`Perception` + Stage 0 + `LmHead` / `Sampler`).
* **PC 2 (Worker):** `sivanathan@192.168.8.128` — Volunteer Worker node, P2P port **`9002`** (tail Transformer layers + final RMSNorm).
* **PC 3 (Coordinator):** `sivanathan@192.168.8.132` — Python WebSocket Control Plane on port **`8765`** (**0 GGUF files required**).

---

## Step 1: Transfer Code & Model from This PC (`192.168.8.161`)

Run these commands from **this PC (`192.168.8.161`)**:

### 1.1 Copy Source Code & GGUF Model to Node 2 (`sivanathan@192.168.8.128`)
```bash
# 1. Create target directories on Node 2
ssh sivanathan@192.168.8.128 "mkdir -p ~/opengp/models"

# 2. Transfer source code cleanly via scp (skips local build/ and unused models/)
cd /media/vithurshan/vithu/opengp/ggml/opengp
scp -r CMakeLists.txt Makefile config include src vendor \
  sivanathan@192.168.8.128:~/opengp/

# 3. Copy the model you want to test to Node 2
scp models/Qwen3-4B-Q5_K_M.gguf \
  sivanathan@192.168.8.128:~/opengp/models/
```
*(Optional: if you also want to smoke-test with the tiny 15M model first, copy `stories15M.gguf` too:*
`scp /media/vithurshan/vithu/opengp/ggml/opengp/models/stories15M.gguf sivanathan@192.168.8.128:~/opengp/models/`*)*

### 1.2 Copy Coordinator Only to PC 3 (`sivanathan@192.168.8.132`)
No C++ compiler or `.gguf` files are needed on `192.168.8.132`:
```bash
ssh sivanathan@192.168.8.132 "mkdir -p ~/opengp-coordinator"
scp -r /media/vithurshan/vithu/opengp/ggml/opengp/coordinator/* \
  sivanathan@192.168.8.132:~/opengp-coordinator/
```

---

## Step 2: Setup & Start Coordinator on `sivanathan@192.168.8.132`

SSH into `sivanathan@192.168.8.132`:
```bash
ssh sivanathan@192.168.8.132
```

Inside `192.168.8.132`:
```bash
cd ~/opengp-coordinator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Open WebSocket port if ufw firewall is active
sudo ufw allow 8765/tcp 2>/dev/null || true

# Start Coordinator
python3 coordinator.py --host 0.0.0.0 --port 8765
```
Expected output:
```text
[Coordinator] INFO: Listening on ws://0.0.0.0:8765 (stale_timeout=20.0s)
```

---

## Step 3: Build `opengp_executor` on Node 2 (`sivanathan@192.168.8.128`)

SSH into `sivanathan@192.168.8.128`:
```bash
ssh sivanathan@192.168.8.128
```

Inside `192.168.8.128`:
```bash
cd ~/opengp

# If Node 2 has NVIDIA CUDA (auto-detected):
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target opengp_executor -j4

# OR if Node 2 uses AMD/Intel Vulkan (no CUDA):
# sudo apt install -y libvulkan-dev glslc spirv-headers
cmake -B build -DCMAKE_BUILD_TYPE=Release -DOPENGP_VULKAN=ON
cmake --build build --target opengp_executor -j4

# Open P2P TCP port 9002 if ufw is active
sudo ufw allow 9002/tcp 2>/dev/null || true
```
*(Note: If CUDA 12 + GCC 13 complains during CMake on Node 2, pass `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12`.)*

---

## Step 4: Create `config.json` on Both Compute PCs

### 4.1 On Node 2 (`192.168.8.128`) — Worker Config
Run inside `~/opengp` on `192.168.8.128`:
```bash
cat <<'EOF' > ~/opengp/config/pc2_worker.json
{
  "coordinator": {
    "ws_url": "ws://192.168.8.132:8765",
    "heartbeat_interval_sec": 5.0,
    "reconnect_backoff_ms": 2000
  },
  "node": {
    "models_dir": "./models",
    "device": "auto",
    "gpu_id": -1,
    "threads": 0,
    "vram_contribution_pct": 0.85,
    "kv_precision": "f16",
    "lm_head_device": "auto"
  },
  "communicator": {
    "transport": "ipv4_tcp",
    "activation_dtype": "fp16",
    "final_hidden_dtype": "fp32",
    "listen_host": "0.0.0.0",
    "listen_port": 9002,
    "advertise_host": "192.168.8.128",
    "connect_timeout_ms": 5000,
    "io_timeout_ms": 120000,
    "tcp_nodelay": true,
    "max_message_mb": 64,
    "vsi_p2p": {
      "signaling_ws_url": "ws://YOUR_VSI_SIGNALING_SERVER:8766",
      "cc_profile": "wan",
      "config_path": "p2p_config.json",
      "auto_accept": true
    }
  }
}
EOF
```

### 4.2 On This PC (`192.168.8.161`) — Head Config & Firewall
`build/opengp_executor` is already built here! Create `config/pc1_head.json` and open port `9001`:
```bash
cd /media/vithurshan/vithu/opengp/ggml/opengp

cat <<'EOF' > config/pc1_head.json
{
  "coordinator": {
    "ws_url": "ws://192.168.8.132:8765",
    "heartbeat_interval_sec": 5.0,
    "reconnect_backoff_ms": 2000
  },
  "node": {
    "models_dir": "./models",
    "device": "auto",
    "gpu_id": -1,
    "threads": 0,
    "vram_contribution_pct": 0.85,
    "kv_precision": "f16",
    "lm_head_device": "auto"
  },
  "communicator": {
    "transport": "ipv4_tcp",
    "activation_dtype": "fp16",
    "final_hidden_dtype": "fp32",
    "listen_host": "0.0.0.0",
    "listen_port": 9001,
    "advertise_host": "192.168.8.161",
    "connect_timeout_ms": 5000,
    "io_timeout_ms": 120000,
    "tcp_nodelay": true,
    "max_message_mb": 64,
    "vsi_p2p": {
      "signaling_ws_url": "ws://YOUR_VSI_SIGNALING_SERVER:8766",
      "cc_profile": "wan",
      "config_path": "p2p_config.json",
      "auto_accept": true
    }
  }
}
EOF

sudo ufw allow 9001/tcp 2>/dev/null || true
```

---

## Step 5: Launch Order & Test Run

1. **PC 3 (`192.168.8.132` — Coordinator):** Already running `python3 coordinator.py --host 0.0.0.0 --port 8765`.
2. **PC 2 (`192.168.8.128` — Volunteer Worker):**
   ```bash
   cd ~/opengp
   ./build/opengp_executor --config config/pc2_worker.json --role worker
   ```
   Wait until you see:
   ```text
   [Executor] Registered as node_id='node-01' (P2P listen=0.0.0.0:9002, advertise=192.168.8.128:9002, wire=fp16)
   [Executor] Worker mode active. Waiting for Coordinator assignments...
   ```
3. **PC 1 (`192.168.8.161`, This PC — Head Node):**
   ```bash
   cd /media/vithurshan/vithu/opengp/ggml/opengp
   ./build/opengp_executor --config config/pc1_head.json \
     --role head \
     --model Qwen3-4B-Q5_K_M.gguf \
     --ctx-size 4096 \
     --max-tokens 256 \
     --min-nodes 2 \
     --prompt "Explain how pipeline-parallel LLM inference works."
   ```

### Expected Coordinator Log (`192.168.8.132`)
```text
Registered node-01 (... endpoint=192.168.8.128:9002 ...)
Registered node-02 (... endpoint=192.168.8.161:9001 ...)
Matchmaking session=sess-... model=Qwen3-4B-Q5_K_M.gguf (L=36, ctx=4096, kv=f16) across 2 node(s):
  Stage node-02: layers=[0..X)  head=True  tail=False prev=node-01 next=node-01 (192.168.8.161:9001)
  Stage node-01: layers=[X..36) head=False tail=True  prev=node-02 next=node-02 (192.168.8.128:9002)
```
*(Exact `[0..X)` and `[X..36)` split is automatically chosen by `LayerPlanner` based on each PC's GPU/CPU capability and free VRAM.)*

---

## Troubleshooting Quick Checks

| Symptom | Cause / Fix |
| :--- | :--- |
| `Coordinator unreachable` | Check `192.168.8.132:8765` is running `coordinator.py` and `ufw` allows `8765/tcp`. |
| `Only 1 node(s) have ..., min_nodes=2` | Ensure `Qwen3-4B-Q5_K_M.gguf` exists inside `models/` on both `192.168.8.161` and `192.168.8.128`. |
| `connect(... -> ...)` fails or times out | Confirm `ufw allow 9001/tcp` on `192.168.8.161` and `ufw allow 9002/tcp` on `192.168.8.128`, and check `advertise_host` matches each machine's `192.168.8.x` IP. |
| Worker hangs in `recv_packet` | Ensure `"activation_dtype"` (`"fp16"` or `"fp32"`) matches in both `pc1_head.json` and `pc2_worker.json`. |

---

## Phase 2: Switching to `VSI_P2P` (WAN IPv6 / NAT Traversal)

Phase 2 is built directly into `opengp_executor` (`vendor/vsi_p2p/` + `VsiP2pCommunicator`). Switching from LAN TCP to WAN IPv6 P2P requires **zero code changes** — only running the independent `VSI_P2P` signaling server and updating `config.json`.

### 1. Start the Independent `VSI_P2P` Signaling Server
Can run on any cloud VM or on `192.168.8.132` (different port from Coordinator, e.g. `8766`):
```bash
# On signaling server machine:
python3 signaling_server.py --host 0.0.0.0 --port 8766
```

### 2. Rebuild `opengp_executor` on Node 2 (`192.168.8.128`) & Verify `config/vsi_cc_config.json`
After copying the updated `vendor/`, `include/`, `src/`, `config/`, and `CMakeLists.txt` via `scp -r`:
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target opengp_executor -j4
```
*(Run from inside the `opengp/` directory so `"config_path": "config/vsi_cc_config.json"` resolves cleanly.)*

### 3. Switch `config.json` to `"transport": "vsi_p2p"`
```json
  "communicator": {
    "transport": "vsi_p2p",
    "activation_dtype": "fp16",
    "final_hidden_dtype": "fp32",
    "max_message_mb": 64,
    "vsi_p2p": {
      "signaling_ws_url": "ws://<VSI_SIGNALING_SERVER_IP>:8766",
      "cc_profile": "wan",
      "config_path": "config/vsi_cc_config.json",
      "auto_accept": true,
      "allow_loopback": false,
      "enable_ipv4": false,
      "probe_timeout_ms": 10000
    }
  }
```
> **Tip:** On WAN IPv6, set `"enable_ipv4": false` so both peers negotiate exclusively over IPv6 GUA UDP (preventing mixed IPv4/IPv6 race mismatches). On local 1-machine loopback tests, pass `--vsi-allow-loopback`. Set `"cc_profile": "low_latency"` on fast links or `"wan"` / `"wifi"` over Internet links.

