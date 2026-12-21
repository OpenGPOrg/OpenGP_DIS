# OpenGP Friend / WAN Node Setup Guide (`feat/libp2p`)

This guide walks any friend (Ubuntu/Debian or Arch Linux) through cloning `feat/libp2p`, building `opengp_executor`, and joining a distributed inference ring over the internet using either **`vsi_p2p` (IPv6 UDP)** or **`libp2p` (QUIC v1 + DCUtR Hole Punching + Relay)**.

---

## 1. Prerequisites

### Ubuntu / Debian
```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config
```

### Arch Linux
```bash
sudo pacman -S --needed base-devel cmake git pkgconf
```

### Go 1.22+ (Required for `libp2p` transport)
If Go is not already installed (`go version`):
```bash
curl -LO https://go.dev/dl/go1.26.0.linux-amd64.tar.gz
mkdir -p ~/.local
tar -C ~/.local -xzf go1.26.0.linux-amd64.tar.gz
echo 'export PATH="$HOME/.local/go/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/.local/go/bin:$PATH"
```

### Optional GPU Acceleration
- **NVIDIA GPU (CUDA):** Install CUDA Toolkit (`nvcc` in `PATH`) — CMake detects it automatically.
- **AMD / Intel / Integrated GPU (Vulkan):**
  - Ubuntu/Debian: `sudo apt-get install -y libvulkan-dev glslc mesa-vulkan-drivers`
  - Arch Linux: `sudo pacman -S --needed vulkan-headers vulkan-icd-loader shaderc`

---

## 2. Clone & Build (`feat/libp2p`)

```bash
git clone -b feat/libp2p https://github.com/OpenGPOrg/OpenGP_DIS.git
cd OpenGP_DIS
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target opengp_executor -j$(nproc)
```
Verify CMake prints:
```text
-- OpenGP: Go found (...) — enabling libp2p transport (QUIC + Circuit Relay v2 + DCUtR)
```

---

## 3. Add a Model

Place the same GGUF file in `./models/` on every participating node (exact filename must match):
```bash
mkdir -p models
# Example: place Qwen3-8B-Q4_K_M.gguf or Qwen3-4B-Q5_K_M.gguf inside ./models/
ls -lh models/
```

---

## 4. Configure `config/executor_config.json`

### Option A: `vsi_p2p` (WAN IPv6 UDP Hole Punching)
Use this when all peers have a public IPv6 GUA (`ip -6 addr show scope global`). Set `"enable_ipv4": false` so WAN routing strictly uses IPv6:

```json
{
  "coordinator": {
    "ws_url": "ws://129.159.229.155:8765",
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
    "transport": "vsi_p2p",
    "activation_dtype": "fp16",
    "final_hidden_dtype": "fp32",
    "listen_host": "0.0.0.0",
    "listen_port": 9001,
    "advertise_host": "",
    "connect_timeout_ms": 5000,
    "io_timeout_ms": 600000,
    "tcp_nodelay": true,
    "max_message_mb": 128,
    "vsi_p2p": {
      "signaling_ws_url": "ws://140.245.231.0:8766",
      "cc_profile": "wan",
      "config_path": "config/vsi_cc_config.json",
      "auto_accept": true,
      "allow_loopback": false,
      "enable_ipv4": false,
      "probe_timeout_ms": 10000
    }
  }
}
```

### Option B: `libp2p` (IPv6 + IPv4 NAT Hole Punching & Circuit Relay v2)
Use this when testing `libp2p` over WAN (works on both IPv6 and IPv4-only NAT). Replace `<RELAY_PEER_ID>` with the Peer ID printed by `opengp_libp2p_relay` on `140.245.231.0:4001`:

```json
{
  "coordinator": {
    "ws_url": "ws://129.159.229.155:8765",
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
    "transport": "libp2p",
    "activation_dtype": "fp16",
    "final_hidden_dtype": "fp32",
    "listen_host": "0.0.0.0",
    "listen_port": 9001,
    "advertise_host": "",
    "connect_timeout_ms": 5000,
    "io_timeout_ms": 600000,
    "tcp_nodelay": true,
    "max_message_mb": 128,
    "libp2p": {
      "listen_addrs": [],
      "relay_addrs": [
        "/ip4/140.245.231.0/udp/4001/quic-v1/p2p/12D3KooWHXiSn9ppqZgXbFNeZfzVZLmMAsNGD32EGi3LXzqZQmrT",
        "/ip4/140.245.231.0/tcp/4001/p2p/12D3KooWHXiSn9ppqZgXbFNeZfzVZLmMAsNGD32EGi3LXzqZQmrT"
      ],
      "enable_hole_punching": true,
      "allow_loopback": false,
      "enable_ipv4": true
    }
  }
}
```

---

## 5. Run Commands

### On Volunteer Worker Machines
```bash
./build/opengp_executor --config config/executor_config.json --role worker
```

### On the Head (Initiator) Machine
- **Single prompt test** (`--min-nodes` = total machines, e.g. `2` or `3`):
  ```bash
  ./build/opengp_executor \
    --config config/executor_config.json \
    --role head \
    --model Qwen3-4B-Q5_K_M.gguf \
    --ctx-size 4096 \
    --max-tokens 512 \
    --min-nodes 2 \
    --prompt "Explain how pipeline-parallel LLM inference works."
  ```
- **OpenAI-compatible API server** (for OpenCode / curl):
  ```bash
  ./build/opengp_executor \
    --config config/executor_config.json \
    --role server \
    --model Qwen3-4B-Q5_K_M.gguf \
    --ctx-size 8192 \
    --max-tokens 2048 \
    --min-nodes 2 \
    --host 0.0.0.0 \
    --port 8080
  ```

---

## 6. Troubleshooting

1. **Check if your ISP gives you a public IPv6 GUA:**
   ```bash
   ip -6 addr show scope global
   ```
   If empty, use **Option B (`libp2p`)** with `relay_addrs` configured so IPv4 NAT hole punching / relay fallback works.
2. **UDP kernel buffer warning (`wanted: 7168 kiB, got: 416 kiB`):**
   Optional — only for higher WAN throughput (not required to connect):
   ```bash
   sudo sysctl -w net.core.rmem_max=4194304 net.core.wmem_max=4194304
   ```
3. **Go not found during CMake:**
   Ensure `export PATH="$HOME/.local/go/bin:$PATH"` is set before running `cmake -B build ...`.
