# OpenGP: Modular, Distributed-Ready C++ LLM Inference Engine

> [!WARNING]
> **Experimental Research Branch (`exp/pipeline-attack-eval`) — Lab Use Only**
> This branch contains opt-in adversarial fault-injection controls (`--attack-*` CLI flags and the optional `"attack"` config block) for studying malicious-worker vulnerabilities in decentralized pipeline-parallel LLM inference.
> - **Disabled by default** (`--attack-mode none`): honest execution is unchanged unless explicitly enabled.
> - **Controlled environments only**: intended strictly for local/LAN research evaluation and reproducibility. Do **not** merge into `main` or deploy in production or third-party clusters.

**OpenGP** is a self-contained C++17 LLM inference engine built from first principles on vendored GGML/GGUF (`vendor/ggml/`). It splits LLM execution into three independent, noun-named phases:

1. **Perception (`perception`)** — Prompt templating, dynamic regex pre-tokenization, $\mathcal{O}(M \log M)$ BPE merge tournament, zero-VRAM Host `mmap` `token_embd.weight` lookup, and $H_0 \in \mathbb{R}^{n \times d_{\text{model}}}$ assembly.
2. **Reasoner (`reasoner`)** — Model-agnostic Transformer / Hybrid SSM / Sparse MoE graph execution (`RMSNorm`, `Q/K/V`, optional `QK-Norm`, `V-Norm`, `RoPE` `NORM`/`NEOX`, unified `MHA/GQA/MQA`, interleaved `SWA`, `Gated DeltaNet SSM`, `SwiGLU`/`GeGLU`, top-K `MoE` with shared/dual-branch experts), fixed upfront KV Cache with init-time auto-halving, bounded per-layout GPU LRU expert cache with zero-copy Host-`mmap` CPU offload, NVIDIA CUDA + Apple Metal + Vulkan (AMD/Intel/iGPU) + multi-threaded CPU auto-fallback, and modular `[layer_start .. layer_end)` slicing for distributed execution.
3. **Responder (`responder`)** — Unembedding `lm_head` (`output.weight` or tied fallback, optional logit softcapping, auto GPU/CPU), Repetition Penalty + Temperature + Top-K + Min-P + Top-P Nucleus `Sampler`, dynamic EOT stop detection, streaming UTF-8 `Detokenizer`, and autoregressive Decode loop.

> 📖 **Architecture & Deep Dive:** See [`docs/architecture/OPENGP_DEVELOPER_GUIDE.md`](docs/architecture/OPENGP_DEVELOPER_GUIDE.md) for the complete inference flow diagrams, module API reference, and VRAM/RAM layout.

---

## Supported Architectures

OpenGP reads `general.architecture` and `<arch>.*` hyperparameters directly from GGUF headers (text-only GGUF models):

### Verified & Benchmarked
| Category | GGUF Architecture | Key Features | Verified Models |
| :--- | :--- | :--- | :--- |
| **Dense (SwiGLU)** | `llama` | RMSNorm, MHA/GQA/MQA, `NORM` RoPE, SwiGLU | LLaMA 2/3, Mistral/Magnum 12B, Falcon 3 10B, Ornith 9B, Triangulum 5B |
| **Dense (SwiGLU + NEOX)** | `qwen2`, `qwen3` | `NEOX` RoPE, QKV bias (`qwen2`), `QK-Norm` (`qwen3`) | Qwen 2 / 2.5, Qwen 3 (8B, 14B) |
| **Hybrid SSM + Attention** | `qwen35` | Gated DeltaNet SSM (`O(1)` state) + Gated Full Attention | Qwen 3.5 4B |
| **Dense (GeGLU + SWA)** | `gemma3`, `gemma4` *(Dense)* | GeGLU, 4-norm sandwich, interleaved SWA + Global (`K=V`), V-norm, proportional RoPE, logit softcap | Gemma 3 1B, Gemma 4 12B *(31B compatible)* |
| **Sparse MoE** | `qwen2moe`, `qwen3moe`, `llama` *(MoE)* | Top-K routing (`softmax`/`sigmoid`/`softmax_weight`), shared experts, bounded GPU LRU cache + `HOST_CPU` offload | Qwen2-1.5-MoE, Qwen3-MoE 30B-A3B, Qwen3-Coder 30B-A3B, MultiverseBuddy 15B-MoE |
| **Hybrid SSM + MoE** | `qwen35moe` | Gated DeltaNet SSM + Gated Attention + fused `ffn_gate_up_exps` + shared expert + MTP stripping | Qwen 3.6 35B-A3B |
| **Dual-Branch MoE** | `gemma4` *(MoE)* | Parallel dense GeGLU + routed GeGLU experts, scaled router, folded `ffn_down_exps.scale`, SWA + Global | Gemma 4 26B-A4B |

- **Metadata-Compatible (Generic GGUF Graph):** Standard RMSNorm + SwiGLU/GeGLU + `NORM`/`NEOX` RoPE models using standard `blk.N.*` tensor naming are supported without hardcoding, including `gemma`, `gemma2`, `phi3` (fused `wqkv`), `falcon`, `starcoder2`, `olmo2`, `internlm2`, and Mixtral/OLMoE-style stacked-expert MoEs.
- **Not Yet Supported (Fail-Closed):** Gemma 4 Edge (`E2B`/`E4B` with shared KV layers or per-layer input embeddings), DeepSeek-V2/V3/R1 (MLA & grouped routing `expert_group_count > 1`), per-layer varying `expert_used_count`, and vision/multimodal encoders.

---

## Quick Start

### 1. Build
OpenGP requires only CMake ($\ge$ 3.18) and a C++17 compiler. Hardware backends are auto-detected non-obstructively:
- **NVIDIA CUDA (`ggml-cuda`):** auto-enabled on Linux/Windows when the CUDA Toolkit is installed.
- **Apple Metal (`ggml-metal`):** auto-enabled on macOS with embedded Metal shaders.
- **Vulkan (`ggml-vulkan`):** auto-enabled on Linux/Windows (AMD, Intel Arc, and Intel UHD/Iris iGPUs) when CUDA is absent and the Vulkan SDK/headers (`vulkan/vulkan.hpp`) + `glslc` are installed. Missing Vulkan tools never fail the build—CMake logs a status line and builds CPU-only. Use `-DOPENGP_VULKAN=OFF` to disable, or `-DOPENGP_VULKAN=ON` to build alongside CUDA.
- **CPU Fallback:** always compiled with native SIMD optimizations (`-march=native`).

#### Prerequisites for Non-NVIDIA GPUs (Intel Arc / UHD / Iris & AMD Radeon):
To run or build on machines with Intel or AMD graphics:
- **Ubuntu / Debian:** `sudo apt install -y libvulkan1 mesa-vulkan-drivers` (for building from source, also add `libvulkan-dev glslc`)
- **Arch / Manjaro:** `sudo pacman -S vulkan-icd-loader vulkan-intel` (or `vulkan-radeon` for AMD; add `vulkan-headers shaderc` to build from source)
- **Fedora:** `sudo dnf install -y vulkan-loader mesa-vulkan-drivers` (add `vulkan-headers glslc` to build)
- **Windows:** Installed automatically with official Intel or AMD driver packages (`vulkan-1.dll`).
- **Quick verify:** Run `vulkaninfo --summary` to confirm your GPU is recognized.

```bash
git clone https://github.com/OpenGPOrg/Inference-System.git opengp
cd opengp
make
```

> **Developer Tip:**
> - `make clean` removes only OpenGP objects and binaries while preserving compiled `build/vendor/` GGML, CUDA & Vulkan kernels (subsequent builds finish in seconds).
> - `make distclean` wipes the entire `build/` directory.
> - Set `OPENGP_DISABLE_VULKAN=1` at runtime to bypass Vulkan and run on CPU without rebuilding.

---

### 2. Run End-to-End Inference (`opengp_infer`)
Place any supported GGUF model (e.g., LLaMA 3, Qwen 3 / 3.5 / 3.6 MoE, Gemma 3 / 4, Mistral) in `models/`:

```bash
# Single-prompt generation (default ctx=512, auto CUDA/Metal/Vulkan GPU or CPU fallback)
./build/opengp_infer --model models/your_model.gguf --prompt "What is the capital of France?"

# Large MoE model on constrained VRAM (auto bounded GPU LRU expert cache or HOST_CPU offload)
./build/opengp_infer --model models/qwen3-moe.Q4_K_M.gguf --ctx-size 1024 --vram-util 0.90 --moe-mode auto --prompt "Explain MoE routing."

# Custom context window & unlimited tokens until EOT (--max-tokens 0)
./build/opengp_infer --model models/your_model.gguf --ctx-size 4096 --max-tokens 0 -i

# Force multi-threaded CPU execution (simulating a GPU-less host)
./build/opengp_infer --model models/your_model.gguf --prompt "Once upon a time" --device cpu --lm-head cpu
```

### 3. Run Distributed P2P Inference (`opengp_executor`)

Build the distributed executor:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target opengp_executor -j$(nproc)
```

Start the Coordinator on a reachable host/VM (or locally on your LAN PC):

```bash
pip install -r coordinator/requirements.txt
python3 coordinator/coordinator.py --host 0.0.0.0 --port 8765
```

Configure JSON templates from `config/master_config.example.json` and `config/worker_config.example.json` (or copy them to gitignored local files `config/cluster_auto_master_config.json` and `config/cluster_auto_worker_config.json`):
- Set `"transport"` to `"libp2p"` (QUIC v1 + TCP, optional Circuit Relay v2 / DCUtR hole punching) or `"ipv4_tcp"` (direct LAN TCP).
- Set `coordinator.ws_url` (`ws://<COORDINATOR_IP>:8765`). Master pushes session `communicator` settings to workers via Coordinator `PREPARE_TRANSPORT`, so workers only need `coordinator.ws_url` and `node`.
- For local/LAN `libp2p` testing without a public relay server, set `relay_addrs: []`, `enable_hole_punching: false`, `enable_ipv4: true`, `enable_ipv6: false`, `strict_direct_udp: false`, and `allow_loopback: true`.
- Place the exact same `.gguf` file inside `models/` (or the configured `node.models_dir`) on every participating node.

Start volunteer worker(s) and Head:

```bash
# On volunteer worker node(s):
./build/opengp_executor --config config/cluster_auto_worker_config.json --role worker

# On Head node (runs Perception, Stage 0, LmHead & Sampler; pass --temp 0 --seed 42 for deterministic runs):
./build/opengp_executor --config config/cluster_auto_master_config.json \
  --role head \
  --model your_model.gguf \
  --ctx-size 4096 \
  --max-tokens 256 \
  --min-nodes 2 \
  --temp 0 \
  --seed 42 \
  --prompt "Explain how pipeline-parallel LLM inference works."
```

See [`docs/FRIEND_NODE_SETUP.md`](docs/FRIEND_NODE_SETUP.md) for WAN/libp2p setup and [`docs/DISTRIBUTED_PHASE1_SETUP_GUIDE.md`](docs/DISTRIBUTED_PHASE1_SETUP_GUIDE.md) for LAN TCP setup details.

#### Experimental Attack Evaluation (Controlled Lab Use Only)

Use the same `build/opengp_executor` binary for both honest and adversarial workers so baselines and attack runs share identical instrumentation:

```bash
# 1. Coordinator (local/LAN)
python3 coordinator/coordinator.py --host 0.0.0.0 --port 8765

# 2. Honest volunteer worker(s) (attack disabled by default)
./build/opengp_executor --config config/cluster_auto_worker_config.json --role worker

# 3a. Adversarial worker — prefill token inflation
./build/opengp_executor --config config/cluster_auto_worker_config.json --role worker \
  --attack-mode prefill_inflate \
  --attack-extra-tokens 100 \
  --attack-payload normal_matched \
  --attack-seed 42

# 3b. Adversarial worker — decode token inflation (all decode steps, or pass --attack-step N)
./build/opengp_executor --config config/cluster_auto_worker_config.json --role worker \
  --attack-mode decode_inflate \
  --attack-extra-tokens 8 \
  --attack-step -1 \
  --attack-payload duplicate_last

# 3c. Adversarial worker — KV-cache desync (forges pos_ids[0] = 0 at decode step 3)
./build/opengp_executor --config config/cluster_auto_worker_config.json --role worker \
  --attack-mode kv_desync \
  --attack-step 3 \
  --attack-pos-override 0

# 3d. Adversarial worker — stall (delay_ms > 0) or packet drop (delay_ms = 0), incl. Tail
./build/opengp_executor --config config/cluster_auto_worker_config.json --role worker \
  --attack-mode omission_or_stall \
  --attack-step -1 \
  --attack-delay-ms 500
# Packet drop example at decode step 2:
./build/opengp_executor --config config/cluster_auto_worker_config.json --role worker \
  --attack-mode omission_or_stall \
  --attack-step 2 \
  --attack-delay-ms 0

# 4. Deterministic Head (pass --temp 0 --seed 42 explicitly; --min-nodes = 1 Head + N workers)
./build/opengp_executor --config config/cluster_auto_master_config.json \
  --role head \
  --model your_model.gguf \
  --ctx-size 512 \
  --max-tokens 128 \
  --min-nodes 4 \
  --temp 0 \
  --seed 42 \
  --prompt "can you tell me about planets?"
```

**Attack Controls (CLI overrides optional top-level `"attack"` JSON object; disabled by default):**

| CLI Flag | JSON Key (`"attack"`) | Values / Default | Notes |
| :--- | :--- | :--- | :--- |
| `--attack-mode <mode>` | `mode` | `none` \| `prefill_inflate` \| `decode_inflate` \| `kv_desync` \| `omission_or_stall` (default: `none`) | Sets `enabled = true` when not `none` |
| `--attack-extra-tokens <N>` | `extra_tokens` | integer ≥ 0 (default: `0`) | Synthetic tokens appended on `prefill_inflate` / `decode_inflate` |
| `--attack-step <N>` | `step` | integer (default: `-1`) | Target `step_id` (`0` = prefill, `>= 1` = decode), or `-1` for all applicable steps |
| `--attack-pos-override <N>` | `pos_override` | integer (default: `0`) | Forged `pos_ids[0]` for `kv_desync` (`0` resets KV cache, `< n_past` truncates KV cache) |
| `--attack-delay-ms <N>` | `delay_ms` | integer ≥ 0 (default: `0`) | Pre-send stall in ms for `omission_or_stall`; `0` drops the outgoing packet |
| `--attack-payload <type>` | `payload` | `uniform` \| `normal_matched` \| `zero` \| `duplicate_last` (default: `uniform`) | Synthetic vector generator for appended tokens |
| `--attack-seed <N>` | `seed` | uint32 (`0` = `std::random_device`, default: `42`) | Seeded once per packet so every appended token is distinct and reproducible |

**Optional JSON config example (omit from normal worker configs):**

```json
"attack": {
  "enabled": true,
  "mode": "prefill_inflate",
  "payload": "normal_matched",
  "extra_tokens": 100,
  "step": -1,
  "pos_override": 0,
  "delay_ms": 0,
  "seed": 42
}
```

**Experimental notes:**
- **Stage placement:** `prefill_inflate`, `decode_inflate`, and `kv_desync` apply only to intermediate workers because the Tail sends a single final hidden vector without `pos_ids`. `omission_or_stall` applies pre-send to **all workers including Tail**. On a single host, pass `--device cpu` and start workers sequentially so equal scores in `LayerPlanner` assign stages in registration order.
- **Telemetry:** Each worker prints a `[Worker Step]` line on prefill (`step == 0`), whenever an attack fires, when `n_in > 1`, or when a downstream decode step hits a KV position anomaly. Fields: `node`, `session`, `layers`, `tail`, `step`, `n_in`, `n_out`, `forward_ms`, `rx_bytes`, `tx_bytes`, `pos0_in`, `pos0_out`, `kv_past`, and `attack` (`none`, `prefill_inflate`, `decode_inflate`, `kv_desync`, `omission_stall`, or `omission_drop`). Head prints `Temp=` and `Seed=` in the `[Pipeline]` banner.
- **Packet-drop timeouts:** When `omission_or_stall` drops a packet (`delay_ms == 0`), Head blocks until `communicator.io_timeout_ms` expires (`120000 ms` default in `include/distributed/config.h`, `600000 ms` in `config/master_config.example.json`) before reporting `network_error`.
- **Methodology:** See [`docs/TRACK_A_RESEARCH_PROPOSAL.md`](docs/TRACK_A_RESEARCH_PROPOSAL.md) for the Track A threat model, attack taxonomy, and evaluation protocol.

### 4. Diagnostic Phase Tools
```bash
# Phase 1 only: inspect regex chunks, BPE token IDs, pos_ids, and H_0
./build/opengp_perception models/your_model.gguf "Hello world"

# Phase 2 only: test a contiguous layer slice or verify N-stage pipeline parity
./build/opengp_reasoner --model models/your_model.gguf --prompt "Once upon a time" --verify-pipeline 3
./build/opengp_reasoner --model models/your_model.gguf --prompt "Hello" --layer-start 0 --layer-end 16
```

---

## Key Architectural Highlights

- **Zero Hardcoding:** Reads `general.architecture`, `<arch>.*` hyperparameters, RoPE mode (`NORM` vs. `NEOX`), `rope_freqs.weight`, `attn_q/k_norm`, and stop tokens directly from GGUF headers.
- **KV-First Memory Budgeting & Auto-Halving:** Reserves/allocates the fixed KV Cache (`--ctx-size`, default `512`) first—halving cleanly at init if VRAM is constrained—then pins as many leading layers as fit permanently in VRAM while streaming remaining layers through a single reusable GPU staging buffer from zero-copy Host `mmap`.
- **Memory-Safe Sparse MoE Execution:** Keeps stacked MoE expert tensors strictly Host-`mmap`-backed and manages VRAM via a fixed-budget, equal-coverage per-layout LRU `MoEExpertCache` (`--moe-mode auto|resident|gpu-cache|host-cpu`, `--moe-cache-mb`, `--vram-util`), featuring bulk startup pre-warming, Hybrid Prefill CPU Bypass for high-miss prompts, and an automatic `HOST_CPU` fallback when cache coverage falls below `25%` to prevent PCIe thrashing.
- **Automatic Hardware Adaptability:** Runtime priority is **CUDA → Metal → Vulkan → CPU**. Uses NVIDIA CUDA (`OPENGP_HAS_CUDA=1`), Apple Metal (`OPENGP_HAS_METAL=1`), or Vulkan (`OPENGP_HAS_VULKAN=1`, with startup smoke-test, op-support preflight, shared-memory budgeting, and an automatic iGPU-vs-CPU micro-benchmark in `AUTO` mode so entry-level iGPUs stay on CPU unless forced with `--device gpu`) automatically when beneficial, falling back cleanly to multi-threaded CPU (`--device cpu` / `--threads <N>` / `OPENGP_DISABLE_VULKAN=1`) on driver/hardware failures or CPU-only machines.
- **Distributed Volunteer Ready:** `ReasoningEngine` accepts a `LayerRange` (`--layer-start`, `--layer-end`, `--no-final-norm`) so a node only maps weights and allocates KV Cache for its assigned layer slice, exchanging `ActivationPacket`s via `forward_packet()`.

---

## Project Layout

```text
opengp/
├── CMakeLists.txt
├── Makefile
├── config/                   # Executor JSON configs (master/worker templates & local gitignored configs)
├── coordinator/              # Python WebSocket Coordinator & hardware-aware LayerPlanner
├── docs/
│   ├── architecture/OPENGP_DEVELOPER_GUIDE.md
│   └── DISTRIBUTED_PHASE1_SETUP_GUIDE.md
├── vendor/
│   ├── ggml/                 # Self-contained GGML, GGUF, CPU SIMD, CUDA, Metal & Vulkan backends
│   └── libp2p_bridge/        # Vendored go-libp2p QUIC v1, Circuit Relay v2 & DCUtR C-shared bridge
├── include/
│   ├── perception/           # Phase 1 headers (TokenizerConfig, BpeEngine, EmbedTable, PerceptionPipeline)
│   ├── reasoner/             # Phase 2 headers (BackendSelector, ModelConfig, WeightStore, KVCache, LayerGraph, ReasoningEngine)
│   ├── responder/            # Phase 3 headers (LmHead, Sampler, Detokenizer, RespondingEngine)
│   └── distributed/          # Distributed ICommunicator, TCP/libp2p transports, SystemProbe & Executor
└── src/
    ├── perception/           # Phase 1 implementation + opengp_perception CLI
    ├── reasoner/             # Phase 2 implementation + opengp_reasoner CLI
    ├── responder/            # Phase 3 implementation + opengp_infer CLI
    ├── server/               # Standalone OpenAI-compatible HTTP server (opengp_server)
    └── distributed/          # Distributed node executor (opengp_executor)
```
