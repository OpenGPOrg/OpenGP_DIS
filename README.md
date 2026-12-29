# OpenGP: Modular, Distributed-Ready C++ LLM Inference Engine

**OpenGP** is a self-contained C++17 LLM inference engine built from first principles on vendored GGML/GGUF (`vendor/ggml/`). It splits LLM execution into three independent, noun-named phases:

1. **Perception (`perception`)** — Prompt templating, dynamic regex pre-tokenization, $\mathcal{O}(M \log M)$ BPE merge tournament, zero-VRAM Host `mmap` `token_embd.weight` lookup, and $H_0 \in \mathbb{R}^{n \times d_{\text{model}}}$ assembly.
2. **Reasoner (`reasoner`)** — Model-agnostic Transformer / Hybrid SSM / Sparse MoE graph execution (`RMSNorm`, `Q/K/V`, optional `QK-Norm`, `V-Norm`, `RoPE` `NORM`/`NEOX`, unified `MHA/GQA/MQA`, interleaved `SWA`, `Gated DeltaNet SSM`, `SwiGLU`/`GeGLU`, top-K `MoE` with shared/dual-branch experts), fixed upfront KV Cache with init-time auto-halving, bounded per-layout GPU LRU expert cache with zero-copy Host-`mmap` CPU offload, NVIDIA CUDA + Apple Metal + Vulkan (AMD/Intel/iGPU) + multi-threaded CPU auto-fallback, and modular `[layer_start .. layer_end)` slicing for distributed execution.
3. **Responder (`responder`)** — Unembedding `lm_head` (`output.weight` or tied fallback, optional logit softcapping, auto GPU/CPU), Repetition Penalty + Temperature + Top-K + Min-P + Top-P Nucleus `Sampler`, dynamic EOT stop detection, streaming UTF-8 `Detokenizer`, and autoregressive Decode loop.

> 📖 **Architecture & Deep Dive:** See [`docs/architecture/OPENGP_DEVELOPER_GUIDE.md`](docs/architecture/OPENGP_DEVELOPER_GUIDE.md) for the complete inference flow diagrams, module API reference, and VRAM/RAM layout.

---

## Distributed Activation Compression

TCP (`ipv4_tcp`) and `libp2p` support **lossless cross-host prefill activation compression** (`split-zstd-crc32-v1`) with CRC32 verification and automatic raw fallback when payloads do not shrink. See [`docs/ACTIVATION_COMPRESSION.md`](docs/ACTIVATION_COMPRESSION.md) for wire layout, eligibility rules, and protocol details.

### Prerequisites (Both Head and Worker Nodes)
CMake auto-detects **Zstandard (`libzstd`)** and **zlib** development files. If either is missing on a host, CMake emits `OpenGP: missing Zstd or zlib development files, using raw activations` and compiles a raw-only executor.

- **Ubuntu / Debian:** `sudo apt install -y libzstd-dev zlib1g-dev`
- **Arch / Manjaro:** `sudo pacman -S zstd zlib`
- **Fedora / RHEL:** `sudo dnf install -y libzstd-devel zlib-devel`
- **macOS (Homebrew):** `brew install zstd zlib`
- **No-`sudo` Linux servers (static install into `~/.local`):**
  ```bash
  mkdir -p ~/.local/src ~/.local/lib ~/.local/include && cd ~/.local/src
  curl -fsSL https://github.com/facebook/zstd/releases/download/v1.5.6/zstd-1.5.6.tar.gz | tar xz
  make -C zstd-1.5.6/lib -j"$(nproc)" libzstd.a
  cp zstd-1.5.6/lib/libzstd.a ~/.local/lib/
  cp zstd-1.5.6/lib/zstd.h zstd-1.5.6/lib/zstd_errors.h zstd-1.5.6/lib/zdict.h ~/.local/include/
  # Only if /usr/include/zlib.h is also missing:
  # curl -fsSL https://zlib.net/zlib-1.3.1.tar.gz | tar xz
  # (cd zlib-1.3.1 && ./configure --prefix="$HOME/.local" --static && make -j"$(nproc)" install)
  ```

### Build & Verify Compression Support
```bash
# Standard build (auto-detects CUDA/Metal/Vulkan + Zstd/zlib):
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOPENGP_BUILD_TESTS=ON
# For no-sudo ~/.local install above, also pass:
#   -DCMAKE_PREFIX_PATH="$HOME/.local" \
#   -DOPENGP_ZSTD_INCLUDE="$HOME/.local/include" \
#   -DOPENGP_ZSTD_LIBRARY="$HOME/.local/lib/libzstd.a"

# Confirm CMake prints: "OpenGP: lossless activation compression available"
cmake --build build --target opengp_executor activation_codec_test -j"$(nproc)"
ctest --test-dir build -V                            # expect: "compression available: 1"
python3 -m unittest discover -s coordinator/tests
```
To compile a raw-only binary explicitly, pass `-DOPENGP_ACTIVATION_COMPRESSION=OFF`.

### Running & Toggling at Runtime
- **Run both the updated Coordinator (`coordinator/coordinator.py`) and updated executors** on all participating hosts. An older coordinator or a raw-only peer leaves the edge uncompressed.
- **Cross-host negotiation:** Compression activates automatically on forward edges between hosts with different hostnames (use `node.activation_host_id` in config to override for containers or duplicate hostnames).
- **Verify it is active:** Check the head startup log for `[Executor] Remote prefill to <peer> uses split-zstd-crc32-v1` and per-request logs for `[Activation] Prefill payload <raw> -> <compressed> bytes`.
- **Disable at runtime:** Pass `--no-activation-compression` on the head (or set `"activation_compression": false` under `"communicator"` in the head JSON config) to fall back to raw transport session-wide without rebuilding.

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

Build the distributed executor (install `libzstd` + `zlib` dev packages first to enable [lossless prefill compression](#distributed-activation-compression)):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target opengp_executor -j$(nproc)
```

Start the Coordinator on a reachable host/VM:

```bash
pip install -r coordinator/requirements.txt
python3 coordinator/coordinator.py --host 0.0.0.0 --port 8765
```

Configure `config/executor_config.json` on each node:
- Set `"transport"` to `"vsi_p2p"` (WAN IPv6/IPv4 UDP via `VSI_P2P` signaling) or `"ipv4_tcp"` (direct LAN TCP).
- Set `coordinator.ws_url` (`ws://<COORDINATOR_IP>:8765`), and for `"vsi_p2p"` set `communicator.vsi_p2p.signaling_ws_url` (`ws://<SIGNALING_IP>:8766`).
- Place the same `.gguf` file inside `models/` on every participating node.

Start volunteer worker(s) and Head:

```bash
# On volunteer worker node(s):
./build/opengp_executor --config config/executor_config.json --role worker

# On Head node (runs Perception, Stage 0, LmHead & Sampler):
./build/opengp_executor --config config/executor_config.json \
  --role head \
  --model your_model.gguf \
  --ctx-size 4096 \
  --max-tokens 256 \
  --min-nodes 2 \
  --prompt "Explain how pipeline-parallel LLM inference works."
```

See [`docs/DISTRIBUTED_PHASE1_SETUP_GUIDE.md`](docs/DISTRIBUTED_PHASE1_SETUP_GUIDE.md) for the full LAN + WAN setup walkthrough.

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
├── config/                   # Executor JSON configs & VSI_P2P congestion profiles
├── coordinator/              # Python WebSocket Coordinator & hardware-aware LayerPlanner
├── docs/
│   ├── architecture/OPENGP_DEVELOPER_GUIDE.md
│   └── DISTRIBUTED_PHASE1_SETUP_GUIDE.md
├── vendor/
│   ├── ggml/                 # Self-contained GGML, GGUF, CPU SIMD, CUDA, Metal & Vulkan backends
│   └── vsi_p2p/              # Vendored VSI_P2P NAT traversal & reliable UDP transfer core
├── include/
│   ├── perception/           # Phase 1 headers (TokenizerConfig, BpeEngine, EmbedTable, PerceptionPipeline)
│   ├── reasoner/             # Phase 2 headers (BackendSelector, ModelConfig, WeightStore, KVCache, LayerGraph, ReasoningEngine)
│   ├── responder/            # Phase 3 headers (LmHead, Sampler, Detokenizer, RespondingEngine)
│   └── distributed/          # Distributed ICommunicator, TCP/VSI_P2P transports, SystemProbe & Executor
└── src/
    ├── perception/           # Phase 1 implementation + opengp_perception CLI
    ├── reasoner/             # Phase 2 implementation + opengp_reasoner CLI
    ├── responder/            # Phase 3 implementation + opengp_infer CLI
    ├── server/               # Standalone OpenAI-compatible HTTP server (opengp_server)
    └── distributed/          # Distributed node executor (opengp_executor)
```
