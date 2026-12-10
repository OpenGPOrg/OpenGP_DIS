# OpenGP Inference System — Status & Architecture Snapshot (`main` @ `6a4b247`)

> **Purpose of This Document:** A complete memory-reload snapshot of where the OpenGP C++ Inference System stands today on the `main` branch (`6a4b247`), including direct answers on standalone vs. distributed readiness, system architecture diagrams, codebase structure, runtime mechanics, build/run commands, and a consolidated list of upcoming improvements at the end.

---

## 1. Executive Status: Where We Sit Right Now

* **Active Branch:** `main` at commit `6a4b247` (`Merge pull request #5 from OpenGPOrg/feat/openai-server`).
* **Recent Major Merges on `main`:**
  * **PR #4 (`cdd845c`):** Unified GPU fused graph execution, FlashAttention (`ggml_flash_attn_ext`), fused SwiGLU (`ggml_swiglu_split`), CUDA warmup, `d_head=48` FA, and **CUDA 256-stride KV read padding** (`pad_kv_stride = 256`).
  * **PR #5 (`6a4b247`):** Standalone OpenAI-compatible HTTP/SSE server (`opengp_server`), **512-token chunked prefill** (`kPrefillChunkSize = 512`) with `ggml_gallocr` OOM recovery, **`q8_0` / `q4_0` quantized KV cache**, and multi-backend benchmark scripts (`scripts/benchmark_backends.py`).

### Direct Answers on Distributed Readiness

| Question | Current Status on `main` (`6a4b247`) |
| :--- | :--- |
| **Is the system currently standalone?** | **Yes.** All 4 binaries (`opengp_perception`, `opengp_reasoner`, `opengp_infer`, `opengp_server`) run inside a single machine and a single OS process. |
| **Are layers already splittable?** | **Yes — locally at the engine level.** `ReasoningEngine` already supports contiguous `[start, end)` layer slicing via `LayerRange`, `--layer-start` / `--layer-end`, `ActivationPacket`, `ReasoningEngine::forward_packet()`, and local multi-stage simulation (`opengp_reasoner --verify-pipeline <K>`). |
| **Do we have an Orchestrator / Control Plane?** | **No — not implemented yet.** Nothing coordinates multiple nodes, assigns `LayerRange` slices across machines, manages session routing, or tracks worker health/VRAM. |
| **Do we have Network Management / Transport?** | **No — not implemented yet.** `ActivationPacket` exists only as an in-memory C++ struct; there is no TCP/gRPC/HTTP/RDMA serialization or streaming transport between machines, nor a node daemon to host `ReasoningEngine` remotely. |

---

## 2. System Architecture Diagrams

### 2.1 Current Single-Node End-to-End Architecture

```mermaid
flowchart LR
    Client["CLI (--prompt / -i) or OpenAI HTTP Client"] --> Entry{"Entrypoint"}
    Entry -->|CLI| Infer["opengp_infer"]
    Entry -->|HTTP / SSE| Server["opengp_server (/v1/chat/completions, /v1/models, /health)"]

    Infer --> P1
    Server --> P1

    subgraph P1["Phase 1: Perception (Host RAM / CPU)"]
        PT["PromptTemplate (ChatML / LLaMA-3 / Gemma)"] --> RE["DynamicRegex Pre-Tokenizer"]
        RE --> BPE["BPEEngine O(M log M)"]
        BPE --> EMB["EmbedTable (zero-VRAM mmap lookup)"]
    end

    P1 -->|"H_0 [n_tokens x d_model] + pos_ids"| P2

    subgraph P2["Phase 2: Reasoner (CUDA / Metal / Vulkan / CPU)"]
        WS["WeightStore (mmap + Resident GPU / Streamed Layers)"]
        KV["KVCache (f16 / f32 / q8_0 / q4_0) & RecurrentStateCache (SSM)"]
        RG["Chunked Prefill (512 tok) / Decode -> Fused Graph or Per-Layer"]
        WS --> RG
        KV --> RG
    end

    P2 -->|"H_L [n_tokens x d_model]"| P3

    subgraph P3["Phase 3: Responder (GPU / CPU LM Head + CPU Sampling)"]
        LM["LmHead (output.weight or tied token_embd)"] --> SMP["Sampler (RepPenalty + Temp + Top-K + Min-P + Top-P)"]
        SMP --> DET["Detokenizer (UTF-8 stream + EOT detection)"]
    end

    DET -->|"Next token ID (autoregressive loop)"| P1
    DET -->|"SSE token / stdout"| Client
```

### 2.2 Distributed Readiness Map (Implemented vs. Missing)

```mermaid
flowchart TB
    subgraph Missing["NOT YET IMPLEMENTED (Orchestrator & Network Plane)"]
        Orch["Orchestrator / Scheduler\n(Discovery, VRAM probing, LayerRange assignment, Session routing)"]
        Net["Network Management & Transport\n(Serialize/Compress ActivationPacket over TCP/gRPC/QUIC)"]
    end

    subgraph Exists["ALREADY IMPLEMENTED IN ENGINE (Single-Process Hooks)"]
        N0["Stage 0: Perception + Reasoner\nLayerRange [0, L1), final_norm=false"]
        N1["Stage 1..K-1: Reasoner Worker\nLayerRange [L1, L2), forward_packet()"]
        NK["Final Stage: Reasoner Tail + Responder\nLayerRange [Lk, N), final_norm=true -> LmHead + Sampler"]
    end

    Orch -. "assigns LayerRange & session" .-> N0
    Orch -. "assigns LayerRange & session" .-> N1
    Orch -. "assigns LayerRange & session" .-> NK

    N0 -->|"ActivationPacket (currently in-memory only)"| Net
    Net -->|"forward_packet(in, out)"| N1
    N1 -->|"ActivationPacket"| NK
```

---

## 3. Codebase Structure & Build Targets

### 3.1 CMake Targets (`CMakeLists.txt`)

| Target | Type | Purpose | Source Entry |
| :--- | :--- | :--- | :--- |
| `ggml` | Library (vendor) | Core tensor library + CUDA / Vulkan / Metal / CPU backends | `vendor/ggml/` |
| `opengp_perception_core` | Static lib | Phase 1: tokenization, chat templates, `mmap` embedding lookup | `src/perception/` |
| `opengp_reasoner_core` | Static lib | Phase 2: GGUF config, weights, KV/SSM cache, Transformer/SSM graphs | `src/reasoner/` |
| `opengp_responder_core` | Static lib | Phase 3: LM Head projection, sampling, UTF-8 detokenization | `src/responder/` |
| `opengp_perception` | Executable | Standalone CLI diagnostic for Phase 1 | `src/perception/main_perception.cpp` |
| `opengp_reasoner` | Executable | Standalone CLI & pipeline-split verifier (`--verify-pipeline`) | `src/reasoner/main_reasoner.cpp` |
| `opengp_infer` | Executable | Unified single-turn / interactive CLI (`Phase 1 -> 2 -> 3`) | `src/responder/main_infer.cpp` |
| `opengp_server` | Executable | OpenAI-compatible HTTP/SSE server with prefix KV reuse | `src/server/main_server.cpp` |

### 3.2 Directory Layout

```text
opengp/
├── CMakeLists.txt
├── Makefile
├── README.md
├── docs/
│   ├── architecture/
│   │   ├── OPENGP_DEVELOPER_GUIDE.md
│   │   └── SSM_HYBRID_ARCHITECTURE_PLAN.md
│   ├── CUDA_FlashAttention_GQA_Padding_Explained.pdf
│   ├── cuda_flash_attn_alignment_problem.md
│   └── OPENGP_STATUS_AND_ARCHITECTURE_SNAPSHOT.md  <-- (this doc)
├── include/
│   ├── perception/
│   │   ├── tokenizer_config.h   # Reads GGUF tokenizer.ggml.* metadata & chat template
│   │   ├── prompt_template.h    # Formats messages (ChatML, LLaMA-3, Gemma, raw)
│   │   ├── dynamic_regex.h      # Byte-class regex pre-tokenization (replaces std::regex)
│   │   ├── regex_patterns.h     # Pre-tokenizer regex definitions per model family
│   │   ├── bpe_engine.h         # O(M log M) BPE merge tournament
│   │   ├── embed_table.h        # Zero-VRAM Host mmap token_embd.weight row dequantization
│   │   └── perception_pipeline.h
│   ├── reasoner/
│   │   ├── backend_selector.h   # Runtime probing: CUDA -> Metal -> Vulkan -> CPU
│   │   ├── model_config.h       # ModelConfig, LayerRange, ReasoningOptions, KVPrecision
│   │   ├── weight_store.h       # Zero-copy mmap + VRAM budget greedy resident/streamed loader
│   │   ├── kv_cache.h           # Sparse per-attn-layer KV cache (F16, F32, Q8_0, Q4_0)
│   │   ├── recurrent_cache.h    # Conv1D + DeltaNet recurrent state for hybrid SSM models
│   │   ├── layer_graph.h        # Single-layer, final-norm, and fused-layer GGML graph builders
│   │   └── reasoner_engine.h    # ReasoningEngine + ActivationPacket + forward_packet()
│   ├── responder/
│   │   ├── lm_head.h            # GPU/CPU output projection (output.weight or tied token_embd)
│   │   ├── sampler.h            # Repetition penalty, temperature, top-k, min-p, top-p
│   │   ├── detokenizer.h        # BPE byte-to-UTF-8 decoder & EOT stop checks
│   │   └── responder_engine.h   # High-level init/sample/detokenize wrapper
│   └── server/
│       ├── http_server.h        # POSIX socket HTTP server with poll()-based graceful shutdown
│       └── mini_json.h          # Lightweight zero-dependency JSON parser/serializer
├── src/                         # Matching .cpp implementations + main_* executables
├── scripts/
│   ├── benchmark_backends.py    # Compares opengp_infer vs llama.cpp & mesh-llm
│   └── benchmark_igpu_vs_cpu.sh
└── vendor/ggml/                 # Self-contained vendored GGML + CUDA/Vulkan/Metal/CPU
```

---

## 4. How the Engine Works Under the Hood

### Phase 1 — Perception (`opengp::perception`)
1. Reads GGUF `tokenizer.ggml.*` metadata (`tokens`, `merges`, `scores`, `token_type`, `chat_template`, BOS/EOS/EOT IDs).
2. Applies `PromptTemplate` formatting, splits text via `DynamicRegex`, and encodes into BPE token IDs (`BPEEngine`).
3. Maps `token_embd.weight` via Host `mmap` (consuming **0.00 MB VRAM**) and dequantizes rows on demand into `H_0` (`[n_tokens * d_model]`, FP32) plus `pos_ids`.

### Phase 2 — Reasoner (`opengp::reasoner`)
1. **Backend Auto-Selection (`backend_selector.cpp`):** Priority order `CUDA -> Metal -> Vulkan -> CPU`. For Vulkan, discrete GPUs (`DISCRETE_GPU`) are prioritized over integrated GPUs (`INTEGRATED_GPU`), with `iGPU` shared-RAM heuristics and `OPENGP_DISABLE_VULKAN=1` override.
2. **Layer Slicing (`LayerRange`):** A `ReasoningEngine` loads and executes only `[range.start, range.end)`. Globals (`rope_freqs`) load everywhere; `output_norm` and `lm_head` only run when `should_apply_final_norm(n_layers)` is true (tail stage).
3. **Hybrid Weight Placement (`WeightStore`):** Memory-maps the GGUF weight blob once. Packs as many owned blocks as fit within `(vram_utilization * free_vram) - kv_bytes` into GPU VRAM (`resident`), and streams any overflow blocks layer-by-layer from Host `mmap` via a single-layer GPU staging buffer (`streamed`).
4. **KV Cache & Quantization (`KVCache`):**
   * Supports `f16` (default), `f32`, `q8_0` (~53% smaller than F16), and `q4_0` (~72% smaller than F16).
   * Allocates tensors **only** for attention layers (sparse allocation skips `GATED_DELTANET_SSM` layers cleanly).
   * Halves `--ctx-size` automatically at init if `kv_cache + 512 MB headroom` exceeds available VRAM.
5. **Graph Execution (`ReasoningEngine::forward` & `layer_graph.cpp`):**
   * **Chunked Prefill:** Prompts `> 512` tokens are sliced into `kPrefillChunkSize = 512` chunks inside `forward()`, keeping `ggml_gallocr` scratch memory bounded (~68 MB instead of multi-GB OOM spikes) with automatic OOM shrink recovery.
   * **Fused GPU Fast Path:** When all owned layers are `STANDARD_ATTENTION` and GPU-resident, `probe_gpu_fused_ops()` detects FlashAttention (`ggml_flash_attn_ext`) and fused SwiGLU (`ggml_swiglu_split`) support and builds one unified graph across all resident layers (eliminating per-layer CPU-GPU syncs and V-transpose buffers).
   * **CUDA 256-Stride KV Padding (`pad_kv_stride = 256`):** Pads `n_kv_read` up to the next multiple of `256` and supplies an `F16` `-INF` mask over padded slots so `ggml-cuda` stays on its packed GQA Tensor Core MMA path (`ncols1 = gqa_ratio`) instead of falling back to unbatched `ncols1 = 1`.
   * **Modular Distributed Handoff (`forward_packet`):** Accepts an `ActivationPacket`, verifies `in.next_layer == layer_range_.start`, runs `forward()`, and emits an updated `ActivationPacket` with `out.next_layer = layer_range_.end` and `final_norm_applied`.

### Phase 3 — Responder (`opengp::responder`)
1. **`LmHead`:** Loads `output.weight` (or falls back to tied `token_embd.weight`) onto GPU if VRAM permits, else CPU. Projects only the final token's hidden state `[d_model]` to `[vocab_size]` logits.
2. **`Sampler`:** Applies repetition penalty (`repeat_last_n`), temperature (`<= 0` = greedy), top-k, min-p, and top-p nucleus filtering.
3. **`Detokenizer`:** Converts token IDs back to UTF-8 text and detects EOT/EOS stop tokens dynamically from GGUF metadata.

### Phase 4 — OpenAI HTTP Server (`opengp_server`)
* Pure POSIX-socket single-worker HTTP/1.1 + SSE server using `poll()` for clean `Ctrl+C` exit.
* **Endpoints:** `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (`stream: true` SSE and `stream: false` JSON).
* **Prefix KV Cache Reuse:** Tracks `cached_tokens_` across consecutive requests and calls `truncate_kv_cache(common_prefix)` so multi-turn chats only prefill newly appended tokens.

---

## 5. Build & Run Commands Reference

### Build
```bash
cd /media/vithurshan/vithu/opengp/ggml/opengp
make                              # Release build in ./build (auto-detects CUDA / Metal / Vulkan)
make clean                        # Clean only OpenGP objects/binaries (keeps vendor/ggml CUDA kernels)
make distclean                    # Wipe entire ./build directory

# Explicit Vulkan build alongside or instead of CUDA:
cmake -B build -DCMAKE_BUILD_TYPE=Release -DOPENGP_VULKAN=ON
cmake --build build -j4
```

### Run End-to-End CLI (`opengp_infer`)
```bash
./build/opengp_infer --model models/Qwen3-4B-Q5_K_M.gguf \
  --ctx-size 4096 --max-tokens 512 --vram-util 0.90 --kv-precision f16 \
  --prompt "Explain FlashAttention."

# Quantized KV cache for long context on smaller GPUs (q8_0 or q4_0)
./build/opengp_infer --model models/Qwen3-8B-Q8_0.gguf \
  --ctx-size 16384 --kv-precision q8_0 --vram-util 0.90 -i
```

### Run OpenAI-Compatible Server (`opengp_server`)
```bash
# Localhost only (recommended when behind SSH tunnel or reverse proxy):
./build/opengp_server models/Qwen3-8B-Q8_0.gguf --host 127.0.0.1 --port 8080 --ctx-size 40960 --vram-util 0.90

# Exposed on all interfaces (current default is 0.0.0.0):
./build/opengp_server models/Qwen3-4B-Q5_K_M.gguf --port 8080 --ctx-size 8192 --kv-precision q8_0
```

### Test Layer Slicing & Local Pipeline Simulation (`opengp_reasoner`)
```bash
# Run only layers [0, 18)
./build/opengp_reasoner --model models/Qwen3-4B-Q5_K_M.gguf --layer-start 0 --layer-end 18

# Split model across K=3 virtual stages in-process and verify numeric parity against full pass
./build/opengp_reasoner --model models/Qwen3-4B-Q5_K_M.gguf --verify-pipeline 3
```

### Benchmark Harness (`scripts/benchmark_backends.py`)
```bash
python3 scripts/benchmark_backends.py --model models/Qwen3-4B-Q5_K_M.gguf --ctx 4096
```

---

## 6. Verified Performance Snapshot (`Qwen3-4B-Q5_K_M`, RTX 3060 Laptop GPU)

* **CUDA 256-Stride KV Padding (`pad_kv_stride = 256`):** Prevented the `ggml-cuda` silent fallback (`gqa_opt_applies = false -> ncols1 = 1` reading KV 4x per token). On `llama.cpp` A/B testing (`d=4096`), unpadded `n_kv` dropped CUDA decode from `64.52 tok/s` to `39.93 tok/s` (`-38.1%`).
* **OpenGP (`main`) vs. Upstream `llama.cpp` (`ed2153e`), F16 KV, FA=ON:**
  * Thermally unthrottled **Small (`ctx=1024`)**: OpenGP achieves **94–95%** of `llama-bench` end-to-end throughput (`89.87` vs. `95.65 tok/s` at 25/75; `130.73` vs. `137.42 tok/s` at 50/50).
  * `pp=1024` prefill: OpenGP `2801.2 tok/s` vs. `llama-bench` `2838.5 tok/s` (within **1.3%**).
  * **Full 6 GB VRAM residency:** `36/36` layers resident (`2445.7 MB` weights + `1152.0 MB` KV) even at `ctx=8192`.

---

## 7. Improvements & Next Steps (Planned / Discussed)

> This section captures both the **missing distributed orchestrator/networking layer** (to align with the Python reference architecture) and **single-node engine/server optimizations** previously discussed.

### A. Distributed Orchestrator & Network Management (Upcoming Major Work)
1. **Worker Node Daemon (`opengp_worker`):** Wrap `ReasoningEngine` (and optional `PerceptionPipeline` / `RespondingEngine` for Stage 0 / Tail) in a lightweight network service listening for session setup, KV allocation, `forward_packet`, and KV reset/truncate RPCs.
2. **Orchestrator / Control Plane:**
   * Node registration & capability discovery (free VRAM, GPU/CPU backend type, measured bandwidth/latency).
   * Automatic `LayerRange` partitioning across heterogeneous machines based on VRAM capacity.
   * Request scheduler & pipeline coordinator driving `Stage 0 -> Stage 1 -> ... -> Stage K-1` sessions.
3. **Network Transport for `ActivationPacket`:**
   * Binary framing / serialization (replacing host-only `std::vector<float>` passing) over TCP / gRPC / QUIC.
   * Optional activation compression (`FP32 -> FP16` or `INT8/Q8_0` quantization over the wire) to cut WAN/LAN latency by 2x–4x during prefill.
4. **Distributed KV & Session State Coordination:** Per-request `session_id` tracking so every worker keeps its local `KVCache` / `RecurrentStateCache` aligned during decode, prefix truncation, or client disconnect/timeout.

### B. Single-Node Engine & Server Improvements Previously Discussed
5. **Decode Compute Graph Reuse / CUDA Graphs (`~5–8%` gap vs. `llama.cpp`):** Cache the `ggml_cgraph` + `ggml_gallocr` allocation across the 256-token padding window instead of rebuilding and reserving the graph on every single decode step.
6. **GPU-Side Token Embedding Lookup:** Move single-token decode embedding lookup (`ggml_get_rows` on `token_embd`) to GPU when `token_embd` is already resident on GPU for `LmHead`, avoiding host mmap + H2D copy per token.
7. **Server Binding Default & Security (`opengp_server`):** Revert default `--host` back from `0.0.0.0` to `127.0.0.1` (allowing `--host 0.0.0.0` opt-in), add optional Bearer API key auth, and recommend TLS reverse proxy (Nginx/Caddy) for HTTPS clients.
8. **Batched / Concurrent Request Handling (`B > 1`):** Support multi-request batching inside `ReasoningEngine` so model weights are read once per step across concurrent users (turning weight reads from GEMV into GEMM).
9. **Optional Upstream `ggml` PR (Diagnostic Only):** Submit a zero-overhead one-time `GGML_LOG_DEBUG` warning in `ggml-cuda/fattn.cu` when `n_kv % 256 != 0` disables `gqa_opt_applies`, preventing silent ~40–50% slowdowns for other GGML engine authors.
