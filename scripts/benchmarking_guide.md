# OpenGP Multi-Backend Benchmarking Guide

This guide explains how to build, run, and interpret reproducible CPU and GPU benchmarks comparing **OpenGP** (`opengp_infer`) against **llama.cpp**, **ik_llama.cpp**, and **mesh-llm** on the same GGUF file using [benchmark_backends.py](./benchmark_backends.py).

---

## 1. Suite Architecture

[benchmark_backends.py](./benchmark_backends.py) is a thin CLI entrypoint backed by the modular package in [bench/](./bench/):

```text
scripts/
├── benchmark_backends.py      # CLI entrypoint
├── benchmarking_guide.md      # This guide
└── bench/
    ├── runner.py              # Arg parser, cooldown orchestrator, summary table & JSON export
    ├── types.py               # BenchmarkConfig, RunResult, BackendSummary dataclasses
    ├── utils.py               # Hardware detection, CPU temp polling, cooldowns, prefix-cache busting
    └── backends/
        ├── base.py            # BenchmarkBackend interface
        ├── http_server.py     # Shared request timing and server lifecycle
        ├── opengp.py          # OpenGP server and CLI
        ├── llama_cpp.py       # mainline llama.cpp runner (llama-completion)
        ├── ik_llama_cpp.py    # ik_llama.cpp runner (llama-cli, optional --ik-rtr)
        └── mesh_llm.py        # mesh-llm local HTTP server runner (Skippy runtime)
```

### Measurement modes

The default `--measurement http` runs one local server at a time and sends non-streaming chat requests. Every backend uses the same client and timer. `--measurement native` exposes each engine’s own prefill and decode counters for tuning.

| Backend | Default HTTP executable | HTTP override | Native executable |
| --- | --- | --- | --- |
| OpenGP | `build/opengp_server` in this checkout | `--opengp-server-bin` | `build/opengp_infer` |
| llama.cpp | `others/llama_cpp/build/bin/llama-server` | `--llama-cpp-server-bin` | `llama-completion` |
| ik_llama.cpp | `others/ik_llama_cpp/build/bin/llama-server` | `--ik-llama-cpp-server-bin` | `llama-cli` |
| Mesh | `others/mesh-llm/target/release/mesh-llm` | `--mesh-llm-bin` | same server, native streaming diagnostics |

Supplying an existing CLI binary override selects native mode automatically. Missing requested binaries appear as skipped and give a nonzero process exit status. Other available backends still run.

---

## 2. Building Backends (CPU & CUDA)

### OpenGP
```bash
cd OpenGP_DIS
make
```
- `OPENGP_IQK_KQUANTS` defaults to `ON` (trimmed IQK AVX2 tiled CPU prefill GEMM).
- To build with IQK disabled for A/B testing:
  ```bash
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DOPENGP_IQK_KQUANTS=OFF && make
  ```
- **Ubuntu 24.04 + CUDA 12.0 compiler note:** If `nvcc` rejects system `g++-13` / `libstdc++-12`, pin GCC 11:
  ```bash
  cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=gcc-11 \
    -DCMAKE_CXX_COMPILER=g++-11 \
    -DCMAKE_CUDA_HOST_COMPILER=g++-11
  cmake --build build -j$(nproc)
  ```

### Competitor Backends (Optional, for Head-to-Head Runs)
- **llama.cpp (CPU / CUDA):**
  ```bash
  cmake -B build -DGGML_CUDA=OFF   # or -DGGML_CUDA=ON for CUDA
  cmake --build build -j$(nproc) --target llama-server llama-completion
  ```
- **ik_llama.cpp (CPU / CUDA):**
  ```bash
  cmake -B build -DLLAMA_BUILD_SERVER=ON -DGGML_CUDA=OFF   # or -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 on CUDA 12.0
  cmake --build build -j$(nproc) --target llama-server llama-cli
  ```
  *(Note: On CUDA 12.0 + RTX 40-series, `f8.cu` can fail `ptxas` under `sm_89`/`native`; passing `-DCMAKE_CUDA_ARCHITECTURES=86` resolves it cleanly.)*
- **mesh-llm:**
  ```bash
  cargo build --release --bin mesh-llm
  ```

---

## 3. CLI Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m, --model` | `OpenGP_DIS/models/Qwen3-4B-Q4_K_M.gguf` | Path to GGUF model file |
| `-b, --backends` | `opengp,llama_cpp,ik_llama_cpp,mesh_llm` | Comma-separated subset of backends to run |
| `--measurement` | `http` | Shared request timer or `native` phase diagnostics |
| `--order-seed` | random for default backend list | Shuffle and record execution order reproducibly. An explicit `-b` list retains its order unless a seed is supplied |
| `--port` | 19337 | Loopback HTTP port for each server |
| `--system-prompt` | You are a helpful assistant. | Shared HTTP system message. Pass an empty string for models requiring user-only messages |
| `--device` | `cpu` | Execution device: `cpu`, `gpu`, or `auto` |
| `--gpu-flavor` | `auto` | GPU runtime for `mesh-llm`: `auto`, `cuda`, `vulkan`, `rocm`, `metal` |
| `--gpu-layers` | automatic fit | Offloaded GPU layers (`-ngl`) for `llama.cpp` / `ik_llama.cpp` |
| `--gpu-id` | auto | GPU device index (sets `--gpu-id` and `CUDA_VISIBLE_DEVICES`) |
| `--kv-precision` | `f16` | KV cache dtype: `f16`, `f32`, `q8_0`, `q4_0` |
| `-c, --ctx-size` | `512` | Context window size (use `2048` for standard benchmarks) |
| `-t, --max-tokens` | `32` | Tokens to generate per iteration (`128` CPU / `200` GPU recommended) |
| `-n, --iterations` | `3` | Measured iterations per backend (`20` CPU / `50–100` GPU for publication numbers) |
| `--warmup` | `1` | Unmeasured warmup iterations per backend (populates OS page cache & JIT/CUDA caches) |
| `--threads` | `0` | CPU threads (`0` = each backend auto-detects optimal physical cores) |
| `--iter-cooldown` | `2.0` | Seconds to wait between iterations (`10.0` recommended on laptops) |
| `--backend-cooldown` | `15.0` | Seconds to wait between backends (`120.0` recommended on laptops) |
| `--max-cpu-temp` | `0.0` | Thermal guard in °C: polls CPU sensor and waits until temp drops below threshold (`0` = off) |
| `--ik-rtr` | off | Pass `-rtr` (runtime weight repacking) to `ik_llama.cpp` on CPU *(disables `mmap`, higher RAM)* |
| `--allow-prefix-cache` | off | Keep the HTTP server running across warmup and measured requests, allowing its normal prefix reuse |
| `--dataset` | none | Path to a real prompt dataset (`.json`, `.jsonl`, `.txt`: ShareGPT, OpenAI/HF `messages`, Alpaca/instruction, or line-delimited text) |
| `--dataset-format` | `auto` | Schema selector: `auto`, `sharegpt`, `messages`, `alpaca`, `txt` |
| `--dataset-seed` | `42` | Deterministic shuffle seed so every backend receives the exact same sampled prompts in the exact same order |
| `--min-prompt-chars` | `64` | Drop trivial/empty prompts shorter than this character count |
| `--max-prompt-chars` | `0` | Cap prompt characters (`0` estimates available context at three characters per token). Actual token counts depend on the tokenizer and template. |
| `--json-out` | none | Write full per-iteration metrics + summary to JSON |
| `-v, --verbose` | off | Print backend failure logs and preserve server logs |

---

## 4. Standard Benchmark Recipes

Run from the workspace root (the parent of this checkout and `others/`). Substitute your GGUF path for the example model.

### A. Quick Smoke Test (CPU, ~1–2 minutes)
```bash
python3 OpenGP_DIS/scripts/benchmark_backends.py \
  -m OpenGP_DIS/models/Qwen3-4B-Q4_K_M.gguf \
  -b opengp,ik_llama_cpp \
  --device cpu -c 2048 -t 32 -n 3 --warmup 1 \
  --iter-cooldown 8 --backend-cooldown 20
```

### B. Full Thermally-Controlled CPU Benchmark (4 Backends, 20 Iterations)
```bash
python3 OpenGP_DIS/scripts/benchmark_backends.py \
  -m OpenGP_DIS/models/Qwen3-4B-Q4_K_M.gguf \
  --order-seed 42 \
  --device cpu --ctx-size 2048 --kv-precision f16 \
  -t 128 -n 20 --warmup 2 \
  --iter-cooldown 10 --backend-cooldown 120 \
  --json-out results_cpu_4b.json
```
*(Add `--max-cpu-temp 65` on thin laptops if ambient temperature is high.)*

### C. Full CUDA GPU Benchmark (4 Backends, 100 Iterations)
```bash
python3 OpenGP_DIS/scripts/benchmark_backends.py \
  -m /path/to/model-Q4_K_M.gguf \
  --order-seed 42 \
  --device gpu --gpu-flavor cuda --gpu-id 0 \
  --ctx-size 2048 --kv-precision f16 \
  -t 200 -n 100 --warmup 2 \
  --iter-cooldown 0 --backend-cooldown 5 \
  --json-out results_cuda.json
```

### C2. Real-Data CUDA Benchmark (ShareGPT Dataset)
Samples `N` realistic prompts deterministically (`--dataset-seed 42`) and feeds the exact same prompt sequence to all 4 backends, reporting aggregate output tokens per second and mean request latency:
```bash
python3 OpenGP_DIS/scripts/benchmark_backends.py \
  -m /disk2/cse_g4_mesh/models/magnum-12b-v2-Q4_K_S.gguf \
  --order-seed 42 \
  --device gpu --gpu-flavor cuda --gpu-id 0 \
  --dataset /disk2/cse_g4_mesh/datasets/ShareGPT_V3_unfiltered_cleaned_split_no_imsorry.json \
  --dataset-seed 42 --min-prompt-chars 64 \
  --ctx-size 2048 --kv-precision f16 \
  -t 200 -n 100 --warmup 2 \
  --iter-cooldown 0 --backend-cooldown 5 \
  --json-out results_cuda_sharegpt_12b.json
```

### D. Quantized KV Cache Sweep (`f16` vs `q8_0` vs `q4_0`)
```bash
for kv in f16 q8_0 q4_0; do
  python3 OpenGP_DIS/scripts/benchmark_backends.py \
    -m /path/to/model-Q4_K_M.gguf \
    -b opengp,llama_cpp \
    --device gpu --gpu-flavor cuda --kv-precision "$kv" \
    -c 2048 -t 200 -n 20 --warmup 2 \
    --json-out "results_cuda_kv_${kv}.json"
done
```

### E. Distributed Pipeline Parity Verification (Mandatory After Reasoner / Kernel Changes)
Always verify bit-exact 3-stage pipeline slicing before trusting new speed numbers:
```bash
./OpenGP_DIS/build/opengp_reasoner \
  OpenGP_DIS/models/Qwen3-4B-Q4_K_M.gguf \
  --verify-pipeline 3 --device cpu \
  --prompt "Explain how distributed inference works in three concise sentences."
```
Expected: `Finite Check: PASS (0 NaN, 0 Inf)`, `Cosine Similarity : 1.0000000`, `Max Abs Diff : 0.000e+00`.

---

## 5. Reading a report

**HTTP output throughput** divides the total completion tokens by the sum of request durations. The timer starts before sending the POST and ends after reading the complete response body. It includes prompt processing, generation and transport. Startup, readiness probes, warmup and cooldown are outside the timer. With the default cache policy, each measured request is the first inference request to a newly started, ready server. First-request initialization can still contribute to the duration. Warmup can prime OS and driver caches. Use `--allow-prefix-cache` to measure repeated requests to a resident process instead.

**Request speedup** divides the baseline’s total request time by the candidate’s. Above 1.0 means the candidate finished sooner. The runner checks every scheduled iteration for successful responses, the same request payload hash (excluding the server-specific model ID), the same reported prompt length, the requested completion length and a length-limit finish. If any check fails, the comparison shows the matched count and the JSON lists excluded iterations and reasons. Individual backend rows summarize successful responses, including early stops. Equal token counts establish comparable lengths. Token IDs, chat templates and generated content can still differ.

**Native diagnostics** use each backend’s own phase boundaries. The printed prefill and decode rates divide the respective total reported counts by total phase time. In llama.cpp the decode counter measures single-token evaluations. OpenGP counts emitted tokens and includes sampling and printing in its decode timer. Mesh needs server-reported phase timings. Use native results to track changes within one engine and the default HTTP results for cross-engine latency.

**Device and order** affect results. Use comparable release builds, specify CPU threads for fixed-budget tests, and repeat across backend orders. On NVIDIA, the llama variants derive their auto-fit margin from the available VRAM and the requested utilization. Other devices use the runtime’s available placement controls. The OpenGP HTTP server supports automatic MoE placement. Use its native CLI for explicit MoE placement experiments. Record actual placement from backend logs (`--verbose`) when interpreting GPU results.

## 6. Inspecting saved results

```bash
python3 - results_cpu_4b.json <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as source:
    report = json.load(source)
for result in report["results"]:
    print(result["backend"], result["status"], len(result["runs"]), result["output_tps"])
for pair in report["comparisons"]:
    print(pair["candidate"], "relative to", pair["baseline"],
          pair["request_speedup"], "matched", pair["matched"], "excluded", pair["excluded"])
PYTHON
```
