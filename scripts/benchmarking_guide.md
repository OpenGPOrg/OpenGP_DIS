# OpenGP Multi-Backend Benchmarking Guide

This guide explains how to build, run, and interpret reproducible CPU and GPU benchmarks comparing **OpenGP** (`opengp_infer`) against **llama.cpp**, **ik_llama.cpp**, and **mesh-llm** on identical GGUF models using [benchmark_backends.py](./benchmark_backends.py).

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
        ├── opengp.py          # OpenGP runner (opengp_infer)
        ├── llama_cpp.py       # mainline llama.cpp runner (llama-completion)
        ├── ik_llama_cpp.py    # ik_llama.cpp runner (llama-cli, optional --ik-rtr)
        └── mesh_llm.py        # mesh-llm local HTTP server runner (auto port + Skippy runtime)
```

### Default Binary Locations
By default, `runner.py` looks for binaries relative to the workspace root (`/path/to/fyp/`):

| Backend | Default Path | Override Flag |
| :--- | :--- | :--- |
| `opengp` | `Inference-System/build/opengp_infer` | `--opengp-bin` |
| `llama_cpp` | `others/llama_cpp/build/bin/llama-completion` | `--llama-cpp-bin` |
| `ik_llama_cpp` | `others/ik_llama_cpp/build/bin/llama-cli` | `--ik-llama-cpp-bin` |
| `mesh_llm` | `others/mesh-llm/target/release/mesh-llm` | `--mesh-llm-bin` |

Any missing binary is cleanly reported as `skipped` without aborting the rest of the benchmark.

---

## 2. Building Backends (CPU & CUDA)

### OpenGP
```bash
cd Inference-System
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
  cmake --build build -j$(nproc) --target llama-completion
  ```
- **ik_llama.cpp (CPU / CUDA):**
  ```bash
  cmake -B build -DGGML_CUDA=OFF   # or -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 on CUDA 12.0
  cmake --build build -j$(nproc) --target llama-cli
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
| `-m, --model` | `Inference-System/models/Qwen3-4B-Q4_K_M.gguf` | Path to GGUF model file |
| `-b, --backends` | `opengp,llama_cpp,ik_llama_cpp,mesh_llm` | Comma-separated subset of backends to run |
| `--device` | `cpu` | Execution device: `cpu`, `gpu`, or `auto` |
| `--gpu-flavor` | `auto` | GPU runtime for `mesh-llm`: `auto`, `cuda`, `vulkan`, `rocm`, `metal` |
| `--gpu-layers` | `999` | Offloaded GPU layers (`-ngl`) for `llama.cpp` / `ik_llama.cpp` |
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
| `--allow-prefix-cache` | off | Reuse identical prompt across runs (default **busts KV prefix cache** with unique per-iteration tags so persistent servers like `mesh-llm` cannot cheat prefill) |
| `--dataset` | none | Path to a real prompt dataset (`.json`, `.jsonl`, `.txt`: ShareGPT, OpenAI/HF `messages`, Alpaca/instruction, or line-delimited text) |
| `--dataset-format` | `auto` | Schema selector: `auto`, `sharegpt`, `messages`, `alpaca`, `txt` |
| `--dataset-seed` | `42` | Deterministic shuffle seed so every backend receives the exact same sampled prompts in the exact same order |
| `--min-prompt-chars` | `64` | Drop trivial/empty prompts shorter than this character count |
| `--max-prompt-chars` | `0` | Cap prompt length (`0` = auto-cap safely to `ctx_size - max_tokens` at ~3 chars/token so no backend overflows context) |
| `--json-out` | none | Write full per-iteration metrics + summary to JSON |
| `-v, --verbose` | off | Print backend failure logs and preserve server logs |

---

## 4. Standard Benchmark Recipes

Run all commands from the workspace root (`/path/to/fyp/`):

### A. Quick Smoke Test (CPU, ~1–2 minutes)
```bash
python3 Inference-System/scripts/benchmark_backends.py \
  -m Inference-System/models/Qwen3-4B-Q4_K_M.gguf \
  -b opengp,ik_llama_cpp \
  --device cpu -c 2048 -t 32 -n 3 --warmup 1 \
  --iter-cooldown 8 --backend-cooldown 20
```

### B. Full Thermally-Controlled CPU Benchmark (4 Backends, 20 Iterations)
```bash
python3 Inference-System/scripts/benchmark_backends.py \
  -m Inference-System/models/Qwen3-4B-Q4_K_M.gguf \
  -b opengp,llama_cpp,ik_llama_cpp,mesh_llm \
  --device cpu --ctx-size 2048 --kv-precision f16 \
  -t 128 -n 20 --warmup 2 \
  --iter-cooldown 10 --backend-cooldown 120 \
  --json-out results_cpu_4b.json
```
*(Add `--max-cpu-temp 65` on thin laptops if ambient temperature is high.)*

### C. Full CUDA GPU Benchmark (4 Backends, 100 Iterations)
```bash
python3 Inference-System/scripts/benchmark_backends.py \
  -m /path/to/model-Q4_K_M.gguf \
  -b opengp,llama_cpp,ik_llama_cpp,mesh_llm \
  --device gpu --gpu-flavor cuda --gpu-id 0 \
  --ctx-size 2048 --kv-precision f16 \
  -t 200 -n 100 --warmup 2 \
  --iter-cooldown 0 --backend-cooldown 5 \
  --json-out results_cuda.json
```

### C2. Unbiased Real-Data CUDA Benchmark (ShareGPT Dataset, vLLM Methodology)
Samples `N` realistic prompts deterministically (`--dataset-seed 42`) and feeds the exact same prompt sequence to all 4 backends, reporting **Aggregate Token-Weighted Throughput** (`sum(tokens) / sum(time)`) alongside per-request mean/median:
```bash
python3 Inference-System/scripts/benchmark_backends.py \
  -m /disk2/cse_g4_mesh/models/magnum-12b-v2-Q4_K_S.gguf \
  -b opengp,llama_cpp,ik_llama_cpp,mesh_llm \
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
  python3 Inference-System/scripts/benchmark_backends.py \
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
./Inference-System/build/opengp_reasoner \
  Inference-System/models/Qwen3-4B-Q4_K_M.gguf \
  --verify-pipeline 3 --device cpu \
  --prompt "Explain how distributed inference works in three concise sentences."
```
Expected: `Finite Check: PASS (0 NaN, 0 Inf)`, `Cosine Similarity : 1.0000000`, `Max Abs Diff : 0.000e+00`.

---

## 5. How to Interpret Results Fairly (Common Pitfalls)

1. **Prefill vs. Decode vs. Total Inference (`Infer ms`) vs. Wall Time (`Wall s`):**
   - **Prefill (`tok/s`)** measures prompt processing (compute-bound).
   - **Decode (`tok/s`)** measures autoregressive token generation (memory-bandwidth bound). Use **median decode** (`Decode med`) alongside mean±std to spot thermal-throttle outliers.
   - **Total Infer (`ms`)** = `prefill_ms + decode_ms`. This is the cleanest apples-to-apples end-to-end latency metric across CLI and server backends.
   - **Wall (`s`)** includes process startup + model `mmap` load for CLI runners (`opengp`, `llama_cpp`, `ik_llama_cpp`), whereas `mesh-llm` runs as a persistent HTTP daemon (zero per-request model load).
2. **`mesh-llm` CUDA Prefill Timer Artifact:**
   - On CUDA, `mesh-llm`'s Skippy runtime frequently reports `20,000–25,000 tok/s` prefill (mathematically exceeding the GPU's physical FLOP roofline) because its timer stops before `cudaStreamSynchronize()`. That unmeasured prefill work spills into `decode_ms`. Always compare **`Total Infer (ms)`** and **`Decode (tok/s)`** against `mesh-llm` on CUDA.
3. **Check `prompt_tokens` and `generated_tokens` in the JSON:**
   - Different backends apply slightly different default chat templates (e.g., OpenGP's Qwen chat wrapper adds ~10–18 template tokens compared to raw `ik_llama_cpp`). Higher `prompt_tokens` increases `prefill_ms` slightly even at identical `tok/s`.
   - Always verify every backend reached `max_tokens` (`generated_tokens`). If one backend emits EOS early on some iterations, its `Infer (ms)` will look artificially small — compare `decode_tps` and normalize `Infer (ms)` to equal token counts.
4. **CPU Thermal Throttling:**
   - On 15W laptop CPUs, sustained AVX2 load drops turbo clocks within ~15 seconds. Always use `--iter-cooldown 10 --backend-cooldown 120` (and/or `--max-cpu-temp`) and check the logged per-run `cpu_temp_c` in the JSON before drawing conclusions.
5. **Memory Fairness (`mmap` vs. `--ik-rtr`):**
   - By default, `ik_llama_cpp` is benchmarked **without `-rtr`** so all four engines use zero-copy `mmap` under identical memory budgets. Pass `--ik-rtr` only when explicitly studying the RAM-vs-speed trade-off of full-model weight repacking.

---

## 6. Quick JSON Inspection One-Liner

Inspect token counts, timings, and temperatures across saved `results_*.json` files:

```bash
python3 -c '
import glob, json, os
for f in sorted(glob.glob("results_*.json")):
    d = json.load(open(f))
    print(f"\n=== {os.path.basename(f)} ({d[\"config\"][\"device\"]}, {d[\"config\"][\"iterations\"]} iters) ===")
    for r in d["results"]:
        runs = r.get("runs", [])
        pt = [x["prompt_tokens"] for x in runs]
        gt = [x["generated_tokens"] for x in runs]
        temps = [x["cpu_temp_c"] for x in runs if x.get("cpu_temp_c") is not None]
        t_avg = f"{sum(temps)/len(temps):.1f}C" if temps else "-"
        print(f"  {r[\"backend\"]:<13} | ptok={min(pt)}..{max(pt):<3} gtok={min(gt)}..{max(gt):<3} | "
              f"prefill={r[\"avg_prefill_tps\"]:8.2f} | decode={r[\"avg_decode_tps\"]:6.2f} | "
              f"infer={r[\"avg_total_infer_ms\"]:7.1f}ms | wall={r[\"avg_wall_ms\"]/1000:5.2f}s | {t_avg}")
'
```
