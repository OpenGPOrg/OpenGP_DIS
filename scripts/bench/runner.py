"""CLI runner, cooldown orchestrator, summary printer, and JSON exporter."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .backends import DEFAULT_BACKEND_ORDER, get_backend
from .dataset import load_dataset_prompts
from .types import BackendSummary, BenchmarkConfig
from .utils import (
    cooldown_sleep,
    detect_gpu_flavor,
    detect_hardware_info,
    read_gpu_vram_mb,
    read_meminfo_mb,
)

BENCH_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = BENCH_DIR.parent
INFERENCE_SYSTEM_DIR = SCRIPTS_DIR.parent
WORKSPACE_ROOT = INFERENCE_SYSTEM_DIR.parent

DEFAULT_MODEL = INFERENCE_SYSTEM_DIR / "models" / "Qwen3-4B-Q4_K_M.gguf"
DEFAULT_OPENGP_BIN = INFERENCE_SYSTEM_DIR / "build" / "opengp_infer"
DEFAULT_LLAMA_CPP_BIN = WORKSPACE_ROOT / "others" / "llama_cpp" / "build" / "bin" / "llama-completion"
DEFAULT_IK_LLAMA_CPP_BIN = WORKSPACE_ROOT / "others" / "ik_llama_cpp" / "build" / "bin" / "llama-cli"
DEFAULT_MESH_LLM_BIN = WORKSPACE_ROOT / "others" / "mesh-llm" / "target" / "release" / "mesh-llm"

DEFAULT_PROMPT = (
    "Explain in detail how transformer neural networks process text from raw input strings "
    "through tokenization, embeddings, positional encoding, multi-head self-attention, "
    "key-value caching, feed-forward networks, residual connections, RMS normalization, "
    "and autoregressive token sampling. Please write a clear and concise technical summary "
    "covering each stage and how memory bandwidth affects prefill versus decode latency "
    "on multi-core CPUs."
)


def print_summary(
    summaries: list[BackendSummary],
    config: BenchmarkConfig,
    hw_info: dict[str, Any],
    dataset_info: dict[str, Any] | None = None,
) -> None:
    width = 104
    print("\n" + "=" * width)
    print("                           INFERENCE BACKEND BENCHMARK SUMMARY")
    print("=" * width)
    print(f"CPU         : {hw_info['cpu_model']} ({hw_info['logical_cpus']} logical CPUs)")
    if hw_info.get("host_ram_total_mb"):
        print(
            f"Host RAM    : {hw_info['host_ram_avail_mb']} / {hw_info['host_ram_total_mb']} MiB available"
            f" (guard: min_free={config.min_free_ram_mb} MiB, max_swap_growth={config.max_swap_growth_mb} MiB, "
            f"timeout={config.run_timeout_s:.0f}s)"
        )
    if hw_info.get("gpus"):
        print(f"GPU(s)      : {'; '.join(hw_info['gpus'])}")
    print(f"Model       : {config.model}")
    if dataset_info:
        print(
            f"Dataset     : {dataset_info['path']} (fmt={dataset_info['format']}, "
            f"n={dataset_info['selected']}, seed={dataset_info['seed']}, "
            f"chars={dataset_info['min_prompt_chars']}..{dataset_info['max_prompt_chars']} "
            f"avg={dataset_info['avg_prompt_chars']})"
        )
    device_desc = config.device
    if config.device != "cpu":
        flavor = detect_gpu_flavor() if config.gpu_flavor == "auto" else config.gpu_flavor
        ngl = config.gpu_layers if config.gpu_layers is not None else 999
        device_desc += (
            f" (flavor={flavor}, ngl={ngl}, vram_util={config.vram_util:.2f}, "
            f"moe={config.moe_mode}, auto_fit={'on' if config.auto_fit else 'off'}"
            + (f", gpu_id={config.gpu_id}" if config.gpu_id is not None else "")
            + ")"
        )
    print(f"Device      : {device_desc} | Threads: {'auto' if config.threads == 0 else config.threads}")
    print(
        f"Config      : ctx={config.ctx_size}, kv={config.kv_precision}, max_tokens={config.max_tokens}, "
        f"iters={config.iterations}, warmup={config.warmup}, "
        f"cooldown={config.iter_cooldown:.1f}s/{config.backend_cooldown:.1f}s"
        + (f", max_temp={config.max_cpu_temp:.0f}C" if config.max_cpu_temp > 0 else "")
    )
    print("-" * width)
    print(
        f"{'Backend':<14} | {'Status':<7} | {'Prefill mean+/-std':<19} | "
        f"{'Decode mean+/-std':<18} | {'Decode med':<10} | {'Infer (ms)':<10} | {'Wall (s)':<8}"
    )
    print("-" * width)

    opengp_summary = next((s for s in summaries if s.backend == "opengp" and s.status == "ok"), None)

    for s in summaries:
        if s.status != "ok":
            print(
                f"{s.backend:<14} | {s.status:<7} | {'-':<19} | {'-':<18} | {'-':<10} | {'-':<10} | {'-':<8}"
            )
            if s.reason:
                print(f"  -> {s.reason}")
            continue
        p_str = f"{s.avg_prefill_tps:7.2f} +/- {s.std_prefill_tps:5.2f}"
        d_str = f"{s.avg_decode_tps:6.2f} +/- {s.std_decode_tps:4.2f}"
        m_str = f"{s.median_decode_tps:7.2f}"
        i_str = f"{s.avg_total_infer_ms:8.1f}"
        w_str = f"{s.avg_wall_ms / 1000.0:6.2f}s"
        print(
            f"{s.backend:<14} | {'OK':<7} | {p_str:<19} | {d_str:<18} | {m_str:<10} | {i_str:<10} | {w_str:<8}"
        )

    if opengp_summary:
        print("-" * width)
        print("Relative to OpenGP (ratio > 1.0x means competitor is faster; < 1.0x means OpenGP is faster):")
        for s in summaries:
            if s.backend == "opengp" or s.status != "ok":
                continue
            p_ratio = (s.avg_prefill_tps / opengp_summary.avg_prefill_tps) if opengp_summary.avg_prefill_tps > 0 else 0.0
            d_ratio = (s.avg_decode_tps / opengp_summary.avg_decode_tps) if opengp_summary.avg_decode_tps > 0 else 0.0
            t_ratio = (opengp_summary.avg_total_infer_ms / s.avg_total_infer_ms) if s.avg_total_infer_ms > 0 else 0.0
            print(
                f"  {s.backend:<13} / opengp : Prefill {p_ratio:5.2f}x | "
                f"Decode {d_ratio:5.2f}x | Total-Infer Speedup {t_ratio:5.2f}x"
            )
    if dataset_info:
        print("-" * width)
        print("Aggregate Token-Weighted Throughput (total_tokens / total_time; unbiased for variable-length datasets):")
        for s in summaries:
            if s.status != "ok":
                continue
            print(
                f"  {s.backend:<14} : Prefill {s.total_prefill_tps:8.2f} tok/s ({s.total_prompt_tokens:>7} tok) | "
                f"Decode {s.total_decode_tps:7.2f} tok/s ({s.total_generated_tokens:>7} tok)"
            )
    print("=" * width)


def parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(
        description="Benchmark OpenGP against llama.cpp, ik_llama.cpp, and mesh-llm on the same GGUF model."
    )
    parser.add_argument("-m", "--model", type=Path, default=DEFAULT_MODEL, help="Path to GGUF model file")
    parser.add_argument(
        "-b", "--backends",
        default=",".join(DEFAULT_BACKEND_ORDER),
        help=f"Comma-separated backends to benchmark ({','.join(DEFAULT_BACKEND_ORDER)})",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu", "auto"], help="Target execution device")
    parser.add_argument(
        "--gpu-flavor",
        default="auto",
        choices=["auto", "cuda", "vulkan", "rocm", "metal"],
        help="GPU runtime flavor for mesh-llm when --device gpu (default: auto-detect)",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=None,
        help="Number of GPU layers (-ngl) for llama.cpp / ik_llama.cpp when --device gpu/auto (default: 999)",
    )
    parser.add_argument("--gpu-id", type=int, default=None, help="GPU device index (sets --gpu-id / CUDA_VISIBLE_DEVICES)")
    parser.add_argument(
        "--kv-precision",
        default="f16",
        choices=["f16", "f32", "q8_0", "q4_0"],
        help="KV cache precision for OpenGP, llama.cpp, and ik_llama.cpp (default: f16)",
    )
    parser.add_argument("-n", "--iterations", type=int, default=3, help="Measured iterations per backend")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations per backend")
    parser.add_argument("-t", "--max-tokens", type=int, default=32, help="Tokens to generate per iteration")
    parser.add_argument("-c", "--ctx-size", type=int, default=512, help="Context window size")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = backend auto-detect)")
    parser.add_argument("-p", "--prompt", default=DEFAULT_PROMPT, help="Prompt text (used when --dataset is not set)")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to prompt dataset (.json/.jsonl/.txt: ShareGPT, OpenAI messages, Alpaca, or plain text)",
    )
    parser.add_argument(
        "--dataset-format",
        default="auto",
        choices=["auto", "sharegpt", "messages", "alpaca", "txt"],
        help="Dataset schema format (default: auto-detect)",
    )
    parser.add_argument(
        "--dataset-seed",
        type=int,
        default=42,
        help="Deterministic shuffle seed for sampling --iterations prompts from --dataset (default: 42)",
    )
    parser.add_argument(
        "--min-prompt-chars",
        type=int,
        default=64,
        help="Minimum prompt character length when filtering --dataset (default: 64)",
    )
    parser.add_argument(
        "--max-prompt-chars",
        type=int,
        default=0,
        help="Maximum prompt character length when filtering --dataset (0 = auto-cap safely to ctx-size)",
    )
    parser.add_argument(
        "--iter-cooldown",
        type=float,
        default=2.0,
        help="Mini cooldown buffer in seconds between measured iterations (default: 2.0; 0 to disable)",
    )
    parser.add_argument(
        "--backend-cooldown",
        type=float,
        default=15.0,
        help="Big cooldown buffer in seconds between backends to prevent thermal throttling (default: 15.0; 0 to disable)",
    )
    parser.add_argument(
        "--max-cpu-temp",
        type=float,
        default=0.0,
        help="Optional thermal guard: wait until CPU cools below this temperature in C before next run (0 = off)",
    )
    parser.add_argument("--opengp-bin", type=Path, default=DEFAULT_OPENGP_BIN, help="Path to opengp_infer")
    parser.add_argument("--llama-cpp-bin", type=Path, default=DEFAULT_LLAMA_CPP_BIN, help="Path to llama-completion")
    parser.add_argument("--ik-llama-cpp-bin", type=Path, default=DEFAULT_IK_LLAMA_CPP_BIN, help="Path to ik_llama.cpp llama-cli")
    parser.add_argument(
        "--ik-rtr",
        action="store_true",
        help="Enable runtime repacking (-rtr) for ik_llama.cpp on CPU (higher speed, disables mmap / higher RAM)",
    )
    parser.add_argument(
        "--ik-moe-cache-mb",
        type=int,
        default=0,
        help="Enable ik_llama.cpp VRAM MoE cache (-cmoe --moe-cache-mib N) on GPU (0 = use --fit instead)",
    )
    parser.add_argument(
        "--llama-n-cpu-moe",
        type=int,
        default=None,
        help="Override llama.cpp MoE CPU offload on GPU: >0 passes -ncmoe N, <0 passes -cmoe (default: use --fit)",
    )
    parser.add_argument(
        "--vram-util",
        type=float,
        default=0.85,
        help="Max fraction of free VRAM for OpenGP and mesh-llm --max-vram (default: 0.85)",
    )
    parser.add_argument(
        "--moe-mode",
        default="auto",
        choices=["auto", "resident", "gpu-cache", "host-cpu"],
        help="OpenGP MoE execution policy on GPU (default: auto)",
    )
    parser.add_argument(
        "--no-auto-fit",
        action="store_true",
        help="Disable native --fit auto-offload on llama.cpp and ik_llama.cpp when --device gpu/auto",
    )
    parser.add_argument(
        "--run-timeout",
        type=float,
        default=180.0,
        help="Hard per-iteration timeout in seconds before killing a hung backend process group (default: 180; 0 = off)",
    )
    parser.add_argument(
        "--min-free-ram-mb",
        type=int,
        default=3072,
        help="VM safety guard: abort backend if host MemAvailable drops below this MiB floor (default: 3072; 0 = off)",
    )
    parser.add_argument(
        "--max-swap-growth-mb",
        type=int,
        default=1024,
        help="VM safety guard: abort backend if host swap grows by more than this MiB during a run (default: 1024; 0 = off)",
    )
    parser.add_argument("--mesh-llm-bin", type=Path, default=DEFAULT_MESH_LLM_BIN, help="Path to mesh-llm")
    parser.add_argument("--mesh-port", type=int, default=19337, help="Port for local mesh-llm server")
    parser.add_argument(
        "--allow-prefix-cache",
        action="store_true",
        help="Reuse identical prompt across runs (allows persistent servers like mesh-llm to hit KV prefix cache)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output file path")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print failure details and keep server logs")

    ns = parser.parse_args(argv)
    return BenchmarkConfig(
        model=ns.model,
        backends=[b.strip() for b in ns.backends.split(",") if b.strip()],
        device=ns.device,
        gpu_flavor=ns.gpu_flavor,
        gpu_layers=ns.gpu_layers,
        gpu_id=ns.gpu_id,
        kv_precision=ns.kv_precision,
        iterations=ns.iterations,
        warmup=ns.warmup,
        max_tokens=ns.max_tokens,
        ctx_size=ns.ctx_size,
        threads=ns.threads,
        prompt=ns.prompt,
        dataset=ns.dataset,
        dataset_format=ns.dataset_format,
        dataset_seed=ns.dataset_seed,
        min_prompt_chars=ns.min_prompt_chars,
        max_prompt_chars=ns.max_prompt_chars,
        allow_prefix_cache=ns.allow_prefix_cache,
        iter_cooldown=ns.iter_cooldown,
        backend_cooldown=ns.backend_cooldown,
        max_cpu_temp=ns.max_cpu_temp,
        opengp_bin=ns.opengp_bin,
        llama_cpp_bin=ns.llama_cpp_bin,
        ik_llama_cpp_bin=ns.ik_llama_cpp_bin,
        ik_rtr=ns.ik_rtr,
        ik_moe_cache_mb=ns.ik_moe_cache_mb,
        llama_n_cpu_moe=ns.llama_n_cpu_moe,
        vram_util=ns.vram_util,
        moe_mode=ns.moe_mode,
        auto_fit=not ns.no_auto_fit,
        run_timeout_s=ns.run_timeout,
        min_free_ram_mb=ns.min_free_ram_mb,
        max_swap_growth_mb=ns.max_swap_growth_mb,
        mesh_llm_bin=ns.mesh_llm_bin,
        mesh_port=ns.mesh_port,
        json_out=ns.json_out,
        verbose=ns.verbose,
    )


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    if not config.model.is_file():
        print(f"[-] Error: Model file not found: {config.model}", file=sys.stderr)
        return 1

    dataset_info: dict[str, Any] | None = None
    if config.dataset is not None:
        max_chars = config.max_prompt_chars
        if max_chars <= 0:
            # Conservative 3 chars/token cap leaving room for max_tokens + chat template overhead
            avail_tokens = max(64, config.ctx_size - config.max_tokens - 96)
            max_chars = max(256, int(avail_tokens * 3))
        try:
            prompts, dataset_info = load_dataset_prompts(
                config.dataset,
                config.iterations,
                seed=config.dataset_seed,
                min_chars=config.min_prompt_chars,
                max_chars=max_chars,
                fmt=config.dataset_format,
            )
        except Exception as exc:
            print(f"[-] Error loading dataset '{config.dataset}': {exc}", file=sys.stderr)
            return 1
        config.prompts = prompts
        print(
            f"[*] Loaded {dataset_info['selected']} prompts from {config.dataset} "
            f"(format={dataset_info['format']}, pool={dataset_info['filtered_pool']}/{dataset_info['raw_records']}, "
            f"seed={dataset_info['seed']}, chars={dataset_info['min_prompt_chars']}..{dataset_info['max_prompt_chars']} "
            f"avg={dataset_info['avg_prompt_chars']})"
        )

    hw_info = detect_hardware_info()
    mem = read_meminfo_mb()
    if mem:
        print(
            f"[*] Host RAM: {mem['avail_mb']} / {mem['total_mb']} MiB available "
            f"(swap used: {mem['swap_used_mb']} MiB) | "
            f"Safety guards: min_free={config.min_free_ram_mb} MiB, "
            f"max_swap_growth={config.max_swap_growth_mb} MiB, timeout={config.run_timeout_s:.0f}s",
            flush=True,
        )
    if config.device != "cpu":
        vram = read_gpu_vram_mb(config.gpu_id)
        if vram is not None:
            free_mib, total_mib = vram
            pct_free = (100.0 * free_mib / total_mib) if total_mib > 0 else 0.0
            print(
                f"[*] GPU VRAM: {free_mib} / {total_mib} MiB free ({pct_free:.1f}%)",
                flush=True,
            )
            if pct_free < 70.0:
                print(
                    "[!] WARNING: Less than 70% GPU VRAM is free — another process may be using the GPU "
                    "(benchmark results could be skewed or OOM).",
                    file=sys.stderr,
                    flush=True,
                )

    summaries: list[BackendSummary] = []
    ran_any = False

    for name in config.backends:
        backend = get_backend(name)
        if backend is None:
            print(f"[!] Unknown backend '{name}', skipping.", file=sys.stderr)
            continue
        if not backend.supports_device(config.device):
            summaries.append(
                BackendSummary(
                    backend=name,
                    status="skipped",
                    reason=f"Device '{config.device}' is not configured/supported for {name}",
                )
            )
            continue

        if ran_any and (config.backend_cooldown > 0 or config.max_cpu_temp > 0):
            cooldown_sleep(
                config.backend_cooldown,
                f"before {name}",
                max_cpu_temp=config.max_cpu_temp,
            )

        summary = backend.run(config)
        summaries.append(summary)
        if summary.status == "ok":
            ran_any = True

    print_summary(summaries, config, hw_info, dataset_info=dataset_info)

    if config.json_out:
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hardware_info": hw_info,
            "dataset_info": dataset_info,
            "config": {
                "model": str(config.model),
                "backends": config.backends,
                "device": config.device,
                "gpu_flavor": config.gpu_flavor,
                "gpu_layers": config.gpu_layers,
                "gpu_id": config.gpu_id,
                "kv_precision": config.kv_precision,
                "allow_prefix_cache": config.allow_prefix_cache,
                "ik_rtr": config.ik_rtr,
                "ik_moe_cache_mb": config.ik_moe_cache_mb,
                "llama_n_cpu_moe": config.llama_n_cpu_moe,
                "vram_util": config.vram_util,
                "moe_mode": config.moe_mode,
                "auto_fit": config.auto_fit,
                "run_timeout_s": config.run_timeout_s,
                "min_free_ram_mb": config.min_free_ram_mb,
                "max_swap_growth_mb": config.max_swap_growth_mb,
                "iter_cooldown": config.iter_cooldown,
                "backend_cooldown": config.backend_cooldown,
                "max_cpu_temp": config.max_cpu_temp,
                "iterations": config.iterations,
                "warmup": config.warmup,
                "max_tokens": config.max_tokens,
                "ctx_size": config.ctx_size,
                "threads": config.threads,
                "prompt": config.prompt if not dataset_info else f"<dataset:{config.dataset}>",
                "dataset": str(config.dataset) if config.dataset else None,
                "dataset_format": config.dataset_format,
                "dataset_seed": config.dataset_seed,
            },
            "results": [asdict(s) for s in summaries],
        }
        config.json_out.parent.mkdir(parents=True, exist_ok=True)
        config.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[*] Saved JSON report to {config.json_out}")

    return 0
