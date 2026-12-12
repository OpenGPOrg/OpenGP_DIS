"""Shared utilities: hardware/thermal sensing, cooldown buffers, and stats."""

from __future__ import annotations

import os
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

from .types import BackendSummary, BenchmarkConfig, RunResult


def detect_gpu_flavor() -> str:
    if platform.system() == "Darwin":
        return "metal"
    if shutil.which("nvidia-smi") or shutil.which("nvcc"):
        return "cuda"
    if shutil.which("rocm-smi") or shutil.which("rocminfo") or shutil.which("hipcc"):
        return "rocm"
    return "vulkan"


def resolve_mesh_flavor(config: BenchmarkConfig) -> str | None:
    if config.device == "cpu":
        return "cpu"
    if config.device == "gpu":
        return detect_gpu_flavor() if config.gpu_flavor == "auto" else config.gpu_flavor
    return None if config.gpu_flavor == "auto" else config.gpu_flavor


def prompt_for_iteration(prompt: str, iteration: int, bust_prefix_cache: bool) -> str:
    if not bust_prefix_cache:
        return prompt
    return f"[bench-run-{iteration:04d}] {prompt}"


def get_iteration_prompt(config: BenchmarkConfig, iteration: int) -> str:
    """Return the exact prompt for 1-based `iteration` (from dataset or single prompt)."""
    if config.prompts:
        idx = iteration - 1
        text = config.prompts[idx % len(config.prompts)]
        # Dataset prompts are naturally unique; only tag if wrapping around a small dataset
        if idx >= len(config.prompts) and not config.allow_prefix_cache:
            return f"[bench-run-{iteration:04d}] {text}"
        return text
    return prompt_for_iteration(config.prompt, iteration, not config.allow_prefix_cache)


def read_cpu_temp_c() -> float | None:
    """Return peak CPU/package thermal zone temperature in Celsius (Linux), or None."""
    thermal_root = Path("/sys/class/thermal")
    if not thermal_root.is_dir():
        return None
    preferred: list[float] = []
    fallback: list[float] = []
    for zone in sorted(thermal_root.glob("thermal_zone*")):
        try:
            temp_raw = (zone / "temp").read_text(encoding="utf-8").strip()
            temp_c = float(temp_raw) / 1000.0
            if not (10.0 <= temp_c <= 125.0):
                continue
            ztype = (zone / "type").read_text(encoding="utf-8").strip().lower()
            if any(k in ztype for k in ("x86_pkg", "cpu", "core", "tctl", "tdie", "soc")):
                preferred.append(temp_c)
            else:
                fallback.append(temp_c)
        except OSError:
            continue
        except ValueError:
            continue
    if preferred:
        return max(preferred)
    if fallback:
        return max(fallback)
    return None


def cooldown_sleep(seconds: float, label: str, max_cpu_temp: float = 0.0, max_wait_s: float = 120.0) -> None:
    """Sleep for a fixed cooldown buffer and optionally wait until CPU cools below max_cpu_temp."""
    if seconds > 0.0:
        temp = read_cpu_temp_c()
        temp_note = f" (CPU {temp:.1f}C)" if temp is not None else ""
        print(f"  [Cooldown] {label}: waiting {seconds:.1f}s{temp_note}...", flush=True)
        time.sleep(seconds)

    if max_cpu_temp > 0.0:
        deadline = time.monotonic() + max_wait_s
        waited = False
        while time.monotonic() < deadline:
            temp = read_cpu_temp_c()
            if temp is None or temp <= max_cpu_temp:
                break
            if not waited:
                print(
                    f"  [Thermal] CPU at {temp:.1f}C (> {max_cpu_temp:.1f}C target); waiting to cool...",
                    flush=True,
                )
                waited = True
            time.sleep(2.0)


def detect_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "logical_cpus": os.cpu_count() or 1,
        "cpu_model": platform.processor() or "unknown",
        "gpus": [],
    }
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                info["gpus"] = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        except Exception:
            pass
    temp = read_cpu_temp_c()
    if temp is not None:
        info["initial_cpu_temp_c"] = round(temp, 1)
    return info


def summarize_runs(backend: str, runs: list[RunResult]) -> BackendSummary:
    if not runs:
        return BackendSummary(backend=backend, status="error", reason="No successful iterations")

    prefill_tps = [r.prefill_tps for r in runs]
    decode_tps = [r.decode_tps for r in runs]
    total_p_ms = sum(r.prefill_ms for r in runs)
    total_d_ms = sum(r.decode_ms for r in runs)
    total_p_toks = sum(r.prompt_tokens for r in runs)
    total_d_toks = sum(r.generated_tokens for r in runs)
    avg_p_ms = total_p_ms / len(runs)
    avg_d_ms = total_d_ms / len(runs)
    return BackendSummary(
        backend=backend,
        status="ok",
        runs=runs,
        avg_prefill_tps=statistics.mean(prefill_tps),
        median_prefill_tps=statistics.median(prefill_tps),
        std_prefill_tps=statistics.stdev(prefill_tps) if len(prefill_tps) > 1 else 0.0,
        avg_decode_tps=statistics.mean(decode_tps),
        median_decode_tps=statistics.median(decode_tps),
        std_decode_tps=statistics.stdev(decode_tps) if len(decode_tps) > 1 else 0.0,
        avg_prefill_ms=avg_p_ms,
        avg_decode_ms=avg_d_ms,
        avg_total_infer_ms=avg_p_ms + avg_d_ms,
        avg_wall_ms=statistics.mean(r.wall_ms for r in runs),
        total_prefill_tps=(total_p_toks / (total_p_ms / 1000.0)) if total_p_ms > 0 else 0.0,
        total_decode_tps=(total_d_toks / (total_d_ms / 1000.0)) if total_d_ms > 0 else 0.0,
        total_prompt_tokens=total_p_toks,
        total_generated_tokens=total_d_toks,
        prompt_tokens=runs[-1].prompt_tokens,
        generated_tokens=runs[-1].generated_tokens,
    )
