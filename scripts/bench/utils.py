"""Shared utilities: hardware/thermal sensing, cooldown buffers, and stats."""

from __future__ import annotations

import os
import platform
import shutil
import signal
import statistics
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .types import BackendSummary, BenchmarkConfig, RequestResult, RunResult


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
    text = config.prompts[(iteration - 1) % len(config.prompts)] if config.prompts else config.prompt
    return prompt_for_iteration(text, iteration, config.measurement == "native" and not config.allow_prefix_cache)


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
    mem = read_meminfo_mb()
    if mem:
        info["host_ram_total_mb"] = mem["total_mb"]
        info["host_ram_avail_mb"] = mem["avail_mb"]
    return info


def read_meminfo_mb() -> dict[str, int]:
    """Read Linux /proc/meminfo totals/available/swap-used in MiB."""
    vals: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    key = parts[0].rstrip(":")
                    if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                        vals[key] = int(parts[1]) // 1024
    except OSError:
        return {}
    if "MemTotal" not in vals or "MemAvailable" not in vals:
        return {}
    swap_total = vals.get("SwapTotal", 0)
    swap_free = vals.get("SwapFree", 0)
    return {
        "total_mb": vals["MemTotal"],
        "avail_mb": vals["MemAvailable"],
        "swap_used_mb": max(0, swap_total - swap_free),
    }


def read_gpu_vram_mb(gpu_id: int | None = None) -> tuple[int, int] | None:
    """Return (free_mib, total_mib) for the target NVIDIA GPU, or None."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        idx = gpu_id if gpu_id is not None else 0
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={idx}",
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) == 2:
                return int(float(parts[0])), int(float(parts[1]))
    except Exception:
        pass
    return None


def fit_margin_mb(config: BenchmarkConfig) -> int | None:
    vram = read_gpu_vram_mb(config.gpu_id)
    return max(1, round(vram[0] * (1 - config.vram_util))) if vram else None


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        pass
    time.sleep(0.3)
    try:
        os.killpg(pid, signal.SIGKILL)
    except Exception:
        pass


@dataclass
class GuardedRunResult:
    returncode: int
    stdout: str
    wall_ms: float
    abort_reason: str = ""


def run_guarded_subprocess(
    cmd: list[str],
    env: dict[str, str],
    timeout_s: float = 180.0,
    min_free_ram_mb: int = 3072,
    max_swap_growth_mb: int = 1024,
) -> GuardedRunResult:
    """Execute cmd in its own session with timeout, host MemAvailable floor, and swap-thrash guard.

    Prevents any competitor binary from OOM-crashing or swap-locking the host VM.
    """
    mem_before = read_meminfo_mb()
    base_swap_mb = mem_before.get("swap_used_mb", 0)
    if mem_before and min_free_ram_mb > 0 and mem_before["avail_mb"] < min_free_ram_mb:
        return GuardedRunResult(
            returncode=-1,
            stdout="",
            wall_ms=0.0,
            abort_reason=(
                f"Pre-launch RAM safety guard: MemAvailable={mem_before['avail_mb']} MiB "
                f"< floor {min_free_ram_mb} MiB"
            ),
        )

    out_fh = tempfile.TemporaryFile(mode="w+b")
    t0 = time.perf_counter()
    abort_reason = ""
    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=out_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = t0 + timeout_s if timeout_s > 0 else float("inf")
        while proc.poll() is None:
            now = time.perf_counter()
            if now >= deadline:
                abort_reason = f"Timeout after {timeout_s:.0f}s (killed process group)"
                _kill_process_group(proc.pid)
                break
            mem_now = read_meminfo_mb()
            if mem_now:
                if min_free_ram_mb > 0 and mem_now["avail_mb"] < min_free_ram_mb:
                    abort_reason = (
                        f"Host RAM safety guard triggered: MemAvailable={mem_now['avail_mb']} MiB "
                        f"< {min_free_ram_mb} MiB (killed process group to protect VM)"
                    )
                    _kill_process_group(proc.pid)
                    break
                swap_growth = mem_now["swap_used_mb"] - base_swap_mb
                if max_swap_growth_mb > 0 and swap_growth > max_swap_growth_mb:
                    abort_reason = (
                        f"Swap-thrash safety guard triggered: swap grew +{swap_growth} MiB "
                        f"(limit {max_swap_growth_mb} MiB; killed process group to protect VM)"
                    )
                    _kill_process_group(proc.pid)
                    break
            time.sleep(0.25)

        try:
            rc = proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc.pid)
            rc = proc.wait()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        out_fh.seek(0)
        raw = out_fh.read()
        stdout_text = raw.decode("utf-8", errors="replace")
        return GuardedRunResult(
            returncode=rc if not abort_reason else -9,
            stdout=stdout_text,
            wall_ms=wall_ms,
            abort_reason=abort_reason,
        )
    finally:
        out_fh.close()


class HostMemoryWatchdog:
    """Background host RAM + swap watchdog for persistent server subprocesses (e.g., mesh-llm)."""

    def __init__(self, proc: subprocess.Popen[Any], min_free_ram_mb: int = 3072, max_swap_growth_mb: int = 1024):
        self._proc = proc
        self._min_free_ram_mb = min_free_ram_mb
        self._max_swap_growth_mb = max_swap_growth_mb
        self._base_swap_mb = read_meminfo_mb().get("swap_used_mb", 0)
        self._stop = threading.Event()
        self.abort_reason = ""
        self._request_deadline = float("inf")
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    @contextmanager
    def request_timeout(self, seconds: float):
        self._request_deadline = time.monotonic() + seconds if seconds > 0 else float("inf")
        try:
            yield
        finally:
            self._request_deadline = float("inf")

    def _loop(self) -> None:
        while not self._stop.is_set() and self._proc.poll() is None:
            if time.monotonic() >= self._request_deadline:
                self.abort_reason = "Request deadline exceeded (killed server process group)"
                _kill_process_group(self._proc.pid)
                return
            mem = read_meminfo_mb()
            if mem:
                if self._min_free_ram_mb > 0 and mem["avail_mb"] < self._min_free_ram_mb:
                    self.abort_reason = (
                        f"Host RAM safety guard triggered: MemAvailable={mem['avail_mb']} MiB "
                        f"< {self._min_free_ram_mb} MiB (killed server to protect VM)"
                    )
                    _kill_process_group(self._proc.pid)
                    return
                swap_growth = mem["swap_used_mb"] - self._base_swap_mb
                if self._max_swap_growth_mb > 0 and swap_growth > self._max_swap_growth_mb:
                    self.abort_reason = (
                        f"Swap-thrash safety guard triggered: swap grew +{swap_growth} MiB "
                        f"(limit {self._max_swap_growth_mb} MiB; killed server to protect VM)"
                    )
                    _kill_process_group(self._proc.pid)
                    return
            self._stop.wait(0.25)


def summarize_runs(backend: str, runs: list[RunResult] | list[RequestResult]) -> BackendSummary:
    if not runs:
        return BackendSummary(backend=backend, status="error", reason="No successful iterations")

    if isinstance(runs[0], RequestResult):
        total_wall_ms = sum(r.wall_ms for r in runs)
        generated = sum(r.generated_tokens for r in runs)
        return BackendSummary(
            backend, "ok", runs=runs,
            total_prompt_tokens=sum(r.prompt_tokens for r in runs),
            total_generated_tokens=generated,
            generated_tokens=runs[-1].generated_tokens, prompt_tokens=runs[-1].prompt_tokens,
            avg_wall_ms=total_wall_ms / len(runs), output_tps=1000 * generated / total_wall_ms,
        )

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
