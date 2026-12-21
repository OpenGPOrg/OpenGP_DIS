"""OpenGP (Inference-System) benchmark backend."""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..types import BackendSummary, BenchmarkConfig, RunResult
from ..utils import (
    cooldown_sleep,
    get_iteration_prompt,
    read_cpu_temp_c,
    run_guarded_subprocess,
    summarize_runs,
)
from .base import BenchmarkBackend
from .http_server import measure_request, run_server

_PREFILL_RE = re.compile(
    r"^\[Stats\]\s+Prefill\s*:\s*(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)",
    re.MULTILINE,
)
_DECODE_RE = re.compile(
    r"^\[Stats\]\s+Decode\s*:\s*(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)",
    re.MULTILINE,
)


class OpenGPBackend(BenchmarkBackend):
    name = "opengp"
    supported_devices = {"cpu", "gpu", "auto"}

    def run(self, config: BenchmarkConfig) -> BackendSummary:
        http = config.measurement == "http"
        binary = Path(config.opengp_server_bin if http else config.opengp_bin)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            return BackendSummary(
                backend=self.name,
                status="skipped",
                reason=f"Binary not found: {binary} (build with: make -C {binary.parent.parent})",
            )

        lm_head_mode = "cpu" if config.device == "cpu" else "auto"
        common_flags = [
            str(binary),
            "--model", str(config.model),
            "--ctx-size", str(config.ctx_size),
            "--kv-precision", config.kv_precision,
            "--temp", "0",
            "--device", config.device,
            "--lm-head", lm_head_mode,
        ]
        if config.threads > 0:
            common_flags.extend(["--threads", str(config.threads)])
        if config.device != "cpu":
            common_flags.extend(["--vram-util", str(config.vram_util)])
            if not http:
                common_flags.extend(["--moe-mode", config.moe_mode])
            elif config.moe_mode != "auto":
                return BackendSummary(self.name, "skipped", "opengp_server supports automatic MoE placement only")
            if config.gpu_id is not None:
                common_flags.extend(["--gpu-id", str(config.gpu_id)])

        env = os.environ.copy()
        if config.device == "cpu":
            env["OPENGP_DISABLE_VULKAN"] = "1"

        if http:
            cmd = common_flags + ["--host", "127.0.0.1", "--port", str(config.mesh_port)]
            return run_server(self.name, config, cmd, env, measure_request)

        base_cmd = common_flags + ["--max-tokens", str(config.max_tokens)]
        gpu_note = f", vram_util={config.vram_util:.2f}, moe={config.moe_mode}" if config.device != "cpu" else ""
        print(f"\n>>> Benchmarking OpenGP ({binary} --device {config.device}{gpu_note})")
        for w in range(config.warmup):
            print(f"  [Warmup {w + 1}/{config.warmup}] running...", flush=True)
            warmup_cmd = common_flags + ["--prompt", "Hello", "--max-tokens", "4"]
            res = run_guarded_subprocess(
                warmup_cmd,
                env=env,
                timeout_s=config.run_timeout_s,
                min_free_ram_mb=config.min_free_ram_mb,
                max_swap_growth_mb=config.max_swap_growth_mb,
            )
            if res.abort_reason or res.returncode != 0:
                detail = res.abort_reason or f"Warmup failed (exit={res.returncode})"
                print(f"  [Warmup {w + 1}/{config.warmup}] ABORTED: {detail}", flush=True)
                if config.verbose and res.stdout:
                    print(res.stdout[-1200:])
                return BackendSummary(backend=self.name, status="error", reason=detail)

        failures = {}
        runs: list[RunResult] = []
        for i in range(1, config.iterations + 1):
            if i > 1 and (config.iter_cooldown > 0 or config.max_cpu_temp > 0):
                cooldown_sleep(config.iter_cooldown, f"{self.name} iter {i}", max_cpu_temp=config.max_cpu_temp)
            print(f"  [Run {i}/{config.iterations}] ", end="", flush=True)
            iter_prompt = get_iteration_prompt(config, i)
            cmd = base_cmd + ["--prompt", iter_prompt]
            proc = run_guarded_subprocess(
                cmd,
                env=env,
                timeout_s=config.run_timeout_s,
                min_free_ram_mb=config.min_free_ram_mb,
                max_swap_growth_mb=config.max_swap_growth_mb,
            )
            wall_ms = proc.wall_ms
            output = proc.stdout or ""
            temp_c = read_cpu_temp_c()

            if proc.abort_reason:
                print(f"ABORTED ({proc.abort_reason})")
                summary = summarize_runs(self.name, runs)
                summary.status = "partial" if runs else "error"
                failures[i] = proc.abort_reason
                summary.failures = failures
                summary.reason = proc.abort_reason
                return summary

            pm = _PREFILL_RE.search(output)
            dm = _DECODE_RE.search(output)
            if proc.returncode != 0 or not pm or not dm:
                failures[i] = f"Exit {proc.returncode}" if proc.returncode else "Missing phase counters"
                print(f"FAILED ({failures[i]})")
                if config.verbose:
                    print(output[-1200:])
                continue

            p_toks, p_ms, p_tps = int(pm.group(1)), float(pm.group(2)), float(pm.group(3))
            d_toks, d_ms, d_tps = int(dm.group(1)), float(dm.group(2)), float(dm.group(3))
            temp_str = f" | {temp_c:.0f}C" if temp_c is not None else ""
            print(
                f"Prefill: {p_tps:7.2f} tok/s ({p_toks} tok, {p_ms:.1f} ms) | "
                f"Decode: {d_tps:6.2f} tok/s ({d_toks} tok, {d_ms:.1f} ms) | Wall: {wall_ms / 1000:.2f}s{temp_str}"
            )
            runs.append(
                RunResult(
                    iteration=i,
                    prompt_tokens=p_toks,
                    generated_tokens=d_toks,
                    prefill_ms=p_ms,
                    prefill_tps=p_tps,
                    decode_ms=d_ms,
                    decode_tps=d_tps,
                    wall_ms=wall_ms,
                    cpu_temp_c=temp_c,
                )
            )

        summary = summarize_runs(self.name, runs)
        summary.failures = failures
        return summary
