"""ik_llama.cpp benchmark backend (via llama-cli)."""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..types import BackendSummary, BenchmarkConfig, RunResult
from ..utils import (
    cooldown_sleep,
    fit_margin_mb,
    get_iteration_prompt,
    read_cpu_temp_c,
    run_guarded_subprocess,
    summarize_runs,
)
from .base import BenchmarkBackend
from .http_server import measure_request, run_server

_PREFILL_RE = re.compile(
    r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
)
_DECODE_RE = re.compile(
    r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens)\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
)


def runtime_flags(config: BenchmarkConfig) -> tuple[list[str], dict[str, str], str]:
    base_cmd: list[str] = []
    env = os.environ.copy()
    mode_note = ""
    if config.device == "cpu":
        base_cmd.extend(["-ngl", "0"])
        if config.ik_rtr:
            base_cmd.append("-rtr")
            mode_note = ", rtr=on"
    else:
        automatic = config.auto_fit and config.gpu_layers is None and config.ik_moe_cache_mb == 0
        if not automatic:
            ngl = config.gpu_layers if config.gpu_layers is not None else 999
            base_cmd.extend(["-ngl", str(ngl)])
        if config.ik_moe_cache_mb > 0:
            # ik_llama.cpp forbids combining --fit with --moe-cache-mib
            base_cmd.extend(["-cmoe", "--moe-cache-mib", str(config.ik_moe_cache_mb)])
            mode_note = f", cmoe+cache={config.ik_moe_cache_mb}MiB"
        elif automatic:
            base_cmd.append("--fit")
            margin = fit_margin_mb(config)
            if margin is not None:
                base_cmd.extend(["--fit-margin", str(margin)])
            mode_note = ", fit=on"
        if config.gpu_id is not None:
            base_cmd.extend(["-mg", "0"])
            env["CUDA_VISIBLE_DEVICES"] = str(config.gpu_id)
            env["HIP_VISIBLE_DEVICES"] = str(config.gpu_id)
            env["GGML_VK_VISIBLE_DEVICES"] = str(config.gpu_id)
    base_cmd.extend(["-ctk", config.kv_precision, "-ctv", config.kv_precision])
    if config.threads > 0:
        base_cmd.extend(["-t", str(config.threads), "-tb", str(config.threads)])

    return base_cmd, env, mode_note


class IkLlamaCppBackend(BenchmarkBackend):
    name = "ik_llama_cpp"
    supported_devices = {"cpu", "gpu", "auto"}

    def run(self, config: BenchmarkConfig) -> BackendSummary:
        http = config.measurement == "http"
        binary = Path(config.ik_llama_cpp_server_bin if http else config.ik_llama_cpp_bin)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            return BackendSummary(
                backend=self.name,
                status="skipped",
                reason=f"Binary not found: {binary}",
            )

        flags, env, mode_note = runtime_flags(config)
        base_cmd = [str(binary), "-m", str(config.model), "-c", str(config.ctx_size), *flags]
        if http:
            base_cmd.extend(["--jinja", "--host", "127.0.0.1", "--port", str(config.mesh_port), "-np", "1"])
            if not config.allow_prefix_cache:
                base_cmd.extend(["--cache-ram", "0"])
            return run_server(self.name, config, base_cmd, env, measure_request)

        base_cmd.extend(["--temp", "0", "--no-display-prompt", "-fa", "on"])

        print(f"\n>>> Benchmarking ik_llama.cpp ({binary}, device={config.device}{mode_note})")
        for w in range(config.warmup):
            print(f"  [Warmup {w + 1}/{config.warmup}] running...", flush=True)
            res = run_guarded_subprocess(
                base_cmd + ["-p", "Hello", "-n", "4"],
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
            cmd = base_cmd + ["-p", iter_prompt, "-n", str(config.max_tokens)]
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

            p_ms, p_toks, p_tps = float(pm.group(1)), int(pm.group(2)), float(pm.group(3))
            d_ms, d_toks, d_tps = float(dm.group(1)), int(dm.group(2)), float(dm.group(3))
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
                    notes="rtr" if (config.device == "cpu" and config.ik_rtr) else "mmap",
                )
            )

        summary = summarize_runs(self.name, runs)
        summary.failures = failures
        return summary
