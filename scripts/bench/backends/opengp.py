"""OpenGP (Inference-System) benchmark backend."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

from ..types import BackendSummary, BenchmarkConfig, RunResult
from ..utils import cooldown_sleep, get_iteration_prompt, read_cpu_temp_c, summarize_runs
from .base import BenchmarkBackend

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
        binary = Path(config.opengp_bin)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            return BackendSummary(
                backend=self.name,
                status="skipped",
                reason=f"Binary not found: {binary} (build with: make -C {binary.parent.parent})",
            )

        lm_head_mode = "cpu" if config.device == "cpu" else "auto"
        base_cmd = [
            str(binary),
            "--model", str(config.model),
            "--max-tokens", str(config.max_tokens),
            "--ctx-size", str(config.ctx_size),
            "--kv-precision", config.kv_precision,
            "--temp", "0",
            "--device", config.device,
            "--lm-head", lm_head_mode,
        ]
        if config.threads > 0:
            base_cmd.extend(["--threads", str(config.threads)])
        if config.gpu_id is not None and config.device != "cpu":
            base_cmd.extend(["--gpu-id", str(config.gpu_id)])

        env = os.environ.copy()
        if config.device == "cpu":
            env["OPENGP_DISABLE_VULKAN"] = "1"

        print(f"\n>>> Benchmarking OpenGP ({binary} --device {config.device})")
        for w in range(config.warmup):
            print(f"  [Warmup {w + 1}/{config.warmup}] running...", flush=True)
            warmup_cmd = [
                str(binary),
                "--model", str(config.model),
                "--prompt", "Hello",
                "--max-tokens", "4",
                "--ctx-size", str(config.ctx_size),
                "--kv-precision", config.kv_precision,
                "--temp", "0",
                "--device", config.device,
                "--lm-head", lm_head_mode,
            ]
            if config.threads > 0:
                warmup_cmd.extend(["--threads", str(config.threads)])
            if config.gpu_id is not None and config.device != "cpu":
                warmup_cmd.extend(["--gpu-id", str(config.gpu_id)])
            subprocess.run(warmup_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        runs: list[RunResult] = []
        for i in range(1, config.iterations + 1):
            if i > 1 and config.iter_cooldown > 0:
                cooldown_sleep(config.iter_cooldown, f"{self.name} iter {i}", max_cpu_temp=config.max_cpu_temp)
            print(f"  [Run {i}/{config.iterations}] ", end="", flush=True)
            iter_prompt = get_iteration_prompt(config, i)
            cmd = base_cmd + ["--prompt", iter_prompt]
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            output = proc.stdout or ""
            temp_c = read_cpu_temp_c()

            pm = _PREFILL_RE.search(output)
            dm = _DECODE_RE.search(output)
            if proc.returncode != 0 or not pm or not dm:
                print(f"FAILED (exit={proc.returncode})")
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

        return summarize_runs(self.name, runs)
