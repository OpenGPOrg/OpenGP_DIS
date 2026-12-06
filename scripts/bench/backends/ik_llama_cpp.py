"""ik_llama.cpp benchmark backend (via llama-cli)."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

from ..types import BackendSummary, BenchmarkConfig, RunResult
from ..utils import cooldown_sleep, prompt_for_iteration, read_cpu_temp_c, summarize_runs
from .base import BenchmarkBackend

_PREFILL_RE = re.compile(
    r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
)
_DECODE_RE = re.compile(
    r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens)\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
)


class IkLlamaCppBackend(BenchmarkBackend):
    name = "ik_llama_cpp"
    supported_devices = {"cpu", "gpu", "auto"}

    def run(self, config: BenchmarkConfig) -> BackendSummary:
        binary = Path(config.ik_llama_cpp_bin)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            return BackendSummary(
                backend=self.name,
                status="skipped",
                reason=f"Binary not found: {binary}",
            )

        base_cmd = [
            str(binary),
            "-m", str(config.model),
            "-c", str(config.ctx_size),
            "--temp", "0",
            "--no-display-prompt",
            "-fa", "on",
        ]
        env = os.environ.copy()
        if config.device == "cpu":
            base_cmd.extend(["-ngl", "0"])
            if config.ik_rtr:
                base_cmd.append("-rtr")
        else:
            ngl = config.gpu_layers if config.gpu_layers is not None else 999
            base_cmd.extend(["-ngl", str(ngl)])
            if config.gpu_id is not None:
                base_cmd.extend(["-mg", str(config.gpu_id)])
                env["CUDA_VISIBLE_DEVICES"] = str(config.gpu_id)
                env["HIP_VISIBLE_DEVICES"] = str(config.gpu_id)
        if config.kv_precision != "f16":
            base_cmd.extend(["-ctk", config.kv_precision, "-ctv", config.kv_precision])
        if config.threads > 0:
            base_cmd.extend(["-t", str(config.threads), "-tb", str(config.threads)])

        rtr_note = ", rtr=on" if (config.device == "cpu" and config.ik_rtr) else ""
        print(f"\n>>> Benchmarking ik_llama.cpp ({binary}, device={config.device}{rtr_note})")
        for w in range(config.warmup):
            print(f"  [Warmup {w + 1}/{config.warmup}] running...", flush=True)
            subprocess.run(
                base_cmd + ["-p", "Hello", "-n", "4"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

        runs: list[RunResult] = []
        for i in range(1, config.iterations + 1):
            if i > 1 and config.iter_cooldown > 0:
                cooldown_sleep(config.iter_cooldown, f"{self.name} iter {i}", max_cpu_temp=config.max_cpu_temp)
            print(f"  [Run {i}/{config.iterations}] ", end="", flush=True)
            iter_prompt = prompt_for_iteration(config.prompt, i, not config.allow_prefix_cache)
            cmd = base_cmd + ["-p", iter_prompt, "-n", str(config.max_tokens)]
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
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

        return summarize_runs(self.name, runs)
