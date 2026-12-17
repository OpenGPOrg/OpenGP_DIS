"""mesh-llm (Skippy) benchmark backend via local OpenAI SSE endpoint."""

from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from ..types import BackendSummary, BenchmarkConfig, RunResult
from ..utils import (
    HostMemoryWatchdog,
    cooldown_sleep,
    get_iteration_prompt,
    read_cpu_temp_c,
    read_gpu_vram_mb,
    read_meminfo_mb,
    resolve_mesh_flavor,
    summarize_runs,
)
from .base import BenchmarkBackend


def _wait_for_http_model(host: str, port: int, timeout_s: float, proc: subprocess.Popen[str]) -> str | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            if resp.status == 200:
                data = json.loads(body)
                models = data.get("data") or []
                if models and isinstance(models[0], dict) and models[0].get("id"):
                    return str(models[0]["id"])
        except Exception:
            pass
        time.sleep(0.5)
    return None


def _stream_chat_completion(
    host: str,
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 300.0,
) -> RunResult:
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    t_start = time.perf_counter()
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err_body = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err_body[:400]}")

    t_first_token: float | None = None
    chunk_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    timings: dict[str, Any] = {}

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        if isinstance(obj.get("timings"), dict):
            timings = obj["timings"]
        usage = obj.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                completion_tokens = int(usage["completion_tokens"])

        choices = obj.get("choices") or []
        if choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta") or {}
            text_piece = delta.get("content") or delta.get("reasoning_content") or ""
            if text_piece:
                if t_first_token is None:
                    t_first_token = time.perf_counter()
                chunk_tokens += 1

    t_end = time.perf_counter()
    conn.close()

    wall_ms = (t_end - t_start) * 1000.0
    if completion_tokens <= 0:
        completion_tokens = chunk_tokens

    notes = "sse-timing"
    if timings.get("prompt_per_second") and timings.get("predicted_per_second"):
        prefill_ms = float(timings.get("prompt_ms", 0.0))
        prefill_tps = float(timings["prompt_per_second"])
        decode_ms = float(timings.get("predicted_ms", 0.0))
        decode_tps = float(timings["predicted_per_second"])
        if timings.get("prompt_n"):
            prompt_tokens = int(timings["prompt_n"])
        if timings.get("predicted_n"):
            completion_tokens = int(timings["predicted_n"])
        notes = "server-timings"
    else:
        if t_first_token is None:
            t_first_token = t_end
        prefill_s = max(t_first_token - t_start, 1e-6)
        decode_s = max(t_end - t_first_token, 1e-6)
        prefill_ms = prefill_s * 1000.0
        decode_ms = decode_s * 1000.0
        prefill_tps = (prompt_tokens / prefill_s) if prompt_tokens > 0 else 0.0
        decode_toks_after_first = max(completion_tokens - 1, 1)
        decode_tps = decode_toks_after_first / decode_s if completion_tokens > 1 else (completion_tokens / prefill_s)

    return RunResult(
        iteration=0,
        prompt_tokens=prompt_tokens,
        generated_tokens=completion_tokens,
        prefill_ms=prefill_ms,
        prefill_tps=prefill_tps,
        decode_ms=decode_ms,
        decode_tps=decode_tps,
        wall_ms=wall_ms,
        cpu_temp_c=read_cpu_temp_c(),
        notes=notes,
    )


class MeshLlmBackend(BenchmarkBackend):
    name = "mesh_llm"
    supported_devices = {"cpu", "gpu", "auto"}

    def run(self, config: BenchmarkConfig) -> BackendSummary:
        binary = Path(config.mesh_llm_bin)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            return BackendSummary(
                backend=self.name,
                status="skipped",
                reason=f"Binary not found: {binary}",
            )

        mem_before = read_meminfo_mb()
        if mem_before and config.min_free_ram_mb > 0 and mem_before["avail_mb"] < config.min_free_ram_mb:
            return BackendSummary(
                backend=self.name,
                status="error",
                reason=(
                    f"Pre-launch RAM safety guard: MemAvailable={mem_before['avail_mb']} MiB "
                    f"< floor {config.min_free_ram_mb} MiB"
                ),
            )

        abs_model = Path(config.model).resolve()
        flavor = resolve_mesh_flavor(config)
        cmd = [
            str(binary),
            "serve",
            "--local-model-only",
            "--gguf", str(abs_model),
            "--port", str(config.mesh_port),
            "--ctx-size", str(config.ctx_size),
            "--parallel", "1",
        ]
        if flavor:
            cmd.extend(["--llama-flavor", flavor])

        vram_note = ""
        if config.device != "cpu":
            vram = read_gpu_vram_mb(config.gpu_id)
            if vram is not None:
                free_mib, _ = vram
                max_vram_gb = max(1.0, (free_mib / 1024.0) * config.vram_util)
                cmd.extend(["--max-vram", f"{max_vram_gb:.2f}"])
                vram_note = f", max_vram={max_vram_gb:.2f}GB"

        env = os.environ.copy()
        if config.gpu_id is not None and config.device != "cpu":
            env["CUDA_VISIBLE_DEVICES"] = str(config.gpu_id)
            env["HIP_VISIBLE_DEVICES"] = str(config.gpu_id)

        flavor_label = flavor or "auto"
        print(
            f"\n>>> Benchmarking mesh-llm ({binary} --local-model-only --llama-flavor {flavor_label}, "
            f"ctx={config.ctx_size}, parallel=1{vram_note})"
        )
        print(f"  [*] Starting local server on 127.0.0.1:{config.mesh_port}...", flush=True)

        log_path = Path(f"/tmp/mesh_llm_bench_{os.getpid()}.log")
        log_fh = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        watchdog = HostMemoryWatchdog(
            proc,
            min_free_ram_mb=config.min_free_ram_mb,
            max_swap_growth_mb=config.max_swap_growth_mb,
        )
        watchdog.start()
        req_timeout = config.run_timeout_s if config.run_timeout_s > 0 else 300.0
        ready_timeout = max(120.0, req_timeout)

        try:
            model_id = _wait_for_http_model("127.0.0.1", config.mesh_port, timeout_s=ready_timeout, proc=proc)
            if not model_id:
                if watchdog.abort_reason:
                    return BackendSummary(backend=self.name, status="error", reason=watchdog.abort_reason)
                log_fh.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                return BackendSummary(
                    backend=self.name,
                    status="error",
                    reason=f"Server failed to become ready (exit={proc.poll()}). Log tail:\n{tail}",
                )
            print(f"  [*] Server ready (model_id={model_id})", flush=True)

            for w in range(config.warmup):
                print(f"  [Warmup {w + 1}/{config.warmup}] running...", flush=True)
                try:
                    _stream_chat_completion(
                        "127.0.0.1", config.mesh_port, model_id, "Hello", 4, timeout_s=req_timeout
                    )
                except Exception as exc:
                    reason = watchdog.abort_reason or f"Warmup failed: {exc}"
                    print(f"  [Warmup {w + 1}/{config.warmup}] ABORTED: {reason}", flush=True)
                    return BackendSummary(backend=self.name, status="error", reason=reason)
                if watchdog.abort_reason:
                    print(f"  [Warmup {w + 1}/{config.warmup}] ABORTED: {watchdog.abort_reason}", flush=True)
                    return BackendSummary(backend=self.name, status="error", reason=watchdog.abort_reason)

            runs: list[RunResult] = []
            for i in range(1, config.iterations + 1):
                if watchdog.abort_reason:
                    print(f"  [Run {i}/{config.iterations}] ABORTED ({watchdog.abort_reason})")
                    return BackendSummary(backend=self.name, status="error", reason=watchdog.abort_reason)
                if proc.poll() is not None:
                    reason = watchdog.abort_reason or f"mesh-llm server exited unexpectedly (exit={proc.returncode})"
                    print(f"  [Run {i}/{config.iterations}] ABORTED ({reason})")
                    return BackendSummary(backend=self.name, status="error", reason=reason)
                if i > 1 and config.iter_cooldown > 0:
                    cooldown_sleep(config.iter_cooldown, f"{self.name} iter {i}", max_cpu_temp=config.max_cpu_temp)
                print(f"  [Run {i}/{config.iterations}] ", end="", flush=True)
                iter_prompt = get_iteration_prompt(config, i)
                try:
                    res = _stream_chat_completion(
                        "127.0.0.1",
                        config.mesh_port,
                        model_id,
                        iter_prompt,
                        config.max_tokens,
                        timeout_s=req_timeout,
                    )
                    if watchdog.abort_reason:
                        print(f"ABORTED ({watchdog.abort_reason})")
                        return BackendSummary(backend=self.name, status="error", reason=watchdog.abort_reason)
                    res.iteration = i
                    temp_str = f" | {res.cpu_temp_c:.0f}C" if res.cpu_temp_c is not None else ""
                    print(
                        f"Prefill: {res.prefill_tps:7.2f} tok/s ({res.prompt_tokens} tok, {res.prefill_ms:.1f} ms) | "
                        f"Decode: {res.decode_tps:6.2f} tok/s ({res.generated_tokens} tok, {res.decode_ms:.1f} ms) | "
                        f"Wall: {res.wall_ms / 1000:.2f}s{temp_str} [{res.notes}]"
                    )
                    runs.append(res)
                except Exception as exc:
                    if watchdog.abort_reason:
                        print(f"ABORTED ({watchdog.abort_reason})")
                        return BackendSummary(backend=self.name, status="error", reason=watchdog.abort_reason)
                    print(f"FAILED ({exc})")

            return summarize_runs(self.name, runs)
        finally:
            watchdog.stop()
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=10)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
            log_fh.close()
            if not config.verbose:
                try:
                    log_path.unlink(missing_ok=True)
                except OSError:
                    pass
