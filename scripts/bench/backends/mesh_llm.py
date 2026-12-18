"""mesh-llm (Skippy) benchmark backend via local OpenAI SSE endpoint."""

from __future__ import annotations

import http.client
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from ..types import BackendSummary, BenchmarkConfig, RunResult
from ..utils import (
    read_cpu_temp_c,
    read_gpu_vram_mb,
    resolve_mesh_flavor,
)
from .base import BenchmarkBackend
from .http_server import run_server, measure_request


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

    timings: dict[str, Any] = {}

    while True:
        raw_line = resp.readline()
        if not raw_line:
            conn.close()
            raise ValueError("Incomplete server stream")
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
    t_end = time.perf_counter()
    conn.close()

    wall_ms = (t_end - t_start) * 1000.0
    # Native phase diagnostics require the server's own counters for each timed phase.
    prompt_tokens = int(timings["prompt_n"])
    completion_tokens = int(timings["predicted_n"])
    prefill_ms, decode_ms = float(timings["prompt_ms"]), float(timings["predicted_ms"])
    if min(prompt_tokens, completion_tokens, prefill_ms, decode_ms) <= 0:
        raise ValueError("Missing positive native phase counts or durations")
    prefill_tps = 1000 * prompt_tokens / prefill_ms
    decode_tps = 1000 * completion_tokens / decode_ms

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
        notes="server-timings",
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

        if config.device != "cpu":
            vram = read_gpu_vram_mb(config.gpu_id)
            if vram is not None:
                free_mib, _ = vram
                max_vram_gb = (free_mib / 1024.0) * config.vram_util
                cmd.extend(["--max-vram", f"{max_vram_gb:.2f}"])

        env = os.environ.copy()
        if config.gpu_id is not None and config.device != "cpu":
            env["CUDA_VISIBLE_DEVICES"] = str(config.gpu_id)
            env["HIP_VISIBLE_DEVICES"] = str(config.gpu_id)
            env["GGML_VK_VISIBLE_DEVICES"] = str(config.gpu_id)

        with tempfile.TemporaryDirectory(prefix="mesh-bench-") as directory:
            settings = Path(directory) / "config.toml"
            toml = (
                f'[defaults.model_fit]\ncache_type_k = "{config.kv_precision}"\n'
                f'cache_type_v = "{config.kv_precision}"\n'
            )
            if config.threads > 0:
                toml += f'[defaults.throughput]\nthreads = {config.threads}\nthreads_batch = {config.threads}\n'
            settings.write_text(toml, encoding="utf-8")
            cmd.extend(["--config", str(settings), "--no-draft"])
            if not config.allow_prefix_cache:
                cmd.extend(["--kv-cache-disk", "off"])
            request = measure_request if config.measurement == "http" else _stream_chat_completion
            return run_server(self.name, config, cmd, env, request)
