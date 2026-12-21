"""Persistent, single-request localhost measurements shared by all adapters."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from functools import partial

from ..types import BackendSummary, BenchmarkConfig, RequestResult, RunResult
from ..utils import (
    HostMemoryWatchdog, cooldown_sleep, get_iteration_prompt, read_cpu_temp_c,
    read_meminfo_mb, summarize_runs,
)


def _read_endpoint(host: str, port: int, path: str):
    with closing(http.client.HTTPConnection(host, port, timeout=2)) as conn:
        conn.request("GET", path)
        response = conn.getresponse()
        body = response.read()
        return json.loads(body) if response.status == 200 else None


def _wait_for_http_model(
    host: str, port: int, timeout_s: float, proc: subprocess.Popen, check_health: bool,
) -> str | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            # Both llama servers may advertise a model before it can accept inference.
            if not check_health or _read_endpoint(host, port, "/health"):
                listing = _read_endpoint(host, port, "/v1/models") or {}
                models = listing.get("data") or []
                if len(models) == 1 and isinstance(models[0], dict) and models[0].get("id"):
                    return str(models[0]["id"])
        except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError):
            pass
        time.sleep(0.5)
    return None


def measure_request(host: str, port: int, model_id: str, prompt: str, max_tokens: int,
                    timeout_s: float | None, *, system_prompt: str) -> RequestResult:
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages.append({"role": "user", "content": prompt})
    workload = {
        "messages": messages,
        "temperature": 0, "repeat_penalty": 1.0, "max_tokens": max_tokens, "stream": False,
    }
    signature = hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest()
    body = json.dumps(dict(workload, model=model_id)).encode()
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        wall_ms = (time.perf_counter() - start) * 1000
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {raw[:400]!r}")
    finally:
        conn.close()
    data = json.loads(raw)
    usage = data["usage"]
    prompt_count, output_count = usage["prompt_tokens"], usage["completion_tokens"]
    if type(prompt_count) is not int or prompt_count <= 0:
        raise ValueError("Missing or invalid prompt token count")
    if type(output_count) is not int or not 0 <= output_count <= max_tokens:
        raise ValueError("Missing or invalid completion token count")
    choice, = data["choices"]
    message = choice["message"]
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("Expected one assistant response")
    if choice["finish_reason"] not in ("length", "stop"):
        raise ValueError(f"Unexpected finish reason: {choice['finish_reason']!r}")
    return RequestResult(
        iteration=0, prompt_tokens=prompt_count, generated_tokens=output_count,
        wall_ms=wall_ms, finish_reason=choice["finish_reason"], request_sha256=signature,
        cpu_temp_c=read_cpu_temp_c(),
    )


def _port_of(cmd: list[str], default_port: int) -> int:
    for idx in range(len(cmd) - 1):
        if cmd[idx] == "--port":
            try:
                return int(cmd[idx + 1])
            except ValueError:
                return default_port
    return default_port


def _with_port(cmd: list[str], port: int) -> list[str]:
    updated = list(cmd)
    for idx in range(len(updated) - 1):
        if updated[idx] == "--port":
            updated[idx + 1] = str(port)
            break
    return updated


def _pick_free_port(host: str, base_port: int, offset: int = 0) -> int:
    """Choose a loopback port free of TIME_WAIT collisions across rapid server restarts."""
    window = 128
    # First pass: strict bind without SO_REUSEADDR skips ports in TIME_WAIT (fixes cpp-httplib bind races).
    for step in range(window):
        candidate = base_port + ((offset + step) % window)
        if candidate > 65535:
            candidate = 1024 + (candidate % (65535 - 1024))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((host, candidate))
                return candidate
            except OSError:
                continue
    # Fallback: bind with SO_REUSEADDR on base_port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, base_port))
            return base_port
        except OSError as exc:
            raise RuntimeError(f"Cannot allocate free port near {base_port}: {exc}") from exc


@contextmanager
def _ready_server(
    name: str, config: BenchmarkConfig, cmd: list[str], env: dict[str, str],
) -> Iterator[tuple[str, subprocess.Popen, HostMemoryWatchdog]]:
    host = "127.0.0.1"
    port = _port_of(cmd, config.mesh_port)
    mem = read_meminfo_mb()
    if mem and mem["avail_mb"] < config.min_free_ram_mb:
        raise RuntimeError(f"Pre-launch RAM safety guard: {mem['avail_mb']} MiB available, {config.min_free_ram_mb} required")
    # Detect port collisions before consulting the readiness endpoint.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"Cannot use port {port}: {exc}") from exc

    print(f"\n>>> Starting {name} ({cmd[0]}) on port {port}", flush=True)
    with tempfile.NamedTemporaryFile(prefix=f"{name}-bench-", suffix=".log", delete=not config.verbose) as log:
        if config.verbose:
            print(f"  Server log: {log.name}", flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        watchdog = HostMemoryWatchdog(proc, config.min_free_ram_mb, config.max_swap_growth_mb)
        watchdog.start()
        try:
            model = _wait_for_http_model(host, port, max(120, config.run_timeout_s), proc, check_health=name != "mesh_llm")
            if model is None:
                size = os.fstat(log.fileno()).st_size
                tail = os.pread(log.fileno(), 1200, max(0, size - 1200)).decode(errors="replace")
                raise RuntimeError(watchdog.abort_reason or f"Server failed readiness: {tail}")
            yield model, proc, watchdog
            if watchdog.abort_reason:
                raise RuntimeError(watchdog.abort_reason)
        finally:
            watchdog.stop()
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                except ProcessLookupError:
                    pass


_REQUEST_ERRORS = (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError, RuntimeError)


def run_server(name: str, config: BenchmarkConfig, cmd: list[str], env: dict[str, str],
               request: Callable[..., RequestResult | RunResult]) -> BackendSummary:
    if config.measurement == "http":
        request = partial(request, system_prompt=config.system_prompt)
    runs = []
    failures = {}
    reason = ""
    timeout = config.run_timeout_s or None
    # OpenGP always reuses matching KV prefixes within a server. A fresh
    # process is the common way to guarantee an empty request cache.
    reuse = config.allow_prefix_cache or config.measurement == "native"
    try:
        with ExitStack() as shared:
            shared_port = _pick_free_port("127.0.0.1", config.mesh_port, offset=0) if (reuse and cmd) else config.mesh_port
            server = shared.enter_context(_ready_server(name, config, _with_port(cmd, shared_port), env)) if reuse else None
            for turn_idx, i in enumerate(range(1 - config.warmup, config.iterations + 1)):
                with ExitStack() as turn:
                    if server is not None:
                        port = shared_port
                        model, proc, watchdog = server
                    else:
                        port = _pick_free_port("127.0.0.1", config.mesh_port, offset=turn_idx) if cmd else config.mesh_port
                        model, proc, watchdog = turn.enter_context(_ready_server(name, config, _with_port(cmd, port), env))
                    if proc.poll() is not None:
                        raise RuntimeError(f"Server exited ({proc.returncode})")
                    if i <= 0:
                        with watchdog.request_timeout(config.run_timeout_s):
                            request("127.0.0.1", port, model, "Hello", 4, timeout)
                        continue
                    if i > 1 or config.max_cpu_temp > 0:
                        cooldown_sleep(config.iter_cooldown if i > 1 else 0, f"{name} run {i}", config.max_cpu_temp)
                    try:
                        with watchdog.request_timeout(config.run_timeout_s):
                            row = request("127.0.0.1", port, model, get_iteration_prompt(config, i),
                                          config.max_tokens, timeout)
                        row.iteration = i
                        runs.append(row)
                        print(f"  [{i}/{config.iterations}] {row.prompt_tokens} prompt, "
                              f"{row.generated_tokens} completion, {row.wall_ms:.1f} ms", flush=True)
                    except _REQUEST_ERRORS as exc:
                        failures[i] = watchdog.abort_reason or str(exc)
                        if isinstance(exc, TimeoutError):
                            raise RuntimeError(f"Request {i} timed out") from exc
                        print(f"  [{i}/{config.iterations}] FAILED: {exc}", flush=True)
    except _REQUEST_ERRORS as exc:
        reason = str(exc)
    summary = summarize_runs(name, runs)
    summary.command = cmd
    summary.failures = failures
    if reason or failures:
        summary.reason = reason or f"{len(failures)} failed requests"
        summary.status = "partial" if runs else "error"
    return summary
