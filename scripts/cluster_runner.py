#!/usr/bin/env python3
"""
OpenGP Distributed Cluster Automation Runner (Master -> N Workers)
==================================================================
Runs from your Master laptop. Reads `scripts/cluster_config.json`, logs every
decision to stdout + `logs/cluster_<timestamp>.log`, and automates:
  1. SSH reachability + optional code sync / CMake rebuild on each worker.
  2. Smart model distribution:
     - Checks exact GGUF byte size on every worker.
     - Reuses any worker that already has the model as a fast LAN seed
       (server-to-server scp, ~10x faster than Master -> server).
     - Otherwise uploads Master -> Worker #1 once, then chains Worker #1 -> #2 -> #3...
  3. Generates & syncs per-node runtime configs (`config/cluster_auto_*.json`).
  4. Starts each worker sequentially and verifies `Registered as node_id=...`.
  5. Starts Master locally (`--role head` for prompt mode, or `--role server` for OpenAI API).
  6. Cleans up remote workers on exit / Ctrl+C and dumps worker logs on failure.
"""

import argparse
import codecs
import csv
import datetime
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class ClusterLogger:
    """Timestamped logger writing to both stdout and a run log file."""

    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self._fp = open(log_path, "w", encoding="utf-8", buffering=1)

    def _emit(self, tag: str, msg: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] [{tag}] {msg}"
        print(line, flush=True)
        self._fp.write(line + "\n")

    def decision(self, msg: str) -> None:
        self._emit("DECISION", msg)

    def action(self, msg: str) -> None:
        self._emit("ACTION", msg)

    def ok(self, msg: str) -> None:
        self._emit("OK", msg)

    def warn(self, msg: str) -> None:
        self._emit("WARN", msg)

    def error(self, msg: str) -> None:
        self._emit("ERROR", msg)

    def raw(self, line: str) -> None:
        print(line, flush=True)
        self._fp.write(line + "\n")

    def raw_chunk(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()
        self._fp.write(text)
        self._fp.flush()

    def close(self) -> None:
        self._fp.close()


SSH_COMMON_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=10",
    "-o", "LogLevel=ERROR",
]


def build_ssh_prefix(worker: Dict[str, Any]) -> Tuple[List[str], Dict[str, str]]:
    """Build sshpass/ssh base command and environment without putting passwords in argv."""
    env = os.environ.copy()
    prefix: List[str] = []
    pw = str(worker.get("password", "") or "")
    key = str(worker.get("ssh_key", "") or "")

    if pw:
        prefix = ["sshpass", "-e"]
        env["SSHPASS"] = pw
    elif key:
        prefix = []
    return prefix, env


def ssh_cmd(
    worker: Dict[str, Any],
    remote_cmd: str,
    dry_run: bool = False,
    capture: bool = True,
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess:
    """Execute a shell command on a remote worker over SSH."""
    prefix, env = build_ssh_prefix(worker)
    key = str(worker.get("ssh_key", "") or "")
    cmd = prefix + ["ssh", "-n"] + SSH_COMMON_OPTS
    if key:
        cmd += ["-i", os.path.expanduser(key)]
    cmd += [f"{worker['user']}@{worker['host']}", remote_cmd]

    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    try:
        return subprocess.run(
            cmd,
            env=env,
            text=True,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, stdout="", stderr="SSH command timed out")


def scp_to_worker(
    local_path: Path,
    worker: Dict[str, Any],
    remote_path: str,
    recursive: bool = False,
    dry_run: bool = False,
) -> bool:
    """Copy a local file/directory from Master to a remote worker via scp."""
    prefix, env = build_ssh_prefix(worker)
    key = str(worker.get("ssh_key", "") or "")
    cmd = prefix + ["scp"] + SSH_COMMON_OPTS
    if key:
        cmd += ["-i", os.path.expanduser(key)]
    if recursive:
        cmd.append("-r")
    cmd += [str(local_path), f"{worker['user']}@{worker['host']}:{remote_path}"]

    if dry_run:
        return True

    res = subprocess.run(cmd, env=env)
    return res.returncode == 0


def scp_server_to_server(
    seed: Dict[str, Any],
    target: Dict[str, Any],
    seed_file: str,
    target_file: str,
    dry_run: bool = False,
) -> bool:
    """Run scp directly from seed worker to target worker over the fast inter-server LAN."""
    target_pw = str(target.get("password", "") or "")
    target_spec = f"{target['user']}@{target['host']}:{target_file}"
    opts_str = " ".join(shlex.quote(x) for x in SSH_COMMON_OPTS)

    if target_pw:
        # Use SSHPASS on seed node so password is never visible in ps/argv on seed
        remote_cmd = (
            f"SSHPASS={shlex.quote(target_pw)} sshpass -e "
            f"scp {opts_str} {seed_file} {shlex.quote(target_spec)}"
        )
    else:
        remote_cmd = f"scp {opts_str} {seed_file} {shlex.quote(target_spec)}"

    res = ssh_cmd(seed, remote_cmd, dry_run=dry_run, capture=False)
    return res.returncode == 0


WORKER_FATAL_MARKERS = (
    "[-] ",
    "ERROR Handshake timed out",
    "Segmentation fault",
    "std::bad_alloc",
    "out of memory",
    "Aborted",
)


def detect_local_ipv4(target_host: str = "192.168.8.128") -> str:
    """Detect the local LAN IPv4 address used to reach target_host without sending packets."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((target_host, 9))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return ""


def is_tcp_port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    """Return True if a TCP service is accepting connections on host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_local_coordinator(
    master_repo: Path,
    port: int,
    ts_str: str,
    log: ClusterLogger,
    dry_run: bool,
) -> Tuple[bool, Optional[subprocess.Popen]]:
    """Start coordinator/coordinator.py locally on Master if not already listening on port."""
    if dry_run:
        log.decision(f"[dry-run] Would ensure local Coordinator on 0.0.0.0:{port}")
        return True, None

    if is_tcp_port_open("127.0.0.1", port):
        log.decision(f"Local Coordinator already running on port {port} -> reusing existing instance")
        return True, None

    coord_script = master_repo / "coordinator" / "coordinator.py"
    if not coord_script.exists():
        log.error(f"Local Coordinator script missing: {coord_script}")
        return False, None

    coord_log_path = master_repo / "logs" / f"coordinator_{ts_str}.log"
    coord_log_path.parent.mkdir(parents=True, exist_ok=True)
    log.action(f"Starting local Coordinator on 0.0.0.0:{port} (log={coord_log_path})...")

    coord_env = os.environ.copy()
    coord_env["PYTHONUNBUFFERED"] = "1"
    coord_fp = open(coord_log_path, "w", encoding="utf-8", buffering=1)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(coord_script), "--host", "0.0.0.0", "--port", str(port)],
            cwd=str(master_repo),
            env=coord_env,
            stdout=coord_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except Exception as exc:
        coord_fp.close()
        log.error(f"Failed to launch local Coordinator: {exc}")
        return False, None
    finally:
        coord_fp.close()

    deadline = time.time() + 10.0
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = coord_log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            log.error(f"Local Coordinator exited early (rc={proc.returncode}):\n" + "\n".join(tail))
            return False, None
        if is_tcp_port_open("127.0.0.1", port, timeout=0.5):
            log.ok(f"Local Coordinator started (pid={proc.pid}, port={port}, log={coord_log_path})")
            return True, proc
        time.sleep(0.25)

    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    tail = coord_log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    log.error(f"Timed out waiting for local Coordinator on port {port}:\n" + "\n".join(tail))
    return False, None


def format_prompt_preview(text: str, max_words: int = 5) -> str:
    """Return a short 5-word preview and total word count without dumping the full prompt."""
    words = text.split()
    if not words:
        return '"" (0 words)'
    preview = " ".join(words[:max_words])
    ellipsis = "..." if len(words) > max_words else ""
    return f'"{preview}{ellipsis}" ({len(words)} words)'


def make_node_config(
    run_cfg: Dict[str, Any],
    node_cfg: Dict[str, Any],
    is_master: bool,
    fallback_ipv4: str = "",
) -> Dict[str, Any]:
    """Generate an OpenGP ExecutorConfig JSON dict for Master or a Worker."""
    adv_host = str(node_cfg.get("advertise_host", "") or "").strip()
    if run_cfg["transport"] == "ipv4_tcp" and not adv_host and fallback_ipv4:
        adv_host = fallback_ipv4
    return {
        "coordinator": {
            "ws_url": run_cfg["coordinator_ws_url"],
            "heartbeat_interval_sec": 5.0,
            "reconnect_backoff_ms": 2000,
        },
        "node": {
            "models_dir": node_cfg.get("models_dir", "./models"),
            "device": node_cfg.get("device", "auto"),
            "gpu_id": int(node_cfg.get("gpu_id", -1)),
            "threads": int(node_cfg.get("threads", 0)),
            "vram_contribution_pct": float(node_cfg.get("vram_contribution_pct", 0.85)),
            "kv_precision": node_cfg.get("kv_precision", "f16"),
            "lm_head_device": node_cfg.get("lm_head_device", "auto") if is_master else "auto",
        },
        "communicator": {
            "transport": run_cfg["transport"],
            "activation_dtype": run_cfg.get("activation_dtype", "fp16"),
            "final_hidden_dtype": run_cfg.get("final_hidden_dtype", "fp32"),
            "listen_host": "0.0.0.0",
            "listen_port": int(node_cfg.get("listen_port", 9001)),
            "advertise_host": adv_host,
            "connect_timeout_ms": 5000,
            "io_timeout_ms": int(run_cfg.get("io_timeout_ms", 600000)),
            "tcp_nodelay": True,
            "max_message_mb": int(run_cfg.get("max_message_mb", 128)),
            "vsi_p2p": {
                "signaling_ws_url": str(run_cfg.get("vsi_signaling_ws_url", "")),
                "cc_profile": str(run_cfg.get("vsi_cc_profile", "wifi")),
                "config_path": "config/vsi_cc_config.json",
                "auto_accept": True,
                "allow_loopback": bool(run_cfg.get("vsi_allow_loopback", False)),
                "enable_ipv4": bool(run_cfg.get("vsi_enable_ipv4", True)),
                "probe_timeout_ms": 10000,
            },
            "libp2p": {
                "listen_addrs": [],
                "relay_addrs": list(run_cfg.get("libp2p_relay_addrs", [])),
                "enable_hole_punching": True,
                "allow_loopback": bool(run_cfg.get("libp2p_allow_loopback", False)),
                "enable_ipv4": bool(run_cfg.get("libp2p_enable_ipv4", True)),
            },
        },
    }


def remote_file_size(worker: Dict[str, Any], remote_path: str, dry_run: bool) -> Optional[int]:
    """Return remote file size in bytes, or None if missing."""
    if dry_run:
        return None
    res = ssh_cmd(worker, f"stat -c%s {remote_path} 2>/dev/null || echo MISSING")
    out = (res.stdout or "").strip().splitlines()
    if not out or out[-1] == "MISSING":
        return None
    try:
        return int(out[-1])
    except ValueError:
        return None


def worker_has_sshpass(worker: Dict[str, Any], dry_run: bool) -> bool:
    if dry_run:
        return True
    res = ssh_cmd(worker, "command -v sshpass >/dev/null 2>&1 && echo YES || echo NO")
    return "YES" in (res.stdout or "")


def sync_and_build_worker(
    worker: Dict[str, Any],
    master_repo: Path,
    sync_code: bool,
    rebuild: bool,
    log: ClusterLogger,
    dry_run: bool,
) -> bool:
    wname = worker["name"]
    rdir = worker["repo_dir"]

    if sync_code:
        log.action(f"[{wname}] Syncing CMakeLists, config, include, src, vendor bridges -> {rdir}")
        for rel, is_dir in [
            ("CMakeLists.txt", False),
            ("config/vsi_cc_config.json", False),
            ("include", True),
            ("src", True),
            ("vendor/vsi_p2p", True),
            ("vendor/libp2p_bridge", True),
        ]:
            src_p = master_repo / rel
            if not src_p.exists():
                continue
            dst_parent = f"{rdir}/{Path(rel).parent}" if str(Path(rel).parent) != "." else f"{rdir}/"
            if is_dir:
                dst_parent = f"{rdir}/{Path(rel).parent}/" if str(Path(rel).parent) != "." else f"{rdir}/"
            if not scp_to_worker(src_p, worker, dst_parent, recursive=is_dir, dry_run=dry_run):
                log.error(f"[{wname}] Failed to sync {rel}")
                return False

    has_bin = True
    if not dry_run:
        chk = ssh_cmd(worker, f"test -x {rdir}/build/opengp_executor && echo OK || echo NO")
        has_bin = "OK" in (chk.stdout or "")

    if rebuild or not has_bin:
        reason = "rebuild=true" if rebuild else "build/opengp_executor missing"
        log.decision(f"[{wname}] Building opengp_executor ({reason})")
        build_cmd = (
            f"cd {rdir} && "
            "export PATH=\"$HOME/.local/go/bin:$PATH\" && "
            "cmake -B build -DCMAKE_BUILD_TYPE=Release && "
            "cmake --build build --target opengp_executor -j$(nproc)"
        )
        res = ssh_cmd(worker, build_cmd, dry_run=dry_run, capture=False)
        if res.returncode != 0:
            log.error(f"[{wname}] Build failed (rc={res.returncode})")
            return False
        log.ok(f"[{wname}] Build succeeded")
    else:
        log.decision(f"[{wname}] Binary present and rebuild=false -> skipping build")
    return True


def distribute_model(
    master_model_path: Path,
    model_name: str,
    workers: List[Dict[str, Any]],
    log: ClusterLogger,
    dry_run: bool,
) -> bool:
    """Distribute GGUF model using existing workers as fast inter-server seeds."""
    expected_size = master_model_path.stat().st_size
    size_mb = expected_size / (1024.0 * 1024.0)
    log.decision(f"Checking model '{model_name}' ({size_mb:.1f} MB) across {len(workers)} worker(s)...")

    seeds: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []

    for w in workers:
        remote_model = f"{w['repo_dir']}/models/{model_name}"
        rsize = remote_file_size(w, remote_model, dry_run=dry_run)
        if rsize == expected_size:
            log.decision(f"[{w['name']}] Model already present & size matches ({expected_size} B) -> skip")
            seeds.append(w)
        elif rsize is None:
            log.decision(f"[{w['name']}] Model MISSING -> needs transfer")
            missing.append(w)
        else:
            log.warn(f"[{w['name']}] Model size mismatch (remote={rsize} B, local={expected_size} B) -> re-transfer")
            missing.append(w)

    if not missing:
        log.ok("All workers already have the exact model file.")
        return True

    # Ensure models/ directory exists on all target workers
    for w in missing:
        ssh_cmd(w, f"mkdir -p {w['repo_dir']}/models", dry_run=dry_run)

    # If no worker has the model yet, upload Master -> first missing worker once, then use it as seed
    if not seeds:
        first = missing.pop(0)
        log.decision(f"No worker has '{model_name}'. Uploading Master -> {first['name']} first...")
        log.action(f"scp Master -> {first['name']} ({first['host']}): {model_name}")
        if not scp_to_worker(master_model_path, first, f"{first['repo_dir']}/models/{model_name}", dry_run=dry_run):
            log.error(f"Failed to copy model from Master to {first['name']}")
            return False
        log.ok(f"[{first['name']}] Received model from Master")
        seeds.append(first)

    # Copy to remaining missing workers via fast inter-server scp from seed
    for target in missing:
        seed = seeds[0]
        seed_path = f"{seed['repo_dir']}/models/{model_name}"
        target_path = f"{target['repo_dir']}/models/{model_name}"

        use_s2s = True
        if str(target.get("password", "") or "") and not worker_has_sshpass(seed, dry_run=dry_run):
            log.warn(f"[{seed['name']}] sshpass not installed on seed -> falling back to Master -> {target['name']}")
            use_s2s = False

        if use_s2s:
            log.decision(f"Using fast inter-server link: {seed['name']} ({seed['host']}) -> {target['name']} ({target['host']})")
            log.action(f"scp {seed['name']} -> {target['name']}: {model_name}")
            ok = scp_server_to_server(seed, target, seed_path, target_path, dry_run=dry_run)
        else:
            log.action(f"scp Master -> {target['name']}: {model_name}")
            ok = scp_to_worker(master_model_path, target, target_path, dry_run=dry_run)

        if not ok:
            log.error(f"Failed to copy '{model_name}' to {target['name']}")
            return False
        log.ok(f"[{target['name']}] Model ready")
        seeds.append(target)

    return True


def start_worker(
    worker: Dict[str, Any],
    transport: str,
    log: ClusterLogger,
    dry_run: bool,
) -> bool:
    wname = worker["name"]
    rdir = worker["repo_dir"]
    log_file = "/tmp/opengp_worker.log"

    log.action(f"[{wname}] Stopping any previous opengp_executor worker...")
    ssh_cmd(worker, "pkill -9 -f '[o]pengp_executor.*--role worker' 2>/dev/null || true", dry_run=dry_run)
    if not dry_run:
        time.sleep(0.4)

    start_cmd = (
        f"cd {rdir} && rm -f {log_file} && "
        f"( if command -v stdbuf >/dev/null 2>&1; then "
        f"setsid stdbuf -oL -eL ./build/opengp_executor --config config/cluster_auto_worker.json --role worker > {log_file} 2>&1 < /dev/null & "
        f"else "
        f"setsid ./build/opengp_executor --config config/cluster_auto_worker.json --role worker > {log_file} 2>&1 < /dev/null & "
        f"fi ) && exec >/dev/null 2>&1"
    )
    log.action(f"[{wname}] Starting worker (transport={transport}, port={worker.get('listen_port', 9001)})...")
    res = ssh_cmd(worker, start_cmd, dry_run=dry_run, timeout=15)
    if res.returncode != 0:
        log.error(f"[{wname}] Failed to launch remote worker")
        return False

    if dry_run:
        log.ok(f"[{wname}] [dry-run] Would wait for Coordinator registration")
        return True

    deadline = time.time() + 25.0
    while time.time() < deadline:
        chk = ssh_cmd(worker, f"cat {log_file} 2>/dev/null || true")
        out = chk.stdout or ""
        if "Registered as node_id=" in out and (
            "Worker mode active" in out or "Ready for" in out or "Host ready" in out
        ):
            for line in out.splitlines():
                if "Registered as node_id=" in line:
                    log.ok(f"[{wname}] {line.strip()}")
                    break
            return True
        if "Failed to initialize communicator" in out or "[-] " in out:
            # Wait briefly to make sure fatal error wasn't transient
            if "Cannot open config" in out or "failed" in out.lower():
                log.error(f"[{wname}] Worker startup error:\n{out.strip()}")
                return False
        time.sleep(0.6)

    chk = ssh_cmd(
        worker,
        f"echo '--- process ---'; pgrep -af opengp_executor 2>/dev/null || echo 'not running'; "
        f"echo '--- log tail ---'; tail -n 25 {log_file} 2>/dev/null || true",
    )
    log.error(f"[{wname}] Timed out waiting for worker registration.\n{chk.stdout}")
    return False


def stop_workers(workers: List[Dict[str, Any]], log: ClusterLogger, dry_run: bool) -> None:
    for w in workers:
        log.action(f"[{w['name']}] Stopping remote worker...")
        ssh_cmd(w, "pkill -9 -f '[o]pengp_executor.*--role worker' 2>/dev/null || true", dry_run=dry_run)


def dump_worker_logs(workers: List[Dict[str, Any]], log: ClusterLogger) -> None:
    for w in workers:
        res = ssh_cmd(w, "tail -n 20 /tmp/opengp_worker.log 2>/dev/null || true")
        log.warn(f"--- [{w['name']}] /tmp/opengp_worker.log (last 20 lines) ---")
        for line in (res.stdout or "").splitlines():
            log.raw(f"  {line}")


def parse_run_metrics(lines: List[str]) -> Dict[str, Any]:
    """Extract session, prefill/decode throughput, and network stats from Master output."""
    metrics: Dict[str, Any] = {
        "session_id": "",
        "head_layers": "",
        "effective_ctx": None,
        "prefill_tokens": None,
        "prefill_ms": None,
        "prefill_tps": None,
        "decode_tokens": None,
        "decode_ms": None,
        "decode_tps": None,
        "stop_reason": "",
        "net_tx": "",
        "net_rx": "",
        "net_combined": "",
        "net_packets": None,
        "requests": [],
    }

    for line in lines:
        m = re.search(r"Assigned session=(\S+).*?layers=(\[[^\)]+\))", line)
        if m:
            metrics["session_id"] = m.group(1)
            metrics["head_layers"] = m.group(2)

        m = re.search(r"Effective ctx=(\d+)", line)
        if m:
            metrics["effective_ctx"] = int(m.group(1))

        # Prompt mode: [Stats] Prefill : 24 tokens in 24990.5 ms (1.0 tok/s) | Net TX: ...
        m = re.search(r"\[Stats\]\s+Prefill\s*:\s*(\d+)\s+tokens in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", line)
        if m:
            metrics["prefill_tokens"] = int(m.group(1))
            metrics["prefill_ms"] = float(m.group(2))
            metrics["prefill_tps"] = float(m.group(3))

        # Prompt mode: [Stats] Decode  : 256 tokens in 65777.9 ms (3.89 tok/s) | Stop: max_tokens | ...
        m = re.search(r"\[Stats\]\s+Decode\s*:\s*(\d+)\s+tokens in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)\s*\|\s*Stop:\s*(\S+)", line)
        if m:
            metrics["decode_tokens"] = int(m.group(1))
            metrics["decode_ms"] = float(m.group(2))
            metrics["decode_tps"] = float(m.group(3))
            metrics["stop_reason"] = m.group(4)

        # Prompt mode: [Stats] Network : Total TX: 2.74 MB (256 pkts) | Total RX: 2.51 MB (256 pkts) | Combined: 5.25 MB
        m = re.search(r"\[Stats\]\s+Network\s*:\s*Total TX:\s*([^|(]+)\((\d+)\s+pkts\)\s*\|\s*Total RX:\s*([^|(]+)\(\d+\s+pkts\)\s*\|\s*Combined:\s*(.+)$", line)
        if m:
            metrics["net_tx"] = m.group(1).strip()
            metrics["net_packets"] = int(m.group(2))
            metrics["net_rx"] = m.group(3).strip()
            metrics["net_combined"] = m.group(4).strip()

        # Server mode: [Req #1] msgs=2 | prefill=133 @ 46.4 tok/s | gen=13 @ 7.47 tok/s | stop=stop | Net TX=...
        m = re.search(
            r"\[Req #(\d+)\]\s+msgs=(\d+)\s+\|\s+prefill=(\d+)\s+@\s+([\d.]+)\s+tok/s\s+\|\s+"
            r"gen=(\d+)\s+@\s+([\d.]+)\s+tok/s\s+\|\s+stop=(\S+)\s+\|\s+Net TX=([^|(]+)\((\d+)\s+pkts.*?,\s+RX=(.+)$",
            line,
        )
        if m:
            req_entry = {
                "req_id": int(m.group(1)),
                "msgs": int(m.group(2)),
                "prefill_tokens": int(m.group(3)),
                "prefill_tps": float(m.group(4)),
                "decode_tokens": int(m.group(5)),
                "decode_tps": float(m.group(6)),
                "stop_reason": m.group(7),
                "net_tx": m.group(8).strip(),
                "net_packets": int(m.group(9)),
                "net_rx": m.group(10).strip(),
            }
            metrics["requests"].append(req_entry)
            metrics["prefill_tokens"] = req_entry["prefill_tokens"]
            metrics["prefill_tps"] = req_entry["prefill_tps"]
            metrics["decode_tokens"] = req_entry["decode_tokens"]
            metrics["decode_tps"] = req_entry["decode_tps"]
            metrics["stop_reason"] = req_entry["stop_reason"]
            metrics["net_tx"] = req_entry["net_tx"]
            metrics["net_rx"] = req_entry["net_rx"]
            metrics["net_packets"] = req_entry["net_packets"]

    return metrics


CSV_FIELDNAMES = [
    "timestamp",
    "status",
    "exit_code",
    "run_mode",
    "model",
    "transport",
    "num_nodes",
    "ctx_size",
    "effective_ctx",
    "session_id",
    "head_layers",
    "prefill_tokens",
    "prefill_ms",
    "prefill_tps",
    "decode_tokens",
    "decode_ms",
    "decode_tps",
    "stop_reason",
    "net_tx",
    "net_rx",
    "net_combined",
    "net_packets",
    "num_requests",
    "wall_sec",
    "log_file",
    "json_file",
]


def save_structured_results(
    master_repo: Path,
    ts_str: str,
    csv_path: Path,
    record: Dict[str, Any],
    log: ClusterLogger,
) -> None:
    """Write detailed JSON report and append a summary row to results CSV."""
    tr_tag = record.get("transport", "run")
    json_path = master_repo / "logs" / f"run_{ts_str}_{tr_tag}.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    record["json_file"] = str(json_path)

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(record, jf, indent=2)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    metrics = record.get("metrics", {})
    row = {
        "timestamp": record.get("timestamp", ""),
        "status": record.get("status", ""),
        "exit_code": record.get("exit_code", ""),
        "run_mode": record.get("run_mode", ""),
        "model": record.get("model", ""),
        "transport": record.get("transport", ""),
        "num_nodes": record.get("num_nodes", ""),
        "ctx_size": record.get("ctx_size", ""),
        "effective_ctx": metrics.get("effective_ctx", ""),
        "session_id": metrics.get("session_id", ""),
        "head_layers": metrics.get("head_layers", ""),
        "prefill_tokens": metrics.get("prefill_tokens", ""),
        "prefill_ms": metrics.get("prefill_ms", ""),
        "prefill_tps": metrics.get("prefill_tps", ""),
        "decode_tokens": metrics.get("decode_tokens", ""),
        "decode_ms": metrics.get("decode_ms", ""),
        "decode_tps": metrics.get("decode_tps", ""),
        "stop_reason": metrics.get("stop_reason", ""),
        "net_tx": metrics.get("net_tx", ""),
        "net_rx": metrics.get("net_rx", ""),
        "net_combined": metrics.get("net_combined", ""),
        "net_packets": metrics.get("net_packets", ""),
        "num_requests": len(metrics.get("requests", [])),
        "wall_sec": record.get("wall_sec", ""),
        "log_file": record.get("log_file", ""),
        "json_file": str(json_path),
    }

    with open(csv_path, "a", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    log.ok(f"Saved structured results -> {json_path} & {csv_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenGP Distributed Cluster Automation Runner")
    parser.add_argument("--config", default="scripts/cluster_config.json", help="Path to cluster_config.json")
    parser.add_argument("--mode", choices=["prompt", "server"], help="Override run.run_mode")
    parser.add_argument("--model", help="Override run.model")
    parser.add_argument("--transport", help="Transport(s): vsi_p2p, libp2p, ipv4_tcp (comma-separated to sweep)")
    parser.add_argument("--coordinator-type", choices=["local", "remote"], help="Coordinator mode: local (auto-start on Master) or remote")
    parser.add_argument("--coordinator-port", type=int, help="Port for local Coordinator (default: 8765)")
    parser.add_argument("--prompt-file", help="Path to a plain-text file containing the prompt (supports newlines)")
    parser.add_argument("--io-timeout-ms", type=int, help="Override run.io_timeout_ms in ms (default: 600000)")
    parser.add_argument("--sync-code", action="store_true", help="Force sync source files to workers")
    parser.add_argument("--rebuild", action="store_true", help="Force CMake rebuild on workers")
    parser.add_argument("--keep-workers", action="store_true", help="Do not stop workers when Master exits")
    parser.add_argument("--fail-fast", action="store_true", help="Abort remaining transports in sweep on first failure")
    parser.add_argument("--results-csv", default="logs/results.csv", help="Path to summary CSV results file")
    parser.add_argument("--dry-run", action="store_true", help="Print planned decisions without executing")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(
            f"[-] Config not found: {cfg_path}\n"
            f"    Copy scripts/cluster_config.example.json -> scripts/cluster_config.json and fill in your credentials.",
            file=sys.stderr,
        )
        return 1

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    run_cfg: Dict[str, Any] = cfg["run"]
    master_cfg: Dict[str, Any] = cfg["master"]
    all_workers: List[Dict[str, Any]] = cfg.get("workers", [])
    workers = [w for w in all_workers if w.get("enabled", True)]

    if args.mode:
        run_cfg["run_mode"] = args.mode
    if args.model:
        run_cfg["model"] = args.model
    if args.transport:
        run_cfg["transport"] = args.transport
    if args.coordinator_type:
        run_cfg["coordinator_type"] = args.coordinator_type
    if args.coordinator_port is not None:
        run_cfg["coordinator_local_port"] = args.coordinator_port
    if args.prompt_file:
        run_cfg["prompt_file"] = args.prompt_file
    if args.io_timeout_ms is not None:
        run_cfg["io_timeout_ms"] = args.io_timeout_ms
    if args.sync_code:
        run_cfg["sync_code"] = True
    if args.rebuild:
        run_cfg["rebuild"] = True
    if args.keep_workers:
        run_cfg["stop_workers_on_exit"] = False

    coord_type = str(run_cfg.get("coordinator_type", "remote") or "remote").strip().lower()
    if coord_type not in {"local", "remote"}:
        print(f"[-] Invalid coordinator_type: {coord_type!r}. Allowed: local, remote", file=sys.stderr)
        return 1

    valid_transports = {"vsi_p2p", "libp2p", "ipv4_tcp"}
    transports = [t.strip() for t in str(run_cfg.get("transport", "vsi_p2p")).split(",") if t.strip()]
    if not transports or any(t not in valid_transports for t in transports):
        print(f"[-] Invalid transport(s): {transports}. Allowed: {sorted(valid_transports)}", file=sys.stderr)
        return 1

    master_repo = Path(master_cfg.get("repo_dir", ".")).resolve()
    ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log = ClusterLogger(master_repo / "logs" / f"cluster_{ts_str}.log")

    prompt_text = str(run_cfg.get("prompt", "Hello!"))
    prompt_file_val = str(run_cfg.get("prompt_file", "") or "").strip()
    if prompt_file_val:
        pf = Path(prompt_file_val)
        if not pf.is_absolute():
            pf = master_repo / pf
        if not pf.exists():
            log.error(f"Prompt file not found: {pf}")
            log.close()
            return 1
        prompt_text = pf.read_text(encoding="utf-8")
        log.decision(f"Loaded prompt from {pf}: {format_prompt_preview(prompt_text)}")

    log.decision(
        f"Run plan: mode={run_cfg['run_mode']}, model={run_cfg['model']}, "
        f"transports={transports}, workers={len(workers)}, dry_run={args.dry_run}"
    )

    # 1. Preflight checks on Master
    needs_sshpass = any(bool(w.get("password", "")) for w in workers)
    if needs_sshpass and shutil.which("sshpass") is None:
        if args.dry_run:
            log.warn("`sshpass` is not installed on Master (install with: sudo apt install -y sshpass)")
        else:
            log.error("`sshpass` is not installed on Master. Install it with: sudo apt install -y sshpass")
            log.close()
            return 1

    master_bin = master_repo / "build" / "opengp_executor"
    if not master_bin.exists():
        log.error(f"Master binary missing: {master_bin} (build it first)")
        log.close()
        return 1

    models_dir = Path(master_cfg.get("models_dir", "./models"))
    if not models_dir.is_absolute():
        models_dir = master_repo / models_dir
    master_model_path = models_dir / run_cfg["model"]
    if not master_model_path.exists() and Path(run_cfg["model"]).name != run_cfg["model"]:
        candidate = models_dir / Path(run_cfg["model"]).name
        if candidate.exists():
            run_cfg["model"] = candidate.name
            master_model_path = candidate
            log.decision(f"Normalized model name -> {run_cfg['model']}")
    if not master_model_path.exists():
        log.error(f"Model not found on Master: {master_model_path}")
        log.close()
        return 1

    # 2. Verify SSH + optional code sync / rebuild on workers
    for w in workers:
        log.action(f"[{w['name']}] Checking SSH connectivity ({w['user']}@{w['host']})...")
        chk = ssh_cmd(w, "echo SSH_OK", dry_run=args.dry_run)
        if chk.returncode != 0 or (not args.dry_run and "SSH_OK" not in (chk.stdout or "")):
            log.error(f"[{w['name']}] SSH connection failed: {chk.stdout}")
            log.close()
            return 1
        log.ok(f"[{w['name']}] SSH reachable")

        if not sync_and_build_worker(
            w, master_repo, bool(run_cfg.get("sync_code", False)),
            bool(run_cfg.get("rebuild", False)), log, args.dry_run
        ):
            log.close()
            return 1

    # 3. Smart model distribution (Master -> Seed -> Inter-server chain)
    if workers and not distribute_model(master_model_path, run_cfg["model"], workers, log, args.dry_run):
        log.close()
        return 1

    # 3.5 Stop any stale remote workers before starting Coordinator
    if workers:
        stop_workers(workers, log, args.dry_run)

    # 3.6 Local Coordinator auto-start (if coordinator_type=local)
    local_coord_proc: Optional[subprocess.Popen] = None
    if coord_type == "local":
        coord_port = int(run_cfg.get("coordinator_local_port", 8765))
        local_ip = (
            str(master_cfg.get("advertise_host", "") or "").strip()
            or detect_local_ipv4(workers[0]["host"] if workers else "192.168.8.128")
            or "127.0.0.1"
        )
        run_cfg["coordinator_ws_url"] = f"ws://{local_ip}:{coord_port}"
        log.decision(f"Coordinator mode=local -> {run_cfg['coordinator_ws_url']}")
        ok_coord, local_coord_proc = ensure_local_coordinator(master_repo, coord_port, ts_str, log, args.dry_run)
        if not ok_coord:
            log.close()
            return 1

    # 4+. Execute for each requested transport (sequentially, sharing the synced model)
    overall_rc = 0
    try:
        for idx, tr in enumerate(transports):
            tr_cfg = dict(run_cfg)
            tr_cfg["transport"] = tr
            if len(transports) > 1:
                log.decision(f"=== Transport Sweep [{idx + 1}/{len(transports)}]: {tr} ===")

            if coord_type == "local" and local_coord_proc is not None and local_coord_proc.poll() is not None:
                coord_log_path = master_repo / "logs" / f"coordinator_{ts_str}.log"
                tail = ""
                if coord_log_path.exists():
                    tail = "\n" + "\n".join(coord_log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
                log.warn(f"Local Coordinator exited unexpectedly (rc={local_coord_proc.returncode}); restarting...{tail}")
                ok_coord, local_coord_proc = ensure_local_coordinator(master_repo, coord_port, ts_str, log, args.dry_run)
                if not ok_coord:
                    return 1

            master_fallback_ip = detect_local_ipv4(workers[0]["host"]) if workers else detect_local_ipv4()
            master_exec_cfg = make_node_config(tr_cfg, master_cfg, is_master=True, fallback_ipv4=master_fallback_ip)
            master_cfg_file = master_repo / "config" / "cluster_auto_master.json"
            master_cfg_file.parent.mkdir(parents=True, exist_ok=True)
            with open(master_cfg_file, "w", encoding="utf-8") as f:
                json.dump(master_exec_cfg, f, indent=2)
            log.ok(f"Wrote Master config ({tr}) -> {master_cfg_file}")

            for w in workers:
                w_exec_cfg = make_node_config(tr_cfg, w, is_master=False, fallback_ipv4=str(w.get("host", "")))
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
                    json.dump(w_exec_cfg, tf, indent=2)
                    tmp_path = Path(tf.name)
                try:
                    log.action(f"[{w['name']}] Uploading runtime config ({tr}) -> {w['repo_dir']}/config/cluster_auto_worker.json")
                    ok = scp_to_worker(tmp_path, w, f"{w['repo_dir']}/config/cluster_auto_worker.json", dry_run=args.dry_run)
                    if not ok:
                        log.error(f"[{w['name']}] Failed to upload config")
                        return 1
                finally:
                    tmp_path.unlink(missing_ok=True)

            for w in workers:
                if not start_worker(w, tr, log, args.dry_run):
                    stop_workers(workers, log, args.dry_run)
                    return 1

            min_nodes = 1 + len(workers)
            role = "server" if tr_cfg["run_mode"] == "server" else "head"
            master_cmd: List[str] = []
            if shutil.which("stdbuf"):
                master_cmd += ["stdbuf", "-oL", "-eL"]
            master_cmd += [
                str(master_bin),
                "--config", str(master_cfg_file),
                "--role", role,
                "--model", str(tr_cfg["model"]),
                "--ctx-size", str(int(tr_cfg.get("ctx_size", 4096))),
                "--max-tokens", str(int(tr_cfg.get("max_tokens", 256))),
                "--min-nodes", str(min_nodes),
            ]
            if role == "server":
                master_cmd += [
                    "--host", str(tr_cfg.get("http_host", "0.0.0.0")),
                    "--port", str(int(tr_cfg.get("http_port", 8080))),
                ]
            else:
                master_cmd += ["--prompt", prompt_text]

            cmd_preview = [c if i == 0 or master_cmd[i - 1] != "--prompt" else f"<prompt:{len(c.split())} words>" for i, c in enumerate(master_cmd)]
            log.action(f"Launching Master ({role}, transport={tr}, min_nodes={min_nodes}): {' '.join(shlex.quote(c) for c in cmd_preview)}")
            if args.dry_run:
                log.ok(f"[dry-run] Transport '{tr}' dry run complete.")
                continue

            master_proc: Optional[subprocess.Popen] = None
            rc = 1
            master_lines: List[str] = []
            t_run_start = time.time()
            stop_watchdog = threading.Event()
            abort_reason: List[Optional[str]] = [None]
            watchdog: Optional[threading.Thread] = None
            try:
                master_proc = subprocess.Popen(
                    master_cmd,
                    cwd=str(master_repo),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    bufsize=0,
                )

                def watch_workers() -> None:
                    while not stop_watchdog.wait(3.0):
                        if master_proc is None or master_proc.poll() is not None:
                            return
                        for w in workers:
                            if stop_watchdog.is_set() or master_proc.poll() is not None:
                                return
                            chk = ssh_cmd(
                                w,
                                "pgrep -f 'opengp_executor.*--role worker' >/dev/null && echo ALIVE || echo DEAD; "
                                "tail -n 30 /tmp/opengp_worker.log 2>/dev/null || true",
                                timeout=5,
                            )
                            if chk.returncode != 0:
                                continue
                            lines = (chk.stdout or "").splitlines()
                            if not lines:
                                continue
                            state = lines[0].strip()
                            reason: Optional[str] = None
                            if state == "DEAD" and master_proc.poll() is None:
                                reason = "worker process exited unexpectedly"
                            else:
                                for ln in lines[1:]:
                                    if any(m in ln for m in WORKER_FATAL_MARKERS):
                                        reason = ln.strip()
                                        break
                            if reason:
                                abort_reason[0] = f"[{w['name']}] {reason}"
                                log.error(f"[{w['name']}] Fail-fast triggered during inference: {reason}")
                                if master_proc.poll() is None:
                                    master_proc.terminate()
                                    try:
                                        master_proc.wait(timeout=1.5)
                                    except subprocess.TimeoutExpired:
                                        master_proc.kill()
                                stop_watchdog.set()
                                return

                if workers:
                    watchdog = threading.Thread(target=watch_workers, daemon=True)
                    watchdog.start()

                sig_count = [0]

                def forward_sig(signum: int, _frame: Any) -> None:
                    sig_count[0] += 1
                    stop_watchdog.set()
                    if master_proc and master_proc.poll() is None:
                        if sig_count[0] >= 2:
                            master_proc.kill()
                        else:
                            master_proc.send_signal(signum)

                            def escalate_kill() -> None:
                                time.sleep(1.5)
                                if master_proc and master_proc.poll() is None:
                                    master_proc.kill()

                            threading.Thread(target=escalate_kill, daemon=True).start()

                signal.signal(signal.SIGINT, forward_sig)
                signal.signal(signal.SIGTERM, forward_sig)

                assert master_proc.stdout is not None
                fd = master_proc.stdout.fileno()
                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                line_buf = ""
                while True:
                    try:
                        raw_bytes = os.read(fd, 256)
                    except InterruptedError:
                        if sig_count[0] > 0 and master_proc.poll() is not None:
                            break
                        continue
                    if not raw_bytes:
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            log.raw_chunk(tail)
                            line_buf += tail
                        if line_buf:
                            master_lines.append(line_buf.rstrip("\r\n"))
                        break
                    chunk = decoder.decode(raw_bytes, final=False)
                    if not chunk:
                        continue
                    log.raw_chunk(chunk)
                    line_buf += chunk
                    while "\n" in line_buf:
                        complete, line_buf = line_buf.split("\n", 1)
                        master_lines.append(complete.rstrip("\r"))
                rc = master_proc.wait()
                stop_watchdog.set()
                if abort_reason[0]:
                    rc = 1
                    overall_rc = 1
                    log.error(f"Master ({tr}) aborted by fail-fast watchdog: {abort_reason[0]}. Dumping worker logs...")
                    dump_worker_logs(workers, log)
                elif rc == 0:
                    log.ok(f"Master ({tr}) exited cleanly (rc=0).")
                else:
                    overall_rc = rc
                    log.error(f"Master ({tr}) exited with error (rc={rc}). Dumping worker logs...")
                    dump_worker_logs(workers, log)
            finally:
                stop_watchdog.set()
                if watchdog is not None:
                    watchdog.join(timeout=6)
                wall_sec = round(time.time() - t_run_start, 2)
                metrics = parse_run_metrics(master_lines)
                csv_path = Path(args.results_csv)
                if not csv_path.is_absolute():
                    csv_path = master_repo / csv_path
                record = {
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    "status": "success" if rc == 0 else "failed",
                    "exit_code": rc,
                    "run_mode": tr_cfg["run_mode"],
                    "model": tr_cfg["model"],
                    "transport": tr,
                    "num_nodes": min_nodes,
                    "ctx_size": int(tr_cfg.get("ctx_size", 4096)),
                    "max_tokens": int(tr_cfg.get("max_tokens", 256)),
                    "prompt_preview": format_prompt_preview(prompt_text),
                    "prompt_words": len(prompt_text.split()),
                    "workers": [{"name": w["name"], "host": w["host"]} for w in workers],
                    "wall_sec": wall_sec,
                    "log_file": str(log.log_path),
                    "metrics": metrics,
                }
                if abort_reason[0]:
                    record["error_reason"] = abort_reason[0]
                save_structured_results(master_repo, ts_str, csv_path, record, log)

                is_last = (idx + 1 == len(transports))
                if not is_last or tr_cfg.get("stop_workers_on_exit", True):
                    stop_workers(workers, log, dry_run=False)
                else:
                    log.decision("stop_workers_on_exit=false -> leaving remote workers running")

                if rc != 0 and args.fail_fast and not is_last:
                    log.error("--fail-fast set -> aborting remaining transports in sweep.")
                    break
    finally:
        if local_coord_proc is not None:
            if local_coord_proc.poll() is not None:
                log.warn(f"Local Coordinator had already exited (rc={local_coord_proc.returncode}).")
            elif run_cfg.get("stop_workers_on_exit", True):
                log.action(f"Stopping local Coordinator (pid={local_coord_proc.pid})...")
                local_coord_proc.terminate()
                try:
                    local_coord_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    local_coord_proc.kill()
            else:
                log.decision(f"stop_workers_on_exit=false -> leaving local Coordinator running (pid={local_coord_proc.pid})")
        log.close()

    return overall_rc


if __name__ == "__main__":
    sys.exit(main())
