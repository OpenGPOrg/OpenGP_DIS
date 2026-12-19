#!/usr/bin/env python3
"""Batch runner to fairly & safely benchmark all GGUF models in a directory.

Discovers all standalone `.gguf` models under `--model-dir` (skipping mmproj
projectors and secondary split shards), sorts them smallest -> largest, warms
the OS page cache safely when host RAM permits, invokes `benchmark_backends.py`
with fixed fair/VM-safe defaults, saves one JSON per model under
`--json-out-dir`, and writes a consolidated Markdown + JSON summary.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
INFERENCE_SYSTEM_DIR = SCRIPTS_DIR.parent
WORKSPACE_ROOT = INFERENCE_SYSTEM_DIR.parent
BENCHMARK_SCRIPT = SCRIPTS_DIR / "benchmark_backends.py"

# Fixed fair & memory-safe benchmark defaults (override per-model via benchmark_backends.py)
FIXED_CTX_SIZE = 1024
FIXED_MAX_TOKENS = 128
FIXED_KV_PRECISION = "f16"
FIXED_ORDER_SEED = 42
FIXED_VRAM_UTIL = 0.90
FIXED_MAX_SWAP_GROWTH_MB = 1024
FIXED_MODEL_COOLDOWN_GPU_S = 10.0
FIXED_MODEL_COOLDOWN_CPU_S = 20.0

DEFAULT_OPENGP_SERVER_BIN = INFERENCE_SYSTEM_DIR / "build" / "opengp_server"
DEFAULT_OPENGP_CLI_BIN = INFERENCE_SYSTEM_DIR / "build" / "opengp_infer"
DEFAULT_LLAMA_SERVER_BIN = WORKSPACE_ROOT / "others" / "llama_cpp" / "build" / "bin" / "llama-server"
DEFAULT_LLAMA_CLI_BIN = WORKSPACE_ROOT / "others" / "llama_cpp" / "build" / "bin" / "llama-completion"
DEFAULT_IK_SERVER_BIN = WORKSPACE_ROOT / "others" / "ik_llama_cpp" / "build" / "bin" / "llama-server"
DEFAULT_IK_CLI_BIN = WORKSPACE_ROOT / "others" / "ik_llama_cpp" / "build" / "bin" / "llama-cli"
DEFAULT_MESH_FALLBACK_BIN = WORKSPACE_ROOT / "others" / "mesh-llm" / "target" / "release" / "mesh-llm"

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def resolve_default_mesh_bin() -> Path:
    found = shutil.which("mesh-llm")
    return Path(found) if found else DEFAULT_MESH_FALLBACK_BIN


def read_meminfo_mb() -> dict[str, int]:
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
    return {
        "total_mb": vals["MemTotal"],
        "avail_mb": vals["MemAvailable"],
        "swap_used_mb": max(0, vals.get("SwapTotal", 0) - vals.get("SwapFree", 0)),
    }


def read_gpu_vram_mb() -> tuple[int, int] | None:
    """Return (free_mib, total_mib) for GPU 0 via nvidia-smi, or None if unavailable."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--id=0",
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


def check_gpu_vram_guard(device: str, min_free_vram_pct: float, stage: str) -> bool:
    """Abort GPU sweeps cleanly when another process is occupying too much VRAM."""
    if device == "cpu" or min_free_vram_pct <= 0.0:
        return True
    vram = read_gpu_vram_mb()
    if vram is None:
        return True
    free_mib, total_mib = vram
    if total_mib <= 0:
        return True
    pct_free = 100.0 * free_mib / total_mib
    print(
        f"[*] GPU VRAM check ({stage}): {free_mib} / {total_mib} MiB free "
        f"({pct_free:.1f}% | required >= {min_free_vram_pct:.1f}%)",
        flush=True,
    )
    if pct_free < min_free_vram_pct:
        print(
            f"[-] ABORTING GPU sweep: only {pct_free:.1f}% VRAM is free ({free_mib}/{total_mib} MiB), "
            f"below --min-free-vram-pct {min_free_vram_pct:.1f}%.\n"
            f"    Another process is likely using the GPU (check `nvidia-smi`).\n"
            f"    Re-run when the GPU is idle (with --skip-existing to resume), or pass "
            f"--min-free-vram-pct 0 to force a low-VRAM stress test.",
            file=sys.stderr,
            flush=True,
        )
        return False
    return True


def compute_min_free_ram_mb() -> int:
    mem = read_meminfo_mb()
    if not mem:
        return 4096
    total = mem["total_mb"]
    # Reserve 4 GiB on >=16 GiB servers; scale proportionally on smaller 8 GiB laptops.
    return 4096 if total >= 16384 else max(1024, total // 4)


def timeout_for_model(size_bytes: int, device: str) -> int:
    if device == "cpu":
        return 300
    gib = size_bytes / (1024.0 ** 3)
    if gib <= 10.0:
        return 180
    if gib <= 18.0:
        return 240
    return 300


def discover_gguf_models(model_dir: Path) -> list[Path]:
    models: list[Path] = []
    for path in sorted(model_dir.rglob("*.gguf")):
        if not path.is_file():
            continue
        lower = path.name.lower()
        if "mmproj" in lower:
            continue
        shard = _SHARD_RE.search(path.name)
        if shard and int(shard.group(1)) != 1:
            continue
        models.append(path)
    # Smallest first so dense/fast models complete before large MoE models.
    models.sort(key=lambda p: (p.stat().st_size, p.name.lower()))
    return models


def warm_page_cache(model_path: Path, min_free_ram_mb: int) -> None:
    """Sequentially warm OS page cache when the model safely fits within host RAM."""
    mem = read_meminfo_mb()
    size_mb = model_path.stat().st_size / (1024.0 * 1024.0)
    if mem:
        if size_mb >= mem["total_mb"] * 0.80:
            print(
                f"  [Cache] Skipping page-cache pre-read ({size_mb / 1024:.1f} GiB >= 80% of "
                f"{mem['total_mb'] / 1024:.1f} GiB host RAM)",
                flush=True,
            )
            return
        if mem["avail_mb"] < min_free_ram_mb + 1024:
            print(
                f"  [Cache] Skipping page-cache pre-read (MemAvailable={mem['avail_mb']} MiB)",
                flush=True,
            )
            return

    t0 = time.perf_counter()
    print(f"  [Cache] Warming OS page cache for {model_path.name} ({size_mb / 1024:.2f} GiB)...", flush=True)
    chunk_bytes = 8 * 1024 * 1024
    with open(model_path, "rb") as fh:
        while fh.read(chunk_bytes):
            pass
    dt = time.perf_counter() - t0
    rate = (size_mb / dt) if dt > 0 else 0.0
    print(f"  [Cache] Warmed in {dt:.1f}s ({rate:.0f} MiB/s)", flush=True)


def sanitize_stem(model_path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_path.stem)


def build_benchmark_cmd(
    model_path: Path,
    json_out: Path,
    args: argparse.Namespace,
    min_free_ram_mb: int,
) -> list[str]:
    is_cpu = args.device == "cpu"
    warmup = 1 if args.measurement == "http" else 2
    iter_cooldown = 5.0 if is_cpu else 2.0
    backend_cooldown = 30.0 if is_cpu else 15.0
    timeout_s = timeout_for_model(model_path.stat().st_size, args.device)

    cmd = [
        sys.executable,
        str(BENCHMARK_SCRIPT),
        "--model", str(model_path),
        "--measurement", args.measurement,
        "--order-seed", str(FIXED_ORDER_SEED),
        "--device", args.device,
        "--ctx-size", str(FIXED_CTX_SIZE),
        "--kv-precision", FIXED_KV_PRECISION,
        "--max-tokens", str(FIXED_MAX_TOKENS),
        "--warmup", str(warmup),
        "--iterations", str(args.iterations),
        "--iter-cooldown", str(iter_cooldown),
        "--backend-cooldown", str(backend_cooldown),
        "--vram-util", f"{FIXED_VRAM_UTIL:.2f}",
        "--min-free-ram-mb", str(min_free_ram_mb),
        "--max-swap-growth-mb", str(FIXED_MAX_SWAP_GROWTH_MB),
        "--run-timeout", str(timeout_s),
        "--mesh-llm-bin", str(args.mesh_llm_bin),
        "--json-out", str(json_out),
    ]

    if args.backends:
        cmd.extend(["--backends", args.backends])

    if args.measurement == "http":
        cmd.extend([
            "--opengp-server-bin", str(args.opengp_server_bin),
            "--llama-cpp-server-bin", str(args.llama_cpp_server_bin),
            "--ik-llama-cpp-server-bin", str(args.ik_llama_cpp_server_bin),
        ])
        # Gemma chat templates work cleanly with empty system prompt
        if "gemma" in model_path.name.lower():
            cmd.extend(["--system-prompt", ""])
    else:
        cmd.extend([
            "--opengp-bin", str(args.opengp_bin),
            "--llama-cpp-bin", str(args.llama_cpp_bin),
            "--ik-llama-cpp-bin", str(args.ik_llama_cpp_bin),
        ])

    if args.verbose:
        cmd.append("-v")
    return cmd


def write_consolidated_summary(
    json_out_dir: Path,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    summary_json = json_out_dir / "all_models_summary.json"
    summary_md = json_out_dir / "all_models_summary.md"

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_dir": str(args.model_dir),
        "device": args.device,
        "measurement": args.measurement,
        "iterations": args.iterations,
        "fixed_config": {
            "ctx_size": FIXED_CTX_SIZE,
            "max_tokens": FIXED_MAX_TOKENS,
            "kv_precision": FIXED_KV_PRECISION,
            "order_seed": FIXED_ORDER_SEED,
            "vram_util": FIXED_VRAM_UTIL,
            "max_swap_growth_mb": FIXED_MAX_SWAP_GROWTH_MB,
        },
        "models": records,
    }
    summary_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    backends = ["opengp", "llama_cpp", "ik_llama_cpp", "mesh_llm"]
    lines = [
        f"# All-Model Benchmark Summary ({args.device.upper()} / {args.measurement.upper()})",
        "",
        f"- **Model Dir:** `{args.model_dir}`",
        f"- **Fixed Config:** `ctx={FIXED_CTX_SIZE}`, `max_tokens={FIXED_MAX_TOKENS}`, `kv={FIXED_KV_PRECISION}`, "
        f"`iters={args.iterations}`, `vram_util={FIXED_VRAM_UTIL:.2f}`, `order_seed={FIXED_ORDER_SEED}`",
        "",
        "| Model | Size (GiB) | OpenGP | llama.cpp | ik_llama.cpp | mesh-llm | Report |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    for rec in records:
        by_backend = {r["backend"]: r for r in rec.get("results", [])}
        cells: list[str] = []
        for b in backends:
            res = by_backend.get(b)
            if not res:
                cells.append("-")
                continue
            status = res.get("status", "unknown")
            if status == "ok":
                if args.measurement == "http":
                    tps = res.get("output_tps") or 0.0
                    ms = res.get("avg_wall_ms") or 0.0
                    cells.append(f"**{tps:.2f} tok/s** ({ms:.0f} ms)")
                else:
                    p_tps = res.get("total_prefill_tps") or 0.0
                    d_tps = res.get("total_decode_tps") or 0.0
                    cells.append(f"P:{p_tps:.1f} / D:{d_tps:.1f}")
            else:
                reason = (res.get("reason") or status).splitlines()[0][:48]
                cells.append(f"*{status}* (`{reason}`)")
        lines.append(
            f"| `{rec['model_name']}` | {rec['size_gib']:.2f} | "
            + " | ".join(cells)
            + f" | `{rec['report_file']}` |"
        )

    lines.append("")
    summary_md.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely and fairly benchmark all GGUF models in a directory across all backends."
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory containing .gguf model files")
    parser.add_argument("--json-out-dir", type=Path, required=True, help="Directory to save per-model JSONs and summary")
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu", "auto"], help="Target execution device (default: gpu)")
    parser.add_argument("--measurement", default="http", choices=["http", "native"], help="Benchmark mode (default: http)")
    parser.add_argument("-n", "--iterations", type=int, default=5, help="Measured iterations per backend (default: 5)")
    parser.add_argument(
        "-b", "--backends",
        default=None,
        help="Optional comma-separated subset of backends (default: all 4 in reproducible shuffled order)",
    )

    # Binary overrides (default to workspace standard paths + PATH lookup for mesh-llm)
    parser.add_argument("--opengp-server-bin", type=Path, default=DEFAULT_OPENGP_SERVER_BIN)
    parser.add_argument("--opengp-bin", type=Path, default=DEFAULT_OPENGP_CLI_BIN)
    parser.add_argument("--llama-cpp-server-bin", type=Path, default=DEFAULT_LLAMA_SERVER_BIN)
    parser.add_argument("--llama-cpp-bin", type=Path, default=DEFAULT_LLAMA_CLI_BIN)
    parser.add_argument("--ik-llama-cpp-server-bin", type=Path, default=DEFAULT_IK_SERVER_BIN)
    parser.add_argument("--ik-llama-cpp-bin", type=Path, default=DEFAULT_IK_CLI_BIN)
    parser.add_argument(
        "--mesh-llm-bin",
        type=Path,
        default=resolve_default_mesh_bin(),
        help="Path to mesh-llm binary (default: `which mesh-llm` if in PATH, else others/mesh-llm/target/release/mesh-llm)",
    )

    parser.add_argument(
        "--min-free-vram-pct",
        type=float,
        default=80.0,
        help="Abort GPU sweep if free NVIDIA VRAM is below this percentage (default: 80.0; 0 to disable)",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip models that already have a saved JSON report")
    parser.add_argument("--dry-run", action="store_true", help="Print discovered models and planned commands without running")
    parser.add_argument("-v", "--verbose", action="store_true", help="Pass -v to benchmark_backends.py")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model_dir.is_dir():
        print(f"[-] Error: --model-dir is not a directory: {args.model_dir}", file=sys.stderr)
        return 1
    if not BENCHMARK_SCRIPT.is_file():
        print(f"[-] Error: benchmark_backends.py not found at {BENCHMARK_SCRIPT}", file=sys.stderr)
        return 1
    if args.iterations < 1:
        print("[-] Error: --iterations must be >= 1", file=sys.stderr)
        return 1
    if not 0.0 <= args.min_free_vram_pct <= 100.0:
        print("[-] Error: --min-free-vram-pct must be between 0 and 100", file=sys.stderr)
        return 1

    models = discover_gguf_models(args.model_dir)
    if not models:
        print(f"[-] Error: No standalone .gguf models found in {args.model_dir}", file=sys.stderr)
        return 1

    min_free_ram_mb = compute_min_free_ram_mb()
    args.json_out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print(f"OPENGP ALL-MODEL BENCHMARK SWEEP ({args.device.upper()} / {args.measurement.upper()})")
    print("=" * 96)
    print(f"Model dir    : {args.model_dir} ({len(models)} models discovered, sorted smallest -> largest)")
    print(f"JSON out dir : {args.json_out_dir}")
    print(f"Fixed params : ctx={FIXED_CTX_SIZE}, max_tokens={FIXED_MAX_TOKENS}, kv={FIXED_KV_PRECISION}, "
          f"iters={args.iterations}, vram_util={FIXED_VRAM_UTIL:.2f}, min_free_ram={min_free_ram_mb} MiB, "
          f"max_swap_growth={FIXED_MAX_SWAP_GROWTH_MB} MiB, min_free_vram={args.min_free_vram_pct:.0f}%")
    if args.measurement == "http":
        print(f"Binaries     : opengp={args.opengp_server_bin}")
        print(f"               llama_cpp={args.llama_cpp_server_bin}")
        print(f"               ik_llama_cpp={args.ik_llama_cpp_server_bin}")
    else:
        print(f"Binaries     : opengp={args.opengp_bin}")
        print(f"               llama_cpp={args.llama_cpp_bin}")
        print(f"               ik_llama_cpp={args.ik_llama_cpp_bin}")
    print(f"               mesh_llm={args.mesh_llm_bin}")
    print("-" * 96)
    for idx, m in enumerate(models, 1):
        gib = m.stat().st_size / (1024.0 ** 3)
        print(f"  [{idx}/{len(models)}] {m.name} ({gib:.2f} GiB)")
    print("=" * 96, flush=True)

    if not args.dry_run and not check_gpu_vram_guard(args.device, args.min_free_vram_pct, "preflight"):
        return 2

    records: list[dict[str, Any]] = []
    model_cooldown = FIXED_MODEL_COOLDOWN_CPU_S if args.device == "cpu" else FIXED_MODEL_COOLDOWN_GPU_S

    for idx, model_path in enumerate(models, 1):
        size_gib = model_path.stat().st_size / (1024.0 ** 3)
        report_name = f"bench_{sanitize_stem(model_path)}_{args.measurement}_{args.device}.json"
        json_out = args.json_out_dir / report_name
        cmd = build_benchmark_cmd(model_path, json_out, args, min_free_ram_mb)

        print(f"\n[{idx}/{len(models)}] Model: {model_path.name} ({size_gib:.2f} GiB) -> {json_out.name}", flush=True)
        if args.dry_run:
            print("  DRY-RUN CMD:", " ".join(cmd), flush=True)
            continue

        if not check_gpu_vram_guard(args.device, args.min_free_vram_pct, f"before {model_path.name}"):
            return 2

        if args.skip_existing and json_out.is_file():
            try:
                existing = json.loads(json_out.read_text(encoding="utf-8"))
                print(f"  [*] Skipping (existing report found: {json_out})", flush=True)
                records.append({
                    "model_name": model_path.name,
                    "model_path": str(model_path),
                    "size_gib": round(size_gib, 3),
                    "report_file": report_name,
                    "exit_code": 0,
                    "results": existing.get("results", []),
                })
                write_consolidated_summary(args.json_out_dir, records, args)
                continue
            except Exception:
                pass

        if idx > 1 and model_cooldown > 0:
            print(f"  [Cooldown] Waiting {model_cooldown:.0f}s between models...", flush=True)
            time.sleep(model_cooldown)

        warm_page_cache(model_path, min_free_ram_mb)

        proc = subprocess.run(cmd)
        results_list: list[dict[str, Any]] = []
        if json_out.is_file():
            try:
                data = json.loads(json_out.read_text(encoding="utf-8"))
                results_list = data.get("results", [])
            except Exception as exc:
                print(f"  [!] Warning: Could not parse {json_out}: {exc}", file=sys.stderr)

        records.append({
            "model_name": model_path.name,
            "model_path": str(model_path),
            "size_gib": round(size_gib, 3),
            "report_file": report_name,
            "exit_code": proc.returncode,
            "results": results_list,
        })
        write_consolidated_summary(args.json_out_dir, records, args)

    if not args.dry_run:
        print("\n" + "=" * 96)
        print(f"[*] Sweep complete! Consolidated reports saved to:")
        print(f"    - {args.json_out_dir / 'all_models_summary.md'}")
        print(f"    - {args.json_out_dir / 'all_models_summary.json'}")
        print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
