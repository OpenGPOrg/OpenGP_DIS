"""Data models for multi-backend inference benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RunResult:
    iteration: int
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    prefill_tps: float
    decode_ms: float
    decode_tps: float
    wall_ms: float
    cpu_temp_c: float | None = None
    notes: str = ""


@dataclass
class BackendSummary:
    backend: str
    status: str  # "ok", "skipped", "error"
    reason: str = ""
    runs: list[RunResult] = field(default_factory=list)
    avg_prefill_tps: float = 0.0
    median_prefill_tps: float = 0.0
    std_prefill_tps: float = 0.0
    avg_decode_tps: float = 0.0
    median_decode_tps: float = 0.0
    std_decode_tps: float = 0.0
    avg_prefill_ms: float = 0.0
    avg_decode_ms: float = 0.0
    avg_total_infer_ms: float = 0.0
    avg_wall_ms: float = 0.0
    total_prefill_tps: float = 0.0
    total_decode_tps: float = 0.0
    total_prompt_tokens: int = 0
    total_generated_tokens: int = 0
    prompt_tokens: int = 0
    generated_tokens: int = 0


@dataclass
class BenchmarkConfig:
    model: Path
    backends: list[str]
    device: str = "cpu"
    gpu_flavor: str = "auto"
    gpu_layers: int | None = None
    gpu_id: int | None = None
    kv_precision: str = "f16"
    iterations: int = 3
    warmup: int = 1
    max_tokens: int = 32
    ctx_size: int = 512
    threads: int = 0
    prompt: str = ""
    dataset: Path | None = None
    dataset_format: str = "auto"
    dataset_seed: int = 42
    min_prompt_chars: int = 64
    max_prompt_chars: int = 0
    prompts: list[str] = field(default_factory=list)
    allow_prefix_cache: bool = False
    iter_cooldown: float = 2.0
    backend_cooldown: float = 15.0
    max_cpu_temp: float = 0.0
    opengp_bin: Path = Path()
    llama_cpp_bin: Path = Path()
    ik_llama_cpp_bin: Path = Path()
    ik_rtr: bool = False
    ik_moe_cache_mb: int = 0
    llama_n_cpu_moe: int | None = None
    vram_util: float = 0.85
    moe_mode: str = "auto"
    auto_fit: bool = True
    run_timeout_s: float = 180.0
    min_free_ram_mb: int = 3072
    max_swap_growth_mb: int = 1024
    mesh_llm_bin: Path = Path()
    mesh_port: int = 19337
    json_out: Path | None = None
    verbose: bool = False
