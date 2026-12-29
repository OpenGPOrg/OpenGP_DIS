from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List


@dataclass
class NodeCandidate:
    node_id: str
    endpoint: str
    backend_kind: str  # CUDA | METAL | VULKAN | CPU
    device_name: str
    is_gpu: bool
    is_igpu: bool
    free_vram_bytes: int
    total_vram_bytes: int
    free_ram_bytes: int
    total_ram_bytes: int
    cpu_threads: int
    contribution_pct: float
    is_head: bool = False
    measured_bw_gbps: float = 0.0
    measured_prefill_gflops: float = 0.0


@dataclass
class PlannedStage:
    node_id: str
    endpoint: str
    layer_start: int
    layer_end: int
    is_head: bool
    is_tail: bool
    apply_final_norm: bool
    prev_node_id: str
    next_node_id: str
    head_node_id: str
    score: float
    lm_head_on_tail: bool = False


@dataclass
class PlanningContext:
    candidates: List[NodeCandidate]
    head_node_id: str
    n_layers: int
    layer_weight_bytes: List[int]
    kv_bytes_per_tok_attn: int
    requested_ctx_size: int
    lm_head_bytes: int = 0
    embed_bytes: int = 0
    d_model: int = 0
    tail_lm_head_mode: str = "auto"  # auto | on | off
    prefer_single_node_if_fits: bool = False
    estimated_wan_rtt_ms: float = 40.0
    extra: dict = field(default_factory=dict)


class LayerPlannerStrategy(ABC):
    """Abstract strategy interface for distributed pipeline layer placement."""

    name: str = ""
    description: str = ""

    @abstractmethod
    def plan(self, ctx: PlanningContext) -> List[PlannedStage]:
        """Partition [0..ctx.n_layers) across eligible nodes and return ordered ring stages."""
