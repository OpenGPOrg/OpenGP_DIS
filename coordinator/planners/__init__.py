from __future__ import annotations

from typing import Dict, List

from .base_planner import BaseLayerPlanner
from .greedy_planner import GreedyLayerPlanner
from .models import LayerPlannerStrategy, NodeCandidate, PlannedStage, PlanningContext
from .optimal_planner import OptimalLayerPlanner

_PLANNERS: Dict[str, LayerPlannerStrategy] = {
    "base": BaseLayerPlanner(),
    "greedy": GreedyLayerPlanner(),
    "optimal": OptimalLayerPlanner(),
}


def list_planners() -> List[str]:
    return list(_PLANNERS.keys())


def get_planner(name: str) -> LayerPlannerStrategy:
    key = (name or "base").strip().lower()
    if key not in _PLANNERS:
        valid = ", ".join(list_planners())
        raise ValueError(f"Unknown layer planner strategy '{name}' (valid: {valid})")
    return _PLANNERS[key]


def plan_pipeline_stages(
    candidates: List[NodeCandidate],
    head_node_id: str,
    n_layers: int,
    layer_weight_bytes: List[int],
    kv_bytes_per_tok_attn: int,
    requested_ctx_size: int,
    prefer_single_node_if_fits: bool = False,
    strategy: str = "base",
    lm_head_bytes: int = 0,
    embed_bytes: int = 0,
    d_model: int = 0,
    tail_lm_head_mode: str = "auto",
) -> List[PlannedStage]:
    planner = get_planner(strategy)
    ctx = PlanningContext(
        candidates=candidates,
        head_node_id=head_node_id,
        n_layers=n_layers,
        layer_weight_bytes=layer_weight_bytes,
        kv_bytes_per_tok_attn=kv_bytes_per_tok_attn,
        requested_ctx_size=requested_ctx_size,
        lm_head_bytes=lm_head_bytes,
        embed_bytes=embed_bytes,
        d_model=d_model,
        tail_lm_head_mode=tail_lm_head_mode,
        prefer_single_node_if_fits=prefer_single_node_if_fits,
    )
    return planner.plan(ctx)


__all__ = [
    "LayerPlannerStrategy",
    "NodeCandidate",
    "PlannedStage",
    "PlanningContext",
    "BaseLayerPlanner",
    "GreedyLayerPlanner",
    "OptimalLayerPlanner",
    "get_planner",
    "list_planners",
    "plan_pipeline_stages",
]
