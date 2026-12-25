"""
Backwards-compatible facade for OpenGP pipeline layer placement strategies.

Concrete strategy implementations live under `coordinator/planners/`:
- `base`    : Original memory-weighted largest-remainder split + overflow rebalancing
- `greedy`  : Compute-bandwidth-aware greedy placement + Tail lm_head offload
- `optimal` : Exact DP min-latency solver over layer splits and lm_head placement
"""

from planners import (  # noqa: F401
    BaseLayerPlanner,
    GreedyLayerPlanner,
    LayerPlannerStrategy,
    NodeCandidate,
    OptimalLayerPlanner,
    PlannedStage,
    PlanningContext,
    get_planner,
    list_planners,
    plan_pipeline_stages,
)
