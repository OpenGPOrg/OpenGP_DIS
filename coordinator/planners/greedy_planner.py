from __future__ import annotations

from typing import List

from .models import LayerPlannerStrategy, NodeCandidate, PlannedStage, PlanningContext
from .scoring import (
    avg_kv_bytes_per_layer,
    build_ring_stages,
    effective_memory_budget,
    estimate_bandwidth_gbps,
    estimate_layer_compute_ms,
    is_discrete_gpu,
    resolve_tail_lm_head,
    validate_and_split_head_workers,
)


class GreedyLayerPlanner(LayerPlannerStrategy):
    """
    Compute-bandwidth-aware greedy layer planner.

    - Places the strongest GPU worker at the Tail stage so it can own `lm_head` + sampling.
    - Reserves `lm_head` memory on whichever node owns `lm_head`.
    - Greedily assigns each remaining layer to the node with spare memory that incurs the
      lowest marginal compute latency.
    """

    name = "greedy"
    description = "Bandwidth-aware greedy placement with Tail lm_head offload"

    def plan(self, ctx: PlanningContext) -> List[PlannedStage]:
        head, workers = validate_and_split_head_workers(ctx)
        n_layers = ctx.n_layers

        ranked_workers = sorted(
            workers,
            key=lambda w: (
                2 if is_discrete_gpu(w) else (1 if w.is_gpu else 0),
                estimate_bandwidth_gbps(w),
                effective_memory_budget(w),
            ),
            reverse=True,
        )

        max_workers = max(0, n_layers - 1)
        chosen_workers = ranked_workers[:max_workers]
        if len(chosen_workers) > 1:
            fastest = chosen_workers[0]
            chosen_workers = chosen_workers[1:] + [fastest]

        ordered: List[NodeCandidate] = [head] + chosen_workers
        k = len(ordered)
        bws = [estimate_bandwidth_gbps(n) for n in ordered]

        if k == 1:
            return build_ring_stages(ordered, [n_layers], bws, head.node_id, lm_head_on_tail=False)

        avg_kv = avg_kv_bytes_per_layer(ctx)
        avg_layer_bytes = (
            int(sum(ctx.layer_weight_bytes) / len(ctx.layer_weight_bytes))
            if ctx.layer_weight_bytes
            else 160 * 1024 * 1024
        )
        per_layer_bytes = [
            ctx.layer_weight_bytes[i] if i < len(ctx.layer_weight_bytes) else avg_layer_bytes
            for i in range(n_layers)
        ]

        budgets = [effective_memory_budget(n) for n in ordered]
        tail_spare_est = budgets[-1] - (per_layer_bytes[-1] + int(avg_kv))
        lm_head_on_tail = resolve_tail_lm_head(head, ordered[-1], ctx, tail_spare_est, allow_auto=True)

        lm_reserve = ctx.lm_head_bytes if ctx.lm_head_bytes > 0 else 0
        if lm_head_on_tail:
            budgets[-1] = max(0, budgets[-1] - lm_reserve)
        else:
            budgets[0] = max(0, budgets[0] - lm_reserve)

        counts = [1] * k
        used_bytes = [float(avg_layer_bytes) + avg_kv for _ in range(k)]
        stage_ms = [estimate_layer_compute_ms(ordered[i], avg_layer_bytes, avg_kv) for i in range(k)]

        remaining = n_layers - k
        for step in range(remaining):
            layer_sz = per_layer_bytes[min(step + k, n_layers - 1)]
            layer_mem = float(layer_sz) + avg_kv

            best_idx = -1
            best_cost = float("inf")
            for i in range(k):
                if budgets[i] > 0 and (used_bytes[i] + layer_mem) <= budgets[i]:
                    delta_ms = estimate_layer_compute_ms(ordered[i], layer_sz, avg_kv)
                    cost = delta_ms * 1000.0 + stage_ms[i] * 0.01
                    if cost < best_cost:
                        best_cost = cost
                        best_idx = i

            if best_idx < 0:
                best_idx = min(
                    range(k),
                    key=lambda i: (
                        estimate_layer_compute_ms(ordered[i], layer_sz, avg_kv),
                        used_bytes[i] / max(1.0, float(budgets[i])),
                    ),
                )

            counts[best_idx] += 1
            used_bytes[best_idx] += layer_mem
            stage_ms[best_idx] += estimate_layer_compute_ms(ordered[best_idx], layer_sz, avg_kv)

        return build_ring_stages(ordered, counts, bws, head.node_id, lm_head_on_tail=lm_head_on_tail)
