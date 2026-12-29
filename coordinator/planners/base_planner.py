from __future__ import annotations

from typing import List

from .models import LayerPlannerStrategy, NodeCandidate, PlannedStage, PlanningContext
from .scoring import (
    GPU_HEADROOM_BYTES,
    avg_kv_bytes_per_layer,
    build_ring_stages,
    clamp_contribution_pct,
    compute_base_budget_and_score,
    is_discrete_gpu,
    validate_and_split_head_workers,
)


class BaseLayerPlanner(LayerPlannerStrategy):
    """
    Baseline memory-weighted largest-remainder layer planner with overflow rebalancing.
    Preserves the exact original algorithm from `main` / `feat/peer-delegated-health`.
    """

    name = "base"
    description = "Original memory-weighted largest-remainder split with overflow rebalancing"

    def plan(self, ctx: PlanningContext) -> List[PlannedStage]:
        head, workers = validate_and_split_head_workers(ctx)
        n_layers = ctx.n_layers

        max_gpu_score = 0.0
        for c in ctx.candidates:
            if is_discrete_gpu(c):
                pct = clamp_contribution_pct(c.contribution_pct)
                usable = int(c.free_vram_bytes * pct)
                s = float(max(0, usable - GPU_HEADROOM_BYTES))
                max_gpu_score = max(max_gpu_score, s)

        scored_workers: List[tuple[NodeCandidate, int, float]] = []
        for w in workers:
            b, s = compute_base_budget_and_score(w, max_gpu_score)
            scored_workers.append((w, b, s))

        scored_workers.sort(
            key=lambda item: (
                2 if is_discrete_gpu(item[0]) else (1 if item[0].is_gpu else 0),
                item[2],
            ),
            reverse=True,
        )

        head_budget, head_score = compute_base_budget_and_score(head, max_gpu_score)

        max_workers = max(0, n_layers - 1)
        selected: List[tuple[NodeCandidate, int, float]] = [(head, head_budget, head_score)]
        if not (ctx.prefer_single_node_if_fits and len(scored_workers) == 0):
            selected.extend(scored_workers[:max_workers])

        k = len(selected)
        if k == 1:
            return build_ring_stages([head], [n_layers], [head_score], head.node_id, lm_head_on_tail=False)

        scores = [max(1.0, item[2]) for item in selected]
        total_score = sum(scores)
        counts = [1] * k
        remaining = n_layers - k

        if remaining > 0:
            raw_extra = [remaining * (s / total_score) for s in scores]
            floors = [int(x) for x in raw_extra]
            for i in range(k):
                counts[i] += floors[i]
            leftover = remaining - sum(floors)
            order = sorted(range(k), key=lambda i: raw_extra[i] - floors[i], reverse=True)
            for i in order[:leftover]:
                counts[i] += 1

        avg_kv = avg_kv_bytes_per_layer(ctx)

        def stage_est_bytes(start: int, end: int) -> float:
            w_sum = sum(ctx.layer_weight_bytes[l] for l in range(start, end)) if ctx.layer_weight_bytes else 0
            return float(w_sum) + (end - start) * avg_kv

        for _ in range(n_layers):
            cursor = 0
            moved = False
            for i in range(k):
                st, en = cursor, cursor + counts[i]
                cursor = en
                budget = selected[i][1]
                if counts[i] > 1 and budget > 0 and stage_est_bytes(st, en) > budget:
                    donor = -1
                    best_slack = -1.0
                    c2 = 0
                    for j in range(k):
                        st2, en2 = c2, c2 + counts[j]
                        c2 = en2
                        if j == i:
                            continue
                        slack = float(selected[j][1]) - stage_est_bytes(st2, en2)
                        if slack > best_slack and slack > 0:
                            best_slack = slack
                            donor = j
                    if donor >= 0:
                        counts[i] -= 1
                        counts[donor] += 1
                        moved = True
                        break
            if not moved:
                break

        lm_head_on_tail = (ctx.tail_lm_head_mode or "auto").strip().lower() == "on"
        return build_ring_stages(
            [item[0] for item in selected],
            counts,
            [item[2] for item in selected],
            head.node_id,
            lm_head_on_tail=lm_head_on_tail,
        )
