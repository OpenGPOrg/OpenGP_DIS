from __future__ import annotations

import itertools
from typing import List, Tuple

from .models import LayerPlannerStrategy, NodeCandidate, PlannedStage, PlanningContext
from .scoring import (
    avg_kv_bytes_per_layer,
    build_ring_stages,
    effective_memory_budget,
    estimate_bandwidth_gbps,
    estimate_layer_compute_ms,
    estimate_lm_head_ms,
    estimate_return_wire_ms,
    is_discrete_gpu,
    validate_and_split_head_workers,
)


class OptimalLayerPlanner(LayerPlannerStrategy):
    """
    Exact Dynamic Programming (DP) min-latency layer planner.

    Minimizes end-to-end per-token decode latency:
        sum_i T_compute(stage_i, [a_i, b_i)) + T_lm_head(owner) + T_return_net(owner)
    over contiguous partitions [0..L) across k stages, jointly optimizing:
    - Per-layer weight + KV cache feasibility per stage
    - `lm_head` placement (Head vs Tail when tail_lm_head_mode == "auto")
    - Worker ordering (exact permutation search for <= 4 workers)
    """

    name = "optimal"
    description = "Exact DP min-latency solver over layer partitions and lm_head placement"

    def _solve_dp_for_order(
        self,
        ordered: List[NodeCandidate],
        per_layer_bytes: List[int],
        prefix_bytes: List[int],
        avg_kv: float,
        ctx: PlanningContext,
        lm_head_on_tail: bool,
    ) -> Tuple[float, List[int]]:
        k = len(ordered)
        n_layers = len(per_layer_bytes)

        budgets = [effective_memory_budget(n) for n in ordered]
        lm_reserve = ctx.lm_head_bytes if ctx.lm_head_bytes > 0 else 0
        if k > 1 and lm_head_on_tail:
            budgets[-1] = max(0, budgets[-1] - lm_reserve)
        else:
            budgets[0] = max(0, budgets[0] - lm_reserve)

        cum_ms: List[List[float]] = []
        for node in ordered:
            arr = [0.0] * (n_layers + 1)
            for l in range(n_layers):
                arr[l + 1] = arr[l] + estimate_layer_compute_ms(node, per_layer_bytes[l], avg_kv)
            cum_ms.append(arr)

        def stage_cost(stage_idx: int, start: int, end: int) -> float:
            comp_ms = cum_ms[stage_idx][end] - cum_ms[stage_idx][start]
            mem_bytes = float(prefix_bytes[end] - prefix_bytes[start]) + float(end - start) * avg_kv
            budget = float(budgets[stage_idx])
            if budget > 0.0 and mem_bytes > budget:
                overflow_gb = (mem_bytes - budget) / float(1024 ** 3)
                comp_ms += 500.0 + overflow_gb * 400.0
            return comp_ms

        INF = float("inf")
        dp = [[INF] * (n_layers + 1) for _ in range(k)]
        parent = [[-1] * (n_layers + 1) for _ in range(k)]

        max_l0 = n_layers - (k - 1)
        for l in range(1, max_l0 + 1):
            dp[0][l] = stage_cost(0, 0, l)
            parent[0][l] = 0

        for i in range(1, k):
            min_end = i + 1
            max_end = n_layers - (k - 1 - i)
            for end in range(min_end, max_end + 1):
                best_val = INF
                best_split = -1
                for start in range(i, end):
                    prev = dp[i - 1][start]
                    if prev >= INF:
                        continue
                    val = prev + stage_cost(i, start, end)
                    if val < best_val:
                        best_val = val
                        best_split = start
                dp[i][end] = best_val
                parent[i][end] = best_split

        counts = [0] * k
        cur = n_layers
        for i in range(k - 1, -1, -1):
            st = parent[i][cur]
            counts[i] = cur - st
            cur = st

        lm_owner = ordered[-1] if (k > 1 and lm_head_on_tail) else ordered[0]
        lm_ms = estimate_lm_head_ms(lm_owner, ctx.lm_head_bytes, ctx.d_model)
        net_ms = estimate_return_wire_ms(ctx.d_model, lm_head_on_tail, ctx.estimated_wan_rtt_ms) if k > 1 else 0.0
        total_ms = dp[k - 1][n_layers] + lm_ms + net_ms
        return total_ms, counts

    def plan(self, ctx: PlanningContext) -> List[PlannedStage]:
        head, workers = validate_and_split_head_workers(ctx)
        n_layers = ctx.n_layers

        ranked_workers = sorted(
            workers,
            key=lambda w: (
                estimate_bandwidth_gbps(w),
                2 if is_discrete_gpu(w) else (1 if w.is_gpu else 0),
                effective_memory_budget(w),
            ),
            reverse=True,
        )

        max_workers = max(0, n_layers - 1)
        chosen_workers = ranked_workers[:max_workers]

        if not chosen_workers:
            bw = estimate_bandwidth_gbps(head)
            return build_ring_stages([head], [n_layers], [bw], head.node_id, lm_head_on_tail=False)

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
        prefix_bytes = [0] * (n_layers + 1)
        for i in range(n_layers):
            prefix_bytes[i + 1] = prefix_bytes[i] + per_layer_bytes[i]

        mode = (ctx.tail_lm_head_mode or "auto").strip().lower()
        if mode == "on":
            lm_choices = [True]
        elif mode == "off":
            lm_choices = [False]
        else:
            lm_choices = [False, True]

        if len(chosen_workers) <= 4:
            worker_orders = list(itertools.permutations(chosen_workers))
        else:
            fastest = chosen_workers[0]
            worker_orders = [tuple(chosen_workers[1:] + [fastest])]

        best_total = float("inf")
        best_order: List[NodeCandidate] = [head] + chosen_workers
        best_counts: List[int] = [1] * len(best_order)
        best_lm_tail = False

        for w_perm in worker_orders:
            ordered = [head] + list(w_perm)
            for lm_tail in lm_choices:
                cost, counts = self._solve_dp_for_order(
                    ordered=ordered,
                    per_layer_bytes=per_layer_bytes,
                    prefix_bytes=prefix_bytes,
                    avg_kv=avg_kv,
                    ctx=ctx,
                    lm_head_on_tail=lm_tail,
                )
                if cost < best_total:
                    best_total = cost
                    best_order = ordered
                    best_counts = counts
                    best_lm_tail = lm_tail

        bws = [estimate_bandwidth_gbps(n) for n in best_order]
        return build_ring_stages(best_order, best_counts, bws, head.node_id, lm_head_on_tail=best_lm_tail)
