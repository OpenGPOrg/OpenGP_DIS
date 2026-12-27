from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


_GPU_HEADROOM_BYTES = 512 * 1024 * 1024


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


def _is_discrete_gpu(n: NodeCandidate) -> bool:
    return n.is_gpu and not n.is_igpu


def _compute_budget_and_score(n: NodeCandidate, max_gpu_score: float) -> tuple[int, float]:
    pct = max(0.10, min(0.95, float(n.contribution_pct or 0.85)))
    if _is_discrete_gpu(n):
        usable = int(n.free_vram_bytes * pct)
        budget = max(0, usable - _GPU_HEADROOM_BYTES)
        # Prefer discrete GPU strongly; fallback to free VRAM if < 512 MiB headroom
        eff = max(budget, usable // 2)
        return eff, float(eff)
    if n.is_gpu and n.is_igpu:
        usable = min(int(n.free_vram_bytes * pct), n.free_ram_bytes // 2)
        budget = max(0, usable - (_GPU_HEADROOM_BYTES // 2))
        return budget, float(budget) * 0.60

    # CPU-only node
    ram_budget = int(n.free_ram_bytes * 0.65)
    raw_score = float(min(ram_budget, n.cpu_threads * 128 * 1024 * 1024))
    if max_gpu_score > 0.0:
        # Throttle CPU share when mixed with GPUs so slow CPU stages don't bottleneck fast GPUs
        raw_score = min(raw_score, max_gpu_score * 0.20)
    return ram_budget, max(1.0, raw_score)


def plan_pipeline_stages(
    candidates: List[NodeCandidate],
    head_node_id: str,
    n_layers: int,
    layer_weight_bytes: List[int],
    kv_bytes_per_tok_attn: int,
    requested_ctx_size: int,
    prefer_single_node_if_fits: bool = False,
    worker_placement: str = "best_first",
) -> List[PlannedStage]:
    if n_layers <= 0:
        raise ValueError("Model must have at least 1 layer")
    if not candidates:
        raise ValueError("No eligible nodes available for model")
    if worker_placement not in ("best_first", "gpu_last", "registration"):
        raise ValueError(
            f"Unsupported worker_placement '{worker_placement}' "
            "(expected 'best_first', 'gpu_last', or 'registration')"
        )

    head_candidates = [c for c in candidates if c.node_id == head_node_id]
    if not head_candidates:
        raise ValueError(f"Head node '{head_node_id}' is not registered or lacks model")
    head = head_candidates[0]

    workers = [c for c in candidates if c.node_id != head_node_id]

    max_gpu_score = 0.0
    for c in candidates:
        if _is_discrete_gpu(c):
            pct = max(0.10, min(0.95, float(c.contribution_pct or 0.85)))
            usable = int(c.free_vram_bytes * pct)
            s = float(max(0, usable - _GPU_HEADROOM_BYTES))
            max_gpu_score = max(max_gpu_score, s)

    scored_workers: List[tuple[NodeCandidate, int, float]] = []
    for w in workers:
        b, s = _compute_budget_and_score(w, max_gpu_score)
        scored_workers.append((w, b, s))

    # Worker ordering: default best_first (discrete GPU -> iGPU -> CPU, then higher score),
    # gpu_last (inverse for placing CPU attackers upstream of GPU victims), or registration order.
    if worker_placement != "registration":
        scored_workers.sort(
            key=lambda item: (
                2 if _is_discrete_gpu(item[0]) else (1 if item[0].is_gpu else 0),
                item[2],
            ),
            reverse=(worker_placement == "best_first"),
        )

    head_budget, head_score = _compute_budget_and_score(head, max_gpu_score)

    # Crop excess nodes if more nodes than layers (head always keeps Stage 0)
    max_workers = max(0, n_layers - 1)
    selected: List[tuple[NodeCandidate, int, float]] = [(head, head_budget, head_score)]
    if not (prefer_single_node_if_fits and len(scored_workers) == 0):
        selected.extend(scored_workers[:max_workers])

    k = len(selected)
    if k == 1:
        # Single-node fallback if no workers exist
        return [
            PlannedStage(
                node_id=head.node_id,
                endpoint=head.endpoint,
                layer_start=0,
                layer_end=n_layers,
                is_head=True,
                is_tail=True,
                apply_final_norm=True,
                prev_node_id=head.node_id,
                next_node_id=head.node_id,
                head_node_id=head.node_id,
                score=head_score,
            )
        ]

    # Distribute n_layers proportionally across selected nodes (minimum 1 layer per stage)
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

    # Overflow guard: if any GPU node exceeds its VRAM budget while others have headroom, rebalance
    n_attn = max(1, len(layer_weight_bytes))
    avg_kv_per_layer = (kv_bytes_per_tok_attn * requested_ctx_size) / float(n_attn)

    def stage_est_bytes(idx: int, start: int, end: int) -> float:
        w_sum = sum(layer_weight_bytes[l] for l in range(start, end)) if layer_weight_bytes else 0
        return float(w_sum) + (end - start) * avg_kv_per_layer

    for _ in range(n_layers):
        cursor = 0
        moved = False
        for i in range(k):
            st, en = cursor, cursor + counts[i]
            cursor = en
            budget = selected[i][1]
            if counts[i] > 1 and budget > 0 and stage_est_bytes(i, st, en) > budget:
                # Find another stage with spare budget (prefer GPU then highest score)
                donor = -1
                best_slack = -1.0
                c2 = 0
                for j in range(k):
                    st2, en2 = c2, c2 + counts[j]
                    c2 = en2
                    if j == i:
                        continue
                    slack = float(selected[j][1]) - stage_est_bytes(j, st2, en2)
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

    stages: List[PlannedStage] = []
    cursor = 0
    for i, (node, _budget, sc) in enumerate(selected):
        st = cursor
        en = cursor + counts[i]
        cursor = en
        prev_id = selected[(i - 1) % k][0].node_id
        next_id = selected[(i + 1) % k][0].node_id
        is_tail = (i == k - 1)
        stages.append(
            PlannedStage(
                node_id=node.node_id,
                endpoint=node.endpoint,
                layer_start=st,
                layer_end=en,
                is_head=(i == 0),
                is_tail=is_tail,
                apply_final_norm=is_tail,
                prev_node_id=prev_id,
                next_node_id=next_id,
                head_node_id=head.node_id,
                score=sc,
            )
        )
    return stages
