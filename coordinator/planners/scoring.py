from __future__ import annotations

from typing import List, Sequence, Tuple

from .models import NodeCandidate, PlannedStage, PlanningContext

GPU_HEADROOM_BYTES = 512 * 1024 * 1024


def is_discrete_gpu(node: NodeCandidate) -> bool:
    return node.is_gpu and not node.is_igpu


def clamp_contribution_pct(pct: float) -> float:
    return max(0.10, min(0.95, float(pct or 0.85)))


def compute_base_budget_and_score(node: NodeCandidate, max_gpu_score: float) -> Tuple[int, float]:
    """Exact original memory-budget and score heuristic used by the 'base' planner."""
    pct = clamp_contribution_pct(node.contribution_pct)
    if is_discrete_gpu(node):
        usable = int(node.free_vram_bytes * pct)
        budget = max(0, usable - GPU_HEADROOM_BYTES)
        eff = max(budget, usable // 2)
        return eff, float(eff)
    if node.is_gpu and node.is_igpu:
        usable = min(int(node.free_vram_bytes * pct), node.free_ram_bytes // 2)
        budget = max(0, usable - (GPU_HEADROOM_BYTES // 2))
        return budget, float(budget) * 0.60

    ram_budget = int(node.free_ram_bytes * 0.65)
    raw_score = float(min(ram_budget, node.cpu_threads * 128 * 1024 * 1024))
    if max_gpu_score > 0.0:
        raw_score = min(raw_score, max_gpu_score * 0.20)
    return ram_budget, max(1.0, raw_score)


def effective_memory_budget(node: NodeCandidate) -> int:
    """Usable byte budget for model weights + KV cache on a node."""
    pct = clamp_contribution_pct(node.contribution_pct)
    if is_discrete_gpu(node):
        usable = int(node.free_vram_bytes * pct)
        return max(usable - GPU_HEADROOM_BYTES, usable // 2)
    if node.is_gpu and node.is_igpu:
        usable = min(int(node.free_vram_bytes * pct), node.free_ram_bytes // 2)
        return max(0, usable - (GPU_HEADROOM_BYTES // 2))
    return int(node.free_ram_bytes * 0.65)


def estimate_bandwidth_gbps(node: NodeCandidate) -> float:
    """
    Estimate effective memory bandwidth (GB/s) for decode-time GEMV latency modeling.
    Uses empirical startup Q4_K micro-benchmark measurement when reported by the node,
    falling back to hardware-tier heuristics for older/unbenchmarked nodes.
    """
    if float(node.measured_bw_gbps or 0.0) > 0.0:
        return max(0.5, float(node.measured_bw_gbps))

    if is_discrete_gpu(node):
        vram_gb = max(1.0, node.total_vram_bytes / float(1024 ** 3))
        if node.backend_kind.upper() == "CUDA":
            if vram_gb >= 20.0:
                return 800.0
            if vram_gb >= 14.0:
                return 550.0
            if vram_gb >= 10.0:
                return 380.0
            return 240.0
        if node.backend_kind.upper() == "METAL":
            return 260.0 if vram_gb >= 16.0 else 150.0
        return 220.0

    if node.is_gpu and node.is_igpu:
        return 45.0

    threads = max(1, int(node.cpu_threads))
    return min(45.0, 8.0 + 3.5 * threads)


def estimate_layer_compute_ms(node: NodeCandidate, layer_bytes: int, avg_kv_bytes: float) -> float:
    """Estimate decode time (ms) to execute one layer on `node`."""
    bw_bytes_per_ms = estimate_bandwidth_gbps(node) * 1e6
    working_bytes = float(max(1, layer_bytes)) + 0.25 * max(0.0, avg_kv_bytes)
    base_ms = working_bytes / bw_bytes_per_ms
    overhead_ms = 0.15 if is_discrete_gpu(node) else (0.6 if node.is_gpu else 1.5)
    return base_ms + overhead_ms


def estimate_lm_head_ms(node: NodeCandidate, lm_head_bytes: int, d_model: int) -> float:
    """Estimate decode time (ms) for the output lm_head projection + sampling on `node`."""
    eff_bytes = lm_head_bytes if lm_head_bytes > 0 else max(128 * 1024 * 1024, max(1, d_model) * 65536)
    bw_bytes_per_ms = estimate_bandwidth_gbps(node) * 1e6
    if float(node.measured_bw_gbps or 0.0) > 0.0:
        # Measured bandwidth already captures Q4_K matvec efficiency; apply only a mild
        # discount for large-vocab output.weight + softmax/top-k sampling overhead.
        eff_factor = 0.90 if is_discrete_gpu(node) else (0.80 if node.is_gpu else 0.75)
    else:
        eff_factor = 0.85 if is_discrete_gpu(node) else (0.55 if node.is_gpu else 0.35)
    return (float(eff_bytes) / (bw_bytes_per_ms * eff_factor)) + (0.4 if is_discrete_gpu(node) else 3.0)


def estimate_return_wire_ms(d_model: int, lm_head_on_tail: bool, rtt_ms: float) -> float:
    """
    Estimate incremental WAN transfer cost for the tail->head return packet.
    - lm_head_on_tail=True  -> 44 B total (4 B token ID), fits in 1 minimal packet.
    - lm_head_on_tail=False -> 8-16 KB hidden state, adds serialization/cwnd pressure.
    """
    if lm_head_on_tail:
        return 0.1
    payload_bytes = max(4096, d_model * 2) if d_model > 0 else 8192
    return (payload_bytes / 6250.0) + min(15.0, 0.10 * max(0.0, rtt_ms))


def avg_kv_bytes_per_layer(ctx: PlanningContext) -> float:
    n_attn = max(1, len(ctx.layer_weight_bytes) if ctx.layer_weight_bytes else ctx.n_layers)
    return (float(ctx.kv_bytes_per_tok_attn) * float(ctx.requested_ctx_size)) / float(n_attn)


def resolve_tail_lm_head(
    head: NodeCandidate,
    tail: NodeCandidate,
    ctx: PlanningContext,
    tail_spare_bytes: int,
    allow_auto: bool = True,
) -> bool:
    """Decide whether lm_head + sampling should run on the Tail node."""
    if head.node_id == tail.node_id:
        return False

    mode = (ctx.tail_lm_head_mode or "auto").strip().lower()
    if mode == "off":
        return False
    if mode == "on":
        return True
    if not allow_auto:
        return False

    lm_bytes = ctx.lm_head_bytes if ctx.lm_head_bytes > 0 else 256 * 1024 * 1024
    head_lm_ms = estimate_lm_head_ms(head, lm_bytes, ctx.d_model)
    tail_lm_ms = estimate_lm_head_ms(tail, lm_bytes, ctx.d_model)
    net_gain_ms = estimate_return_wire_ms(ctx.d_model, False, ctx.estimated_wan_rtt_ms) - estimate_return_wire_ms(
        ctx.d_model, True, ctx.estimated_wan_rtt_ms
    )

    if tail_spare_bytes < lm_bytes and is_discrete_gpu(head):
        return False
    return (tail_lm_ms < head_lm_ms + net_gain_ms) and (tail_lm_ms <= head_lm_ms * 0.90 or is_discrete_gpu(tail))


def validate_and_split_head_workers(ctx: PlanningContext) -> Tuple[NodeCandidate, List[NodeCandidate]]:
    if ctx.n_layers <= 0:
        raise ValueError("Model must have at least 1 layer")
    if not ctx.candidates:
        raise ValueError("No eligible nodes available for model")

    head_matches = [c for c in ctx.candidates if c.node_id == ctx.head_node_id]
    if not head_matches:
        raise ValueError(f"Head node '{ctx.head_node_id}' is not registered or lacks model")
    head = head_matches[0]
    workers = [c for c in ctx.candidates if c.node_id != ctx.head_node_id]
    return head, workers


def build_ring_stages(
    ordered_nodes: Sequence[NodeCandidate],
    counts: Sequence[int],
    scores: Sequence[float],
    head_node_id: str,
    lm_head_on_tail: bool,
) -> List[PlannedStage]:
    k = len(ordered_nodes)
    stages: List[PlannedStage] = []
    cursor = 0
    for i, node in enumerate(ordered_nodes):
        st = cursor
        en = cursor + counts[i]
        cursor = en
        prev_id = ordered_nodes[(i - 1) % k].node_id
        next_id = ordered_nodes[(i + 1) % k].node_id
        is_tail = i == k - 1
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
                head_node_id=head_node_id,
                score=float(scores[i]),
                lm_head_on_tail=(lm_head_on_tail and k > 1),
            )
        )
    return stages
