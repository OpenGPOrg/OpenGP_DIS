from __future__ import annotations

import os
import sys
import unittest

COORD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if COORD_DIR not in sys.path:
    sys.path.insert(0, COORD_DIR)

from layer_planner import NodeCandidate, list_planners, plan_pipeline_stages


def make_laptop_cpu(node_id: str = "head-laptop") -> NodeCandidate:
    return NodeCandidate(
        node_id=node_id,
        endpoint="192.168.240.29:9001",
        backend_kind="CPU",
        device_name="CPU (2 threads)",
        is_gpu=False,
        is_igpu=False,
        free_vram_bytes=0,
        total_vram_bytes=0,
        free_ram_bytes=5671 * 1024 * 1024,
        total_ram_bytes=8192 * 1024 * 1024,
        cpu_threads=2,
        contribution_pct=0.85,
        is_head=True,
    )


def make_rtx_4070_ti(node_id: str = "gpu-server") -> NodeCandidate:
    return NodeCandidate(
        node_id=node_id,
        endpoint="10.8.100.23:9002",
        backend_kind="CUDA",
        device_name="CUDA (NVIDIA GeForce RTX 4070 Ti SUPER)",
        is_gpu=True,
        is_igpu=False,
        free_vram_bytes=15691 * 1024 * 1024,
        total_vram_bytes=16384 * 1024 * 1024,
        free_ram_bytes=32768 * 1024 * 1024,
        total_ram_bytes=65536 * 1024 * 1024,
        cpu_threads=16,
        contribution_pct=0.85,
        is_head=False,
    )


def make_small_gpu(node_id: str = "gpu-mid", free_vram_mb: int = 6000, total_vram_mb: int = 8192) -> NodeCandidate:
    return NodeCandidate(
        node_id=node_id,
        endpoint="10.8.100.24:9003",
        backend_kind="CUDA",
        device_name="CUDA (RTX 4060)",
        is_gpu=True,
        is_igpu=False,
        free_vram_bytes=free_vram_mb * 1024 * 1024,
        total_vram_bytes=total_vram_mb * 1024 * 1024,
        free_ram_bytes=16384 * 1024 * 1024,
        total_ram_bytes=32768 * 1024 * 1024,
        cpu_threads=8,
        contribution_pct=0.85,
        is_head=False,
    )


class TestLayerPlanners(unittest.TestCase):
    def setUp(self) -> None:
        self.n_layers = 32
        self.layer_weights = [160 * 1024 * 1024] * self.n_layers
        self.kv_per_tok = 256 * 1024
        self.ctx_size = 4096
        self.lm_head_bytes = 350 * 1024 * 1024
        self.d_model = 4096

    def _assert_valid_ring(self, stages, expected_layers: int) -> None:
        self.assertGreaterEqual(len(stages), 1)
        self.assertEqual(stages[0].layer_start, 0)
        self.assertTrue(stages[0].is_head)
        self.assertTrue(stages[-1].is_tail)
        self.assertTrue(stages[-1].apply_final_norm)
        self.assertEqual(stages[-1].layer_end, expected_layers)
        for i in range(len(stages)):
            self.assertGreater(stages[i].layer_end, stages[i].layer_start)
            if i > 0:
                self.assertEqual(stages[i].layer_start, stages[i - 1].layer_end)
                self.assertFalse(stages[i].is_head)
            if i < len(stages) - 1:
                self.assertFalse(stages[i].is_tail)
                self.assertFalse(stages[i].apply_final_norm)
            self.assertEqual(stages[i].next_node_id, stages[(i + 1) % len(stages)].node_id)
            self.assertEqual(stages[i].prev_node_id, stages[(i - 1) % len(stages)].node_id)

    def test_registry_lists_all_strategies(self) -> None:
        self.assertEqual(set(list_planners()), {"base", "greedy", "optimal"})

    def test_base_matches_legacy_laptop_gpu_split(self) -> None:
        head = make_laptop_cpu()
        gpu = make_rtx_4070_ti()
        stages = plan_pipeline_stages(
            candidates=[head, gpu],
            head_node_id=head.node_id,
            n_layers=self.n_layers,
            layer_weight_bytes=self.layer_weights,
            kv_bytes_per_tok_attn=self.kv_per_tok,
            requested_ctx_size=self.ctx_size,
            strategy="base",
            lm_head_bytes=self.lm_head_bytes,
            d_model=self.d_model,
        )
        self._assert_valid_ring(stages, self.n_layers)
        self.assertEqual(stages[0].layer_end, 2)
        self.assertFalse(stages[0].lm_head_on_tail)

    def test_greedy_and_optimal_minimize_cpu_head_and_offload_lm_head(self) -> None:
        head = make_laptop_cpu()
        gpu = make_rtx_4070_ti()
        for strat in ("greedy", "optimal"):
            with self.subTest(strategy=strat):
                stages = plan_pipeline_stages(
                    candidates=[head, gpu],
                    head_node_id=head.node_id,
                    n_layers=self.n_layers,
                    layer_weight_bytes=self.layer_weights,
                    kv_bytes_per_tok_attn=self.kv_per_tok,
                    requested_ctx_size=self.ctx_size,
                    strategy=strat,
                    lm_head_bytes=self.lm_head_bytes,
                    d_model=self.d_model,
                )
                self._assert_valid_ring(stages, self.n_layers)
                self.assertEqual(stages[0].layer_end, 1)
                self.assertEqual(stages[1].layer_end - stages[1].layer_start, self.n_layers - 1)
                self.assertTrue(stages[0].lm_head_on_tail)
                self.assertTrue(stages[1].lm_head_on_tail)

    def test_tail_lm_head_override_off_and_on(self) -> None:
        head = make_laptop_cpu()
        gpu = make_rtx_4070_ti()
        stages_off = plan_pipeline_stages(
            candidates=[head, gpu],
            head_node_id=head.node_id,
            n_layers=self.n_layers,
            layer_weight_bytes=self.layer_weights,
            kv_bytes_per_tok_attn=self.kv_per_tok,
            requested_ctx_size=self.ctx_size,
            strategy="optimal",
            lm_head_bytes=self.lm_head_bytes,
            d_model=self.d_model,
            tail_lm_head_mode="off",
        )
        self.assertFalse(stages_off[0].lm_head_on_tail)

        stages_base_on = plan_pipeline_stages(
            candidates=[head, gpu],
            head_node_id=head.node_id,
            n_layers=self.n_layers,
            layer_weight_bytes=self.layer_weights,
            kv_bytes_per_tok_attn=self.kv_per_tok,
            requested_ctx_size=self.ctx_size,
            strategy="base",
            lm_head_bytes=self.lm_head_bytes,
            d_model=self.d_model,
            tail_lm_head_mode="on",
        )
        self.assertTrue(stages_base_on[0].lm_head_on_tail)

    def test_three_node_strongest_gpu_at_tail(self) -> None:
        head = make_laptop_cpu()
        mid_gpu = make_small_gpu("gpu-4060", free_vram_mb=5500, total_vram_mb=8192)
        fast_gpu = make_rtx_4070_ti("gpu-4070ti")
        for strat in ("greedy", "optimal"):
            with self.subTest(strategy=strat):
                stages = plan_pipeline_stages(
                    candidates=[head, mid_gpu, fast_gpu],
                    head_node_id=head.node_id,
                    n_layers=self.n_layers,
                    layer_weight_bytes=self.layer_weights,
                    kv_bytes_per_tok_attn=self.kv_per_tok,
                    requested_ctx_size=self.ctx_size,
                    strategy=strat,
                    lm_head_bytes=self.lm_head_bytes,
                    d_model=self.d_model,
                )
                self._assert_valid_ring(stages, self.n_layers)
                self.assertEqual(stages[0].node_id, head.node_id)
                self.assertEqual(stages[-1].node_id, fast_gpu.node_id)
                self.assertTrue(stages[-1].lm_head_on_tail)

    def test_single_node_fallback_all_strategies(self) -> None:
        head = make_laptop_cpu()
        for strat in list_planners():
            with self.subTest(strategy=strat):
                stages = plan_pipeline_stages(
                    candidates=[head],
                    head_node_id=head.node_id,
                    n_layers=self.n_layers,
                    layer_weight_bytes=self.layer_weights,
                    kv_bytes_per_tok_attn=self.kv_per_tok,
                    requested_ctx_size=self.ctx_size,
                    strategy=strat,
                )
                self._assert_valid_ring(stages, self.n_layers)
                self.assertEqual(len(stages), 1)
                self.assertFalse(stages[0].lm_head_on_tail)

    def test_coordinator_replacement_accounts_for_tail_lm_head(self) -> None:
        from coordinator import ConnectedNode, CoordinatorServer

        coord = CoordinatorServer(planner_strategy="optimal", tail_lm_head_mode="on")
        head = make_laptop_cpu("head-1")
        tail_dead = make_rtx_4070_ti("tail-dead")
        stages = plan_pipeline_stages(
            candidates=[head, tail_dead],
            head_node_id=head.node_id,
            n_layers=self.n_layers,
            layer_weight_bytes=self.layer_weights,
            kv_bytes_per_tok_attn=self.kv_per_tok,
            requested_ctx_size=self.ctx_size,
            strategy="optimal",
            lm_head_bytes=self.lm_head_bytes,
            d_model=self.d_model,
            tail_lm_head_mode="on",
        )
        sid = "sess-test-recovery"
        coord._sessions[sid] = stages
        coord._session_meta[sid] = {
            "model_id": "test.gguf",
            "effective_ctx": self.ctx_size,
            "n_layers": self.n_layers,
            "layer_weight_bytes": self.layer_weights,
            "kv_per_tok": self.kv_per_tok,
            "lm_head_bytes": self.lm_head_bytes,
            "lm_head_on_tail": True,
        }
        # Standby A: fits layers+KV alone, too small once lm_head_bytes is included
        # Standby B: comfortably fits layers+KV+lm_head
        slice_need = sum(self.layer_weights[1:]) + int((self.kv_per_tok * self.ctx_size * 31) / 32)
        standby_small = ConnectedNode(
            node_id="standby-small",
            ws=None,
            endpoint="127.0.0.1:9101",
            hardware={
                "backend_kind": "CUDA",
                "free_vram_bytes": int((slice_need + 50 * 1024 * 1024) / 0.85),
                "free_ram_bytes": 0,
            },
            available_models=["test.gguf"],
            contribution_pct=0.85,
            state="IDLE",
        )
        standby_big = ConnectedNode(
            node_id="standby-big",
            ws=None,
            endpoint="127.0.0.1:9102",
            hardware={
                "backend_kind": "CUDA",
                "free_vram_bytes": int((slice_need + self.lm_head_bytes + 512 * 1024 * 1024) / 0.85),
                "free_ram_bytes": 0,
            },
            available_models=["test.gguf"],
            contribution_pct=0.85,
            state="IDLE",
        )
        coord._nodes["standby-small"] = standby_small
        coord._nodes["standby-big"] = standby_big

        chosen = coord._select_replacement_node(sid, stages[-1])
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.node_id, "standby-big")

    def test_empirical_benchmark_overrides_static_vram_tiers(self) -> None:
        # Compare a 16 GB older/slower GPU (measured 180 GB/s) against a 12 GB faster GPU
        # (measured 520 GB/s). Without benchmarks, static VRAM tiers would prefer the 16 GB GPU.
        head = make_laptop_cpu("head-cpu")
        head.measured_bw_gbps = 14.5
        head.measured_prefill_gflops = 32.0

        slow_big_gpu = make_rtx_4070_ti("gpu-16g-slow")
        slow_big_gpu.measured_bw_gbps = 180.0
        slow_big_gpu.measured_prefill_gflops = 4000.0

        fast_12g_gpu = make_small_gpu("gpu-12g-fast", free_vram_mb=11000, total_vram_mb=12288)
        fast_12g_gpu.measured_bw_gbps = 520.0
        fast_12g_gpu.measured_prefill_gflops = 18000.0

        for strat in ("greedy", "optimal"):
            with self.subTest(strategy=strat):
                stages = plan_pipeline_stages(
                    candidates=[head, slow_big_gpu, fast_12g_gpu],
                    head_node_id=head.node_id,
                    n_layers=self.n_layers,
                    layer_weight_bytes=self.layer_weights,
                    kv_bytes_per_tok_attn=self.kv_per_tok,
                    requested_ctx_size=self.ctx_size,
                    strategy=strat,
                    lm_head_bytes=self.lm_head_bytes,
                    d_model=self.d_model,
                )
                self._assert_valid_ring(stages, self.n_layers)
                # Faster measured GPU must be placed at Tail (owning lm_head) and get more layers
                self.assertEqual(stages[-1].node_id, fast_12g_gpu.node_id)
                self.assertTrue(stages[-1].lm_head_on_tail)
                by_id = {s.node_id: s.layer_end - s.layer_start for s in stages}
                self.assertGreater(by_id[fast_12g_gpu.node_id], by_id[slow_big_gpu.node_id])
                self.assertEqual(by_id[head.node_id], 1)

        # Base planner must stay strictly untouched (ignores measured_bw_gbps)
        base_stages = plan_pipeline_stages(
            candidates=[head, slow_big_gpu],
            head_node_id=head.node_id,
            n_layers=self.n_layers,
            layer_weight_bytes=self.layer_weights,
            kv_bytes_per_tok_attn=self.kv_per_tok,
            requested_ctx_size=self.ctx_size,
            strategy="base",
            lm_head_bytes=self.lm_head_bytes,
            d_model=self.d_model,
        )
        self.assertEqual(base_stages[0].layer_end, 2)
        self.assertFalse(base_stages[0].lm_head_on_tail)

    def test_connected_node_maps_benchmark_fields(self) -> None:
        from coordinator import ConnectedNode

        cn = ConnectedNode(
            node_id="node-01",
            ws=None,
            endpoint="127.0.0.1:9001",
            hardware={
                "backend_kind": "CUDA",
                "device_name": "RTX 4070 Ti SUPER",
                "is_gpu": True,
                "is_igpu": False,
                "free_vram_bytes": 15 * 1024 ** 3,
                "total_vram_bytes": 16 * 1024 ** 3,
                "free_ram_bytes": 32 * 1024 ** 3,
                "total_ram_bytes": 64 * 1024 ** 3,
                "cpu_threads": 16,
                "measured_bw_gbps": 584.2,
                "measured_prefill_gflops": 21500.0,
            },
            available_models=["test.gguf"],
            contribution_pct=0.85,
        )
        cand = cn.to_candidate("node-02")
        self.assertAlmostEqual(cand.measured_bw_gbps, 584.2)
        self.assertAlmostEqual(cand.measured_prefill_gflops, 21500.0)


if __name__ == "__main__":
    unittest.main()
