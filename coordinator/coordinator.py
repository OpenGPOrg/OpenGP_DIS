#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import websockets

from layer_planner import NodeCandidate, PlannedStage, list_planners, plan_pipeline_stages

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [Coordinator] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("opengp.coordinator")


def activation_links(stage: PlannedStage, capabilities: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """Negotiate each forward edge independently, including after a replacement."""
    local = capabilities.get(stage.node_id, {})
    host = local.get("activation_host")
    codec = local.get("activation_codec")

    def compatible(peer_id: str) -> bool:
        peer = capabilities.get(peer_id, {})
        other = peer.get("activation_host")
        return bool(host and other and host != other and codec and codec == peer.get("activation_codec"))

    return {
        "compressed_sender": stage.prev_node_id if not stage.is_head and compatible(stage.prev_node_id) else "",
        "compressed_receiver": stage.next_node_id if not stage.is_tail and compatible(stage.next_node_id) else "",
    }


@dataclass
class ConnectedNode:
    node_id: str
    ws: Any
    endpoint: str
    hardware: Dict[str, Any]
    available_models: List[str]
    contribution_pct: float
    state: str = "IDLE"
    last_seen: float = field(default_factory=time.monotonic)
    session_id: str = ""
    vram_used_bytes: int = 0

    def to_candidate(self, head_node_id: str) -> NodeCandidate:
        hw = self.hardware
        return NodeCandidate(
            node_id=self.node_id,
            endpoint=self.endpoint,
            backend_kind=str(hw.get("backend_kind", "CPU")),
            device_name=str(hw.get("device_name", "CPU")),
            is_gpu=bool(hw.get("is_gpu", False)),
            is_igpu=bool(hw.get("is_igpu", False)),
            free_vram_bytes=int(hw.get("free_vram_bytes", 0)),
            total_vram_bytes=int(hw.get("total_vram_bytes", 0)),
            free_ram_bytes=int(hw.get("free_ram_bytes", 0)),
            total_ram_bytes=int(hw.get("total_ram_bytes", 0)),
            cpu_threads=int(hw.get("cpu_threads", 1)),
            contribution_pct=self.contribution_pct,
            is_head=(self.node_id == head_node_id),
            measured_bw_gbps=float(hw.get("measured_bw_gbps", 0.0) or 0.0),
            measured_prefill_gflops=float(hw.get("measured_prefill_gflops", 0.0) or 0.0),
        )


class CoordinatorServer:
    def __init__(
        self,
        stale_timeout_sec: float = 20.0,
        heartbeat_interval_sec: float = 5.0,
        planner_strategy: str = "base",
        tail_lm_head_mode: str = "auto",
    ) -> None:
        self.stale_timeout_sec = stale_timeout_sec
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.planner_strategy = planner_strategy
        self.tail_lm_head_mode = tail_lm_head_mode
        self._seq = 0
        self._nodes: Dict[str, ConnectedNode] = {}
        self._pending: Dict[str, asyncio.Future] = {}
        self._sessions: Dict[str, List[PlannedStage]] = {}
        self._active_sessions: set = set()
        self._session_timeout_sec: Dict[str, float] = {}
        self._session_meta: Dict[str, Dict[str, Any]] = {}
        self._pending_recovery: Dict[str, PlannedStage] = {}
        self._recovering_sessions: set = set()
        self._faulted_session_nodes: set = set()
        self._session_stats: Dict[str, Dict[str, int]] = {}

    def _next_node_id(self) -> str:
        self._seq += 1
        return f"node-{self._seq:02d}"

    async def _send_json(self, ws: Any, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload)
        sid = payload.get("session_id")
        if sid and sid in self._session_stats:
            st = self._session_stats[sid]
            st["ctrl_tx"] += 1
            st["ws_tx_bytes"] += len(raw)
        await ws.send(raw)

    async def _rpc(self, node: ConnectedNode, req: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
        req_id = str(uuid.uuid4())
        req["request_id"] = req_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[req_id] = fut
        try:
            await self._send_json(node.ws, req)
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(req_id, None)

    def _prune_stale_nodes(self) -> None:
        now = time.monotonic()
        session_nodes = {st.node_id for stages in self._sessions.values() for st in stages}
        stale = [
            nid for nid, n in self._nodes.items()
            if nid not in session_nodes
            and (now - n.last_seen) > self._session_timeout_sec.get(n.session_id, self.stale_timeout_sec)
            and n.session_id not in self._recovering_sessions
        ]
        for nid in stale:
            log.warning("Removing stale node %s (no heartbeat > %.1fs)", nid, self.stale_timeout_sec)
            self._nodes.pop(nid, None)

    async def _handle_peer_fault_report(
        self,
        session_id: str,
        failed_node_id: str,
        reason: str,
        reporter_node_id: str,
        step_id: int,
    ) -> None:
        # Edge Case #1: Verify failed_node via 1-shot WS PING_CHECK before expensive failover.
        failed_node = self._nodes.get(failed_node_id)
        reporter_node = self._nodes.get(reporter_node_id)
        if failed_node and reporter_node:
            try:
                ping_resp = await self._rpc(failed_node, {"type": "PING_CHECK", "session_id": session_id}, timeout=2.0)
                if ping_resp.get("ok", False):
                    log.warning(
                        "[FaultDetection] Asymmetric P2P fault (%s -> %s, reason=%s): %s is ALIVE via WS — attempting RECONNECT_PEER",
                        reporter_node_id, failed_node_id, reason, failed_node_id,
                    )
                    r1 = await self._rpc(
                        reporter_node,
                        {"type": "RECONNECT_PEER", "session_id": session_id, "peer_node_id": failed_node_id},
                        timeout=10.0,
                    )
                    r2 = await self._rpc(
                        failed_node,
                        {"type": "RECONNECT_PEER", "session_id": session_id, "peer_node_id": reporter_node_id},
                        timeout=10.0,
                    )
                    if r1.get("ok", False) and r2.get("ok", False):
                        log.info(
                            "[FaultDetection] RECONNECT_PEER succeeded between %s <-> %s — avoiding failover",
                            reporter_node_id, failed_node_id,
                        )
                        return
            except Exception as exc:
                log.warning("[FaultDetection] PING_CHECK/RECONNECT_PEER failed for %s: %s", failed_node_id, exc)

        await self._broadcast_node_fault(
            session_id=session_id,
            failed_node_id=failed_node_id,
            reason=reason,
            reporter_node_id=reporter_node_id,
            step_id=step_id,
        )

    async def _broadcast_node_fault(
        self,
        session_id: str,
        failed_node_id: str,
        reason: str,
        reporter_node_id: str = "coordinator",
        step_id: int = 0,
    ) -> None:
        stages = self._sessions.get(session_id)
        if not stages or not failed_node_id:
            return
        dedup_key = (session_id, failed_node_id)
        if dedup_key in self._faulted_session_nodes:
            return
        self._faulted_session_nodes.add(dedup_key)

        failed_layer_start = -1
        failed_layer_end = -1
        for st in stages:
            if st.node_id == failed_node_id:
                failed_layer_start = st.layer_start
                failed_layer_end = st.layer_end
                break

        log.warning(
            "[FaultDetection] Session %s: node %s failed (layers=[%d..%d), step=%d, reason=%s, reporter=%s) — notifying all %d peers",
            session_id,
            failed_node_id,
            failed_layer_start,
            failed_layer_end,
            step_id,
            reason,
            reporter_node_id,
            len(stages),
        )

        payload = {
            "type": "NODE_FAULT",
            "session_id": session_id,
            "failed_node_id": failed_node_id,
            "failed_layer_start": failed_layer_start,
            "failed_layer_end": failed_layer_end,
            "step_id": step_id,
            "reason": reason,
            "reporter_node_id": reporter_node_id,
        }
        for st in stages:
            node = self._nodes.get(st.node_id)
            if not node:
                continue
            try:
                await self._send_json(node.ws, payload)
            except Exception:
                pass

        meta = self._session_meta.get(session_id) or {}
        pc_cfg = (meta.get("session_cfg") or {}).get("passive_checkpoint") or {}
        if pc_cfg.get("enabled", False):
            asyncio.create_task(self._recover_session(session_id, failed_node_id))

    def _select_replacement_node(self, session_id: str, failed_stage: PlannedStage) -> Optional[ConnectedNode]:
        meta = self._session_meta.get(session_id)
        if not meta:
            return None
        model_id = str(meta.get("model_id", ""))
        stages = self._sessions.get(session_id, [])
        active_ids = {st.node_id for st in stages}
        layer_weights = meta.get("layer_weight_bytes") or []
        kv_per_tok = int(meta.get("kv_per_tok", 0))
        eff_ctx = int(meta.get("effective_ctx", 512))
        n_layers = max(1, int(meta.get("n_layers", 1)))
        slice_layers = max(0, failed_stage.layer_end - failed_stage.layer_start)
        weight_need = sum(layer_weights[failed_stage.layer_start:failed_stage.layer_end]) if layer_weights else 0
        kv_need = int((kv_per_tok * eff_ctx * slice_layers) / n_layers)
        lm_need = int(meta.get("lm_head_bytes", 0)) if (failed_stage.is_tail and failed_stage.lm_head_on_tail) else 0
        total_need = weight_need + kv_need + lm_need

        candidates: List[ConnectedNode] = []
        for n in self._nodes.values():
            if n.node_id == failed_stage.node_id or n.node_id in active_ids:
                continue
            if n.state != "IDLE" or model_id not in n.available_models:
                continue
            candidates.append(n)
        if not candidates:
            return None

        def _score(n: ConnectedNode):
            hw = n.hardware
            free_vram = int(hw.get("free_vram_bytes", 0) * n.contribution_pct)
            free_ram = int(hw.get("free_ram_bytes", 0) * n.contribution_pct)
            is_gpu = hw.get("backend_kind", "CPU") != "CPU"
            measured_bw = float(hw.get("measured_bw_gbps", 0.0) or 0.0)
            fits = (free_vram + free_ram) >= total_need if total_need > 0 else True
            return (1 if fits else 0, 1 if is_gpu else 0, measured_bw, free_vram, free_ram)

        candidates.sort(key=_score, reverse=True)
        return candidates[0]

    async def _recover_session(self, session_id: str, failed_node_id: str) -> None:
        if session_id in self._recovering_sessions:
            return
        stages = self._sessions.get(session_id)
        meta = self._session_meta.get(session_id)
        if not stages or not meta:
            return

        failed_idx = -1
        for i, st in enumerate(stages):
            if st.node_id == failed_node_id:
                failed_idx = i
                break
        if failed_idx < 0:
            return
        failed_stage = stages[failed_idx]
        if failed_stage.is_head:
            log.warning("[Recovery] Session %s failed node %s is Head — cannot auto-recover Head", session_id, failed_node_id)
            return

        repl = self._select_replacement_node(session_id, failed_stage)
        if repl is None:
            self._pending_recovery[session_id] = failed_stage
            log.warning(
                "[Recovery] Session %s waiting in PAUSED_FOR_RECOVERY for an IDLE standby node (model=%s, layers=[%d..%d))",
                session_id, meta.get("model_id", ""), failed_stage.layer_start, failed_stage.layer_end,
            )
            return

        self._recovering_sessions.add(session_id)
        self._pending_recovery.pop(session_id, None)
        self._active_sessions.discard(session_id)
        try:
            session_cfg = meta["session_cfg"]
            repl.state = "ASSIGNED"
            repl.session_id = session_id

            log.info(
                "[Recovery] Session %s replacing failed %s (layers=[%d..%d)) with standby %s",
                session_id, failed_node_id, failed_stage.layer_start, failed_stage.layer_end, repl.node_id,
            )

            prep = await self._rpc(
                repl,
                {"type": "PREPARE_TRANSPORT", "session_id": session_id, "session_config": session_cfg},
                timeout=45.0,
            )
            if not prep.get("ok", False):
                raise RuntimeError(f"replacement PREPARE_TRANSPORT failed: {prep.get('error', '')}")
            repl_ep = str(prep.get("endpoint", "")).strip() or repl.endpoint
            repl.endpoint = repl_ep
            capabilities = meta.setdefault("activation_capabilities", {})
            capabilities.pop(failed_node_id, None)
            capabilities[repl.node_id] = prep

            # Rewire ring topology around replacement node
            new_stage = PlannedStage(
                node_id=repl.node_id,
                layer_start=failed_stage.layer_start,
                layer_end=failed_stage.layer_end,
                is_head=False,
                is_tail=failed_stage.is_tail,
                apply_final_norm=failed_stage.apply_final_norm,
                prev_node_id=failed_stage.prev_node_id,
                next_node_id=failed_stage.next_node_id,
                head_node_id=failed_stage.head_node_id,
                endpoint=repl_ep,
                score=failed_stage.score,
                lm_head_on_tail=failed_stage.lm_head_on_tail,
            )
            stages[failed_idx] = new_stage
            n_stages = len(stages)
            for i, st in enumerate(stages):
                st.prev_node_id = stages[(i - 1) % n_stages].node_id
                st.next_node_id = stages[(i + 1) % n_stages].node_id
                st.head_node_id = stages[0].node_id
            peer_dir = {st.node_id: st.endpoint for st in stages}

            # Run RECOVER_STAGE on replacement and UPDATE_NEIGHBORS on surviving stages in parallel
            # so both sides call prepare_links() simultaneously (enables direct IPv6 UDP hole-punching
            # through stateful firewalls without requiring a relay hop).
            group_key = f"{session_id}_{failed_stage.layer_start - 1}"

            async def update_neighbor(st: PlannedStage) -> Dict[str, Any]:
                node = self._nodes.get(st.node_id)
                if not node:
                    return {"ok": True}
                return await self._rpc(
                    node,
                    {
                        "type": "UPDATE_NEIGHBORS",
                        **activation_links(st, capabilities),
                        "session_id": session_id,
                        "prev_node_id": st.prev_node_id,
                        "next_node_id": st.next_node_id,
                        "head_node_id": st.head_node_id,
                        "peer_directory": peer_dir,
                    },
                    timeout=30.0,
                )

            recover_payload: Dict[str, Any] = {
                "type": "RECOVER_STAGE",
                **activation_links(new_stage, capabilities),
                "session_id": session_id,
                "model_id": meta["model_id"],
                "layer_start": new_stage.layer_start,
                "layer_end": new_stage.layer_end,
                "apply_final_norm": new_stage.apply_final_norm,
                "is_tail": new_stage.is_tail,
                "lm_head_on_tail": new_stage.lm_head_on_tail,
                "ctx_size": meta["effective_ctx"],
                "kv_precision": meta["kv_prec"],
                "group_key": group_key,
                "prev_node_id": new_stage.prev_node_id,
                "next_node_id": new_stage.next_node_id,
                "head_node_id": new_stage.head_node_id,
                "peer_directory": peer_dir,
            }
            if meta.get("sampler"):
                recover_payload["sampler"] = meta["sampler"]
            recover_coro = self._rpc(repl, recover_payload, timeout=180.0)
            neighbor_coros = [update_neighbor(st) for st in stages if st.node_id != new_stage.node_id]
            results = await asyncio.gather(recover_coro, *neighbor_coros)
            rec_resp = results[0]
            if not rec_resp.get("ok", False):
                raise RuntimeError(f"RECOVER_STAGE failed: {rec_resp.get('error', '')}")
            major_n_past = int(rec_resp.get("n_past", 0))

            # Have upstream prev_node send any unflushed in-memory tail directly to replacement
            prev_node = self._nodes.get(new_stage.prev_node_id)
            if prev_node:
                await self._rpc(
                    prev_node,
                    {
                        "type": "SEND_TAIL_ACTIVATIONS",
                        "session_id": session_id,
                        "target_node_id": new_stage.node_id,
                        "from_pos": major_n_past,
                    },
                    timeout=30.0,
                )

            # Clear fault state, refresh heartbeats, and resume workers before Head
            # so all stages are unpaused before Head retries the in-flight step.
            self._faulted_session_nodes = {k for k in self._faulted_session_nodes if k[0] != session_id}
            self._nodes.setdefault(repl.node_id, repl)
            now = time.monotonic()
            for st in reversed(stages):
                if st.is_head:
                    continue
                n = self._nodes.get(st.node_id)
                if n:
                    n.last_seen = now
                    await self._send_json(n.ws, {"type": "RESUME_SESSION", "session_id": session_id})
            await asyncio.sleep(0.05)
            for st in stages:
                if not st.is_head:
                    continue
                n = self._nodes.get(st.node_id)
                if n:
                    n.last_seen = now
                    await self._send_json(n.ws, {"type": "RESUME_SESSION", "session_id": session_id})
            self._active_sessions.add(session_id)
            log.info("[Recovery] Session %s RESUMED with replacement %s (major_n_past=%d)", session_id, repl.node_id, major_n_past)
        except Exception as exc:
            log.error("[Recovery] Session %s recovery failed: %s", session_id, exc)
            if repl.session_id == session_id:
                repl.state = "IDLE"
                repl.session_id = ""
        finally:
            self._recovering_sessions.discard(session_id)

    async def watchdog_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            for sid, stages in list(self._sessions.items()):
                if sid not in self._active_sessions:
                    continue
                timeout_sec = self._session_timeout_sec.get(sid, 5.0)
                for st in stages:
                    node = self._nodes.get(st.node_id)
                    if not node:
                        continue
                    if (now - node.last_seen) > timeout_sec:
                        await self._broadcast_node_fault(
                            session_id=sid,
                            failed_node_id=st.node_id,
                            reason="heartbeat_stale",
                        )
            self._prune_stale_nodes()

    async def handle_ws(self, ws: Any, path: str = "/") -> None:
        node_id: Optional[str] = None
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    log.warning("Invalid JSON from %s", node_id or "unknown")
                    continue

                if node_id and node_id in self._nodes:
                    self._nodes[node_id].last_seen = time.monotonic()

                sid_in = msg.get("session_id")
                if sid_in and sid_in in self._session_stats:
                    st = self._session_stats[sid_in]
                    st["ctrl_rx"] += 1
                    st["ws_rx_bytes"] += len(raw)
                    if msg.get("type") == "HEARTBEAT":
                        st["hb_count"] += 1

                req_id = msg.get("request_id")
                if req_id and req_id in self._pending:
                    fut = self._pending.get(req_id)
                    if fut and not fut.done():
                        fut.set_result(msg)
                    continue

                mtype = msg.get("type", "")
                if mtype == "REGISTER":
                    node_id = await self._on_register(ws, msg)
                elif mtype == "HEARTBEAT":
                    await self._on_heartbeat(msg)
                elif mtype == "INFERENCE_REQUEST":
                    asyncio.create_task(self._on_inference_request(msg))
                elif mtype == "RESET_SESSION":
                    asyncio.create_task(self._on_session_broadcast(msg, "RESET_SESSION"))
                elif mtype == "UNLOAD_STAGE":
                    asyncio.create_task(self._on_session_broadcast(msg, "UNLOAD_STAGE"))
                elif mtype == "REPORT_PEER_FAULT":
                    sid = str(msg.get("session_id", ""))
                    failed_nid = str(msg.get("failed_node_id", ""))
                    reason = str(msg.get("reason", "ack_timeout"))
                    step_id = int(msg.get("step_id", 0))
                    asyncio.create_task(
                        self._handle_peer_fault_report(
                            session_id=sid,
                            failed_node_id=failed_nid,
                            reason=reason,
                            reporter_node_id=node_id or "unknown",
                            step_id=step_id,
                        )
                    )
                elif mtype == "LIST_NODES":
                    self._prune_stale_nodes()
                    await self._send_json(
                        ws,
                        {
                            "type": "NODE_LIST",
                            "nodes": [
                                {
                                    "node_id": n.node_id,
                                    "endpoint": n.endpoint,
                                    "backend": n.hardware.get("backend_kind", "CPU"),
                                    "device": n.hardware.get("device_name", ""),
                                    "free_vram_mb": round(n.hardware.get("free_vram_bytes", 0) / 1048576.0, 1),
                                    "measured_bw_gbps": round(float(n.hardware.get("measured_bw_gbps", 0.0) or 0.0), 1),
                                    "measured_prefill_gflops": round(
                                        float(n.hardware.get("measured_prefill_gflops", 0.0) or 0.0), 1
                                    ),
                                    "models": n.available_models,
                                    "state": n.state,
                                }
                                for n in self._nodes.values()
                            ],
                        },
                    )
                else:
                    log.warning("Unhandled control message type=%s from %s", mtype, node_id or "unknown")
        except websockets.ConnectionClosed:
            pass
        finally:
            if node_id and self._nodes.get(node_id) and self._nodes[node_id].ws is ws:
                log.info("Node disconnected: %s", node_id)
                self._nodes.pop(node_id, None)
                for sid, stages in list(self._sessions.items()):
                    if any(st.node_id == node_id for st in stages):
                        asyncio.create_task(
                            self._broadcast_node_fault(
                                session_id=sid,
                                failed_node_id=node_id,
                                reason="ws_disconnect",
                            )
                        )

    async def _on_register(self, ws: Any, msg: Dict[str, Any]) -> str:
        node_id = msg.get("node_id") or self._next_node_id()
        endpoint = str(msg.get("listen_endpoint", ""))
        hw = dict(msg.get("hardware", {}))
        models = list(msg.get("available_models", []))
        pct = float(msg.get("contribution_pct", 0.85))

        node = ConnectedNode(
            node_id=node_id,
            ws=ws,
            endpoint=endpoint,
            hardware=hw,
            available_models=models,
            contribution_pct=pct,
        )
        self._nodes[node_id] = node

        vram_mb = hw.get("free_vram_bytes", 0) / (1024.0 * 1024.0)
        ram_mb = hw.get("free_ram_bytes", 0) / (1024.0 * 1024.0)
        meas_bw = float(hw.get("measured_bw_gbps", 0.0) or 0.0)
        meas_gf = float(hw.get("measured_prefill_gflops", 0.0) or 0.0)
        bench_str = f" | bw={meas_bw:.1f} GB/s | prefill={meas_gf:.1f} GFLOP/s" if meas_bw > 0.0 else ""
        log.info(
            "Registered %s (%s | %s | free_vram=%.1f MB | free_ram=%.1f MB%s | endpoint=%s | models=%s)",
            node_id,
            hw.get("backend_kind", "CPU"),
            hw.get("device_name", ""),
            vram_mb,
            ram_mb,
            bench_str,
            endpoint,
            models,
        )

        await self._send_json(
            ws,
            {
                "type": "REGISTER_OK",
                "node_id": node_id,
                "heartbeat_interval_sec": self.heartbeat_interval_sec,
            },
        )
        # Auto-trigger any session waiting in PAUSED_FOR_RECOVERY for a standby with this model
        for sid, fstage in list(self._pending_recovery.items()):
            meta = self._session_meta.get(sid)
            if meta and meta.get("model_id") in models:
                asyncio.create_task(self._recover_session(sid, fstage.node_id))
        return node_id

    async def _on_heartbeat(self, msg: Dict[str, Any]) -> None:
        nid = msg.get("node_id", "")
        node = self._nodes.get(nid)
        if not node:
            return
        node.last_seen = time.monotonic()
        hb_state = str(msg.get("state", "")).strip()
        hb_sid = str(msg.get("session_id", "")).strip()
        if node.session_id and node.session_id in self._sessions:
            if hb_sid == node.session_id and hb_state:
                node.state = hb_state
        else:
            if hb_state:
                node.state = hb_state
            if hb_sid:
                node.session_id = hb_sid
        node.vram_used_bytes = int(msg.get("vram_used_bytes", node.vram_used_bytes))

    async def _on_inference_request(self, msg: Dict[str, Any]) -> None:
        head_id = str(msg.get("node_id", ""))
        model_id = str(msg.get("model_id", ""))
        req_ctx = int(msg.get("requested_ctx_size", 512))
        session_cfg = msg.get("session_config") or {}
        kv_prec = str(session_cfg.get("kv_precision") or msg.get("kv_precision", "f16"))
        min_nodes = int(msg.get("min_nodes", 1))
        wait_timeout = float(msg.get("wait_timeout_sec", 30.0))

        head = self._nodes.get(head_id)
        if not head:
            return

        # Wait briefly if user starts Head before Worker finishes booting
        deadline = time.monotonic() + wait_timeout
        eligible: List[ConnectedNode] = []
        while True:
            self._prune_stale_nodes()
            eligible = [
                n for n in self._nodes.values()
                if model_id in n.available_models and (n.node_id == head_id or n.state == "IDLE")
            ]
            if head in eligible and len(eligible) >= min_nodes:
                break
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.25)

        if head not in eligible:
            await self._send_json(
                head.ws,
                {"type": "PIPELINE_ERROR", "error": f"Head node {head_id} does not advertise model '{model_id}'"},
            )
            return

        if len(eligible) < min_nodes:
            await self._send_json(
                head.ws,
                {
                    "type": "PIPELINE_ERROR",
                    "error": f"Only {len(eligible)} node(s) have '{model_id}', but min_nodes={min_nodes} requested",
                },
            )
            return

        # Inspect model header via Head (or any eligible node) — Coordinator holds zero GGUF files
        try:
            inspect_resp = await self._rpc(head, {"type": "INSPECT_MODEL", "model_id": model_id}, timeout=30.0)
        except Exception as exc:
            await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": f"INSPECT_MODEL failed: {exc}"})
            return

        if not inspect_resp.get("ok", False):
            await self._send_json(
                head.ws,
                {"type": "PIPELINE_ERROR", "error": inspect_resp.get("error", "Model inspection failed")},
            )
            return

        n_layers = int(inspect_resp["n_layers"])
        layer_weights = [int(x) for x in inspect_resp.get("layer_weight_bytes", [])]
        kv_key = f"kv_bytes_per_tok_{kv_prec}"
        kv_per_tok = int(inspect_resp.get(kv_key, inspect_resp.get("kv_bytes_per_tok_f16", 0)))
        lm_head_bytes = int(inspect_resp.get("lm_head_bytes", 0))
        embed_bytes = int(inspect_resp.get("embed_bytes", 0))
        d_model = int(inspect_resp.get("d_model", 0))
        sampler_cfg = msg.get("sampler") or session_cfg.get("sampler")

        # Reserve extra eligible nodes as IDLE hot standbys when passive_checkpoint is enabled
        pc_cfg = session_cfg.get("passive_checkpoint") or {}
        max_nodes = int(msg.get("max_nodes", 0))
        if max_nodes <= 0 and pc_cfg.get("enabled", False):
            max_nodes = min_nodes
        active_pool = list(eligible)
        if max_nodes > 0 and len(active_pool) > max_nodes:
            others = [n for n in active_pool if n.node_id != head_id]
            others.sort(
                key=lambda n: (
                    1 if n.hardware.get("backend_kind", "CPU") != "CPU" else 0,
                    int(n.hardware.get("free_vram_bytes", 0)),
                    int(n.hardware.get("free_ram_bytes", 0)),
                ),
                reverse=True,
            )
            active_pool = [head] + others[: max(0, max_nodes - 1)]
            standby_ids = [n.node_id for n in eligible if n not in active_pool]
            log.info("Keeping %d eligible node(s) as IDLE hot standbys: %s", len(standby_ids), standby_ids)

        candidates = [n.to_candidate(head_id) for n in active_pool]
        stages = plan_pipeline_stages(
            candidates=candidates,
            head_node_id=head_id,
            n_layers=n_layers,
            layer_weight_bytes=layer_weights,
            kv_bytes_per_tok_attn=kv_per_tok,
            requested_ctx_size=req_ctx,
            strategy=self.planner_strategy,
            lm_head_bytes=lm_head_bytes,
            embed_bytes=embed_bytes,
            d_model=d_model,
            tail_lm_head_mode=self.tail_lm_head_mode,
        )

        session_id = f"sess-{uuid.uuid4().hex[:12]}"
        self._sessions[session_id] = stages
        self._session_meta[session_id] = {
            "model_id": model_id,
            "effective_ctx": req_ctx,
            "kv_prec": kv_prec,
            "session_cfg": session_cfg,
            "n_layers": n_layers,
            "layer_weight_bytes": layer_weights,
            "kv_per_tok": kv_per_tok,
            "lm_head_bytes": lm_head_bytes,
            "d_model": d_model,
            "lm_head_on_tail": stages[0].lm_head_on_tail if stages else False,
            "sampler": sampler_cfg,
        }
        fd_cfg = session_cfg.get("fault_detection") or {}
        cm_cfg = session_cfg.get("communicator") or {}
        peer_ping_active = bool(fd_cfg.get("peer_ping_enabled", False)) and str(cm_cfg.get("transport", "ipv4_tcp")) == "libp2p"
        if peer_ping_active:
            keepalive_sec = float(fd_cfg.get("active_coordinator_keepalive_sec", 30))
            self._session_timeout_sec[session_id] = max(10.0, 2.0 * keepalive_sec)
        else:
            coord_timeout_ms = float(fd_cfg.get("coordinator_timeout_ms", 5000))
            self._session_timeout_sec[session_id] = max(1.0, coord_timeout_ms / 1000.0)
        self._session_stats[session_id] = {"hb_count": 0, "ctrl_rx": 0, "ctrl_tx": 0, "ws_rx_bytes": 0, "ws_tx_bytes": 0}

        # Phase A: Push Master's session_config so all nodes initialize the same transport & wire format
        async def prepare_one(st: PlannedStage) -> Dict[str, Any]:
            node = self._nodes[st.node_id]
            node.state = "ASSIGNED"
            node.session_id = session_id
            payload = {
                "type": "PREPARE_TRANSPORT",
                "session_id": session_id,
                "session_config": session_cfg,
            }
            return await self._rpc(node, payload, timeout=45.0)

        def _release_session_nodes() -> None:
            for st in stages:
                n = self._nodes.get(st.node_id)
                if n and n.session_id == session_id:
                    n.state = "IDLE"
                    n.session_id = ""
            self._sessions.pop(session_id, None)
            self._active_sessions.discard(session_id)
            self._session_timeout_sec.pop(session_id, None)
            self._session_meta.pop(session_id, None)
            self._pending_recovery.pop(session_id, None)
            self._recovering_sessions.discard(session_id)
            self._faulted_session_nodes = {k for k in self._faulted_session_nodes if k[0] != session_id}

        try:
            prep_resps = await asyncio.gather(*(prepare_one(st) for st in stages))
        except Exception as exc:
            _release_session_nodes()
            await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": f"PREPARE_TRANSPORT error: {exc}"})
            return

        capabilities = {st.node_id: resp for st, resp in zip(stages, prep_resps)}
        self._session_meta[session_id]["activation_capabilities"] = capabilities
        for st, resp in zip(stages, prep_resps):
            if not resp.get("ok", False):
                err = resp.get("error", "transport setup failed")
                log.error("Stage %s failed PREPARE_TRANSPORT: %s", st.node_id, err)
                _release_session_nodes()
                await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": f"{st.node_id}: {err}"})
                return
            ep = str(resp.get("endpoint", "")).strip()
            if ep:
                st.endpoint = ep
                node = self._nodes.get(st.node_id)
                if node:
                    node.endpoint = ep

        peer_dir = {st.node_id: st.endpoint for st in stages}

        log.info(
            "Matchmaking session=%s model=%s (L=%d, ctx=%d, kv=%s, transport=%s, planner=%s, lm_head_on_tail=%s) across %d node(s):",
            session_id,
            model_id,
            n_layers,
            req_ctx,
            kv_prec,
            (session_cfg.get("communicator") or {}).get("transport", "default"),
            self.planner_strategy,
            stages[0].lm_head_on_tail if stages else False,
            len(stages),
        )
        for st in stages:
            log.info(
                "  Stage %s: layers=[%d..%d) head=%s tail=%s prev=%s next=%s (%s)",
                st.node_id,
                st.layer_start,
                st.layer_end,
                st.is_head,
                st.is_tail,
                st.prev_node_id,
                st.next_node_id,
                st.endpoint,
            )

        # Phase B: Assign stages in parallel and align effective_ctx_size = min(actual_ctx_size)
        async def assign_one(st: PlannedStage) -> Dict[str, Any]:
            node = self._nodes[st.node_id]
            payload = {
                "type": "ASSIGN_STAGE",
                **activation_links(st, capabilities),
                "session_id": session_id,
                "model_id": model_id,
                "layer_start": st.layer_start,
                "layer_end": st.layer_end,
                "apply_final_norm": st.apply_final_norm,
                "is_head": st.is_head,
                "is_tail": st.is_tail,
                "lm_head_on_tail": st.lm_head_on_tail,
                "ctx_size": req_ctx,
                "kv_precision": kv_prec,
                "prev_node_id": st.prev_node_id,
                "next_node_id": st.next_node_id,
                "head_node_id": st.head_node_id,
                "peer_directory": peer_dir,
            }
            if sampler_cfg:
                payload["sampler"] = sampler_cfg
            return await self._rpc(node, payload, timeout=180.0)

        try:
            ready_resps = await asyncio.gather(*(assign_one(st) for st in stages))
        except Exception as exc:
            _release_session_nodes()
            await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": f"ASSIGN_STAGE error: {exc}"})
            return

        for st, resp in zip(stages, ready_resps):
            if not resp.get("ok", False):
                err = resp.get("error", "stage failed")
                log.error("Stage %s failed ASSIGN_STAGE: %s", st.node_id, err)
                _release_session_nodes()
                await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": f"{st.node_id}: {err}"})
                return

        effective_ctx = min(int(r.get("actual_ctx_size", req_ctx)) for r in ready_resps)
        if session_id in self._session_meta:
            self._session_meta[session_id]["effective_ctx"] = effective_ctx
        ready_now = time.monotonic()
        for st in stages:
            n = self._nodes.get(st.node_id)
            if n:
                n.last_seen = ready_now
                n.session_id = session_id
                n.state = "ASSIGNED"
        self._active_sessions.add(session_id)
        await self._send_json(
            head.ws,
            {
                "type": "PIPELINE_READY",
                "session_id": session_id,
                "effective_ctx_size": effective_ctx,
                "planner": self.planner_strategy,
                "lm_head_on_tail": stages[0].lm_head_on_tail if stages else False,
                "stages": [
                    {
                        "node_id": st.node_id,
                        "layer_start": st.layer_start,
                        "layer_end": st.layer_end,
                        "is_tail": st.is_tail,
                        "lm_head_on_tail": st.lm_head_on_tail,
                        "backend": r.get("backend", ""),
                        "n_resident": r.get("n_resident", 0),
                        "n_streamed": r.get("n_streamed", 0),
                        "actual_ctx_size": r.get("actual_ctx_size", effective_ctx),
                    }
                    for st, r in zip(stages, ready_resps)
                ],
            },
        )

    async def _on_session_broadcast(self, msg: Dict[str, Any], action: str) -> None:
        session_id = str(msg.get("session_id", ""))
        req_id = msg.get("request_id", "")
        sampler_cfg = msg.get("sampler")
        stages = self._sessions.get(session_id, [])
        if not stages:
            return
        if action == "RESET_SESSION" and sampler_cfg and session_id in self._session_meta:
            self._session_meta[session_id]["sampler"] = sampler_cfg

        if action == "UNLOAD_STAGE":
            # Deregister session before awaiting RPCs so Head's immediate WS close
            # or workers returning to IDLE cannot trigger spurious NODE_FAULT broadcasts.
            st = self._session_stats.pop(session_id, None)
            if st:
                log.info(
                    "[SessionStats] %s: hb_count=%d ctrl_rx=%d ctrl_tx=%d ws_rx_bytes=%d ws_tx_bytes=%d",
                    session_id, st["hb_count"], st["ctrl_rx"], st["ctrl_tx"], st["ws_rx_bytes"], st["ws_tx_bytes"],
                )
            self._sessions.pop(session_id, None)
            self._active_sessions.discard(session_id)
            self._session_timeout_sec.pop(session_id, None)
            self._session_meta.pop(session_id, None)
            self._pending_recovery.pop(session_id, None)
            self._recovering_sessions.discard(session_id)
            self._faulted_session_nodes = {k for k in self._faulted_session_nodes if k[0] != session_id}

        async def send_one(st: PlannedStage) -> Dict[str, Any]:
            node = self._nodes.get(st.node_id)
            if not node:
                return {"ok": False, "error": "node offline"}
            if action == "UNLOAD_STAGE":
                node.state = "IDLE"
                node.session_id = ""
            payload: Dict[str, Any] = {"type": action, "session_id": session_id}
            if action == "RESET_SESSION" and sampler_cfg:
                payload["sampler"] = sampler_cfg
            return await self._rpc(node, payload, timeout=30.0)

        resps = await asyncio.gather(*(send_one(st) for st in stages), return_exceptions=True)
        head = self._nodes.get(stages[0].head_node_id)
        if head and req_id:
            ok = all(isinstance(r, dict) and r.get("ok", False) for r in resps)
            await self._send_json(
                head.ws,
                {"type": f"{action}_ACK", "request_id": req_id, "session_id": session_id, "ok": ok},
            )
        if action == "RESET_SESSION":
            self._faulted_session_nodes = {k for k in self._faulted_session_nodes if k[0] != session_id}


async def run_server(
    host: str,
    port: int,
    stale_timeout: float,
    heartbeat_interval: float,
    planner_strategy: str = "base",
    tail_lm_head_mode: str = "auto",
) -> None:
    coord = CoordinatorServer(
        stale_timeout_sec=stale_timeout,
        heartbeat_interval_sec=heartbeat_interval,
        planner_strategy=planner_strategy,
        tail_lm_head_mode=tail_lm_head_mode,
    )
    log.info(
        "Listening on ws://%s:%d (stale_timeout=%.1fs, planner=%s, tail_lm_head=%s)",
        host,
        port,
        stale_timeout,
        planner_strategy,
        tail_lm_head_mode,
    )
    watchdog_task = asyncio.create_task(coord.watchdog_loop())
    try:
        async with websockets.serve(
            coord.handle_ws,
            host,
            port,
            max_size=32 * 1024 * 1024,
            ping_interval=None,
            ping_timeout=None,
        ):
            await asyncio.Future()
    finally:
        watchdog_task.cancel()
        try:
            await watchdog_task
        except asyncio.CancelledError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenGP Distributed Coordinator (WebSocket Control Plane)")
    parser.add_argument("--host", default="0.0.0.0", help="Bind IP (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="Listen port (default: 8765)")
    parser.add_argument("--stale-timeout", type=float, default=20.0, help="Idle worker heartbeat timeout in seconds (default: 20.0)")
    parser.add_argument("--heartbeat-interval", type=float, default=5.0, help="Requested worker heartbeat interval")
    parser.add_argument(
        "--planner",
        default="base",
        choices=list_planners(),
        help="Layer placement strategy: base (original), greedy, or optimal (default: base)",
    )
    parser.add_argument(
        "--tail-lm-head",
        default="auto",
        choices=["auto", "on", "off"],
        help="Offload lm_head + sampling to Tail node: auto (planner decides), on, or off (default: auto)",
    )
    args = parser.parse_args()
    try:
        asyncio.run(
            run_server(
                args.host,
                args.port,
                args.stale_timeout,
                args.heartbeat_interval,
                planner_strategy=args.planner,
                tail_lm_head_mode=args.tail_lm_head,
            )
        )
    except KeyboardInterrupt:
        log.info("Shutting down Coordinator.")


if __name__ == "__main__":
    main()
