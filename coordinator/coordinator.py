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

from layer_planner import NodeCandidate, PlannedStage, plan_pipeline_stages

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [Coordinator] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("opengp.coordinator")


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
        )


class CoordinatorServer:
    def __init__(self, stale_timeout_sec: float = 20.0, heartbeat_interval_sec: float = 5.0) -> None:
        self.stale_timeout_sec = stale_timeout_sec
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self._seq = 0
        self._nodes: Dict[str, ConnectedNode] = {}
        self._pending: Dict[str, asyncio.Future] = {}
        self._sessions: Dict[str, List[PlannedStage]] = {}
        self._session_timeout_sec: Dict[str, float] = {}
        self._faulted_session_nodes: set = set()

    def _next_node_id(self) -> str:
        self._seq += 1
        return f"node-{self._seq:02d}"

    async def _send_json(self, ws: Any, payload: Dict[str, Any]) -> None:
        await ws.send(json.dumps(payload))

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
        stale = [nid for nid, n in self._nodes.items() if (now - n.last_seen) > self.stale_timeout_sec]
        for nid in stale:
            log.warning("Removing stale node %s (no heartbeat > %.1fs)", nid, self.stale_timeout_sec)
            self._nodes.pop(nid, None)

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

    async def watchdog_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            for sid, stages in list(self._sessions.items()):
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
                        self._broadcast_node_fault(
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
        log.info(
            "Registered %s (%s | %s | free_vram=%.1f MB | free_ram=%.1f MB | endpoint=%s | models=%s)",
            node_id,
            hw.get("backend_kind", "CPU"),
            hw.get("device_name", ""),
            vram_mb,
            ram_mb,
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
        return node_id

    async def _on_heartbeat(self, msg: Dict[str, Any]) -> None:
        nid = msg.get("node_id", "")
        node = self._nodes.get(nid)
        if not node:
            return
        node.last_seen = time.monotonic()
        node.state = str(msg.get("state", node.state))
        node.session_id = str(msg.get("session_id", node.session_id))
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

        candidates = [n.to_candidate(head_id) for n in eligible]
        stages = plan_pipeline_stages(
            candidates=candidates,
            head_node_id=head_id,
            n_layers=n_layers,
            layer_weight_bytes=layer_weights,
            kv_bytes_per_tok_attn=kv_per_tok,
            requested_ctx_size=req_ctx,
        )

        session_id = f"sess-{uuid.uuid4().hex[:12]}"
        self._sessions[session_id] = stages
        fd_cfg = session_cfg.get("fault_detection") or {}
        coord_timeout_ms = float(fd_cfg.get("coordinator_timeout_ms", 5000))
        self._session_timeout_sec[session_id] = max(1.0, coord_timeout_ms / 1000.0)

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
            self._session_timeout_sec.pop(session_id, None)
            self._faulted_session_nodes = {k for k in self._faulted_session_nodes if k[0] != session_id}

        try:
            prep_resps = await asyncio.gather(*(prepare_one(st) for st in stages))
        except Exception as exc:
            _release_session_nodes()
            await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": f"PREPARE_TRANSPORT error: {exc}"})
            return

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
            "Matchmaking session=%s model=%s (L=%d, ctx=%d, kv=%s, transport=%s) across %d node(s):",
            session_id,
            model_id,
            n_layers,
            req_ctx,
            kv_prec,
            (session_cfg.get("communicator") or {}).get("transport", "default"),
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
                "session_id": session_id,
                "model_id": model_id,
                "layer_start": st.layer_start,
                "layer_end": st.layer_end,
                "apply_final_norm": st.apply_final_norm,
                "is_head": st.is_head,
                "is_tail": st.is_tail,
                "ctx_size": req_ctx,
                "kv_precision": kv_prec,
                "prev_node_id": st.prev_node_id,
                "next_node_id": st.next_node_id,
                "head_node_id": st.head_node_id,
                "peer_directory": peer_dir,
            }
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
        await self._send_json(
            head.ws,
            {
                "type": "PIPELINE_READY",
                "session_id": session_id,
                "effective_ctx_size": effective_ctx,
                "stages": [
                    {
                        "node_id": st.node_id,
                        "layer_start": st.layer_start,
                        "layer_end": st.layer_end,
                        "is_tail": st.is_tail,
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
        stages = self._sessions.get(session_id, [])
        if not stages:
            return

        async def send_one(st: PlannedStage) -> Dict[str, Any]:
            node = self._nodes.get(st.node_id)
            if not node:
                return {"ok": False, "error": "node offline"}
            if action == "UNLOAD_STAGE":
                node.state = "IDLE"
                node.session_id = ""
            return await self._rpc(node, {"type": action, "session_id": session_id}, timeout=30.0)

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
        if action == "UNLOAD_STAGE":
            self._sessions.pop(session_id, None)
            self._session_timeout_sec.pop(session_id, None)
            self._faulted_session_nodes = {k for k in self._faulted_session_nodes if k[0] != session_id}


async def run_server(host: str, port: int, stale_timeout: float, heartbeat_interval: float) -> None:
    coord = CoordinatorServer(stale_timeout_sec=stale_timeout, heartbeat_interval_sec=heartbeat_interval)
    log.info("Listening on ws://%s:%d (stale_timeout=%.1fs)", host, port, stale_timeout)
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
    args = parser.parse_args()
    try:
        asyncio.run(run_server(args.host, args.port, args.stale_timeout, args.heartbeat_interval))
    except KeyboardInterrupt:
        log.info("Shutting down Coordinator.")


if __name__ == "__main__":
    main()
