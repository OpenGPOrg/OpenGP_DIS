#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import websockets

from layer_planner import NodeCandidate, PlannedStage, plan_pipeline_stages
from ogpa_crypto import parse_sig_alg, sig_alg_name, validate_public_key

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
    pubkeys: Dict[str, str] = field(default_factory=dict)  # alg_name -> lowercase hex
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


@dataclass
class ActiveSession:
    session_id: str
    head_node_id: str
    model_id: str
    d_model: int
    n_layers: int
    requested_ctx_size: int
    security_mode: str
    sig_alg: str
    stages: List[PlannedStage]
    aborted: bool = False


class CoordinatorServer:
    def __init__(self, stale_timeout_sec: float = 20.0, heartbeat_interval_sec: float = 5.0) -> None:
        self.stale_timeout_sec = stale_timeout_sec
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self._seq = 0
        self._nodes: Dict[str, ConnectedNode] = {}
        self._pending: Dict[str, Tuple[str, asyncio.Future]] = {}
        self._sessions: Dict[str, ActiveSession] = {}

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
        self._pending[req_id] = (node.node_id, fut)
        try:
            await self._send_json(node.ws, req)
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(req_id, None)

    def _fail_pending_for_node(self, node_id: str, reason: str) -> None:
        for req_id, (owner_id, fut) in list(self._pending.items()):
            if owner_id == node_id and not fut.done():
                fut.set_exception(ConnectionError(reason))
                self._pending.pop(req_id, None)

    def _prune_stale_nodes(self) -> None:
        now = time.monotonic()
        stale = [nid for nid, n in self._nodes.items() if (now - n.last_seen) > self.stale_timeout_sec]
        for nid in stale:
            log.warning("Removing stale node %s (no heartbeat > %.1fs)", nid, self.stale_timeout_sec)
            self._nodes.pop(nid, None)
            self._fail_pending_for_node(nid, f"Node {nid} became stale")

    async def handle_ws(self, ws: Any, path: str = "/") -> None:
        node_id: Optional[str] = None
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    log.warning("Invalid JSON from %s", node_id or "unknown")
                    continue

                if not isinstance(msg, dict):
                    continue

                req_id = msg.get("request_id")
                if req_id and req_id in self._pending:
                    owner_id, fut = self._pending[req_id]
                    if node_id is None or node_id != owner_id:
                        log.warning(
                            "Ignoring spoofed RPC response req_id=%s from ws=%s (expected %s)",
                            req_id,
                            node_id,
                            owner_id,
                        )
                        continue
                    if not fut.done():
                        fut.set_result(msg)
                    continue

                mtype = msg.get("type", "")
                if mtype == "REGISTER":
                    if node_id is not None:
                        log.warning("Ignoring duplicate REGISTER on already-bound ws=%s", node_id)
                        await self._send_json(
                            ws,
                            {"type": "REGISTER_ERROR", "error": "Connection is already registered"},
                        )
                        continue
                    node_id = await self._on_register(ws, msg)
                elif mtype == "HEARTBEAT":
                    if node_id is None:
                        continue
                    await self._on_heartbeat(node_id, msg)
                elif mtype == "INFERENCE_REQUEST":
                    if node_id is None:
                        await self._send_json(
                            ws, {"type": "PIPELINE_ERROR", "error": "Must REGISTER before INFERENCE_REQUEST"}
                        )
                        continue
                    asyncio.create_task(self._on_inference_request(node_id, msg))
                elif mtype == "RESET_SESSION":
                    if node_id is None:
                        continue
                    asyncio.create_task(self._on_session_broadcast(node_id, msg, "RESET_SESSION"))
                elif mtype == "UNLOAD_STAGE":
                    if node_id is None:
                        continue
                    asyncio.create_task(self._on_session_broadcast(node_id, msg, "UNLOAD_STAGE"))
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
                                    "sig_algs": sorted(n.pubkeys.keys()),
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
                self._fail_pending_for_node(node_id, f"Node {node_id} disconnected")

    def _parse_and_validate_pubkeys(self, msg: Dict[str, Any]) -> Tuple[bool, Dict[str, str], str]:
        parsed: Dict[str, str] = {}

        raw_map = msg.get("pubkeys")
        if raw_map is not None:
            if not isinstance(raw_map, dict):
                return False, {}, "'pubkeys' must be an object mapping alg -> hex"
            for alg_k, pk_hex in raw_map.items():
                if not isinstance(pk_hex, str):
                    return False, {}, f"Public key for {alg_k!r} must be hex string"
                try:
                    alg_id = parse_sig_alg(alg_k)
                    cname = sig_alg_name(alg_id)
                    pk_bytes = bytes.fromhex(pk_hex)
                except ValueError as exc:
                    return False, {}, f"Invalid key entry for {alg_k!r}: {exc}"
                if not validate_public_key(alg_id, pk_bytes):
                    return False, {}, f"Public key failed canonical/curve validation for {cname}"
                parsed[cname] = pk_bytes.hex()

        single_pk = msg.get("pubkey")
        if single_pk is not None and single_pk != "":
            if not isinstance(single_pk, str):
                return False, {}, "'pubkey' must be a hex string"
            alg_raw = msg.get("sig_alg", "ed448")
            try:
                alg_id = parse_sig_alg(alg_raw)
                cname = sig_alg_name(alg_id)
                pk_bytes = bytes.fromhex(single_pk)
            except ValueError as exc:
                return False, {}, f"Invalid sig_alg/pubkey: {exc}"
            if not validate_public_key(alg_id, pk_bytes):
                return False, {}, f"Public key failed canonical/curve validation for {cname}"
            if cname in parsed and parsed[cname] != pk_bytes.hex():
                return False, {}, f"Conflicting pubkey entries for {cname}"
            parsed[cname] = pk_bytes.hex()

        return True, parsed, ""

    async def _on_register(self, ws: Any, msg: Dict[str, Any]) -> Optional[str]:
        requested_id = str(msg.get("node_id", "")).strip()
        if requested_id:
            if requested_id in self._nodes:
                log.warning("Rejected REGISTER attempting to overwrite active node_id='%s'", requested_id)
                await self._send_json(
                    ws,
                    {"type": "REGISTER_ERROR", "error": f"node_id '{requested_id}' is already active"},
                )
                return None
            node_id = requested_id
        else:
            node_id = self._next_node_id()
            while node_id in self._nodes:
                node_id = self._next_node_id()

        ok_pk, pubkeys, pk_err = self._parse_and_validate_pubkeys(msg)
        if not ok_pk:
            log.warning("Rejected REGISTER for %s: %s", node_id, pk_err)
            await self._send_json(ws, {"type": "REGISTER_ERROR", "error": pk_err})
            return None

        endpoint = str(msg.get("listen_endpoint", ""))
        raw_hw = msg.get("hardware", {})
        raw_models = msg.get("available_models", [])
        if not isinstance(raw_hw, dict) or not isinstance(raw_models, list):
            err = "Malformed 'hardware' or 'available_models' field in REGISTER"
            log.warning("Rejected REGISTER for %s: %s", node_id, err)
            await self._send_json(ws, {"type": "REGISTER_ERROR", "error": err})
            return None
        try:
            pct = float(msg.get("contribution_pct", 0.85))
            if not math.isfinite(pct):
                raise ValueError("non-finite contribution_pct")
        except (TypeError, ValueError):
            err = "Invalid 'contribution_pct' in REGISTER (must be a finite number)"
            log.warning("Rejected REGISTER for %s: %s", node_id, err)
            await self._send_json(ws, {"type": "REGISTER_ERROR", "error": err})
            return None

        hw = dict(raw_hw)
        models = [str(m) for m in raw_models if isinstance(m, str)]

        node = ConnectedNode(
            node_id=node_id,
            ws=ws,
            endpoint=endpoint,
            hardware=hw,
            available_models=models,
            contribution_pct=pct,
            pubkeys=pubkeys,
        )
        self._nodes[node_id] = node

        try:
            vram_mb = float(hw.get("free_vram_bytes", 0) or 0) / (1024.0 * 1024.0)
        except (TypeError, ValueError):
            vram_mb = 0.0
        try:
            ram_mb = float(hw.get("free_ram_bytes", 0) or 0) / (1024.0 * 1024.0)
        except (TypeError, ValueError):
            ram_mb = 0.0
        log.info(
            "Registered %s (%s | %s | free_vram=%.1f MB | free_ram=%.1f MB | endpoint=%s | models=%s | sig_algs=%s)",
            node_id,
            hw.get("backend_kind", "CPU"),
            hw.get("device_name", ""),
            vram_mb,
            ram_mb,
            endpoint,
            models,
            sorted(pubkeys.keys()),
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

    async def _on_heartbeat(self, ws_node_id: str, msg: Dict[str, Any]) -> None:
        claimed_id = str(msg.get("node_id", "")).strip()
        if claimed_id and claimed_id != ws_node_id:
            log.warning("Ignoring spoofed HEARTBEAT claiming node_id='%s' from ws='%s'", claimed_id, ws_node_id)
            return
        node = self._nodes.get(ws_node_id)
        if not node:
            return
        node.last_seen = time.monotonic()
        # Coordinator is authoritative over node.state and node.session_id; never allow
        # client-reported HEARTBEATs to clear ASSIGNED state mid-session.
        if "vram_used_bytes" in msg:
            try:
                vram_used = int(msg["vram_used_bytes"])
                if vram_used >= 0:
                    node.vram_used_bytes = vram_used
            except (TypeError, ValueError):
                pass

    async def _on_inference_request(self, ws_node_id: str, msg: Dict[str, Any]) -> None:
        try:
            await self._handle_inference_request(ws_node_id, msg)
        except Exception as exc:
            log.exception("Unhandled error in INFERENCE_REQUEST from %s: %s", ws_node_id, exc)
            head = self._nodes.get(ws_node_id)
            if head:
                await self._send_json(
                    head.ws, {"type": "PIPELINE_ERROR", "error": f"Invalid INFERENCE_REQUEST: {exc}"}
                )

    async def _handle_inference_request(self, ws_node_id: str, msg: Dict[str, Any]) -> None:
        claimed_head = str(msg.get("node_id", "")).strip()
        if claimed_head and claimed_head != ws_node_id:
            log.warning(
                "Ignoring spoofed INFERENCE_REQUEST claiming head='%s' from ws='%s'",
                claimed_head,
                ws_node_id,
            )
            return

        head_id = ws_node_id
        head = self._nodes.get(head_id)
        if not head:
            return

        model_id = str(msg.get("model_id", ""))
        raw_scfg = msg.get("session_config")
        if raw_scfg is not None and not isinstance(raw_scfg, dict):
            await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": "'session_config' must be an object"})
            return
        session_cfg = dict(raw_scfg or {})
        try:
            req_ctx = int(msg.get("requested_ctx_size", 512))
            min_nodes = int(msg.get("min_nodes", 1))
            wait_timeout = float(msg.get("wait_timeout_sec", 30.0))
        except (TypeError, ValueError) as exc:
            await self._send_json(
                head.ws, {"type": "PIPELINE_ERROR", "error": f"Invalid numeric field in INFERENCE_REQUEST: {exc}"}
            )
            return
        if req_ctx <= 0 or min_nodes < 1 or not math.isfinite(wait_timeout) or wait_timeout < 0.0:
            await self._send_json(
                head.ws,
                {"type": "PIPELINE_ERROR", "error": "Out-of-range requested_ctx_size, min_nodes, or wait_timeout_sec"},
            )
            return

        kv_prec = str(session_cfg.get("kv_precision") or msg.get("kv_precision", "f16"))

        raw_sec = session_cfg.get("security")
        if raw_sec is not None and not isinstance(raw_sec, dict):
            await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": "'security' must be an object"})
            return
        sec_cfg = dict(raw_sec or {})
        sec_mode = str(sec_cfg.get("mode", "none")).strip().lower()
        if sec_mode not in ("none", "strict"):
            await self._send_json(
                head.ws, {"type": "PIPELINE_ERROR", "error": f"Invalid security.mode '{sec_mode}'"}
            )
            return

        sig_alg_str = str(sec_cfg.get("sig_alg", "ed448")).strip().lower()
        if sec_mode == "strict":
            try:
                sig_alg_id = parse_sig_alg(sig_alg_str)
                sig_alg_str = sig_alg_name(sig_alg_id)
                if sig_alg_str == "ml-dsa-44":
                    raise ValueError("ml-dsa-44 is reserved and not yet active")
            except ValueError as exc:
                await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": str(exc)})
                return
            sec_cfg["sig_alg"] = sig_alg_str
            session_cfg["security"] = sec_cfg

        # Wait briefly if user starts Head before Worker finishes booting
        deadline = time.monotonic() + wait_timeout
        eligible: List[ConnectedNode] = []
        while True:
            self._prune_stale_nodes()
            eligible = [
                n
                for n in self._nodes.values()
                if model_id in n.available_models
                and (n.node_id == head_id or n.state == "IDLE")
                and (sec_mode != "strict" or sig_alg_str in n.pubkeys)
            ]
            if head in eligible and len(eligible) >= min_nodes:
                break
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.25)

        if head not in eligible:
            err_msg = (
                f"Head node {head_id} lacks model '{model_id}' or valid '{sig_alg_str}' pubkey"
                if sec_mode == "strict"
                else f"Head node {head_id} does not advertise model '{model_id}'"
            )
            await self._send_json(head.ws, {"type": "PIPELINE_ERROR", "error": err_msg})
            return

        if len(eligible) < min_nodes:
            await self._send_json(
                head.ws,
                {
                    "type": "PIPELINE_ERROR",
                    "error": f"Only {len(eligible)} eligible node(s) have '{model_id}', but min_nodes={min_nodes} requested",
                },
            )
            return

        # Inspect model header via Head — Coordinator holds zero GGUF files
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
        d_model = int(inspect_resp.get("d_model", 0))
        if sec_mode == "strict" and d_model <= 0:
            await self._send_json(
                head.ws,
                {"type": "PIPELINE_ERROR", "error": "INSPECT_MODEL did not report valid d_model for strict mode"},
            )
            return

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

        # Full 128-bit UUID4 session_id (Flaw #13)
        session_id = f"sess-{uuid.uuid4().hex}"
        session = ActiveSession(
            session_id=session_id,
            head_node_id=head_id,
            model_id=model_id,
            d_model=d_model,
            n_layers=n_layers,
            requested_ctx_size=req_ctx,
            security_mode=sec_mode,
            sig_alg=sig_alg_str,
            stages=stages,
        )
        self._sessions[session_id] = session

        # Phase A: Push Master's session_config so all nodes initialize the same transport & security format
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
            self._sessions.pop(session_id, None)
            for st in stages:
                n = self._nodes.get(st.node_id)
                if n and n.session_id == session_id:
                    n.state = "IDLE"
                    n.session_id = ""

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

        full_peer_dir = {st.node_id: st.endpoint for st in stages}
        stages_roster = [
            {
                "node_id": st.node_id,
                "pubkey": self._nodes[st.node_id].pubkeys.get(sig_alg_str, "") if st.node_id in self._nodes else "",
                "layer_start": st.layer_start,
                "layer_end": st.layer_end,
                "is_head": st.is_head,
                "is_tail": st.is_tail,
            }
            for st in stages
        ]

        log.info(
            "Matchmaking session=%s model=%s (L=%d, d=%d, ctx=%d, kv=%s, transport=%s, security=%s/%s) across %d node(s):",
            session_id,
            model_id,
            n_layers,
            d_model,
            req_ctx,
            kv_prec,
            (session_cfg.get("communicator") or {}).get("transport", "default"),
            sec_mode,
            sig_alg_str if sec_mode == "strict" else "none",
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

        # Phase B: Assign stages in parallel with least-privilege peer_directory & full stages roster
        async def assign_one(st: PlannedStage) -> Dict[str, Any]:
            node = self._nodes[st.node_id]
            adj_ids = {st.prev_node_id, st.next_node_id}
            if st.is_tail:
                adj_ids.add(st.head_node_id)
            least_priv_dir = {nid: full_peer_dir[nid] for nid in adj_ids if nid in full_peer_dir}
            payload = {
                "type": "ASSIGN_STAGE",
                "session_id": session_id,
                "model_id": model_id,
                "d_model": d_model,
                "n_layers": n_layers,
                "sig_alg": sig_alg_str,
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
                "peer_directory": least_priv_dir,
                "stages": stages_roster,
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

    async def _on_session_broadcast(self, ws_node_id: str, msg: Dict[str, Any], action: str) -> None:
        session_id = str(msg.get("session_id", ""))
        req_id = msg.get("request_id", "")
        session = self._sessions.get(session_id)
        if not session:
            return
        if ws_node_id != session.head_node_id:
            log.warning(
                "Rejected unauthorized %s for session=%s from ws='%s' (expected head='%s')",
                action,
                session_id,
                ws_node_id,
                session.head_node_id,
            )
            return

        if action == "UNLOAD_STAGE":
            session.aborted = True
            head_node = self._nodes.get(session.head_node_id)
            if head_node:
                head_node.state = "IDLE"
                head_node.session_id = ""

        extra_fields: Dict[str, Any] = {}
        if action == "RESET_SESSION" and "min_next_turn_id" in msg:
            try:
                min_turn = int(msg["min_next_turn_id"])
                if min_turn >= 0:
                    extra_fields["min_next_turn_id"] = min_turn
            except (TypeError, ValueError):
                pass

        # Exclude Head for both UNLOAD_STAGE and RESET_SESSION: Head owns its own local
        # reset/teardown on its main thread and hb_thread must never mutate reasoning_/responding_.
        target_stages = (
            [st for st in session.stages if st.node_id != session.head_node_id]
            if action in ("UNLOAD_STAGE", "RESET_SESSION")
            else list(session.stages)
        )

        async def send_one(st: PlannedStage) -> Dict[str, Any]:
            node = self._nodes.get(st.node_id)
            if not node:
                return {"ok": False, "error": "node offline"}
            if action == "UNLOAD_STAGE":
                node.state = "IDLE"
                node.session_id = ""
            payload = {"type": action, "session_id": session_id, **extra_fields}
            return await self._rpc(node, payload, timeout=30.0)

        resps = await asyncio.gather(*(send_one(st) for st in target_stages), return_exceptions=True)
        head = self._nodes.get(session.head_node_id)
        if head and req_id:
            ok = all(isinstance(r, dict) and r.get("ok", False) for r in resps)
            await self._send_json(
                head.ws,
                {"type": f"{action}_ACK", "request_id": req_id, "session_id": session_id, "ok": ok},
            )
        if action == "UNLOAD_STAGE":
            self._sessions.pop(session_id, None)


async def run_server(host: str, port: int, stale_timeout: float, heartbeat_interval: float) -> None:
    coord = CoordinatorServer(stale_timeout_sec=stale_timeout, heartbeat_interval_sec=heartbeat_interval)
    log.info("Listening on ws://%s:%d (stale_timeout=%.1fs)", host, port, stale_timeout)
    async with websockets.serve(
        coord.handle_ws,
        host,
        port,
        max_size=32 * 1024 * 1024,
        ping_interval=None,
        ping_timeout=None,
    ):
        await asyncio.Future()


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenGP Distributed Coordinator (WebSocket Control Plane)")
    parser.add_argument("--host", default="0.0.0.0", help="Bind IP (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="Listen port (default: 8765)")
    parser.add_argument("--stale-timeout", type=float, default=600.0, help="Worker heartbeat timeout in seconds")
    parser.add_argument("--heartbeat-interval", type=float, default=5.0, help="Requested worker heartbeat interval")
    args = parser.parse_args()
    try:
        asyncio.run(run_server(args.host, args.port, args.stale_timeout, args.heartbeat_interval))
    except KeyboardInterrupt:
        log.info("Shutting down Coordinator.")


if __name__ == "__main__":
    main()
