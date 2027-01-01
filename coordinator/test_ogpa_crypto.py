#!/usr/bin/env python3
"""Unit tests for OGPA v2 Rev 4 golden vectors, negative vectors, and V1-V7 predicates."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils

import ogpa_crypto as oc


def test_section_8_1_positive_golden_vectors() -> None:
    seeds = {
        "head": bytes.fromhex(
            "6c82a562cb808d10d632be89c8513ebf6c929f34ddfa8c9f63c9960ef6e348a3"
            "528c8a3fcc2f044e39a3fc5b94492f8f032e7549a20098f95b"
        ),
        "node-01": bytes.fromhex(
            "c4eab05d357007c632f3dbb48489924d552b08fe0c353a0d4a1f00acda2c463a"
            "fbea67c5e8d2877c5e3bc397a659949ef8021e954e0a12274e"
        ),
        "node-02": bytes.fromhex(
            "cd23d24f714274e744343237b93290f511f6425f98e64459ff203e8985083ffd"
            "616305de868a0c534702f40b50d60f47b78c7d416a5e474208"
        ),
    }
    sks = {}
    pks = {}
    for k, seed in seeds.items():
        sk, pk = oc.keypair_from_seed(oc.SIG_ALG_ED448, seed)
        assert oc.validate_public_key(oc.SIG_ALG_ED448, pk), f"pk validation failed for {k}"
        sks[k] = sk
        pks[k] = pk

    assert pks["head"].hex() == (
        "5fd7449b59b461fd2ce787ec616ad46a1da1342485a70e1f8a0ea75d80e96778"
        "edf124769b46c7061bd6783df1e50f6cd1fa1abeafe8256180"
    )
    assert pks["node-01"].hex() == (
        "43ba28f430cdff456ae531545f7ecd0ac834a55d9358c0372bfa0c6c6798c086"
        "6aea01eb00742802b8438ea4cb82169c235160627b4c3a9480"
    )
    assert pks["node-02"].hex() == (
        "c06e5addef21ab27e887eac27b55afac648f0e18254d2a34d7ac8c417376eca2"
        "b2aaaacb46b7916623cc19a1d05a2dfcf69ad4cecd94338f80"
    )

    assert oc.fnv1a_64("sess-golden-ogpa-v2") == 0x875DF589EA1ED092

    stages = (
        oc.StageRosterEntry("head", pks["head"], 0, 8, True, False),
        oc.StageRosterEntry("node-01", pks["node-01"], 8, 16, False, False),
        oc.StageRosterEntry("node-02", pks["node-02"], 16, 24, False, True),
    )
    sess_hash = oc.compute_session_ctx_hash(
        oc.SIG_ALG_ED448,
        "sess-golden-ogpa-v2",
        "qwen2-0_5b.gguf",
        896,
        24,
        512,
        oc.WIRE_DTYPE_FP16,
        oc.WIRE_DTYPE_FP32,
        stages,
    )
    assert sess_hash.hex() == (
        "de13594687f7283f1f23d33e1aa1f2518311ca182deb1678c1f93126542a7573"
        "71e96544081bff2f22cce113df23ce6c"
    )

    pos_hash = oc.compute_pos_ids_hash([0, 1, 2, 3])
    assert pos_hash.hex() == (
        "004604894bea38d959600db829f6e34fefdf09fd271c0184b0dfa4e35615282b"
        "fea7818484c46c468ef390126c7d92f0"
    )

    m_step = oc.compute_m_step(sess_hash, 0, 0, 4, 896, pos_hash)
    assert m_step.hex() == (
        "1fce5f20e067daef2b215ab6ab870539f73d8c3cd077d0e77f13b2901dfabaaa"
        "b6a46cfaa611fbcd7ae6efa501b83228"
    )

    sig_head = oc.sign_digest(oc.SIG_ALG_ED448, sks["head"], m_step)
    assert sig_head.hex() == (
        "a1b242f3e962d89c3959431a77670b05c515bf47128f8e7b00581e6503df91c9"
        "25c1e33dbcdd75ee5cfd04666bbef85880f13a4c90f50f3c806fe12c1d90e141"
        "d920ac2a36c847b7993195b9f75396c150a8be9639bfeaea4edce51dccc00d2d"
        "3879b82e64cf7ed7fe80ff6f1a3ec17d2c00"
    )
    assert oc.verify_digest(oc.SIG_ALG_ED448, pks["head"], m_step, sig_head)

    payload = b"\x00\x3c" * (4 * 896)
    pay_hash = oc.compute_payload_hash(payload)
    assert pay_hash.hex() == (
        "2a12e3bd054de8b4c0df4dc7d549962efbaff960386ce9d3cfa02ccc530edc6b"
        "4de2e1d2c1bfe24b7fb3aa752211280c"
    )

    m_hop = oc.compute_m_hop(
        sess_hash,
        "head",
        "node-01",
        oc.WIRE_MSG_ACT_INTERMEDIATE,
        oc.WIRE_DTYPE_FP16,
        0,
        oc.SIG_ALG_ED448,
        0,
        0,
        4,
        896,
        8,
        4,
        len(payload),
        4,
        pos_hash,
        pay_hash,
        pos_hash,
        sig_head,
    )
    assert m_hop.hex() == (
        "5ac10aa0ad7c1a087c847baecd88e3d63e5f4d537e675af7788c72e173a89fb6"
        "4e51b78dab7aa3d15f742c34c846901c"
    )

    sig_sender = oc.sign_digest(oc.SIG_ALG_ED448, sks["head"], m_hop)
    assert sig_sender.hex() == (
        "80a15a40dca33d35129e890ea2afd5f82be00afa2693edf5c211d5872b793578"
        "5e553e749c54a3c0fc4c2e24a7c982eb2738f0e1c672a71480e1e3d6f3e897da"
        "f1ace79ae811e14ec8e4e1032fc99bf94dab3cb72a19c10291ff8625db6243c2"
        "7c451b28a95a5cdcd0660dfba9d12deb3500"
    )
    assert oc.verify_digest(oc.SIG_ALG_ED448, pks["head"], m_hop, sig_sender)

    # Header round-trip & V1-V7 compliance
    hdr = oc.OgpaV2Header(
        msg_type=oc.WIRE_MSG_ACT_INTERMEDIATE,
        dtype=oc.WIRE_DTYPE_FP16,
        flags=0,
        session_id_hash=oc.fnv1a_64("sess-golden-ogpa-v2"),
        step_id=0,
        n_tokens=4,
        d_model=896,
        next_layer=8,
        n_pos=4,
        payload_bytes=len(payload),
        turn_id=0,
        cert_n_tokens=4,
        sig_alg=oc.SIG_ALG_ED448,
        sig_len=114,
        cert_pos_ids_hash=pos_hash,
        sig_head=sig_head,
        sig_sender=sig_sender,
    )
    raw = oc.serialize_ogpa_v2_header(hdr)
    assert len(raw) == 332
    parsed = oc.parse_ogpa_v2_header(raw)
    assert parsed == hdr

    ctx = oc.SessionSecurityContext(
        sig_alg=oc.SIG_ALG_ED448,
        session_id="sess-golden-ogpa-v2",
        model_id="qwen2-0_5b.gguf",
        d_model=896,
        n_layers=24,
        requested_ctx_size=512,
        inter_dtype=oc.WIRE_DTYPE_FP16,
        final_dtype=oc.WIRE_DTYPE_FP32,
        stages=stages,
        session_ctx_hash=sess_hash,
    )
    assert oc.evaluate_v1_v7(ctx, hdr, "head", "node-01", pos_hash) == []

    # Mutate n_tokens -> must fail V1 + V5
    bad_hdr = oc.OgpaV2Header(**{**hdr.__dict__, "n_tokens": 100})
    v = oc.evaluate_v1_v7(ctx, bad_hdr, "head", "node-01", pos_hash)
    assert "V1" in v and "V5" in v


def test_section_8_2_negative_vectors() -> None:
    m_step = bytes.fromhex(
        "1fce5f20e067daef2b215ab6ab870539f73d8c3cd077d0e77f13b2901dfabaaa"
        "b6a46cfaa611fbcd7ae6efa501b83228"
    )
    pk_head = bytes.fromhex(
        "5fd7449b59b461fd2ce787ec616ad46a1da1342485a70e1f8a0ea75d80e96778"
        "edf124769b46c7061bd6783df1e50f6cd1fa1abeafe8256180"
    )

    # 1. All 4 Edwards448 small-order pubkeys + S=0 forgery
    for pk in oc.ED448_SMALL_ORDER_KEYS:
        assert not oc.validate_public_key(oc.SIG_ALG_ED448, pk)
        assert not oc.verify_digest(oc.SIG_ALG_ED448, pk, m_step, pk + b"\x00" * 57)

    # 2. Off-curve y=2 & non-canonical y=p_448
    off_curve_448 = bytes.fromhex("02" + "00" * 56)
    y_eq_p_448 = bytes.fromhex("ff" * 28 + "fe" + "ff" * 27 + "00")
    assert not oc.validate_public_key(oc.SIG_ALG_ED448, off_curve_448)
    assert not oc.validate_public_key(oc.SIG_ALG_ED448, y_eq_p_448)

    # 3. Non-canonical S = L_448
    sig_bad_s = bytes.fromhex(
        "a1b242f3e962d89c3959431a77670b05c515bf47128f8e7b00581e6503df91c9"
        "25c1e33dbcdd75ee5cfd04666bbef85880f13a4c90f50f3c80"
        "f34458ab92c27823558fc58d72c26c219036d6ae49db4ec4e923ca7c"
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffff3f00"
    )
    assert not oc.verify_digest(oc.SIG_ALG_ED448, pk_head, m_step, sig_bad_s)

    # 4. All 8 Ed25519 small-order pubkeys + off-curve y=2 + S=0 forgery
    for pk in oc.ED25519_SMALL_ORDER_KEYS:
        assert not oc.validate_public_key(oc.SIG_ALG_ED25519, pk)
        assert not oc.verify_digest(oc.SIG_ALG_ED25519, pk, m_step, pk + b"\x00" * 32)
    assert not oc.validate_public_key(oc.SIG_ALG_ED25519, bytes.fromhex("02" + "00" * 31))

    # 5. ECDSA-P384 low-s pass & high-s reject
    sk_p, pk_p = oc.generate_keypair(oc.SIG_ALG_ECDSA_P384)
    assert oc.validate_public_key(oc.SIG_ALG_ECDSA_P384, pk_p)
    sig_low = oc.sign_digest(oc.SIG_ALG_ECDSA_P384, sk_p, m_step)
    assert len(sig_low) == 96
    assert oc.verify_digest(oc.SIG_ALG_ECDSA_P384, pk_p, m_step, sig_low)
    r = int.from_bytes(sig_low[:48], "big")
    s_low = int.from_bytes(sig_low[48:], "big")
    assert s_low <= oc.HALF_N_P384
    sig_high = r.to_bytes(48, "big") + (oc.N_P384 - s_low).to_bytes(48, "big")
    # Confirm OpenSSL DER accepts high-s natively, yet ogpa_crypto rejects it
    pk_obj = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP384R1(), pk_p)
    pk_obj.verify(utils.encode_dss_signature(r, oc.N_P384 - s_low), m_step, ec.ECDSA(hashes.SHA384()))
    assert not oc.verify_digest(oc.SIG_ALG_ECDSA_P384, pk_p, m_step, sig_high)


def test_coordinator_control_plane_auth() -> None:
    import asyncio
    import json
    from coordinator import ActiveSession, CoordinatorServer
    from layer_planner import PlannedStage

    class FakeWS:
        def __init__(self) -> None:
            self.sent: list[dict] = []

        async def send(self, text: str) -> None:
            self.sent.append(json.loads(text))

    async def _run() -> None:
        coord = CoordinatorServer()
        _, pk1 = oc.generate_keypair(oc.SIG_ALG_ED448)
        _, pk2 = oc.generate_keypair(oc.SIG_ALG_ED448)

        ws1, ws2, ws_evil = FakeWS(), FakeWS(), FakeWS()

        # 1. Valid REGISTER
        nid1 = await coord._on_register(ws1, {"node_id": "node-01", "sig_alg": "ed448", "pubkey": pk1.hex()})
        assert nid1 == "node-01" and ws1.sent[-1]["type"] == "REGISTER_OK"

        # 2. Active node_id overwrite rejected
        nid_dup = await coord._on_register(ws_evil, {"node_id": "node-01", "sig_alg": "ed448", "pubkey": pk2.hex()})
        assert nid_dup is None and ws_evil.sent[-1]["type"] == "REGISTER_ERROR"
        assert coord._nodes["node-01"].ws is ws1 and coord._nodes["node-01"].pubkeys["ed448"] == pk1.hex()

        # 3. Small-order Ed448 pubkey rejected at REGISTER
        bad_pk = "00" * 56 + "80"  # (1, 0)
        nid_bad = await coord._on_register(ws_evil, {"node_id": "node-99", "sig_alg": "ed448", "pubkey": bad_pk})
        assert nid_bad is None and ws_evil.sent[-1]["type"] == "REGISTER_ERROR"
        assert "node-99" not in coord._nodes

        # 4. Valid worker 2 registers
        nid2 = await coord._on_register(ws2, {"node_id": "node-02", "sig_alg": "ed448", "pubkey": pk2.hex()})
        assert nid2 == "node-02"

        # 5. Spoofed HEARTBEAT from node-02 claiming node-01 BUSY is ignored
        await coord._on_heartbeat("node-02", {"node_id": "node-01", "state": "BUSY"})
        assert coord._nodes["node-01"].state == "IDLE"

        # 6. Unauthorized worker UNLOAD_STAGE / RESET_SESSION rejected
        st1 = PlannedStage("node-01", "127.0.0.1:9001", 0, 12, True, False, False, "node-02", "node-02", "node-01", 1.0)
        st2 = PlannedStage("node-02", "127.0.0.1:9002", 12, 24, False, True, True, "node-01", "node-01", "node-01", 1.0)
        coord._sessions["sess-test"] = ActiveSession(
            session_id="sess-test",
            head_node_id="node-01",
            model_id="m.gguf",
            d_model=896,
            n_layers=24,
            requested_ctx_size=512,
            security_mode="strict",
            sig_alg="ed448",
            stages=[st1, st2],
        )
        await coord._on_session_broadcast("node-02", {"session_id": "sess-test"}, "UNLOAD_STAGE")
        assert "sess-test" in coord._sessions and not coord._sessions["sess-test"].aborted
        await coord._on_session_broadcast("node-02", {"session_id": "sess-test"}, "RESET_SESSION")
        assert len(ws1.sent) == 1  # only REGISTER_OK, no RESET_SESSION forwarded

        # 7. Disconnect immediately cancels pending _rpc futures
        rpc_task = asyncio.create_task(coord._rpc(coord._nodes["node-02"], {"type": "PROBE_STEP"}, timeout=60.0))
        await asyncio.sleep(0.01)
        coord._fail_pending_for_node("node-02", "Node node-02 disconnected")
        try:
            await rpc_task
            raise AssertionError("_rpc should have failed immediately on disconnect")
        except ConnectionError:
            pass

        # 8. HEARTBEAT(state="IDLE", session_id="") cannot overwrite ASSIGNED state
        coord._nodes["node-02"].state = "ASSIGNED"
        coord._nodes["node-02"].session_id = "sess-test"
        await coord._on_heartbeat(
            "node-02",
            {"node_id": "node-02", "state": "IDLE", "session_id": "", "vram_used_bytes": 123456},
        )
        assert coord._nodes["node-02"].state == "ASSIGNED"
        assert coord._nodes["node-02"].session_id == "sess-test"
        assert coord._nodes["node-02"].vram_used_bytes == 123456
        # Bad vram_used_bytes type is safely ignored
        await coord._on_heartbeat("node-02", {"node_id": "node-02", "vram_used_bytes": "not-an-int"})
        assert coord._nodes["node-02"].vram_used_bytes == 123456

        # 9. Head RESET_SESSION broadcasts ONLY to workers, never back to Head
        ws1_before = len(ws1.sent)
        ws2_before = len(ws2.sent)
        reset_task = asyncio.create_task(
            coord._on_session_broadcast(
                "node-01",
                {"session_id": "sess-test", "request_id": "req-r1", "min_next_turn_id": 2},
                "RESET_SESSION",
            )
        )
        await asyncio.sleep(0.02)
        assert len(ws1.sent) == ws1_before, "RESET_SESSION must NOT be echoed back to Head"
        assert len(ws2.sent) == ws2_before + 1 and ws2.sent[-1]["type"] == "RESET_SESSION"
        assert ws2.sent[-1]["min_next_turn_id"] == 2
        # Complete worker RPC cleanly
        rid_w2 = ws2.sent[-1]["request_id"]
        entry = coord._pending.get(rid_w2)
        assert entry is not None and entry[0] == "node-02"
        entry[1].set_result({"ok": True})
        await reset_task
        assert ws1.sent[-1]["type"] == "RESET_SESSION_ACK" and ws1.sent[-1]["ok"] is True

        # 10. Malformed REGISTER fields (NaN / bad types) rejected cleanly with REGISTER_ERROR
        for bad_reg in (
            {"node_id": "node-bad1", "sig_alg": "ed448", "pubkey": pk1.hex(), "contribution_pct": float("nan")},
            {"node_id": "node-bad2", "sig_alg": "ed448", "pubkey": pk1.hex(), "contribution_pct": "oops"},
            {"node_id": "node-bad3", "sig_alg": "ed448", "pubkey": pk1.hex(), "hardware": [1, 2]},
        ):
            nid_err = await coord._on_register(ws_evil, bad_reg)
            assert nid_err is None and ws_evil.sent[-1]["type"] == "REGISTER_ERROR"

        # 11. Malformed INFERENCE_REQUEST field types return PIPELINE_ERROR cleanly
        for bad_req in (
            {"model_id": "m.gguf", "requested_ctx_size": "abc"},
            {"model_id": "m.gguf", "session_config": [1, 2]},
            {"model_id": "m.gguf", "wait_timeout_sec": float("nan")},
            {"model_id": "m.gguf", "session_config": {"security": "strict"}},
        ):
            await coord._on_inference_request("node-01", bad_req)
            assert ws1.sent[-1]["type"] == "PIPELINE_ERROR"

    asyncio.run(_run())


if __name__ == "__main__":
    test_section_8_1_positive_golden_vectors()
    test_section_8_2_negative_vectors()
    test_coordinator_control_plane_auth()
    print("[PASS] coordinator/test_ogpa_crypto.py: all Section 8.1, 8.2 & Coordinator auth tests passed!")
