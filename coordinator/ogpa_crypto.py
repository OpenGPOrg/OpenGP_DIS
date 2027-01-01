from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, ed448, utils

# ---------------------------------------------------------------------------
# OGPA v2 Algorithm Identifiers & Constants (Revision 4)
# ---------------------------------------------------------------------------

OGPA_MAGIC = 0x4150474F  # "OGPA" little-endian
OGPA_V1_HEADER_SIZE = 40
OGPA_V2_PREAMBLE_SIZE = 104  # 40 B base + 64 B auth preamble before sig_head

WIRE_MSG_ACT_INTERMEDIATE = 1
WIRE_MSG_ACT_FINAL_HIDDEN = 2

WIRE_DTYPE_FP32 = 0
WIRE_DTYPE_FP16 = 1

SIG_ALG_ED448 = 1
SIG_ALG_ECDSA_P384 = 2
SIG_ALG_ED25519 = 3
SIG_ALG_ML_DSA_44 = 4  # Reserved FIPS 204 PQC slot

_ALG_NAME_TO_ID: Dict[str, int] = {
    "ed448": SIG_ALG_ED448,
    "ecdsa-p384": SIG_ALG_ECDSA_P384,
    "ecdsa_p384": SIG_ALG_ECDSA_P384,
    "p384": SIG_ALG_ECDSA_P384,
    "ed25519": SIG_ALG_ED25519,
    "ml-dsa-44": SIG_ALG_ML_DSA_44,
}

_ALG_ID_TO_NAME: Dict[int, str] = {
    SIG_ALG_ED448: "ed448",
    SIG_ALG_ECDSA_P384: "ecdsa-p384",
    SIG_ALG_ED25519: "ed25519",
    SIG_ALG_ML_DSA_44: "ml-dsa-44",
}

_PK_LENS: Dict[int, int] = {
    SIG_ALG_ED448: 57,
    SIG_ALG_ECDSA_P384: 49,
    SIG_ALG_ED25519: 32,
    SIG_ALG_ML_DSA_44: 1312,
}

_SIG_LENS: Dict[int, int] = {
    SIG_ALG_ED448: 114,
    SIG_ALG_ECDSA_P384: 96,
    SIG_ALG_ED25519: 64,
    SIG_ALG_ML_DSA_44: 2420,
}

# Field / curve parameters for explicit public-key validation
P448 = (1 << 448) - (1 << 224) - 1
D448 = (-39081) % P448
L448 = (1 << 446) - 13818066809895115352007386748515426880336692474882178609894547503885

P25519 = (1 << 255) - 19
D25519 = (-121665 * pow(121666, -1, P25519)) % P25519
L25519 = (1 << 252) + 27742317777372353535851937790883648493

N_P384 = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
HALF_N_P384 = N_P384 // 2

ED448_SMALL_ORDER_KEYS = frozenset(
    bytes.fromhex(h)
    for h in (
        "01" + "00" * 56,  # (0, 1)
        "fe" + "ff" * 27 + "fe" + "ff" * 27 + "00",  # (0, -1)
        "00" * 56 + "80",  # (1, 0)
        "00" * 57,  # (-1, 0)
    )
)

ED25519_SMALL_ORDER_KEYS = frozenset(
    bytes.fromhex(h)
    for h in (
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000000000000000000000000080",
        "0100000000000000000000000000000000000000000000000000000000000000",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
    )
)

SHA384_EMPTY = hashlib.sha384(b"").digest()


def parse_sig_alg(val: object) -> int:
    if isinstance(val, int) and val in _ALG_ID_TO_NAME:
        return val
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _ALG_NAME_TO_ID:
            return _ALG_NAME_TO_ID[key]
    raise ValueError(f"Unsupported sig_alg: {val!r}")


def sig_alg_name(alg_id: int) -> str:
    if alg_id not in _ALG_ID_TO_NAME:
        raise ValueError(f"Unknown sig_alg id: {alg_id}")
    return _ALG_ID_TO_NAME[alg_id]


def canonical_pk_len(alg_id: int) -> int:
    if alg_id not in _PK_LENS:
        raise ValueError(f"Unknown sig_alg id: {alg_id}")
    return _PK_LENS[alg_id]


def canonical_sig_len(alg_id: int) -> int:
    if alg_id not in _SIG_LENS:
        raise ValueError(f"Unknown sig_alg id: {alg_id}")
    return _SIG_LENS[alg_id]


def dtype_size(dtype: int) -> int:
    if dtype == WIRE_DTYPE_FP16:
        return 2
    if dtype == WIRE_DTYPE_FP32:
        return 4
    return 0


def fnv1a_64(text: str) -> int:
    h = 14695981039346656037
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def sha384(data: bytes) -> bytes:
    return hashlib.sha384(data).digest()


def _lp_bytes(b: bytes) -> bytes:
    if len(b) > 0xFFFF:
        raise ValueError("Length-prefixed field exceeds uint16")
    return struct.pack("<H", len(b)) + b


def _lp_str(s: str) -> bytes:
    return _lp_bytes(s.encode("utf-8"))


# ---------------------------------------------------------------------------
# Public-Key Validation, Keygen, Sign, and Verify (Rev 4 §3.2)
# ---------------------------------------------------------------------------

def validate_public_key(alg_id: int, pk: bytes) -> bool:
    if not isinstance(pk, (bytes, bytearray)):
        return False
    pk = bytes(pk)

    if alg_id == SIG_ALG_ED448:
        if len(pk) != 57:
            return False
        if (pk[56] & 0x7F) != 0:
            return False
        sign = (pk[56] >> 7) & 1
        y = int.from_bytes(pk[:56], "little")
        if y >= P448:
            return False
        if pk in ED448_SMALL_ORDER_KEYS:
            return False
        if (y == 1 or y == P448 - 1) and sign == 1:
            return False
        y2 = (y * y) % P448
        denom = (D448 * y2 - 1) % P448
        if denom == 0:
            return False
        u = ((y2 - 1) * pow(denom, -1, P448)) % P448
        if u != 0 and pow(u, (P448 - 1) // 2, P448) != 1:
            return False
        return True

    if alg_id == SIG_ALG_ECDSA_P384:
        if len(pk) != 49 or pk[0] not in (0x02, 0x03):
            return False
        try:
            ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP384R1(), pk)
            return True
        except Exception:
            return False

    if alg_id == SIG_ALG_ED25519:
        if len(pk) != 32:
            return False
        n = int.from_bytes(pk, "little")
        sign = (n >> 255) & 1
        y = n & ((1 << 255) - 1)
        if y >= P25519:
            return False
        if pk in ED25519_SMALL_ORDER_KEYS:
            return False
        if (y == 1 or y == P25519 - 1) and sign == 1:
            return False
        y2 = (y * y) % P25519
        denom = (D25519 * y2 + 1) % P25519
        if denom == 0:
            return False
        u = ((y2 - 1) * pow(denom, -1, P25519)) % P25519
        if u != 0 and pow(u, (P25519 - 1) // 2, P25519) != 1:
            return False
        return True

    return False


def generate_keypair(alg_id: int) -> Tuple[object, bytes]:
    if alg_id == SIG_ALG_ED448:
        sk = ed448.Ed448PrivateKey.generate()
        return sk, sk.public_key().public_bytes_raw()
    if alg_id == SIG_ALG_ECDSA_P384:
        sk = ec.generate_private_key(ec.SECP384R1())
        pk = sk.public_key().public_bytes(
            serialization.Encoding.X962,
            serialization.PublicFormat.CompressedPoint,
        )
        return sk, pk
    if alg_id == SIG_ALG_ED25519:
        sk = ed25519.Ed25519PrivateKey.generate()
        return sk, sk.public_key().public_bytes_raw()
    raise ValueError(f"Keygen not supported for sig_alg={alg_id}")


def keypair_from_seed(alg_id: int, seed: bytes) -> Tuple[object, bytes]:
    if alg_id == SIG_ALG_ED448:
        sk = ed448.Ed448PrivateKey.from_private_bytes(seed)
        return sk, sk.public_key().public_bytes_raw()
    if alg_id == SIG_ALG_ED25519:
        sk = ed25519.Ed25519PrivateKey.from_private_bytes(seed)
        return sk, sk.public_key().public_bytes_raw()
    raise ValueError(f"Seed key derivation not supported for sig_alg={alg_id}")


def sign_digest(alg_id: int, sk: object, digest48: bytes) -> bytes:
    if len(digest48) != 48:
        raise ValueError("Transcript digest must be 48 bytes (SHA-384)")
    if alg_id == SIG_ALG_ED448:
        return sk.sign(digest48)  # type: ignore[attr-defined]
    if alg_id == SIG_ALG_ED25519:
        return sk.sign(digest48)  # type: ignore[attr-defined]
    if alg_id == SIG_ALG_ECDSA_P384:
        der = sk.sign(digest48, ec.ECDSA(hashes.SHA384()))  # type: ignore[attr-defined]
        r, s = utils.decode_dss_signature(der)
        if s > HALF_N_P384:
            s = N_P384 - s
        return r.to_bytes(48, "big") + s.to_bytes(48, "big")
    raise ValueError(f"Unsupported sig_alg={alg_id}")


def verify_digest(alg_id: int, pk_bytes: bytes, digest48: bytes, sig: bytes) -> bool:
    if len(digest48) != 48:
        return False
    if not validate_public_key(alg_id, pk_bytes):
        return False
    try:
        if len(sig) != canonical_sig_len(alg_id):
            return False
    except ValueError:
        return False

    try:
        if alg_id == SIG_ALG_ED448:
            ed448.Ed448PublicKey.from_public_bytes(pk_bytes).verify(sig, digest48)
            return True
        if alg_id == SIG_ALG_ED25519:
            ed25519.Ed25519PublicKey.from_public_bytes(pk_bytes).verify(sig, digest48)
            return True
        if alg_id == SIG_ALG_ECDSA_P384:
            r = int.from_bytes(sig[:48], "big")
            s = int.from_bytes(sig[48:], "big")
            if not (1 <= r < N_P384 and 1 <= s <= HALF_N_P384):
                return False
            der = utils.encode_dss_signature(r, s)
            pk = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP384R1(), pk_bytes)
            pk.verify(der, digest48, ec.ECDSA(hashes.SHA384()))
            return True
    except (InvalidSignature, ValueError):
        return False
    return False


# ---------------------------------------------------------------------------
# Canonical Transcripts (Rev 4 §4.3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StageRosterEntry:
    node_id: str
    pubkey: bytes
    layer_start: int
    layer_end: int
    is_head: bool
    is_tail: bool


@dataclass(frozen=True)
class SessionSecurityContext:
    sig_alg: int
    session_id: str
    model_id: str
    d_model: int
    n_layers: int
    requested_ctx_size: int
    inter_dtype: int
    final_dtype: int
    stages: Tuple[StageRosterEntry, ...]
    session_ctx_hash: bytes

    def stage_by_id(self, node_id: str) -> Optional[StageRosterEntry]:
        for st in self.stages:
            if st.node_id == node_id:
                return st
        return None

    def head_stage(self) -> StageRosterEntry:
        for st in self.stages:
            if st.is_head:
                return st
        raise ValueError("No head stage in roster")

    def expected_receiver(self, sender_id: str) -> Optional[str]:
        n = len(self.stages)
        for i, st in enumerate(self.stages):
            if st.node_id == sender_id:
                return self.stages[(i + 1) % n].node_id
        return None


def compute_session_ctx_hash(
    sig_alg: int,
    session_id: str,
    model_id: str,
    d_model: int,
    n_layers: int,
    requested_ctx_size: int,
    inter_dtype: int,
    final_dtype: int,
    stages: Sequence[StageRosterEntry],
) -> bytes:
    parts = [
        b"OGPA-SESSION-V2",
        struct.pack("<B", sig_alg),
        _lp_str(session_id),
        _lp_str(model_id),
        struct.pack("<IIIBBI", d_model, n_layers, requested_ctx_size, inter_dtype, final_dtype, len(stages)),
    ]
    for st in stages:
        role_flags = (1 if st.is_head else 0) | (2 if st.is_tail else 0)
        parts.append(_lp_str(st.node_id))
        parts.append(_lp_bytes(st.pubkey))
        parts.append(struct.pack("<IIB", st.layer_start, st.layer_end, role_flags))
    return sha384(b"".join(parts))


def compute_pos_ids_hash(pos_ids: Sequence[int]) -> bytes:
    if not pos_ids:
        return SHA384_EMPTY
    return sha384(struct.pack(f"<{len(pos_ids)}i", *pos_ids))


def compute_payload_hash(payload: bytes) -> bytes:
    return sha384(payload)


def compute_m_step(
    session_ctx_hash: bytes,
    turn_id: int,
    step_id: int,
    cert_n_tokens: int,
    d_model: int,
    cert_pos_ids_hash: bytes,
) -> bytes:
    return sha384(
        b"OGPA-STEP-V2"
        + session_ctx_hash
        + struct.pack("<IIII", turn_id, step_id, cert_n_tokens, d_model)
        + cert_pos_ids_hash
    )


def compute_m_hop(
    session_ctx_hash: bytes,
    sender_id: str,
    receiver_id: str,
    msg_type: int,
    dtype: int,
    flags: int,
    sig_alg: int,
    turn_id: int,
    step_id: int,
    n_tokens: int,
    d_model: int,
    next_layer: int,
    n_pos: int,
    payload_bytes: int,
    cert_n_tokens: int,
    actual_pos_hash: bytes,
    payload_hash: bytes,
    cert_pos_ids_hash: bytes,
    sig_head: bytes,
) -> bytes:
    return sha384(
        b"OGPA-HOP-V2"
        + session_ctx_hash
        + _lp_str(sender_id)
        + _lp_str(receiver_id)
        + struct.pack(
            "<BBBBIIIIIIII",
            msg_type,
            dtype,
            flags,
            sig_alg,
            turn_id,
            step_id,
            n_tokens,
            d_model,
            next_layer,
            n_pos,
            payload_bytes,
            cert_n_tokens,
        )
        + actual_pos_hash
        + payload_hash
        + cert_pos_ids_hash
        + _lp_bytes(sig_head)
    )


def compute_m_hello(
    session_ctx_hash: bytes,
    sender_id: str,
    receiver_id: str,
    n_srv: bytes,
) -> bytes:
    if len(n_srv) != 32:
        raise ValueError("N_srv must be 32 bytes")
    return sha384(
        b"OGPA-HELLO-V2"
        + session_ctx_hash
        + _lp_str(sender_id)
        + _lp_str(receiver_id)
        + n_srv
    )


def compute_m_report(
    session_ctx_hash: bytes,
    reporter_id: str,
    report_kind: str,
    canonical_body_bytes: bytes,
) -> bytes:
    return sha384(
        b"OGPA-REPORT-V2"
        + session_ctx_hash
        + _lp_str(reporter_id)
        + _lp_str(report_kind)
        + sha384(canonical_body_bytes)
    )


# ---------------------------------------------------------------------------
# OGPA v2 Binary Header Serialization & Stateless V1-V7 Predicates
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OgpaV2Header:
    msg_type: int
    dtype: int
    flags: int
    session_id_hash: int
    step_id: int
    n_tokens: int
    d_model: int
    next_layer: int
    n_pos: int
    payload_bytes: int
    turn_id: int
    cert_n_tokens: int
    sig_alg: int
    sig_len: int
    cert_pos_ids_hash: bytes
    sig_head: bytes
    sig_sender: bytes


def serialize_ogpa_v2_header(hdr: OgpaV2Header) -> bytes:
    if len(hdr.cert_pos_ids_hash) != 48:
        raise ValueError("cert_pos_ids_hash must be 48 bytes")
    if len(hdr.sig_head) != hdr.sig_len or len(hdr.sig_sender) != hdr.sig_len:
        raise ValueError("Signature length mismatch")
    preamble = struct.pack(
        "<IBBBBQIIIIIIIIBBHI",
        OGPA_MAGIC,
        2,
        hdr.msg_type,
        hdr.dtype,
        hdr.flags,
        hdr.session_id_hash,
        hdr.step_id,
        hdr.n_tokens,
        hdr.d_model,
        hdr.next_layer,
        hdr.n_pos,
        hdr.payload_bytes,
        hdr.turn_id,
        hdr.cert_n_tokens,
        hdr.sig_alg,
        0,
        hdr.sig_len,
        0,
    )
    assert len(preamble) == 56
    return preamble + hdr.cert_pos_ids_hash + hdr.sig_head + hdr.sig_sender


def parse_ogpa_v2_header(data: bytes) -> Optional[OgpaV2Header]:
    if len(data) < OGPA_V2_PREAMBLE_SIZE:
        return None
    (
        magic,
        version,
        msg_type,
        dtype,
        flags,
        session_id_hash,
        step_id,
        n_tokens,
        d_model,
        next_layer,
        n_pos,
        payload_bytes,
        turn_id,
        cert_n_tokens,
        sig_alg,
        reserved0,
        sig_len,
        reserved1,
    ) = struct.unpack_from("<IBBBBQIIIIIIIIBBHI", data, 0)
    if magic != OGPA_MAGIC or version != 2:
        return None
    if (flags & ~1) != 0 or reserved0 != 0 or reserved1 != 0:
        return None
    try:
        if sig_len != canonical_sig_len(sig_alg):
            return None
    except ValueError:
        return None
    total_hdr = OGPA_V2_PREAMBLE_SIZE + 2 * sig_len
    if len(data) < total_hdr:
        return None
    cert_pos_ids_hash = data[56:104]
    sig_head = data[104 : 104 + sig_len]
    sig_sender = data[104 + sig_len : total_hdr]
    return OgpaV2Header(
        msg_type=msg_type,
        dtype=dtype,
        flags=flags,
        session_id_hash=session_id_hash,
        step_id=step_id,
        n_tokens=n_tokens,
        d_model=d_model,
        next_layer=next_layer,
        n_pos=n_pos,
        payload_bytes=payload_bytes,
        turn_id=turn_id,
        cert_n_tokens=cert_n_tokens,
        sig_alg=sig_alg,
        sig_len=sig_len,
        cert_pos_ids_hash=cert_pos_ids_hash,
        sig_head=sig_head,
        sig_sender=sig_sender,
    )


def encode_commission_report_body(
    raw_header: bytes,
    actual_pos_hash: bytes,
    payload_hash: bytes,
    sender_id: str,
    receiver_id: str,
) -> bytes:
    if len(actual_pos_hash) != 48 or len(payload_hash) != 48:
        raise ValueError("Hashes must be 48 bytes")
    return raw_header + actual_pos_hash + payload_hash + _lp_str(sender_id) + _lp_str(receiver_id)


def encode_omission_report_body(
    turn_id: int,
    expected_step: int,
    prev_node_id: str,
    reason: str,
) -> bytes:
    return struct.pack("<II", turn_id, expected_step) + _lp_str(prev_node_id) + _lp_str(reason)


def evaluate_v1_v7(
    ctx: SessionSecurityContext,
    hdr: OgpaV2Header,
    sender_id: str,
    receiver_id: str,
    actual_pos_hash: bytes,
) -> List[str]:
    violations: List[str] = []
    sender = ctx.stage_by_id(sender_id)
    if sender is None:
        return ["V2"]
    head = ctx.head_stage()

    # V1: HeadStepCert validity and non-Tail token/pos match
    m_step = compute_m_step(
        ctx.session_ctx_hash,
        hdr.turn_id,
        hdr.step_id,
        hdr.cert_n_tokens,
        ctx.d_model,
        hdr.cert_pos_ids_hash,
    )
    head_sig_ok = verify_digest(ctx.sig_alg, head.pubkey, m_step, hdr.sig_head)
    if (not head_sig_ok) or (
        (not sender.is_tail)
        and (hdr.n_tokens != hdr.cert_n_tokens or actual_pos_hash != hdr.cert_pos_ids_hash)
    ):
        violations.append("V1")

    # V2: Receiver & message type
    exp_recv = ctx.expected_receiver(sender_id)
    if (
        receiver_id != exp_recv
        or (sender.is_tail and hdr.msg_type != WIRE_MSG_ACT_FINAL_HIDDEN)
        or ((not sender.is_tail) and hdr.msg_type != WIRE_MSG_ACT_INTERMEDIATE)
    ):
        violations.append("V2")

    # V3: Algorithm, signature length, dtype, and flags
    if (
        hdr.sig_alg != ctx.sig_alg
        or hdr.sig_len != canonical_sig_len(ctx.sig_alg)
        or (sender.is_tail and (hdr.dtype != ctx.final_dtype or hdr.flags != 1))
        or ((not sender.is_tail) and (hdr.dtype != ctx.inter_dtype or hdr.flags != 0))
    ):
        violations.append("V3")

    # V4: Layer boundary & d_model
    if hdr.next_layer != sender.layer_end or hdr.d_model != ctx.d_model:
        violations.append("V4")

    # V5: Shape & payload byte exactness
    if sender.is_tail:
        exp_bytes = ctx.d_model * dtype_size(ctx.final_dtype)
        if (
            hdr.n_tokens != 1
            or hdr.n_pos != 0
            or actual_pos_hash != SHA384_EMPTY
            or hdr.payload_bytes != exp_bytes
        ):
            violations.append("V5")
    else:
        exp_bytes = hdr.n_tokens * ctx.d_model * dtype_size(ctx.inter_dtype)
        if hdr.n_tokens == 0 or hdr.n_pos != hdr.n_tokens or hdr.payload_bytes != exp_bytes:
            violations.append("V5")

    # V6: Context window ceiling
    if hdr.n_tokens > ctx.requested_ctx_size or hdr.cert_n_tokens > ctx.requested_ctx_size:
        violations.append("V6")

    # V7: Non-tail decode single-token invariant
    if (not sender.is_tail) and hdr.step_id >= 1 and hdr.n_tokens != 1:
        violations.append("V7")

    return violations
