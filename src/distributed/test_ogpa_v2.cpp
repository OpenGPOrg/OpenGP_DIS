#include "distributed/communicator.h"
#include "distributed/pipeline_auth.h"

#include <openssl/bn.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace opengp::distributed;

namespace {

void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

std::vector<uint8_t> must_hex(const std::string & hx) {
    std::vector<uint8_t> out;
    require(hex_to_bytes(hx, out), "hex_to_bytes failed");
    return out;
}

void test_section_8_1_positive_golden_vectors() {
    const std::vector<uint8_t> seed_head = must_hex(
        "6c82a562cb808d10d632be89c8513ebf6c929f34ddfa8c9f63c9960ef6e348a3"
        "528c8a3fcc2f044e39a3fc5b94492f8f032e7549a20098f95b");
    const std::vector<uint8_t> seed_n1 = must_hex(
        "c4eab05d357007c632f3dbb48489924d552b08fe0c353a0d4a1f00acda2c463a"
        "fbea67c5e8d2877c5e3bc397a659949ef8021e954e0a12274e");
    const std::vector<uint8_t> seed_n2 = must_hex(
        "cd23d24f714274e744343237b93290f511f6425f98e64459ff203e8985083ffd"
        "616305de868a0c534702f40b50d60f47b78c7d416a5e474208");

    NodeKeypair kp_head, kp_n1, kp_n2;
    require(keypair_from_seed(SigAlg::ED448, seed_head.data(), seed_head.size(), kp_head), "kp_head");
    require(keypair_from_seed(SigAlg::ED448, seed_n1.data(), seed_n1.size(), kp_n1), "kp_n1");
    require(keypair_from_seed(SigAlg::ED448, seed_n2.data(), seed_n2.size(), kp_n2), "kp_n2");

    require(bytes_to_hex(kp_head.pubkey) ==
                "5fd7449b59b461fd2ce787ec616ad46a1da1342485a70e1f8a0ea75d80e96778"
                "edf124769b46c7061bd6783df1e50f6cd1fa1abeafe8256180",
            "pk_head mismatch");
    require(bytes_to_hex(kp_n1.pubkey) ==
                "43ba28f430cdff456ae531545f7ecd0ac834a55d9358c0372bfa0c6c6798c086"
                "6aea01eb00742802b8438ea4cb82169c235160627b4c3a9480",
            "pk_n1 mismatch");
    require(bytes_to_hex(kp_n2.pubkey) ==
                "c06e5addef21ab27e887eac27b55afac648f0e18254d2a34d7ac8c417376eca2"
                "b2aaaacb46b7916623cc19a1d05a2dfcf69ad4cecd94338f80",
            "pk_n2 mismatch");

    require(hash_session_id("sess-golden-ogpa-v2") == 0x875DF589EA1ED092ULL, "fnv1a mismatch");

    std::vector<StageRosterEntry> stages = {
        { "head",    kp_head.pubkey,  0,  8, true,  false },
        { "node-01", kp_n1.pubkey,    8, 16, false, false },
        { "node-02", kp_n2.pubkey,   16, 24, false, true  },
    };
    const Sha384Digest sess_hash = compute_session_ctx_hash(
        SigAlg::ED448, "sess-golden-ogpa-v2", "qwen2-0_5b.gguf", 896, 24, 512, 1, 0, stages);
    require(bytes_to_hex(sess_hash.data(), sess_hash.size()) ==
                "de13594687f7283f1f23d33e1aa1f2518311ca182deb1678c1f93126542a7573"
                "71e96544081bff2f22cce113df23ce6c",
            "session_ctx_hash mismatch");

    const std::vector<int32_t> pos_ids  = { 0, 1, 2, 3 };
    const Sha384Digest         pos_hash = compute_pos_ids_hash(pos_ids);
    require(bytes_to_hex(pos_hash.data(), pos_hash.size()) ==
                "004604894bea38d959600db829f6e34fefdf09fd271c0184b0dfa4e35615282b"
                "fea7818484c46c468ef390126c7d92f0",
            "pos_ids_hash mismatch");

    const Sha384Digest m_step = compute_m_step(sess_hash, 0, 0, 4, 896, pos_hash);
    require(bytes_to_hex(m_step.data(), m_step.size()) ==
                "1fce5f20e067daef2b215ab6ab870539f73d8c3cd077d0e77f13b2901dfabaaa"
                "b6a46cfaa611fbcd7ae6efa501b83228",
            "M_step mismatch");

    std::vector<uint8_t> sig_head;
    require(sign_digest(kp_head, m_step, sig_head), "sign M_step");
    require(bytes_to_hex(sig_head) ==
                "a1b242f3e962d89c3959431a77670b05c515bf47128f8e7b00581e6503df91c9"
                "25c1e33dbcdd75ee5cfd04666bbef85880f13a4c90f50f3c806fe12c1d90e141"
                "d920ac2a36c847b7993195b9f75396c150a8be9639bfeaea4edce51dccc00d2d"
                "3879b82e64cf7ed7fe80ff6f1a3ec17d2c00",
            "sig_head mismatch");
    require(verify_digest(SigAlg::ED448, kp_head.pubkey, m_step, sig_head), "verify sig_head");

    std::vector<uint8_t> payload(4 * 896 * 2);
    for (size_t i = 0; i < payload.size(); i += 2) {
        payload[i]     = 0x00;
        payload[i + 1] = 0x3c;
    }
    const Sha384Digest pay_hash = compute_payload_hash(payload);
    require(bytes_to_hex(pay_hash.data(), pay_hash.size()) ==
                "2a12e3bd054de8b4c0df4dc7d549962efbaff960386ce9d3cfa02ccc530edc6b"
                "4de2e1d2c1bfe24b7fb3aa752211280c",
            "payload_hash mismatch");

    const Sha384Digest m_hop = compute_m_hop(
        sess_hash, "head", "node-01", 1, 1, 0, SigAlg::ED448, 0, 0, 4, 896, 8, 4,
        static_cast<uint32_t>(payload.size()), 4, pos_hash, pay_hash, pos_hash, sig_head);
    require(bytes_to_hex(m_hop.data(), m_hop.size()) ==
                "5ac10aa0ad7c1a087c847baecd88e3d63e5f4d537e675af7788c72e173a89fb6"
                "4e51b78dab7aa3d15f742c34c846901c",
            "M_hop mismatch");

    std::vector<uint8_t> sig_sender;
    require(sign_digest(kp_head, m_hop, sig_sender), "sign M_hop");
    require(bytes_to_hex(sig_sender) ==
                "80a15a40dca33d35129e890ea2afd5f82be00afa2693edf5c211d5872b793578"
                "5e553e749c54a3c0fc4c2e24a7c982eb2738f0e1c672a71480e1e3d6f3e897da"
                "f1ace79ae811e14ec8e4e1032fc99bf94dab3cb72a19c10291ff8625db6243c2"
                "7c451b28a95a5cdcd0660dfba9d12deb3500",
            "sig_sender mismatch");
    require(verify_digest(SigAlg::ED448, kp_head.pubkey, m_hop, sig_sender), "verify sig_sender");

    // Full OGPA v2 wire round-trip (332 B header)
    WireActivationMsg msg;
    msg.version            = 2;
    msg.msg_type           = WireMsgType::ACT_INTERMEDIATE;
    msg.dtype              = WireDtype::FP16;
    msg.final_norm_applied = false;
    msg.flags              = 0;
    msg.session_id         = hash_session_id("sess-golden-ogpa-v2");
    msg.step_id            = 0;
    msg.n_tokens           = 4;
    msg.d_model            = 896;
    msg.next_layer         = 8;
    msg.pos_ids            = pos_ids;
    msg.payload            = payload;
    msg.turn_id            = 0;
    msg.cert_n_tokens      = 4;
    msg.sig_alg            = static_cast<uint8_t>(SigAlg::ED448);
    msg.sig_len            = 114;
    msg.cert_pos_ids_hash  = pos_hash;
    msg.sig_head           = sig_head;
    msg.sig_sender         = sig_sender;

    std::vector<uint8_t> raw;
    require(serialize_wire_msg(msg, 64ULL * 1024 * 1024, raw), "serialize v2");
    require(raw.size() == 332 + 4 * 4 + payload.size(), "v2 exact frame size");

    FrameLimits limits;
    limits.required_version  = 2;
    limits.required_sig_alg  = static_cast<uint8_t>(SigAlg::ED448);
    limits.required_sig_len  = 114;
    limits.max_n_pos         = 512;
    limits.max_payload_bytes = 512ULL * 896 * 4;

    WireActivationMsg parsed;
    require(deserialize_wire_msg(raw.data(), raw.size(), limits, parsed), "deserialize v2");
    require(parsed.version == 2 && parsed.turn_id == 0 && parsed.cert_n_tokens == 4, "v2 fields");
    require(parsed.sig_head == sig_head && parsed.sig_sender == sig_sender, "v2 sigs");
    require(parsed.pos_ids == pos_ids && parsed.payload == payload, "v2 body");

    // Reserved flag bit rejection
    std::vector<uint8_t> bad_flags = raw;
    bad_flags[7] = 0x02;
    WireActivationMsg dummy;
    require(!deserialize_wire_msg(bad_flags.data(), bad_flags.size(), limits, dummy), "reject reserved flags");

    // Reserved preamble byte rejection
    std::vector<uint8_t> bad_res = raw;
    bad_res[49] = 0x01;
    require(!deserialize_wire_msg(bad_res.data(), bad_res.size(), limits, dummy), "reject reserved0");

    // V1-V7 tests
    SessionSecurityContext ctx;
    ctx.strict             = true;
    ctx.sig_alg            = SigAlg::ED448;
    ctx.sig_len            = 114;
    ctx.session_id         = "sess-golden-ogpa-v2";
    ctx.model_id           = "qwen2-0_5b.gguf";
    ctx.d_model            = 896;
    ctx.n_layers           = 24;
    ctx.requested_ctx_size = 512;
    ctx.inter_dtype        = 1;
    ctx.final_dtype        = 0;
    ctx.stages             = stages;
    ctx.session_ctx_hash   = sess_hash;

    require(evaluate_v1_v7(ctx, parsed.to_v2_header_view(), "head", "node-01", pos_hash).empty(),
            "golden packet must pass V1-V7");

    // prefill_inflate -> V1 + V5
    OgpaV2HeaderView inflated = parsed.to_v2_header_view();
    inflated.n_tokens         = 104;
    auto v_inf                = evaluate_v1_v7(ctx, inflated, "head", "node-01", pos_hash);
    require(!v_inf.empty(), "prefill_inflate must violate V1-V7");

    // decode_inflate -> V1 + V7
    OgpaV2HeaderView dec_inf = parsed.to_v2_header_view();
    dec_inf.step_id          = 1;
    dec_inf.n_tokens         = 10;
    auto v_dec               = evaluate_v1_v7(ctx, dec_inf, "head", "node-01", pos_hash);
    bool has_v7              = false;
    for (const auto & r : v_dec) if (r == "V7") has_v7 = true;
    require(has_v7, "decode_inflate must violate V7");

    // kv_desync -> V1
    Sha384Digest wrong_pos = compute_pos_ids_hash({ 0, 0, 0, 0 });
    auto v_kv = evaluate_v1_v7(ctx, parsed.to_v2_header_view(), "head", "node-01", wrong_pos);
    require(v_kv.size() == 1 && v_kv[0] == "V1", "kv_desync must violate V1");
}

void test_section_8_2_negative_vectors() {
    const Sha384Digest m_step = [&]() {
        auto         b = must_hex("1fce5f20e067daef2b215ab6ab870539f73d8c3cd077d0e77f13b2901dfabaaa"
                                  "b6a46cfaa611fbcd7ae6efa501b83228");
        Sha384Digest d{};
        std::memcpy(d.data(), b.data(), 48);
        return d;
    }();
    const std::vector<uint8_t> pk_head = must_hex(
        "5fd7449b59b461fd2ce787ec616ad46a1da1342485a70e1f8a0ea75d80e96778"
        "edf124769b46c7061bd6783df1e50f6cd1fa1abeafe8256180");

    // 1. 4 Edwards448 small-order pubkeys + S=0 forgery
    const char * kEd448Small[4] = {
        "010000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "fefffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffffffffffffffffffffffffffffffffffffffffffffffffff00",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    };
    for (const char * hx : kEd448Small) {
        auto pk = must_hex(hx);
        require(!validate_public_key(SigAlg::ED448, pk), "Ed448 small-order pk must fail");
        std::vector<uint8_t> s0 = pk;
        s0.resize(114, 0);
        require(!verify_digest(SigAlg::ED448, pk, m_step, s0), "Ed448 S=0 forgery must fail");
    }

    // 2. Off-curve y=2 & non-canonical y=p_448
    require(!validate_public_key(
                SigAlg::ED448,
                must_hex("020000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000")),
            "Ed448 off-curve y=2 must fail");
    require(!validate_public_key(
                SigAlg::ED448,
                must_hex("fffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffffffffffffffffffffffffffffffffffffffffffffffffff00")),
            "Ed448 y=p must fail");

    // 3. Non-canonical S = L_448
    auto sig_bad_s = must_hex(
        "a1b242f3e962d89c3959431a77670b05c515bf47128f8e7b00581e6503df91c9"
        "25c1e33dbcdd75ee5cfd04666bbef85880f13a4c90f50f3c80"
        "f34458ab92c27823558fc58d72c26c219036d6ae49db4ec4e923ca7c"
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffff3f00");
    require(!verify_digest(SigAlg::ED448, pk_head, m_step, sig_bad_s), "Ed448 S=L448 must fail");

    // 4. 8 Ed25519 small-order pubkeys + off-curve y=2 + S=0 forgery
    const char * kEd25519Small[8] = {
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000000000000000000000000080",
        "0100000000000000000000000000000000000000000000000000000000000000",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f"
    };
    for (const char * hx : kEd25519Small) {
        auto pk = must_hex(hx);
        require(!validate_public_key(SigAlg::ED25519, pk), "Ed25519 small-order pk must fail");
        std::vector<uint8_t> s0 = pk;
        s0.resize(64, 0);
        require(!verify_digest(SigAlg::ED25519, pk, m_step, s0), "Ed25519 S=0 forgery must fail");
    }
    require(!validate_public_key(
                SigAlg::ED25519,
                must_hex("0200000000000000000000000000000000000000000000000000000000000000")),
            "Ed25519 off-curve y=2 must fail");

    // 5. ECDSA-P384 low-s pass & high-s reject
    NodeKeypair kp_p384;
    require(generate_keypair(SigAlg::ECDSA_P384, kp_p384), "keygen ECDSA-P384");
    require(kp_p384.pubkey.size() == 49 && validate_public_key(SigAlg::ECDSA_P384, kp_p384.pubkey),
            "validate ECDSA-P384 pk");
    std::vector<uint8_t> sig_low;
    require(sign_digest(kp_p384, m_step, sig_low), "sign ECDSA-P384");
    require(sig_low.size() == 96, "ECDSA-P384 raw sig 96B");
    require(verify_digest(SigAlg::ECDSA_P384, kp_p384.pubkey, m_step, sig_low), "verify ECDSA-P384 low-s");

    // Construct high-s = n_384 - s_low
    BIGNUM * n    = nullptr;
    BIGNUM * s_lo = BN_bin2bn(sig_low.data() + 48, 48, nullptr);
    BIGNUM * s_hi = BN_new();
    require(BN_hex2bn(&n,
                      "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81"
                      "f4372ddf581a0db248b0a77aecec196accc52973") != 0,
            "BN n_p384");
    require(BN_sub(s_hi, n, s_lo) == 1, "BN_sub s_hi");
    std::vector<uint8_t> sig_high = sig_low;
    require(BN_bn2binpad(s_hi, sig_high.data() + 48, 48) == 48, "pad s_hi");
    BN_free(n);
    BN_free(s_lo);
    BN_free(s_hi);
    require(!verify_digest(SigAlg::ECDSA_P384, kp_p384.pubkey, m_step, sig_high),
            "ECDSA-P384 high-s must fail");

    // Also test NodeKeyRing::generate_all() & Ed25519 sign/verify round-trip
    NodeKeyRing ring;
    require(ring.generate_all(), "NodeKeyRing::generate_all");
    std::vector<uint8_t> sig_25519;
    require(sign_digest(ring.ed25519, m_step, sig_25519), "sign Ed25519");
    require(verify_digest(SigAlg::ED25519, ring.ed25519.pubkey, m_step, sig_25519), "verify Ed25519");
}

} // namespace

int main() {
    test_section_8_1_positive_golden_vectors();
    test_section_8_2_negative_vectors();
    std::cout << "[PASS] opengp_ogpa_test: all OGPA v2 Rev 4 positive, negative, framing & V1-V7 checks passed!\n";
    return 0;
}
