#include "distributed/pipeline_auth.h"

#include <openssl/bn.h>
#include <openssl/core_names.h>
#include <openssl/crypto.h>
#include <openssl/ecdsa.h>
#include <openssl/evp.h>
#include <openssl/param_build.h>
#include <openssl/rand.h>

#include <algorithm>
#include <cctype>
#include <cstring>

namespace opengp {
namespace distributed {

struct EvpPkeyHolder {
    EVP_PKEY * pkey = nullptr;
    explicit EvpPkeyHolder(EVP_PKEY * k) : pkey(k) {}
    ~EvpPkeyHolder() {
        if (pkey) {
            EVP_PKEY_free(pkey);
            pkey = nullptr;
        }
    }
    EvpPkeyHolder(const EvpPkeyHolder &) = delete;
    EvpPkeyHolder & operator=(const EvpPkeyHolder &) = delete;
};

namespace {

constexpr uint8_t kWireMsgIntermediate = 1;
constexpr uint8_t kWireMsgFinalHidden  = 2;
constexpr uint8_t kWireDtypeFp32       = 0;
constexpr uint8_t kWireDtypeFp16       = 1;

size_t wire_dtype_bytes(uint8_t dt) {
    if (dt == kWireDtypeFp16) return 2;
    if (dt == kWireDtypeFp32) return 4;
    return 0;
}

void append_u8(std::vector<uint8_t> & buf, uint8_t v) {
    buf.push_back(v);
}

void append_le16(std::vector<uint8_t> & buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

void append_le32(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}

void append_bytes(std::vector<uint8_t> & buf, const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    buf.insert(buf.end(), p, p + len);
}

void append_lp_str(std::vector<uint8_t> & buf, const std::string & s) {
    append_le16(buf, static_cast<uint16_t>(s.size()));
    append_bytes(buf, s.data(), s.size());
}

void append_lp_vec(std::vector<uint8_t> & buf, const std::vector<uint8_t> & v) {
    append_le16(buf, static_cast<uint16_t>(v.size()));
    append_bytes(buf, v.data(), v.size());
}

struct BnGuard {
    BIGNUM * bn = nullptr;
    BnGuard() : bn(BN_new()) {}
    explicit BnGuard(BIGNUM * b) : bn(b) {}
    ~BnGuard() {
        if (bn) BN_clear_free(bn);
    }
    BnGuard(const BnGuard &) = delete;
    BnGuard & operator=(const BnGuard &) = delete;
};

struct BnCtxGuard {
    BN_CTX * ctx = nullptr;
    BnCtxGuard() : ctx(BN_CTX_new()) {}
    ~BnCtxGuard() {
        if (ctx) BN_CTX_free(ctx);
    }
    BnCtxGuard(const BnCtxGuard &) = delete;
    BnCtxGuard & operator=(const BnCtxGuard &) = delete;
};

bool is_ed448_small_order(const uint8_t pk[57]) {
    static const char * const kSmallHex[4] = {
        "010000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "fefffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffffffffffffffffffffffffffffffffffffffffffffffffff00",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000080",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    };
    for (const char * hx : kSmallHex) {
        std::vector<uint8_t> v;
        if (hex_to_bytes(hx, v) && v.size() == 57 && std::memcmp(pk, v.data(), 57) == 0) {
            return true;
        }
    }
    return false;
}

bool is_ed25519_small_order(const uint8_t pk[32]) {
    static const char * const kSmallHex[8] = {
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000000000000000000000000080",
        "0100000000000000000000000000000000000000000000000000000000000000",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f"
    };
    for (const char * hx : kSmallHex) {
        std::vector<uint8_t> v;
        if (hex_to_bytes(hx, v) && v.size() == 32 && std::memcmp(pk, v.data(), 32) == 0) {
            return true;
        }
    }
    return false;
}

bool make_p448_params(BIGNUM * p, BIGNUM * d, BIGNUM * exp_half, BN_CTX * ctx) {
    // p448 = 2^448 - 2^224 - 1
    if (!BN_hex2bn(&p,
                   "fffffffffffffffffffffffffffffffffffffffffffffffffffffffe"
                   "ffffffffffffffffffffffffffffffffffffffffffffffffffffffff")) {
        return false;
    }
    // d448 = p448 - 39081
    if (!BN_copy(d, p) || !BN_sub_word(d, 39081)) return false;
    // (p448 - 1) / 2
    if (!BN_copy(exp_half, p) || !BN_sub_word(exp_half, 1) || !BN_rshift1(exp_half, exp_half)) {
        return false;
    }
    (void)ctx;
    return true;
}

bool make_p25519_params(BIGNUM * p, BIGNUM * d, BIGNUM * exp_half, BN_CTX * ctx) {
    // p25519 = 2^255 - 19
    if (!BN_hex2bn(&p, "7fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffed")) {
        return false;
    }
    // d25519 = -121665 * 121666^(-1) mod p25519
    BnGuard num, den, inv;
    if (!BN_set_word(num.bn, 121665) || !BN_set_word(den.bn, 121666)) return false;
    if (!BN_mod_inverse(inv.bn, den.bn, p, ctx)) return false;
    if (!BN_mod_mul(d, num.bn, inv.bn, p, ctx)) return false;
    if (!BN_sub(d, p, d)) return false;
    if (!BN_copy(exp_half, p) || !BN_sub_word(exp_half, 1) || !BN_rshift1(exp_half, exp_half)) {
        return false;
    }
    return true;
}

bool make_p384_order(BIGNUM * n, BIGNUM * half_n) {
    if (!BN_hex2bn(&n,
                   "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81"
                   "f4372ddf581a0db248b0a77aecec196accc52973")) {
        return false;
    }
    if (!BN_rshift1(half_n, n)) return false;
    return true;
}

EVP_PKEY * load_ecdsa_p384_pubkey(const uint8_t * pk, size_t len) {
    if (len != 49 || (pk[0] != 0x02 && pk[0] != 0x03)) return nullptr;

    OSSL_PARAM_BLD * bld = OSSL_PARAM_BLD_new();
    if (!bld) return nullptr;
    if (!OSSL_PARAM_BLD_push_utf8_string(bld, OSSL_PKEY_PARAM_GROUP_NAME, "secp384r1", 0) ||
        !OSSL_PARAM_BLD_push_octet_string(bld, OSSL_PKEY_PARAM_PUB_KEY, pk, len)) {
        OSSL_PARAM_BLD_free(bld);
        return nullptr;
    }
    OSSL_PARAM * params = OSSL_PARAM_BLD_to_param(bld);
    OSSL_PARAM_BLD_free(bld);
    if (!params) return nullptr;

    EVP_PKEY_CTX * fctx = EVP_PKEY_CTX_new_from_name(nullptr, "EC", nullptr);
    EVP_PKEY *     pkey = nullptr;
    if (fctx && EVP_PKEY_fromdata_init(fctx) == 1) {
        if (EVP_PKEY_fromdata(fctx, &pkey, EVP_PKEY_PUBLIC_KEY, params) != 1) {
            pkey = nullptr;
        }
    }
    EVP_PKEY_CTX_free(fctx);
    OSSL_PARAM_free(params);
    if (!pkey) return nullptr;

    EVP_PKEY_CTX * chk = EVP_PKEY_CTX_new_from_pkey(nullptr, pkey, nullptr);
    const bool     ok  = (chk && EVP_PKEY_public_check(chk) == 1);
    EVP_PKEY_CTX_free(chk);
    if (!ok) {
        EVP_PKEY_free(pkey);
        return nullptr;
    }
    return pkey;
}

bool extract_ecdsa_p384_compressed_pub(EVP_PKEY * pkey, std::vector<uint8_t> & out_pk) {
    size_t pub_len = 0;
    if (EVP_PKEY_get_octet_string_param(pkey, OSSL_PKEY_PARAM_ENCODED_PUBLIC_KEY, nullptr, 0, &pub_len) != 1) {
        return false;
    }
    std::vector<uint8_t> raw(pub_len);
    if (EVP_PKEY_get_octet_string_param(pkey, OSSL_PKEY_PARAM_ENCODED_PUBLIC_KEY, raw.data(), raw.size(), &pub_len) != 1) {
        return false;
    }
    raw.resize(pub_len);
    if (raw.size() == 49 && (raw[0] == 0x02 || raw[0] == 0x03)) {
        out_pk = std::move(raw);
        return true;
    }
    if (raw.size() == 97 && raw[0] == 0x04) {
        out_pk.resize(49);
        out_pk[0] = (raw[96] & 1) ? 0x03 : 0x02;
        std::memcpy(out_pk.data() + 1, raw.data() + 1, 48);
        return true;
    }
    return false;
}

} // namespace

bool parse_sig_alg(const std::string & name, SigAlg & out) {
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "ed448") {
        out = SigAlg::ED448;
        return true;
    }
    if (lower == "ecdsa-p384" || lower == "ecdsa_p384" || lower == "p384") {
        out = SigAlg::ECDSA_P384;
        return true;
    }
    if (lower == "ed25519") {
        out = SigAlg::ED25519;
        return true;
    }
    if (lower == "ml-dsa-44") {
        out = SigAlg::ML_DSA_44;
        return true;
    }
    return false;
}

const char * sig_alg_name(SigAlg alg) {
    switch (alg) {
        case SigAlg::ED448:      return "ed448";
        case SigAlg::ECDSA_P384: return "ecdsa-p384";
        case SigAlg::ED25519:    return "ed25519";
        case SigAlg::ML_DSA_44:  return "ml-dsa-44";
        default:                 return "none";
    }
}

size_t canonical_pk_len(SigAlg alg) {
    switch (alg) {
        case SigAlg::ED448:      return 57;
        case SigAlg::ECDSA_P384: return 49;
        case SigAlg::ED25519:    return 32;
        case SigAlg::ML_DSA_44:  return 1312;
        default:                 return 0;
    }
}

uint16_t canonical_sig_len(SigAlg alg) {
    switch (alg) {
        case SigAlg::ED448:      return 114;
        case SigAlg::ECDSA_P384: return 96;
        case SigAlg::ED25519:    return 64;
        case SigAlg::ML_DSA_44:  return 2420;
        default:                 return 0;
    }
}

std::string bytes_to_hex(const uint8_t * data, size_t len) {
    static const char kHex[] = "0123456789abcdef";
    std::string       out;
    out.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out.push_back(kHex[(data[i] >> 4) & 0x0F]);
        out.push_back(kHex[data[i] & 0x0F]);
    }
    return out;
}

std::string bytes_to_hex(const std::vector<uint8_t> & data) {
    return bytes_to_hex(data.data(), data.size());
}

bool hex_to_bytes(const std::string & hex, std::vector<uint8_t> & out) {
    if ((hex.size() & 1) != 0) return false;
    out.clear();
    out.reserve(hex.size() / 2);
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < hex.size(); i += 2) {
        int hi = nibble(hex[i]);
        int lo = nibble(hex[i + 1]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    return true;
}

std::string base64_encode(const uint8_t * data, size_t len) {
    static const char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string       out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTbl[(v >> 18) & 0x3F]);
        out.push_back(kTbl[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kTbl[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kTbl[v & 0x3F] : '=');
    }
    return out;
}

bool base64_decode(const std::string & b64, std::vector<uint8_t> & out) {
    out.clear();
    if ((b64.size() & 3) != 0) return false;
    auto dec = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    out.reserve((b64.size() / 4) * 3);
    for (size_t i = 0; i < b64.size(); i += 4) {
        int a = dec(b64[i]);
        int b = dec(b64[i + 1]);
        if (a < 0 || b < 0) return false;
        bool pad1 = (b64[i + 2] == '=');
        bool pad2 = (b64[i + 3] == '=');
        if (pad1 && !pad2) return false;
        if ((pad1 || pad2) && (i + 4 != b64.size())) return false;
        int c = pad1 ? 0 : dec(b64[i + 2]);
        int d = pad2 ? 0 : dec(b64[i + 3]);
        if (c < 0 || d < 0) return false;
        uint32_t v = (static_cast<uint32_t>(a) << 18) | (static_cast<uint32_t>(b) << 12) |
                     (static_cast<uint32_t>(c) << 6) | static_cast<uint32_t>(d);
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        if (!pad1) out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        if (!pad2) out.push_back(static_cast<uint8_t>(v & 0xFF));
    }
    return true;
}

bool csprng_bytes(uint8_t * out, size_t len) {
    if (!out || len == 0) return len == 0;
    return RAND_bytes(out, static_cast<int>(len)) == 1;
}

Sha384Digest sha384_bytes(const uint8_t * data, size_t len) {
    Sha384Digest out{};
    unsigned int out_len = 0;
    EVP_Digest(data, len, out.data(), &out_len, EVP_sha384(), nullptr);
    return out;
}

Sha384Digest sha384_empty() {
    static const Sha384Digest kEmpty = sha384_bytes(nullptr, 0);
    return kEmpty;
}

bool validate_public_key(SigAlg alg, const uint8_t * pk, size_t len) {
    if (!pk) return false;

    if (alg == SigAlg::ED448) {
        if (len != 57) return false;
        if ((pk[56] & 0x7F) != 0) return false;
        if (is_ed448_small_order(pk)) return false;

        BnCtxGuard ctx;
        BnGuard    p, d, exp_half, y, p_minus_1, y2, num, den, inv, u, leg;
        if (!ctx.ctx || !make_p448_params(p.bn, d.bn, exp_half.bn, ctx.ctx)) return false;
        if (!BN_lebin2bn(pk, 56, y.bn)) return false;
        if (BN_cmp(y.bn, p.bn) >= 0) return false;

        const bool sign = ((pk[56] >> 7) & 1) != 0;
        if (!BN_copy(p_minus_1.bn, p.bn) || !BN_sub_word(p_minus_1.bn, 1)) return false;
        if (sign && (BN_is_one(y.bn) || BN_cmp(y.bn, p_minus_1.bn) == 0)) return false;

        // Untwisted Edwards448: u = (y^2 - 1) * (d * y^2 - 1)^(-1) mod p
        if (!BN_mod_sqr(y2.bn, y.bn, p.bn, ctx.ctx)) return false;
        if (!BN_copy(num.bn, y2.bn) || !BN_mod_sub(num.bn, num.bn, BN_value_one(), p.bn, ctx.ctx)) return false;
        if (!BN_mod_mul(den.bn, d.bn, y2.bn, p.bn, ctx.ctx)) return false;
        if (!BN_mod_sub(den.bn, den.bn, BN_value_one(), p.bn, ctx.ctx)) return false;
        if (BN_is_zero(den.bn)) return false;
        if (!BN_mod_inverse(inv.bn, den.bn, p.bn, ctx.ctx)) return false;
        if (!BN_mod_mul(u.bn, num.bn, inv.bn, p.bn, ctx.ctx)) return false;
        if (!BN_is_zero(u.bn)) {
            if (!BN_mod_exp(leg.bn, u.bn, exp_half.bn, p.bn, ctx.ctx)) return false;
            if (!BN_is_one(leg.bn)) return false;
        }
        return true;
    }

    if (alg == SigAlg::ECDSA_P384) {
        EVP_PKEY * pkey = load_ecdsa_p384_pubkey(pk, len);
        if (!pkey) return false;
        EVP_PKEY_free(pkey);
        return true;
    }

    if (alg == SigAlg::ED25519) {
        if (len != 32) return false;
        if (is_ed25519_small_order(pk)) return false;

        uint8_t y_bytes[32];
        std::memcpy(y_bytes, pk, 32);
        const bool sign = ((y_bytes[31] >> 7) & 1) != 0;
        y_bytes[31] &= 0x7F;

        BnCtxGuard ctx;
        BnGuard    p, d, exp_half, y, p_minus_1, y2, num, den, inv, u, leg;
        if (!ctx.ctx || !make_p25519_params(p.bn, d.bn, exp_half.bn, ctx.ctx)) return false;
        if (!BN_lebin2bn(y_bytes, 32, y.bn)) return false;
        if (BN_cmp(y.bn, p.bn) >= 0) return false;

        if (!BN_copy(p_minus_1.bn, p.bn) || !BN_sub_word(p_minus_1.bn, 1)) return false;
        if (sign && (BN_is_one(y.bn) || BN_cmp(y.bn, p_minus_1.bn) == 0)) return false;

        // Twisted Edwards25519: u = (y^2 - 1) * (d * y^2 + 1)^(-1) mod p
        if (!BN_mod_sqr(y2.bn, y.bn, p.bn, ctx.ctx)) return false;
        if (!BN_copy(num.bn, y2.bn) || !BN_mod_sub(num.bn, num.bn, BN_value_one(), p.bn, ctx.ctx)) return false;
        if (!BN_mod_mul(den.bn, d.bn, y2.bn, p.bn, ctx.ctx)) return false;
        if (!BN_mod_add(den.bn, den.bn, BN_value_one(), p.bn, ctx.ctx)) return false;
        if (BN_is_zero(den.bn)) return false;
        if (!BN_mod_inverse(inv.bn, den.bn, p.bn, ctx.ctx)) return false;
        if (!BN_mod_mul(u.bn, num.bn, inv.bn, p.bn, ctx.ctx)) return false;
        if (!BN_is_zero(u.bn)) {
            if (!BN_mod_exp(leg.bn, u.bn, exp_half.bn, p.bn, ctx.ctx)) return false;
            if (!BN_is_one(leg.bn)) return false;
        }
        return true;
    }

    return false;
}

bool validate_public_key(SigAlg alg, const std::vector<uint8_t> & pk) {
    return validate_public_key(alg, pk.data(), pk.size());
}

bool generate_keypair(SigAlg alg, NodeKeypair & out) {
    out = NodeKeypair{};
    if (alg == SigAlg::ED448 || alg == SigAlg::ED25519) {
        const int      evp_id = (alg == SigAlg::ED448) ? EVP_PKEY_ED448 : EVP_PKEY_ED25519;
        EVP_PKEY_CTX * pctx   = EVP_PKEY_CTX_new_id(evp_id, nullptr);
        EVP_PKEY *     pkey   = nullptr;
        if (!pctx || EVP_PKEY_keygen_init(pctx) != 1 || EVP_PKEY_keygen(pctx, &pkey) != 1) {
            EVP_PKEY_CTX_free(pctx);
            if (pkey) EVP_PKEY_free(pkey);
            return false;
        }
        EVP_PKEY_CTX_free(pctx);

        size_t pk_len = canonical_pk_len(alg);
        out.pubkey.resize(pk_len);
        if (EVP_PKEY_get_raw_public_key(pkey, out.pubkey.data(), &pk_len) != 1 ||
            pk_len != canonical_pk_len(alg) ||
            !validate_public_key(alg, out.pubkey)) {
            EVP_PKEY_free(pkey);
            out = NodeKeypair{};
            return false;
        }
        out.alg        = alg;
        out.key_handle = std::make_shared<EvpPkeyHolder>(pkey);
        return true;
    }

    if (alg == SigAlg::ECDSA_P384) {
        EVP_PKEY_CTX * pctx = EVP_PKEY_CTX_new_from_name(nullptr, "EC", nullptr);
        EVP_PKEY *     pkey = nullptr;
        OSSL_PARAM     params[2];
        params[0] = OSSL_PARAM_construct_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME, const_cast<char *>("secp384r1"), 0);
        params[1] = OSSL_PARAM_construct_end();
        if (!pctx || EVP_PKEY_keygen_init(pctx) != 1 || EVP_PKEY_CTX_set_params(pctx, params) != 1 ||
            EVP_PKEY_keygen(pctx, &pkey) != 1) {
            EVP_PKEY_CTX_free(pctx);
            if (pkey) EVP_PKEY_free(pkey);
            return false;
        }
        EVP_PKEY_CTX_free(pctx);

        if (!extract_ecdsa_p384_compressed_pub(pkey, out.pubkey) || !validate_public_key(alg, out.pubkey)) {
            EVP_PKEY_free(pkey);
            out = NodeKeypair{};
            return false;
        }
        out.alg        = alg;
        out.key_handle = std::make_shared<EvpPkeyHolder>(pkey);
        return true;
    }

    return false;
}

bool keypair_from_seed(SigAlg alg, const uint8_t * seed, size_t seed_len, NodeKeypair & out) {
    out = NodeKeypair{};
    if (!seed) return false;
    if (alg != SigAlg::ED448 && alg != SigAlg::ED25519) return false;
    const size_t expected_len = canonical_pk_len(alg);
    if (seed_len != expected_len) return false;

    const int  evp_id = (alg == SigAlg::ED448) ? EVP_PKEY_ED448 : EVP_PKEY_ED25519;
    EVP_PKEY * pkey   = EVP_PKEY_new_raw_private_key(evp_id, nullptr, seed, seed_len);
    if (!pkey) return false;

    size_t pk_len = expected_len;
    out.pubkey.resize(pk_len);
    if (EVP_PKEY_get_raw_public_key(pkey, out.pubkey.data(), &pk_len) != 1 ||
        pk_len != expected_len ||
        !validate_public_key(alg, out.pubkey)) {
        EVP_PKEY_free(pkey);
        out = NodeKeypair{};
        return false;
    }
    out.alg        = alg;
    out.key_handle = std::make_shared<EvpPkeyHolder>(pkey);
    return true;
}

bool NodeKeyRing::generate_all() {
    return generate_keypair(SigAlg::ED448, ed448) &&
           generate_keypair(SigAlg::ECDSA_P384, ecdsa_p384) &&
           generate_keypair(SigAlg::ED25519, ed25519);
}

const NodeKeypair * NodeKeyRing::for_alg(SigAlg alg) const {
    switch (alg) {
        case SigAlg::ED448:      return ed448.valid() ? &ed448 : nullptr;
        case SigAlg::ECDSA_P384: return ecdsa_p384.valid() ? &ecdsa_p384 : nullptr;
        case SigAlg::ED25519:    return ed25519.valid() ? &ed25519 : nullptr;
        default:                 return nullptr;
    }
}

bool sign_digest(const NodeKeypair & kp, const Sha384Digest & digest, std::vector<uint8_t> & out_sig) {
    out_sig.clear();
    if (!kp.valid() || !kp.key_handle->pkey) return false;

    EVP_MD_CTX * mdctx = EVP_MD_CTX_new();
    if (!mdctx) return false;

    if (kp.alg == SigAlg::ED448 || kp.alg == SigAlg::ED25519) {
        size_t sig_len = canonical_sig_len(kp.alg);
        out_sig.resize(sig_len);
        const bool ok =
            (EVP_DigestSignInit(mdctx, nullptr, nullptr, nullptr, kp.key_handle->pkey) == 1) &&
            (EVP_DigestSign(mdctx, out_sig.data(), &sig_len, digest.data(), digest.size()) == 1) &&
            (sig_len == canonical_sig_len(kp.alg));
        EVP_MD_CTX_free(mdctx);
        if (!ok) out_sig.clear();
        return ok;
    }

    if (kp.alg == SigAlg::ECDSA_P384) {
        size_t der_len = 0;
        if (EVP_DigestSignInit(mdctx, nullptr, EVP_sha384(), nullptr, kp.key_handle->pkey) != 1 ||
            EVP_DigestSign(mdctx, nullptr, &der_len, digest.data(), digest.size()) != 1) {
            EVP_MD_CTX_free(mdctx);
            return false;
        }
        std::vector<uint8_t> der(der_len);
        const bool           signed_ok =
            (EVP_DigestSign(mdctx, der.data(), &der_len, digest.data(), digest.size()) == 1);
        EVP_MD_CTX_free(mdctx);
        if (!signed_ok) return false;
        der.resize(der_len);

        const unsigned char * p    = der.data();
        ECDSA_SIG *           esig = d2i_ECDSA_SIG(nullptr, &p, static_cast<long>(der.size()));
        if (!esig) return false;

        const BIGNUM * r = nullptr;
        const BIGNUM * s = nullptr;
        ECDSA_SIG_get0(esig, &r, &s);

        BnGuard n, half_n, s_norm;
        if (!r || !s || !make_p384_order(n.bn, half_n.bn)) {
            ECDSA_SIG_free(esig);
            return false;
        }
        const BIGNUM * s_use = s;
        if (BN_cmp(s, half_n.bn) > 0) {
            if (!BN_sub(s_norm.bn, n.bn, s)) {
                ECDSA_SIG_free(esig);
                return false;
            }
            s_use = s_norm.bn;
        }

        out_sig.resize(96);
        const bool pad_ok = (BN_bn2binpad(r, out_sig.data(), 48) == 48) &&
                            (BN_bn2binpad(s_use, out_sig.data() + 48, 48) == 48);
        ECDSA_SIG_free(esig);
        if (!pad_ok) out_sig.clear();
        return pad_ok;
    }

    EVP_MD_CTX_free(mdctx);
    return false;
}

bool verify_digest(SigAlg                       alg,
                   const std::vector<uint8_t> & pk,
                   const Sha384Digest &         digest,
                   const std::vector<uint8_t> & sig) {
    if (!validate_public_key(alg, pk)) return false;
    if (sig.size() != canonical_sig_len(alg)) return false;

    if (alg == SigAlg::ED448 || alg == SigAlg::ED25519) {
        const int  evp_id = (alg == SigAlg::ED448) ? EVP_PKEY_ED448 : EVP_PKEY_ED25519;
        EVP_PKEY * pkey   = EVP_PKEY_new_raw_public_key(evp_id, nullptr, pk.data(), pk.size());
        if (!pkey) return false;
        EVP_MD_CTX * mdctx = EVP_MD_CTX_new();
        const bool   ok =
            mdctx &&
            (EVP_DigestVerifyInit(mdctx, nullptr, nullptr, nullptr, pkey) == 1) &&
            (EVP_DigestVerify(mdctx, sig.data(), sig.size(), digest.data(), digest.size()) == 1);
        EVP_MD_CTX_free(mdctx);
        EVP_PKEY_free(pkey);
        return ok;
    }

    if (alg == SigAlg::ECDSA_P384) {
        BnGuard n, half_n;
        if (!make_p384_order(n.bn, half_n.bn)) return false;

        BIGNUM * r = BN_bin2bn(sig.data(), 48, nullptr);
        BIGNUM * s = BN_bin2bn(sig.data() + 48, 48, nullptr);
        if (!r || !s) {
            if (r) BN_free(r);
            if (s) BN_free(s);
            return false;
        }
        // Strict low-s canonical check: 1 <= r < n_384 and 1 <= s <= n_384 / 2
        if (BN_is_zero(r) || BN_cmp(r, n.bn) >= 0 || BN_is_zero(s) || BN_cmp(s, half_n.bn) > 0) {
            BN_free(r);
            BN_free(s);
            return false;
        }

        ECDSA_SIG * esig = ECDSA_SIG_new();
        if (!esig || ECDSA_SIG_set0(esig, r, s) != 1) {
            if (esig) ECDSA_SIG_free(esig);
            else {
                BN_free(r);
                BN_free(s);
            }
            return false;
        }
        unsigned char * der     = nullptr;
        const int       der_len = i2d_ECDSA_SIG(esig, &der);
        ECDSA_SIG_free(esig);
        if (der_len <= 0 || !der) {
            if (der) OPENSSL_free(der);
            return false;
        }

        EVP_PKEY * pkey = load_ecdsa_p384_pubkey(pk.data(), pk.size());
        if (!pkey) {
            OPENSSL_free(der);
            return false;
        }
        EVP_MD_CTX * mdctx = EVP_MD_CTX_new();
        const bool   ok =
            mdctx &&
            (EVP_DigestVerifyInit(mdctx, nullptr, EVP_sha384(), nullptr, pkey) == 1) &&
            (EVP_DigestVerify(mdctx, der, static_cast<size_t>(der_len), digest.data(), digest.size()) == 1);
        EVP_MD_CTX_free(mdctx);
        EVP_PKEY_free(pkey);
        OPENSSL_free(der);
        return ok;
    }

    return false;
}

const StageRosterEntry * SessionSecurityContext::stage_by_id(const std::string & node_id) const {
    for (const auto & st : stages) {
        if (st.node_id == node_id) return &st;
    }
    return nullptr;
}

const StageRosterEntry * SessionSecurityContext::head_stage() const {
    for (const auto & st : stages) {
        if (st.is_head) return &st;
    }
    return nullptr;
}

std::string SessionSecurityContext::expected_receiver(const std::string & sender_id) const {
    const size_t n = stages.size();
    for (size_t i = 0; i < n; ++i) {
        if (stages[i].node_id == sender_id) {
            return stages[(i + 1) % n].node_id;
        }
    }
    return "";
}

Sha384Digest compute_session_ctx_hash(SigAlg                                alg,
                                      const std::string &                   session_id,
                                      const std::string &                   model_id,
                                      uint32_t                              d_model,
                                      uint32_t                              n_layers,
                                      uint32_t                              requested_ctx_size,
                                      uint8_t                               inter_dtype,
                                      uint8_t                               final_dtype,
                                      const std::vector<StageRosterEntry> & stages) {
    std::vector<uint8_t> buf;
    buf.reserve(256 + stages.size() * 96);
    append_bytes(buf, "OGPA-SESSION-V2", 15);
    append_u8(buf, static_cast<uint8_t>(alg));
    append_lp_str(buf, session_id);
    append_lp_str(buf, model_id);
    append_le32(buf, d_model);
    append_le32(buf, n_layers);
    append_le32(buf, requested_ctx_size);
    append_u8(buf, inter_dtype);
    append_u8(buf, final_dtype);
    append_le32(buf, static_cast<uint32_t>(stages.size()));
    for (const auto & st : stages) {
        const uint8_t role_flags = (st.is_head ? 1u : 0u) | (st.is_tail ? 2u : 0u);
        append_lp_str(buf, st.node_id);
        append_lp_vec(buf, st.pubkey);
        append_le32(buf, st.layer_start);
        append_le32(buf, st.layer_end);
        append_u8(buf, role_flags);
    }
    return sha384_bytes(buf.data(), buf.size());
}

Sha384Digest compute_pos_ids_hash(const std::vector<int32_t> & pos_ids) {
    if (pos_ids.empty()) return sha384_empty();
    std::vector<uint8_t> buf;
    buf.reserve(pos_ids.size() * 4);
    for (int32_t p : pos_ids) {
        append_le32(buf, static_cast<uint32_t>(p));
    }
    return sha384_bytes(buf.data(), buf.size());
}

Sha384Digest compute_payload_hash(const std::vector<uint8_t> & payload) {
    if (payload.empty()) return sha384_empty();
    return sha384_bytes(payload.data(), payload.size());
}

Sha384Digest compute_m_step(const Sha384Digest & session_ctx_hash,
                            uint32_t             turn_id,
                            uint32_t             step_id,
                            uint32_t             cert_n_tokens,
                            uint32_t             d_model,
                            const Sha384Digest & cert_pos_ids_hash) {
    std::vector<uint8_t> buf;
    buf.reserve(124);
    append_bytes(buf, "OGPA-STEP-V2", 12);
    append_bytes(buf, session_ctx_hash.data(), session_ctx_hash.size());
    append_le32(buf, turn_id);
    append_le32(buf, step_id);
    append_le32(buf, cert_n_tokens);
    append_le32(buf, d_model);
    append_bytes(buf, cert_pos_ids_hash.data(), cert_pos_ids_hash.size());
    return sha384_bytes(buf.data(), buf.size());
}

Sha384Digest compute_m_hop(const Sha384Digest &         session_ctx_hash,
                           const std::string &          sender_id,
                           const std::string &          receiver_id,
                           uint8_t                      msg_type,
                           uint8_t                      dtype,
                           uint8_t                      flags,
                           SigAlg                       sig_alg,
                           uint32_t                     turn_id,
                           uint32_t                     step_id,
                           uint32_t                     n_tokens,
                           uint32_t                     d_model,
                           uint32_t                     next_layer,
                           uint32_t                     n_pos,
                           uint32_t                     payload_bytes,
                           uint32_t                     cert_n_tokens,
                           const Sha384Digest &         actual_pos_hash,
                           const Sha384Digest &         payload_hash,
                           const Sha384Digest &         cert_pos_ids_hash,
                           const std::vector<uint8_t> & sig_head) {
    std::vector<uint8_t> buf;
    buf.reserve(320 + sig_head.size());
    append_bytes(buf, "OGPA-HOP-V2", 11);
    append_bytes(buf, session_ctx_hash.data(), session_ctx_hash.size());
    append_lp_str(buf, sender_id);
    append_lp_str(buf, receiver_id);
    append_u8(buf, msg_type);
    append_u8(buf, dtype);
    append_u8(buf, flags);
    append_u8(buf, static_cast<uint8_t>(sig_alg));
    append_le32(buf, turn_id);
    append_le32(buf, step_id);
    append_le32(buf, n_tokens);
    append_le32(buf, d_model);
    append_le32(buf, next_layer);
    append_le32(buf, n_pos);
    append_le32(buf, payload_bytes);
    append_le32(buf, cert_n_tokens);
    append_bytes(buf, actual_pos_hash.data(), actual_pos_hash.size());
    append_bytes(buf, payload_hash.data(), payload_hash.size());
    append_bytes(buf, cert_pos_ids_hash.data(), cert_pos_ids_hash.size());
    append_lp_vec(buf, sig_head);
    return sha384_bytes(buf.data(), buf.size());
}

Sha384Digest compute_m_hello(const Sha384Digest & session_ctx_hash,
                             const std::string &  sender_id,
                             const std::string &  receiver_id,
                             const uint8_t        n_srv[32]) {
    std::vector<uint8_t> buf;
    buf.reserve(128 + sender_id.size() + receiver_id.size());
    append_bytes(buf, "OGPA-HELLO-V2", 13);
    append_bytes(buf, session_ctx_hash.data(), session_ctx_hash.size());
    append_lp_str(buf, sender_id);
    append_lp_str(buf, receiver_id);
    append_bytes(buf, n_srv, 32);
    return sha384_bytes(buf.data(), buf.size());
}

std::vector<uint8_t> encode_commission_report_body(const std::vector<uint8_t> & raw_header,
                                                   const Sha384Digest &         actual_pos_hash,
                                                   const Sha384Digest &         payload_hash,
                                                   const std::string &          sender_id,
                                                   const std::string &          receiver_id) {
    std::vector<uint8_t> buf;
    buf.reserve(raw_header.size() + 96 + 4 + sender_id.size() + receiver_id.size());
    append_bytes(buf, raw_header.data(), raw_header.size());
    append_bytes(buf, actual_pos_hash.data(), actual_pos_hash.size());
    append_bytes(buf, payload_hash.data(), payload_hash.size());
    append_lp_str(buf, sender_id);
    append_lp_str(buf, receiver_id);
    return buf;
}

std::vector<uint8_t> encode_omission_report_body(uint32_t            turn_id,
                                                 uint32_t            expected_step,
                                                 const std::string & prev_node_id,
                                                 const std::string & reason) {
    std::vector<uint8_t> buf;
    buf.reserve(12 + prev_node_id.size() + reason.size());
    append_le32(buf, turn_id);
    append_le32(buf, expected_step);
    append_lp_str(buf, prev_node_id);
    append_lp_str(buf, reason);
    return buf;
}

Sha384Digest compute_m_report(const Sha384Digest &         session_ctx_hash,
                              const std::string &          reporter_id,
                              const std::string &          report_kind,
                              const std::vector<uint8_t> & canonical_body_bytes) {
    const Sha384Digest body_hash = sha384_bytes(canonical_body_bytes.data(), canonical_body_bytes.size());
    std::vector<uint8_t> buf;
    buf.reserve(128 + reporter_id.size() + report_kind.size());
    append_bytes(buf, "OGPA-REPORT-V2", 14);
    append_bytes(buf, session_ctx_hash.data(), session_ctx_hash.size());
    append_lp_str(buf, reporter_id);
    append_lp_str(buf, report_kind);
    append_bytes(buf, body_hash.data(), body_hash.size());
    return sha384_bytes(buf.data(), buf.size());
}

std::vector<std::string> evaluate_v1_v7(const SessionSecurityContext & ctx,
                                        const OgpaV2HeaderView &       hdr,
                                        const std::string &            sender_id,
                                        const std::string &            receiver_id,
                                        const Sha384Digest &           actual_pos_hash) {
    std::vector<std::string> violations;
    const StageRosterEntry * sender = ctx.stage_by_id(sender_id);
    const StageRosterEntry * head   = ctx.head_stage();
    if (!sender || !head) {
        violations.push_back("V2");
        return violations;
    }

    // V1: HeadStepCert validity and non-Tail token/pos match
    const Sha384Digest m_step = compute_m_step(
        ctx.session_ctx_hash, hdr.turn_id, hdr.step_id, hdr.cert_n_tokens, ctx.d_model, hdr.cert_pos_ids_hash);
    const bool head_sig_ok = verify_digest(ctx.sig_alg, head->pubkey, m_step, hdr.sig_head);
    if (!head_sig_ok ||
        (!sender->is_tail && (hdr.n_tokens != hdr.cert_n_tokens || actual_pos_hash != hdr.cert_pos_ids_hash))) {
        violations.push_back("V1");
    }

    // V2: Receiver & message type
    const std::string exp_recv = ctx.expected_receiver(sender_id);
    if (receiver_id != exp_recv ||
        (sender->is_tail && hdr.msg_type != kWireMsgFinalHidden) ||
        (!sender->is_tail && hdr.msg_type != kWireMsgIntermediate)) {
        violations.push_back("V2");
    }

    // V3: Algorithm, signature length, dtype, and flags
    if (hdr.sig_alg != static_cast<uint8_t>(ctx.sig_alg) ||
        hdr.sig_len != canonical_sig_len(ctx.sig_alg) ||
        (sender->is_tail && (hdr.dtype != ctx.final_dtype || hdr.flags != 1)) ||
        (!sender->is_tail && (hdr.dtype != ctx.inter_dtype || hdr.flags != 0))) {
        violations.push_back("V3");
    }

    // V4: Layer boundary & d_model
    if (hdr.next_layer != sender->layer_end || hdr.d_model != ctx.d_model) {
        violations.push_back("V4");
    }

    // V5: Overflow-safe shape & payload byte exactness
    if (sender->is_tail) {
        const uint64_t exp_bytes = static_cast<uint64_t>(ctx.d_model) * wire_dtype_bytes(ctx.final_dtype);
        if (hdr.n_tokens != 1 || hdr.n_pos != 0 || actual_pos_hash != sha384_empty() ||
            static_cast<uint64_t>(hdr.payload_bytes) != exp_bytes) {
            violations.push_back("V5");
        }
    } else {
        const uint64_t exp_bytes =
            static_cast<uint64_t>(hdr.n_tokens) * static_cast<uint64_t>(ctx.d_model) * wire_dtype_bytes(ctx.inter_dtype);
        if (hdr.n_tokens == 0 || hdr.n_pos != hdr.n_tokens ||
            static_cast<uint64_t>(hdr.payload_bytes) != exp_bytes) {
            violations.push_back("V5");
        }
    }

    // V6: Context window ceiling
    if (hdr.n_tokens > ctx.requested_ctx_size || hdr.cert_n_tokens > ctx.requested_ctx_size) {
        violations.push_back("V6");
    }

    // V7: Non-tail decode single-token invariant
    if (!sender->is_tail && hdr.step_id >= 1 && hdr.n_tokens != 1) {
        violations.push_back("V7");
    }

    return violations;
}

} // namespace distributed
} // namespace opengp
