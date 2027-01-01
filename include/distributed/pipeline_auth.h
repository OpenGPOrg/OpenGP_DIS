#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace opengp {
namespace distributed {

// OGPA v2 signature algorithm identifiers (Rev 4 §3.1)
enum class SigAlg : uint8_t {
    NONE       = 0,
    ED448      = 1, // Default: RFC 8032 / FIPS 186-5 (>=384-bit, NIST acceptable)
    ECDSA_P384 = 2, // Optional: FIPS 186-5 / CNSA raw 96 B low-s r||s
    ED25519    = 3, // Legacy / Q3 ablation only (NIST deprecated Dec 2026)
    ML_DSA_44  = 4  // Reserved FIPS 204 PQC slot
};

using Sha384Digest = std::array<uint8_t, 48>;

bool        parse_sig_alg(const std::string & name, SigAlg & out);
const char * sig_alg_name(SigAlg alg);
size_t      canonical_pk_len(SigAlg alg);
uint16_t    canonical_sig_len(SigAlg alg);

std::string bytes_to_hex(const uint8_t * data, size_t len);
std::string bytes_to_hex(const std::vector<uint8_t> & data);
bool        hex_to_bytes(const std::string & hex, std::vector<uint8_t> & out);
std::string base64_encode(const uint8_t * data, size_t len);
bool        base64_decode(const std::string & b64, std::vector<uint8_t> & out);

bool        csprng_bytes(uint8_t * out, size_t len);
Sha384Digest sha384_bytes(const uint8_t * data, size_t len);
Sha384Digest sha384_empty();

// Explicit canonical & curve-membership public-key validation (Rev 4 §3.2)
bool validate_public_key(SigAlg alg, const uint8_t * pk, size_t len);
bool validate_public_key(SigAlg alg, const std::vector<uint8_t> & pk);

struct EvpPkeyHolder;

struct NodeKeypair {
    SigAlg                         alg = SigAlg::NONE;
    std::vector<uint8_t>           pubkey;
    std::shared_ptr<EvpPkeyHolder> key_handle;

    bool valid() const { return alg != SigAlg::NONE && !pubkey.empty() && key_handle != nullptr; }
};

struct NodeKeyRing {
    NodeKeypair ed448;
    NodeKeypair ecdsa_p384;
    NodeKeypair ed25519;

    bool generate_all();
    const NodeKeypair * for_alg(SigAlg alg) const;
};

bool generate_keypair(SigAlg alg, NodeKeypair & out);
bool keypair_from_seed(SigAlg alg, const uint8_t * seed, size_t seed_len, NodeKeypair & out);

bool sign_digest(const NodeKeypair & kp, const Sha384Digest & digest, std::vector<uint8_t> & out_sig);
bool verify_digest(SigAlg                       alg,
                   const std::vector<uint8_t> & pk,
                   const Sha384Digest &         digest,
                   const std::vector<uint8_t> & sig);

struct StageRosterEntry {
    std::string          node_id;
    std::vector<uint8_t> pubkey;
    uint32_t             layer_start = 0;
    uint32_t             layer_end   = 0;
    bool                 is_head     = false;
    bool                 is_tail     = false;
};

struct SessionSecurityContext {
    bool                          strict             = false;
    SigAlg                        sig_alg            = SigAlg::ED448;
    uint16_t                      sig_len            = 114;
    std::string                   session_id;
    std::string                   model_id;
    uint32_t                      d_model            = 0;
    uint32_t                      n_layers           = 0;
    uint32_t                      requested_ctx_size = 0;
    uint8_t                       inter_dtype        = 1; // 1 = FP16, 0 = FP32
    uint8_t                       final_dtype        = 0;
    std::vector<StageRosterEntry> stages;
    Sha384Digest                  session_ctx_hash{};

    const StageRosterEntry * stage_by_id(const std::string & node_id) const;
    const StageRosterEntry * head_stage() const;
    std::string              expected_receiver(const std::string & sender_id) const;
};

Sha384Digest compute_session_ctx_hash(SigAlg                               alg,
                                      const std::string &                  session_id,
                                      const std::string &                  model_id,
                                      uint32_t                             d_model,
                                      uint32_t                             n_layers,
                                      uint32_t                             requested_ctx_size,
                                      uint8_t                              inter_dtype,
                                      uint8_t                              final_dtype,
                                      const std::vector<StageRosterEntry> & stages);

Sha384Digest compute_pos_ids_hash(const std::vector<int32_t> & pos_ids);
Sha384Digest compute_payload_hash(const std::vector<uint8_t> & payload);

Sha384Digest compute_m_step(const Sha384Digest & session_ctx_hash,
                            uint32_t             turn_id,
                            uint32_t             step_id,
                            uint32_t             cert_n_tokens,
                            uint32_t             d_model,
                            const Sha384Digest & cert_pos_ids_hash);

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
                           const std::vector<uint8_t> & sig_head);

Sha384Digest compute_m_hello(const Sha384Digest & session_ctx_hash,
                             const std::string &  sender_id,
                             const std::string &  receiver_id,
                             const uint8_t        n_srv[32]);

std::vector<uint8_t> encode_commission_report_body(const std::vector<uint8_t> & raw_header,
                                                   const Sha384Digest &         actual_pos_hash,
                                                   const Sha384Digest &         payload_hash,
                                                   const std::string &          sender_id,
                                                   const std::string &          receiver_id);

std::vector<uint8_t> encode_omission_report_body(uint32_t            turn_id,
                                                 uint32_t            expected_step,
                                                 const std::string & prev_node_id,
                                                 const std::string & reason);

Sha384Digest compute_m_report(const Sha384Digest &         session_ctx_hash,
                              const std::string &          reporter_id,
                              const std::string &          report_kind,
                              const std::vector<uint8_t> & canonical_body_bytes);

// Lightweight header view for stateless V1-V7 evaluation (decoupled from communicator.h)
struct OgpaV2HeaderView {
    uint8_t              msg_type        = 0;
    uint8_t              dtype           = 0;
    uint8_t              flags           = 0;
    uint8_t              sig_alg         = 0;
    uint16_t             sig_len         = 0;
    uint32_t             turn_id         = 0;
    uint32_t             step_id         = 0;
    uint32_t             n_tokens        = 0;
    uint32_t             d_model         = 0;
    uint32_t             next_layer      = 0;
    uint32_t             n_pos           = 0;
    uint32_t             payload_bytes   = 0;
    uint32_t             cert_n_tokens   = 0;
    Sha384Digest         cert_pos_ids_hash{};
    std::vector<uint8_t> sig_head;
};

// Evaluate stateless commission predicates V1-V7 (Rev 4 §6.1). Empty vector => compliant.
std::vector<std::string> evaluate_v1_v7(const SessionSecurityContext & ctx,
                                        const OgpaV2HeaderView &       hdr,
                                        const std::string &            sender_id,
                                        const std::string &            receiver_id,
                                        const Sha384Digest &           actual_pos_hash);

} // namespace distributed
} // namespace opengp
