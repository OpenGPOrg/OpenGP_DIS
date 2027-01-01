#pragma once

#include "distributed/config.h"
#include "distributed/pipeline_auth.h"
#include "reasoner/reasoner_engine.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace opengp {
namespace distributed {

enum class WireMsgType : uint8_t {
    ACT_INTERMEDIATE = 1, // Layer boundary ActivationPacket -> next peer
    ACT_FINAL_HIDDEN = 2  // Tail -> Head [1 x d_model] last-token hidden state
};

enum class WireDtype : uint8_t {
    FP32 = 0,
    FP16 = 1
};

enum class RecvStatus : uint8_t {
    OK              = 0,
    TIMEOUT         = 1,
    MALFORMED_FRAME = 2,
    TRANSPORT_ERROR = 3
};

struct FrameLimits {
    uint8_t  required_version          = 1;
    uint8_t  required_sig_alg          = 0;
    uint16_t required_sig_len          = 0;
    size_t   max_n_pos                 = 1048576;
    size_t   max_payload_bytes         = 64ULL * 1024ULL * 1024ULL;
    bool     enforce_exact_final_bytes = false;
    size_t   exact_final_payload_bytes = 0;
};

struct WireActivationMsg {
    uint8_t              version            = 1; // 1 = OGPA v1 (40 B), 2 = OGPA v2 (104 + 2*sig_len B)
    WireMsgType          msg_type           = WireMsgType::ACT_INTERMEDIATE;
    WireDtype            dtype              = WireDtype::FP16;
    bool                 final_norm_applied = false;
    uint8_t              flags              = 0;
    uint64_t             session_id         = 0; // FNV-1a 64-bit hash of session_id string
    uint32_t             step_id            = 0;
    uint32_t             n_tokens           = 0;
    uint32_t             d_model            = 0;
    uint32_t             next_layer         = 0;
    std::vector<int32_t> pos_ids;
    std::vector<uint8_t> payload; // Contiguous [n_tokens * d_model] in FP32 or FP16

    // OGPA v2 authentication block (used when version == 2)
    uint32_t             turn_id       = 0;
    uint32_t             cert_n_tokens = 0;
    uint8_t              sig_alg       = 0;
    uint16_t             sig_len       = 0;
    Sha384Digest         cert_pos_ids_hash{};
    std::vector<uint8_t> sig_head;
    std::vector<uint8_t> sig_sender;

    OgpaV2HeaderView to_v2_header_view() const {
        OgpaV2HeaderView v;
        v.msg_type          = static_cast<uint8_t>(msg_type);
        v.dtype             = static_cast<uint8_t>(dtype);
        v.flags             = flags;
        v.sig_alg           = sig_alg;
        v.sig_len           = sig_len;
        v.turn_id           = turn_id;
        v.step_id           = step_id;
        v.n_tokens          = n_tokens;
        v.d_model           = d_model;
        v.next_layer        = next_layer;
        v.n_pos             = static_cast<uint32_t>(pos_ids.size());
        v.payload_bytes     = static_cast<uint32_t>(payload.size());
        v.cert_n_tokens     = cert_n_tokens;
        v.cert_pos_ids_hash = cert_pos_ids_hash;
        v.sig_head          = sig_head;
        return v;
    }
};

constexpr uint32_t kOgpaFrameMagic     = 0x4150474FU; // "OGPA" little-endian
constexpr size_t   kOgpaV1HeaderBytes  = 40;
constexpr size_t   kOgpaV2PreambleSize = 104;         // 40 B base + 64 B auth preamble before sig_head

WireDtype    parse_wire_dtype(const std::string & s);
const char * wire_dtype_name(WireDtype dt);
size_t       wire_dtype_size(WireDtype dt);

uint64_t hash_session_id(const std::string & session_str);

// Convert ActivationPacket <-> WireActivationMsg (handles FP32 <-> FP16 via GGML)
WireActivationMsg encode_activation_packet(const reasoner::ActivationPacket & pkt,
                                           uint64_t                           session_id,
                                           uint32_t                           step_id,
                                           WireDtype                          dtype);

WireActivationMsg encode_final_hidden(const std::vector<float> & last_hidden_vec,
                                      uint64_t                   session_id,
                                      uint32_t                   step_id,
                                      uint32_t                   next_layer,
                                      WireDtype                  dtype);

bool decode_activation_packet(const WireActivationMsg &    msg,
                              reasoner::ActivationPacket & out_pkt);

bool decode_final_hidden(const WireActivationMsg & msg,
                         std::vector<float> &      out_hidden_vec);

// Shared OGPA v1 / v2 header & full-frame framing helpers across all transports
bool serialize_wire_header(const WireActivationMsg & msg, std::vector<uint8_t> & out_hdr);

bool parse_wire_header_preamble(const uint8_t *     data,
                                size_t              len,
                                const FrameLimits & limits,
                                WireActivationMsg & out_msg,
                                size_t &            out_sig_bytes,
                                uint32_t &          out_n_pos,
                                uint32_t &          out_payload_bytes);

bool serialize_wire_msg(const WireActivationMsg & msg,
                        size_t                    max_payload_bytes,
                        std::vector<uint8_t> &    out_bytes);

bool deserialize_wire_msg(const uint8_t *     data,
                          size_t              len,
                          const FrameLimits & limits,
                          WireActivationMsg & out_msg);

bool deserialize_wire_msg(const uint8_t *     data,
                          size_t              len,
                          size_t              max_payload_bytes,
                          WireActivationMsg & out_msg);

struct CommTrafficStats {
    uint64_t tx_bytes   = 0;
    uint64_t rx_bytes   = 0;
    uint64_t tx_packets = 0;
    uint64_t rx_packets = 0;
};

// Abstract node_id-addressed peer communicator (IPv4 TCP | libp2p)
class ICommunicator {
public:
    virtual ~ICommunicator() = default;

    // Optional early host initialization before Coordinator REGISTER (so advertised_endpoint() is known).
    virtual bool        pre_register_init(const CommunicatorConfig & cfg) { (void)cfg; return true; }
    virtual std::string advertised_endpoint() const { return ""; }

    virtual bool init(const CommunicatorConfig & cfg, const std::string & self_node_id) = 0;

    virtual void set_frame_limits(const FrameLimits & limits) { (void)limits; }

    virtual void update_peer_directory(const std::unordered_map<std::string, std::string> & id_to_endpoint) = 0;

    // Called during ASSIGN_STAGE -> STAGE_READY window.
    virtual bool prepare_links(const std::string & prev_node_id,
                               const std::string & next_node_id,
                               const std::string & head_node_id) = 0;

    virtual bool send_packet(const std::string & peer_node_id, const WireActivationMsg & msg) = 0;

    virtual bool recv_packet(const std::string & expected_peer_id,
                             WireActivationMsg & out_msg,
                             int                 timeout_ms,
                             RecvStatus *        out_status = nullptr) = 0;

    virtual CommTrafficStats get_traffic_stats() const = 0;
    virtual void             reset_traffic_stats()     = 0;

    virtual void interrupt_recv()  {}
    virtual void interrupt_send()  {}
    virtual void abort_active_io() {}

    virtual void reset_links() = 0;
    virtual void close_all()   = 0;
};

std::unique_ptr<ICommunicator> create_communicator(const CommunicatorConfig & cfg, std::string & err);

} // namespace distributed
} // namespace opengp
