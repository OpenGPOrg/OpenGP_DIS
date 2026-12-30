#pragma once

#include "distributed/config.h"
#include "reasoner/reasoner_engine.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace opengp {
namespace distributed {

enum class WireMsgType : uint8_t {
    ACT_INTERMEDIATE     = 1, // Layer boundary ActivationPacket -> next peer during prefil it may send multi token packet along with pos
    ACT_FINAL_HIDDEN     = 2, // Tail -> Head [1 x d_model] last-token hidden state it is became a special type since it only sends 1 token size packet without pos
    ACT_ACK              = 3, // Pre-compute receiver -> sender liveness ACK (4-byte packet_id in payload, 44B total on wire)
    ACT_TAIL_REPLAY      = 4, // Recovery: upstream prev_node -> replacement node unflushed tail (hydrate KV only, do not forward)
    ACT_SAMPLED_TOKEN    = 5, // Tail -> Head 4-byte sampled int32 token ID (when lm_head + sampler run on Tail)
    ACT_EVAL_FINAL_BATCH = 6  // Eval-only: Tail -> Head [n_tokens x d_model] final hidden states in final_dtype
};

inline bool is_final_response_msg(WireMsgType t) {
    return t == WireMsgType::ACT_FINAL_HIDDEN ||
           t == WireMsgType::ACT_SAMPLED_TOKEN ||
           t == WireMsgType::ACT_EVAL_FINAL_BATCH;
}

enum class WireDtype : uint8_t { // it need to be selected via configuraion
    FP32 = 0,
    FP16 = 1
};

struct WireActivationMsg {
    WireMsgType          msg_type           = WireMsgType::ACT_INTERMEDIATE;
    WireDtype            dtype              = WireDtype::FP16;
    bool                 final_norm_applied = false;
    uint64_t             session_id         = 0;
    uint32_t             step_id            = 0;
    uint32_t             n_tokens           = 0;
    uint32_t             d_model            = 0;
    uint32_t             next_layer         = 0;
    std::vector<int32_t> pos_ids;
    std::vector<uint8_t> payload; // Contiguous [n_tokens * d_model] in FP32 or FP16
};

WireDtype parse_wire_dtype(const std::string & s);
const char * wire_dtype_name(WireDtype dt);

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

bool decode_activation_packet(const WireActivationMsg &  msg,
                              reasoner::ActivationPacket & out_pkt);

bool decode_final_hidden(const WireActivationMsg & msg,
                         std::vector<float> &      out_hidden_vec);

WireActivationMsg encode_eval_final_batch(const std::vector<float> &   hidden_states,
                                          const std::vector<int32_t> & pos_ids,
                                          size_t                       n_tokens,
                                          size_t                       d_model,
                                          uint64_t                     session_id,
                                          uint32_t                     step_id,
                                          uint32_t                     next_layer,
                                          WireDtype                    dtype);

bool decode_eval_final_batch(const WireActivationMsg & msg,
                             std::vector<float> &      out_hidden_states,
                             std::vector<int32_t> &    out_pos_ids,
                             size_t &                  out_n_tokens,
                             size_t &                  out_d_model);

// Tiny 44-byte pre-compute acknowledgement (4-byte little-endian packet_id in payload)
WireActivationMsg encode_ack(uint64_t session_id,
                             uint32_t step_id,
                             uint32_t next_layer,
                             uint32_t packet_id);

bool decode_ack(const WireActivationMsg & msg,
                uint32_t &                out_packet_id);

// Tiny 44-byte offloaded sampled token response (4-byte little-endian int32 token_id in payload)
WireActivationMsg encode_sampled_token(int32_t  token_id,
                                       uint64_t session_id,
                                       uint32_t step_id,
                                       uint32_t next_layer);

bool decode_sampled_token(const WireActivationMsg & msg,
                          int32_t &                 out_token_id);

// Checkpoints always serialize to OGPA v1. Only negotiated network links accept v2.
bool serialize_wire_msg(const WireActivationMsg & msg,
                        size_t                    max_payload_bytes,
                        std::vector<uint8_t> &    out_bytes);
bool deserialize_wire_msg(const uint8_t *     data,
                          size_t              len,
                          size_t              max_payload_bytes,
                          WireActivationMsg & out_msg,
                          bool allow_compression = false);

struct CommTrafficStats {
    uint64_t tx_bytes   = 0;
    uint64_t rx_bytes   = 0;
    uint64_t tx_packets = 0;
    uint64_t rx_packets = 0;
};

class WireAuditTap;

// Abstract node_id-addressed peer communicator (IPv4 TCP | libp2p)
class ICommunicator {
public:
    virtual ~ICommunicator() = default;

    void set_wire_tap(WireAuditTap * tap) { wire_tap_ = tap; }
    WireAuditTap * get_wire_tap() const { return wire_tap_; }

    // Optional early host initialization before Coordinator REGISTER (so advertised_endpoint() is known).
    virtual bool pre_register_init(const CommunicatorConfig & cfg) { (void)cfg; return true; }
    virtual std::string advertised_endpoint() const { return ""; }

    virtual bool init(const CommunicatorConfig & cfg, const std::string & self_node_id) = 0;

    virtual void update_peer_directory(const std::unordered_map<std::string, std::string> & id_to_endpoint) = 0;

    // Called during ASSIGN_STAGE -> STAGE_READY window.
    virtual bool prepare_links(const std::string & prev_node_id,
                               const std::string & next_node_id,
                               const std::string & head_node_id) = 0;

    // Negotiated independently for the two directions, refreshed on replacement.
    void set_compression_peers(const std::string & sender, const std::string & receiver);

    // ack_bytes excludes the fixed header and transport prefix, as required by AckTimeoutStrategy.
    virtual bool send_packet(const std::string & peer_node_id, const WireActivationMsg & msg,
                             size_t * ack_bytes = nullptr) = 0;

    virtual bool recv_packet(const std::string & expected_peer_id,
                             WireActivationMsg & out_msg,
                             int                 timeout_ms) = 0;

    virtual CommTrafficStats get_traffic_stats() const = 0;
    virtual void reset_traffic_stats() = 0;

    // Optional peer-delegated activity-gated health monitor (supported on libp2p via /ipfs/ping/1.0.0).
    virtual bool supports_peer_monitor() const { return false; }
    virtual void start_peer_monitor(const std::string & peer_node_id, int interval_ms, int timeout_ms) {
        (void)peer_node_id; (void)interval_ms; (void)timeout_ms;
    }
    virtual void stop_peer_monitor(const std::string & peer_node_id) { (void)peer_node_id; }
    virtual void stop_all_peer_monitors() {}
    virtual bool poll_peer_monitor_fault(std::string & out_peer_node_id, std::string & out_reason) {
        (void)out_peer_node_id; (void)out_reason; return false;
    }
    virtual bool reconnect_peer(const std::string & peer_node_id) { (void)peer_node_id; return false; }
    virtual void get_peer_monitor_stats(uint64_t & out_pings_sent, uint64_t & out_pings_skipped) const {
        out_pings_sent = 0; out_pings_skipped = 0;
    }

    virtual void reset_links() = 0;
    virtual void close_all() = 0;

protected:
    bool compress_to(const std::string & peer) const;
    bool decompress_from(const std::string & peer) const;
    WireAuditTap * wire_tap_ = nullptr;

private:
    mutable std::mutex codec_mu_;
    std::string compressed_sender_;
    std::string compressed_receiver_;
};

std::unique_ptr<ICommunicator> create_communicator(const CommunicatorConfig & cfg, std::string & err);

} // namespace distributed
} // namespace opengp
