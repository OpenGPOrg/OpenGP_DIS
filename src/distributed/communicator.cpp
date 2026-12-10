#include "distributed/communicator.h"
#include "distributed/tcp_communicator.h"
#include "ggml.h"

#include <cstring>

namespace opengp {
namespace distributed {

WireDtype parse_wire_dtype(const std::string & s) {
    if (s == "fp16" || s == "f16" || s == "FP16") return WireDtype::FP16;
    return WireDtype::FP32;
}

const char * wire_dtype_name(WireDtype dt) {
    return (dt == WireDtype::FP16) ? "fp16" : "fp32";
}

uint64_t hash_session_id(const std::string & session_str) {
    // FNV-1a 64-bit hash
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : session_str) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

WireActivationMsg encode_activation_packet(const reasoner::ActivationPacket & pkt,
                                           uint64_t                           session_id,
                                           uint32_t                           step_id,
                                           WireDtype                          dtype) {
    WireActivationMsg msg;
    msg.msg_type           = WireMsgType::ACT_INTERMEDIATE;
    msg.dtype              = dtype;
    msg.final_norm_applied = pkt.final_norm_applied;
    msg.session_id         = session_id;
    msg.step_id            = step_id;
    msg.n_tokens           = static_cast<uint32_t>(pkt.n_tokens);
    msg.d_model            = static_cast<uint32_t>(pkt.d_model);
    msg.next_layer         = static_cast<uint32_t>(pkt.next_layer);
    msg.pos_ids            = pkt.pos_ids;

    const size_t n_elems = pkt.hidden_states.size();
    if (dtype == WireDtype::FP16) {
        msg.payload.resize(n_elems * sizeof(ggml_fp16_t));
        if (n_elems > 0) {
            ggml_fp32_to_fp16_row(pkt.hidden_states.data(),
                                  reinterpret_cast<ggml_fp16_t *>(msg.payload.data()),
                                  static_cast<int64_t>(n_elems));
        }
    } else {
        msg.payload.resize(n_elems * sizeof(float));
        if (n_elems > 0) {
            std::memcpy(msg.payload.data(), pkt.hidden_states.data(), msg.payload.size());
        }
    }
    return msg;
}

WireActivationMsg encode_final_hidden(const std::vector<float> & last_hidden_vec,
                                      uint64_t                   session_id,
                                      uint32_t                   step_id,
                                      uint32_t                   next_layer,
                                      WireDtype                  dtype) {
    WireActivationMsg msg;
    msg.msg_type           = WireMsgType::ACT_FINAL_HIDDEN;
    msg.dtype              = dtype;
    msg.final_norm_applied = true;
    msg.session_id         = session_id;
    msg.step_id            = step_id;
    msg.n_tokens           = 1;
    msg.d_model            = static_cast<uint32_t>(last_hidden_vec.size());
    msg.next_layer         = next_layer;

    const size_t n_elems = last_hidden_vec.size();
    if (dtype == WireDtype::FP16) {
        msg.payload.resize(n_elems * sizeof(ggml_fp16_t));
        if (n_elems > 0) {
            ggml_fp32_to_fp16_row(last_hidden_vec.data(),
                                  reinterpret_cast<ggml_fp16_t *>(msg.payload.data()),
                                  static_cast<int64_t>(n_elems));
        }
    } else {
        msg.payload.resize(n_elems * sizeof(float));
        if (n_elems > 0) {
            std::memcpy(msg.payload.data(), last_hidden_vec.data(), msg.payload.size());
        }
    }
    return msg;
}

bool decode_activation_packet(const WireActivationMsg &  msg,
                              reasoner::ActivationPacket & out_pkt) {
    const size_t n_elems = static_cast<size_t>(msg.n_tokens) * static_cast<size_t>(msg.d_model);
    const size_t elem_sz = (msg.dtype == WireDtype::FP16) ? sizeof(ggml_fp16_t) : sizeof(float);
    if (msg.payload.size() != n_elems * elem_sz) return false;
    if (msg.pos_ids.size() != msg.n_tokens) return false;

    out_pkt.n_tokens           = msg.n_tokens;
    out_pkt.d_model            = msg.d_model;
    out_pkt.next_layer         = static_cast<int>(msg.next_layer);
    out_pkt.final_norm_applied = msg.final_norm_applied;
    out_pkt.pos_ids            = msg.pos_ids;
    out_pkt.hidden_states.resize(n_elems);

    if (n_elems > 0) {
        if (msg.dtype == WireDtype::FP16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(msg.payload.data()),
                                  out_pkt.hidden_states.data(),
                                  static_cast<int64_t>(n_elems));
        } else {
            std::memcpy(out_pkt.hidden_states.data(), msg.payload.data(), msg.payload.size());
        }
    }
    return true;
}

bool decode_final_hidden(const WireActivationMsg & msg,
                         std::vector<float> &      out_hidden_vec) {
    const size_t n_elems = static_cast<size_t>(msg.d_model);
    const size_t elem_sz = (msg.dtype == WireDtype::FP16) ? sizeof(ggml_fp16_t) : sizeof(float);
    if (msg.n_tokens != 1 || msg.payload.size() != n_elems * elem_sz) return false;

    out_hidden_vec.resize(n_elems);
    if (n_elems > 0) {
        if (msg.dtype == WireDtype::FP16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(msg.payload.data()),
                                  out_hidden_vec.data(),
                                  static_cast<int64_t>(n_elems));
        } else {
            std::memcpy(out_hidden_vec.data(), msg.payload.data(), msg.payload.size());
        }
    }
    return true;
}

std::unique_ptr<ICommunicator> create_communicator(const CommunicatorConfig & cfg, std::string & err) {
    if (cfg.transport == "ipv4_tcp" || cfg.transport.empty()) {
        return std::make_unique<Ipv4TcpCommunicator>();
    }
    if (cfg.transport == "vsi_p2p") {
        err = "Transport 'vsi_p2p' is reserved for Phase 2 WAN integration (use 'ipv4_tcp' in Phase 1).";
        return nullptr;
    }
    err = "Unknown communicator transport: " + cfg.transport;
    return nullptr;
}

} // namespace distributed
} // namespace opengp
