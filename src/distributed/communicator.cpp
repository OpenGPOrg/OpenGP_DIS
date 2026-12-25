#include "distributed/communicator.h"
#include "distributed/tcp_communicator.h"
#ifdef OPENGP_HAS_LIBP2P
#include "distributed/libp2p_communicator.h"
#endif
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

WireActivationMsg encode_ack(uint64_t session_id,
                             uint32_t step_id,
                             uint32_t next_layer,
                             uint32_t packet_id) {
    WireActivationMsg msg;
    msg.msg_type           = WireMsgType::ACT_ACK;
    msg.dtype              = WireDtype::FP32;
    msg.final_norm_applied = false;
    msg.session_id         = session_id;
    msg.step_id            = step_id;
    msg.n_tokens           = 0;
    msg.d_model            = 0;
    msg.next_layer         = next_layer;
    msg.payload.resize(4);
    msg.payload[0] = static_cast<uint8_t>(packet_id & 0xFFu);
    msg.payload[1] = static_cast<uint8_t>((packet_id >> 8) & 0xFFu);
    msg.payload[2] = static_cast<uint8_t>((packet_id >> 16) & 0xFFu);
    msg.payload[3] = static_cast<uint8_t>((packet_id >> 24) & 0xFFu);
    return msg;
}

bool decode_ack(const WireActivationMsg & msg,
                uint32_t &                out_packet_id) {
    if (msg.msg_type != WireMsgType::ACT_ACK || msg.payload.size() != 4) {
        return false;
    }
    out_packet_id = static_cast<uint32_t>(msg.payload[0])
                  | (static_cast<uint32_t>(msg.payload[1]) << 8)
                  | (static_cast<uint32_t>(msg.payload[2]) << 16)
                  | (static_cast<uint32_t>(msg.payload[3]) << 24);
    return true;
}

WireActivationMsg encode_sampled_token(int32_t  token_id,
                                       uint64_t session_id,
                                       uint32_t step_id,
                                       uint32_t next_layer) {
    WireActivationMsg msg;
    msg.msg_type           = WireMsgType::ACT_SAMPLED_TOKEN;
    msg.dtype              = WireDtype::FP32;
    msg.final_norm_applied = true;
    msg.session_id         = session_id;
    msg.step_id            = step_id;
    msg.n_tokens           = 1;
    msg.d_model            = 0;
    msg.next_layer         = next_layer;
    msg.payload.resize(sizeof(int32_t));
    std::memcpy(msg.payload.data(), &token_id, sizeof(int32_t));
    return msg;
}

bool decode_sampled_token(const WireActivationMsg & msg,
                          int32_t &                 out_token_id) {
    if (msg.msg_type != WireMsgType::ACT_SAMPLED_TOKEN || msg.payload.size() != sizeof(int32_t)) {
        return false;
    }
    std::memcpy(&out_token_id, msg.payload.data(), sizeof(int32_t));
    return true;
}

bool serialize_wire_msg(const WireActivationMsg & msg,
                        size_t                    max_payload_bytes,
                        std::vector<uint8_t> &    out_bytes) {
    if (msg.payload.size() > max_payload_bytes || msg.pos_ids.size() > 1048576) {
        return false;
    }
    const size_t pos_bytes = msg.pos_ids.size() * sizeof(int32_t);
    out_bytes.resize(40 + pos_bytes + msg.payload.size());
    uint8_t * h = out_bytes.data();

    const uint32_t magic      = 0x4150474FU;
    const uint32_t n_pos      = static_cast<uint32_t>(msg.pos_ids.size());
    const uint32_t pay_bytes  = static_cast<uint32_t>(msg.payload.size());
    std::memcpy(h + 0, &magic, 4);
    h[4] = 1;
    h[5] = static_cast<uint8_t>(msg.msg_type);
    h[6] = static_cast<uint8_t>(msg.dtype);
    h[7] = msg.final_norm_applied ? 1 : 0;
    std::memcpy(h + 8,  &msg.session_id, 8);
    std::memcpy(h + 16, &msg.step_id,    4);
    std::memcpy(h + 20, &msg.n_tokens,   4);
    std::memcpy(h + 24, &msg.d_model,    4);
    std::memcpy(h + 28, &msg.next_layer, 4);
    std::memcpy(h + 32, &n_pos,          4);
    std::memcpy(h + 36, &pay_bytes,      4);

    if (pos_bytes > 0) {
        std::memcpy(h + 40, msg.pos_ids.data(), pos_bytes);
    }
    if (pay_bytes > 0) {
        std::memcpy(h + 40 + pos_bytes, msg.payload.data(), pay_bytes);
    }
    return true;
}

bool deserialize_wire_msg(const uint8_t *     data,
                          size_t              len,
                          size_t              max_payload_bytes,
                          WireActivationMsg & out_msg) {
    if (!data || len < 40) return false;
    uint32_t magic = 0;
    std::memcpy(&magic, data + 0, 4);
    if (magic != 0x4150474FU || data[4] != 1) return false;

    out_msg.msg_type           = static_cast<WireMsgType>(data[5]);
    out_msg.dtype              = static_cast<WireDtype>(data[6]);
    out_msg.final_norm_applied = (data[7] & 1) != 0;
    std::memcpy(&out_msg.session_id, data + 8,  8);
    std::memcpy(&out_msg.step_id,    data + 16, 4);
    std::memcpy(&out_msg.n_tokens,   data + 20, 4);
    std::memcpy(&out_msg.d_model,    data + 24, 4);
    std::memcpy(&out_msg.next_layer, data + 28, 4);
    uint32_t n_pos = 0, pay_bytes = 0;
    std::memcpy(&n_pos,     data + 32, 4);
    std::memcpy(&pay_bytes, data + 36, 4);

    if (n_pos > 1048576 || pay_bytes > max_payload_bytes) return false;
    const size_t expected = 40 + static_cast<size_t>(n_pos) * sizeof(int32_t) + pay_bytes;
    if (len != expected) return false;

    out_msg.pos_ids.resize(n_pos);
    if (n_pos > 0) {
        std::memcpy(out_msg.pos_ids.data(), data + 40, n_pos * sizeof(int32_t));
    }
    out_msg.payload.resize(pay_bytes);
    if (pay_bytes > 0) {
        std::memcpy(out_msg.payload.data(), data + 40 + n_pos * sizeof(int32_t), pay_bytes);
    }
    return true;
}

std::unique_ptr<ICommunicator> create_communicator(const CommunicatorConfig & cfg, std::string & err) {
    if (cfg.transport == "ipv4_tcp" || cfg.transport.empty()) {
        return std::make_unique<Ipv4TcpCommunicator>();
    }
    if (cfg.transport == "libp2p") {
#ifdef OPENGP_HAS_LIBP2P
        return std::make_unique<Libp2pCommunicator>();
#else
        err = "libp2p transport requested, but OpenGP was built without Go/OPENGP_LIBP2P";
        return nullptr;
#endif
    }
    err = "Unknown communicator transport: " + cfg.transport;
    return nullptr;
}

} // namespace distributed
} // namespace opengp
