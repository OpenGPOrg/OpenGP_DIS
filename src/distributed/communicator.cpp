#include "distributed/communicator.h"
#include "distributed/tcp_communicator.h"
#ifdef OPENGP_HAS_LIBP2P
#include "distributed/libp2p_communicator.h"
#endif
#include "ggml.h"

#include <cstring>

namespace opengp {
namespace distributed {

namespace {

void write_u16(uint8_t * dst, uint16_t v) { std::memcpy(dst, &v, 2); }
void write_u32(uint8_t * dst, uint32_t v) { std::memcpy(dst, &v, 4); }
void write_u64(uint8_t * dst, uint64_t v) { std::memcpy(dst, &v, 8); }

uint16_t read_u16(const uint8_t * src) { uint16_t v; std::memcpy(&v, src, 2); return v; }
uint32_t read_u32(const uint8_t * src) { uint32_t v; std::memcpy(&v, src, 4); return v; }
uint64_t read_u64(const uint8_t * src) { uint64_t v; std::memcpy(&v, src, 8); return v; }

} // namespace

WireDtype parse_wire_dtype(const std::string & s) {
    if (s == "fp16" || s == "f16" || s == "FP16") return WireDtype::FP16;
    return WireDtype::FP32;
}

const char * wire_dtype_name(WireDtype dt) {
    return (dt == WireDtype::FP16) ? "fp16" : "fp32";
}

size_t wire_dtype_size(WireDtype dt) {
    return (dt == WireDtype::FP16) ? sizeof(ggml_fp16_t) : sizeof(float);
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
    msg.version            = 1;
    msg.msg_type           = WireMsgType::ACT_INTERMEDIATE;
    msg.dtype              = dtype;
    msg.final_norm_applied = pkt.final_norm_applied;
    msg.flags              = pkt.final_norm_applied ? 1 : 0;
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
    msg.version            = 1;
    msg.msg_type           = WireMsgType::ACT_FINAL_HIDDEN;
    msg.dtype              = dtype;
    msg.final_norm_applied = true;
    msg.flags              = 1;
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

bool decode_activation_packet(const WireActivationMsg &    msg,
                              reasoner::ActivationPacket & out_pkt) {
    const uint64_t n_elems = static_cast<uint64_t>(msg.n_tokens) * static_cast<uint64_t>(msg.d_model);
    const uint64_t elem_sz = static_cast<uint64_t>(wire_dtype_size(msg.dtype));
    if (elem_sz == 0 || n_elems > (UINT64_MAX / elem_sz)) return false;
    if (static_cast<uint64_t>(msg.payload.size()) != n_elems * elem_sz) return false;
    if (msg.pos_ids.size() != msg.n_tokens) return false;

    out_pkt.n_tokens           = msg.n_tokens;
    out_pkt.d_model            = msg.d_model;
    out_pkt.next_layer         = static_cast<int>(msg.next_layer);
    out_pkt.final_norm_applied = msg.final_norm_applied;
    out_pkt.pos_ids            = msg.pos_ids;
    out_pkt.hidden_states.resize(static_cast<size_t>(n_elems));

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
    const uint64_t n_elems = static_cast<uint64_t>(msg.d_model);
    const uint64_t elem_sz = static_cast<uint64_t>(wire_dtype_size(msg.dtype));
    if (elem_sz == 0 || n_elems > (UINT64_MAX / elem_sz)) return false;
    if (msg.n_tokens != 1 || static_cast<uint64_t>(msg.payload.size()) != n_elems * elem_sz) return false;

    out_hidden_vec.resize(static_cast<size_t>(n_elems));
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

bool serialize_wire_header(const WireActivationMsg & msg, std::vector<uint8_t> & out_hdr) {
    if (msg.version != 1 && msg.version != 2) return false;
    const uint8_t flags_byte = (msg.flags != 0) ? msg.flags : (msg.final_norm_applied ? 1 : 0);

    if (msg.version == 1) {
        out_hdr.resize(kOgpaV1HeaderBytes);
        uint8_t * h = out_hdr.data();
        write_u32(h + 0, kOgpaFrameMagic);
        h[4] = 1;
        h[5] = static_cast<uint8_t>(msg.msg_type);
        h[6] = static_cast<uint8_t>(msg.dtype);
        h[7] = flags_byte;
        write_u64(h + 8,  msg.session_id);
        write_u32(h + 16, msg.step_id);
        write_u32(h + 20, msg.n_tokens);
        write_u32(h + 24, msg.d_model);
        write_u32(h + 28, msg.next_layer);
        write_u32(h + 32, static_cast<uint32_t>(msg.pos_ids.size()));
        write_u32(h + 36, static_cast<uint32_t>(msg.payload.size()));
        return true;
    }

    // OGPA v2: 104 + 2 * sig_len bytes
    const uint16_t expected_sig_len = canonical_sig_len(static_cast<SigAlg>(msg.sig_alg));
    if (expected_sig_len == 0 || msg.sig_len != expected_sig_len) return false;
    if ((flags_byte & ~1u) != 0) return false;
    if (msg.sig_head.size() != msg.sig_len || msg.sig_sender.size() != msg.sig_len) return false;

    const size_t total_hdr = kOgpaV2PreambleSize + 2ULL * static_cast<size_t>(msg.sig_len);
    out_hdr.resize(total_hdr);
    uint8_t * h = out_hdr.data();

    write_u32(h + 0, kOgpaFrameMagic);
    h[4] = 2;
    h[5] = static_cast<uint8_t>(msg.msg_type);
    h[6] = static_cast<uint8_t>(msg.dtype);
    h[7] = flags_byte;
    write_u64(h + 8,  msg.session_id);
    write_u32(h + 16, msg.step_id);
    write_u32(h + 20, msg.n_tokens);
    write_u32(h + 24, msg.d_model);
    write_u32(h + 28, msg.next_layer);
    write_u32(h + 32, static_cast<uint32_t>(msg.pos_ids.size()));
    write_u32(h + 36, static_cast<uint32_t>(msg.payload.size()));
    write_u32(h + 40, msg.turn_id);
    write_u32(h + 44, msg.cert_n_tokens);
    h[48] = msg.sig_alg;
    h[49] = 0; // reserved0
    write_u16(h + 50, msg.sig_len);
    write_u32(h + 52, 0); // reserved1
    std::memcpy(h + 56, msg.cert_pos_ids_hash.data(), msg.cert_pos_ids_hash.size());
    std::memcpy(h + 104, msg.sig_head.data(), msg.sig_len);
    std::memcpy(h + 104 + msg.sig_len, msg.sig_sender.data(), msg.sig_len);
    return true;
}

bool parse_wire_header_preamble(const uint8_t *     data,
                                size_t              len,
                                const FrameLimits & limits,
                                WireActivationMsg & out_msg,
                                size_t &            out_sig_bytes,
                                uint32_t &          out_n_pos,
                                uint32_t &          out_payload_bytes) {
    out_sig_bytes     = 0;
    out_n_pos         = 0;
    out_payload_bytes = 0;
    if (!data || len < kOgpaV1HeaderBytes) return false;
    if (read_u32(data + 0) != kOgpaFrameMagic) return false;

    const uint8_t ver = data[4];
    if (ver != limits.required_version) return false;

    const uint8_t raw_type  = data[5];
    const uint8_t raw_dtype = data[6];
    const uint8_t raw_flags = data[7];
    if (ver == 2) {
        if ((raw_type != 1 && raw_type != 2) || (raw_dtype != 0 && raw_dtype != 1)) return false;
        if ((raw_flags & ~1u) != 0) return false;
    }

    out_msg                    = WireActivationMsg{};
    out_msg.version            = ver;
    out_msg.msg_type           = static_cast<WireMsgType>(raw_type);
    out_msg.dtype              = static_cast<WireDtype>(raw_dtype);
    out_msg.flags              = raw_flags;
    out_msg.final_norm_applied = (raw_flags & 1u) != 0;
    out_msg.session_id         = read_u64(data + 8);
    out_msg.step_id            = read_u32(data + 16);
    out_msg.n_tokens           = read_u32(data + 20);
    out_msg.d_model            = read_u32(data + 24);
    out_msg.next_layer         = read_u32(data + 28);
    out_n_pos                  = read_u32(data + 32);
    out_payload_bytes          = read_u32(data + 36);

    // Pre-allocation bounds check (Flaw #24)
    if (static_cast<size_t>(out_n_pos) > limits.max_n_pos ||
        static_cast<size_t>(out_payload_bytes) > limits.max_payload_bytes) {
        return false;
    }
    if (limits.enforce_exact_final_bytes) {
        if (out_n_pos != 0 || static_cast<size_t>(out_payload_bytes) != limits.exact_final_payload_bytes) {
            return false;
        }
    }

    if (ver == 1) {
        return true;
    }

    // OGPA v2 preamble bytes [40..103]
    if (len < kOgpaV2PreambleSize) return false;
    out_msg.turn_id       = read_u32(data + 40);
    out_msg.cert_n_tokens = read_u32(data + 44);
    out_msg.sig_alg       = data[48];
    const uint8_t  res0   = data[49];
    out_msg.sig_len       = read_u16(data + 50);
    const uint32_t res1   = read_u32(data + 52);
    if (res0 != 0 || res1 != 0) return false;

    const uint16_t canon_len = canonical_sig_len(static_cast<SigAlg>(out_msg.sig_alg));
    if (canon_len == 0 || out_msg.sig_len != canon_len) return false;
    if (limits.required_sig_alg != 0 && out_msg.sig_alg != limits.required_sig_alg) return false;
    if (limits.required_sig_len != 0 && out_msg.sig_len != limits.required_sig_len) return false;

    std::memcpy(out_msg.cert_pos_ids_hash.data(), data + 56, out_msg.cert_pos_ids_hash.size());
    out_sig_bytes = 2ULL * static_cast<size_t>(out_msg.sig_len);
    return true;
}

bool serialize_wire_msg(const WireActivationMsg & msg,
                        size_t                    max_payload_bytes,
                        std::vector<uint8_t> &    out_bytes) {
    if (msg.payload.size() > max_payload_bytes || msg.pos_ids.size() > 1048576) {
        return false;
    }
    std::vector<uint8_t> hdr;
    if (!serialize_wire_header(msg, hdr)) return false;

    const size_t pos_bytes = msg.pos_ids.size() * sizeof(int32_t);
    out_bytes.resize(hdr.size() + pos_bytes + msg.payload.size());
    std::memcpy(out_bytes.data(), hdr.data(), hdr.size());
    if (pos_bytes > 0) {
        std::memcpy(out_bytes.data() + hdr.size(), msg.pos_ids.data(), pos_bytes);
    }
    if (!msg.payload.empty()) {
        std::memcpy(out_bytes.data() + hdr.size() + pos_bytes, msg.payload.data(), msg.payload.size());
    }
    return true;
}

bool deserialize_wire_msg(const uint8_t *     data,
                          size_t              len,
                          const FrameLimits & limits,
                          WireActivationMsg & out_msg) {
    size_t   sig_bytes = 0;
    uint32_t n_pos     = 0;
    uint32_t pay_bytes = 0;
    if (!parse_wire_header_preamble(data, len, limits, out_msg, sig_bytes, n_pos, pay_bytes)) {
        return false;
    }
    const size_t preamble_len = (out_msg.version == 2) ? kOgpaV2PreambleSize : kOgpaV1HeaderBytes;
    const size_t hdr_len      = preamble_len + sig_bytes;
    const uint64_t pos_bytes  = static_cast<uint64_t>(n_pos) * sizeof(int32_t);
    const uint64_t expected   = static_cast<uint64_t>(hdr_len) + pos_bytes + static_cast<uint64_t>(pay_bytes);
    if (static_cast<uint64_t>(len) != expected) return false;

    if (out_msg.version == 2) {
        out_msg.sig_head.assign(data + kOgpaV2PreambleSize,
                                data + kOgpaV2PreambleSize + out_msg.sig_len);
        out_msg.sig_sender.assign(data + kOgpaV2PreambleSize + out_msg.sig_len,
                                  data + kOgpaV2PreambleSize + 2ULL * out_msg.sig_len);
    }

    out_msg.pos_ids.resize(n_pos);
    if (n_pos > 0) {
        std::memcpy(out_msg.pos_ids.data(), data + hdr_len, static_cast<size_t>(pos_bytes));
    }
    out_msg.payload.resize(pay_bytes);
    if (pay_bytes > 0) {
        std::memcpy(out_msg.payload.data(), data + hdr_len + static_cast<size_t>(pos_bytes), pay_bytes);
    }
    return true;
}

bool deserialize_wire_msg(const uint8_t *     data,
                          size_t              len,
                          size_t              max_payload_bytes,
                          WireActivationMsg & out_msg) {
    FrameLimits limits;
    limits.required_version  = 1;
    limits.max_n_pos         = 1048576;
    limits.max_payload_bytes = max_payload_bytes;
    return deserialize_wire_msg(data, len, limits, out_msg);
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
