#include "distributed/activation_codec.h"

#include <cstring>
#ifdef OPENGP_HAS_ZSTD
#include <zstd.h>
#include <zlib.h>
#endif

namespace opengp::distributed {
namespace {
constexpr uint32_t kMagic = 0x4150474FU;
constexpr uint32_t kMaxPositions = 1048576;
constexpr size_t kMinBytes = 4096;
constexpr uint8_t kSplitFlag = 2;

bool eligible(const WireActivationMsg & msg, uint32_t positions, size_t limit, size_t & bytes) {
    if (msg.msg_type != WireMsgType::ACT_INTERMEDIATE || msg.final_norm_applied ||
        msg.step_id != 0 || msg.n_tokens < 2 || msg.n_tokens != positions || !msg.d_model ||
        (msg.dtype != WireDtype::FP16 && msg.dtype != WireDtype::FP32)) return false;

    const size_t width = msg.dtype == WireDtype::FP16 ? 2 : 4;
    if (msg.d_model > limit / width / msg.n_tokens) return false;
    bytes = width * msg.d_model * msg.n_tokens;
    return bytes >= kMinBytes && bytes <= UINT32_MAX;
}

#ifdef OPENGP_HAS_ZSTD
// Keep the low half of every word literal and group the upper bytes by plane.
// CRC covers the original payload, including the literal section outside Zstd.
void split_compress(const WireActivationMsg & msg, std::vector<uint8_t> & out) {
    const auto & raw = msg.payload;
    const size_t half = raw.size() / 2;
    std::vector<uint8_t> high(half);
    out.resize(raw.size());
    if (msg.dtype == WireDtype::FP16) {
        for (size_t i = 0; i < half; ++i) {
            out[i] = raw[2*i];
            high[i] = raw[2*i+1];
        }
    } else {
        for (size_t i = 0; i < half/2; ++i) {
            out[2*i] = raw[4*i];
            out[2*i+1] = raw[4*i+1];
            high[i] = raw[4*i+2];
            high[half/2+i] = raw[4*i+3];
        }
    }
    // Bound the destination so an expanding frame falls back to raw.
    const size_t n = ZSTD_compress(out.data()+half, half-5, high.data(), half, 1);
    if (ZSTD_isError(n)) {
        out.clear();
        return;
    }
    const uint32_t crc = crc32(0, raw.data(), static_cast<uInt>(raw.size()));
    std::memcpy(out.data()+half+n, &crc, sizeof(crc));
    out.resize(half+n+sizeof(crc));
}
#endif
} // namespace

bool activation_codec_available() {
#ifdef OPENGP_HAS_ZSTD
    // OGPA v1 uses native fields. Only negotiate v2 with little-endian nodes.
    const uint16_t one = 1;
    return *reinterpret_cast<const uint8_t *>(&one) == 1;
#else
    return false;
#endif
}

bool OutgoingFrame::prepare(const WireActivationMsg & msg, size_t limit, bool allow_compression) {
    compressed.clear();
    if (msg.payload.size() > limit || msg.payload.size() > UINT32_MAX ||
        msg.pos_ids.size() > kMaxPositions) return false;

    const uint32_t n_pos = static_cast<uint32_t>(msg.pos_ids.size());
#ifdef OPENGP_HAS_ZSTD
    size_t bytes = 0;
    if (allow_compression && activation_codec_available() && eligible(msg, n_pos, limit, bytes) &&
        bytes == msg.payload.size()) {
        split_compress(msg, compressed);
    }
#else
    (void)allow_compression;
#endif
    const uint32_t pay_bytes = static_cast<uint32_t>(payload(msg).size());
    auto * h = header.data();
    std::memcpy(h, &kMagic, 4);
    h[4] = compressed.empty() ? 1 : 2;
    h[5] = static_cast<uint8_t>(msg.msg_type);
    h[6] = static_cast<uint8_t>(msg.dtype);
    h[7] = compressed.empty() ? uint8_t(msg.final_norm_applied) : kSplitFlag;
    std::memcpy(h + 8,  &msg.session_id, 8);
    std::memcpy(h + 16, &msg.step_id,    4);
    std::memcpy(h + 20, &msg.n_tokens,   4);
    std::memcpy(h + 24, &msg.d_model,    4);
    std::memcpy(h + 28, &msg.next_layer, 4);
    std::memcpy(h + 32, &n_pos,          4);
    std::memcpy(h + 36, &pay_bytes,      4);
    return true;
}

void OutgoingFrame::flatten(const WireActivationMsg & msg, std::vector<uint8_t> & out) const {
    const auto & body = payload(msg);
    const size_t pos_bytes = msg.pos_ids.size() * sizeof(int32_t);
    out.resize(header.size() + pos_bytes + body.size());
    std::memcpy(out.data(), header.data(), header.size());
    auto * dst = out.data() + header.size();
    if (pos_bytes) std::memcpy(dst, msg.pos_ids.data(), pos_bytes);
    if (!body.empty()) std::memcpy(dst + pos_bytes, body.data(), body.size());
}

bool IncomingFrame::parse(const uint8_t * h, size_t limit, bool allow_compression, WireActivationMsg & msg) {
    uint32_t magic;
    std::memcpy(&magic, h, 4);
    if (magic != kMagic) return false;
    raw_bytes = 0;
    msg.msg_type = static_cast<WireMsgType>(h[5]);
    msg.dtype = static_cast<WireDtype>(h[6]);
    msg.final_norm_applied = (h[7] & 1) != 0;
    std::memcpy(&msg.session_id, h + 8, 8);
    std::memcpy(&msg.step_id, h + 16, 4);
    std::memcpy(&msg.n_tokens, h + 20, 4);
    std::memcpy(&msg.d_model, h + 24, 4);
    std::memcpy(&msg.next_layer, h + 28, 4);
    std::memcpy(&positions, h + 32, 4);
    std::memcpy(&payload_bytes, h + 36, 4);
    if (positions > kMaxPositions || payload_bytes > limit) return false;
    if (h[4] == 1) return h[7] <= 1;
    return h[4] == 2 && h[7] == kSplitFlag && allow_compression && activation_codec_available() &&
           eligible(msg, positions, limit, raw_bytes) &&
           payload_bytes > raw_bytes/2 + 4 && payload_bytes < raw_bytes;
}

bool IncomingFrame::restore(WireActivationMsg & msg) const {
    if (msg.payload.size() != payload_bytes || msg.pos_ids.size() != positions) return false;
    if (!raw_bytes) return true;
#ifdef OPENGP_HAS_ZSTD
    const size_t half = raw_bytes / 2;
    const auto * low = msg.payload.data();
    const auto * frame = low + half;
    const size_t n = payload_bytes - half - 4;
    if (ZSTD_getFrameContentSize(frame, n) != half || ZSTD_findFrameCompressedSize(frame, n) != n)
        return false;
    std::vector<uint8_t> high(half);
    if (ZSTD_decompress(high.data(), half, frame, n) != half) return false;

    std::vector<uint8_t> raw(raw_bytes);
    if (msg.dtype == WireDtype::FP16) {
        for (size_t i = 0; i < half; ++i) {
            raw[2*i] = low[i];
            raw[2*i+1] = high[i];
        }
    } else {
        for (size_t i = 0; i < half/2; ++i) {
            raw[4*i] = low[2*i];
            raw[4*i+1] = low[2*i+1];
            raw[4*i+2] = high[i];
            raw[4*i+3] = high[half/2+i];
        }
    }
    uint32_t crc;
    std::memcpy(&crc, frame+n, 4);
    if (crc != crc32(0, raw.data(), static_cast<uInt>(raw.size()))) return false;
    msg.payload.swap(raw);
    return true;
#else
    return false;
#endif
}
} // namespace opengp::distributed
