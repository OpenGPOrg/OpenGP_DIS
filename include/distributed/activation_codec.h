#pragma once

#include "distributed/communicator.h"
#include <array>

namespace opengp::distributed {

inline constexpr const char * kActivationCodec = "split-zstd-crc32-v1";
bool activation_codec_available();

// Only network sends opt in. The original message remains the checkpoint source.
// TCP references the parts directly, while the Go bridge needs a flat buffer.
struct OutgoingFrame {
    std::array<uint8_t, 40> header{};
    std::vector<uint8_t> compressed;

    bool prepare(const WireActivationMsg & msg, size_t limit, bool allow_compression);
    const std::vector<uint8_t> & payload(const WireActivationMsg & msg) const {
        return compressed.empty() ? msg.payload : compressed;
    }
    void flatten(const WireActivationMsg & msg, std::vector<uint8_t> & out) const;
};

// Call parse before allocating either part of the body, then restore after reading it.
struct IncomingFrame {
    uint32_t positions = 0;
    uint32_t payload_bytes = 0;
    size_t raw_bytes = 0; // zero for uncompressed v1 frames

    bool parse(const uint8_t * header, size_t limit, bool allow_compression, WireActivationMsg & msg);
    bool restore(WireActivationMsg & msg) const;
};

} // namespace opengp::distributed
