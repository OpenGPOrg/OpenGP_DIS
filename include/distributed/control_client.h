#pragma once

#include <cstdint>
#include <mutex>
#include <string>

namespace opengp {
namespace distributed {

// Lightweight POSIX RFC 6455 WebSocket client (ws://host:port/path) for Control Plane JSON.
class WsControlClient {
public:
    WsControlClient() = default;
    ~WsControlClient();

    WsControlClient(const WsControlClient &) = delete;
    WsControlClient & operator=(const WsControlClient &) = delete;

    bool connect(const std::string & ws_url, int timeout_ms = 5000);
    void close();
    bool is_connected() const { return fd_ >= 0; }

    bool send_text(const std::string & text);

    // Returns: 1 = message received, 0 = timeout, -1 = disconnected/error
    int recv_text(std::string & out_text, int timeout_ms);

private:
    bool send_frame(uint8_t opcode, const uint8_t * data, size_t len);
    int  recv_frame(uint8_t & out_opcode, std::string & out_payload, int timeout_ms);

    int        fd_ = -1;
    std::mutex send_mu_;
    uint64_t   rng_state_ = 0x9E3779B97F4A7C15ULL;
};

} // namespace distributed
} // namespace opengp
