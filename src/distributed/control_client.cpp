#include "distributed/control_client.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace opengp {
namespace distributed {

namespace {

bool parse_ws_url(const std::string & url, std::string & host, int & port, std::string & path) {
    std::string rest = url;
    const std::string prefix = "ws://";
    if (rest.rfind(prefix, 0) == 0) {
        rest = rest.substr(prefix.size());
    } else if (rest.find("://") != std::string::npos) {
        return false; // wss:// not supported without TLS
    }

    size_t slash = rest.find('/');
    std::string hostport = (slash == std::string::npos) ? rest : rest.substr(0, slash);
    path = (slash == std::string::npos) ? "/" : rest.substr(slash);

    size_t colon = hostport.rfind(':');
    if (colon == std::string::npos) {
        host = hostport;
        port = 8765;
    } else {
        host = hostport.substr(0, colon);
        port = std::atoi(hostport.substr(colon + 1).c_str());
    }
    return !host.empty() && port > 0 && port <= 65535;
}

bool send_raw(int fd, const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

int recv_raw(int fd, void * data, size_t len, int timeout_ms) {
    uint8_t * p = static_cast<uint8_t *>(data);
    size_t got = 0;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (got < len) {
        if (timeout_ms >= 0) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return (got == 0) ? 0 : -1;
            int rem = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            struct pollfd pfd { fd, POLLIN, 0 };
            int pr = ::poll(&pfd, 1, rem);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            if (pr == 0) return (got == 0) ? 0 : -1;
        }
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        got += static_cast<size_t>(n);
    }
    return 1;
}

std::string base64_16(const uint8_t in[16]) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(24);
    for (int i = 0; i < 16; i += 3) {
        uint32_t b0 = in[i];
        uint32_t b1 = (i + 1 < 16) ? in[i + 1] : 0;
        uint32_t b2 = (i + 2 < 16) ? in[i + 2] : 0;
        uint32_t v  = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(tbl[(v >> 18) & 0x3F]);
        out.push_back(tbl[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < 16) ? tbl[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < 16) ? tbl[v & 0x3F] : '=');
    }
    return out;
}

uint32_t xorshift32(uint64_t & state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<uint32_t>(state & 0xFFFFFFFFU);
}

} // namespace

WsControlClient::~WsControlClient() {
    close();
}

bool WsControlClient::connect(const std::string & ws_url, int timeout_ms) {
    close();

    std::string host, path;
    int port = 0;
    if (!parse_ws_url(ws_url, host, port, path)) {
        std::fprintf(stderr, "[-] WsControlClient: invalid ws_url '%s'\n", ws_url.c_str());
        return false;
    }

    struct addrinfo hints {};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo * res = nullptr;
    std::string port_str = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return false;
    }

    int fd = -1;
    for (struct addrinfo * rp = res; rp != nullptr; rp = rp->ai_next) {
        fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);

    if (fd < 0) return false;

    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    rng_state_ ^= static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    uint8_t key_bytes[16];
    for (int i = 0; i < 4; ++i) {
        uint32_t r = xorshift32(rng_state_);
        std::memcpy(key_bytes + i * 4, &r, 4);
    }
    std::string sec_key = base64_16(key_bytes);

    std::string req =
        "GET " + path + " HTTP/1.1\r\n"
        "Host: " + host + ":" + std::to_string(port) + "\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: " + sec_key + "\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n";

    if (!send_raw(fd, req.data(), req.size())) {
        ::close(fd);
        return false;
    }

    std::string hdr;
    char ch = 0;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (hdr.size() < 8192) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            ::close(fd);
            return false;
        }
        int rem = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd { fd, POLLIN, 0 };
        if (::poll(&pfd, 1, rem) <= 0) {
            ::close(fd);
            return false;
        }
        ssize_t n = ::recv(fd, &ch, 1, 0);
        if (n <= 0) {
            ::close(fd);
            return false;
        }
        hdr.push_back(ch);
        if (hdr.size() >= 4 && hdr.compare(hdr.size() - 4, 4, "\r\n\r\n") == 0) {
            break;
        }
    }

    if (hdr.find(" 101 ") == std::string::npos) {
        ::close(fd);
        return false;
    }

    fd_ = fd;
    return true;
}

void WsControlClient::close() {
    std::lock_guard<std::mutex> lk(send_mu_);
    if (fd_ >= 0) {
        // Best-effort RFC 6455 CLOSE frame (FIN=1, opcode=0x8, MASK=1, len=0)
        uint32_t mask_word = xorshift32(rng_state_);
        uint8_t close_frame[6] = { 0x88, 0x80, 0, 0, 0, 0 };
        std::memcpy(close_frame + 2, &mask_word, 4);
        ::send(fd_, close_frame, sizeof(close_frame), MSG_NOSIGNAL | MSG_DONTWAIT);
        ::close(fd_);
        fd_ = -1;
    }
}

bool WsControlClient::send_frame(uint8_t opcode, const uint8_t * data, size_t len) {
    std::lock_guard<std::mutex> lk(send_mu_);
    if (fd_ < 0) return false;

    std::vector<uint8_t> frame;
    frame.reserve(14 + len);
    frame.push_back(static_cast<uint8_t>(0x80 | (opcode & 0x0F))); // FIN=1

    if (len <= 125) {
        frame.push_back(static_cast<uint8_t>(0x80 | len)); // MASK=1
    } else if (len <= 65535) {
        frame.push_back(static_cast<uint8_t>(0x80 | 126));
        frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
        frame.push_back(static_cast<uint8_t>(len & 0xFF));
    } else {
        frame.push_back(static_cast<uint8_t>(0x80 | 127));
        for (int shift = 56; shift >= 0; shift -= 8) {
            frame.push_back(static_cast<uint8_t>((static_cast<uint64_t>(len) >> shift) & 0xFF));
        }
    }

    uint32_t mask_word = xorshift32(rng_state_);
    uint8_t mask[4];
    std::memcpy(mask, &mask_word, 4);
    frame.insert(frame.end(), mask, mask + 4);

    for (size_t i = 0; i < len; ++i) {
        frame.push_back(static_cast<uint8_t>(data[i] ^ mask[i & 3]));
    }

    if (!send_raw(fd_, frame.data(), frame.size())) {
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    return true;
}

bool WsControlClient::send_text(const std::string & text) {
    return send_frame(0x1, reinterpret_cast<const uint8_t *>(text.data()), text.size());
}

int WsControlClient::recv_frame(uint8_t & out_opcode, std::string & out_payload, int timeout_ms) {
    if (fd_ < 0) return -1;

    uint8_t b[2];
    int r = recv_raw(fd_, b, 2, timeout_ms);
    if (r <= 0) return r;

    out_opcode  = b[0] & 0x0F;
    bool masked = (b[1] & 0x80) != 0;
    uint64_t len = b[1] & 0x7F;

    if (len == 126) {
        uint8_t ext[2];
        if (recv_raw(fd_, ext, 2, 5000) <= 0) return -1;
        len = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
    } else if (len == 127) {
        uint8_t ext[8];
        if (recv_raw(fd_, ext, 8, 5000) <= 0) return -1;
        len = 0;
        for (int i = 0; i < 8; ++i) {
            len = (len << 8) | ext[i];
        }
    }

    if (len > 32ULL * 1024ULL * 1024ULL) return -1;

    uint8_t mask[4] = {0, 0, 0, 0};
    if (masked && recv_raw(fd_, mask, 4, 5000) <= 0) return -1;

    out_payload.resize(static_cast<size_t>(len));
    if (len > 0 && recv_raw(fd_, &out_payload[0], static_cast<size_t>(len), 10000) <= 0) {
        return -1;
    }
    if (masked) {
        for (size_t i = 0; i < out_payload.size(); ++i) {
            out_payload[i] = static_cast<char>(static_cast<uint8_t>(out_payload[i]) ^ mask[i & 3]);
        }
    }
    return 1;
}

int WsControlClient::recv_text(std::string & out_text, int timeout_ms) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        int rem = -1;
        if (timeout_ms >= 0) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return 0;
            rem = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        }

        uint8_t opcode = 0;
        std::string payload;
        int r = recv_frame(opcode, payload, rem);
        if (r <= 0) return r;

        if (opcode == 0x8) { // CLOSE
            close();
            return -1;
        }
        if (opcode == 0x9) { // PING -> reply PONG
            send_frame(0xA, reinterpret_cast<const uint8_t *>(payload.data()), payload.size());
            continue;
        }
        if (opcode == 0xA) { // PONG
            continue;
        }
        if (opcode == 0x1 || opcode == 0x2) { // TEXT or BINARY
            out_text = std::move(payload);
            return 1;
        }
    }
}

} // namespace distributed
} // namespace opengp
