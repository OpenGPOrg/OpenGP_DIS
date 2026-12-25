#include "distributed/tcp_connection.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

namespace opengp {
namespace distributed {

namespace {

constexpr uint32_t kHelloMagic = 0x4850474FU; // "OGPH" little-endian

void write_u16_le(uint8_t * dst, uint16_t v) { std::memcpy(dst, &v, 2); }
void write_u32_le(uint8_t * dst, uint32_t v) { std::memcpy(dst, &v, 4); }
uint16_t read_u16_le(const uint8_t * src) { uint16_t v; std::memcpy(&v, src, 2); return v; }
uint32_t read_u32_le(const uint8_t * src) { uint32_t v; std::memcpy(&v, src, 4); return v; }

bool connect_once_with_timeout(int fd, const struct sockaddr * addr, socklen_t addrlen, int timeout_ms, int & out_err) {
    out_err = 0;
    if (timeout_ms <= 0) {
        if (::connect(fd, addr, addrlen) == 0) return true;
        out_err = errno;
        return false;
    }

    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        if (::connect(fd, addr, addrlen) == 0) return true;
        out_err = errno;
        return false;
    }

    int  rc = ::connect(fd, addr, addrlen);
    bool ok = false;
    if (rc == 0) {
        ok = true;
    } else if (errno == EINPROGRESS) {
        struct pollfd pfd { fd, POLLOUT, 0 };
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr > 0) {
            int       so_err = 0;
            socklen_t len    = sizeof(so_err);
            if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len) == 0 && so_err == 0) {
                ok = true;
            } else {
                out_err = (so_err != 0) ? so_err : ECONNREFUSED;
            }
        } else if (pr == 0) {
            out_err = ETIMEDOUT;
        } else {
            out_err = errno;
        }
    } else {
        out_err = errno;
    }

    ::fcntl(fd, F_SETFL, flags);
    return ok;
}

} // namespace

TcpPeerConnection::TcpPeerConnection(int fd, bool tcp_nodelay)
    : fd_(fd), rx_buf_(kRxBufSize) {
    if (fd_ >= 0) {
        configure_socket(fd_, tcp_nodelay);
    }
}

TcpPeerConnection::~TcpPeerConnection() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

void TcpPeerConnection::shutdown() {
    bool expected = false;
    if (closed_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        if (fd_ >= 0) {
            ::shutdown(fd_, SHUT_RDWR);
        }
    }
}

void TcpPeerConnection::arm_quickack() {
#ifdef TCP_QUICKACK
    if (fd_ >= 0 && !closed_.load(std::memory_order_acquire)) {
        int one = 1;
        ::setsockopt(fd_, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
    }
#endif
}

void TcpPeerConnection::configure_socket(int fd, bool tcp_nodelay) {
    if (tcp_nodelay) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }
#ifdef TCP_QUICKACK
    {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
    }
#endif
    int buf_sz = 1024 * 1024; // Request 1 MiB buffers for smooth prefill bursts
    ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
}

int TcpPeerConnection::dial_endpoint(const std::string & host, int port, int total_timeout_ms) {
    struct addrinfo hints {};
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo * res = nullptr;
    std::string port_str = std::to_string(port);
    int gai = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        std::fprintf(stderr, "[-] TcpPeerConnection: getaddrinfo(%s:%d) failed: %s\n",
                     host.c_str(), port, gai_strerror(gai));
        return -1;
    }

    const int  eff_total = std::max(500, total_timeout_ms);
    const auto deadline  = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_total);
    int        fd        = -1;
    int        last_err  = ETIMEDOUT;

    for (int attempt = 0; attempt < 16; ++attempt) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        int rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        if (rem_ms <= 0) break;

        fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (fd < 0) {
            last_err = errno;
            break;
        }
        int err = 0;
        if (connect_once_with_timeout(fd, res->ai_addr, res->ai_addrlen, rem_ms, err)) {
            break;
        }
        last_err = err;
        ::close(fd);
        fd = -1;

        // If the attempt timed out (unreachable IP / dropped SYN), stop immediately instead of
        // burning multiple full timeouts; only retry rapidly on transient ECONNREFUSED while peer binds.
        if (err == ETIMEDOUT) {
            break;
        }
        auto after = std::chrono::steady_clock::now();
        if (after >= deadline) break;
        int sleep_ms = std::min(50, static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - after).count()));
        if (sleep_ms > 0) {
            ::poll(nullptr, 0, sleep_ms);
        }
    }

    ::freeaddrinfo(res);
    if (fd < 0) {
        errno = last_err;
    }
    return fd;
}

bool TcpPeerConnection::send_iov(struct iovec * iov, int iovcnt) {
    std::lock_guard<std::mutex> lk(send_mu_);
    if (fd_ < 0 || closed_.load(std::memory_order_acquire)) {
        return false;
    }

    int idx = 0;
    while (idx < iovcnt) {
        if (iov[idx].iov_len == 0) {
            ++idx;
            continue;
        }
        struct msghdr mh {};
        mh.msg_iov    = iov + idx;
        mh.msg_iovlen = static_cast<size_t>(iovcnt - idx);
        ssize_t n = ::sendmsg(fd_, &mh, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        size_t rem = static_cast<size_t>(n);
        while (idx < iovcnt && rem > 0) {
            if (rem >= iov[idx].iov_len) {
                rem -= iov[idx].iov_len;
                iov[idx].iov_len = 0;
                ++idx;
            } else {
                iov[idx].iov_base = static_cast<uint8_t *>(iov[idx].iov_base) + rem;
                iov[idx].iov_len -= rem;
                rem = 0;
            }
        }
    }
    return true;
}

bool TcpPeerConnection::send_peer_hello(const std::string & self_node_id) {
    if (self_node_id.size() > 1024) return false;
    uint8_t hdr[6];
    write_u32_le(hdr + 0, kHelloMagic);
    write_u16_le(hdr + 4, static_cast<uint16_t>(self_node_id.size()));
    struct iovec iov[2];
    int iovcnt = 1;
    iov[0] = { hdr, sizeof(hdr) };
    if (!self_node_id.empty()) {
        iov[1] = { const_cast<char *>(self_node_id.data()), self_node_id.size() };
        iovcnt = 2;
    }
    return send_iov(iov, iovcnt);
}

bool TcpPeerConnection::recv_peer_hello(std::string & out_peer_id, int timeout_ms) {
    auto    lk = lock_recv();
    uint8_t hdr[6];
    if (read_exact_locked(hdr, sizeof(hdr), timeout_ms) != 1) return false;
    if (read_u32_le(hdr + 0) != kHelloMagic) return false;
    uint16_t id_len = read_u16_le(hdr + 4);
    if (id_len == 0 || id_len > 1024) return false;
    out_peer_id.resize(id_len);
    return read_exact_locked(reinterpret_cast<uint8_t *>(&out_peer_id[0]), id_len, timeout_ms) == 1;
}

int TcpPeerConnection::read_exact_locked(uint8_t * dst, size_t len, int timeout_ms) {
    if (len == 0) return 1;
    if (fd_ < 0 || closed_.load(std::memory_order_acquire)) return -1;

    size_t got      = 0;
    auto   deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));

    while (got < len) {
        // 1. Drain buffered bytes first (zero syscalls!)
        const size_t avail = rx_tail_ - rx_head_;
        if (avail > 0) {
            const size_t take = std::min(avail, len - got);
            std::memcpy(dst + got, rx_buf_.data() + rx_head_, take);
            rx_head_ += take;
            got      += take;
            if (rx_head_ == rx_tail_) {
                rx_head_ = 0;
                rx_tail_ = 0;
            }
            continue;
        }

        if (closed_.load(std::memory_order_acquire)) return -1;

        // 2. Wait for socket readability if timeout_ms >= 0
        if (timeout_ms >= 0) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return (got == 0) ? 0 : -1;
            int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            struct pollfd pfd { fd_, POLLIN, 0 };
            int pr = ::poll(&pfd, 1, rem_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            if (pr == 0) return (got == 0) ? 0 : -1;
        }

        // 3. Large remaining payload (>= 64 KiB): direct zero-copy read into caller's buffer.
        //    Normal frames (< 64 KiB): fill reusable 64 KiB rx_buf_ in 1 syscall so header,
        //    pos_ids, and payload (and back-to-back ACT_ACK + response) arrive together.
        const size_t need = len - got;
        if (need >= rx_buf_.size()) {
            ssize_t n = ::recv(fd_, dst + got, need, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            if (n == 0) return -1;
            got += static_cast<size_t>(n);
        } else {
            ssize_t n = ::recv(fd_, rx_buf_.data(), rx_buf_.size(), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            if (n == 0) return -1;
            rx_head_ = 0;
            rx_tail_ = static_cast<size_t>(n);
        }
    }
    return 1;
}

} // namespace distributed
} // namespace opengp
