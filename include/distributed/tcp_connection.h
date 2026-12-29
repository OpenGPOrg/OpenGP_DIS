#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct iovec;

namespace opengp {
namespace distributed {

// Thread-safe RAII wrapper around a single full-duplex TCP socket with:
//   - Independent send/recv mutexes for safe concurrent full-duplex I/O
//   - 64 KiB reusable buffered reader (coalesces header+pos_ids+payload into 1 recv() syscall;
//     bypasses buffer with direct zero-copy read for large >=64 KiB payloads)
//   - Coalesced writev() sends + TCP_NODELAY + TCP_QUICKACK + 1 MiB socket buffers
//   - Safe shutdown() that wakes blocked peers without closing the fd until last shared_ptr drops
class TcpPeerConnection {
public:
    static constexpr size_t kRxBufSize = 64 * 1024;

    explicit TcpPeerConnection(int fd, bool tcp_nodelay);
    ~TcpPeerConnection();

    TcpPeerConnection(const TcpPeerConnection &) = delete;
    TcpPeerConnection & operator=(const TcpPeerConnection &) = delete;

    // Immediately wakes any thread blocked in poll/recv/writev without risking fd-number reuse.
    void shutdown();
    bool is_closed() const { return closed_.load(std::memory_order_acquire); }
    int  fd() const { return fd_; }

    // Coalesced scatter-gather send serialized by send_mu_.
    bool send_iov(struct iovec * iov, int iovcnt);

    // Send/receive OGPH peer-ID handshake using the same buffered stream.
    bool send_peer_hello(const std::string & self_node_id);
    bool recv_peer_hello(std::string & out_peer_id, int timeout_ms);

    // Buffered read lock guard helper: callers holding recv_lock() can call read_exact_locked()
    // sequentially for header, pos_ids, and payload without interleaving frames.
    std::unique_lock<std::mutex> lock_recv() { return std::unique_lock<std::mutex>(recv_mu_); }

    // Returns: 1 = all len bytes read, 0 = clean timeout with 0 bytes read, -1 = EOF/error/mid-frame timeout.
    int  read_exact_locked(uint8_t * dst, size_t len, int timeout_ms);
    void arm_quickack();

    // Static socket configuration & bounded non-blocking connect helpers.
    static void configure_socket(int fd, bool tcp_nodelay);
    static int  dial_endpoint(const std::string & host, int port, int total_timeout_ms);

private:
    int                  fd_ = -1;
    std::atomic<bool>    closed_{false};
    std::mutex           send_mu_;
    std::mutex           recv_mu_;
    std::vector<uint8_t> rx_buf_;
    size_t               rx_head_ = 0;
    size_t               rx_tail_ = 0;
};

} // namespace distributed
} // namespace opengp
