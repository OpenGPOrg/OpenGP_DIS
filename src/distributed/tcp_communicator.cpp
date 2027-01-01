#include "distributed/tcp_communicator.h"

#include <algorithm>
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

namespace opengp {
namespace distributed {

namespace {

constexpr uint32_t kHelloMagic = 0x4850474FU; // "OGPH" little-endian

bool parse_host_port(const std::string & endpoint, std::string & host, int & port) {
    size_t colon = endpoint.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= endpoint.size()) return false;
    host = endpoint.substr(0, colon);
    port = std::atoi(endpoint.substr(colon + 1).c_str());
    return port > 0 && port <= 65535;
}

bool send_all(int fd, const void * data, size_t len, const std::atomic<bool> * abort_flag = nullptr) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t sent = 0;
    while (sent < len) {
        if (abort_flag && abort_flag->load(std::memory_order_relaxed)) return false;
        struct pollfd pfd { fd, POLLOUT, 0 };
        int pr = ::poll(&pfd, 1, 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) continue;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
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

// Returns: 1 = all len bytes read, 0 = clean timeout/interrupt with got==0, -1 = EOF/error/mid-frame timeout
int recv_all(int                       fd,
             void *                    data,
             size_t                    len,
             int                       timeout_ms,
             const std::atomic<bool> * abort_flag     = nullptr,
             const std::atomic<bool> * interrupt_flag = nullptr) {
    uint8_t * p = static_cast<uint8_t *>(data);
    size_t got = 0;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (got < len) {
        if (abort_flag && abort_flag->load(std::memory_order_relaxed)) return -1;
        if (interrupt_flag && interrupt_flag->load(std::memory_order_relaxed)) {
            return (got == 0) ? 0 : -1;
        }
        int slice_ms = 200;
        if (timeout_ms >= 0) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return (got == 0) ? 0 : -1;
            int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            slice_ms = std::min(slice_ms, rem_ms);
        }
        struct pollfd pfd { fd, POLLIN, 0 };
        int pr = ::poll(&pfd, 1, slice_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) continue;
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

void write_u16(uint8_t * dst, uint16_t v) { std::memcpy(dst, &v, 2); }
void write_u32(uint8_t * dst, uint32_t v) { std::memcpy(dst, &v, 4); }

uint16_t read_u16(const uint8_t * src) { uint16_t v; std::memcpy(&v, src, 2); return v; }
uint32_t read_u32(const uint8_t * src) { uint32_t v; std::memcpy(&v, src, 4); return v; }

void configure_socket(int fd, bool nodelay) {
    if (nodelay) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }
}

bool send_peer_hello(int fd, const std::string & self_node_id) {
    if (self_node_id.size() > 1024) return false;
    uint8_t hdr[6];
    write_u32(hdr + 0, kHelloMagic);
    write_u16(hdr + 4, static_cast<uint16_t>(self_node_id.size()));
    return send_all(fd, hdr, sizeof(hdr)) &&
           (self_node_id.empty() || send_all(fd, self_node_id.data(), self_node_id.size()));
}

bool recv_peer_hello(int fd, std::string & peer_id, int timeout_ms) {
    uint8_t hdr[6];
    if (recv_all(fd, hdr, sizeof(hdr), timeout_ms) != 1) return false;
    if (read_u32(hdr + 0) != kHelloMagic) return false;
    uint16_t id_len = read_u16(hdr + 4);
    if (id_len == 0 || id_len > 1024) return false;
    peer_id.resize(id_len);
    return recv_all(fd, &peer_id[0], id_len, timeout_ms) == 1;
}

} // namespace

Ipv4TcpCommunicator::~Ipv4TcpCommunicator() {
    close_all();
}

bool Ipv4TcpCommunicator::init(const CommunicatorConfig & cfg, const std::string & self_node_id) {
    close_all();
    cfg_          = cfg;
    self_node_id_ = self_node_id;
    io_aborted_.store(false, std::memory_order_relaxed);
    recv_interrupted_.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mu_);
        frame_limits_                   = FrameLimits{};
        frame_limits_.max_payload_bytes = static_cast<size_t>(cfg.max_message_mb) * 1024ULL * 1024ULL;
    }
    return ensure_listener();
}

void Ipv4TcpCommunicator::set_frame_limits(const FrameLimits & limits) {
    std::lock_guard<std::mutex> lk(mu_);
    frame_limits_ = limits;
}

bool Ipv4TcpCommunicator::ensure_listener() {
    if (listen_fd_ >= 0) return true;

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: socket() failed: %s\n", std::strerror(errno));
        return false;
    }

    int reuse = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(cfg_.listen_port));
    if (cfg_.listen_host.empty() || cfg_.listen_host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, cfg_.listen_host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: invalid listen_host '%s'\n", cfg_.listen_host.c_str());
        ::close(fd);
        return false;
    }

    if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: bind(%s:%d) failed: %s\n",
                     cfg_.listen_host.c_str(), cfg_.listen_port, std::strerror(errno));
        ::close(fd);
        return false;
    }

    if (::listen(fd, 16) < 0) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: listen() failed: %s\n", std::strerror(errno));
        ::close(fd);
        return false;
    }

    listen_fd_ = fd;
    return true;
}

void Ipv4TcpCommunicator::update_peer_directory(const std::unordered_map<std::string, std::string> & id_to_endpoint) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & kv : id_to_endpoint) {
        peer_directory_[kv.first] = kv.second;
    }
}

bool Ipv4TcpCommunicator::prepare_links(const std::string & prev_node_id,
                                        const std::string & next_node_id,
                                        const std::string & head_node_id) {
    (void) prev_node_id;
    (void) next_node_id;
    (void) head_node_id;
    return ensure_listener();
}

int Ipv4TcpCommunicator::get_or_connect_outbound(const std::string & peer_node_id) {
    std::string endpoint;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it_fd = outbound_fds_.find(peer_node_id);
        if (it_fd != outbound_fds_.end() && it_fd->second >= 0) {
            return it_fd->second;
        }
        auto it_ep = peer_directory_.find(peer_node_id);
        if (it_ep == peer_directory_.end()) {
            std::fprintf(stderr, "[-] Ipv4TcpCommunicator: unknown peer node_id '%s'\n", peer_node_id.c_str());
            return -1;
        }
        endpoint = it_ep->second;
    }

    std::string host;
    int port = 0;
    if (!parse_host_port(endpoint, host, port)) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: malformed endpoint '%s'\n", endpoint.c_str());
        return -1;
    }

    struct addrinfo hints {};
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo * res = nullptr;
    std::string port_str = std::to_string(port);
    int gai = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: getaddrinfo(%s) failed: %s\n",
                     endpoint.c_str(), gai_strerror(gai));
        return -1;
    }

    int fd = -1;
    // Retry briefly in case peer listener is still binding right around STAGE_READY
    const int max_tries = 10;
    for (int attempt = 0; attempt < max_tries; ++attempt) {
        fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (fd >= 0 && ::connect(fd, res->ai_addr, res->ai_addrlen) == 0) {
            break;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (attempt + 1 < max_tries) {
            ::poll(nullptr, 0, 50);
        }
    }
    ::freeaddrinfo(res);

    if (fd < 0) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: connect(%s -> %s) failed: %s\n",
                     peer_node_id.c_str(), endpoint.c_str(), std::strerror(errno));
        return -1;
    }

    configure_socket(fd, cfg_.tcp_nodelay);
    if (!send_peer_hello(fd, self_node_id_)) {
        ::close(fd);
        return -1;
    }

    std::lock_guard<std::mutex> lk(mu_);
    outbound_fds_[peer_node_id] = fd;
    return fd;
}

bool Ipv4TcpCommunicator::send_packet(const std::string & peer_node_id, const WireActivationMsg & msg) {
    const size_t max_bytes = static_cast<size_t>(cfg_.max_message_mb) * 1024ULL * 1024ULL;
    if (msg.payload.size() > max_bytes) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: payload %zu bytes exceeds max_message_mb=%d\n",
                     msg.payload.size(), cfg_.max_message_mb);
        return false;
    }

    std::vector<uint8_t> hdr;
    if (!serialize_wire_header(msg, hdr)) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: serialize_wire_header failed (ver=%u)\n",
                     static_cast<unsigned>(msg.version));
        return false;
    }

    for (int retry = 0; retry < 2; ++retry) {
        if (io_aborted_.load(std::memory_order_relaxed)) return false;
        int fd = get_or_connect_outbound(peer_node_id);
        if (fd < 0) return false;

        bool ok = send_all(fd, hdr.data(), hdr.size(), &io_aborted_);
        if (ok && !msg.pos_ids.empty()) {
            ok = send_all(fd, msg.pos_ids.data(), msg.pos_ids.size() * sizeof(int32_t), &io_aborted_);
        }
        if (ok && !msg.payload.empty()) {
            ok = send_all(fd, msg.payload.data(), msg.payload.size(), &io_aborted_);
        }
        if (ok) {
            const uint64_t total_frame =
                hdr.size() + msg.pos_ids.size() * sizeof(int32_t) + msg.payload.size();
            tx_bytes_.fetch_add(total_frame, std::memory_order_relaxed);
            tx_packets_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto it = outbound_fds_.find(peer_node_id);
        if (it != outbound_fds_.end() && it->second == fd) {
            ::close(fd);
            outbound_fds_.erase(it);
        }
    }
    return false;
}

int Ipv4TcpCommunicator::accept_until_peer(const std::string & expected_peer_id, int timeout_ms) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = inbound_fds_.find(expected_peer_id);
            if (it != inbound_fds_.end() && it->second >= 0) {
                return it->second;
            }
        }
        if (listen_fd_ < 0) return -1;

        int wait_ms = -1;
        if (timeout_ms >= 0) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return -1;
            wait_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        }
        struct pollfd pfd { listen_fd_, POLLIN, 0 };
        int pr = ::poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) return -1;

        int client_fd = ::accept(listen_fd_, nullptr, nullptr);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        configure_socket(client_fd, cfg_.tcp_nodelay);

        std::string peer_id;
        if (!recv_peer_hello(client_fd, peer_id, 5000)) {
            ::close(client_fd);
            continue;
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto prev = inbound_fds_.find(peer_id);
        if (prev != inbound_fds_.end() && prev->second >= 0) {
            ::close(prev->second);
        }
        inbound_fds_[peer_id] = client_fd;
        if (peer_id == expected_peer_id) {
            return client_fd;
        }
    }
}

bool Ipv4TcpCommunicator::recv_packet(const std::string & expected_peer_id,
                                      WireActivationMsg & out_msg,
                                      int                 timeout_ms,
                                      RecvStatus *        out_status) {
    auto set_st = [&](RecvStatus st) {
        if (out_status) *out_status = st;
    };
    recv_interrupted_.store(false, std::memory_order_relaxed);
    if (io_aborted_.load(std::memory_order_relaxed)) {
        set_st(RecvStatus::TRANSPORT_ERROR);
        return false;
    }

    const int eff_timeout = (timeout_ms >= 0) ? timeout_ms : cfg_.io_timeout_ms;
    int fd = accept_until_peer(expected_peer_id, eff_timeout);
    if (fd < 0) {
        set_st(io_aborted_.load(std::memory_order_relaxed) ? RecvStatus::TRANSPORT_ERROR : RecvStatus::TIMEOUT);
        return false;
    }

    FrameLimits limits;
    {
        std::lock_guard<std::mutex> lk(mu_);
        limits = frame_limits_;
    }

    uint8_t preamble[kOgpaV2PreambleSize];
    int hdr_rc = recv_all(fd, preamble, kOgpaV1HeaderBytes, eff_timeout, &io_aborted_, &recv_interrupted_);
    if (hdr_rc == 0) {
        set_st(RecvStatus::TIMEOUT);
        return false; // Clean poll timeout — keep live peer socket open!
    }
    auto drop_inbound = [&]() {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = inbound_fds_.find(expected_peer_id);
        if (it != inbound_fds_.end() && it->second == fd) {
            ::close(fd);
            inbound_fds_.erase(it);
        }
    };
    if (hdr_rc < 0) {
        drop_inbound();
        set_st(RecvStatus::TRANSPORT_ERROR);
        return false;
    }

    if (read_u32(preamble + 0) != kOgpaFrameMagic || preamble[4] != limits.required_version) {
        drop_inbound();
        set_st(RecvStatus::MALFORMED_FRAME);
        return false;
    }

    // Single cumulative per-frame deadline shared across rem_preamble, signatures, pos_ids, and payload
    const uint32_t raw_payload_bytes = read_u32(preamble + 36);
    const int total_frame_budget_ms  = (limits.required_version == 2)
                                           ? ((raw_payload_bytes <= 262144U) ? 2500 : 7500)
                                           : ((cfg_.io_timeout_ms > 0) ? cfg_.io_timeout_ms : 120000);
    const auto frame_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(total_frame_budget_ms);
    auto recv_within_deadline = [&](void * dst, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        const auto now = std::chrono::steady_clock::now();
        if (now >= frame_deadline) return false;
        const int rem_ms = std::max<int>(
            1,
            static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(frame_deadline - now).count()));
        return recv_all(fd, dst, nbytes, rem_ms, &io_aborted_, &recv_interrupted_) == 1;
    };

    size_t preamble_len = kOgpaV1HeaderBytes;
    if (limits.required_version == 2) {
        const size_t rem_preamble = kOgpaV2PreambleSize - kOgpaV1HeaderBytes;
        if (!recv_within_deadline(preamble + kOgpaV1HeaderBytes, rem_preamble)) {
            drop_inbound();
            set_st(RecvStatus::TRANSPORT_ERROR);
            return false;
        }
        preamble_len = kOgpaV2PreambleSize;
    }

    size_t   sig_bytes     = 0;
    uint32_t n_pos         = 0;
    uint32_t payload_bytes = 0;
    if (!parse_wire_header_preamble(preamble, preamble_len, limits, out_msg, sig_bytes, n_pos, payload_bytes)) {
        drop_inbound();
        set_st(RecvStatus::MALFORMED_FRAME);
        return false;
    }

    if (out_msg.version == 2) {
        out_msg.sig_head.resize(out_msg.sig_len);
        out_msg.sig_sender.resize(out_msg.sig_len);
        if (!recv_within_deadline(out_msg.sig_head.data(), out_msg.sig_len) ||
            !recv_within_deadline(out_msg.sig_sender.data(), out_msg.sig_len)) {
            drop_inbound();
            set_st(RecvStatus::TRANSPORT_ERROR);
            return false;
        }
    }

    out_msg.pos_ids.resize(n_pos);
    if (n_pos > 0 && !recv_within_deadline(out_msg.pos_ids.data(), n_pos * sizeof(int32_t))) {
        drop_inbound();
        set_st(RecvStatus::TRANSPORT_ERROR);
        return false;
    }

    out_msg.payload.resize(payload_bytes);
    if (payload_bytes > 0 && !recv_within_deadline(out_msg.payload.data(), payload_bytes)) {
        drop_inbound();
        set_st(RecvStatus::TRANSPORT_ERROR);
        return false;
    }

    const uint64_t total_frame =
        static_cast<uint64_t>(preamble_len) + static_cast<uint64_t>(sig_bytes) +
        static_cast<uint64_t>(n_pos) * sizeof(int32_t) + static_cast<uint64_t>(payload_bytes);
    rx_bytes_.fetch_add(total_frame, std::memory_order_relaxed);
    rx_packets_.fetch_add(1, std::memory_order_relaxed);
    set_st(RecvStatus::OK);
    return true;
}

void Ipv4TcpCommunicator::interrupt_recv() {
    recv_interrupted_.store(true, std::memory_order_relaxed);
}

void Ipv4TcpCommunicator::abort_active_io() {
    io_aborted_.store(true, std::memory_order_relaxed);
    recv_interrupted_.store(true, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & kv : outbound_fds_) {
        if (kv.second >= 0) ::shutdown(kv.second, SHUT_RDWR);
    }
    for (auto & kv : inbound_fds_) {
        if (kv.second >= 0) ::shutdown(kv.second, SHUT_RDWR);
    }
}

CommTrafficStats Ipv4TcpCommunicator::get_traffic_stats() const {
    CommTrafficStats st;
    st.tx_bytes   = tx_bytes_.load(std::memory_order_relaxed);
    st.rx_bytes   = rx_bytes_.load(std::memory_order_relaxed);
    st.tx_packets = tx_packets_.load(std::memory_order_relaxed);
    st.rx_packets = rx_packets_.load(std::memory_order_relaxed);
    return st;
}

void Ipv4TcpCommunicator::reset_traffic_stats() {
    tx_bytes_.store(0, std::memory_order_relaxed);
    rx_bytes_.store(0, std::memory_order_relaxed);
    tx_packets_.store(0, std::memory_order_relaxed);
    rx_packets_.store(0, std::memory_order_relaxed);
}

void Ipv4TcpCommunicator::reset_links() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & kv : outbound_fds_) {
        if (kv.second >= 0) ::close(kv.second);
    }
    for (auto & kv : inbound_fds_) {
        if (kv.second >= 0) ::close(kv.second);
    }
    outbound_fds_.clear();
    inbound_fds_.clear();
}

void Ipv4TcpCommunicator::close_all() {
    reset_links();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

} // namespace distributed
} // namespace opengp
