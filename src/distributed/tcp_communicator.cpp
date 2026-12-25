#include "distributed/tcp_communicator.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <poll.h>
#include <set>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

namespace opengp {
namespace distributed {

namespace {

constexpr uint32_t kFrameMagic   = 0x4150474FU; // "OGPA" little-endian
constexpr uint8_t  kFrameVersion = 1;

bool parse_host_port(const std::string & endpoint, std::string & host, int & port) {
    size_t colon = endpoint.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= endpoint.size()) return false;
    host = endpoint.substr(0, colon);
    port = std::atoi(endpoint.substr(colon + 1).c_str());
    return port > 0 && port <= 65535;
}

void write_u32(uint8_t * dst, uint32_t v) { std::memcpy(dst, &v, 4); }
void write_u64(uint8_t * dst, uint64_t v) { std::memcpy(dst, &v, 8); }
uint32_t read_u32(const uint8_t * src) { uint32_t v; std::memcpy(&v, src, 4); return v; }
uint64_t read_u64(const uint8_t * src) { uint64_t v; std::memcpy(&v, src, 8); return v; }

} // namespace

Ipv4TcpCommunicator::~Ipv4TcpCommunicator() {
    close_all();
}

bool Ipv4TcpCommunicator::init(const CommunicatorConfig & cfg, const std::string & self_node_id) {
    close_all();
    cfg_          = cfg;
    self_node_id_ = self_node_id;
    return ensure_listener();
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
    std::vector<std::shared_ptr<TcpPeerConnection>> stale;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto & kv : id_to_endpoint) {
            auto prev = peer_directory_.find(kv.first);
            if (prev != peer_directory_.end() && prev->second != kv.second) {
                auto it = peers_.find(kv.first);
                if (it != peers_.end()) {
                    stale.push_back(std::move(it->second));
                    peers_.erase(it);
                }
            }
            peer_directory_[kv.first] = kv.second;
        }
    }
    for (auto & c : stale) {
        if (c) c->shutdown();
    }
}

std::shared_ptr<TcpPeerConnection> Ipv4TcpCommunicator::find_peer_conn(const std::string & peer_node_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = peers_.find(peer_node_id);
    if (it != peers_.end() && it->second && !it->second->is_closed()) {
        return it->second;
    }
    return nullptr;
}

void Ipv4TcpCommunicator::drop_peer_conn(const std::string & peer_node_id,
                                         const std::shared_ptr<TcpPeerConnection> & expected) {
    std::shared_ptr<TcpPeerConnection> to_shutdown;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = peers_.find(peer_node_id);
        if (it != peers_.end() && it->second == expected) {
            to_shutdown = std::move(it->second);
            peers_.erase(it);
        }
    }
    if (to_shutdown) {
        to_shutdown->shutdown();
    }
}

void Ipv4TcpCommunicator::drain_pending_accepts() {
    if (listen_fd_ < 0) return;
    std::unique_lock<std::mutex> acc_lk(accept_mu_, std::try_to_lock);
    if (!acc_lk.owns_lock()) return;

    while (true) {
        struct pollfd pfd { listen_fd_, POLLIN, 0 };
        int pr = ::poll(&pfd, 1, 0);
        if (pr <= 0) break;

        int client_fd = ::accept(listen_fd_, nullptr, nullptr);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            break;
        }

        auto conn = std::make_shared<TcpPeerConnection>(client_fd, cfg_.tcp_nodelay);
        std::string peer_id;
        if (!conn->recv_peer_hello(peer_id, 2000)) {
            conn->shutdown();
            continue;
        }

        std::shared_ptr<TcpPeerConnection> old_conn;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = peers_.find(peer_id);
            if (it != peers_.end()) {
                old_conn = std::move(it->second);
            }
            peers_[peer_id] = std::move(conn);
        }
        if (old_conn) {
            old_conn->shutdown();
        }
    }
}

bool Ipv4TcpCommunicator::prepare_links(const std::string & prev_node_id,
                                        const std::string & next_node_id,
                                        const std::string & head_node_id) {
    if (!ensure_listener()) {
        return false;
    }

    // Collect unique neighbors that need a full-duplex link.
    // Deterministic tie-breaker: the smaller node_id dials outbound while the larger node_id
    // accepts inbound, creating exactly ONE full-duplex TCP connection per peer pair.
    std::set<std::string> dial_targets;
    std::set<std::string> accept_targets;
    for (const auto & peer : { prev_node_id, next_node_id, head_node_id }) {
        if (peer.empty() || peer == self_node_id_) continue;
        if (self_node_id_ < peer) {
            dial_targets.insert(peer);
        } else {
            accept_targets.insert(peer);
        }
    }

    const int preconnect_tmo = std::min(std::max(1000, cfg_.connect_timeout_ms), 3000);
    for (const std::string & peer : dial_targets) {
        if (!get_or_connect_peer(peer, preconnect_tmo)) {
            std::fprintf(stderr, "[!] Ipv4TcpCommunicator: pre-connect to '%s' deferred (will retry on send/accept)\n",
                         peer.c_str());
        }
    }

    if (!accept_targets.empty()) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(preconnect_tmo);
        for (const std::string & peer : accept_targets) {
            if (find_peer_conn(peer)) continue;
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) break;
            int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            if (rem_ms > 0) {
                (void)accept_until_peer(peer, rem_ms);
            }
        }
    }
    return true;
}

std::shared_ptr<TcpPeerConnection> Ipv4TcpCommunicator::get_or_connect_peer(const std::string & peer_node_id,
                                                                            int                 timeout_override_ms) {
    // Check existing full-duplex connection first, and harvest any peer that already dialed us.
    if (auto existing = find_peer_conn(peer_node_id)) {
        return existing;
    }
    drain_pending_accepts();
    if (auto accepted = find_peer_conn(peer_node_id)) {
        return accepted;
    }

    std::string endpoint;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it_ep = peer_directory_.find(peer_node_id);
        if (it_ep == peer_directory_.end()) {
            std::fprintf(stderr, "[-] Ipv4TcpCommunicator: unknown peer node_id '%s'\n", peer_node_id.c_str());
            return nullptr;
        }
        endpoint = it_ep->second;
    }

    std::string host;
    int port = 0;
    if (!parse_host_port(endpoint, host, port)) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: malformed endpoint '%s'\n", endpoint.c_str());
        return nullptr;
    }

    const int dial_tmo = (timeout_override_ms > 0) ? timeout_override_ms : std::max(1000, cfg_.connect_timeout_ms);
    int fd = TcpPeerConnection::dial_endpoint(host, port, dial_tmo);
    if (fd < 0) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: connect(%s -> %s) failed: %s\n",
                     peer_node_id.c_str(), endpoint.c_str(), std::strerror(errno));
        return nullptr;
    }

    auto conn = std::make_shared<TcpPeerConnection>(fd, cfg_.tcp_nodelay);
    if (!conn->send_peer_hello(self_node_id_)) {
        conn->shutdown();
        return nullptr;
    }

    std::shared_ptr<TcpPeerConnection> old_conn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = peers_.find(peer_node_id);
        if (it != peers_.end() && it->second && !it->second->is_closed()) {
            // Peer connected concurrently while we were dialing; keep the accepted link if peer < self
            if (peer_node_id < self_node_id_) {
                old_conn = conn;
                conn     = it->second;
            } else {
                old_conn        = std::move(it->second);
                peers_[peer_node_id] = conn;
            }
        } else {
            peers_[peer_node_id] = conn;
        }
    }
    if (old_conn) {
        old_conn->shutdown();
    }
    return conn;
}

bool Ipv4TcpCommunicator::send_packet(const std::string & peer_node_id, const WireActivationMsg & msg) {
    const size_t max_bytes = static_cast<size_t>(cfg_.max_message_mb) * 1024ULL * 1024ULL;
    if (msg.payload.size() > max_bytes) {
        std::fprintf(stderr, "[-] Ipv4TcpCommunicator: payload %zu bytes exceeds max_message_mb=%d\n",
                     msg.payload.size(), cfg_.max_message_mb);
        return false;
    }

    uint8_t hdr[40];
    write_u32(hdr + 0,  kFrameMagic);
    hdr[4] = kFrameVersion;
    hdr[5] = static_cast<uint8_t>(msg.msg_type);
    hdr[6] = static_cast<uint8_t>(msg.dtype);
    hdr[7] = msg.final_norm_applied ? 1 : 0;
    write_u64(hdr + 8,  msg.session_id);
    write_u32(hdr + 16, msg.step_id);
    write_u32(hdr + 20, msg.n_tokens);
    write_u32(hdr + 24, msg.d_model);
    write_u32(hdr + 28, msg.next_layer);
    write_u32(hdr + 32, static_cast<uint32_t>(msg.pos_ids.size()));
    write_u32(hdr + 36, static_cast<uint32_t>(msg.payload.size()));

    for (int retry = 0; retry < 2; ++retry) {
        auto conn = get_or_connect_peer(peer_node_id);
        if (!conn) return false;

        struct iovec iov[3];
        int iovcnt = 0;
        iov[iovcnt++] = { hdr, sizeof(hdr) };
        if (!msg.pos_ids.empty()) {
            iov[iovcnt++] = {
                const_cast<int32_t *>(msg.pos_ids.data()),
                msg.pos_ids.size() * sizeof(int32_t)
            };
        }
        if (!msg.payload.empty()) {
            iov[iovcnt++] = {
                const_cast<uint8_t *>(msg.payload.data()),
                msg.payload.size()
            };
        }

        if (conn->send_iov(iov, iovcnt)) {
            const uint64_t total_frame =
                sizeof(hdr) + msg.pos_ids.size() * sizeof(int32_t) + msg.payload.size();
            tx_bytes_.fetch_add(total_frame, std::memory_order_relaxed);
            tx_packets_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        drop_peer_conn(peer_node_id, conn);
    }
    return false;
}

std::shared_ptr<TcpPeerConnection> Ipv4TcpCommunicator::accept_until_peer(const std::string & expected_peer_id,
                                                                          int                 timeout_ms) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
    while (true) {
        if (auto existing = find_peer_conn(expected_peer_id)) {
            return existing;
        }
        if (listen_fd_ < 0) return nullptr;

        int wait_ms = 50;
        if (timeout_ms >= 0) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return find_peer_conn(expected_peer_id);
            int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            wait_ms = std::min(rem_ms, 50); // Wake briefly to detect connections dialed concurrently
        }

        std::unique_lock<std::mutex> acc_lk(accept_mu_);
        if (auto existing = find_peer_conn(expected_peer_id)) {
            return existing;
        }

        struct pollfd pfd { listen_fd_, POLLIN, 0 };
        int pr = ::poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return nullptr;
        }
        if (pr == 0) {
            continue;
        }

        int client_fd = ::accept(listen_fd_, nullptr, nullptr);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            return nullptr;
        }

        auto conn = std::make_shared<TcpPeerConnection>(client_fd, cfg_.tcp_nodelay);
        std::string peer_id;
        if (!conn->recv_peer_hello(peer_id, 5000)) {
            conn->shutdown();
            continue;
        }

        std::shared_ptr<TcpPeerConnection> old_conn;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = peers_.find(peer_id);
            if (it != peers_.end()) {
                old_conn = std::move(it->second);
            }
            peers_[peer_id] = conn;
        }
        if (old_conn) {
            old_conn->shutdown();
        }
        if (peer_id == expected_peer_id) {
            return conn;
        }
    }
}

bool Ipv4TcpCommunicator::recv_packet(const std::string & expected_peer_id,
                                      WireActivationMsg & out_msg,
                                      int                 timeout_ms) {
    const int eff_timeout = (timeout_ms >= 0) ? timeout_ms : cfg_.io_timeout_ms;
    auto conn = accept_until_peer(expected_peer_id, eff_timeout);
    if (!conn) return false;

    auto recv_lk = conn->lock_recv();

    uint8_t hdr[40];
    int hdr_rc = conn->read_exact_locked(hdr, sizeof(hdr), eff_timeout);
    if (hdr_rc == 0) {
        return false; // Clean poll timeout — keep live full-duplex peer socket open!
    }
    if (hdr_rc < 0) {
        recv_lk.unlock();
        drop_peer_conn(expected_peer_id, conn);
        return false;
    }

    if (read_u32(hdr + 0) != kFrameMagic || hdr[4] != kFrameVersion) {
        recv_lk.unlock();
        drop_peer_conn(expected_peer_id, conn);
        return false;
    }

    out_msg.msg_type           = static_cast<WireMsgType>(hdr[5]);
    out_msg.dtype              = static_cast<WireDtype>(hdr[6]);
    out_msg.final_norm_applied = (hdr[7] & 1) != 0;
    out_msg.session_id         = read_u64(hdr + 8);
    out_msg.step_id            = read_u32(hdr + 16);
    out_msg.n_tokens           = read_u32(hdr + 20);
    out_msg.d_model            = read_u32(hdr + 24);
    out_msg.next_layer         = read_u32(hdr + 28);
    uint32_t n_pos             = read_u32(hdr + 32);
    uint32_t payload_bytes     = read_u32(hdr + 36);

    const size_t max_bytes = static_cast<size_t>(cfg_.max_message_mb) * 1024ULL * 1024ULL;
    if (payload_bytes > max_bytes || n_pos > 1048576) {
        recv_lk.unlock();
        drop_peer_conn(expected_peer_id, conn);
        return false;
    }

    const int body_timeout = (cfg_.io_timeout_ms > 0) ? cfg_.io_timeout_ms : 120000;
    out_msg.pos_ids.resize(n_pos);
    if (n_pos > 0 &&
        conn->read_exact_locked(reinterpret_cast<uint8_t *>(out_msg.pos_ids.data()),
                                n_pos * sizeof(int32_t), body_timeout) != 1) {
        recv_lk.unlock();
        drop_peer_conn(expected_peer_id, conn);
        return false;
    }

    out_msg.payload.resize(payload_bytes);
    if (payload_bytes > 0 &&
        conn->read_exact_locked(out_msg.payload.data(), payload_bytes, body_timeout) != 1) {
        recv_lk.unlock();
        drop_peer_conn(expected_peer_id, conn);
        return false;
    }

    conn->arm_quickack();
    const uint64_t total_frame =
        40ULL + static_cast<uint64_t>(n_pos) * sizeof(int32_t) + static_cast<uint64_t>(payload_bytes);
    rx_bytes_.fetch_add(total_frame, std::memory_order_relaxed);
    rx_packets_.fetch_add(1, std::memory_order_relaxed);
    return true;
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
    std::vector<std::shared_ptr<TcpPeerConnection>> conns;
    {
        std::lock_guard<std::mutex> lk(mu_);
        conns.reserve(peers_.size());
        for (auto & kv : peers_) {
            if (kv.second) conns.push_back(std::move(kv.second));
        }
        peers_.clear();
    }
    for (auto & c : conns) {
        c->shutdown();
    }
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
