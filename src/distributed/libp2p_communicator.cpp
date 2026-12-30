#include "distributed/libp2p_communicator.h"
#include "distributed/activation_codec.h"
#include "distributed/eval_tracer.h"
#include "libopengp_libp2p.h" // for distinctiveness indicate each usage of each methods exported by vender (bridge-libp2p) by an indicator  like "go-libp2p-bridge"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

namespace opengp {
namespace distributed {

namespace {

std::string join_csv(const std::vector<std::string> & items) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += items[i];
    }
    return out;
}

std::string take_go_cstr(char * p) {
    if (!p) return "";
    std::string s(p);
    std::free(p);
    return s;
}

} // namespace

Libp2pCommunicator::~Libp2pCommunicator() {
    close_all();
}

bool Libp2pCommunicator::ensure_host_started(const CommunicatorConfig & cfg) {
    if (handle_ >= 0) {
        return true;
    }
    cfg_ = cfg;

    std::string listen_csv = join_csv(cfg_.libp2p.listen_addrs);
    std::string relay_csv  = join_csv(cfg_.libp2p.relay_addrs);

    int h = opengp_libp2p_init(
        const_cast<char *>(listen_csv.c_str()),
        const_cast<char *>(relay_csv.c_str()),
        cfg_.libp2p.enable_hole_punching ? 1 : 0,
        cfg_.libp2p.allow_loopback ? 1 : 0,
        cfg_.libp2p.enable_ipv4 ? 1 : 0,
        cfg_.libp2p.force_relay ? 1 : 0,
        cfg_.libp2p.strict_direct_udp ? 1 : 0,
        cfg_.libp2p.enable_ipv6 ? 1 : 0,
        cfg_.libp2p.force_dcutr ? 1 : 0);
    if (h < 0) {
        std::fprintf(stderr, "[-] Libp2pCommunicator: opengp_libp2p_init failed\n");
        return false;
    }

    handle_           = h;
    self_peer_id_     = take_go_cstr(opengp_libp2p_get_peer_id(handle_));
    advertised_addrs_ = take_go_cstr(opengp_libp2p_get_addrs(handle_));
    if (advertised_addrs_.empty()) {
        std::fprintf(stderr, "[!] Libp2pCommunicator: warning - no non-local multiaddrs gathered (check allow_loopback / relays)\n");
    }
    return true;
}

bool Libp2pCommunicator::pre_register_init(const CommunicatorConfig & cfg) {
    return ensure_host_started(cfg);
}

std::string Libp2pCommunicator::advertised_endpoint() const {
    return advertised_addrs_;
}

bool Libp2pCommunicator::init(const CommunicatorConfig & cfg, const std::string & self_node_id) {
    self_node_id_ = self_node_id;
    return ensure_host_started(cfg);
}

void Libp2pCommunicator::update_peer_directory(const std::unordered_map<std::string, std::string> & id_to_endpoint) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & kv : id_to_endpoint) {
        peer_addrs_[kv.first] = kv.second;
    }
}

bool Libp2pCommunicator::prepare_links(const std::string & prev_node_id,
                                         const std::string & next_node_id,
                                         const std::string & head_node_id) {
    if (handle_ < 0) return false;

    std::set<std::string> peers;
    for (const auto & p : { prev_node_id, next_node_id, head_node_id }) {
        if (!p.empty() && p != self_node_id_) {
            peers.insert(p);
        }
    }

    for (const std::string & peer_id : peers) {
        std::string addrs_csv;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (node_to_peer_id_.find(peer_id) != node_to_peer_id_.end()) {
                continue;
            }
            auto it = peer_addrs_.find(peer_id);
            if (it == peer_addrs_.end() || it->second.empty()) {
                std::fprintf(stderr, "[-] Libp2pCommunicator: missing multiaddrs for '%s'\n", peer_id.c_str());
                return false;
            }
            addrs_csv = it->second;
        }

        char remote_pid[256] = {};
        int timeout_ms = std::max(cfg_.connect_timeout_ms, 10000);
        if (opengp_libp2p_connect(handle_,
                                  const_cast<char *>(addrs_csv.c_str()),
                                  timeout_ms,
                                  remote_pid,
                                  static_cast<int>(sizeof(remote_pid))) != 0) {
            std::fprintf(stderr, "[-] Libp2pCommunicator: failed to connect to '%s'\n", peer_id.c_str());
            return false;
        }

        std::lock_guard<std::mutex> lk(mu_);
        node_to_peer_id_[peer_id] = remote_pid;
        peer_id_to_node_[remote_pid] = peer_id;
    }
    return true;
}

bool Libp2pCommunicator::send_packet(const std::string & peer_node_id, const WireActivationMsg & msg,
                                      size_t * ack_bytes) {
    if (handle_ < 0) return false;

    std::string remote_pid;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = node_to_peer_id_.find(peer_node_id);
        if (it == node_to_peer_id_.end()) {
            std::fprintf(stderr, "[-] Libp2pCommunicator: no connected peer for '%s'\n", peer_node_id.c_str());
            return false;
        }
        remote_pid = it->second;
    }

    const size_t max_bytes = static_cast<size_t>(cfg_.max_message_mb) * 1024ULL * 1024ULL;
    std::vector<uint8_t> framed;
    OutgoingFrame frame;
    if (!frame.prepare(msg, max_bytes, msg.step_id == 0 && compress_to(peer_node_id))) {
        std::fprintf(stderr, "[-] Libp2pCommunicator: failed to serialize WireActivationMsg\n");
        return false;
    }

    frame.flatten(msg, framed);
    int rc = opengp_libp2p_send(handle_,
                                const_cast<char *>(remote_pid.c_str()),
                                framed.data(),
                                static_cast<int>(framed.size()),
                                cfg_.io_timeout_ms);
    if (rc != 0) {
        return false;
    }

    if (ack_bytes) *ack_bytes = framed.size() - frame.header.size();
    tx_bytes_.fetch_add(framed.size(), std::memory_order_relaxed);
    tx_packets_.fetch_add(1, std::memory_order_relaxed);
#ifdef OPENGP_ENABLE_DIAGNOSTICS
    if (wire_tap_ && wire_tap_->is_enabled()) {
        const auto & body = frame.payload(msg);
        wire_tap_->record_send(
            peer_node_id, msg.step_id, msg.next_layer,
            static_cast<uint8_t>(msg.msg_type), static_cast<uint8_t>(msg.dtype),
            msg.payload.data(), msg.payload.size(), body.size(),
            frame.compressed.empty() ? "raw" : "split_zstd");
    }
#endif
    return true;
}

bool Libp2pCommunicator::recv_packet(const std::string & expected_peer_id,
                                       WireActivationMsg & out_msg,
                                       int                 timeout_ms) {
    if (handle_ < 0) return false;

    std::string remote_pid;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = node_to_peer_id_.find(expected_peer_id);
        if (it == node_to_peer_id_.end()) {
            return false;
        }
        remote_pid = it->second;
    }

    const size_t max_bytes = static_cast<size_t>(cfg_.max_message_mb) * 1024ULL * 1024ULL;
    const int eff_timeout  = (timeout_ms >= 0) ? timeout_ms : cfg_.io_timeout_ms;

    uint8_t * raw_buf = nullptr;
    int       raw_len = 0;
    int rc = opengp_libp2p_recv(handle_,
                                const_cast<char *>(remote_pid.c_str()),
                                &raw_buf,
                                &raw_len,
                                eff_timeout);
    if (rc != 0) {
        return false; // 1 = clean timeout, -1 = error
    }

    const bool was_compressed = (raw_len >= 40 && raw_buf[4] == 2);
    uint32_t wire_pay_bytes = 0;
    if (raw_len >= 40) std::memcpy(&wire_pay_bytes, raw_buf + 36, 4);
    bool ok = deserialize_wire_msg(raw_buf, static_cast<size_t>(raw_len), max_bytes, out_msg,
                                   was_compressed && decompress_from(expected_peer_id));
    if (!ok) std::fprintf(stderr, "[-] libp2p: invalid activation frame\n");
    if (raw_buf) std::free(raw_buf);
    if (ok) {
        rx_bytes_.fetch_add(static_cast<uint64_t>(raw_len), std::memory_order_relaxed);
        rx_packets_.fetch_add(1, std::memory_order_relaxed);
#ifdef OPENGP_ENABLE_DIAGNOSTICS
        if (wire_tap_ && wire_tap_->is_enabled()) {
            wire_tap_->record_recv(
                expected_peer_id, out_msg.step_id, out_msg.next_layer,
                static_cast<uint8_t>(out_msg.msg_type), static_cast<uint8_t>(out_msg.dtype),
                out_msg.payload.data(), out_msg.payload.size(), wire_pay_bytes,
                was_compressed ? "split_zstd" : "raw", true);
        }
#endif
    }
    return ok;
}

CommTrafficStats Libp2pCommunicator::get_traffic_stats() const {
    CommTrafficStats st;
    st.tx_bytes   = tx_bytes_.load(std::memory_order_relaxed);
    st.rx_bytes   = rx_bytes_.load(std::memory_order_relaxed);
    st.tx_packets = tx_packets_.load(std::memory_order_relaxed);
    st.rx_packets = rx_packets_.load(std::memory_order_relaxed);
    return st;
}

void Libp2pCommunicator::reset_traffic_stats() {
    tx_bytes_.store(0, std::memory_order_relaxed);
    rx_bytes_.store(0, std::memory_order_relaxed);
    tx_packets_.store(0, std::memory_order_relaxed);
    rx_packets_.store(0, std::memory_order_relaxed);
}

void Libp2pCommunicator::start_peer_monitor(const std::string & peer_node_id, int interval_ms, int timeout_ms) {
    if (handle_ < 0 || peer_node_id.empty()) return;
    std::string remote_pid;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = node_to_peer_id_.find(peer_node_id);
        if (it == node_to_peer_id_.end()) return;
        remote_pid = it->second;
    }
    opengp_libp2p_start_peer_monitor(handle_, const_cast<char *>(remote_pid.c_str()), interval_ms, timeout_ms);
}

void Libp2pCommunicator::stop_peer_monitor(const std::string & peer_node_id) {
    if (handle_ < 0 || peer_node_id.empty()) return;
    std::string remote_pid;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = node_to_peer_id_.find(peer_node_id);
        if (it == node_to_peer_id_.end()) return;
        remote_pid = it->second;
    }
    opengp_libp2p_stop_peer_monitor(handle_, const_cast<char *>(remote_pid.c_str()));
}

void Libp2pCommunicator::stop_all_peer_monitors() {
    if (handle_ < 0) return;
    opengp_libp2p_stop_all_peer_monitors(handle_);
}

bool Libp2pCommunicator::poll_peer_monitor_fault(std::string & out_peer_node_id, std::string & out_reason) {
    if (handle_ < 0) return false;
    char pid_buf[256] = {};
    if (opengp_libp2p_poll_peer_fault(handle_, pid_buf, static_cast<int>(sizeof(pid_buf))) != 1) {
        return false;
    }
    std::string remote_pid(pid_buf);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = peer_id_to_node_.find(remote_pid);
    if (it == peer_id_to_node_.end()) return false;
    out_peer_node_id = it->second;
    out_reason       = "peer_ping_timeout";
    return true;
}

bool Libp2pCommunicator::reconnect_peer(const std::string & peer_node_id) {
    if (handle_ < 0 || peer_node_id.empty()) return false;
    std::string remote_pid;
    std::string addrs_csv;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it_p = node_to_peer_id_.find(peer_node_id);
        auto it_a = peer_addrs_.find(peer_node_id);
        if (it_p == node_to_peer_id_.end() || it_a == peer_addrs_.end()) return false;
        remote_pid = it_p->second;
        addrs_csv  = it_a->second;
    }
    int timeout_ms = std::max(cfg_.connect_timeout_ms, 8000);
    return opengp_libp2p_reconnect_peer(handle_,
                                        const_cast<char *>(remote_pid.c_str()),
                                        const_cast<char *>(addrs_csv.c_str()),
                                        timeout_ms) == 0;
}

void Libp2pCommunicator::get_peer_monitor_stats(uint64_t & out_pings_sent, uint64_t & out_pings_skipped) const {
    out_pings_sent    = 0;
    out_pings_skipped = 0;
    if (handle_ < 0) return;
    uint64_t sent = 0, skipped = 0;
    opengp_libp2p_get_ping_stats(handle_, &sent, &skipped);
    out_pings_sent    = sent;
    out_pings_skipped = skipped;
}

void Libp2pCommunicator::reset_links() {
    if (handle_ >= 0) {
        opengp_libp2p_reset_streams(handle_);
    }
    std::lock_guard<std::mutex> lk(mu_);
    node_to_peer_id_.clear();
    peer_id_to_node_.clear();
}

void Libp2pCommunicator::close_all() {
    reset_links();
    if (handle_ >= 0) {
        opengp_libp2p_close(handle_);
        handle_ = -1;
    }
    self_peer_id_.clear();
    advertised_addrs_.clear();
}

} // namespace distributed
} // namespace opengp
