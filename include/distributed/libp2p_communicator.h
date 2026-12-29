#pragma once

#include "distributed/communicator.h"

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>

namespace opengp {
namespace distributed {

// Phase 3 libp2p communicator: go-libp2p QUIC v1 (IPv6+IPv4) + TCP + Circuit Relay v2 + DCUtR hole punching.
// Peer multiaddrs are exchanged via the Coordinator's peer_directory (no extra signaling server needed).
class Libp2pCommunicator : public ICommunicator {
public:
    Libp2pCommunicator() = default;
    ~Libp2pCommunicator() override;

    bool pre_register_init(const CommunicatorConfig & cfg) override;
    std::string advertised_endpoint() const override;

    bool init(const CommunicatorConfig & cfg, const std::string & self_node_id) override;
    void update_peer_directory(const std::unordered_map<std::string, std::string> & id_to_endpoint) override;
    bool prepare_links(const std::string & prev_node_id,
                       const std::string & next_node_id,
                       const std::string & head_node_id) override;
    bool send_packet(const std::string & peer_node_id, const WireActivationMsg & msg,
                     size_t * ack_bytes = nullptr) override;
    bool recv_packet(const std::string & expected_peer_id,
                     WireActivationMsg & out_msg,
                     int                 timeout_ms) override;
    CommTrafficStats get_traffic_stats() const override;
    void reset_traffic_stats() override;

    bool supports_peer_monitor() const override { return true; }
    void start_peer_monitor(const std::string & peer_node_id, int interval_ms, int timeout_ms) override;
    void stop_peer_monitor(const std::string & peer_node_id) override;
    void stop_all_peer_monitors() override;
    bool poll_peer_monitor_fault(std::string & out_peer_node_id, std::string & out_reason) override;
    bool reconnect_peer(const std::string & peer_node_id) override;
    void get_peer_monitor_stats(uint64_t & out_pings_sent, uint64_t & out_pings_skipped) const override;

    void reset_links() override;
    void close_all() override;

private:
    bool ensure_host_started(const CommunicatorConfig & cfg);

    CommunicatorConfig cfg_;
    std::string        self_node_id_;
    int                handle_ = -1;
    std::string        self_peer_id_;
    std::string        advertised_addrs_;

    std::mutex                                   mu_;
    std::unordered_map<std::string, std::string> peer_addrs_;      // node_id -> multiaddrs CSV
    std::unordered_map<std::string, std::string> node_to_peer_id_; // node_id -> libp2p PeerID
    std::unordered_map<std::string, std::string> peer_id_to_node_; // libp2p PeerID -> node_id

    std::atomic<uint64_t> tx_bytes_{0};
    std::atomic<uint64_t> rx_bytes_{0};
    std::atomic<uint64_t> tx_packets_{0};
    std::atomic<uint64_t> rx_packets_{0};
};

} // namespace distributed
} // namespace opengp
