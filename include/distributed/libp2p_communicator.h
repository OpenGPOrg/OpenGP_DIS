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
    void set_frame_limits(const FrameLimits & limits) override;
    void update_peer_directory(const std::unordered_map<std::string, std::string> & id_to_endpoint) override;
    bool prepare_links(const std::string & prev_node_id,
                       const std::string & next_node_id,
                       const std::string & head_node_id) override;
    bool send_packet(const std::string & peer_node_id, const WireActivationMsg & msg) override;
    bool recv_packet(const std::string & expected_peer_id,
                     WireActivationMsg & out_msg,
                     int                 timeout_ms,
                     RecvStatus *        out_status = nullptr) override;
    CommTrafficStats get_traffic_stats() const override;
    void reset_traffic_stats() override;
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
    FrameLimits                                  frame_limits_;
    std::unordered_map<std::string, std::string> peer_addrs_;      // node_id -> multiaddrs CSV
    std::unordered_map<std::string, std::string> node_to_peer_id_; // node_id -> libp2p PeerID

    std::atomic<uint64_t> tx_bytes_{0};
    std::atomic<uint64_t> rx_bytes_{0};
    std::atomic<uint64_t> tx_packets_{0};
    std::atomic<uint64_t> rx_packets_{0};
};

} // namespace distributed
} // namespace opengp
