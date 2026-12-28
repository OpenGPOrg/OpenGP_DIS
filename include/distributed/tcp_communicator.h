#pragma once

#include "distributed/communicator.h"
#include "distributed/tcp_connection.h"

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace opengp {
namespace distributed {

// Full-duplex LAN/WAN TCP communicator:
//   - Single shared full-duplex TCP connection per peer pair (piggybacks ACKs, keeps 1 warm cwnd)
//   - Deterministic tie-breaking in prepare_links() (smaller node_id dials, larger accepts),
//     with automatic one-way firewall fallback if the peer couldn't connect inbound
//   - 64 KiB buffered reads + coalesced writev() sends + TCP_QUICKACK
class Ipv4TcpCommunicator : public ICommunicator {
public:
    Ipv4TcpCommunicator() = default;
    ~Ipv4TcpCommunicator() override;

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
    void reset_links() override;
    void close_all() override;

private:
    bool                               ensure_listener();
    void                               drain_pending_accepts();
    std::shared_ptr<TcpPeerConnection> find_peer_conn(const std::string & peer_node_id);
    void                               drop_peer_conn(const std::string & peer_node_id,
                                                      const std::shared_ptr<TcpPeerConnection> & expected);
    std::shared_ptr<TcpPeerConnection> get_or_connect_peer(const std::string & peer_node_id,
                                                           int                 timeout_override_ms = -1);
    std::shared_ptr<TcpPeerConnection> accept_until_peer(const std::string & expected_peer_id,
                                                         int                 timeout_ms);

    CommunicatorConfig cfg_;
    std::string        self_node_id_;
    int                listen_fd_ = -1;

    std::mutex                                                      mu_;
    std::mutex                                                      accept_mu_;
    std::unordered_map<std::string, std::string>                    peer_directory_;
    std::unordered_map<std::string, std::shared_ptr<TcpPeerConnection>> peers_;

    std::atomic<uint64_t> tx_bytes_{0};
    std::atomic<uint64_t> rx_bytes_{0};
    std::atomic<uint64_t> tx_packets_{0};
    std::atomic<uint64_t> rx_packets_{0};
};

} // namespace distributed
} // namespace opengp
