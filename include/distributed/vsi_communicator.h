#pragma once

#include "distributed/communicator.h"
#include "distributed/control_client.h"
#include "vsi_p2p_config.h"
#include "vsi_p2p_types.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace opengp {
namespace distributed {

// Phase 2 WAN P2P communicator: independent VSI_P2P WebSocket signaling + direct IPv6/IPv4 UDP + VSI-QUIC.
// Supports multiple concurrent per-peer P2PEstablishedLink sockets (e.g., prev + next on middle stages).
class VsiP2pCommunicator : public ICommunicator {
public:
    VsiP2pCommunicator() = default;
    ~VsiP2pCommunicator() override;

    bool pre_register_init(const CommunicatorConfig & cfg) override;
    std::string advertised_endpoint() const override;

    bool init(const CommunicatorConfig & cfg, const std::string & self_node_id) override;
    void update_peer_directory(const std::unordered_map<std::string, std::string> & id_to_endpoint) override;
    bool prepare_links(const std::string & prev_node_id,
                       const std::string & next_node_id,
                       const std::string & head_node_id) override;
    bool send_packet(const std::string & peer_node_id, const WireActivationMsg & msg) override;
    bool recv_packet(const std::string & expected_peer_id,
                     WireActivationMsg & out_msg,
                     int                 timeout_ms) override;
    CommTrafficStats get_traffic_stats() const override;
    void reset_traffic_stats() override;
    void reset_links() override;
    void close_all() override;

private:
    struct LanPacket {
        uint8_t     type = 0; // 1 = SYN, 2 = ACK
        uint64_t    conn_id = 0;
        uint16_t    port6 = 0;
        uint16_t    port4 = 0;
        std::string from_id;
        std::string to_id;
        std::string sender_ip;
        uint16_t    sender_port = 0;
    };

    bool ensure_lan_socket_bound(const CommunicatorConfig & cfg);
    bool try_establish_lan_direct(const std::string & peer_id, bool initiate, int timeout_ms);
    bool ensure_signaling_connected();
    bool establish_with_peer(const std::string & peer_id, bool initiate);
    void start_keepalive_thread();
    void stop_keepalive_thread();
    void keepalive_loop();

    CommunicatorConfig cfg_;
    std::string        self_node_id_;
    CcConfig           cc_cfg_ {};
    char               cached_ipv6_[64] {};
    int                lan_fd_ = -1;
    uint16_t           lan_port_ = 0;
    std::string        advertised_lan_ep_;
    WsControlClient    sig_ws_;
    uint64_t           attempt_seq_ = 0;

    std::mutex                                          mu_;
    std::unordered_map<std::string, P2PEstablishedLink> links_;
    std::unordered_map<std::string, std::string>        peer_endpoints_;
    std::unordered_map<std::string, LanPacket>          pending_lan_syns_;
    std::unordered_map<std::string, LanPacket>          pending_lan_acks_;
    std::unordered_map<std::string, std::string>        pending_invites_; // from_id -> attempt_id

    std::atomic<uint64_t> tx_bytes_{0};
    std::atomic<uint64_t> rx_bytes_{0};
    std::atomic<uint64_t> tx_packets_{0};
    std::atomic<uint64_t> rx_packets_{0};

    std::mutex              ka_mu_;
    std::condition_variable ka_cv_;
    std::atomic<bool>       ka_stop_{false};
    std::thread             ka_thread_;
};

} // namespace distributed
} // namespace opengp
