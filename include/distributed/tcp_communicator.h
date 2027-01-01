#pragma once

#include "distributed/communicator.h"

#include <mutex>
#include <string>
#include <unordered_map>

namespace opengp {
namespace distributed {

// Phase 1 LAN communicator: persistent TCP connections with OGPH peer-ID hello & OGPA tensor frames.
class Ipv4TcpCommunicator : public ICommunicator {
public:
    Ipv4TcpCommunicator() = default;
    ~Ipv4TcpCommunicator() override;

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
    void interrupt_recv() override;
    void abort_active_io() override;
    void reset_links() override;
    void close_all() override;

private:
    bool ensure_listener();
    int  get_or_connect_outbound(const std::string & peer_node_id);
    int  accept_until_peer(const std::string & expected_peer_id, int timeout_ms);

    CommunicatorConfig cfg_;
    std::string        self_node_id_;
    int                listen_fd_ = -1;

    std::mutex                                   mu_;
    FrameLimits                                  frame_limits_;
    std::unordered_map<std::string, std::string> peer_directory_;
    std::unordered_map<std::string, int>         outbound_fds_;
    std::unordered_map<std::string, int>         inbound_fds_;

    std::atomic<bool>     io_aborted_{false};
    std::atomic<bool>     recv_interrupted_{false};
    std::atomic<uint64_t> tx_bytes_{0};
    std::atomic<uint64_t> rx_bytes_{0};
    std::atomic<uint64_t> tx_packets_{0};
    std::atomic<uint64_t> rx_packets_{0};
};

} // namespace distributed
} // namespace opengp
