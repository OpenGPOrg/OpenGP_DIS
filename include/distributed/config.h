#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace opengp {
namespace distributed {

struct CoordinatorConfig {
    std::string ws_url                 = "ws://127.0.0.1:8765";
    double      heartbeat_interval_sec = 5.0;
    int         reconnect_backoff_ms   = 2000;
};

struct NodeConfig {
    std::string models_dir            = "./models";
    std::string device                = "auto";  // auto | gpu | cpu
    int         gpu_id                = -1;
    int         threads               = 0;
    float       vram_contribution_pct = 0.85f;
    std::string kv_precision          = "f16";   // f16 | f32 | q8_0 | q4_0
    std::string lm_head_device        = "auto";  // auto | gpu | cpu
};

struct VsiP2pConfig {
    std::string signaling_ws_url = "ws://127.0.0.1:8766"; // Independent VSI_P2P signaling server
    std::string cc_profile       = "wan";
    std::string config_path      = "config/vsi_cc_config.json";
    bool        auto_accept      = true;
    bool        allow_loopback   = false;
    bool        enable_ipv4      = true;
    int         probe_timeout_ms = 10000;
};

struct Libp2pConfig {
    std::vector<std::string> listen_addrs; // Optional multiaddrs; empty = QUIC+TCP on IPv6 (+IPv4 if enabled)
    std::vector<std::string> relay_addrs;  // Optional Circuit Relay v2 /p2p/... multiaddrs
    bool                     enable_hole_punching = true;
    bool                     allow_loopback       = false;
    bool                     enable_ipv4          = true;
    bool                     force_relay          = false;
    bool                     strict_direct_udp    = false;
};

struct CommunicatorConfig {
    std::string  transport          = "ipv4_tcp"; // ipv4_tcp | vsi_p2p | libp2p
    std::string  activation_dtype   = "fp16";     // fp16 | fp32
    std::string  final_hidden_dtype = "fp32";     // fp32 | fp16
    std::string  listen_host        = "0.0.0.0";
    int          listen_port        = 9001;
    std::string  advertise_host     = "127.0.0.1";
    int          connect_timeout_ms = 5000;
    int          io_timeout_ms      = 120000;
    bool         tcp_nodelay        = true;
    int          max_message_mb     = 64;
    VsiP2pConfig vsi_p2p;
    Libp2pConfig libp2p;
};

struct ExecutorConfig {
    CoordinatorConfig  coordinator;
    NodeConfig         node;
    CommunicatorConfig communicator;

    static bool load_from_file(const std::string & path, ExecutorConfig & out, std::string & err);
};

} // namespace distributed
} // namespace opengp
