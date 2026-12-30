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
    std::string activation_host_id; // Optional shared physical host label for containers
    std::string models_dir            = "./models";
    std::string device                = "auto";  // auto | gpu | cpu
    int         gpu_id                = -1;
    int         threads               = 0;
    float       vram_contribution_pct = 0.85f;
    std::string kv_precision          = "f16";   // f16 | f32 | q8_0 | q4_0
    std::string lm_head_device        = "auto";  // auto | gpu | cpu
};

struct Libp2pConfig {
    std::vector<std::string> listen_addrs; // Optional multiaddrs; empty = QUIC+TCP on IPv6 (+IPv4 if enabled)
    std::vector<std::string> relay_addrs;  // Optional Circuit Relay v2 /p2p/... multiaddrs
    bool                     enable_hole_punching = true;
    bool                     allow_loopback       = false;
    bool                     enable_ipv4          = true;
    bool                     enable_ipv6          = true;
    bool                     force_relay          = false;
    bool                     strict_direct_udp    = false;
    bool                     force_dcutr          = false;
};

struct CommunicatorConfig {
    std::string  transport          = "ipv4_tcp"; // ipv4_tcp | libp2p
    bool         activation_compression = true; // negotiated lossless network prefill
    std::string  activation_dtype   = "fp16";     // fp16 | fp32
    std::string  final_hidden_dtype = "fp16";     // fp16 | fp32
    std::string  listen_host        = "0.0.0.0";
    int          listen_port        = 9001;
    std::string  advertise_host     = "127.0.0.1";
    int          connect_timeout_ms = 5000;
    int          io_timeout_ms      = 120000;
    bool         tcp_nodelay        = true;
    int          max_message_mb     = 64;
    Libp2pConfig libp2p;
};

struct FaultDetectionConfig {
    std::string mode                             = "composite"; // ack_timeout | coordinator | composite
    int         ack_timeout_ms                   = 5000;
    int         coordinator_timeout_ms           = 5000;
    int         inference_heartbeat_ms           = 1000;
    int         poll_interval_ms                 = 200;
    bool        peer_ping_enabled                = true;  // Activity-gated /ipfs/ping/1.0.0 ring health on libp2p
    int         peer_ping_interval_ms            = 1000;
    int         peer_ping_timeout_ms             = 5000;
    int         active_coordinator_keepalive_sec = 30;    // Slow fallback keepalive when peer ping is active
};

struct PassiveCheckpointConfig {
    bool        enabled           = false;
    std::string daemon_url        = "http://127.0.0.1:7070";
    int         checkpoint_tokens = 32;
    int         rs_k              = 2;
    int         rs_m              = 1;
    int         http_timeout_ms   = 30000;
    int         recovery_wait_ms  = 60000;
};

struct EvalConfig {
    bool             enabled              = false;
    bool             prefix_cache_enabled = true;
    std::string      trace_dir;
    std::vector<int> trace_layers;
    bool             trace_logits         = false;
    bool             trace_activations    = false;
    bool             trace_wire           = false;
};

struct ExecutorConfig {
    CoordinatorConfig       coordinator;
    NodeConfig              node;
    CommunicatorConfig      communicator;
    FaultDetectionConfig    fault_detection;
    PassiveCheckpointConfig passive_checkpoint;
    EvalConfig              eval;

    static bool load_from_file(const std::string & path, ExecutorConfig & out, std::string & err);
};

} // namespace distributed
} // namespace opengp
