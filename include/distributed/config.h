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
    std::string  activation_dtype   = "fp16";     // fp16 | fp32
    std::string  final_hidden_dtype = "fp32";     // fp32 | fp16
    std::string  listen_host        = "0.0.0.0";
    int          listen_port        = 9001;
    std::string  advertise_host     = "127.0.0.1";
    int          connect_timeout_ms = 5000;
    int          io_timeout_ms      = 120000;
    bool         tcp_nodelay        = true;
    int          max_message_mb     = 64;
    Libp2pConfig libp2p;
};

struct AttackConfig {
    bool        enabled      = false;
    std::string mode         = "none";    // none | prefill_inflate | decode_inflate | kv_desync | omission_or_stall
    std::string payload      = "uniform"; // uniform | normal_matched | zero | duplicate_last
    int         extra_tokens = 0;         // Extra synthetic tokens appended on inflate attacks
    int         step         = -1;        // Target step_id (0=prefill, >=1=decode), or -1 for all applicable steps
    int         pos_override = 0;         // Forged pos_ids[0] for kv_desync (0 = reset, < n_past = truncate)
    int         delay_ms     = 0;         // Pre-send stall in ms for omission_or_stall (0 = drop packet)
    uint32_t    seed         = 42;        // PRNG seed for synthetic payloads (0 = random_device)
};

struct SecurityConfig {
    std::string mode                   = "none";  // none | strict
    std::string sig_alg                = "ed448"; // ed448 | ecdsa-p384 | ed25519
    int         prefill_watchdog_ms    = 15000;
    int         decode_watchdog_ms     = 5000;
    int         challenge_deadline_ms  = 5000;
    int         max_ws_witness_bytes   = 4 * 1024 * 1024;
    int         max_edge_challenges    = 2;
    int         edge_decay_clean_steps = 32;
    int         max_session_recoveries = 3;

    bool is_strict() const { return mode == "strict"; }
};

struct ExecutorConfig {
    CoordinatorConfig  coordinator;
    NodeConfig         node;
    CommunicatorConfig communicator;
    AttackConfig       attack;
    SecurityConfig     security;

    static bool load_from_file(const std::string & path, ExecutorConfig & out, std::string & err);
};

} // namespace distributed
} // namespace opengp
