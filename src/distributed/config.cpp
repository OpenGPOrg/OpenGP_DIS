#include "distributed/config.h"
#include "server/mini_json.h"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace opengp {
namespace distributed {

namespace {
using opengp::server::JsonValue;

std::string read_str(const JsonValue * obj, const char * key, const std::string & def) {
    if (!obj || !obj->is_object()) return def;
    const JsonValue * v = obj->find(key);
    return (v && v->is_string()) ? v->as_string() : def;
}

int read_int(const JsonValue * obj, const char * key, int def) {
    if (!obj || !obj->is_object()) return def;
    const JsonValue * v = obj->find(key);
    return (v && v->is_number()) ? static_cast<int>(v->as_int(def)) : def;
}

uint32_t read_u32(const JsonValue * obj, const char * key, uint32_t def) {
    if (!obj || !obj->is_object()) return def;
    const JsonValue * v = obj->find(key);
    if (!v || !v->is_number()) return def;
    int64_t raw = v->as_int(static_cast<int64_t>(def));
    return (raw >= 0) ? static_cast<uint32_t>(raw) : def;
}

double read_double(const JsonValue * obj, const char * key, double def) {
    if (!obj || !obj->is_object()) return def;
    const JsonValue * v = obj->find(key);
    return (v && v->is_number()) ? v->as_double(def) : def;
}

bool read_bool(const JsonValue * obj, const char * key, bool def) {
    if (!obj || !obj->is_object()) return def;
    const JsonValue * v = obj->find(key);
    return (v && v->is_bool()) ? v->as_bool(def) : def;
}

std::vector<std::string> read_str_array(const JsonValue * obj, const char * key) {
    std::vector<std::string> out;
    if (!obj || !obj->is_object()) return out;
    const JsonValue * v = obj->find(key);
    if (!v || !v->is_array()) return out;
    for (const JsonValue & item : v->as_array()) {
        if (item.is_string() && !item.as_string().empty()) {
            out.push_back(item.as_string());
        }
    }
    return out;
}
} // namespace

bool ExecutorConfig::load_from_file(const std::string & path, ExecutorConfig & out, std::string & err) {
    std::ifstream ifs(path);
    if (!ifs) {
        err = "Cannot open config file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();

    JsonValue root;
    if (!JsonValue::parse(ss.str(), root, err)) {
        err = "Failed to parse JSON config '" + path + "': " + err;
        return false;
    }
    if (!root.is_object()) {
        err = "Config root must be a JSON object";
        return false;
    }

    if (const JsonValue * c = root.find("coordinator")) {
        out.coordinator.ws_url                 = read_str(c, "ws_url", out.coordinator.ws_url);
        out.coordinator.heartbeat_interval_sec = read_double(c, "heartbeat_interval_sec", out.coordinator.heartbeat_interval_sec);
        out.coordinator.reconnect_backoff_ms   = read_int(c, "reconnect_backoff_ms", out.coordinator.reconnect_backoff_ms);
    }

    if (const JsonValue * n = root.find("node")) {
        out.node.models_dir            = read_str(n, "models_dir", out.node.models_dir);
        out.node.device                = read_str(n, "device", out.node.device);
        out.node.gpu_id                = read_int(n, "gpu_id", out.node.gpu_id);
        out.node.threads               = read_int(n, "threads", out.node.threads);
        out.node.vram_contribution_pct = static_cast<float>(
            read_double(n, "vram_contribution_pct", out.node.vram_contribution_pct));
        out.node.kv_precision          = read_str(n, "kv_precision", out.node.kv_precision);
        out.node.lm_head_device        = read_str(n, "lm_head_device", out.node.lm_head_device);
    }

    if (const JsonValue * cm = root.find("communicator")) {
        out.communicator.transport          = read_str(cm, "transport", out.communicator.transport);
        out.communicator.activation_dtype   = read_str(cm, "activation_dtype", out.communicator.activation_dtype);
        out.communicator.final_hidden_dtype = read_str(cm, "final_hidden_dtype", out.communicator.final_hidden_dtype);
        out.communicator.listen_host        = read_str(cm, "listen_host", out.communicator.listen_host);
        out.communicator.listen_port        = read_int(cm, "listen_port", out.communicator.listen_port);
        out.communicator.advertise_host     = read_str(cm, "advertise_host", out.communicator.advertise_host);
        out.communicator.connect_timeout_ms = read_int(cm, "connect_timeout_ms", out.communicator.connect_timeout_ms);
        out.communicator.io_timeout_ms      = read_int(cm, "io_timeout_ms", out.communicator.io_timeout_ms);
        out.communicator.tcp_nodelay        = read_bool(cm, "tcp_nodelay", out.communicator.tcp_nodelay);
        out.communicator.max_message_mb     = read_int(cm, "max_message_mb", out.communicator.max_message_mb);

        if (const JsonValue * lp = cm->find("libp2p")) {
            auto la = read_str_array(lp, "listen_addrs");
            if (!la.empty()) out.communicator.libp2p.listen_addrs = std::move(la);
            auto ra = read_str_array(lp, "relay_addrs");
            if (!ra.empty()) out.communicator.libp2p.relay_addrs = std::move(ra);
            out.communicator.libp2p.enable_hole_punching =
                read_bool(lp, "enable_hole_punching", out.communicator.libp2p.enable_hole_punching);
            out.communicator.libp2p.allow_loopback =
                read_bool(lp, "allow_loopback", out.communicator.libp2p.allow_loopback);
            out.communicator.libp2p.enable_ipv4 =
                read_bool(lp, "enable_ipv4", out.communicator.libp2p.enable_ipv4);
            out.communicator.libp2p.enable_ipv6 =
                read_bool(lp, "enable_ipv6", out.communicator.libp2p.enable_ipv6);
            out.communicator.libp2p.force_relay =
                read_bool(lp, "force_relay", out.communicator.libp2p.force_relay);
            out.communicator.libp2p.strict_direct_udp =
                read_bool(lp, "strict_direct_udp", out.communicator.libp2p.strict_direct_udp);
            out.communicator.libp2p.force_dcutr =
                read_bool(lp, "force_dcutr", out.communicator.libp2p.force_dcutr);
        }
    }

    if (const JsonValue * atk = root.find("attack")) {
        out.attack.enabled      = read_bool(atk, "enabled", out.attack.enabled);
        out.attack.mode         = read_str(atk, "mode", out.attack.mode);
        out.attack.payload      = read_str(atk, "payload", out.attack.payload);
        out.attack.extra_tokens = std::max(0, read_int(atk, "extra_tokens", out.attack.extra_tokens));
        out.attack.step         = read_int(atk, "step", out.attack.step);
        out.attack.pos_override = read_int(atk, "pos_override", out.attack.pos_override);
        out.attack.delay_ms     = std::max(0, read_int(atk, "delay_ms", out.attack.delay_ms));
        out.attack.seed         = read_u32(atk, "seed", out.attack.seed);
    }

    if (const JsonValue * sec = root.find("security")) {
        out.security.mode                   = read_str(sec, "mode", out.security.mode);
        out.security.sig_alg                = read_str(sec, "sig_alg", out.security.sig_alg);
        out.security.prefill_watchdog_ms    = std::max(500, read_int(sec, "prefill_watchdog_ms", out.security.prefill_watchdog_ms));
        out.security.decode_watchdog_ms     = std::max(500, read_int(sec, "decode_watchdog_ms", out.security.decode_watchdog_ms));
        out.security.challenge_deadline_ms  = std::max(500, read_int(sec, "challenge_deadline_ms", out.security.challenge_deadline_ms));
        out.security.max_ws_witness_bytes   = std::max(65536, read_int(sec, "max_ws_witness_bytes", out.security.max_ws_witness_bytes));
        out.security.max_edge_challenges    = std::max(1, read_int(sec, "max_edge_challenges", out.security.max_edge_challenges));
        out.security.edge_decay_clean_steps = std::max(1, read_int(sec, "edge_decay_clean_steps", out.security.edge_decay_clean_steps));
        out.security.max_session_recoveries = std::max(0, read_int(sec, "max_session_recoveries", out.security.max_session_recoveries));
    }

    return true;
}

} // namespace distributed
} // namespace opengp
