#include "distributed/config.h"
#include "server/mini_json.h"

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
        out.node.activation_host_id = read_str(n, "activation_host_id", out.node.activation_host_id);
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
        out.communicator.activation_compression = read_bool(cm, "activation_compression", out.communicator.activation_compression);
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

    if (const JsonValue * fd = root.find("fault_detection")) {
        out.fault_detection.mode                             = read_str(fd, "mode", out.fault_detection.mode);
        out.fault_detection.ack_timeout_ms                   = read_int(fd, "ack_timeout_ms", out.fault_detection.ack_timeout_ms);
        out.fault_detection.coordinator_timeout_ms           = read_int(fd, "coordinator_timeout_ms", out.fault_detection.coordinator_timeout_ms);
        out.fault_detection.inference_heartbeat_ms           = read_int(fd, "inference_heartbeat_ms", out.fault_detection.inference_heartbeat_ms);
        out.fault_detection.poll_interval_ms                 = read_int(fd, "poll_interval_ms", out.fault_detection.poll_interval_ms);
        out.fault_detection.peer_ping_enabled                = read_bool(fd, "peer_ping_enabled", out.fault_detection.peer_ping_enabled);
        out.fault_detection.peer_ping_interval_ms            = read_int(fd, "peer_ping_interval_ms", out.fault_detection.peer_ping_interval_ms);
        out.fault_detection.peer_ping_timeout_ms             = read_int(fd, "peer_ping_timeout_ms", out.fault_detection.peer_ping_timeout_ms);
        out.fault_detection.active_coordinator_keepalive_sec = read_int(fd, "active_coordinator_keepalive_sec", out.fault_detection.active_coordinator_keepalive_sec);
    }

    if (const JsonValue * pc = root.find("passive_checkpoint")) {
        out.passive_checkpoint.enabled           = read_bool(pc, "enabled", out.passive_checkpoint.enabled);
        out.passive_checkpoint.daemon_url        = read_str(pc, "daemon_url", out.passive_checkpoint.daemon_url);
        out.passive_checkpoint.checkpoint_tokens = read_int(pc, "checkpoint_tokens", out.passive_checkpoint.checkpoint_tokens);
        out.passive_checkpoint.rs_k              = read_int(pc, "rs_k", out.passive_checkpoint.rs_k);
        out.passive_checkpoint.rs_m              = read_int(pc, "rs_m", out.passive_checkpoint.rs_m);
        out.passive_checkpoint.http_timeout_ms   = read_int(pc, "http_timeout_ms", out.passive_checkpoint.http_timeout_ms);
        out.passive_checkpoint.recovery_wait_ms  = read_int(pc, "recovery_wait_ms", out.passive_checkpoint.recovery_wait_ms);
    }

    return true;
}

} // namespace distributed
} // namespace opengp
