#include "common/eval_utils.h"
#include "distributed/executor.h"
#include "distributed/activation_codec.h"
#include "server/http_server.h"
#include "server/think_parser.h"
#include <cstring>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <poll.h>
#include <sstream>
#include <unordered_map>

namespace opengp {
namespace distributed {

namespace {
using opengp::server::JsonValue;

void log_compression(const WireActivationMsg & msg, size_t wire_bytes) {
    const size_t bytes = wire_bytes - msg.pos_ids.size() * sizeof(int32_t);
    if (bytes < msg.payload.size()) {
        std::cout << "[Activation] Prefill payload " << msg.payload.size() << " -> " << bytes << " bytes\n";
    }
}

std::string format_bytes(uint64_t bytes) {
    std::ostringstream oss;
    if (bytes < 1024ULL) {
        oss << bytes << " B";
    } else if (bytes < 1024ULL * 1024ULL) {
        oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / 1024.0) << " KB";
    } else {
        oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MB";
    }
    return oss.str();
}

reasoner::DevicePreference parse_device_pref(const std::string & s) {
    if (s == "gpu" || s == "GPU") return reasoner::DevicePreference::GPU;
    if (s == "cpu" || s == "CPU") return reasoner::DevicePreference::CPU;
    return reasoner::DevicePreference::AUTO;
}

reasoner::KVPrecision parse_kv_prec(const std::string & s) {
    if (s == "f32" || s == "fp32") return reasoner::KVPrecision::F32;
    if (s == "q8_0") return reasoner::KVPrecision::Q8_0;
    if (s == "q4_0") return reasoner::KVPrecision::Q4_0;
    return reasoner::KVPrecision::F16;
}

responder::LmHeadDevice parse_lm_head_dev(const std::string & s) {
    if (s == "gpu" || s == "GPU") return responder::LmHeadDevice::GPU;
    if (s == "cpu" || s == "CPU") return responder::LmHeadDevice::CPU;
    return responder::LmHeadDevice::AUTO;
}

std::string jstr(const JsonValue & obj, const char * key, const std::string & def = "") {
    const JsonValue * v = obj.find(key);
    return (v && v->is_string()) ? v->as_string() : def;
}

int jint(const JsonValue & obj, const char * key, int def = 0) {
    const JsonValue * v = obj.find(key);
    return (v && v->is_number()) ? static_cast<int>(v->as_int(def)) : def;
}

bool jbool(const JsonValue & obj, const char * key, bool def = false) {
    const JsonValue * v = obj.find(key);
    return (v && v->is_bool()) ? v->as_bool(def) : def;
}

double jdouble(const JsonValue & obj, const char * key, double def = 0.0) {
    const JsonValue * v = obj.find(key);
    return (v && v->is_number()) ? v->as_double(def) : def;
}

JsonValue sampler_config_to_json(const responder::SamplerConfig & sc) {
    JsonValue obj = JsonValue::object();
    obj.set("temperature", JsonValue::from_double(sc.temperature));
    obj.set("top_k", JsonValue::from_int(sc.top_k));
    obj.set("top_p", JsonValue::from_double(sc.top_p));
    obj.set("min_p", JsonValue::from_double(sc.min_p));
    obj.set("repeat_penalty", JsonValue::from_double(sc.repeat_penalty));
    obj.set("repeat_last_n", JsonValue::from_int(static_cast<int64_t>(sc.repeat_last_n)));
    obj.set("seed", JsonValue::from_int(static_cast<int64_t>(sc.seed)));
    return obj;
}

responder::SamplerConfig parse_sampler_config_json(const JsonValue &              obj,
                                                   const responder::SamplerConfig & base) {
    responder::SamplerConfig sc = base;
    sc.temperature    = static_cast<float>(jdouble(obj, "temperature", sc.temperature));
    sc.top_k          = jint(obj, "top_k", sc.top_k);
    sc.top_p          = static_cast<float>(jdouble(obj, "top_p", sc.top_p));
    sc.min_p          = static_cast<float>(jdouble(obj, "min_p", sc.min_p));
    sc.repeat_penalty = static_cast<float>(jdouble(obj, "repeat_penalty", sc.repeat_penalty));
    sc.repeat_last_n  = static_cast<size_t>(std::max(0, jint(obj, "repeat_last_n", static_cast<int>(sc.repeat_last_n))));
    sc.seed           = static_cast<uint32_t>(std::max<int64_t>(0, jint(obj, "seed", static_cast<int>(sc.seed))));
    return sc;
}

int64_t unix_now() {
    return static_cast<int64_t>(std::time(nullptr));
}

std::string make_error_json(const std::string & message, const std::string & type = "invalid_request_error") {
    JsonValue err = JsonValue::object();
    err.set("message", JsonValue::from_string(message));
    err.set("type", JsonValue::from_string(type));
    JsonValue root = JsonValue::object();
    root.set("error", std::move(err));
    return root.dump();
}

std::string make_chunk_json(const std::string & id,
                            int64_t             created,
                            const std::string & model_id,
                            const std::string & delta_role,
                            const std::string & delta_content,
                            const std::string & finish_reason,
                            const std::string & delta_reasoning = "") {
    JsonValue delta = JsonValue::object();
    if (!delta_role.empty())      delta.set("role", JsonValue::from_string(delta_role));
    if (!delta_reasoning.empty()) delta.set("reasoning_content", JsonValue::from_string(delta_reasoning));
    if (!delta_content.empty())   delta.set("content", JsonValue::from_string(delta_content));

    JsonValue choice = JsonValue::object();
    choice.set("index", JsonValue::from_int(0));
    choice.set("delta", std::move(delta));
    choice.set("finish_reason", finish_reason.empty() ? JsonValue::null() : JsonValue::from_string(finish_reason));

    JsonValue choices = JsonValue::array();
    choices.push_back(std::move(choice));

    JsonValue root = JsonValue::object();
    root.set("id", JsonValue::from_string(id));
    root.set("object", JsonValue::from_string("chat.completion.chunk"));
    root.set("created", JsonValue::from_int(created));
    root.set("model", JsonValue::from_string(model_id));
    root.set("choices", std::move(choices));
    return root.dump();
}

std::string make_completion_json(const std::string & id,
                                 int64_t             created,
                                 const std::string & model_id,
                                 const std::string & content,
                                 const std::string & finish_reason,
                                 int64_t             prompt_tokens,
                                 int64_t             completion_tokens,
                                 const std::string & reasoning_content = "") {
    JsonValue msg = JsonValue::object();
    msg.set("role", JsonValue::from_string("assistant"));
    if (!reasoning_content.empty()) {
        msg.set("reasoning_content", JsonValue::from_string(reasoning_content));
    }
    msg.set("content", JsonValue::from_string(content));

    JsonValue choice = JsonValue::object();
    choice.set("index", JsonValue::from_int(0));
    choice.set("message", std::move(msg));
    choice.set("finish_reason", JsonValue::from_string(finish_reason));

    JsonValue choices = JsonValue::array();
    choices.push_back(std::move(choice));

    JsonValue usage = JsonValue::object();
    usage.set("prompt_tokens", JsonValue::from_int(prompt_tokens));
    usage.set("completion_tokens", JsonValue::from_int(completion_tokens));
    usage.set("total_tokens", JsonValue::from_int(prompt_tokens + completion_tokens));

    JsonValue root = JsonValue::object();
    root.set("id", JsonValue::from_string(id));
    root.set("object", JsonValue::from_string("chat.completion"));
    root.set("created", JsonValue::from_int(created));
    root.set("model", JsonValue::from_string(model_id));
    root.set("choices", std::move(choices));
    root.set("usage", std::move(usage));
    return root.dump();
}

bool extract_messages(const JsonValue & body, std::vector<perception::ChatMessage> & out, std::string & err) {
    const JsonValue * msgs = body.find("messages");
    if (!msgs || !msgs->is_array() || msgs->as_array().empty()) {
        err = "'messages' must be a non-empty array";
        return false;
    }

    out.clear();
    for (const JsonValue & item : msgs->as_array()) {
        if (!item.is_object()) {
            err = "Each item in 'messages' must be an object";
            return false;
        }
        const JsonValue * role_v = item.find("role");
        const JsonValue * cont_v = item.find("content");
        if (!role_v || !role_v->is_string()) {
            err = "Each message must include string 'role'";
            return false;
        }
        std::string content;
        if (cont_v && cont_v->is_string()) {
            content = cont_v->as_string();
        } else if (cont_v && cont_v->is_array()) {
            for (const JsonValue & part : cont_v->as_array()) {
                if (part.is_object()) {
                    const JsonValue * txt = part.find("text");
                    if (txt && txt->is_string()) content += txt->as_string();
                }
            }
        } else if (cont_v && !cont_v->is_null()) {
            err = "Message 'content' must be a string, null, or text-part array";
            return false;
        }

        out.push_back({ role_v->as_string(), std::move(content) });
    }
    return true;
}

} // namespace

DistributedExecutor::~DistributedExecutor() {
    stop_worker_data_thread();
    if (comm_) comm_->close_all();
    ws_.close();
}

bool DistributedExecutor::init_and_register(const ExecutorConfig & cfg) {
    cfg_ = cfg;
    session_comm_cfg_ = cfg_.communicator;

    models_map_ = scan_models_dir(cfg_.node.models_dir);
    hw_ = probe_hardware(parse_device_pref(cfg_.node.device), cfg_.node.gpu_id, cfg_.node.threads);

    std::cout << "[Executor] Hardware : " << hw_.backend_kind << " | " << hw_.device_name << "\n"
              << "[Executor] Memory   : free_vram=" << (hw_.free_vram_bytes / (1024 * 1024))
              << " MB, free_ram=" << (hw_.free_ram_bytes / (1024 * 1024))
              << " MB, contrib=" << static_cast<int>(cfg_.node.vram_contribution_pct * 100) << "%\n";
    if (hw_.measured_bw_gbps > 0.0) {
        char bbuf[160];
        std::snprintf(bbuf, sizeof(bbuf),
                      "[Executor] Benchmark: decode_bw=%.1f GB/s, prefill=%.1f GFLOP/s (calibrated in %.0f ms)\n",
                      hw_.measured_bw_gbps, hw_.measured_prefill_gflops, hw_.benchmark_elapsed_ms);
        std::cout << bbuf;
    }
    std::cout << "[Executor] Models   : " << models_map_.size() << " GGUF file(s) in '"
              << cfg_.node.models_dir << "'\n";

    while (!stop_requested_) {
        std::cout << "[Executor] Connecting to Coordinator at " << cfg_.coordinator.ws_url << "...\n";
        if (ws_.connect(cfg_.coordinator.ws_url, 5000)) {
            break;
        }
        std::fprintf(stderr, "[!] Coordinator unreachable, retrying in %d ms...\n",
                     cfg_.coordinator.reconnect_backoff_ms);
        ::poll(nullptr, 0, cfg_.coordinator.reconnect_backoff_ms);
    }
    if (stop_requested_) return false;

    JsonValue hw_obj = JsonValue::object();
    hw_obj.set("backend_kind", JsonValue::from_string(hw_.backend_kind));
    hw_obj.set("device_name", JsonValue::from_string(hw_.device_name));
    hw_obj.set("is_gpu", JsonValue::from_bool(hw_.is_gpu));
    hw_obj.set("is_igpu", JsonValue::from_bool(hw_.is_igpu));
    hw_obj.set("free_vram_bytes", JsonValue::from_int(static_cast<int64_t>(hw_.free_vram_bytes)));
    hw_obj.set("total_vram_bytes", JsonValue::from_int(static_cast<int64_t>(hw_.total_vram_bytes)));
    hw_obj.set("free_ram_bytes", JsonValue::from_int(static_cast<int64_t>(hw_.free_ram_bytes)));
    hw_obj.set("total_ram_bytes", JsonValue::from_int(static_cast<int64_t>(hw_.total_ram_bytes)));
    hw_obj.set("cpu_threads", JsonValue::from_int(hw_.cpu_threads));
    hw_obj.set("measured_bw_gbps", JsonValue::from_double(hw_.measured_bw_gbps));
    hw_obj.set("measured_prefill_gflops", JsonValue::from_double(hw_.measured_prefill_gflops));

    JsonValue models_arr = JsonValue::array();
    for (const auto & kv : models_map_) {
        models_arr.push_back(JsonValue::from_string(kv.first));
    }

    JsonValue reg = JsonValue::object();
    reg.set("type", JsonValue::from_string("REGISTER"));
    if (!self_node_id_.empty()) {
        reg.set("node_id", JsonValue::from_string(self_node_id_));
    }
    reg.set("listen_endpoint", JsonValue::from_string(""));
    reg.set("contribution_pct", JsonValue::from_double(cfg_.node.vram_contribution_pct));
    reg.set("hardware", std::move(hw_obj));
    reg.set("available_models", std::move(models_arr));

    if (!ws_.send_text(reg.dump())) {
        std::fprintf(stderr, "[-] Failed to send REGISTER\n");
        return false;
    }

    std::string resp_raw;
    if (ws_.recv_text(resp_raw, 10000) <= 0) {
        std::fprintf(stderr, "[-] Timed out waiting for REGISTER_OK\n");
        return false;
    }

    JsonValue resp;
    std::string jerr;
    if (!JsonValue::parse(resp_raw, resp, jerr) || jstr(resp, "type") != "REGISTER_OK") {
        std::fprintf(stderr, "[-] Invalid REGISTER_OK response: %s\n", resp_raw.c_str());
        return false;
    }

    self_node_id_ = jstr(resp, "node_id");
    std::cout << "[Executor] Registered as node_id='" << self_node_id_
              << "' (awaiting session transport config from Coordinator)\n";
    return true;
}

void DistributedExecutor::send_ws_json(const JsonValue & msg) {
    std::lock_guard<std::mutex> lk(ws_send_mu_);
    ws_.send_text(msg.dump());
}

void DistributedExecutor::send_heartbeat(const std::string & state, const std::string & session_id) {
    JsonValue hb = JsonValue::object();
    hb.set("type", JsonValue::from_string("HEARTBEAT"));
    hb.set("node_id", JsonValue::from_string(self_node_id_));
    hb.set("state", JsonValue::from_string(state));
    hb.set("session_id", JsonValue::from_string(session_id));
    uint64_t vram_used = stage_loaded_ ? (reasoning_.get_weight_store().get_vram_used_bytes() +
                                          reasoning_.get_kv_cache().total_bytes())
                                       : 0;
    hb.set("vram_used_bytes", JsonValue::from_int(static_cast<int64_t>(vram_used)));
    send_ws_json(hb);
}

void DistributedExecutor::report_peer_fault(const FaultEvent & ev) {
    JsonValue r = JsonValue::object();
    r.set("type", JsonValue::from_string("REPORT_PEER_FAULT"));
    r.set("node_id", JsonValue::from_string(self_node_id_));
    r.set("session_id", JsonValue::from_string(ev.session_id.empty() ? stage_.session_id : ev.session_id));
    r.set("failed_node_id", JsonValue::from_string(ev.failed_node_id));
    r.set("step_id", JsonValue::from_int(static_cast<int64_t>(ev.step_id)));
    r.set("reason", JsonValue::from_string(ev.reason.empty() ? "ack_timeout" : ev.reason));
    send_ws_json(r);
}

bool DistributedExecutor::wait_for_ack_from(const std::string & peer_id,
                                            uint32_t            expected_packet_id,
                                            WireActivationMsg * out_piggyback_final) {
    const int poll_ms = (session_fd_cfg_.poll_interval_ms > 0) ? session_fd_cfg_.poll_interval_ms : 200;
    while (!stop_requested_.load() && (stage_.is_head || !data_stop_.load())) {
        FaultEvent fev;
        if (session_faulted_.load() || fault_detector_.poll_for_fault(fev)) {
            if (!session_faulted_.load()) {
                std::fprintf(stderr,
                             "[-] [FaultDetection] Peer '%s' faulted (step=%u, reason=%s) — reporting to Coordinator and waiting\n",
                             fev.failed_node_id.c_str(), fev.step_id, fev.reason.c_str());
                report_peer_fault(fev);
                session_faulted_.store(true);
            }
            return false;
        }

        WireActivationMsg msg;
        if (!comm_->recv_packet(peer_id, msg, poll_ms)) {
            continue;
        }
        if (msg.msg_type == WireMsgType::ACT_ACK) {
            uint32_t ack_pid = 0;
            if (decode_ack(msg, ack_pid)) {
                fault_detector_.register_incoming_ack(peer_id, ack_pid);
                if (ack_pid == expected_packet_id) {
                    return true;
                }
            }
            continue;
        }
        if (out_piggyback_final && is_final_response_msg(msg.msg_type)) {
            // 2-node ring (prev == next): final response (ACT_FINAL_HIDDEN or ACT_SAMPLED_TOKEN)
            // arrived before/instead of ACT_ACK
            fault_detector_.register_incoming_ack(peer_id, expected_packet_id);
            *out_piggyback_final = std::move(msg);
            return true;
        }
    }
    return false;
}

void DistributedExecutor::handle_inspect_model(const JsonValue & msg) {
    std::string req_id   = jstr(msg, "request_id");
    std::string model_id = jstr(msg, "model_id");

    JsonValue resp = JsonValue::object();
    resp.set("type", JsonValue::from_string("MODEL_INFO"));
    resp.set("request_id", JsonValue::from_string(req_id));

    auto it = models_map_.find(model_id);
    if (it == models_map_.end()) {
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("Model not found on node: " + model_id));
        ws_.send_text(resp.dump());
        return;
    }

    ModelInspection info = inspect_model(it->second, model_id);
    resp.set("ok", JsonValue::from_bool(info.ok));
    if (!info.ok) {
        resp.set("error", JsonValue::from_string(info.error));
        ws_.send_text(resp.dump());
        return;
    }

    resp.set("model_id", JsonValue::from_string(info.model_id));
    resp.set("arch", JsonValue::from_string(info.arch));
    resp.set("n_layers", JsonValue::from_int(info.n_layers));
    resp.set("d_model", JsonValue::from_int(info.d_model));
    resp.set("embed_bytes", JsonValue::from_int(static_cast<int64_t>(info.embed_bytes)));
    resp.set("lm_head_bytes", JsonValue::from_int(static_cast<int64_t>(info.lm_head_bytes)));
    resp.set("kv_bytes_per_tok_f16", JsonValue::from_int(static_cast<int64_t>(info.kv_bytes_per_tok_f16)));
    resp.set("kv_bytes_per_tok_f32", JsonValue::from_int(static_cast<int64_t>(info.kv_bytes_per_tok_f32)));
    resp.set("kv_bytes_per_tok_q8_0", JsonValue::from_int(static_cast<int64_t>(info.kv_bytes_per_tok_q8_0)));
    resp.set("kv_bytes_per_tok_q4_0", JsonValue::from_int(static_cast<int64_t>(info.kv_bytes_per_tok_q4_0)));

    JsonValue lw = JsonValue::array();
    for (uint64_t b : info.layer_weight_bytes) {
        lw.push_back(JsonValue::from_int(static_cast<int64_t>(b)));
    }
    resp.set("layer_weight_bytes", std::move(lw));
    ws_.send_text(resp.dump());
}

JsonValue DistributedExecutor::build_session_config_json() const {
    JsonValue lp = JsonValue::object();
    JsonValue relays = JsonValue::array();
    for (const auto & r : cfg_.communicator.libp2p.relay_addrs) {
        relays.push_back(JsonValue::from_string(r));
    }
    lp.set("relay_addrs", std::move(relays));
    lp.set("enable_hole_punching", JsonValue::from_bool(cfg_.communicator.libp2p.enable_hole_punching));
    lp.set("allow_loopback", JsonValue::from_bool(cfg_.communicator.libp2p.allow_loopback));
    lp.set("enable_ipv4", JsonValue::from_bool(cfg_.communicator.libp2p.enable_ipv4));
    lp.set("enable_ipv6", JsonValue::from_bool(cfg_.communicator.libp2p.enable_ipv6));
    lp.set("force_relay", JsonValue::from_bool(cfg_.communicator.libp2p.force_relay));
    lp.set("strict_direct_udp", JsonValue::from_bool(cfg_.communicator.libp2p.strict_direct_udp));
    lp.set("force_dcutr", JsonValue::from_bool(cfg_.communicator.libp2p.force_dcutr));

    JsonValue cm = JsonValue::object();
    cm.set("transport", JsonValue::from_string(cfg_.communicator.transport));
    cm.set("activation_compression", JsonValue::from_bool(cfg_.communicator.activation_compression));
    cm.set("activation_dtype", JsonValue::from_string(cfg_.communicator.activation_dtype));
    cm.set("final_hidden_dtype", JsonValue::from_string(cfg_.communicator.final_hidden_dtype));
    cm.set("connect_timeout_ms", JsonValue::from_int(cfg_.communicator.connect_timeout_ms));
    cm.set("io_timeout_ms", JsonValue::from_int(cfg_.communicator.io_timeout_ms));
    cm.set("tcp_nodelay", JsonValue::from_bool(cfg_.communicator.tcp_nodelay));
    cm.set("max_message_mb", JsonValue::from_int(cfg_.communicator.max_message_mb));
    cm.set("libp2p", std::move(lp));

    JsonValue fd = JsonValue::object();
    fd.set("mode", JsonValue::from_string(cfg_.fault_detection.mode));
    fd.set("ack_timeout_ms", JsonValue::from_int(cfg_.fault_detection.ack_timeout_ms));
    fd.set("coordinator_timeout_ms", JsonValue::from_int(cfg_.fault_detection.coordinator_timeout_ms));
    fd.set("inference_heartbeat_ms", JsonValue::from_int(cfg_.fault_detection.inference_heartbeat_ms));
    fd.set("poll_interval_ms", JsonValue::from_int(cfg_.fault_detection.poll_interval_ms));
    fd.set("peer_ping_enabled", JsonValue::from_bool(cfg_.fault_detection.peer_ping_enabled));
    fd.set("peer_ping_interval_ms", JsonValue::from_int(cfg_.fault_detection.peer_ping_interval_ms));
    fd.set("peer_ping_timeout_ms", JsonValue::from_int(cfg_.fault_detection.peer_ping_timeout_ms));
    fd.set("active_coordinator_keepalive_sec", JsonValue::from_int(cfg_.fault_detection.active_coordinator_keepalive_sec));

    JsonValue pc = JsonValue::object();
    pc.set("enabled", JsonValue::from_bool(cfg_.passive_checkpoint.enabled));
    pc.set("checkpoint_tokens", JsonValue::from_int(cfg_.passive_checkpoint.checkpoint_tokens));
    pc.set("rs_k", JsonValue::from_int(cfg_.passive_checkpoint.rs_k));
    pc.set("rs_m", JsonValue::from_int(cfg_.passive_checkpoint.rs_m));
    pc.set("http_timeout_ms", JsonValue::from_int(cfg_.passive_checkpoint.http_timeout_ms));
    pc.set("recovery_wait_ms", JsonValue::from_int(cfg_.passive_checkpoint.recovery_wait_ms));

    JsonValue sc = JsonValue::object();
    sc.set("kv_precision", JsonValue::from_string(cfg_.node.kv_precision));
    sc.set("communicator", std::move(cm));
    sc.set("fault_detection", std::move(fd));
    sc.set("passive_checkpoint", std::move(pc));
    return sc;
}

void DistributedExecutor::handle_prepare_transport(const JsonValue & msg) {
    stop_worker_data_thread();
    std::lock_guard<std::mutex> lk(engine_mu_);

    std::string req_id = jstr(msg, "request_id");
    JsonValue resp = JsonValue::object();
    resp.set("type", JsonValue::from_string("PREPARE_TRANSPORT_ACK"));
    resp.set("request_id", JsonValue::from_string(req_id));

    if (comm_) {
        comm_->close_all();
        comm_.reset();
    }

    // Start from local machine bind settings, then apply Master's session communicator, fault-detection & checkpoint config
    session_comm_cfg_ = cfg_.communicator;
    session_comm_cfg_.activation_compression = false; // old heads do not advertise codec policy
    session_fd_cfg_   = cfg_.fault_detection;
    session_pc_cfg_   = cfg_.passive_checkpoint;
    if (const JsonValue * sc = msg.find("session_config")) {
        if (const JsonValue * pc = sc->find("passive_checkpoint")) {
            session_pc_cfg_.enabled           = jbool(*pc, "enabled", session_pc_cfg_.enabled);
            session_pc_cfg_.checkpoint_tokens = jint(*pc, "checkpoint_tokens", session_pc_cfg_.checkpoint_tokens);
            session_pc_cfg_.rs_k              = jint(*pc, "rs_k", session_pc_cfg_.rs_k);
            session_pc_cfg_.rs_m              = jint(*pc, "rs_m", session_pc_cfg_.rs_m);
            session_pc_cfg_.http_timeout_ms   = jint(*pc, "http_timeout_ms", session_pc_cfg_.http_timeout_ms);
            session_pc_cfg_.recovery_wait_ms  = jint(*pc, "recovery_wait_ms", session_pc_cfg_.recovery_wait_ms);
        }
        if (const JsonValue * fd = sc->find("fault_detection")) {
            session_fd_cfg_.mode                             = jstr(*fd, "mode", session_fd_cfg_.mode);
            session_fd_cfg_.ack_timeout_ms                   = jint(*fd, "ack_timeout_ms", session_fd_cfg_.ack_timeout_ms);
            session_fd_cfg_.coordinator_timeout_ms           = jint(*fd, "coordinator_timeout_ms", session_fd_cfg_.coordinator_timeout_ms);
            session_fd_cfg_.inference_heartbeat_ms           = jint(*fd, "inference_heartbeat_ms", session_fd_cfg_.inference_heartbeat_ms);
            session_fd_cfg_.poll_interval_ms                 = jint(*fd, "poll_interval_ms", session_fd_cfg_.poll_interval_ms);
            session_fd_cfg_.peer_ping_enabled                = jbool(*fd, "peer_ping_enabled", session_fd_cfg_.peer_ping_enabled);
            session_fd_cfg_.peer_ping_interval_ms            = jint(*fd, "peer_ping_interval_ms", session_fd_cfg_.peer_ping_interval_ms);
            session_fd_cfg_.peer_ping_timeout_ms             = jint(*fd, "peer_ping_timeout_ms", session_fd_cfg_.peer_ping_timeout_ms);
            session_fd_cfg_.active_coordinator_keepalive_sec = jint(*fd, "active_coordinator_keepalive_sec", session_fd_cfg_.active_coordinator_keepalive_sec);
        }
        if (const JsonValue * cm = sc->find("communicator")) {
            session_comm_cfg_.transport          = jstr(*cm, "transport", session_comm_cfg_.transport);
            session_comm_cfg_.activation_compression = cfg_.communicator.activation_compression &&
                jbool(*cm, "activation_compression", false) && activation_codec_available();
            session_comm_cfg_.activation_dtype   = jstr(*cm, "activation_dtype", session_comm_cfg_.activation_dtype);
            session_comm_cfg_.final_hidden_dtype = jstr(*cm, "final_hidden_dtype", session_comm_cfg_.final_hidden_dtype);
            session_comm_cfg_.connect_timeout_ms = jint(*cm, "connect_timeout_ms", session_comm_cfg_.connect_timeout_ms);
            session_comm_cfg_.io_timeout_ms      = jint(*cm, "io_timeout_ms", session_comm_cfg_.io_timeout_ms);
            session_comm_cfg_.tcp_nodelay        = jbool(*cm, "tcp_nodelay", session_comm_cfg_.tcp_nodelay);
            session_comm_cfg_.max_message_mb     = jint(*cm, "max_message_mb", session_comm_cfg_.max_message_mb);

            if (const JsonValue * lp = cm->find("libp2p")) {
                if (const JsonValue * ra = lp->find("relay_addrs")) {
                    if (ra->is_array()) {
                        session_comm_cfg_.libp2p.relay_addrs.clear();
                        for (const auto & item : ra->as_array()) {
                            if (item.is_string() && !item.as_string().empty()) {
                                session_comm_cfg_.libp2p.relay_addrs.push_back(item.as_string());
                            }
                        }
                    }
                }
                session_comm_cfg_.libp2p.enable_hole_punching =
                    jbool(*lp, "enable_hole_punching", session_comm_cfg_.libp2p.enable_hole_punching);
                session_comm_cfg_.libp2p.allow_loopback =
                    jbool(*lp, "allow_loopback", session_comm_cfg_.libp2p.allow_loopback);
                session_comm_cfg_.libp2p.enable_ipv4 =
                    jbool(*lp, "enable_ipv4", session_comm_cfg_.libp2p.enable_ipv4);
                session_comm_cfg_.libp2p.enable_ipv6 =
                    jbool(*lp, "enable_ipv6", session_comm_cfg_.libp2p.enable_ipv6);
                session_comm_cfg_.libp2p.force_relay =
                    jbool(*lp, "force_relay", session_comm_cfg_.libp2p.force_relay);
                session_comm_cfg_.libp2p.strict_direct_udp =
                    jbool(*lp, "strict_direct_udp", session_comm_cfg_.libp2p.strict_direct_udp);
                session_comm_cfg_.libp2p.force_dcutr =
                    jbool(*lp, "force_dcutr", session_comm_cfg_.libp2p.force_dcutr);
            }
        }
    }

    std::string comm_err;
    comm_ = create_communicator(session_comm_cfg_, comm_err);
    if (!comm_) {
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string(comm_err));
        ws_.send_text(resp.dump());
        return;
    }
#ifdef OPENGP_ENABLE_DIAGNOSTICS
    if (cfg_.eval.trace_wire && !cfg_.eval.trace_dir.empty()) {
        if (wire_tap_.init(cfg_.eval.trace_dir + "/wire", self_node_id_)) {
            comm_->set_wire_tap(&wire_tap_);
        }
    }
#endif
    if (!comm_->pre_register_init(session_comm_cfg_)) {
        comm_.reset();
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("Communicator pre_register_init failed"));
        ws_.send_text(resp.dump());
        return;
    }
    if (!comm_->init(session_comm_cfg_, self_node_id_)) {
        comm_->close_all();
        comm_.reset();
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("Communicator init failed"));
        ws_.send_text(resp.dump());
        return;
    }

    std::string ep = comm_->advertised_endpoint();
    if (ep.empty()) {
        ep = session_comm_cfg_.advertise_host + ":" + std::to_string(session_comm_cfg_.listen_port);
    }

    fault_detector_.configure(session_fd_cfg_);
    session_faulted_.store(false);

    std::cout << "[Executor] Session transport ready: transport=" << session_comm_cfg_.transport
              << ", endpoint=" << ep << ", wire=" << session_comm_cfg_.activation_dtype
              << ", fault_detection=" << fault_detector_.strategy_name()
              << " (ack_timeout=" << session_fd_cfg_.ack_timeout_ms
              << "ms, coord_timeout=" << session_fd_cfg_.coordinator_timeout_ms << "ms)\n";

    resp.set("ok", JsonValue::from_bool(true));
    resp.set("endpoint", JsonValue::from_string(ep));
    char hostname[256] = {};
    std::string host = cfg_.node.activation_host_id;
    if (host.empty() && gethostname(hostname, sizeof(hostname) - 1) == 0) host = hostname;
    if (session_comm_cfg_.activation_compression && !host.empty()) {
        // A session-scoped equality tag lets the coordinator skip co-located processes.
        const auto tag = hash_session_id(jstr(msg, "session_id") + "/" + host);
        resp.set("activation_host", JsonValue::from_string(std::to_string(tag)));
        resp.set("activation_codec", JsonValue::from_string(kActivationCodec));
    }
    ws_.send_text(resp.dump());
}

void DistributedExecutor::configure_activation_links(const JsonValue & msg) {
    std::string sender, receiver;
    if (session_comm_cfg_.activation_compression && activation_codec_available()) {
        sender = jstr(msg, "compressed_sender");
        receiver = jstr(msg, "compressed_receiver");
    }
    comm_->set_compression_peers(sender, receiver);
    if (!receiver.empty()) {
        std::cout << "[Executor] Remote prefill to " << receiver << " uses " << kActivationCodec << "\n";
    }
}

void DistributedExecutor::handle_assign_stage(const JsonValue & msg) {
    stop_worker_data_thread();
    std::lock_guard<std::mutex> lk(engine_mu_);

    std::string req_id   = jstr(msg, "request_id");
    std::string model_id = jstr(msg, "model_id");

    JsonValue resp = JsonValue::object();
    resp.set("type", JsonValue::from_string("STAGE_READY"));
    resp.set("request_id", JsonValue::from_string(req_id));

    if (!comm_) {
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("Communicator not prepared for session"));
        ws_.send_text(resp.dump());
        return;
    }

    auto it = models_map_.find(model_id);
    if (it == models_map_.end()) {
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("Model not found locally: " + model_id));
        ws_.send_text(resp.dump());
        return;
    }

    StageAssignment st;
    st.session_id       = jstr(msg, "session_id");
    st.model_id         = model_id;
    st.model_path       = it->second;
    st.layer_start      = jint(msg, "layer_start", 0);
    st.layer_end        = jint(msg, "layer_end", -1);
    st.apply_final_norm = jbool(msg, "apply_final_norm", false);
    st.is_head          = jbool(msg, "is_head", false);
    st.is_tail          = jbool(msg, "is_tail", false);
    st.lm_head_on_tail  = jbool(msg, "lm_head_on_tail", false) && !(st.is_head && st.is_tail);
    st.ctx_size         = static_cast<size_t>(jint(msg, "ctx_size", 512));
    st.kv_precision     = jstr(msg, "kv_precision", cfg_.node.kv_precision);
    st.prev_node_id     = jstr(msg, "prev_node_id");
    st.next_node_id     = jstr(msg, "next_node_id");
    st.head_node_id     = jstr(msg, "head_node_id");

    // Update P2P directory from Coordinator
    std::unordered_map<std::string, std::string> peer_dir;
    if (const JsonValue * pd = msg.find("peer_directory")) {
        if (pd->is_object()) {
            for (const auto & kv : pd->as_object()) {
                if (kv.second.is_string()) {
                    peer_dir[kv.first] = kv.second.as_string();
                }
            }
        }
    }
    comm_->update_peer_directory(peer_dir);
    configure_activation_links(msg);

    // Prepare P2P links during the ASSIGN_STAGE -> STAGE_READY window
    if (!comm_->prepare_links(st.prev_node_id, st.next_node_id, st.is_tail ? st.head_node_id : "")) {
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("Communicator prepare_links() failed"));
        ws_.send_text(resp.dump());
        return;
    }

    std::cout << "\n[Executor] Assigned session=" << st.session_id
              << " model=" << st.model_id
              << " layers=[" << st.layer_start << ".." << st.layer_end << ")"
              << " head=" << (st.is_head ? "true" : "false")
              << " tail=" << (st.is_tail ? "true" : "false")
              << " lm_head=" << (st.lm_head_on_tail ? "tail" : "head")
              << " prev=" << st.prev_node_id
              << " next=" << st.next_node_id << "\n";

    // Release any previous RespondingEngine before ReasoningEngine::initialize() frees a borrowed GPU backend
    responding_.cleanup();
    tail_recent_tokens_.clear();

    reasoner::ReasoningOptions r_opts;
    r_opts.device                   = parse_device_pref(cfg_.node.device);
    r_opts.gpu_device_id            = cfg_.node.gpu_id;
    r_opts.n_threads                = cfg_.node.threads;
    r_opts.kv_precision             = parse_kv_prec(st.kv_precision);
    r_opts.ctx_size                 = st.ctx_size;
    r_opts.vram_utilization         = cfg_.node.vram_contribution_pct;
    r_opts.layers.start             = st.layer_start;
    r_opts.layers.end               = st.layer_end;
    r_opts.layers.apply_final_norm  = st.apply_final_norm ? 1 : 0;

    if (!reasoning_.initialize(st.model_path, r_opts)) { // this is where layer assignment get initialized
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("ReasoningEngine::initialize failed"));
        ws_.send_text(resp.dump());
        return;
    }

    auto make_responding_opts = [&]() {
        responder::RespondingOptions p3_opts;
        p3_opts.lm_head_device = parse_lm_head_dev(cfg_.node.lm_head_device);
        if (r_opts.device == reasoner::DevicePreference::CPU &&
            p3_opts.lm_head_device == responder::LmHeadDevice::AUTO) {
            p3_opts.lm_head_device = responder::LmHeadDevice::CPU;
        }
        p3_opts.gpu_device_id      = cfg_.node.gpu_id;
        p3_opts.n_threads          = cfg_.node.threads;
        p3_opts.shared_gpu_backend = reasoning_.get_gpu_backend();
        p3_opts.shared_gpu_label   = reasoning_.get_backend_name();
        p3_opts.shared_is_igpu     = reasoning_.is_igpu_active();
        if (const JsonValue * sm = msg.find("sampler"); sm && sm->is_object()) {
            p3_opts.sampler = parse_sampler_config_json(*sm, p3_opts.sampler);
        }
        return p3_opts;
    };

    if (st.is_head) {
        if (!perception_.initialize(st.model_path)) {
            resp.set("ok", JsonValue::from_bool(false));
            resp.set("error", JsonValue::from_string("PerceptionPipeline::initialize failed"));
            ws_.send_text(resp.dump());
            return;
        }
        if (st.lm_head_on_tail && !st.is_tail) {
            if (!responding_.initialize_detokenizer_only(perception_)) {
                resp.set("ok", JsonValue::from_bool(false));
                resp.set("error", JsonValue::from_string("RespondingEngine::initialize_detokenizer_only failed"));
                ws_.send_text(resp.dump());
                return;
            }
        } else {
            responder::RespondingOptions p3_opts = make_responding_opts();
            if (!responding_.initialize(st.model_path, perception_, p3_opts)) {
                resp.set("ok", JsonValue::from_bool(false));
                resp.set("error", JsonValue::from_string("RespondingEngine::initialize failed"));
                ws_.send_text(resp.dump());
                return;
            }
        }
    } else if (st.is_tail && st.lm_head_on_tail) {
        responder::RespondingOptions p3_opts = make_responding_opts();
        if (!responding_.initialize_lm_head_only(st.model_path, p3_opts)) {
            resp.set("ok", JsonValue::from_bool(false));
            resp.set("error", JsonValue::from_string("RespondingEngine::initialize_lm_head_only failed"));
            ws_.send_text(resp.dump());
            return;
        }
    }

    stage_        = st;
    stage_loaded_ = true;

    resp.set("ok", JsonValue::from_bool(true));
    resp.set("session_id", JsonValue::from_string(st.session_id));
    resp.set("actual_ctx_size", JsonValue::from_int(static_cast<int64_t>(reasoning_.get_ctx_size())));
    resp.set("n_resident", JsonValue::from_int(reasoning_.get_weight_store().get_n_resident_layers()));
    resp.set("n_streamed", JsonValue::from_int(reasoning_.get_weight_store().get_n_streamed_layers()));
    resp.set("backend", JsonValue::from_string(reasoning_.get_backend_name()));
    ws_.send_text(resp.dump());

    session_faulted_.store(false);
    awaiting_tail_replay_.store(false);
    fault_detector_.reset_session(st.session_id);
    if (!st.is_tail && session_pc_cfg_.enabled) {
        const size_t max_bytes = static_cast<size_t>(session_comm_cfg_.max_message_mb) * 1024ULL * 1024ULL;
        checkpoint_buf_.start_session(st.session_id, st.layer_end - 1, session_pc_cfg_, max_bytes);
        std::cout << "[Checkpoint] Async boundary export enabled: group=" << checkpoint_buf_.group_key()
                  << " daemon=" << session_pc_cfg_.daemon_url
                  << " every=" << session_pc_cfg_.checkpoint_tokens << " toks\n";
    } else {
        checkpoint_buf_.stop_session();
    }
    if (!st.is_head) {
        start_worker_data_thread();
    }
}

void DistributedExecutor::handle_reset_session(const JsonValue & msg) {
    const std::string req_id     = jstr(msg, "request_id");
    const std::string session_id = jstr(msg, "session_id");
    {
        std::lock_guard<std::mutex> lk(engine_mu_);
        if (stage_loaded_ && stage_.session_id == session_id) {
            if (!stage_.is_head && comm_) {
                const CommTrafficStats ns = comm_->get_traffic_stats();
                if (ns.tx_packets > 0 || ns.rx_packets > 0) {
                    std::cout << "[Worker Stats] Network : TX=" << format_bytes(ns.tx_bytes)
                              << " (" << ns.tx_packets << " pkts) | RX=" << format_bytes(ns.rx_bytes)
                              << " (" << ns.rx_packets << " pkts) | Combined="
                              << format_bytes(ns.tx_bytes + ns.rx_bytes) << "\n";
                }
                comm_->reset_traffic_stats();
            }
            reasoning_.reset_kv_cache();
            tail_recent_tokens_.clear();
            if (stage_.is_head) responding_.reset();
            if (const JsonValue * sm = msg.find("sampler"); sm && sm->is_object()) {
                responding_.set_sampler_config(parse_sampler_config_json(*sm, responding_.get_sampler_config()));
            }
            session_faulted_.store(false);
            awaiting_tail_replay_.store(false);
            fault_detector_.reset_session(stage_.session_id);
            if (!stage_.is_tail && session_pc_cfg_.enabled) {
                const size_t max_bytes = static_cast<size_t>(session_comm_cfg_.max_message_mb) * 1024ULL * 1024ULL;
                checkpoint_buf_.start_session(stage_.session_id, stage_.layer_end - 1, session_pc_cfg_, max_bytes);
            }
        }
    }
    JsonValue resp = JsonValue::object();
    resp.set("type", JsonValue::from_string("RESET_SESSION_ACK"));
    resp.set("request_id", JsonValue::from_string(req_id));
    resp.set("ok", JsonValue::from_bool(true));
    ws_.send_text(resp.dump());
}

void DistributedExecutor::handle_unload_stage(const JsonValue & msg) {
    const std::string req_id = jstr(msg, "request_id");
    stop_worker_data_thread();
    {
        std::lock_guard<std::mutex> lk(engine_mu_);
        if (!stage_.is_head && comm_) {
            const CommTrafficStats ns = comm_->get_traffic_stats();
            if (ns.tx_packets > 0 || ns.rx_packets > 0) {
                std::cout << "[Worker Stats] Network : TX=" << format_bytes(ns.tx_bytes)
                          << " (" << ns.tx_packets << " pkts) | RX=" << format_bytes(ns.rx_bytes)
                          << " (" << ns.rx_packets << " pkts) | Combined="
                          << format_bytes(ns.tx_bytes + ns.rx_bytes) << "\n";
            }
            comm_->reset_traffic_stats();
        }
        responding_.cleanup();
        stage_loaded_ = false;
        session_faulted_.store(false);
        awaiting_tail_replay_.store(false);
        fault_detector_.reset_session("");
        checkpoint_buf_.stop_session();
        if (comm_) {
            comm_->stop_all_peer_monitors();
            uint64_t psent = 0, pskip = 0;
            comm_->get_peer_monitor_stats(psent, pskip);
            if (comm_->supports_peer_monitor() && (psent > 0 || pskip > 0)) {
                std::cout << "[PeerMonitor] Activity-gated pings: sent=" << psent
                          << ", skipped_by_traffic=" << pskip << "\n" << std::flush;
            }
            comm_->reset_links();
            comm_->close_all();
            comm_.reset();
        }
    }
    JsonValue resp = JsonValue::object();
    resp.set("type", JsonValue::from_string("UNLOAD_STAGE_ACK"));
    resp.set("request_id", JsonValue::from_string(req_id));
    resp.set("ok", JsonValue::from_bool(true));
    ws_.send_text(resp.dump());
}

bool DistributedExecutor::handle_control_message(const JsonValue & msg,
                                                 bool &            out_pipeline_ready,
                                                 size_t &          out_effective_ctx,
                                                 std::string &     out_error) {
    std::string mtype = jstr(msg, "type");
    if (mtype == "INSPECT_MODEL") {
        handle_inspect_model(msg);
    } else if (mtype == "PREPARE_TRANSPORT") {
        handle_prepare_transport(msg);
    } else if (mtype == "ASSIGN_STAGE") {
        handle_assign_stage(msg);
    } else if (mtype == "RESET_SESSION") {
        handle_reset_session(msg);
    } else if (mtype == "UNLOAD_STAGE") {
        handle_unload_stage(msg);
    } else if (mtype == "NODE_FAULT") {
        fault_detector_.ingest_coordinator_event(msg);
        const std::string failed_nid = jstr(msg, "failed_node_id");
        const std::string sid        = jstr(msg, "session_id");
        const std::string reason     = jstr(msg, "reason", "unknown");
        const int         ls         = jint(msg, "failed_layer_start", -1);
        const int         le         = jint(msg, "failed_layer_end", -1);
        const int         step_id    = jint(msg, "step_id", 0);
        const std::string reporter   = jstr(msg, "reporter_node_id", "coordinator");
        std::fprintf(stderr,
                     "[!] [FaultDetection] NODE_FAULT session=%s failed_node=%s layers=[%d..%d) step=%d reason=%s reporter=%s — pausing flow & waiting\n",
                     sid.c_str(), failed_nid.c_str(), ls, le, step_id, reason.c_str(), reporter.c_str());
        if (!stage_.is_head) {
            fault_detector_.reset_session(stage_.session_id);
        }
        if (comm_) {
            comm_->stop_all_peer_monitors();
        }
        session_faulted_.store(true);
    } else if (mtype == "PING_CHECK") {
        JsonValue resp = JsonValue::object();
        resp.set("type", JsonValue::from_string("PING_CHECK_OK"));
        resp.set("request_id", JsonValue::from_string(jstr(msg, "request_id")));
        resp.set("ok", JsonValue::from_bool(true));
        send_ws_json(resp);
    } else if (mtype == "RECONNECT_PEER") {
        const std::string target = jstr(msg, "peer_node_id");
        bool ok = false;
        if (comm_ && !target.empty()) {
            ok = comm_->reconnect_peer(target);
            // Coordinator only sends RECONNECT_PEER when the peer is alive via WS and failover is
            // being avoided. Clear session_faulted_ (unless awaiting stage-replacement tail replay)
            // so transient relay/P2P glitches recover instead of wedging subsequent steps.
            if (ok && !awaiting_tail_replay_.load() && session_faulted_.load()) {
                fault_detector_.reset_session(stage_.session_id);
                session_faulted_.store(false);
            }
            if (ok && session_fd_cfg_.peer_ping_enabled && comm_->supports_peer_monitor() &&
                !session_faulted_.load()) {
                comm_->start_peer_monitor(target, session_fd_cfg_.peer_ping_interval_ms,
                                          session_fd_cfg_.peer_ping_timeout_ms);
            }
        }
        std::cout << "[PeerMonitor] RECONNECT_PEER target='" << target << "' ok="
                  << (ok ? "true" : "false") << "\n" << std::flush;
        JsonValue resp = JsonValue::object();
        resp.set("type", JsonValue::from_string("RECONNECT_PEER_ACK"));
        resp.set("request_id", JsonValue::from_string(jstr(msg, "request_id")));
        resp.set("ok", JsonValue::from_bool(ok));
        send_ws_json(resp);
    } else if (mtype == "RECOVER_STAGE") {
        handle_recover_stage(msg);
    } else if (mtype == "UPDATE_NEIGHBORS") {
        handle_update_neighbors(msg);
    } else if (mtype == "SEND_TAIL_ACTIVATIONS") {
        handle_send_tail_activations(msg);
    } else if (mtype == "RESUME_SESSION") {
        handle_resume_session(msg);
    } else if (mtype == "PIPELINE_READY") {
        out_effective_ctx  = static_cast<size_t>(jint(msg, "effective_ctx_size", 512));
        pipeline_planner_  = jstr(msg, "planner", "");
        pipeline_stages_.clear();
        if (const JsonValue * st_arr = msg.find("stages"); st_arr && st_arr->is_array()) {
            for (const JsonValue & s : st_arr->as_array()) {
                if (!s.is_object()) continue;
                server::StageManifestEntry entry;
                entry.node_id         = jstr(s, "node_id");
                entry.layer_start     = jint(s, "layer_start");
                entry.layer_end       = jint(s, "layer_end");
                entry.is_tail         = jbool(s, "is_tail");
                entry.lm_head_on_tail = jbool(s, "lm_head_on_tail");
                entry.backend         = jstr(s, "backend");
                entry.n_resident      = jint(s, "n_resident");
                entry.n_streamed      = jint(s, "n_streamed");
                entry.actual_ctx_size = jint(s, "actual_ctx_size", static_cast<int>(out_effective_ctx));
                pipeline_stages_.push_back(std::move(entry));
            }
        }
        out_pipeline_ready = true;
    } else if (mtype == "PIPELINE_ERROR") {
        out_error = jstr(msg, "error", "Unknown coordinator pipeline error");
        return false;
    }
    return true;
}

void DistributedExecutor::handle_recover_stage(const JsonValue & msg) {
    stop_worker_data_thread();
    const std::string req_id    = jstr(msg, "request_id");
    const std::string group_key = jstr(msg, "group_key");

    JsonValue resp = JsonValue::object();
    resp.set("type", JsonValue::from_string("STAGE_RECOVERED"));
    resp.set("request_id", JsonValue::from_string(req_id));

    std::lock_guard<std::mutex> lk(engine_mu_);

    StageAssignment st;
    st.session_id       = jstr(msg, "session_id");
    st.model_id         = jstr(msg, "model_id");
    st.layer_start      = jint(msg, "layer_start", 0);
    st.layer_end        = jint(msg, "layer_end", 0);
    st.apply_final_norm = jbool(msg, "apply_final_norm", false);
    st.is_head          = false;
    st.is_tail          = jbool(msg, "is_tail", false);
    st.lm_head_on_tail  = jbool(msg, "lm_head_on_tail", false);
    st.ctx_size         = static_cast<size_t>(jint(msg, "ctx_size", 512));
    st.kv_precision     = jstr(msg, "kv_precision", "f16");
    st.prev_node_id     = jstr(msg, "prev_node_id");
    st.next_node_id     = jstr(msg, "next_node_id");
    st.head_node_id     = jstr(msg, "head_node_id");

    auto mit = models_map_.find(st.model_id);
    if (mit == models_map_.end() || !comm_) {
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("Model or communicator missing on replacement node"));
        send_ws_json(resp);
        return;
    }
    st.model_path = mit->second;

    std::unordered_map<std::string, std::string> peer_dir;
    if (const JsonValue * pd = msg.find("peer_directory"); pd && pd->is_object()) {
        for (const auto & kv : pd->as_object()) {
            if (kv.second.is_string()) peer_dir[kv.first] = kv.second.as_string();
        }
    }
    comm_->update_peer_directory(peer_dir);
    configure_activation_links(msg);
    if (!comm_->prepare_links(st.prev_node_id, st.next_node_id, st.is_tail ? st.head_node_id : "")) {
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("Replacement prepare_links failed"));
        send_ws_json(resp);
        return;
    }

    reasoner::ReasoningOptions ropts;
    ropts.device                  = parse_device_pref(cfg_.node.device);
    ropts.gpu_device_id           = cfg_.node.gpu_id;
    ropts.n_threads               = cfg_.node.threads;
    ropts.vram_utilization        = cfg_.node.vram_contribution_pct;
    ropts.kv_precision            = parse_kv_prec(st.kv_precision);
    ropts.ctx_size                = st.ctx_size;
    ropts.layers.start            = st.layer_start;
    ropts.layers.end              = st.layer_end;
    ropts.layers.apply_final_norm = st.apply_final_norm ? 1 : 0;

    std::cout << "[Recovery] Starting RECOVER_STAGE session=" << st.session_id
              << " layers=[" << st.layer_start << ".." << st.layer_end << ")"
              << " lm_head=" << (st.lm_head_on_tail ? "tail" : "head")
              << " group=" << group_key << "\n" << std::flush;

    responding_.cleanup();
    tail_recent_tokens_.clear();

    const auto t_init_start = std::chrono::steady_clock::now();
    if (!reasoning_.initialize(st.model_path, ropts)) {
        resp.set("ok", JsonValue::from_bool(false));
        resp.set("error", JsonValue::from_string("Replacement ReasoningEngine::initialize failed"));
        send_ws_json(resp);
        return;
    }
    if (st.is_tail && st.lm_head_on_tail) {
        responder::RespondingOptions p3_opts;
        p3_opts.lm_head_device = parse_lm_head_dev(cfg_.node.lm_head_device);
        if (ropts.device == reasoner::DevicePreference::CPU &&
            p3_opts.lm_head_device == responder::LmHeadDevice::AUTO) {
            p3_opts.lm_head_device = responder::LmHeadDevice::CPU;
        }
        p3_opts.gpu_device_id      = cfg_.node.gpu_id;
        p3_opts.n_threads          = cfg_.node.threads;
        p3_opts.shared_gpu_backend = reasoning_.get_gpu_backend();
        p3_opts.shared_gpu_label   = reasoning_.get_backend_name();
        p3_opts.shared_is_igpu     = reasoning_.is_igpu_active();
        if (const JsonValue * sm = msg.find("sampler"); sm && sm->is_object()) {
            p3_opts.sampler = parse_sampler_config_json(*sm, p3_opts.sampler);
        }
        if (!responding_.initialize_lm_head_only(st.model_path, p3_opts)) {
            resp.set("ok", JsonValue::from_bool(false));
            resp.set("error", JsonValue::from_string("Replacement RespondingEngine::initialize_lm_head_only failed"));
            send_ws_json(resp);
            return;
        }
    }
    const auto init_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_init_start).count();
    std::cout << "[Recovery] Model slice loaded in " << init_ms << " ms\n" << std::flush;
    send_heartbeat("ASSIGNED", st.session_id);

    // Pull all major checkpoints for <session_id>_<failed_layer_start - 1> from passive RS+Kademlia cluster
    const size_t max_bytes = static_cast<size_t>(session_comm_cfg_.max_message_mb) * 1024ULL * 1024ULL;
    HttpPassiveStorageClient client(session_pc_cfg_.daemon_url);
    std::vector<RestoredCheckpointBlob> blobs;
    const auto t_pull_start = std::chrono::steady_clock::now();
    if (!group_key.empty() && client.restore_group(group_key, blobs, session_pc_cfg_.http_timeout_ms)) {
        const auto pull_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_pull_start).count();
        std::cout << "[Recovery] Pulled " << blobs.size() << " checkpoint blob(s) in " << pull_ms
                  << " ms — replaying batched KV cache...\n" << std::flush;
        send_heartbeat("ASSIGNED", st.session_id);

        const auto t_replay_start = std::chrono::steady_clock::now();
        size_t replayed_tokens = 0;

        // Concatenate all restored checkpoint blobs into one full ActivationPacket
        // to eliminate repeated ggml_gallocr reallocations and stream weights once per pass.
        reasoner::ActivationPacket full_in;
        full_in.next_layer         = st.layer_start;
        full_in.final_norm_applied = false;
        bool has_data = false;
        for (const auto & b : blobs) {
            std::vector<WireActivationMsg> msgs;
            if (!unpack_activation_batch(b.payload, max_bytes, msgs)) continue;
            for (const auto & am : msgs) {
                reasoner::ActivationPacket pin;
                if (!decode_activation_packet(am, pin)) continue;
                if (!has_data) {
                    full_in.d_model = pin.d_model;
                    has_data        = true;
                } else if (pin.d_model != full_in.d_model) {
                    continue;
                }
                full_in.hidden_states.insert(full_in.hidden_states.end(),
                                             pin.hidden_states.begin(), pin.hidden_states.end());
                full_in.pos_ids.insert(full_in.pos_ids.end(),
                                       pin.pos_ids.begin(), pin.pos_ids.end());
                full_in.n_tokens += pin.n_tokens;
            }
        }

        if (has_data && full_in.n_tokens > 0) {
            // Keep Coordinator WS alive independently of the compute call via a lightweight heartbeat thread.
            std::atomic<bool> hb_stop{false};
            std::thread hb_thread([&]() {
                int ticks = 0;
                while (!hb_stop.load()) {
                    ::poll(nullptr, 0, 200);
                    if (++ticks >= 10 && !hb_stop.load()) { // ~2s interval
                        send_heartbeat("ASSIGNED", st.session_id);
                        ticks = 0;
                    }
                }
            });

            // Single-shot replay up to 512 tokens per forward pass to bound peak scratch RAM on CPU nodes.
            constexpr size_t kMaxBatchTokens = 512;
            if (full_in.n_tokens <= kMaxBatchTokens) {
                reasoner::ActivationPacket full_out;
                if (reasoning_.forward_packet(full_in, full_out)) {
                    replayed_tokens = full_in.n_tokens;
                } else {
                    std::fprintf(stderr, "[-] [Recovery] Failed single-shot batched replay (%zu toks)\n",
                                 full_in.n_tokens);
                }
            } else {
                for (size_t off = 0; off < full_in.n_tokens; off += kMaxBatchTokens) {
                    const size_t cnt = std::min(kMaxBatchTokens, full_in.n_tokens - off);
                    reasoner::ActivationPacket chunk_in;
                    chunk_in.d_model            = full_in.d_model;
                    chunk_in.next_layer         = st.layer_start;
                    chunk_in.final_norm_applied = false;
                    chunk_in.n_tokens           = cnt;
                    const size_t h_off = off * full_in.d_model;
                    const size_t h_end = h_off + cnt * full_in.d_model;
                    chunk_in.hidden_states.assign(
                        full_in.hidden_states.begin() + static_cast<std::ptrdiff_t>(h_off),
                        full_in.hidden_states.begin() + static_cast<std::ptrdiff_t>(h_end));
                    chunk_in.pos_ids.assign(
                        full_in.pos_ids.begin() + static_cast<std::ptrdiff_t>(off),
                        full_in.pos_ids.begin() + static_cast<std::ptrdiff_t>(off + cnt));

                    reasoner::ActivationPacket chunk_out;
                    if (!reasoning_.forward_packet(chunk_in, chunk_out)) {
                        std::fprintf(stderr, "[-] [Recovery] Failed batched replay chunk off=%zu (%zu toks)\n",
                                     off, cnt);
                        break;
                    }
                    replayed_tokens += cnt;
                }
            }

            hb_stop.store(true);
            hb_thread.join();
        }
        const auto replay_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_replay_start).count();
        std::cout << "[Recovery] Hydrated " << blobs.size() << " checkpoint(s) ("
                  << replayed_tokens << " tok(s) in " << replay_ms << " ms, batched) from group=" << group_key
                  << " -> n_past=" << reasoning_.get_kv_cache().get_n_past() << "\n" << std::flush;
    } else {
        std::fprintf(stderr, "[!] [Recovery] No passive checkpoints restored for group=%s (n_past=0; relying on tail replay)\n",
                     group_key.c_str());
    }

    stage_        = st;
    stage_loaded_ = true;
    session_faulted_.store(true);       // Stay paused until RESUME_SESSION after tail replay
    awaiting_tail_replay_.store(true);  // Only this replacement node should drain ACT_TAIL_REPLAY while paused
    fault_detector_.reset_session(st.session_id);
    if (!st.is_tail && session_pc_cfg_.enabled) {
        checkpoint_buf_.start_session(st.session_id, st.layer_end - 1, session_pc_cfg_, max_bytes);
    }

    resp.set("ok", JsonValue::from_bool(true));
    resp.set("n_past", JsonValue::from_int(static_cast<int64_t>(reasoning_.get_kv_cache().get_n_past())));
    send_ws_json(resp);

    start_worker_data_thread();
}

void DistributedExecutor::handle_update_neighbors(const JsonValue & msg) {
    const std::string req_id = jstr(msg, "request_id");
    std::lock_guard<std::mutex> lk(engine_mu_);
    stage_.prev_node_id = jstr(msg, "prev_node_id", stage_.prev_node_id);
    stage_.next_node_id = jstr(msg, "next_node_id", stage_.next_node_id);
    stage_.head_node_id = jstr(msg, "head_node_id", stage_.head_node_id);
    if (comm_) {
        std::unordered_map<std::string, std::string> peer_dir;
        if (const JsonValue * pd = msg.find("peer_directory"); pd && pd->is_object()) {
            for (const auto & kv : pd->as_object()) {
                if (kv.second.is_string()) peer_dir[kv.first] = kv.second.as_string();
            }
        }
        comm_->update_peer_directory(peer_dir);
        configure_activation_links(msg);
        comm_->prepare_links(stage_.prev_node_id, stage_.next_node_id, stage_.is_tail ? stage_.head_node_id : "");
    }
    JsonValue resp = JsonValue::object();
    resp.set("type", JsonValue::from_string("UPDATE_NEIGHBORS_ACK"));
    resp.set("request_id", JsonValue::from_string(req_id));
    resp.set("ok", JsonValue::from_bool(true));
    send_ws_json(resp);
}

void DistributedExecutor::handle_send_tail_activations(const JsonValue & msg) {
    const std::string req_id   = jstr(msg, "request_id");
    const std::string target   = jstr(msg, "target_node_id");
    const size_t      from_pos = static_cast<size_t>(std::max(0, jint(msg, "from_pos", 0)));

    auto tail = checkpoint_buf_.get_tail_from(from_pos);
    size_t sent_tokens = 0;
    bool   acked       = false;
    if (comm_ && !target.empty() && !tail.empty()) {
        // Concatenate all unflushed tail activations into one batched ACT_TAIL_REPLAY packet
        reasoner::ActivationPacket batched_in;
        batched_in.final_norm_applied = false;
        bool has_data = false;
        uint64_t sid_hash = tail.front().session_id;
        uint32_t last_step = tail.back().step_id;
        WireDtype dtype = tail.front().dtype;
        for (const auto & am : tail) {
            reasoner::ActivationPacket pin;
            if (!decode_activation_packet(am, pin)) continue;
            if (!has_data) {
                batched_in.d_model    = pin.d_model;
                batched_in.next_layer = pin.next_layer;
                has_data              = true;
            } else if (pin.d_model != batched_in.d_model) {
                continue;
            }
            batched_in.hidden_states.insert(batched_in.hidden_states.end(),
                                            pin.hidden_states.begin(), pin.hidden_states.end());
            batched_in.pos_ids.insert(batched_in.pos_ids.end(),
                                      pin.pos_ids.begin(), pin.pos_ids.end());
            batched_in.n_tokens += pin.n_tokens;
        }
        if (has_data && batched_in.n_tokens > 0) {
            WireActivationMsg out = encode_activation_packet(batched_in, sid_hash, last_step, dtype);
            out.msg_type = WireMsgType::ACT_TAIL_REPLAY;
            if (comm_->send_packet(target, out)) {
                sent_tokens = batched_in.n_tokens;
                // Wait for replacement's post-replay ACT_ACK (up to 15s) before RESUME_SESSION
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
                WireActivationMsg ack_msg;
                while (std::chrono::steady_clock::now() < deadline && !stop_requested_.load()) {
                    if (comm_->recv_packet(target, ack_msg, 200)) {
                        if (ack_msg.msg_type == WireMsgType::ACT_ACK) {
                            acked = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    std::cout << "[Recovery] Sent batched tail (" << sent_tokens << " tok(s) from "
              << tail.size() << " buffered msg(s)) directly to '" << target
              << "' (from_pos=" << from_pos << ", acked=" << (acked ? "true" : "false") << ")\n" << std::flush;

    JsonValue resp = JsonValue::object();
    resp.set("type", JsonValue::from_string("SEND_TAIL_ACTIVATIONS_ACK"));
    resp.set("request_id", JsonValue::from_string(req_id));
    resp.set("ok", JsonValue::from_bool(true));
    resp.set("sent", JsonValue::from_int(static_cast<int64_t>(sent_tokens)));
    send_ws_json(resp);
}

void DistributedExecutor::handle_resume_session(const JsonValue & msg) {
    const std::string sid = jstr(msg, "session_id");
    if (!stage_.session_id.empty() && !sid.empty() && sid != stage_.session_id) return;

    fault_detector_.reset_session(stage_.session_id);
    awaiting_tail_replay_.store(false);
    session_faulted_.store(false);
    if (comm_ && session_fd_cfg_.peer_ping_enabled && comm_->supports_peer_monitor()) {
        const std::string mon_target = stage_.is_tail ? stage_.head_node_id : stage_.next_node_id;
        if (!mon_target.empty() && mon_target != self_node_id_) {
            comm_->start_peer_monitor(mon_target, session_fd_cfg_.peer_ping_interval_ms,
                                      session_fd_cfg_.peer_ping_timeout_ms);
        }
    }
    {
        std::lock_guard<std::mutex> lk(resume_mu_);
        resume_signaled_ = true;
    }
    resume_cv_.notify_all();
    std::cout << "[Recovery] RESUME_SESSION received — pipeline flow resumed!\n" << std::flush;
}

bool DistributedExecutor::wait_for_recovery_resume() {
    const int wait_ms = (session_pc_cfg_.recovery_wait_ms > 0) ? session_pc_cfg_.recovery_wait_ms : 60000;
    std::fprintf(stderr, "[Recovery] Head paused on fault — waiting up to %dms for Coordinator RESUME_SESSION...\n", wait_ms);
    std::unique_lock<std::mutex> lk(resume_mu_);
    resume_signaled_ = false;
    bool ok = resume_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&]() {
        return resume_signaled_ || stop_requested_.load();
    });
    return ok && resume_signaled_ && !stop_requested_.load();
}

void DistributedExecutor::start_worker_data_thread() {
    stop_worker_data_thread();
    data_stop_   = false;
    data_thread_ = std::thread(&DistributedExecutor::worker_data_loop, this);
}

void DistributedExecutor::stop_worker_data_thread() {
    data_stop_ = true;
    if (data_thread_.joinable()) {
        data_thread_.join();
    }
}

void DistributedExecutor::worker_data_loop() {
    const WireDtype inter_dtype = parse_wire_dtype(session_comm_cfg_.activation_dtype);
    const WireDtype final_dtype = parse_wire_dtype(session_comm_cfg_.final_hidden_dtype);

    const int poll_ms = (session_fd_cfg_.poll_interval_ms > 0) ? session_fd_cfg_.poll_interval_ms : 200;
    bool fault_wait_logged = false;

    std::cout << "[Worker] Ready for P2P activations from '" << stage_.prev_node_id
              << "' -> forwarding to '"
              << (stage_.is_tail ? stage_.head_node_id : stage_.next_node_id) << "'\n";

    if (comm_ && session_fd_cfg_.peer_ping_enabled && comm_->supports_peer_monitor() && !session_faulted_.load()) {
        const std::string mon_target = stage_.is_tail ? stage_.head_node_id : stage_.next_node_id;
        if (!mon_target.empty() && mon_target != self_node_id_) {
            comm_->start_peer_monitor(mon_target, session_fd_cfg_.peer_ping_interval_ms,
                                      session_fd_cfg_.peer_ping_timeout_ms);
        }
    }

    while (!data_stop_ && !stop_requested_) {
        if (comm_ && session_fd_cfg_.peer_ping_enabled && comm_->supports_peer_monitor() && !session_faulted_.load()) {
            std::string dead_peer, dead_reason;
            if (comm_->poll_peer_monitor_fault(dead_peer, dead_reason)) {
                FaultEvent pev;
                pev.session_id     = stage_.session_id;
                pev.failed_node_id = dead_peer;
                pev.reason         = dead_reason;
                report_peer_fault(pev);
                comm_->stop_all_peer_monitors();
                session_faulted_.store(true);
            }
        }
        FaultEvent fev;
        if (session_faulted_.load() || fault_detector_.poll_for_fault(fev)) {
            if (!session_faulted_.load()) {
                report_peer_fault(fev);
                session_faulted_.store(true);
            }
            if (!fault_wait_logged) {
                std::fprintf(stderr, "[Worker] Flow paused after fault detection — waiting for Coordinator instructions\n");
                fault_wait_logged = true;
            }
            // Only the replacement node waiting for ACT_TAIL_REPLAY polls prev_node_id while paused;
            // surviving workers must NOT read/swallow ACT_INTERMEDIATE arriving just before RESUME_SESSION.
            if (awaiting_tail_replay_.load() && comm_) {
                WireActivationMsg paused_msg;
                if (comm_->recv_packet(stage_.prev_node_id, paused_msg, poll_ms) &&
                    paused_msg.msg_type == WireMsgType::ACT_TAIL_REPLAY) {
                    reasoner::ActivationPacket pin, pout;
                    if (decode_activation_packet(paused_msg, pin)) {
                        std::lock_guard<std::mutex> lk(engine_mu_);
                        pin.next_layer = stage_.layer_start;
                        reasoning_.forward_packet(pin, pout);
                        std::cout << "[Recovery] Replayed batched tail (" << pin.n_tokens
                                  << " tok(s)) -> n_past=" << reasoning_.get_kv_cache().get_n_past() << "\n" << std::flush;
                    }
                    WireActivationMsg ack_msg = encode_ack(
                        paused_msg.session_id, paused_msg.step_id, paused_msg.next_layer, paused_msg.step_id);
                    comm_->send_packet(stage_.prev_node_id, ack_msg);
                    awaiting_tail_replay_.store(false);
                }
            } else {
                ::poll(nullptr, 0, poll_ms);
            }
            continue;
        }
        fault_wait_logged = false;

        WireActivationMsg in_msg;
        if (!comm_->recv_packet(stage_.prev_node_id, in_msg, poll_ms)) {
            continue;
        }
        if (in_msg.msg_type == WireMsgType::ACT_TAIL_REPLAY) {
            reasoner::ActivationPacket pin, pout;
            if (decode_activation_packet(in_msg, pin)) {
                std::lock_guard<std::mutex> lk(engine_mu_);
                pin.next_layer = stage_.layer_start;
                reasoning_.forward_packet(pin, pout);
                std::cout << "[Recovery] Replayed batched tail (" << pin.n_tokens
                          << " tok(s)) -> n_past=" << reasoning_.get_kv_cache().get_n_past() << "\n" << std::flush;
            }
            // Send ACK *after* replay completes so sender holds RESUME_SESSION until KV is ready
            WireActivationMsg ack_msg = encode_ack(
                in_msg.session_id, in_msg.step_id, in_msg.next_layer, in_msg.step_id);
            comm_->send_packet(stage_.prev_node_id, ack_msg);
            continue; // Hydrate KV only — do not forward downstream
        }
        if (in_msg.msg_type == WireMsgType::ACT_ACK) {
            uint32_t ack_pid = 0;
            if (decode_ack(in_msg, ack_pid)) {
                fault_detector_.register_incoming_ack(stage_.prev_node_id, ack_pid);
            }
            continue;
        }

        reasoner::ActivationPacket pkt_in;
        if (!decode_activation_packet(in_msg, pkt_in)) {
            std::fprintf(stderr, "[-] Worker: failed to decode incoming WireActivationMsg\n");
            continue;
        }

        // Send pre-compute ACT_ACK immediately after decoding to separate delivery liveness from compute time
        if (fault_detector_.uses_ack() && in_msg.session_id == hash_session_id(stage_.session_id)) {
            WireActivationMsg ack_msg = encode_ack(
                in_msg.session_id, in_msg.step_id, in_msg.next_layer, in_msg.step_id);
            comm_->send_packet(stage_.prev_node_id, ack_msg);
        }

        reasoner::ActivationPacket pkt_out;
        bool    tail_sampled_ok = false;
        int32_t tail_sampled_id = -1;
#ifdef OPENGP_ENABLE_DIAGNOSTICS
        reasoner::DiagnosticCaptureRequest w_dreq;
        reasoner::DiagnosticCaptureResult  w_dres;
        const bool worker_record_trace =
            cfg_.eval.enabled && !cfg_.eval.trace_dir.empty() &&
            (cfg_.eval.trace_activations || !cfg_.eval.trace_layers.empty());
        if (worker_record_trace) {
            w_dreq.enabled            = true;
            w_dreq.global_layers      = cfg_.eval.trace_layers;
            w_dreq.capture_final_norm = stage_.is_tail && cfg_.eval.trace_activations;
        }
#endif
        {
            std::lock_guard<std::mutex> lk(engine_mu_);
            if (!stage_loaded_ || in_msg.session_id != hash_session_id(stage_.session_id)) {
                std::fprintf(stderr, "[-] Worker: session mismatch or stage unloaded\n");
                continue;
            }
            if (!pkt_in.pos_ids.empty()) {
                const size_t target_past = static_cast<size_t>(std::max<int32_t>(0, pkt_in.pos_ids[0]));
                if (target_past == 0) {
                    reasoning_.reset_kv_cache();
                    tail_recent_tokens_.clear();
                } else if (target_past < reasoning_.get_kv_cache().get_n_past()) {
                    reasoning_.truncate_kv_cache(target_past);
                    tail_recent_tokens_.clear();
                }
            }
#ifdef OPENGP_ENABLE_DIAGNOSTICS
            if (worker_record_trace) {
                reasoning_.set_diagnostic_capture(&w_dreq, &w_dres);
            }
#endif
            bool fwd_ok = reasoning_.forward_packet(pkt_in, pkt_out);
#ifdef OPENGP_ENABLE_DIAGNOSTICS
            if (worker_record_trace) {
                reasoning_.set_diagnostic_capture(nullptr, nullptr);
            }
#endif
            if (!fwd_ok) {
                std::fprintf(stderr, "[-] Worker: ReasoningEngine::forward_packet failed\n");
                break;
            }
            if (in_msg.step_id == 0 && reasoning_.get_config().is_hybrid_ssm()) {
                reasoning_.save_recurrent_checkpoint();
            }
            if (stage_.is_tail && stage_.lm_head_on_tail && !session_faulted_.load()) {
                const size_t  d_model  = pkt_out.d_model;
                const float * last_ptr = pkt_out.hidden_states.data() + (pkt_out.n_tokens - 1) * d_model;
                tail_sampled_id        = responding_.sample_next(last_ptr, tail_recent_tokens_);
                tail_sampled_ok        = (tail_sampled_id >= 0);
                if (tail_sampled_ok) {
                    tail_recent_tokens_.push_back(tail_sampled_id);
                }
            }
        }
#ifdef OPENGP_ENABLE_DIAGNOSTICS
        if (worker_record_trace) {
            eval::NpzWriter npz;
            npz.add_i32("pos_ids", pkt_in.pos_ids.data(), { pkt_in.pos_ids.size() });
            if (cfg_.eval.trace_activations) {
                npz.add_f32("boundary_in_L" + std::to_string(stage_.layer_start),
                            pkt_in.hidden_states.data(), { pkt_in.n_tokens, pkt_in.d_model });
                npz.add_f32(stage_.is_tail ? "final_norm" : ("boundary_out_L" + std::to_string(stage_.layer_end)),
                            pkt_out.hidden_states.data(), { pkt_out.n_tokens, pkt_out.d_model });
            }
            for (const auto & kv : w_dres.layer_outputs) {
                if (kv.second.size() == pkt_out.n_tokens * pkt_out.d_model) {
                    npz.add_f32("block_" + std::to_string(kv.first),
                                kv.second.data(), { pkt_out.n_tokens, pkt_out.d_model });
                }
            }
            const std::string shard_path =
                cfg_.eval.trace_dir + "/stages/" + self_node_id_ +
                "/step_" + std::to_string(worker_eval_seq_++) + ".npz";
            npz.save(shard_path);
        }
#endif

        if (session_faulted_.load()) {
            continue; // Session paused during compute — do not forward stale step into paused replacement
        }

        if (stage_.is_tail && stage_.lm_head_on_tail) {
            if (!tail_sampled_ok) {
                std::fprintf(stderr, "[-] Tail: offloaded lm_head sampling failed\n");
                break;
            }
            WireActivationMsg out_msg = encode_sampled_token(
                tail_sampled_id, in_msg.session_id, in_msg.step_id,
                static_cast<uint32_t>(pkt_out.next_layer));
            if (!comm_->send_packet(stage_.head_node_id, out_msg)) {
                std::fprintf(stderr, "[-] Tail: failed to send sampled token to head '%s'\n",
                             stage_.head_node_id.c_str());
                continue;
            }
        } else if (stage_.is_tail) {
            const size_t d_model = pkt_out.d_model;
            WireActivationMsg out_msg;
            if (cfg_.eval.enabled && pkt_out.n_tokens > 1) {
                out_msg = encode_eval_final_batch(
                    pkt_out.hidden_states, pkt_out.pos_ids, pkt_out.n_tokens, d_model,
                    in_msg.session_id, in_msg.step_id,
                    static_cast<uint32_t>(pkt_out.next_layer), final_dtype);
            } else {
                const float * last_ptr = pkt_out.hidden_states.data() + (pkt_out.n_tokens - 1) * d_model;
                std::vector<float> last_vec(last_ptr, last_ptr + d_model);
                out_msg = encode_final_hidden(
                    last_vec, in_msg.session_id, in_msg.step_id,
                    static_cast<uint32_t>(pkt_out.next_layer), final_dtype);
            }
            if (!comm_->send_packet(stage_.head_node_id, out_msg)) {
                std::fprintf(stderr, "[-] Tail: failed to send H_L to head '%s'\n",
                             stage_.head_node_id.c_str());
                continue;
            }
        } else {
            WireActivationMsg out_msg = encode_activation_packet(
                pkt_out, in_msg.session_id, in_msg.step_id, inter_dtype);
            size_t wire_bytes = 0;
            if (!comm_->send_packet(stage_.next_node_id, out_msg, &wire_bytes)) {
                std::fprintf(stderr, "[-] Worker: failed to send activation to '%s'\n",
                             stage_.next_node_id.c_str());
                if (fault_detector_.uses_ack()) {
                    FaultEvent ev;
                    ev.session_id     = stage_.session_id;
                    ev.failed_node_id = stage_.next_node_id;
                    ev.step_id        = in_msg.step_id;
                    ev.reason         = "send_failed";
                    report_peer_fault(ev);
                    session_faulted_.store(true);
                }
                continue;
            }
            if (out_msg.step_id == 0) log_compression(out_msg, wire_bytes);
            checkpoint_buf_.record_step(out_msg);
            if (fault_detector_.uses_ack()) {
                fault_detector_.register_outgoing_packet_with_id(
                    stage_.next_node_id, in_msg.step_id, in_msg.step_id, wire_bytes);
                if (!wait_for_ack_from(stage_.next_node_id, in_msg.step_id)) {
                    continue;
                }
            }
        }
    }
}

int DistributedExecutor::run_worker(const ExecutorConfig & cfg) {
    if (!init_and_register(cfg)) return 1;

    auto last_hb = std::chrono::steady_clock::now();
    std::cout << "[Executor] Worker mode active. Waiting for Coordinator assignments...\n";

    while (!stop_requested_) {
        std::string raw;
        int r = ws_.recv_text(raw, 200);
        if (r < 0) {
            std::fprintf(stderr, "[!] Lost Coordinator connection; reconnecting...\n");
            stop_worker_data_thread();
            if (!init_and_register(cfg)) return 1;
            last_hb = std::chrono::steady_clock::now();
            continue;
        }
        if (r > 0) {
            JsonValue msg;
            std::string err;
            if (JsonValue::parse(raw, msg, err)) {
                bool dummy_ready = false;
                size_t dummy_ctx = 0;
                std::string dummy_err;
                handle_control_message(msg, dummy_ready, dummy_ctx, dummy_err);
            }
        }

        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - last_hb).count();
        const bool peer_ping_active =
            stage_loaded_ && session_fd_cfg_.peer_ping_enabled && comm_ && comm_->supports_peer_monitor();
        const double hb_interval = stage_loaded_
            ? (peer_ping_active
                   ? std::max(5.0, static_cast<double>(session_fd_cfg_.active_coordinator_keepalive_sec))
                   : std::max(0.2, static_cast<double>(session_fd_cfg_.inference_heartbeat_ms) / 1000.0))
            : cfg_.coordinator.heartbeat_interval_sec;
        if (elapsed >= hb_interval) {
            send_heartbeat(stage_loaded_ ? "ASSIGNED" : "IDLE", stage_.session_id);
            last_hb = now;
        }
    }

    stop_worker_data_thread();
    return 0;
}

bool DistributedExecutor::execute_distributed_step(const std::vector<float> &   h_in,
                                                   const std::vector<int32_t> & pos_ids,
                                                   size_t                       n_tok,
                                                   uint32_t                     step_id,
                                                   uint64_t                     sess_hash,
                                                   WireDtype                    inter_dtype,
                                                   DistributedStepResult &      out_result,
                                                   StepTiming *                 timing) {
    using clk = std::chrono::high_resolution_clock;
    auto ms_since = [](clk::time_point t0, clk::time_point t1) {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    out_result.has_sampled_token = false;
    out_result.sampled_token     = -1;
    out_result.all_hidden.clear();
    out_result.head_boundary_out.clear();
    out_result.n_tokens          = 0;
    out_result.d_model           = 0;

    reasoner::ActivationPacket pkt0;
    pkt0.hidden_states      = h_in;
    pkt0.pos_ids            = pos_ids;
    pkt0.n_tokens           = n_tok;
    pkt0.d_model            = static_cast<size_t>(reasoning_.get_config().d_model);
    pkt0.next_layer         = stage_.layer_start;
    pkt0.final_norm_applied = false;

    reasoner::ActivationPacket pkt_after_head;
    auto t0 = clk::now();
    if (!reasoning_.forward_packet(pkt0, pkt_after_head)) {
        return false;
    }
    auto t1 = clk::now();
    if (timing) timing->head_fwd_ms = ms_since(t0, t1);

    if (stage_.is_tail) {
        const size_t  dm = pkt_after_head.d_model;
        const float * lp = pkt_after_head.hidden_states.data() + (pkt_after_head.n_tokens - 1) * dm;
        out_result.last_hidden.assign(lp, lp + dm);
        if (cfg_.eval.enabled) {
            out_result.all_hidden = pkt_after_head.hidden_states;
            out_result.n_tokens   = pkt_after_head.n_tokens;
            out_result.d_model    = dm;
        }
        return true;
    }
    if (cfg_.eval.enabled && cfg_.eval.trace_activations) {
        out_result.head_boundary_out = pkt_after_head.hidden_states;
    }

    if (session_faulted_.load()) {
        if (!session_pc_cfg_.enabled || !wait_for_recovery_resume()) {
            std::fprintf(stderr, "[-] Head: session is in faulted state — stopping step %u\n", step_id);
            return false;
        }
    }

    auto t_enc0 = clk::now();
    WireActivationMsg out_msg = encode_activation_packet(pkt_after_head, sess_hash, step_id, inter_dtype);
    for (int attempt = 0; attempt < 2; ++attempt) {
        auto t_tx0 = (attempt == 0) ? t_enc0 : clk::now();
        size_t wire_bytes = 0;
        if (!comm_->send_packet(stage_.next_node_id, out_msg, &wire_bytes)) {
            std::fprintf(stderr, "[-] Head: send_packet to '%s' failed\n", stage_.next_node_id.c_str());
            if (fault_detector_.uses_ack()) {
                FaultEvent ev;
                ev.session_id     = stage_.session_id;
                ev.failed_node_id = stage_.next_node_id;
                ev.step_id        = step_id;
                ev.reason         = "send_failed";
                report_peer_fault(ev);
                session_faulted_.store(true);
            }
            if (attempt == 0 && session_pc_cfg_.enabled && wait_for_recovery_resume()) {
                continue;
            }
            return false;
        }
        auto t_tx1 = clk::now();
        if (timing) timing->encode_send_ms = ms_since(t_tx0, t_tx1);
        if (step_id == 0) log_compression(out_msg, wire_bytes);

        if (attempt == 0) {
            checkpoint_buf_.record_step(out_msg);
        }

        WireActivationMsg final_msg;
        bool got_final = false;
        bool ack_ok    = true;
        auto t_ack0    = clk::now();
        if (fault_detector_.uses_ack()) {
            fault_detector_.register_outgoing_packet_with_id(
                stage_.next_node_id, step_id, step_id, wire_bytes);
            WireActivationMsg piggyback;
            if (!wait_for_ack_from(stage_.next_node_id, step_id,
                                   (stage_.prev_node_id == stage_.next_node_id) ? &piggyback : nullptr)) {
                ack_ok = false;
            } else if (is_final_response_msg(piggyback.msg_type) && piggyback.step_id == step_id) {
                final_msg = std::move(piggyback);
                got_final = true;
            }
        }
        auto t_ack1 = clk::now();
        if (timing) timing->ack_wait_ms = fault_detector_.uses_ack() ? ms_since(t_ack0, t_ack1) : 0.0;

        if (!ack_ok) {
            if (attempt == 0 && session_pc_cfg_.enabled && wait_for_recovery_resume()) {
                continue;
            }
            return false;
        }

        bool need_retry = false;
        auto t_rem0     = clk::now();
        if (!got_final) {
            const int  poll_ms  = (session_fd_cfg_.poll_interval_ms > 0) ? session_fd_cfg_.poll_interval_ms : 200;
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::milliseconds(session_comm_cfg_.io_timeout_ms);
            while (!stop_requested_.load()) {
                FaultEvent fev;
                if (session_faulted_.load() || fault_detector_.poll_for_fault(fev)) {
                    if (!session_faulted_.load()) {
                        std::fprintf(stderr,
                                     "[-] [FaultDetection] Peer '%s' faulted (step=%u, reason=%s) — reporting to Coordinator\n",
                                     fev.failed_node_id.c_str(), fev.step_id, fev.reason.c_str());
                        report_peer_fault(fev);
                        session_faulted_.store(true);
                    }
                    if (attempt == 0 && session_pc_cfg_.enabled && wait_for_recovery_resume()) {
                        need_retry = true;
                        break;
                    }
                    return false;
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    std::fprintf(stderr, "[-] Head: recv_packet from tail '%s' timed out\n",
                                 stage_.prev_node_id.c_str());
                    return false;
                }
                if (!comm_->recv_packet(stage_.prev_node_id, final_msg, poll_ms)) {
                    continue;
                }
                if (final_msg.msg_type == WireMsgType::ACT_ACK) {
                    uint32_t ack_pid = 0;
                    if (decode_ack(final_msg, ack_pid)) {
                        fault_detector_.register_incoming_ack(stage_.prev_node_id, ack_pid);
                    }
                    continue;
                }
                if (!is_final_response_msg(final_msg.msg_type) || final_msg.step_id != step_id) {
                    std::fprintf(stderr,
                                 "[!] [Recovery] Head dropped stale/duplicate packet (type=%u, step=%u, expected=%u)\n",
                                 static_cast<unsigned>(final_msg.msg_type), final_msg.step_id, step_id);
                    continue;
                }
                got_final = true;
                break;
            }
        }
        auto t_rem1 = clk::now();
        if (timing) timing->remote_compute_ms = ms_since(t_rem0, t_rem1);

        if (need_retry) continue;
        if (!got_final) return false;

        auto t_dec0 = clk::now();
        bool ok     = false;
        if (final_msg.msg_type == WireMsgType::ACT_SAMPLED_TOKEN) {
            ok = decode_sampled_token(final_msg, out_result.sampled_token);
            out_result.has_sampled_token = ok;
        } else if (final_msg.msg_type == WireMsgType::ACT_EVAL_FINAL_BATCH) {
            std::vector<int32_t> ret_pos;
            ok = decode_eval_final_batch(final_msg, out_result.all_hidden, ret_pos,
                                         out_result.n_tokens, out_result.d_model);
            if (ok && out_result.n_tokens > 0 && out_result.d_model > 0) {
                const float * lp = out_result.all_hidden.data() + (out_result.n_tokens - 1) * out_result.d_model;
                out_result.last_hidden.assign(lp, lp + out_result.d_model);
            }
        } else {
            ok = decode_final_hidden(final_msg, out_result.last_hidden);
            if (ok) {
                out_result.all_hidden = out_result.last_hidden;
                out_result.n_tokens   = 1;
                out_result.d_model    = out_result.last_hidden.size();
            }
        }
        auto t_dec1 = clk::now();
        if (timing) timing->decode_wire_ms = ms_since(t_dec0, t_dec1);
        return ok;
    }
    return false;
}

int DistributedExecutor::run_head_prompt(const ExecutorConfig & cfg, const HeadPromptOptions & popts) {
    if (!init_and_register(cfg)) return 1;
    checkpoint_buf_.set_verbose(false);

    if (models_map_.find(popts.model_id) == models_map_.end()) {
        std::fprintf(stderr, "[-] Head node does not have model '%s' in '%s'\n",
                     popts.model_id.c_str(), cfg_.node.models_dir.c_str());
        return 1;
    }

    responder::SamplerConfig init_sampler;
    init_sampler.temperature    = popts.temp;
    init_sampler.top_k          = popts.top_k;
    init_sampler.top_p          = popts.top_p;
    init_sampler.min_p          = popts.min_p;
    init_sampler.repeat_penalty = popts.repeat_penalty;
    init_sampler.seed           = popts.seed;

    JsonValue req = JsonValue::object();
    req.set("type", JsonValue::from_string("INFERENCE_REQUEST"));
    req.set("node_id", JsonValue::from_string(self_node_id_));
    req.set("model_id", JsonValue::from_string(popts.model_id));
    req.set("requested_ctx_size", JsonValue::from_int(static_cast<int64_t>(popts.ctx_size)));
    req.set("kv_precision", JsonValue::from_string(cfg_.node.kv_precision));
    req.set("session_config", build_session_config_json());
    req.set("sampler", sampler_config_to_json(init_sampler));
    req.set("min_nodes", JsonValue::from_int(popts.min_nodes));
    req.set("wait_timeout_sec", JsonValue::from_double(popts.wait_sec));

    if (!ws_.send_text(req.dump())) {
        std::fprintf(stderr, "[-] Failed to send INFERENCE_REQUEST\n");
        return 1;
    }

    bool pipeline_ready = false;
    size_t effective_ctx = popts.ctx_size;
    std::string pipe_err;
    while (!pipeline_ready && !stop_requested_) {
        std::string raw;
        int r = ws_.recv_text(raw, 1000);
        if (r < 0) {
            std::fprintf(stderr, "[-] Coordinator disconnected during matchmaking\n");
            return 1;
        }
        if (r == 0) {
            send_heartbeat("IDLE", "");
            continue;
        }
        JsonValue msg;
        std::string jerr;
        if (!JsonValue::parse(raw, msg, jerr)) continue;
        if (!handle_control_message(msg, pipeline_ready, effective_ctx, pipe_err)) {
            std::fprintf(stderr, "[-] Pipeline setup failed: %s\n", pipe_err.c_str());
            return 1;
        }
    }
    if (!pipeline_ready) return 1;

    // Update sampler settings from HeadPromptOptions
    responder::SamplerConfig scfg = responding_.get_sampler_config();
    scfg.temperature    = popts.temp;
    scfg.top_k          = popts.top_k;
    scfg.top_p          = popts.top_p;
    scfg.min_p          = popts.min_p;
    scfg.repeat_penalty = popts.repeat_penalty;
    scfg.seed           = popts.seed;
    responding_.set_sampler_config(scfg);

    // Keep Coordinator heartbeats & WS control events (e.g. NODE_FAULT) alive during long distributed generation
    std::atomic<bool> hb_stop{false};
    std::thread hb_thread([&]() {
        auto last_hb = std::chrono::steady_clock::now();
        while (!hb_stop) {
            std::string raw;
            int r = ws_.recv_text(raw, 200);
            if (r < 0) {
                break;
            }
            if (r > 0) {
                JsonValue msg;
                std::string jerr;
                if (JsonValue::parse(raw, msg, jerr)) {
                    bool dummy_ready = false;
                    size_t dummy_ctx = 0;
                    std::string dummy_err;
                    handle_control_message(msg, dummy_ready, dummy_ctx, dummy_err);
                }
            }
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - last_hb).count();
            const bool peer_ping_active =
                session_fd_cfg_.peer_ping_enabled && comm_ && comm_->supports_peer_monitor();
            const double hb_interval = peer_ping_active
                ? std::max(5.0, static_cast<double>(session_fd_cfg_.active_coordinator_keepalive_sec))
                : std::max(0.2, static_cast<double>(session_fd_cfg_.inference_heartbeat_ms) / 1000.0);
            if (elapsed >= hb_interval) {
                send_heartbeat("BUSY", stage_.session_id);
                last_hb = now;
            }
            if (peer_ping_active && !session_faulted_.load()) {
                std::string dead_peer, dead_reason;
                if (comm_->poll_peer_monitor_fault(dead_peer, dead_reason)) {
                    FaultEvent pev;
                    pev.session_id     = stage_.session_id;
                    pev.failed_node_id = dead_peer;
                    pev.reason         = dead_reason;
                    report_peer_fault(pev);
                    comm_->stop_all_peer_monitors();
                    session_faulted_.store(true);
                }
            }
        }
    });

    // Phase 1: Tokenize + Embed H_0
    perception::PerceptionOutput p_out;
    bool ok_perc = perception_.process(popts.prompt, p_out, popts.system_prompt, popts.enable_thinking);
    if (!ok_perc) {
        hb_stop = true;
        hb_thread.join();
        std::fprintf(stderr, "[-] Perception failed\n");
        return 1;
    }

    const uint64_t  sess_hash   = hash_session_id(stage_.session_id);
    const WireDtype inter_dtype = parse_wire_dtype(session_comm_cfg_.activation_dtype);

    auto format_prompt_preview = [](const std::string & text) -> std::string {
        std::vector<std::string> first_words;
        size_t total_words = 0;
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            while (i < n && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
            if (i >= n) break;
            size_t start = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(text[i]))) ++i;
            ++total_words;
            if (first_words.size() < 5) {
                first_words.emplace_back(text.substr(start, i - start));
            }
        }
        std::ostringstream oss;
        oss << "\"";
        for (size_t w = 0; w < first_words.size(); ++w) {
            if (w > 0) oss << " ";
            oss << first_words[w];
        }
        if (total_words > 5) oss << "...";
        oss << "\" (" << total_words << " words)";
        return oss.str();
    };

    std::cout << "=================================================================\n"
              << "[Pipeline] Session=" << stage_.session_id
              << " | Effective ctx=" << effective_ctx
              << " | Wire=" << session_comm_cfg_.activation_dtype
              << " | Return=" << (stage_.lm_head_on_tail ? "token_id(4B)" : session_comm_cfg_.final_hidden_dtype)
              << " | LmHead=" << (stage_.lm_head_on_tail ? "tail" : "head") << "\n"
              << "Prompt: " << format_prompt_preview(popts.prompt) << "\n\n" << std::flush;

    if (comm_) {
        comm_->reset_traffic_stats();
        if (session_fd_cfg_.peer_ping_enabled && comm_->supports_peer_monitor() &&
            !stage_.next_node_id.empty() && stage_.next_node_id != self_node_id_) {
            comm_->start_peer_monitor(stage_.next_node_id, session_fd_cfg_.peer_ping_interval_ms,
                                      session_fd_cfg_.peer_ping_timeout_ms);
        }
    }

    auto t_pp_start = std::chrono::high_resolution_clock::now();
    DistributedStepResult step_res;
    StepTiming            pp_timing;
    if (!execute_distributed_step(p_out.H_0, p_out.pos_ids, p_out.n_tokens, 0,
                                  sess_hash, inter_dtype, step_res, &pp_timing)) {
        hb_stop = true;
        hb_thread.join();
        return 1;
    }
    auto t_pp_end = std::chrono::high_resolution_clock::now();
    double pp_ms = std::chrono::duration<double, std::milli>(t_pp_end - t_pp_start).count();
    const CommTrafficStats pp_net = comm_ ? comm_->get_traffic_stats() : CommTrafficStats{};

    std::vector<int32_t>    recent_tokens = p_out.token_ids;
    const size_t            d_model       = static_cast<size_t>(reasoning_.get_config().d_model);
    std::vector<float>      next_emb(d_model);
    size_t                  generated_tokens = 0;
    const char *            stop_reason      = "max_tokens";
    DecodeTimingAccumulator timing_acc;

    const bool parse_think =
        perception::PromptTemplate::supports_thinking(perception_.get_config()) && popts.enable_thinking;
    const bool starts_in_think =
        perception::PromptTemplate::prefills_think_tag(perception_.get_config(), popts.enable_thinking);
    server::CliThinkRenderer think_renderer(
        std::cout, parse_think, starts_in_think, ::isatty(STDOUT_FILENO) != 0);

    auto t_tg_start = std::chrono::high_resolution_clock::now();
    for (size_t step = 0; popts.max_tokens == 0 || step < popts.max_tokens; ++step) {
        auto ts0 = std::chrono::high_resolution_clock::now();
        int32_t next_id = step_res.has_sampled_token
                              ? step_res.sampled_token
                              : responding_.sample_next(step_res.last_hidden.data(), recent_tokens);
        auto ts1 = std::chrono::high_resolution_clock::now();
        timing_acc.record_sample(std::chrono::duration<double, std::milli>(ts1 - ts0).count());

        if (next_id < 0) break;
        if (responding_.is_stop_token(next_id)) {
            stop_reason = "EOT";
            break;
        }

        std::string piece = responding_.decode_token(next_id);
        think_renderer.push(piece);
        recent_tokens.push_back(next_id);
        ++generated_tokens;

        if (reasoning_.get_kv_cache().get_n_past() >= effective_ctx) {
            stop_reason = "ctx_limit";
            break;
        }
        if (popts.max_tokens > 0 && step + 1 >= popts.max_tokens) {
            break;
        }

        auto te0 = std::chrono::high_resolution_clock::now();
        if (!perception_.embed_token(next_id, next_emb.data())) break;
        auto te1 = std::chrono::high_resolution_clock::now();
        timing_acc.record_embed(std::chrono::duration<double, std::milli>(te1 - te0).count());

        std::vector<int32_t> pos = { static_cast<int32_t>(reasoning_.get_kv_cache().get_n_past()) };
        StepTiming st;
        if (!execute_distributed_step(next_emb, pos, 1, static_cast<uint32_t>(step + 1),
                                      sess_hash, inter_dtype, step_res, &st)) {
            stop_reason = "network_error";
            break;
        }
        timing_acc.record_step(st);
    }

    std::string rem = responding_.flush();
    think_renderer.push(rem);
    think_renderer.finish();
    std::cout << "\n-----------------------------------------------------------------\n";

    auto t_tg_end = std::chrono::high_resolution_clock::now();
    double tg_ms = std::chrono::duration<double, std::milli>(t_tg_end - t_tg_start).count();

    const CommTrafficStats tot_net = comm_ ? comm_->get_traffic_stats() : CommTrafficStats{};
    const uint64_t tg_tx_bytes = (tot_net.tx_bytes >= pp_net.tx_bytes) ? (tot_net.tx_bytes - pp_net.tx_bytes) : 0;
    const uint64_t tg_rx_bytes = (tot_net.rx_bytes >= pp_net.rx_bytes) ? (tot_net.rx_bytes - pp_net.rx_bytes) : 0;

    double pp_tps = (pp_ms > 0.0) ? (p_out.n_tokens * 1000.0 / pp_ms) : 0.0;
    double tg_tps = (tg_ms > 0.0) ? (generated_tokens * 1000.0 / tg_ms) : 0.0;
    std::cout << "[Stats] Prefill : " << p_out.n_tokens << " tokens in "
              << std::fixed << std::setprecision(1) << pp_ms << " ms (" << pp_tps << " tok/s)"
              << " | Net TX: " << format_bytes(pp_net.tx_bytes)
              << ", RX: " << format_bytes(pp_net.rx_bytes) << "\n"
              << "[Stats] Decode  : " << generated_tokens << " tokens in "
              << tg_ms << " ms (" << std::setprecision(2) << tg_tps << " tok/s) | Stop: "
              << stop_reason
              << " | Net TX: " << format_bytes(tg_tx_bytes)
              << ", RX: " << format_bytes(tg_rx_bytes) << "\n"
              << "[Stats] Network : Total TX: " << format_bytes(tot_net.tx_bytes)
              << " (" << tot_net.tx_packets << " pkts) | Total RX: "
              << format_bytes(tot_net.rx_bytes) << " (" << tot_net.rx_packets
              << " pkts) | Combined: " << format_bytes(tot_net.tx_bytes + tot_net.rx_bytes) << "\n";
    timing_acc.print_prefill_summary(std::cout, pp_timing, pp_ms);
    timing_acc.print_decode_summary(std::cout, tg_ms, stage_.lm_head_on_tail, fault_detector_.uses_ack());
    if (comm_ && comm_->supports_peer_monitor()) {
        comm_->stop_all_peer_monitors();
        uint64_t psent = 0, pskip = 0;
        comm_->get_peer_monitor_stats(psent, pskip);
        std::cout << "[PeerMonitor] Activity-gated pings: sent=" << psent
                  << ", skipped_by_traffic=" << pskip << "\n";
    }

    hb_stop = true;
    hb_thread.join();

    // Cleanly unload stages on all peers
    JsonValue unload = JsonValue::object();
    unload.set("type", JsonValue::from_string("UNLOAD_STAGE"));
    unload.set("request_id", JsonValue::from_string("head-unload"));
    unload.set("session_id", JsonValue::from_string(stage_.session_id));
    ws_.send_text(unload.dump());
    ::poll(nullptr, 0, 100);
    return 0;
}

int DistributedExecutor::run_head_server(const ExecutorConfig & cfg, const HeadPromptOptions & popts) {
    if (!init_and_register(cfg)) return 1;
    checkpoint_buf_.set_verbose(true);

    if (models_map_.find(popts.model_id) == models_map_.end()) {
        std::fprintf(stderr, "[-] Head node does not have model '%s' in '%s'\n",
                     popts.model_id.c_str(), cfg_.node.models_dir.c_str());
        return 1;
    }

    responder::SamplerConfig init_sampler;
    init_sampler.temperature    = popts.temp;
    init_sampler.top_k          = popts.top_k;
    init_sampler.top_p          = popts.top_p;
    init_sampler.min_p          = popts.min_p;
    init_sampler.repeat_penalty = popts.repeat_penalty;
    init_sampler.seed           = popts.seed;

    JsonValue req = JsonValue::object();
    req.set("type", JsonValue::from_string("INFERENCE_REQUEST"));
    req.set("node_id", JsonValue::from_string(self_node_id_));
    req.set("model_id", JsonValue::from_string(popts.model_id));
    req.set("requested_ctx_size", JsonValue::from_int(static_cast<int64_t>(popts.ctx_size)));
    req.set("kv_precision", JsonValue::from_string(cfg_.node.kv_precision));
    req.set("session_config", build_session_config_json());
    req.set("sampler", sampler_config_to_json(init_sampler));
    req.set("min_nodes", JsonValue::from_int(popts.min_nodes));
    req.set("wait_timeout_sec", JsonValue::from_double(popts.wait_sec));

    if (!ws_.send_text(req.dump())) {
        std::fprintf(stderr, "[-] Failed to send INFERENCE_REQUEST\n");
        return 1;
    }

    bool pipeline_ready = false;
    size_t effective_ctx = popts.ctx_size;
    std::string pipe_err;
    while (!pipeline_ready && !stop_requested_) {
        std::string raw;
        int r = ws_.recv_text(raw, 1000);
        if (r < 0) {
            std::fprintf(stderr, "[-] Coordinator disconnected during matchmaking\n");
            return 1;
        }
        if (r == 0) {
            send_heartbeat("IDLE", "");
            continue;
        }
        JsonValue msg;
        std::string jerr;
        if (!JsonValue::parse(raw, msg, jerr)) continue;
        if (!handle_control_message(msg, pipeline_ready, effective_ctx, pipe_err)) {
            std::fprintf(stderr, "[-] Pipeline setup failed: %s\n", pipe_err.c_str());
            return 1;
        }
    }
    if (!pipeline_ready) return 1;

    responder::SamplerConfig default_sampler = responding_.get_sampler_config();
    default_sampler.temperature    = popts.temp;
    default_sampler.top_k          = popts.top_k;
    default_sampler.top_p          = popts.top_p;
    default_sampler.min_p          = popts.min_p;
    default_sampler.repeat_penalty = popts.repeat_penalty;
    default_sampler.seed           = popts.seed;
    const size_t default_max = (popts.max_tokens > 0) ? popts.max_tokens : 512;

    std::mutex              reset_mu;
    std::condition_variable reset_cv;
    std::string             pending_reset_id;
    bool                    reset_done = false;
    bool                    reset_ok   = false;
    uint64_t                reset_seq  = 0;

    std::atomic<bool> hb_stop{false};
    std::thread hb_thread([&]() {
        auto last_hb = std::chrono::steady_clock::now();
        while (!hb_stop) {
            std::string raw;
            int r = ws_.recv_text(raw, 200);
            if (r < 0) {
                {
                    std::lock_guard<std::mutex> lk(reset_mu);
                    if (!pending_reset_id.empty()) {
                        reset_done = true;
                        reset_ok   = false;
                        pending_reset_id.clear();
                    }
                }
                reset_cv.notify_all();
                break;
            }
            if (r > 0) {
                JsonValue msg;
                std::string jerr;
                if (JsonValue::parse(raw, msg, jerr)) {
                    std::string mtype = jstr(msg, "type");
                    if (mtype == "RESET_SESSION_ACK") {
                        std::string rid = jstr(msg, "request_id");
                        bool notify = false;
                        {
                            std::lock_guard<std::mutex> lk(reset_mu);
                            if (!pending_reset_id.empty() && rid == pending_reset_id) {
                                reset_done = true;
                                reset_ok   = jbool(msg, "ok", false);
                                pending_reset_id.clear();
                                notify = true;
                            }
                        }
                        if (notify) reset_cv.notify_all();
                    } else {
                        bool dummy_ready = false;
                        size_t dummy_ctx = 0;
                        std::string dummy_err;
                        handle_control_message(msg, dummy_ready, dummy_ctx, dummy_err);
                    }
                }
            }
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - last_hb).count();
            const bool peer_ping_active =
                session_fd_cfg_.peer_ping_enabled && comm_ && comm_->supports_peer_monitor();
            const double hb_interval = peer_ping_active
                ? std::max(5.0, static_cast<double>(session_fd_cfg_.active_coordinator_keepalive_sec))
                : std::max(0.2, static_cast<double>(session_fd_cfg_.inference_heartbeat_ms) / 1000.0);
            if (elapsed >= hb_interval) {
                send_heartbeat("BUSY", stage_.session_id);
                last_hb = now;
            }
            if (peer_ping_active && !session_faulted_.load()) {
                std::string dead_peer, dead_reason;
                if (comm_->poll_peer_monitor_fault(dead_peer, dead_reason)) {
                    FaultEvent pev;
                    pev.session_id     = stage_.session_id;
                    pev.failed_node_id = dead_peer;
                    pev.reason         = dead_reason;
                    report_peer_fault(pev);
                    comm_->stop_all_peer_monitors();
                    session_faulted_.store(true);
                }
            }
        }
    });

    auto reset_all_stages = [&]() -> bool {
        std::string rid = "srv-reset-" + std::to_string(++reset_seq);
        {
            std::lock_guard<std::mutex> lk(reset_mu);
            pending_reset_id = rid;
            reset_done       = false;
            reset_ok         = false;
        }
        JsonValue rmsg = JsonValue::object();
        rmsg.set("type", JsonValue::from_string("RESET_SESSION"));
        rmsg.set("request_id", JsonValue::from_string(rid));
        rmsg.set("session_id", JsonValue::from_string(stage_.session_id));
        if (!ws_.send_text(rmsg.dump())) {
            std::lock_guard<std::mutex> lk(reset_mu);
            pending_reset_id.clear();
            return false;
        }
        std::unique_lock<std::mutex> lk(reset_mu);
        bool finished = reset_cv.wait_for(lk, std::chrono::seconds(15), [&]() { return reset_done; });
        if (!finished) {
            pending_reset_id.clear();
            return false;
        }
        bool ok = reset_ok;
        lk.unlock();
        responding_.reset();
        if (comm_) {
        comm_->reset_traffic_stats();
        if (session_fd_cfg_.peer_ping_enabled && comm_->supports_peer_monitor() &&
            !stage_.next_node_id.empty() && stage_.next_node_id != self_node_id_) {
            comm_->start_peer_monitor(stage_.next_node_id, session_fd_cfg_.peer_ping_interval_ms,
                                      session_fd_cfg_.peer_ping_timeout_ms);
        }
    }
        return ok;
    };

    const uint64_t  sess_hash   = hash_session_id(stage_.session_id);
    const WireDtype inter_dtype = parse_wire_dtype(session_comm_cfg_.activation_dtype);

    // Precompute cryptographic runtime manifest for automatic evaluation verification
    server::RuntimeManifestData manifest_data;
    manifest_data.mode                 = "distributed";
    manifest_data.model_id             = popts.model_id;
    manifest_data.model_path           = stage_.model_path;
    manifest_data.gguf_sha256          = eval::sha256_file(stage_.model_path);
    manifest_data.vocab_sha256         = eval::compute_vocab_sha256(
        perception_.get_bpe_engine().vocab_tokens(),
        perception_.get_config().bos_token_id,
        perception_.get_config().eos_token_id);
    manifest_data.chat_template_sha256 = eval::sha256_string(perception_.get_config().chat_template);
    manifest_data.arch                 = reasoning_.get_config().arch;
    manifest_data.n_layers             = reasoning_.get_config().n_layers;
    manifest_data.d_model              = reasoning_.get_config().d_model;
    manifest_data.vocab_size           = static_cast<uint32_t>(
        stage_.lm_head_on_tail ? perception_.get_config().vocab_size
                               : responding_.get_lm_head().get_vocab_size());
    manifest_data.backend_name         = reasoning_.get_backend_name();
    manifest_data.is_gpu               = reasoning_.is_gpu_active();
    manifest_data.is_igpu              = reasoning_.is_igpu_active();
    manifest_data.ctx_size             = effective_ctx;
    manifest_data.kv_precision         = stage_.kv_precision;
    manifest_data.flash_attn           = reasoning_.is_flash_attn_active();
    manifest_data.swiglu_fused         = reasoning_.is_swiglu_fused_active();
    manifest_data.set_rows             = reasoning_.is_set_rows_active();
    manifest_data.lm_head_device       = stage_.lm_head_on_tail
        ? "tail"
        : responding_.get_lm_head().get_backend_name();
    manifest_data.prefix_cache_enabled = cfg_.eval.prefix_cache_enabled;
    manifest_data.session_id           = stage_.session_id;
    manifest_data.planner              = pipeline_planner_;
    manifest_data.transport            = session_comm_cfg_.transport;
    manifest_data.wire_dtype           = session_comm_cfg_.activation_dtype;
    manifest_data.final_dtype          = session_comm_cfg_.final_hidden_dtype;
    manifest_data.codec                = (session_comm_cfg_.activation_compression && activation_codec_available())
        ? "split_zstd"
        : "raw";
    manifest_data.lm_head_on_tail      = stage_.lm_head_on_tail;
    manifest_data.stages               = pipeline_stages_;
    if (manifest_data.stages.empty()) {
        server::StageManifestEntry self_st;
        self_st.node_id         = self_node_id_;
        self_st.layer_start     = stage_.layer_start;
        self_st.layer_end       = stage_.layer_end;
        self_st.is_tail         = stage_.is_tail;
        self_st.lm_head_on_tail = stage_.lm_head_on_tail;
        self_st.backend         = reasoning_.get_backend_name();
        self_st.actual_ctx_size = static_cast<int>(effective_ctx);
        manifest_data.stages.push_back(std::move(self_st));
    }

    opengp::server::HttpServer http_srv(popts.http_host, popts.http_port);
    std::cout << "=================================================================\n"
              << "[Distributed Server] Session=" << stage_.session_id
              << " | Model=" << popts.model_id
              << " | Effective ctx=" << effective_ctx
              << " | Wire=" << cfg_.communicator.activation_dtype
              << " | Final=" << cfg_.communicator.final_hidden_dtype
              << " | Codec=" << manifest_data.codec << "\n"
              << "[Server] Listening at http://" << popts.http_host << ":" << popts.http_port << "/v1\n"
              << "  - GET  /health\n"
              << "  - GET  /eval/manifest\n"
              << "  - POST /eval/reset\n"
              << "  - POST /eval/forced_tokens\n"
              << "  - GET  /v1/models\n"
              << "  - POST /v1/chat/completions\n"
              << "=================================================================\n" << std::flush;

    uint64_t req_seq = 0;
    std::vector<int32_t> cached_tokens;

    auto handle_request = [&](const opengp::server::HttpRequest & hreq, opengp::server::HttpConnection & conn) {
        if (hreq.method == "OPTIONS") {
            conn.send_cors_preflight();
            return;
        }

        if (hreq.method == "GET" && hreq.path == "/health") {
            JsonValue h = JsonValue::object();
            h.set("status", JsonValue::from_string("ok"));
            h.set("mode", JsonValue::from_string("distributed"));
            h.set("model", JsonValue::from_string(popts.model_id));
            h.set("session_id", JsonValue::from_string(stage_.session_id));
            h.set("effective_ctx", JsonValue::from_int(static_cast<int64_t>(effective_ctx)));
            h.set("prefix_cache_enabled", JsonValue::from_bool(cfg_.eval.prefix_cache_enabled));
#ifdef OPENGP_GIT_COMMIT
            h.set("engine_commit", JsonValue::from_string(OPENGP_GIT_COMMIT));
#endif
#ifdef OPENGP_ENABLE_DIAGNOSTICS
            h.set("diagnostics_enabled", JsonValue::from_bool(true));
#else
            h.set("diagnostics_enabled", JsonValue::from_bool(false));
#endif
            conn.send_json(200, "OK", h.dump());
            return;
        }

        if (hreq.method == "GET" && hreq.path == "/eval/manifest") {
            conn.send_json(200, "OK", server::build_runtime_manifest_json(manifest_data).dump());
            return;
        }

        if (hreq.method == "POST" && hreq.path == "/eval/reset") {
            bool ok = reset_all_stages();
            reasoning_.reset_kv_cache();
            responding_.reset();
            cached_tokens.clear();
            JsonValue r = JsonValue::object();
            r.set("status", JsonValue::from_string(ok ? "reset" : "reset_partial"));
            r.set("ok", JsonValue::from_bool(ok));
            r.set("kv_n_past", JsonValue::from_int(static_cast<int64_t>(reasoning_.get_kv_cache().get_n_past())));
            conn.send_json(ok ? 200 : 500, ok ? "OK" : "Internal Server Error", r.dump());
            return;
        }

        if (hreq.method == "POST" && hreq.path == "/eval/forced_tokens") {
            if (!cfg_.eval.enabled) {
                conn.send_json(400, "Bad Request",
                               make_error_json("Restart executor with --eval-mode to use /eval/forced_tokens"));
                return;
            }
            if (stage_.lm_head_on_tail) {
                conn.send_json(400, "Bad Request",
                               make_error_json("/eval/forced_tokens currently requires --tail-lm-head off (lm_head on head)"));
                return;
            }
            JsonValue body;
            std::string parse_err;
            if (!JsonValue::parse(hreq.body, body, parse_err) || !body.is_object()) {
                conn.send_json(400, "Bad Request", make_error_json("Invalid JSON body: " + parse_err));
                return;
            }
            const auto * ids_v = body.find("ids");
            const auto * pos_v = body.find("positions");
            if (!ids_v || !ids_v->is_array() || ids_v->as_array().size() < 2 ||
                !pos_v || !pos_v->is_array() || pos_v->as_array().empty()) {
                conn.send_json(400, "Bad Request", make_error_json("Require non-empty 'ids' (>=2) and 'positions'"));
                return;
            }
            std::vector<int32_t> ids;
            ids.reserve(ids_v->as_array().size());
            for (const auto & x : ids_v->as_array()) ids.push_back(static_cast<int32_t>(x.as_int()));
            std::vector<int32_t> positions;
            positions.reserve(pos_v->as_array().size());
            for (const auto & x : pos_v->as_array()) positions.push_back(static_cast<int32_t>(x.as_int()));

            if (ids.size() > effective_ctx) {
                conn.send_json(400, "Bad Request", make_error_json("Sequence exceeds effective_ctx"));
                return;
            }
            if (const auto * vh = body.find("vocab_sha256"); vh && vh->is_string() && !vh->as_string().empty()) {
                if (vh->as_string() != manifest_data.vocab_sha256) {
                    conn.send_json(400, "Bad Request", make_error_json("vocab_sha256 mismatch"));
                    return;
                }
            }

            std::string suite_name = jstr(body, "suite", "forced");
            std::string case_id    = jstr(body, "case_id", "case");
            std::string out_root   = jstr(body, "trace_dir", cfg_.eval.trace_dir);
            std::string exec_mode  = jstr(body, "execution_mode", "prefill_batch");
            size_t      prefill_n  = static_cast<size_t>(jint(body, "prefill_len", static_cast<int>(ids.size())));
            if (prefill_n == 0 || prefill_n > ids.size()) prefill_n = ids.size();

            std::vector<std::string> req_tensors;
            if (const auto * tv = body.find("tensors"); tv && tv->is_array()) {
                for (const auto & t : tv->as_array()) {
                    if (t.is_string()) req_tensors.push_back(t.as_string());
                }
            }
            auto wants_tensor = [&](const std::string & name) {
                return std::find(req_tensors.begin(), req_tensors.end(), name) != req_tensors.end();
            };

            // Cold reset across all pipeline stages
            reasoning_.reset_kv_cache();
            responding_.reset();
            cached_tokens.clear();
            if (comm_) comm_->reset_traffic_stats();
#ifdef OPENGP_ENABLE_DIAGNOSTICS
            wire_tap_.set_active_case(case_id);
            wire_tap_.reset_counters();
#endif

            std::vector<float> H_0;
            if (!perception_.embed_tokens(ids, H_0)) {
                conn.send_json(500, "Internal Server Error", make_error_json("embed_tokens failed", "server_error"));
                return;
            }
            const size_t d_model = static_cast<size_t>(reasoning_.get_config().d_model);
            std::vector<float> all_final_hidden(ids.size() * d_model, 0.0f);
            std::vector<float> all_head_boundary;
            if (cfg_.eval.trace_activations) all_head_boundary.resize(ids.size() * d_model, 0.0f);

#ifdef OPENGP_ENABLE_DIAGNOSTICS
            reasoner::DiagnosticCaptureRequest h_dreq;
            reasoner::DiagnosticCaptureResult  h_dres;
            for (const auto & t : req_tensors) {
                if (t.rfind("block_", 0) == 0) h_dreq.global_layers.push_back(std::atoi(t.c_str() + 6));
            }
            for (int l : cfg_.eval.trace_layers) {
                if (std::find(h_dreq.global_layers.begin(), h_dreq.global_layers.end(), l) == h_dreq.global_layers.end()) {
                    h_dreq.global_layers.push_back(l);
                }
            }
            for (int32_t p : positions) h_dreq.batch_positions.push_back(static_cast<size_t>(p));
            h_dreq.enabled = !h_dreq.global_layers.empty();
            if (h_dreq.enabled) reasoning_.set_diagnostic_capture(&h_dreq, &h_dres);
#endif

            bool step_ok = true;
            const size_t max_chunk = 512;
            uint32_t step_counter = 0;

            auto run_chunk = [&](size_t offset, size_t len, uint32_t step_id) -> bool {
                std::vector<float> ch_H(
                    H_0.begin() + static_cast<std::ptrdiff_t>(offset * d_model),
                    H_0.begin() + static_cast<std::ptrdiff_t>((offset + len) * d_model));
                std::vector<int32_t> ch_pos(len);
                for (size_t i = 0; i < len; ++i) ch_pos[i] = static_cast<int32_t>(offset + i);
                DistributedStepResult sres;
                if (!execute_distributed_step(ch_H, ch_pos, len, step_id, sess_hash, inter_dtype, sres)) {
                    return false;
                }
                if (sres.all_hidden.size() != len * d_model) {
                    return false;
                }
                std::memcpy(all_final_hidden.data() + offset * d_model,
                            sres.all_hidden.data(), len * d_model * sizeof(float));
                if (!all_head_boundary.empty() && sres.head_boundary_out.size() == len * d_model) {
                    std::memcpy(all_head_boundary.data() + offset * d_model,
                                sres.head_boundary_out.data(), len * d_model * sizeof(float));
                }
                return true;
            };

            if (exec_mode == "prefill_then_decode" && prefill_n < ids.size()) {
                for (size_t off = 0; off < prefill_n && step_ok; off += max_chunk) {
                    const size_t len = std::min(max_chunk, prefill_n - off);
                    step_ok = run_chunk(off, len, step_counter++);
                }
                for (size_t p = prefill_n; p < ids.size() && step_ok; ++p) {
                    step_ok = run_chunk(p, 1, step_counter++);
                }
            } else {
                for (size_t off = 0; off < ids.size() && step_ok; off += max_chunk) {
                    const size_t len = std::min(max_chunk, ids.size() - off);
                    // Keep step_id=0 on chunk 0 so prefill lossless compression triggers!
                    step_ok = run_chunk(off, len, step_counter++);
                }
            }

#ifdef OPENGP_ENABLE_DIAGNOSTICS
            reasoning_.set_diagnostic_capture(nullptr, nullptr);
#endif
            if (!step_ok) {
                conn.send_json(500, "Internal Server Error",
                               make_error_json("Distributed forced_tokens step failed", "server_error"));
                return;
            }

            const size_t vocab_size = responding_.get_lm_head().get_vocab_size();
            const size_t n_pos      = positions.size();
            const bool save_logits  = wants_tensor("logits") || cfg_.eval.trace_logits;
            std::vector<double> target_logprobs(n_pos, 0.0);
            std::vector<float>  all_logits;
            if (save_logits) all_logits.resize(n_pos * vocab_size);
            std::vector<float>  row_logits;
            double total_nll = 0.0;

            for (size_t idx = 0; idx < n_pos; ++idx) {
                const int32_t p = positions[idx];
                if (p < 0 || static_cast<size_t>(p + 1) >= ids.size()) {
                    conn.send_json(400, "Bad Request", make_error_json("Position out of range"));
                    return;
                }
                const float * h_ptr = all_final_hidden.data() + static_cast<size_t>(p) * d_model;
                if (!responding_.project_logits(h_ptr, row_logits)) {
                    conn.send_json(500, "Internal Server Error", make_error_json("project_logits failed", "server_error"));
                    return;
                }
                const double lp = eval::compute_target_logprob_f64(row_logits.data(), vocab_size, ids[p + 1]);
                target_logprobs[idx] = lp;
                total_nll -= lp;
                if (save_logits) {
                    std::memcpy(all_logits.data() + idx * vocab_size, row_logits.data(), vocab_size * sizeof(float));
                }
            }

            std::string saved_path;
            if (!out_root.empty()) {
                eval::NpzWriter npz;
                npz.add_i32("ids", ids.data(), { ids.size() });
                npz.add_i32("positions", positions.data(), { n_pos });
                npz.add_utf32_scalar("vocab_sha256", manifest_data.vocab_sha256);
                npz.add_f64("target_logprobs", target_logprobs.data(), { n_pos });
                if (wants_tensor("embedding") || cfg_.eval.trace_activations) {
                    std::vector<float> emb(n_pos * d_model);
                    for (size_t idx = 0; idx < n_pos; ++idx) {
                        std::memcpy(emb.data() + idx * d_model,
                                    H_0.data() + static_cast<size_t>(positions[idx]) * d_model,
                                    d_model * sizeof(float));
                    }
                    npz.add_f32("embedding", emb.data(), { n_pos, d_model });
                }
                if (wants_tensor("final_norm") || cfg_.eval.trace_activations) {
                    std::vector<float> fn(n_pos * d_model);
                    for (size_t idx = 0; idx < n_pos; ++idx) {
                        std::memcpy(fn.data() + idx * d_model,
                                    all_final_hidden.data() + static_cast<size_t>(positions[idx]) * d_model,
                                    d_model * sizeof(float));
                    }
                    npz.add_f32("final_norm", fn.data(), { n_pos, d_model });
                }
                if (!all_head_boundary.empty()) {
                    std::vector<float> bnd(n_pos * d_model);
                    for (size_t idx = 0; idx < n_pos; ++idx) {
                        std::memcpy(bnd.data() + idx * d_model,
                                    all_head_boundary.data() + static_cast<size_t>(positions[idx]) * d_model,
                                    d_model * sizeof(float));
                    }
                    npz.add_f32("boundary_out_L" + std::to_string(stage_.layer_end),
                                bnd.data(), { n_pos, d_model });
                }
#ifdef OPENGP_ENABLE_DIAGNOSTICS
                for (const auto & kv : h_dres.layer_outputs) {
                    if (kv.second.size() == n_pos * d_model) {
                        npz.add_f32("block_" + std::to_string(kv.first), kv.second.data(), { n_pos, d_model });
                    }
                }
#endif
                if (save_logits) {
                    npz.add_f32("logits", all_logits.data(), { n_pos, vocab_size });
                }
                saved_path = out_root + "/" + suite_name + "/" + case_id + ".npz";
                if (!npz.save(saved_path)) {
                    conn.send_json(500, "Internal Server Error", make_error_json("Failed to save NPZ", "server_error"));
                    return;
                }
            }

            CommTrafficStats tstats = comm_ ? comm_->get_traffic_stats() : CommTrafficStats{};
            JsonValue resp = JsonValue::object();
            resp.set("ok", JsonValue::from_bool(true));
            resp.set("case_id", JsonValue::from_string(case_id));
            resp.set("n_positions", JsonValue::from_int(static_cast<int64_t>(n_pos)));
            resp.set("nll", JsonValue::from_double(total_nll));
            resp.set("vocab_sha256", JsonValue::from_string(manifest_data.vocab_sha256));
            resp.set("tx_bytes", JsonValue::from_int(static_cast<int64_t>(tstats.tx_bytes)));
            resp.set("rx_bytes", JsonValue::from_int(static_cast<int64_t>(tstats.rx_bytes)));
            resp.set("tx_packets", JsonValue::from_int(static_cast<int64_t>(tstats.tx_packets)));
            resp.set("rx_packets", JsonValue::from_int(static_cast<int64_t>(tstats.rx_packets)));
#ifdef OPENGP_ENABLE_DIAGNOSTICS
            resp.set("wire_tapped_sends", JsonValue::from_int(static_cast<int64_t>(wire_tap_.send_count())));
            resp.set("wire_compressed_sends", JsonValue::from_int(static_cast<int64_t>(wire_tap_.compressed_send_count())));
#endif
            if (!saved_path.empty()) resp.set("trace_path", JsonValue::from_string(saved_path));
            JsonValue lps = JsonValue::array();
            for (double lp : target_logprobs) lps.push_back(JsonValue::from_double(lp));
            resp.set("target_logprobs", std::move(lps));
            conn.send_json(200, "OK", resp.dump());
            return;
        }

        if (hreq.method == "GET" && (hreq.path == "/v1/models" || hreq.path == "/models")) {
            JsonValue m = JsonValue::object();
            m.set("id", JsonValue::from_string(popts.model_id));
            m.set("object", JsonValue::from_string("model"));
            m.set("created", JsonValue::from_int(unix_now()));
            m.set("owned_by", JsonValue::from_string("opengp"));

            JsonValue data = JsonValue::array();
            data.push_back(std::move(m));

            JsonValue root = JsonValue::object();
            root.set("object", JsonValue::from_string("list"));
            root.set("data", std::move(data));
            conn.send_json(200, "OK", root.dump());
            return;
        }

        if (hreq.method != "POST" || (hreq.path != "/v1/chat/completions" && hreq.path != "/chat/completions")) {
            conn.send_json(404, "Not Found", make_error_json("Unknown endpoint: " + hreq.path));
            return;
        }

        JsonValue body;
        std::string parse_err;
        if (!JsonValue::parse(hreq.body, body, parse_err) || !body.is_object()) {
            conn.send_json(400, "Bad Request", make_error_json("Invalid JSON body: " + parse_err));
            return;
        }

        std::vector<perception::ChatMessage> messages;
        std::string msg_err;
        if (!extract_messages(body, messages, msg_err)) {
            conn.send_json(400, "Bad Request", make_error_json(msg_err));
            return;
        }

        responder::SamplerConfig sc = default_sampler;
        if (const auto * v = body.find("temperature"); v && v->is_number())       sc.temperature    = static_cast<float>(v->as_double());
        if (const auto * v = body.find("top_p");       v && v->is_number())       sc.top_p          = static_cast<float>(v->as_double());
        if (const auto * v = body.find("top_k");       v && v->is_number())       sc.top_k          = static_cast<int>(v->as_int());
        if (const auto * v = body.find("min_p");       v && v->is_number())       sc.min_p          = static_cast<float>(v->as_double());
        if (const auto * v = body.find("repeat_penalty"); v && v->is_number())    sc.repeat_penalty = static_cast<float>(v->as_double());
        if (const auto * v = body.find("repetition_penalty"); v && v->is_number()) sc.repeat_penalty = static_cast<float>(v->as_double());
        if (const auto * v = body.find("seed");        v && v->is_number())       sc.seed           = static_cast<uint32_t>(v->as_int());
        responding_.set_sampler_config(sc);

        size_t max_tokens = default_max;
        if (const auto * v = body.find("max_completion_tokens"); v && v->is_number()) {
            max_tokens = static_cast<size_t>(std::max<int64_t>(1, v->as_int()));
        } else if (const auto * v = body.find("max_tokens"); v && v->is_number()) {
            max_tokens = static_cast<size_t>(std::max<int64_t>(1, v->as_int()));
        }

        bool stream = false;
        if (const auto * v = body.find("stream"); v && v->is_bool()) {
            stream = v->as_bool();
        }

        std::vector<std::string> stop_seqs;
        if (const auto * v = body.find("stop")) {
            if (v->is_string() && !v->as_string().empty()) {
                stop_seqs.push_back(v->as_string());
            } else if (v->is_array()) {
                for (const auto & s : v->as_array()) {
                    if (s.is_string() && !s.as_string().empty()) stop_seqs.push_back(s.as_string());
                }
            }
        }
        if (perception_.get_config().chat_template.find("__ASSISTANT__:") != std::string::npos) {
            stop_seqs.push_back("\n__USER__:");
            stop_seqs.push_back("__USER__:");
            stop_seqs.push_back("\n__SYSTEM__:");
        }
        size_t max_stop_len = 0;
        for (const auto & s : stop_seqs) max_stop_len = std::max(max_stop_len, s.size());

        bool enable_thinking = popts.enable_thinking;
        if (const auto * v = body.find("enable_thinking"); v && v->is_bool()) {
            enable_thinking = v->as_bool();
        } else if (const auto * kw = body.find("chat_template_kwargs"); kw && kw->is_object()) {
            if (const auto * et = kw->find("enable_thinking"); et && et->is_bool()) {
                enable_thinking = et->as_bool();
            }
        }

        perception::PerceptionOutput p_out;
        if (!perception_.process_messages(messages, p_out, enable_thinking) || p_out.n_tokens == 0) {
            conn.send_json(500, "Internal Server Error", make_error_json("Perception pipeline failed", "server_error"));
            return;
        }

        if (p_out.n_tokens >= effective_ctx) {
            conn.send_json(400, "Bad Request",
                           make_error_json("Prompt length (" + std::to_string(p_out.n_tokens) +
                                           ") exceeds effective context (" + std::to_string(effective_ctx) + ")"));
            return;
        }

        // Distributed KV Cache Prefix Reuse (disabled when --no-prefix-cache is set)
        size_t prefix_len = 0;
        if (cfg_.eval.prefix_cache_enabled) {
            const size_t max_reusable = (p_out.n_tokens > 1) ? (p_out.n_tokens - 1) : 0;
            while (prefix_len < max_reusable && prefix_len < cached_tokens.size() &&
                   cached_tokens[prefix_len] == p_out.token_ids[prefix_len]) {
                ++prefix_len;
            }
            if (reasoning_.get_config().is_hybrid_ssm()) {
                const size_t n_past = reasoning_.get_kv_cache().get_n_past();
                if (prefix_len < n_past) {
                    if (reasoning_.has_recurrent_checkpoint() &&
                        reasoning_.recurrent_checkpoint_pos() > 0 &&
                        prefix_len >= reasoning_.recurrent_checkpoint_pos()) {
                        prefix_len = reasoning_.recurrent_checkpoint_pos();
                    } else {
                        prefix_len = 0;
                    }
                }
            }
        }

        if (prefix_len == 0) {
            reasoning_.reset_kv_cache();
        } else if (prefix_len < reasoning_.get_kv_cache().get_n_past()) {
            reasoning_.truncate_kv_cache(prefix_len);
        }
        responding_.reset();
        if (comm_) {
        comm_->reset_traffic_stats();
        if (session_fd_cfg_.peer_ping_enabled && comm_->supports_peer_monitor() &&
            !stage_.next_node_id.empty() && stage_.next_node_id != self_node_id_) {
            comm_->start_peer_monitor(stage_.next_node_id, session_fd_cfg_.peer_ping_interval_ms,
                                      session_fd_cfg_.peer_ping_timeout_ms);
        }
    }

        const size_t d_model      = static_cast<size_t>(reasoning_.get_config().d_model);
        const size_t delta_tokens = p_out.n_tokens - prefix_len;
        std::vector<float> delta_H(
            p_out.H_0.begin() + static_cast<std::ptrdiff_t>(prefix_len * d_model),
            p_out.H_0.end());
        std::vector<int32_t> delta_pos(
            p_out.pos_ids.begin() + static_cast<std::ptrdiff_t>(prefix_len),
            p_out.pos_ids.end());

        const std::string comp_id = "chatcmpl-opengp-" + std::to_string(++req_seq);
        const int64_t     created = unix_now();

        if (stream) {
            if (!conn.begin_sse()) {
                return;
            }
            if (!conn.send_sse_data(make_chunk_json(comp_id, created, popts.model_id, "assistant", "", ""))) {
                return;
            }
        }

        std::atomic<bool> pp_done{false};
        std::thread pp_keepalive_thread;
        if (stream) {
            pp_keepalive_thread = std::thread([&]() {
                int elapsed_ms = 0;
                while (!pp_done.load() && !stop_requested_.load()) {
                    ::poll(nullptr, 0, 200);
                    elapsed_ms += 200;
                    if (elapsed_ms >= 5000 && !pp_done.load() && !stop_requested_.load()) {
                        elapsed_ms = 0;
                        if (!conn.send_sse_comment("keepalive")) {
                            break;
                        }
                    }
                }
            });
        }

        auto t_pp_start = std::chrono::high_resolution_clock::now();
        DistributedStepResult step_res;
        const bool pp_ok = execute_distributed_step(delta_H, delta_pos, delta_tokens, 0,
                                                    sess_hash, inter_dtype, step_res);
        pp_done.store(true);
        if (pp_keepalive_thread.joinable()) {
            pp_keepalive_thread.join();
        }
        if (!pp_ok) {
            cached_tokens.clear();
            if (stream) {
                conn.send_sse_data(make_error_json("Distributed prefill failed", "server_error"));
                conn.send_sse_data("[DONE]");
            } else {
                conn.send_json(500, "Internal Server Error",
                               make_error_json("Distributed prefill failed", "server_error"));
            }
            return;
        }
        cached_tokens = p_out.token_ids;
        if (reasoning_.get_config().is_hybrid_ssm()) {
            reasoning_.save_recurrent_checkpoint();
        }
        auto t_pp_end = std::chrono::high_resolution_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(t_pp_end - t_pp_start).count();
        const CommTrafficStats pp_net = comm_ ? comm_->get_traffic_stats() : CommTrafficStats{};

        std::vector<int32_t> recent_tokens = p_out.token_ids;
        std::vector<float>   next_emb(d_model);

        const bool parse_think =
            perception::PromptTemplate::supports_thinking(perception_.get_config()) && enable_thinking;
        const bool starts_in_think =
            perception::PromptTemplate::prefills_think_tag(perception_.get_config(), enable_thinking);
        server::ThinkParser think_parser(parse_think, starts_in_think);

        std::string full_reasoning;
        std::string full_reply;

        std::string pending;
        std::string finish_reason = "length";
        size_t      gen_tokens    = 0;
        bool        client_alive  = true;

        auto dispatch_parsed = [&](const std::string & r_delta, const std::string & c_delta) {
            if (!r_delta.empty()) {
                full_reasoning += r_delta;
                if (stream && client_alive) {
                    if (!conn.send_sse_data(make_chunk_json(comp_id, created, popts.model_id, "", "", "", r_delta))) {
                        client_alive = false;
                    }
                }
            }
            if (!c_delta.empty()) {
                full_reply += c_delta;
                if (stream && client_alive) {
                    if (!conn.send_sse_data(make_chunk_json(comp_id, created, popts.model_id, "", c_delta, ""))) {
                        client_alive = false;
                    }
                }
            }
        };

        auto emit_text = [&](const std::string & text) {
            if (text.empty()) return;
            std::string r_delta, c_delta;
            think_parser.feed(text, r_delta, c_delta);
            dispatch_parsed(r_delta, c_delta);
        };

        auto t_dec_start = std::chrono::high_resolution_clock::now();

        for (size_t step = 0; step < max_tokens && client_alive && !stop_requested_.load(); ++step) {
            int32_t next_id = step_res.has_sampled_token
                                  ? step_res.sampled_token
                                  : responding_.sample_next(step_res.last_hidden.data(), recent_tokens);
            if (next_id < 0 || responding_.is_stop_token(next_id)) {
                finish_reason = "stop";
                break;
            }

            std::string piece = responding_.decode_token(next_id);
            recent_tokens.push_back(next_id);
            ++gen_tokens;

            if (stop_seqs.empty()) {
                emit_text(piece);
            } else {
                pending += piece;
                size_t earliest = std::string::npos;
                for (const auto & s : stop_seqs) {
                    size_t p = pending.find(s);
                    if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                        earliest = p;
                    }
                }
                if (earliest != std::string::npos) {
                    emit_text(pending.substr(0, earliest));
                    pending.clear();
                    finish_reason = "stop";
                    break;
                }
                if (pending.size() >= max_stop_len) {
                    size_t safe = pending.size() - (max_stop_len - 1);
                    emit_text(pending.substr(0, safe));
                    pending.erase(0, safe);
                }
            }

            if (gen_tokens >= max_tokens) {
                finish_reason = "length";
                break;
            }
            if (reasoning_.get_kv_cache().get_n_past() >= effective_ctx) {
                finish_reason = "length";
                break;
            }

            if (!perception_.embed_token(next_id, next_emb.data())) {
                finish_reason = "stop";
                break;
            }
            std::vector<int32_t> pos = { static_cast<int32_t>(reasoning_.get_kv_cache().get_n_past()) };
            if (!execute_distributed_step(next_emb, pos, 1, static_cast<uint32_t>(step + 1),
                                          sess_hash, inter_dtype, step_res)) {
                finish_reason = "network_error";
                cached_tokens.clear();
                break;
            }
            cached_tokens.push_back(next_id);
        }

        if (!client_alive || finish_reason == "network_error") {
            cached_tokens.clear();
        }

        std::string tail = responding_.flush();
        if (client_alive) {
            if (!stop_seqs.empty()) {
                pending += tail;
                size_t earliest = std::string::npos;
                for (const auto & s : stop_seqs) {
                    size_t p = pending.find(s);
                    if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                        earliest = p;
                    }
                }
                if (earliest != std::string::npos) {
                    emit_text(pending.substr(0, earliest));
                    finish_reason = "stop";
                } else {
                    emit_text(pending);
                }
            } else {
                emit_text(tail);
            }
            std::string r_tail, c_tail;
            think_parser.flush(r_tail, c_tail);
            dispatch_parsed(r_tail, c_tail);
        }

        auto t_dec_end = std::chrono::high_resolution_clock::now();
        double dec_ms  = std::chrono::duration<double, std::milli>(t_dec_end - t_dec_start).count();
        const CommTrafficStats tot_net = comm_ ? comm_->get_traffic_stats() : CommTrafficStats{};
        double pp_tps  = (pp_ms > 0.0) ? (delta_tokens * 1000.0 / pp_ms) : 0.0;
        double dec_tps = (dec_ms > 0.0) ? (gen_tokens * 1000.0 / dec_ms) : 0.0;

        std::cout << "[Req #" << req_seq << "] msgs=" << messages.size()
                  << " | prompt=" << p_out.n_tokens
                  << " (reused=" << prefix_len << ", prefill=" << delta_tokens
                  << " @ " << std::fixed << std::setprecision(1) << pp_tps << " tok/s)"
                  << " | gen=" << gen_tokens << " @ " << std::setprecision(2) << dec_tps << " tok/s"
                  << " | stop=" << finish_reason
                  << " | Net TX=" << format_bytes(tot_net.tx_bytes)
                  << " (" << tot_net.tx_packets << " pkts, prefill=" << format_bytes(pp_net.tx_bytes) << ")"
                  << ", RX=" << format_bytes(tot_net.rx_bytes) << "\n" << std::flush;

        if (stream) {
            if (client_alive) {
                conn.send_sse_data(make_chunk_json(comp_id, created, popts.model_id, "", "", finish_reason));
                conn.send_sse_data("[DONE]");
            }
        } else {
            conn.send_json(200, "OK",
                           make_completion_json(comp_id, created, popts.model_id, full_reply, finish_reason,
                                                static_cast<int64_t>(p_out.n_tokens),
                                                static_cast<int64_t>(gen_tokens),
                                                full_reasoning));
        }
    };

    http_srv.listen_and_serve(handle_request, stop_requested_);
    std::cout << "\n[Distributed Server] Shutting down cleanly...\n";

    hb_stop = true;
    hb_thread.join();

    JsonValue unload = JsonValue::object();
    unload.set("type", JsonValue::from_string("UNLOAD_STAGE"));
    unload.set("request_id", JsonValue::from_string("head-unload"));
    unload.set("session_id", JsonValue::from_string(stage_.session_id));
    ws_.send_text(unload.dump());
    ::poll(nullptr, 0, 100);
    return 0;
}

} // namespace distributed
} // namespace opengp
