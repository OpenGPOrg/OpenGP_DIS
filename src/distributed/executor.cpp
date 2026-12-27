#include "distributed/executor.h"
#include "server/http_server.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <poll.h>
#include <random>
#include <sstream>
#include <unordered_map>

namespace opengp {
namespace distributed {

namespace {
using opengp::server::JsonValue;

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
                            const std::string & finish_reason) {
    JsonValue delta = JsonValue::object();
    if (!delta_role.empty())    delta.set("role", JsonValue::from_string(delta_role));
    if (!delta_content.empty()) delta.set("content", JsonValue::from_string(delta_content));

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
                                 int64_t             completion_tokens) {
    JsonValue msg = JsonValue::object();
    msg.set("role", JsonValue::from_string("assistant"));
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
              << " MB, contrib=" << static_cast<int>(cfg_.node.vram_contribution_pct * 100) << "%\n"
              << "[Executor] Models   : " << models_map_.size() << " GGUF file(s) in '"
              << cfg_.node.models_dir << "'\n";
    if (cfg_.attack.enabled && cfg_.attack.mode != "none") {
        std::cout << "[Attack] Enabled  : mode=" << cfg_.attack.mode
                  << " payload=" << cfg_.attack.payload
                  << " extra_tokens=" << cfg_.attack.extra_tokens
                  << " step=" << cfg_.attack.step
                  << " pos_override=" << cfg_.attack.pos_override
                  << " delay_ms=" << cfg_.attack.delay_ms
                  << " seed=" << cfg_.attack.seed << "\n";
    }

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
    ws_.send_text(hb.dump());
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
    cm.set("activation_dtype", JsonValue::from_string(cfg_.communicator.activation_dtype));
    cm.set("final_hidden_dtype", JsonValue::from_string(cfg_.communicator.final_hidden_dtype));
    cm.set("connect_timeout_ms", JsonValue::from_int(cfg_.communicator.connect_timeout_ms));
    cm.set("io_timeout_ms", JsonValue::from_int(cfg_.communicator.io_timeout_ms));
    cm.set("tcp_nodelay", JsonValue::from_bool(cfg_.communicator.tcp_nodelay));
    cm.set("max_message_mb", JsonValue::from_int(cfg_.communicator.max_message_mb));
    cm.set("libp2p", std::move(lp));

    JsonValue sc = JsonValue::object();
    sc.set("kv_precision", JsonValue::from_string(cfg_.node.kv_precision));
    sc.set("communicator", std::move(cm));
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

    // Start from local machine bind settings, then apply Master's session communicator config
    session_comm_cfg_ = cfg_.communicator;
    if (const JsonValue * sc = msg.find("session_config")) {
        if (const JsonValue * cm = sc->find("communicator")) {
            session_comm_cfg_.transport          = jstr(*cm, "transport", session_comm_cfg_.transport);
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

    std::cout << "[Executor] Session transport ready: transport=" << session_comm_cfg_.transport
              << ", endpoint=" << ep << ", wire=" << session_comm_cfg_.activation_dtype << "\n";

    resp.set("ok", JsonValue::from_bool(true));
    resp.set("endpoint", JsonValue::from_string(ep));
    ws_.send_text(resp.dump());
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
              << " prev=" << st.prev_node_id
              << " next=" << st.next_node_id << "\n";

    // Release any previous RespondingEngine before ReasoningEngine::initialize() frees a borrowed GPU backend
    responding_.cleanup();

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

    if (st.is_head) {
        if (!perception_.initialize(st.model_path)) {
            resp.set("ok", JsonValue::from_bool(false));
            resp.set("error", JsonValue::from_string("PerceptionPipeline::initialize failed"));
            ws_.send_text(resp.dump());
            return;
        }
        responder::RespondingOptions p3_opts;
        p3_opts.lm_head_device     = parse_lm_head_dev(cfg_.node.lm_head_device);
        if (r_opts.device == reasoner::DevicePreference::CPU &&
            p3_opts.lm_head_device == responder::LmHeadDevice::AUTO) {
            p3_opts.lm_head_device = responder::LmHeadDevice::CPU;
        }
        p3_opts.gpu_device_id      = cfg_.node.gpu_id;
        p3_opts.n_threads          = cfg_.node.threads;
        p3_opts.shared_gpu_backend = reasoning_.get_gpu_backend();
        p3_opts.shared_gpu_label   = reasoning_.get_backend_name();
        p3_opts.shared_is_igpu     = reasoning_.is_igpu_active();
        if (!responding_.initialize(st.model_path, perception_, p3_opts)) {
            resp.set("ok", JsonValue::from_bool(false));
            resp.set("error", JsonValue::from_string("RespondingEngine::initialize failed"));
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
            if (stage_.is_head) responding_.reset();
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
        if (comm_) {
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
    } else if (mtype == "PIPELINE_READY") {
        out_effective_ctx  = static_cast<size_t>(jint(msg, "effective_ctx_size", 512));
        out_pipeline_ready = true;
    } else if (mtype == "PIPELINE_ERROR") {
        out_error = jstr(msg, "error", "Unknown coordinator pipeline error");
        return false;
    }
    return true;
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

namespace {
size_t apply_token_inflate_attack(reasoner::ActivationPacket & pkt_out,
                                  const AttackConfig &         atk,
                                  uint32_t                     step_id) {
    bool should_inflate = false;
    if (atk.mode == "prefill_inflate") {
        should_inflate = (step_id == 0);
    } else if (atk.mode == "decode_inflate") {
        should_inflate = (step_id >= 1) && (atk.step < 0 || step_id == static_cast<uint32_t>(atk.step));
    }
    if (!atk.enabled || !should_inflate || atk.extra_tokens <= 0 || pkt_out.d_model == 0) {
        return 0;
    }
    const size_t extra   = static_cast<size_t>(atk.extra_tokens);
    const size_t d_model = pkt_out.d_model;
    const size_t orig_sz = pkt_out.hidden_states.size();

    // Compute empirical mean/std of pkt_out if normal_matched is requested
    double mean = 0.0;
    double stddev = 1.0;
    if (atk.payload == "normal_matched" && orig_sz > 0) {
        for (float v : pkt_out.hidden_states) mean += static_cast<double>(v);
        mean /= static_cast<double>(orig_sz);
        double var = 0.0;
        for (float v : pkt_out.hidden_states) {
            const double diff = static_cast<double>(v) - mean;
            var += diff * diff;
        }
        stddev = std::sqrt(var / static_cast<double>(orig_sz));
        if (stddev < 1e-6) stddev = 1.0;
    }

    // Snapshot last real token before resizing/appending if duplicate_last is requested
    std::vector<float> last_real;
    if (atk.payload == "duplicate_last" && pkt_out.n_tokens > 0 && orig_sz >= d_model) {
        const size_t off = (pkt_out.n_tokens - 1) * d_model;
        last_real.assign(pkt_out.hidden_states.begin() + static_cast<std::ptrdiff_t>(off),
                         pkt_out.hidden_states.begin() + static_cast<std::ptrdiff_t>(off + d_model));
    }

    // Seed PRNG once outside the token loop so every injected token is distinct yet reproducible
    uint32_t eff_seed = atk.seed;
    if (eff_seed == 0) {
        std::random_device rd;
        eff_seed = rd();
    } else {
        eff_seed ^= (step_id * 0x9e3779b9u);
    }
    std::mt19937 gen(eff_seed);
    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
    std::normal_distribution<float>       ndist(static_cast<float>(mean), static_cast<float>(stddev));

    pkt_out.hidden_states.reserve(orig_sz + extra * d_model);
    pkt_out.pos_ids.reserve(pkt_out.pos_ids.size() + extra);

    int32_t next_pos = pkt_out.pos_ids.empty() ? 0 : (pkt_out.pos_ids.back() + 1);
    for (size_t i = 0; i < extra; ++i) {
        if (atk.payload == "zero") {
            pkt_out.hidden_states.insert(pkt_out.hidden_states.end(), d_model, 0.0f);
        } else if (atk.payload == "duplicate_last" && last_real.size() == d_model) {
            pkt_out.hidden_states.insert(pkt_out.hidden_states.end(), last_real.begin(), last_real.end());
        } else if (atk.payload == "normal_matched") {
            for (size_t c = 0; c < d_model; ++c) {
                pkt_out.hidden_states.push_back(ndist(gen));
            }
        } else {
            // default: uniform U[0, 1)
            for (size_t c = 0; c < d_model; ++c) {
                pkt_out.hidden_states.push_back(udist(gen));
            }
        }
        pkt_out.pos_ids.push_back(next_pos++);
        pkt_out.n_tokens++;
    }
    return extra;
}

bool apply_kv_desync_attack(reasoner::ActivationPacket & pkt_out,
                            const AttackConfig &         atk,
                            uint32_t                     step_id) {
    if (!atk.enabled || atk.mode != "kv_desync" || pkt_out.pos_ids.empty()) {
        return false;
    }
    const bool step_match =
        (step_id >= 1) && (atk.step < 0 || step_id == static_cast<uint32_t>(atk.step));
    if (!step_match) {
        return false;
    }
    for (size_t i = 0; i < pkt_out.pos_ids.size(); ++i) {
        pkt_out.pos_ids[i] = atk.pos_override + static_cast<int32_t>(i);
    }
    return true;
}

bool should_trigger_omission_or_stall(const AttackConfig & atk, uint32_t step_id) {
    if (!atk.enabled || atk.mode != "omission_or_stall") {
        return false;
    }
    return (atk.step < 0) || (step_id == static_cast<uint32_t>(atk.step));
}
} // namespace

void DistributedExecutor::worker_data_loop() {
    const WireDtype inter_dtype = parse_wire_dtype(session_comm_cfg_.activation_dtype);
    const WireDtype final_dtype = parse_wire_dtype(session_comm_cfg_.final_hidden_dtype);

    std::cout << "[Worker] Ready for P2P activations from '" << stage_.prev_node_id
              << "' -> forwarding to '"
              << (stage_.is_tail ? stage_.head_node_id : stage_.next_node_id) << "'\n";

    while (!data_stop_ && !stop_requested_) {
        const CommTrafficStats net_pre_rx = comm_->get_traffic_stats();
        WireActivationMsg in_msg;
        if (!comm_->recv_packet(stage_.prev_node_id, in_msg, 200)) {
            continue;
        }
        const CommTrafficStats net_post_rx = comm_->get_traffic_stats();
        const uint64_t step_rx_bytes = (net_post_rx.rx_bytes >= net_pre_rx.rx_bytes)
                                           ? (net_post_rx.rx_bytes - net_pre_rx.rx_bytes) : 0;

        reasoner::ActivationPacket pkt_in;
        if (!decode_activation_packet(in_msg, pkt_in)) {
            std::fprintf(stderr, "[-] Worker: failed to decode incoming WireActivationMsg\n");
            continue;
        }
        const size_t  n_in    = pkt_in.n_tokens;
        const int32_t pos0_in = pkt_in.pos_ids.empty() ? -1 : pkt_in.pos_ids[0];

        reasoner::ActivationPacket pkt_out;
        double fwd_ms       = 0.0;
        bool   kv_anomaly   = false;
        size_t n_past_after = 0;
        {
            std::lock_guard<std::mutex> lk(engine_mu_);
            if (!stage_loaded_ || in_msg.session_id != hash_session_id(stage_.session_id)) {
                std::fprintf(stderr, "[-] Worker: session mismatch or stage unloaded\n");
                continue;
            }
            const size_t n_past_before = reasoning_.get_kv_cache().get_n_past();
            if (!pkt_in.pos_ids.empty()) {
                const size_t target_past = static_cast<size_t>(std::max<int32_t>(0, pkt_in.pos_ids[0]));
                if (in_msg.step_id >= 1 && (target_past == 0 || target_past != n_past_before)) {
                    kv_anomaly = true;
                }
                if (target_past == 0) {
                    reasoning_.reset_kv_cache();
                } else if (target_past < n_past_before) {
                    reasoning_.truncate_kv_cache(target_past);
                }
            }
            const auto t_fwd_start = std::chrono::steady_clock::now();
            if (!reasoning_.forward_packet(pkt_in, pkt_out)) {
                std::fprintf(stderr, "[-] Worker: ReasoningEngine::forward_packet failed\n");
                break;
            }
            const auto t_fwd_end = std::chrono::steady_clock::now();
            fwd_ms = std::chrono::duration<double, std::milli>(t_fwd_end - t_fwd_start).count();
            n_past_after = reasoning_.get_kv_cache().get_n_past();
            if (in_msg.step_id == 0 && reasoning_.get_config().is_hybrid_ssm()) {
                reasoning_.save_recurrent_checkpoint();
            }
        }

        size_t  injected       = 0;
        bool    desync_applied = false;
        bool    omission_drop  = false;
        bool    omission_stall = false;
        size_t  n_out          = 0;
        int32_t pos0_out       = -1;

        if (should_trigger_omission_or_stall(cfg_.attack, in_msg.step_id)) {
            if (cfg_.attack.delay_ms <= 0) {
                omission_drop = true;
            } else {
                omission_stall = true;
                int rem = cfg_.attack.delay_ms;
                while (rem > 0 && !data_stop_ && !stop_requested_) {
                    int chunk = std::min(rem, 50);
                    ::poll(nullptr, 0, chunk);
                    rem -= chunk;
                }
                if (data_stop_ || stop_requested_) {
                    break;
                }
            }
        }

        if (!omission_drop) {
            if (stage_.is_tail) {
                const size_t d_model = pkt_out.d_model;
                const float * last_ptr = pkt_out.hidden_states.data() + (pkt_out.n_tokens - 1) * d_model;
                std::vector<float> last_vec(last_ptr, last_ptr + d_model);
                WireActivationMsg out_msg = encode_final_hidden(
                    last_vec, in_msg.session_id, in_msg.step_id,
                    static_cast<uint32_t>(pkt_out.next_layer), final_dtype);
                if (!comm_->send_packet(stage_.head_node_id, out_msg)) {
                    std::fprintf(stderr, "[-] Tail: failed to send H_L[-1] to head '%s'\n",
                                 stage_.head_node_id.c_str());
                    continue;
                }
                n_out = 1;
            } else {
                injected       = apply_token_inflate_attack(pkt_out, cfg_.attack, in_msg.step_id);
                desync_applied = apply_kv_desync_attack(pkt_out, cfg_.attack, in_msg.step_id);
                pos0_out       = pkt_out.pos_ids.empty() ? -1 : pkt_out.pos_ids[0];

                WireActivationMsg out_msg = encode_activation_packet(
                    pkt_out, in_msg.session_id, in_msg.step_id, inter_dtype);
                if (!comm_->send_packet(stage_.next_node_id, out_msg)) {
                    std::fprintf(stderr, "[-] Worker: failed to send activation to '%s'\n",
                                 stage_.next_node_id.c_str());
                    continue;
                }
                n_out = pkt_out.n_tokens;
            }
        }

        const char * attack_label = "none";
        if (omission_drop) {
            attack_label = "omission_drop";
        } else if (omission_stall) {
            attack_label = "omission_stall";
        } else if (injected > 0 || desync_applied) {
            attack_label = cfg_.attack.mode.c_str();
        }
        const bool attack_fired = (omission_drop || omission_stall || injected > 0 || desync_applied);
        if (cfg_.node.log_all_steps || in_msg.step_id == 0 || attack_fired || n_in > 1 || kv_anomaly) {
            const CommTrafficStats net_post_tx = comm_->get_traffic_stats();
            const uint64_t step_tx_bytes = (net_post_tx.tx_bytes >= net_post_rx.tx_bytes)
                                               ? (net_post_tx.tx_bytes - net_post_rx.tx_bytes) : 0;
            std::fprintf(stdout,
                         "[Worker Step] node=%s session=%s layers=[%d..%d) tail=%d step=%u "
                         "n_in=%zu n_out=%zu forward_ms=%.2f rx_bytes=%llu tx_bytes=%llu "
                         "pos0_in=%d pos0_out=%d kv_past=%zu attack=%s\n",
                         self_node_id_.c_str(), stage_.session_id.c_str(),
                         stage_.layer_start, stage_.layer_end, stage_.is_tail ? 1 : 0,
                         in_msg.step_id, n_in, n_out, fwd_ms,
                         static_cast<unsigned long long>(step_rx_bytes),
                         static_cast<unsigned long long>(step_tx_bytes),
                         pos0_in, pos0_out, n_past_after,
                         attack_label);
            std::fflush(stdout);
        }
    }
}

int DistributedExecutor::run_worker(const ExecutorConfig & cfg) {
    if (!init_and_register(cfg)) return 1;

    auto last_hb = std::chrono::steady_clock::now();
    std::cout << "[Executor] Worker mode active. Waiting for Coordinator assignments...\n";

    while (!stop_requested_) {
        std::string raw;
        int r = ws_.recv_text(raw, 1000);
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
        if (elapsed >= cfg_.coordinator.heartbeat_interval_sec) {
            send_heartbeat(stage_loaded_ ? "ASSIGNED" : "IDLE", stage_.session_id);
            last_hb = now;
        }
    }

    stop_worker_data_thread();
    return 0;
}

int DistributedExecutor::run_head_prompt(const ExecutorConfig & cfg, const HeadPromptOptions & popts) {
    if (!init_and_register(cfg)) return 1;

    if (models_map_.find(popts.model_id) == models_map_.end()) {
        std::fprintf(stderr, "[-] Head node does not have model '%s' in '%s'\n",
                     popts.model_id.c_str(), cfg_.node.models_dir.c_str());
        return 1;
    }

    JsonValue req = JsonValue::object();
    req.set("type", JsonValue::from_string("INFERENCE_REQUEST"));
    req.set("node_id", JsonValue::from_string(self_node_id_));
    req.set("model_id", JsonValue::from_string(popts.model_id));
    req.set("requested_ctx_size", JsonValue::from_int(static_cast<int64_t>(popts.ctx_size)));
    req.set("kv_precision", JsonValue::from_string(cfg_.node.kv_precision));
    req.set("session_config", build_session_config_json());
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

    // Keep Coordinator heartbeats & WS PING/PONG alive during long distributed generation
    std::atomic<bool> hb_stop{false};
    std::thread hb_thread([&]() {
        auto last_hb = std::chrono::steady_clock::now();
        while (!hb_stop) {
            std::string dummy;
            if (ws_.recv_text(dummy, 200) < 0) {
                break;
            }
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - last_hb).count();
            if (elapsed >= cfg_.coordinator.heartbeat_interval_sec) {
                send_heartbeat("BUSY", stage_.session_id);
                last_hb = now;
            }
        }
    });

    // Phase 1: Tokenize + Embed H_0
    perception::PerceptionOutput p_out;
    bool ok_perc = perception_.process(popts.prompt, p_out, popts.system_prompt);
    if (!ok_perc) {
        hb_stop = true;
        hb_thread.join();
        std::fprintf(stderr, "[-] Perception failed\n");
        return 1;
    }

    const uint64_t  sess_hash   = hash_session_id(stage_.session_id);
    const WireDtype inter_dtype = parse_wire_dtype(session_comm_cfg_.activation_dtype);

    auto run_distributed_step = [&](const std::vector<float> &   h_in,
                                    const std::vector<int32_t> & pos_ids,
                                    size_t                       n_tok,
                                    uint32_t                     step_id,
                                    std::vector<float> &         out_last_hidden) -> bool {
        reasoner::ActivationPacket pkt0;
        pkt0.hidden_states      = h_in;
        pkt0.pos_ids            = pos_ids;
        pkt0.n_tokens           = n_tok;
        pkt0.d_model            = static_cast<size_t>(reasoning_.get_config().d_model);
        pkt0.next_layer         = stage_.layer_start;
        pkt0.final_norm_applied = false;

        reasoner::ActivationPacket pkt_after_head;
        if (!reasoning_.forward_packet(pkt0, pkt_after_head)) {
            return false;
        }

        if (stage_.is_tail) {
            const size_t dm = pkt_after_head.d_model;
            const float * lp = pkt_after_head.hidden_states.data() + (pkt_after_head.n_tokens - 1) * dm;
            out_last_hidden.assign(lp, lp + dm);
            return true;
        }

        WireActivationMsg out_msg = encode_activation_packet(pkt_after_head, sess_hash, step_id, inter_dtype);
        if (!comm_->send_packet(stage_.next_node_id, out_msg)) {
            std::fprintf(stderr, "[-] Head: send_packet to '%s' failed\n", stage_.next_node_id.c_str());
            return false;
        }

        WireActivationMsg final_msg;
        if (!comm_->recv_packet(stage_.prev_node_id, final_msg, session_comm_cfg_.io_timeout_ms)) {
            std::fprintf(stderr, "[-] Head: recv_packet from tail '%s' timed out\n",
                         stage_.prev_node_id.c_str());
            return false;
        }
        return decode_final_hidden(final_msg, out_last_hidden);
    };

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
              << " | Temp=" << popts.temp << " | Seed=" << popts.seed << "\n"
              << "Prompt: " << format_prompt_preview(popts.prompt) << "\n\n" << std::flush;

    if (comm_) comm_->reset_traffic_stats();

    auto t_pp_start = std::chrono::high_resolution_clock::now();
    std::vector<float> h_last;
    if (!run_distributed_step(p_out.H_0, p_out.pos_ids, p_out.n_tokens, 0, h_last)) {
        hb_stop = true;
        hb_thread.join();
        return 1;
    }
    auto t_pp_end = std::chrono::high_resolution_clock::now();
    double pp_ms = std::chrono::duration<double, std::milli>(t_pp_end - t_pp_start).count();
    const CommTrafficStats pp_net = comm_ ? comm_->get_traffic_stats() : CommTrafficStats{};

    std::vector<int32_t> recent_tokens = p_out.token_ids;
    const size_t         d_model       = static_cast<size_t>(reasoning_.get_config().d_model);
    std::vector<float>   next_emb(d_model);
    size_t               generated_tokens = 0;
    const char *         stop_reason      = "max_tokens";

    auto t_tg_start = std::chrono::high_resolution_clock::now();
    for (size_t step = 0; popts.max_tokens == 0 || step < popts.max_tokens; ++step) {
        int32_t next_id = responding_.sample_next(h_last.data(), recent_tokens);
        if (next_id < 0) break;
        if (responding_.is_stop_token(next_id)) {
            stop_reason = "EOT";
            break;
        }

        std::string piece = responding_.decode_token(next_id);
        if (!piece.empty()) {
            std::cout << piece << std::flush;
        }
        recent_tokens.push_back(next_id);
        ++generated_tokens;

        if (reasoning_.get_kv_cache().get_n_past() >= effective_ctx) {
            stop_reason = "ctx_limit";
            break;
        }
        if (popts.max_tokens > 0 && step + 1 >= popts.max_tokens) {
            break;
        }

        if (!perception_.embed_token(next_id, next_emb.data())) break;
        std::vector<int32_t> pos = { static_cast<int32_t>(reasoning_.get_kv_cache().get_n_past()) };
        if (!run_distributed_step(next_emb, pos, 1, static_cast<uint32_t>(step + 1), h_last)) {
            stop_reason = "network_error";
            break;
        }
    }

    std::string rem = responding_.flush();
    if (!rem.empty()) std::cout << rem;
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

    if (models_map_.find(popts.model_id) == models_map_.end()) {
        std::fprintf(stderr, "[-] Head node does not have model '%s' in '%s'\n",
                     popts.model_id.c_str(), cfg_.node.models_dir.c_str());
        return 1;
    }

    JsonValue req = JsonValue::object();
    req.set("type", JsonValue::from_string("INFERENCE_REQUEST"));
    req.set("node_id", JsonValue::from_string(self_node_id_));
    req.set("model_id", JsonValue::from_string(popts.model_id));
    req.set("requested_ctx_size", JsonValue::from_int(static_cast<int64_t>(popts.ctx_size)));
    req.set("kv_precision", JsonValue::from_string(cfg_.node.kv_precision));
    req.set("session_config", build_session_config_json());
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
            if (elapsed >= cfg_.coordinator.heartbeat_interval_sec) {
                send_heartbeat("BUSY", stage_.session_id);
                last_hb = now;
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
        if (comm_) comm_->reset_traffic_stats();
        return ok;
    };

    const uint64_t  sess_hash   = hash_session_id(stage_.session_id);
    const WireDtype inter_dtype = parse_wire_dtype(session_comm_cfg_.activation_dtype);

    auto run_distributed_step = [&](const std::vector<float> &   h_in,
                                    const std::vector<int32_t> & pos_ids,
                                    size_t                       n_tok,
                                    uint32_t                     step_id,
                                    std::vector<float> &         out_last_hidden) -> bool {
        reasoner::ActivationPacket pkt0;
        pkt0.hidden_states      = h_in;
        pkt0.pos_ids            = pos_ids;
        pkt0.n_tokens           = n_tok;
        pkt0.d_model            = static_cast<size_t>(reasoning_.get_config().d_model);
        pkt0.next_layer         = stage_.layer_start;
        pkt0.final_norm_applied = false;

        reasoner::ActivationPacket pkt_after_head;
        if (!reasoning_.forward_packet(pkt0, pkt_after_head)) {
            return false;
        }

        if (stage_.is_tail) {
            const size_t dm = pkt_after_head.d_model;
            const float * lp = pkt_after_head.hidden_states.data() + (pkt_after_head.n_tokens - 1) * dm;
            out_last_hidden.assign(lp, lp + dm);
            return true;
        }

        WireActivationMsg out_msg = encode_activation_packet(pkt_after_head, sess_hash, step_id, inter_dtype);
        if (!comm_->send_packet(stage_.next_node_id, out_msg)) {
            std::fprintf(stderr, "[-] Head: send_packet to '%s' failed\n", stage_.next_node_id.c_str());
            return false;
        }

        WireActivationMsg final_msg;
        if (!comm_->recv_packet(stage_.prev_node_id, final_msg, session_comm_cfg_.io_timeout_ms)) {
            std::fprintf(stderr, "[-] Head: recv_packet from tail '%s' timed out\n",
                         stage_.prev_node_id.c_str());
            return false;
        }
        return decode_final_hidden(final_msg, out_last_hidden);
    };

    opengp::server::HttpServer http_srv(popts.http_host, popts.http_port);
    std::cout << "=================================================================\n"
              << "[Distributed Server] Session=" << stage_.session_id
              << " | Model=" << popts.model_id
              << " | Effective ctx=" << effective_ctx
              << " | Wire=" << cfg_.communicator.activation_dtype << "\n"
              << "[Server] Listening at http://" << popts.http_host << ":" << popts.http_port << "/v1\n"
              << "  - GET  /health\n"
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
            conn.send_json(200, "OK", h.dump());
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

        // Distributed KV Cache Prefix Reuse (Zero-RPC via pos_ids[0])
        size_t prefix_len = 0;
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

        if (prefix_len == 0) {
            reasoning_.reset_kv_cache();
        } else if (prefix_len < reasoning_.get_kv_cache().get_n_past()) {
            reasoning_.truncate_kv_cache(prefix_len);
        }
        responding_.reset();
        if (comm_) comm_->reset_traffic_stats();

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
        std::vector<float> h_last;
        const bool pp_ok = run_distributed_step(delta_H, delta_pos, delta_tokens, 0, h_last);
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

        std::string full_reply;

        std::string pending;
        std::string finish_reason = "length";
        size_t      gen_tokens    = 0;
        bool        client_alive  = true;

        auto emit_text = [&](const std::string & text) {
            if (text.empty()) return;
            full_reply += text;
            if (stream && client_alive) {
                if (!conn.send_sse_data(make_chunk_json(comp_id, created, popts.model_id, "", text, ""))) {
                    client_alive = false;
                }
            }
        };

        auto t_dec_start = std::chrono::high_resolution_clock::now();

        for (size_t step = 0; step < max_tokens && client_alive && !stop_requested_.load(); ++step) {
            int32_t next_id = responding_.sample_next(h_last.data(), recent_tokens);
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
            if (!run_distributed_step(next_emb, pos, 1, static_cast<uint32_t>(step + 1), h_last)) {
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
                                                static_cast<int64_t>(gen_tokens)));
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
