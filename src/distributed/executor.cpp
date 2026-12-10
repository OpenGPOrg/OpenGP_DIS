#include "distributed/executor.h"

#include <chrono>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <poll.h>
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

} // namespace

DistributedExecutor::~DistributedExecutor() {
    stop_worker_data_thread();
    if (comm_) comm_->close_all();
    ws_.close();
}

bool DistributedExecutor::init_and_register(const ExecutorConfig & cfg) {
    cfg_ = cfg;

    models_map_ = scan_models_dir(cfg_.node.models_dir);
    hw_ = probe_hardware(parse_device_pref(cfg_.node.device), cfg_.node.gpu_id, cfg_.node.threads);

    std::cout << "[Executor] Hardware : " << hw_.backend_kind << " | " << hw_.device_name << "\n"
              << "[Executor] Memory   : free_vram=" << (hw_.free_vram_bytes / (1024 * 1024))
              << " MB, free_ram=" << (hw_.free_ram_bytes / (1024 * 1024))
              << " MB, contrib=" << static_cast<int>(cfg_.node.vram_contribution_pct * 100) << "%\n"
              << "[Executor] Models   : " << models_map_.size() << " GGUF file(s) in '"
              << cfg_.node.models_dir << "'\n";

    std::string comm_err;
    comm_ = create_communicator(cfg_.communicator, comm_err);
    if (!comm_) {
        std::fprintf(stderr, "[-] Executor: %s\n", comm_err.c_str());
        return false;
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

    std::string ep = cfg_.communicator.advertise_host + ":" + std::to_string(cfg_.communicator.listen_port);
    JsonValue reg = JsonValue::object();
    reg.set("type", JsonValue::from_string("REGISTER"));
    if (!self_node_id_.empty()) {
        reg.set("node_id", JsonValue::from_string(self_node_id_));
    }
    reg.set("listen_endpoint", JsonValue::from_string(ep));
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
    std::cout << "[Executor] Registered as node_id='" << self_node_id_ << "' (P2P listen="
              << cfg_.communicator.listen_host << ":" << cfg_.communicator.listen_port
              << ", advertise=" << ep << ", wire=" << cfg_.communicator.activation_dtype << ")\n";

    if (!comm_->init(cfg_.communicator, self_node_id_)) {
        std::fprintf(stderr, "[-] Failed to initialize communicator\n");
        return false;
    }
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

void DistributedExecutor::handle_assign_stage(const JsonValue & msg) {
    stop_worker_data_thread();
    std::lock_guard<std::mutex> lk(engine_mu_);

    std::string req_id   = jstr(msg, "request_id");
    std::string model_id = jstr(msg, "model_id");

    JsonValue resp = JsonValue::object();
    resp.set("type", JsonValue::from_string("STAGE_READY"));
    resp.set("request_id", JsonValue::from_string(req_id));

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
    if (!comm_->prepare_links(st.prev_node_id, st.next_node_id, st.head_node_id)) {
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

    if (!reasoning_.initialize(st.model_path, r_opts)) {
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
        p3_opts.lm_head_device = parse_lm_head_dev(cfg_.node.lm_head_device);
        p3_opts.gpu_device_id  = cfg_.node.gpu_id;
        p3_opts.n_threads      = cfg_.node.threads;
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
        stage_loaded_ = false;
        if (comm_) comm_->reset_links();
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

void DistributedExecutor::worker_data_loop() {
    const WireDtype inter_dtype = parse_wire_dtype(cfg_.communicator.activation_dtype);
    const WireDtype final_dtype = parse_wire_dtype(cfg_.communicator.final_hidden_dtype);

    std::cout << "[Worker] Ready for P2P activations from '" << stage_.prev_node_id
              << "' -> forwarding to '"
              << (stage_.is_tail ? stage_.head_node_id : stage_.next_node_id) << "'\n";

    while (!data_stop_ && !stop_requested_) {
        WireActivationMsg in_msg;
        if (!comm_->recv_packet(stage_.prev_node_id, in_msg, 200)) {
            continue;
        }

        reasoner::ActivationPacket pkt_in;
        if (!decode_activation_packet(in_msg, pkt_in)) {
            std::fprintf(stderr, "[-] Worker: failed to decode incoming WireActivationMsg\n");
            continue;
        }

        reasoner::ActivationPacket pkt_out;
        {
            std::lock_guard<std::mutex> lk(engine_mu_);
            if (!stage_loaded_ || in_msg.session_id != hash_session_id(stage_.session_id)) {
                std::fprintf(stderr, "[-] Worker: session mismatch or stage unloaded\n");
                continue;
            }
            if (!reasoning_.forward_packet(pkt_in, pkt_out)) {
                std::fprintf(stderr, "[-] Worker: ReasoningEngine::forward_packet failed\n");
                break;
            }
        }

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
                break;
            }
        } else {
            WireActivationMsg out_msg = encode_activation_packet(
                pkt_out, in_msg.session_id, in_msg.step_id, inter_dtype);
            if (!comm_->send_packet(stage_.next_node_id, out_msg)) {
                std::fprintf(stderr, "[-] Worker: failed to send activation to '%s'\n",
                             stage_.next_node_id.c_str());
                break;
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
    const WireDtype inter_dtype = parse_wire_dtype(cfg_.communicator.activation_dtype);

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
        if (!comm_->recv_packet(stage_.prev_node_id, final_msg, cfg_.communicator.io_timeout_ms)) {
            std::fprintf(stderr, "[-] Head: recv_packet from tail '%s' timed out\n",
                         stage_.prev_node_id.c_str());
            return false;
        }
        return decode_final_hidden(final_msg, out_last_hidden);
    };

    std::cout << "=================================================================\n"
              << "[Pipeline] Session=" << stage_.session_id
              << " | Effective ctx=" << effective_ctx
              << " | Wire=" << cfg_.communicator.activation_dtype << "\n"
              << "Prompt: \"" << popts.prompt << "\"\n\n" << std::flush;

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

} // namespace distributed
} // namespace opengp
