#include "common/eval_utils.h"
#include "perception/perception_pipeline.h"
#include "reasoner/reasoner_engine.h"
#include "responder/responder_engine.h"
#include "server/eval_manifest.h"
#include "server/http_server.h"
#include "server/mini_json.h"
#include "server/think_parser.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using opengp::perception::ChatMessage;
using opengp::perception::PerceptionOutput;
using opengp::perception::PerceptionPipeline;
using opengp::reasoner::DevicePreference;
using opengp::reasoner::KVPrecision;
using opengp::reasoner::ReasoningEngine;
using opengp::reasoner::ReasoningOptions;
using opengp::reasoner::ReasoningOutput;
using opengp::reasoner::RopeTypeOverride;
using opengp::responder::LmHeadDevice;
using opengp::responder::RespondingEngine;
using opengp::responder::RespondingOptions;
using opengp::responder::SamplerConfig;
using opengp::server::HttpConnection;
using opengp::server::HttpRequest;
using opengp::server::HttpServer;
using opengp::server::JsonValue;

namespace {

std::atomic<bool> g_stop_server{false};

void signal_handler(int) {
    g_stop_server.store(true);
}

std::string basename_of(const std::string & path) {
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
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

bool extract_messages(const JsonValue & body, std::vector<ChatMessage> & out, std::string & err) {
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

void print_usage(const char * prog) {
    std::cout << "Usage: " << prog << " --model <model.gguf> [options]\n\n"
              << "OpenGP OpenAI-Compatible Inference Server (/v1/chat/completions, /v1/models)\n\n"
              << "Server:\n"
              << "  --model <path>           Path to GGUF model file (required)\n"
              << "  --host <ip>              Bind address (default: 0.0.0.0)\n"
              << "  --port <N>               Listen port (default: 8080)\n"
              << "  --model-name <id>        Model ID advertised in /v1/models (default: filename)\n"
              << "  --max-tokens <N>         Default max completion tokens (default: 512)\n"
              << "  --no-think               Disable thinking tags (<think>\\n\\n</think>) for Qwen3/3.5\n"
              << "  --no-prefix-cache        Disable KV prefix reuse across requests (cold evaluation)\n"
              << "  --trace-dir <dir>        Output directory for /eval/forced_tokens NPZ traces\n\n"
              << "Execution & Memory:\n"
              << "  --device auto|gpu|cpu    Reasoning device preference (default: auto)\n"
              << "  --lm-head auto|gpu|cpu   LM Head placement (default: auto)\n"
              << "  --gpu-id <id>            GPU device index (default: auto)\n"
              << "  --threads <N>            CPU threads (default: 0 = auto)\n"
              << "  --kv-precision <type>    KV cache: f16|f32|q8_0|q4_0 (default: f16)\n"
              << "  --ctx-size <N>           Context window size (default: 4096)\n"
              << "  --vram-util <0.1-0.95>   Max fraction of free VRAM (default: 0.80)\n"
              << "  --rope-type auto|norm|neox  Override RoPE layout (default: auto)\n\n"
              << "Default Sampling:\n"
              << "  --temp <f>               Temperature (default: 0.7)\n"
              << "  --top-k <N>              Top-K cutoff (default: 40)\n"
              << "  --top-p <f>              Top-P nucleus cutoff (default: 0.90)\n"
              << "  --min-p <f>              Min-P cutoff (default: 0.05)\n"
              << "  --repeat-penalty <f>     Repetition penalty (default: 1.10)\n"
              << "  --repeat-last-n <N>      Repetition lookback window (default: 64)\n"
              << "  --seed <N>               PRNG seed (default: 0 = random)\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string       model_path;
    std::string       model_name;
    std::string       host        = "0.0.0.0";
    int               port        = 8080;
    size_t            default_max             = 512;
    bool              default_enable_thinking = true;
    bool              prefix_cache_enabled    = true;
    std::string       trace_dir;
    std::string       kv_prec_str             = "f16";
    ReasoningOptions  r_opts;
    r_opts.ctx_size               = 4096;
    RespondingOptions p3_opts;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };

        if      (arg == "--model")          model_path = need_val("--model");
        else if (arg == "--model-name")     model_name = need_val("--model-name");
        else if (arg == "--host")           host       = need_val("--host");
        else if (arg == "--port")           port       = std::atoi(need_val("--port"));
        else if (arg == "--max-tokens")     default_max = static_cast<size_t>(std::atoll(need_val("--max-tokens")));
        else if (arg == "--gpu-id") {
            int id = std::atoi(need_val("--gpu-id"));
            r_opts.gpu_device_id  = id;
            p3_opts.gpu_device_id = id;
        } else if (arg == "--threads") {
            int t = std::atoi(need_val("--threads"));
            r_opts.n_threads  = t;
            p3_opts.n_threads = t;
        }
        else if (arg == "--ctx-size")       r_opts.ctx_size         = static_cast<size_t>(std::atoll(need_val("--ctx-size")));
        else if (arg == "--vram-util")      r_opts.vram_utilization = static_cast<float>(std::atof(need_val("--vram-util")));
        else if (arg == "--temp")           p3_opts.sampler.temperature    = static_cast<float>(std::atof(need_val("--temp")));
        else if (arg == "--top-k")          p3_opts.sampler.top_k          = std::atoi(need_val("--top-k"));
        else if (arg == "--top-p")          p3_opts.sampler.top_p          = static_cast<float>(std::atof(need_val("--top-p")));
        else if (arg == "--min-p")          p3_opts.sampler.min_p          = static_cast<float>(std::atof(need_val("--min-p")));
        else if (arg == "--repeat-penalty") p3_opts.sampler.repeat_penalty = static_cast<float>(std::atof(need_val("--repeat-penalty")));
        else if (arg == "--repeat-last-n")  p3_opts.sampler.repeat_last_n  = static_cast<size_t>(std::atoll(need_val("--repeat-last-n")));
        else if (arg == "--seed")           p3_opts.sampler.seed           = static_cast<uint32_t>(std::stoul(need_val("--seed")));
        else if (arg == "--no-think")       default_enable_thinking = false;
        else if (arg == "--no-prefix-cache") prefix_cache_enabled = false;
        else if (arg == "--trace-dir")      trace_dir = need_val("--trace-dir");
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else if (arg == "--device") {
            std::string d = need_val("--device");
            if      (d == "auto") r_opts.device = DevicePreference::AUTO;
            else if (d == "gpu")  r_opts.device = DevicePreference::GPU;
            else if (d == "cpu")  r_opts.device = DevicePreference::CPU;
            else { std::fprintf(stderr, "Unknown --device '%s'\n", d.c_str()); return 1; }
        } else if (arg == "--lm-head") {
            std::string d = need_val("--lm-head");
            if      (d == "auto") p3_opts.lm_head_device = LmHeadDevice::AUTO;
            else if (d == "gpu")  p3_opts.lm_head_device = LmHeadDevice::GPU;
            else if (d == "cpu")  p3_opts.lm_head_device = LmHeadDevice::CPU;
            else { std::fprintf(stderr, "Unknown --lm-head '%s'\n", d.c_str()); return 1; }
        } else if (arg == "--kv-precision") {
            std::string p = need_val("--kv-precision");
            kv_prec_str = p;
            if      (p == "f16")  r_opts.kv_precision = KVPrecision::F16;
            else if (p == "f32")  r_opts.kv_precision = KVPrecision::F32;
            else if (p == "q8_0") r_opts.kv_precision = KVPrecision::Q8_0;
            else if (p == "q4_0") r_opts.kv_precision = KVPrecision::Q4_0;
            else { std::fprintf(stderr, "Unknown --kv-precision '%s'\n", p.c_str()); return 1; }
        } else if (arg == "--rope-type") {
            std::string r = need_val("--rope-type");
            if      (r == "auto") r_opts.rope_type = RopeTypeOverride::AUTO;
            else if (r == "norm") r_opts.rope_type = RopeTypeOverride::NORM;
            else if (r == "neox") r_opts.rope_type = RopeTypeOverride::NEOX;
            else { std::fprintf(stderr, "Unknown --rope-type '%s'\n", r.c_str()); return 1; }
        } else if (model_path.empty() && arg[0] != '-') {
            model_path = arg;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    if (model_name.empty()) {
        model_name = basename_of(model_path);
    }

    std::cout << "=================================================================\n";
    std::cout << "         OPENGP OPENAI-COMPATIBLE SERVER (PHASE 1 -> 3)          \n";
    std::cout << "=================================================================\n";
    std::cout << "Model : " << model_path << " (id: " << model_name << ")\n";

    PerceptionPipeline perception;
    if (!perception.initialize(model_path)) {
        std::cerr << "[-] Phase 1 (Perception) initialization failed\n";
        return 1;
    }

    ReasoningEngine reasoning;
    if (!reasoning.initialize(model_path, r_opts)) {
        std::cerr << "[-] Phase 2 (Reasoning) initialization failed\n";
        return 1;
    }

    if (r_opts.device == DevicePreference::CPU && p3_opts.lm_head_device == LmHeadDevice::AUTO) {
        p3_opts.lm_head_device = LmHeadDevice::CPU;
    }
    p3_opts.shared_gpu_backend = reasoning.get_gpu_backend();
    p3_opts.shared_gpu_label   = reasoning.get_backend_name();
    p3_opts.shared_is_igpu     = reasoning.is_igpu_active();
    RespondingEngine responding;
    if (!responding.initialize(model_path, perception, p3_opts)) {
        std::cerr << "[-] Phase 3 (Responding) initialization failed\n";
        return 1;
    }

    reasoning.get_config().print_summary();
    const auto & ws = reasoning.get_weight_store();
    const auto & kv = reasoning.get_kv_cache();
    std::cout << "[Reasoning] Device : " << reasoning.get_backend_name()
              << " (" << ws.get_n_resident_layers() << " resident, "
              << ws.get_n_streamed_layers() << " streamed)"
              << " | KV=" << std::fixed << std::setprecision(2) << (kv.total_bytes() / (1024.0 * 1024.0))
              << " MB (ctx=" << reasoning.get_ctx_size() << ")\n";
    std::cout << "[LM Head]   Device : " << responding.get_lm_head().get_backend_name() << "\n";

    std::signal(SIGINT,  signal_handler);
    std::signal(SIGTERM, signal_handler);

    const SamplerConfig default_sampler = p3_opts.sampler;
    std::vector<int32_t> cached_tokens;
    uint64_t             req_seq = 0;

    // Precompute cryptographic runtime manifest hashes once at startup
    opengp::server::RuntimeManifestData manifest_data;
    manifest_data.mode                 = "single_node";
    manifest_data.model_id             = model_name;
    manifest_data.model_path           = model_path;
    manifest_data.gguf_sha256          = opengp::eval::sha256_file(model_path);
    manifest_data.vocab_sha256         = opengp::eval::compute_vocab_sha256(
        perception.get_bpe_engine().vocab_tokens(),
        perception.get_config().bos_token_id,
        perception.get_config().eos_token_id);
    manifest_data.chat_template_sha256 = opengp::eval::sha256_string(perception.get_config().chat_template);
    manifest_data.arch                 = reasoning.get_config().arch;
    manifest_data.n_layers             = reasoning.get_config().n_layers;
    manifest_data.d_model              = reasoning.get_config().d_model;
    manifest_data.vocab_size           = static_cast<uint32_t>(responding.get_lm_head().get_vocab_size());
    manifest_data.backend_name         = reasoning.get_backend_name();
    manifest_data.is_gpu               = reasoning.is_gpu_active();
    manifest_data.is_igpu              = reasoning.is_igpu_active();
    manifest_data.ctx_size             = reasoning.get_ctx_size();
    manifest_data.kv_precision         = kv_prec_str;
    manifest_data.flash_attn           = reasoning.is_flash_attn_active();
    manifest_data.swiglu_fused         = reasoning.is_swiglu_fused_active();
    manifest_data.set_rows             = reasoning.is_set_rows_active();
    manifest_data.lm_head_device       = responding.get_lm_head().get_backend_name();
    manifest_data.prefix_cache_enabled = prefix_cache_enabled;

    HttpServer server(host, port);
    std::cout << "[Server] Listening at http://" << host << ":" << port << "/v1\n";
    std::cout << "  - GET  /health\n";
    std::cout << "  - GET  /eval/manifest\n";
    std::cout << "  - POST /eval/reset\n";
    std::cout << "  - POST /eval/forced_tokens\n";
    std::cout << "  - GET  /v1/models\n";
    std::cout << "  - POST /v1/chat/completions\n";
    std::cout << "=================================================================\n" << std::flush;

    auto handle_request = [&](const HttpRequest & req, HttpConnection & conn) {
        if (req.method == "OPTIONS") {
            conn.send_cors_preflight();
            return;
        }

        if (req.method == "GET" && req.path == "/health") {
            JsonValue h = JsonValue::object();
            h.set("status", JsonValue::from_string("ok"));
            h.set("model", JsonValue::from_string(model_name));
            h.set("ctx_size", JsonValue::from_int(static_cast<int64_t>(reasoning.get_ctx_size())));
            h.set("backend", JsonValue::from_string(reasoning.get_backend_name()));
            h.set("prefix_cache_enabled", JsonValue::from_bool(prefix_cache_enabled));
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

        if (req.method == "GET" && req.path == "/eval/manifest") {
            conn.send_json(200, "OK", opengp::server::build_runtime_manifest_json(manifest_data).dump());
            return;
        }

        if (req.method == "POST" && req.path == "/eval/reset") {
            reasoning.reset_kv_cache();
            responding.reset();
            cached_tokens.clear();
            JsonValue r = JsonValue::object();
            r.set("status", JsonValue::from_string("reset"));
            r.set("kv_n_past", JsonValue::from_int(static_cast<int64_t>(reasoning.get_kv_cache().get_n_past())));
            conn.send_json(200, "OK", r.dump());
            return;
        }

        if (req.method == "POST" && req.path == "/eval/forced_tokens") {
            JsonValue body;
            std::string parse_err;
            if (!JsonValue::parse(req.body, body, parse_err) || !body.is_object()) {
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

            if (ids.size() > reasoning.get_kv_cache().get_capacity()) {
                conn.send_json(400, "Bad Request", make_error_json("Sequence exceeds context capacity"));
                return;
            }
            if (const auto * vh = body.find("vocab_sha256"); vh && vh->is_string() && !vh->as_string().empty()) {
                if (vh->as_string() != manifest_data.vocab_sha256) {
                    conn.send_json(400, "Bad Request", make_error_json("vocab_sha256 mismatch"));
                    return;
                }
            }

            std::string suite_name = "forced";
            std::string case_id    = "case";
            if (const auto * s = body.find("suite"); s && s->is_string()) suite_name = s->as_string();
            if (const auto * c = body.find("case_id"); c && c->is_string()) case_id = c->as_string();
            std::string out_root = trace_dir;
            if (const auto * td = body.find("trace_dir"); td && td->is_string() && !td->as_string().empty()) {
                out_root = td->as_string();
            }

            std::vector<std::string> req_tensors;
            if (const auto * tv = body.find("tensors"); tv && tv->is_array()) {
                for (const auto & t : tv->as_array()) {
                    if (t.is_string()) req_tensors.push_back(t.as_string());
                }
            }
            auto wants_tensor = [&](const std::string & name) {
                return std::find(req_tensors.begin(), req_tensors.end(), name) != req_tensors.end();
            };

            reasoning.reset_kv_cache();
            responding.reset();
            cached_tokens.clear();

            std::vector<float> H_0;
            if (!perception.embed_tokens(ids, H_0)) {
                conn.send_json(500, "Internal Server Error", make_error_json("embed_tokens failed", "server_error"));
                return;
            }
            std::vector<int32_t> pos_ids(ids.size());
            for (size_t i = 0; i < ids.size(); ++i) pos_ids[i] = static_cast<int32_t>(i);

#ifdef OPENGP_ENABLE_DIAGNOSTICS
            opengp::reasoner::DiagnosticCaptureRequest dreq;
            opengp::reasoner::DiagnosticCaptureResult  dres;
            for (const auto & t : req_tensors) {
                if (t.rfind("block_", 0) == 0) {
                    dreq.global_layers.push_back(std::atoi(t.c_str() + 6));
                } else if (t == "final_norm") {
                    dreq.capture_final_norm = true;
                }
            }
            for (int32_t p : positions) dreq.batch_positions.push_back(static_cast<size_t>(p));
            dreq.enabled = !dreq.global_layers.empty() || dreq.capture_final_norm;
            if (dreq.enabled) reasoning.set_diagnostic_capture(&dreq, &dres);
#endif
            ReasoningOutput r_out;
            bool ok = reasoning.forward(H_0.data(), pos_ids.data(), ids.size(), r_out);
#ifdef OPENGP_ENABLE_DIAGNOSTICS
            reasoning.set_diagnostic_capture(nullptr, nullptr);
#endif
            if (!ok) {
                conn.send_json(500, "Internal Server Error", make_error_json("Reasoning forward failed", "server_error"));
                return;
            }

            const size_t d_model    = r_out.d_model;
            const size_t vocab_size = responding.get_lm_head().get_vocab_size();
            const size_t n_pos      = positions.size();
            const bool save_logits  = wants_tensor("logits");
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
                const float * h_ptr = r_out.H_L.data() + static_cast<size_t>(p) * d_model;
                if (!responding.project_logits(h_ptr, row_logits)) {
                    conn.send_json(500, "Internal Server Error", make_error_json("project_logits failed", "server_error"));
                    return;
                }
                const double lp = opengp::eval::compute_target_logprob_f64(row_logits.data(), vocab_size, ids[p + 1]);
                target_logprobs[idx] = lp;
                total_nll -= lp;
                if (save_logits) {
                    std::memcpy(all_logits.data() + idx * vocab_size, row_logits.data(), vocab_size * sizeof(float));
                }
            }

            std::string saved_path;
            if (!out_root.empty()) {
                opengp::eval::NpzWriter npz;
                npz.add_i32("ids", ids.data(), { ids.size() });
                npz.add_i32("positions", positions.data(), { n_pos });
                npz.add_utf32_scalar("vocab_sha256", manifest_data.vocab_sha256);
                npz.add_f64("target_logprobs", target_logprobs.data(), { n_pos });
                if (wants_tensor("embedding")) {
                    std::vector<float> emb(n_pos * d_model);
                    for (size_t idx = 0; idx < n_pos; ++idx) {
                        std::memcpy(emb.data() + idx * d_model,
                                    H_0.data() + static_cast<size_t>(positions[idx]) * d_model,
                                    d_model * sizeof(float));
                    }
                    npz.add_f32("embedding", emb.data(), { n_pos, d_model });
                }
                if (wants_tensor("final_norm")) {
                    std::vector<float> fn(n_pos * d_model);
                    for (size_t idx = 0; idx < n_pos; ++idx) {
                        std::memcpy(fn.data() + idx * d_model,
                                    r_out.H_L.data() + static_cast<size_t>(positions[idx]) * d_model,
                                    d_model * sizeof(float));
                    }
                    npz.add_f32("final_norm", fn.data(), { n_pos, d_model });
                }
#ifdef OPENGP_ENABLE_DIAGNOSTICS
                for (const auto & kv : dres.layer_outputs) {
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
                    conn.send_json(500, "Internal Server Error", make_error_json("Failed to write NPZ", "server_error"));
                    return;
                }
            }

            JsonValue resp = JsonValue::object();
            resp.set("ok", JsonValue::from_bool(true));
            resp.set("case_id", JsonValue::from_string(case_id));
            resp.set("n_positions", JsonValue::from_int(static_cast<int64_t>(n_pos)));
            resp.set("nll", JsonValue::from_double(total_nll));
            resp.set("vocab_sha256", JsonValue::from_string(manifest_data.vocab_sha256));
            if (!saved_path.empty()) resp.set("trace_path", JsonValue::from_string(saved_path));
            JsonValue lps = JsonValue::array();
            for (double lp : target_logprobs) lps.push_back(JsonValue::from_double(lp));
            resp.set("target_logprobs", std::move(lps));
            conn.send_json(200, "OK", resp.dump());
            return;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            JsonValue m = JsonValue::object();
            m.set("id", JsonValue::from_string(model_name));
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

        if (req.method != "POST" || req.path != "/v1/chat/completions") {
            conn.send_json(404, "Not Found", make_error_json("Unknown endpoint: " + req.path));
            return;
        }

        JsonValue body;
        std::string parse_err;
        if (!JsonValue::parse(req.body, body, parse_err) || !body.is_object()) {
            conn.send_json(400, "Bad Request", make_error_json("Invalid JSON body: " + parse_err));
            return;
        }

        std::vector<ChatMessage> messages;
        std::string msg_err;
        if (!extract_messages(body, messages, msg_err)) {
            conn.send_json(400, "Bad Request", make_error_json(msg_err));
            return;
        }

        // Per-request generation parameters
        SamplerConfig sc = default_sampler;
        if (const auto * v = body.find("temperature"); v && v->is_number())    sc.temperature    = static_cast<float>(v->as_double());
        if (const auto * v = body.find("top_p");       v && v->is_number())    sc.top_p          = static_cast<float>(v->as_double());
        if (const auto * v = body.find("top_k");       v && v->is_number())    sc.top_k          = static_cast<int>(v->as_int());
        if (const auto * v = body.find("min_p");       v && v->is_number())    sc.min_p          = static_cast<float>(v->as_double());
        if (const auto * v = body.find("repeat_penalty"); v && v->is_number()) sc.repeat_penalty = static_cast<float>(v->as_double());
        if (const auto * v = body.find("seed");        v && v->is_number())    sc.seed           = static_cast<uint32_t>(v->as_int());
        responding.set_sampler_config(sc);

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

        bool enable_thinking = default_enable_thinking;
        if (const auto * v = body.find("enable_thinking"); v && v->is_bool()) {
            enable_thinking = v->as_bool();
        } else if (const auto * kw = body.find("chat_template_kwargs"); kw && kw->is_object()) {
            if (const auto * et = kw->find("enable_thinking"); et && et->is_bool()) {
                enable_thinking = et->as_bool();
            }
        }

        // Phase 1: Format full chat history -> BPE tokens + embeddings
        PerceptionOutput p_out;
        if (!perception.process_messages(messages, p_out, enable_thinking) || p_out.n_tokens == 0) {
            conn.send_json(500, "Internal Server Error", make_error_json("Perception pipeline failed", "server_error"));
            return;
        }

        const size_t ctx_cap = reasoning.get_kv_cache().get_capacity();
        if (p_out.n_tokens >= ctx_cap) {
            conn.send_json(400, "Bad Request",
                           make_error_json("Prompt length (" + std::to_string(p_out.n_tokens) +
                                           ") exceeds context capacity (" + std::to_string(ctx_cap) + ")"));
            return;
        }

        // KV-cache prefix reuse across turns (disabled when --no-prefix-cache is set)
        size_t n_reuse = 0;
        if (prefix_cache_enabled) {
            const size_t kv_past = reasoning.get_kv_cache().get_n_past();
            const size_t limit   = std::min({ cached_tokens.size(), p_out.token_ids.size(), kv_past });
            while (n_reuse < limit && cached_tokens[n_reuse] == p_out.token_ids[n_reuse]) {
                ++n_reuse;
            }
            if (n_reuse == p_out.n_tokens && n_reuse > 0) {
                --n_reuse; // Forward at least 1 token to produce h_last
            }
            if (reasoning.get_config().is_hybrid_ssm() && n_reuse < kv_past) {
                if (reasoning.has_recurrent_checkpoint() &&
                    reasoning.recurrent_checkpoint_pos() > 0 &&
                    n_reuse >= reasoning.recurrent_checkpoint_pos()) {
                    n_reuse = reasoning.recurrent_checkpoint_pos();
                } else {
                    n_reuse = 0;
                }
            }
        }

        if (n_reuse > 0) {
            reasoning.truncate_kv_cache(n_reuse);
        } else {
            reasoning.reset_kv_cache();
        }
        cached_tokens.clear();
        responding.reset();

        const size_t suffix_len = p_out.n_tokens - n_reuse;
        const float *   h0_ptr  = p_out.H_0.data() + n_reuse * p_out.d_model;
        const int32_t * pos_ptr = p_out.pos_ids.data() + n_reuse;

        ReasoningOutput r_out;
        if (!reasoning.forward(h0_ptr, pos_ptr, suffix_len, r_out)) {
            conn.send_json(500, "Internal Server Error", make_error_json("Reasoning prefill failed", "server_error"));
            return;
        }
        cached_tokens.assign(p_out.token_ids.begin(), p_out.token_ids.end());
        if (reasoning.get_config().is_hybrid_ssm()) {
            reasoning.save_recurrent_checkpoint();
        }

        const std::string comp_id = "chatcmpl-opengp-" + std::to_string(++req_seq);
        const int64_t     created = unix_now();

        if (stream && !conn.begin_sse()) {
            return;
        }
        if (stream) {
            if (!conn.send_sse_data(make_chunk_json(comp_id, created, model_name, "assistant", "", ""))) {
                return;
            }
        }

        std::vector<int32_t> recent_tokens = p_out.token_ids;
        std::vector<float>   next_emb(p_out.d_model);
        const float *        h_last = r_out.H_L.data() + (r_out.n_tokens - 1) * r_out.d_model;
        ReasoningOutput      step_out;

        const bool parse_think =
            opengp::perception::PromptTemplate::supports_thinking(perception.get_config()) && enable_thinking;
        const bool starts_in_think =
            opengp::perception::PromptTemplate::prefills_think_tag(perception.get_config(), enable_thinking);
        opengp::server::ThinkParser think_parser(parse_think, starts_in_think);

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
                    if (!conn.send_sse_data(make_chunk_json(comp_id, created, model_name, "", "", "", r_delta))) {
                        client_alive = false;
                    }
                }
            }
            if (!c_delta.empty()) {
                full_reply += c_delta;
                if (stream && client_alive) {
                    if (!conn.send_sse_data(make_chunk_json(comp_id, created, model_name, "", c_delta, ""))) {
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

        for (size_t step = 0; step < max_tokens && client_alive && !g_stop_server.load(); ++step) {
            int32_t next_id = responding.sample_next(h_last, recent_tokens);
            if (next_id < 0 || responding.is_stop_token(next_id)) {
                finish_reason = "stop";
                break;
            }

            std::string piece = responding.decode_token(next_id);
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
            if (reasoning.get_kv_cache().get_n_past() >= ctx_cap) {
                finish_reason = "length";
                break;
            }

            if (!perception.embed_token(next_id, next_emb.data())) {
                finish_reason = "stop";
                break;
            }
            const int32_t next_pos = static_cast<int32_t>(reasoning.get_kv_cache().get_n_past());
            if (!reasoning.forward(next_emb.data(), &next_pos, 1, step_out)) {
                finish_reason = "stop";
                break;
            }
            cached_tokens.push_back(next_id);
            h_last = step_out.H_L.data();
        }

        std::string tail = responding.flush();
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

        auto   t_dec_end = std::chrono::high_resolution_clock::now();
        double dec_ms    = std::chrono::duration<double, std::milli>(t_dec_end - t_dec_start).count();
        double pref_tps  = (r_out.elapsed_ms > 0.0) ? (suffix_len * 1000.0 / r_out.elapsed_ms) : 0.0;
        double dec_tps   = (dec_ms > 0.0) ? (gen_tokens * 1000.0 / dec_ms) : 0.0;

        std::cout << "[Req #" << req_seq << "] msgs=" << messages.size()
                  << " | prompt=" << p_out.n_tokens << " (reused=" << n_reuse
                  << ", prefill=" << suffix_len << " @ " << std::fixed << std::setprecision(1) << pref_tps << " tok/s)"
                  << " | gen=" << gen_tokens << " @ " << std::setprecision(2) << dec_tps << " tok/s"
                  << " | stop=" << finish_reason << "\n" << std::flush;

        if (stream) {
            if (client_alive) {
                conn.send_sse_data(make_chunk_json(comp_id, created, model_name, "", "", finish_reason));
                conn.send_sse_data("[DONE]");
            }
        } else {
            conn.send_json(200, "OK",
                           make_completion_json(comp_id, created, model_name, full_reply, finish_reason,
                                                static_cast<int64_t>(p_out.n_tokens),
                                                static_cast<int64_t>(gen_tokens),
                                                full_reasoning));
        }
    };

    server.listen_and_serve(handle_request, g_stop_server);
    std::cout << "\n[Server] Shut down cleanly.\n";
    return 0;
}
