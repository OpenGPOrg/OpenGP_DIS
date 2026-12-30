#include "distributed/config.h"
#include "distributed/executor.h"

#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {
opengp::distributed::DistributedExecutor * g_exec = nullptr;
void handle_sig(int) {
    if (g_exec) g_exec->request_stop();
}

void print_usage(const char * prog) {
    std::cout << "Usage: " << prog << " [options]\n\n"
              << "OpenGP Distributed Stateless Executor (Head + Volunteer Worker)\n\n"
              << "General / Config:\n"
              << "  --config <path>          Path to executor_config.json (optional)\n"
              << "  --role worker|head|server Execution role (default: worker)\n"
              << "  --coordinator <ws_url>   Coordinator WebSocket URL (default: ws://127.0.0.1:8765)\n"
              << "  --models-dir <dir>       Directory containing *.gguf models (default: ./models)\n"
              << "  --listen-port <N>        P2P TCP listen port (default: 9001)\n"
              << "  --advertise-host <ip>    Reachable IP/host advertised to peers (default: 127.0.0.1)\n"
              << "  --transport <mode>       ipv4_tcp | libp2p (default: ipv4_tcp)\n"
              << "  --libp2p-relay <maddr>   Add a Circuit Relay v2 /p2p/... multiaddr (repeatable)\n"
              << "  --libp2p-allow-loopback  Include loopback multiaddrs for local libp2p tests\n"
              << "  --no-activation-compression  Disable lossless prefill compression\n"
              << "  --wire-dtype fp16|fp32   Intermediate activation wire dtype (default: fp16)\n"
              << "  --final-dtype fp16|fp32  Final hidden-state return wire dtype (default: fp16)\n\n"
              << "Hardware / Memory:\n"
              << "  --device auto|gpu|cpu    Compute backend preference\n"
              << "  --gpu-id <id>            GPU device index (-1 = auto)\n"
              << "  --vram-pct <0.1-0.95>    Max fraction of free VRAM to contribute\n"
              << "  --kv-precision <type>    f16 | f32 | q8_0 | q4_0\n\n"
              << "Head Prompt Options (--role head):\n"
              << "  --model <model_id>       Model filename to run (required in head role)\n"
              << "  --prompt <text>          Prompt text (required in head role)\n"
              << "  --system <text>          Optional system prompt\n"
              << "  --ctx-size <N>           Requested context window (default: 512)\n"
              << "  --max-tokens <N>         Max tokens to generate (default: 128)\n"
              << "  --min-nodes <N>          Minimum nodes required before planning (default: 1)\n"
              << "  --wait-sec <f>           Seconds to wait for workers to join (default: 30.0)\n"
              << "  --temp <f>               Sampling temperature (default: 0.7)\n"
              << "  --seed <N>               PRNG seed (default: 0)\n"
              << "  --no-think               Disable thinking tags (<think>\\n\\n</think>) for Qwen3/3.5\n\n"
              << "Server Options (--role server):\n"
              << "  --host <ip>              HTTP bind IP (default: 0.0.0.0)\n"
              << "  --port <N>               HTTP listen port (default: 8080)\n"
              << "  --no-think               Disable thinking tags (<think>\\n\\n</think>) for Qwen3/3.5\n"
              << "  --no-prefix-cache        Disable KV prefix reuse across requests (cold evaluation)\n\n"
              << "Evaluation & Diagnostics (opt-in):\n"
              << "  --eval-mode              Enable batch final-hidden return & eval trace endpoints\n"
              << "  --trace-dir <dir>        Directory for NPZ traces and wire dumps\n"
              << "  --trace-layers <csv>     Comma-separated global layer indices to capture\n"
              << "  --trace-logits           Save full-vocabulary FP32 logits in NPZ traces\n"
              << "  --trace-activations      Save embeddings, boundary activations, and final_norm\n"
              << "  --trace-wire             Record pre/post-compression wire bytes for audit-wire\n";
}
} // namespace

int main(int argc, char ** argv) {
    opengp::distributed::ExecutorConfig    cfg;
    opengp::distributed::HeadPromptOptions popts;
    std::string role = "worker";

    // Pre-scan --config so CLI flags override JSON values cleanly
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--config") {
            std::string err;
            if (!opengp::distributed::ExecutorConfig::load_from_file(argv[i + 1], cfg, err)) {
                std::cerr << "[-] " << err << "\n";
                return 1;
            }
        }
    }

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "[-] Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if      (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else if (arg == "--config")         { (void)need("--config"); }
        else if (arg == "--role")           { role = need("--role"); }
        else if (arg == "--coordinator")    { cfg.coordinator.ws_url = need("--coordinator"); }
        else if (arg == "--models-dir")     { cfg.node.models_dir = need("--models-dir"); }
        else if (arg == "--listen-port")    { cfg.communicator.listen_port = std::atoi(need("--listen-port").c_str()); }
        else if (arg == "--advertise-host") { cfg.communicator.advertise_host = need("--advertise-host"); }
        else if (arg == "--transport")      { cfg.communicator.transport = need("--transport"); }
        else if (arg == "--libp2p-relay")   { cfg.communicator.libp2p.relay_addrs.push_back(need("--libp2p-relay")); }
        else if (arg == "--libp2p-allow-loopback") { cfg.communicator.libp2p.allow_loopback = true; }
        else if (arg == "--no-activation-compression") { cfg.communicator.activation_compression = false; }
        else if (arg == "--wire-dtype")     { cfg.communicator.activation_dtype = need("--wire-dtype"); }
        else if (arg == "--final-dtype")    { cfg.communicator.final_hidden_dtype = need("--final-dtype"); }
        else if (arg == "--device")         { cfg.node.device = need("--device"); }
        else if (arg == "--gpu-id")         { cfg.node.gpu_id = std::atoi(need("--gpu-id").c_str()); }
        else if (arg == "--vram-pct")       { cfg.node.vram_contribution_pct = std::strtof(need("--vram-pct").c_str(), nullptr); }
        else if (arg == "--kv-precision")   { cfg.node.kv_precision = need("--kv-precision"); }
        else if (arg == "--model")          { popts.model_id = need("--model"); }
        else if (arg == "--prompt")         { popts.prompt = need("--prompt"); }
        else if (arg == "--system")         { popts.system_prompt = need("--system"); }
        else if (arg == "--ctx-size")       { popts.ctx_size = static_cast<size_t>(std::atol(need("--ctx-size").c_str())); }
        else if (arg == "--max-tokens")     { popts.max_tokens = static_cast<size_t>(std::atol(need("--max-tokens").c_str())); }
        else if (arg == "--min-nodes")      { popts.min_nodes = std::atoi(need("--min-nodes").c_str()); }
        else if (arg == "--wait-sec")       { popts.wait_sec = std::strtod(need("--wait-sec").c_str(), nullptr); }
        else if (arg == "--temp")           { popts.temp = std::strtof(need("--temp").c_str(), nullptr); }
        else if (arg == "--seed")           { popts.seed = static_cast<uint32_t>(std::strtoul(need("--seed").c_str(), nullptr, 10)); }
        else if (arg == "--host")           { popts.http_host = need("--host"); }
        else if (arg == "--port")           { popts.http_port = std::atoi(need("--port").c_str()); }
        else if (arg == "--no-think")       { popts.enable_thinking = false; }
        else if (arg == "--no-prefix-cache") { cfg.eval.prefix_cache_enabled = false; }
        else if (arg == "--eval-mode")      { cfg.eval.enabled = true; }
        else if (arg == "--trace-dir")      { cfg.eval.trace_dir = need("--trace-dir"); }
        else if (arg == "--trace-logits")   { cfg.eval.trace_logits = true; }
        else if (arg == "--trace-activations") { cfg.eval.trace_activations = true; }
        else if (arg == "--trace-wire")     { cfg.eval.trace_wire = true; }
        else if (arg == "--trace-layers") {
            std::string csv = need("--trace-layers");
            size_t pos = 0;
            while (pos < csv.size()) {
                size_t comma = csv.find(',', pos);
                std::string tok = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
                if (!tok.empty()) cfg.eval.trace_layers.push_back(std::atoi(tok.c_str()));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        else {
            std::cerr << "[-] Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    opengp::distributed::DistributedExecutor exec;
    g_exec = &exec;
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);

    if (role == "head") {
        if (popts.model_id.empty() || popts.prompt.empty()) {
            std::cerr << "[-] --model and --prompt are required when --role head\n";
            return 1;
        }
        return exec.run_head_prompt(cfg, popts);
    }
    if (role == "server") {
        if (popts.model_id.empty()) {
            std::cerr << "[-] --model is required when --role server\n";
            return 1;
        }
        return exec.run_head_server(cfg, popts);
    }
    if (role == "worker") {
        return exec.run_worker(cfg);
    }

    std::cerr << "[-] Invalid --role '" << role << "' (expected worker, head, or server)\n";
    return 1;
}
