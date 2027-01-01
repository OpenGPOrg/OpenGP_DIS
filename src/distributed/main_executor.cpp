#include "distributed/config.h"
#include "distributed/executor.h"

#include <algorithm>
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
              << "  --wire-dtype fp16|fp32   Intermediate activation wire dtype (default: fp16)\n\n"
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
              << "  --seed <N>               PRNG seed (default: 0)\n\n"
              << "Server Options (--role server):\n"
              << "  --host <ip>              HTTP bind IP (default: 0.0.0.0)\n"
              << "  --port <N>               HTTP listen port (default: 8080)\n"
              << "  --no-think               Disable thinking tags (<think>\\n\\n</think>) for Qwen3/3.5\n\n"
              << "Security Options (OGPA v2 — Head session config):\n"
              << "  --security <mode>        none | strict (default: none)\n"
              << "  --sig-alg <alg>          ed448 | ecdsa-p384 | ed25519 (default: ed448)\n"
              << "  --prefill-watchdog-ms <N> Head prefill watchdog in ms (default: 15000)\n"
              << "  --decode-watchdog-ms <N>  Head decode watchdog in ms (default: 5000)\n\n"
              << "Experimental Attack Options (--role worker):\n"
              << "  --attack-mode <mode>     none | prefill_inflate | decode_inflate | kv_desync | omission_or_stall (default: none)\n"
              << "  --attack-extra-tokens <N> Extra synthetic tokens appended on inflate attacks (default: 0)\n"
              << "  --attack-step <N>        Target step_id (0=prefill, >=1=decode), or -1 for all applicable steps (default: -1)\n"
              << "  --attack-pos-override <N> Forged pos_ids[0] for kv_desync (0 = reset, < n_past = truncate, default: 0)\n"
              << "  --attack-delay-ms <N>    Pre-send stall in ms for omission_or_stall; 0 drops packet (default: 0)\n"
              << "  --attack-payload <type>  uniform | normal_matched | zero | duplicate_last (default: uniform)\n"
              << "  --attack-seed <N>        PRNG seed for synthetic payloads (0 = random_device, default: 42)\n";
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
        else if (arg == "--wire-dtype")     { cfg.communicator.activation_dtype = need("--wire-dtype"); }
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
        else if (arg == "--security") {
            cfg.security.mode = need("--security");
            if (cfg.security.mode != "none" && cfg.security.mode != "strict") {
                std::cerr << "[-] Invalid --security value '" << cfg.security.mode << "' (expected none or strict)\n";
                return 1;
            }
        }
        else if (arg == "--sig-alg") {
            cfg.security.sig_alg = need("--sig-alg");
        }
        else if (arg == "--prefill-watchdog-ms") {
            cfg.security.prefill_watchdog_ms = std::max(500, std::atoi(need("--prefill-watchdog-ms").c_str()));
        }
        else if (arg == "--decode-watchdog-ms") {
            cfg.security.decode_watchdog_ms = std::max(500, std::atoi(need("--decode-watchdog-ms").c_str()));
        }
        else if (arg == "--attack-mode") {
            cfg.attack.mode    = need("--attack-mode");
            cfg.attack.enabled = (!cfg.attack.mode.empty() && cfg.attack.mode != "none");
        }
        else if (arg == "--attack-extra-tokens") {
            cfg.attack.extra_tokens = std::max(0, std::atoi(need("--attack-extra-tokens").c_str()));
        }
        else if (arg == "--attack-step") {
            cfg.attack.step = std::atoi(need("--attack-step").c_str());
        }
        else if (arg == "--attack-pos-override") {
            cfg.attack.pos_override = std::atoi(need("--attack-pos-override").c_str());
        }
        else if (arg == "--attack-delay-ms") {
            cfg.attack.delay_ms = std::max(0, std::atoi(need("--attack-delay-ms").c_str()));
        }
        else if (arg == "--attack-payload") { cfg.attack.payload = need("--attack-payload"); }
        else if (arg == "--attack-seed") {
            cfg.attack.seed = static_cast<uint32_t>(std::strtoul(need("--attack-seed").c_str(), nullptr, 10));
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
