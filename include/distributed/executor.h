#pragma once

#include "distributed/communicator.h"
#include "distributed/config.h"
#include "distributed/control_client.h"
#include "distributed/pipeline_auth.h"
#include "distributed/system_probe.h"
#include "perception/perception_pipeline.h"
#include "reasoner/reasoner_engine.h"
#include "responder/responder_engine.h"
#include "server/mini_json.h"

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace opengp {
namespace distributed {

struct HeadPromptOptions {
    std::string model_id;
    std::string prompt;
    std::string system_prompt;
    size_t      ctx_size      = 512;
    size_t      max_tokens    = 128;
    int         min_nodes     = 1;
    double      wait_sec      = 30.0;
    float       temp          = 0.7f;
    int         top_k         = 40;
    float       top_p         = 0.90f;
    float       min_p         = 0.05f;
    float       repeat_penalty = 1.15f;
    uint32_t    seed          = 0;
    std::string http_host       = "0.0.0.0";
    int         http_port       = 8080;
    bool        enable_thinking = true;
};

struct StageAssignment {
    std::string session_id;
    std::string model_id;
    std::string model_path;
    int         layer_start      = 0;
    int         layer_end        = 0;
    bool        apply_final_norm = false;
    bool        is_head          = false;
    bool        is_tail          = false;
    size_t      ctx_size         = 512;
    std::string kv_precision     = "f16";
    std::string prev_node_id;
    std::string next_node_id;
    std::string head_node_id;
};

class DistributedExecutor {
public:
    DistributedExecutor() = default;
    ~DistributedExecutor();

    DistributedExecutor(const DistributedExecutor &) = delete;
    DistributedExecutor & operator=(const DistributedExecutor &) = delete;

    // Run as persistent volunteer worker waiting for Coordinator stage assignments
    int run_worker(const ExecutorConfig & cfg);

    // Run as Head initiator: register, request pipeline, execute distributed prompt, and exit
    int run_head_prompt(const ExecutorConfig & cfg, const HeadPromptOptions & popts);

    // Run as Head OpenAI-compatible HTTP server (/health, /v1/models, /v1/chat/completions)
    int run_head_server(const ExecutorConfig & cfg, const HeadPromptOptions & popts);

    void request_stop() { stop_requested_ = true; }

private:
    bool init_and_register(const ExecutorConfig & cfg);
    void send_heartbeat(const std::string & state, const std::string & session_id);
    bool handle_control_message(const server::JsonValue & msg,
                                bool &                    out_pipeline_ready,
                                size_t &                  out_effective_ctx,
                                std::string &             out_error);
    void handle_inspect_model(const server::JsonValue & msg);
    void handle_prepare_transport(const server::JsonValue & msg);
    void handle_assign_stage(const server::JsonValue & msg);
    void handle_reset_session(const server::JsonValue & msg);
    void handle_unload_stage(const server::JsonValue & msg);
    server::JsonValue build_session_config_json() const;

    void start_worker_data_thread();
    void stop_worker_data_thread();
    void worker_data_loop();
    bool head_execute_distributed_step(const std::vector<float> &   h_in,
                                       const std::vector<int32_t> & pos_ids,
                                       size_t                       n_tok,
                                       uint32_t                     turn_id,
                                       uint32_t                     step_id,
                                       std::vector<float> &         out_last_hidden);

    ExecutorConfig                     cfg_;
    CommunicatorConfig                 session_comm_cfg_;
    SecurityConfig                     session_sec_cfg_;
    SessionSecurityContext             sec_ctx_;
    NodeKeyRing                        key_ring_;
    HardwareProfile                    hw_;
    std::map<std::string, std::string> models_map_;
    std::string                        self_node_id_;

    WsControlClient                ws_;
    std::unique_ptr<ICommunicator> comm_;

    std::mutex                     engine_mu_;
    std::mutex                     step_state_mu_;
    bool                           worker_has_started_       = false;
    uint32_t                       worker_last_turn_         = 0;
    uint32_t                       worker_next_step_         = 0;
    uint32_t                       worker_min_accepted_turn_ = 0;

    StageAssignment                stage_;
    bool                           stage_loaded_ = false;
    reasoner::ReasoningEngine      reasoning_;
    perception::PerceptionPipeline perception_;
    responder::RespondingEngine    responding_;

    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> data_stop_{false};
    std::thread       data_thread_;
};

} // namespace distributed
} // namespace opengp
