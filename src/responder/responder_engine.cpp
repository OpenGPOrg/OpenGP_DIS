#include "responder/responder_engine.h"

#include <algorithm>

namespace opengp {
namespace responder {

bool RespondingEngine::initialize(const std::string &                    gguf_filepath,
                                  const perception::PerceptionPipeline & perception,
                                  const RespondingOptions &              options) {
    is_initialized_ = false;

    if (!lm_head_.init(gguf_filepath, options.lm_head_device,
                       options.gpu_device_id, options.n_threads,
                       options.shared_gpu_backend, options.shared_gpu_label,
                       options.shared_is_igpu)) {
        return false;
    }

    sampler_.configure(options.sampler);
    detokenizer_.init(perception.get_config(), perception.get_bpe_engine());
    eot_token_ids_ = perception.get_config().eot_token_ids;
    logits_buf_.resize(lm_head_.get_vocab_size());

    is_initialized_ = true;
    return true;
}

bool RespondingEngine::initialize_lm_head_only(const std::string &       gguf_filepath,
                                               const RespondingOptions & options) {
    is_initialized_ = false;
    detokenizer_.reset();
    eot_token_ids_.clear();

    if (!lm_head_.init(gguf_filepath, options.lm_head_device,
                       options.gpu_device_id, options.n_threads,
                       options.shared_gpu_backend, options.shared_gpu_label,
                       options.shared_is_igpu)) {
        return false;
    }

    sampler_.configure(options.sampler);
    logits_buf_.resize(lm_head_.get_vocab_size());
    is_initialized_ = true;
    return true;
}

bool RespondingEngine::initialize_detokenizer_only(const perception::PerceptionPipeline & perception) {
    lm_head_.cleanup();
    logits_buf_.clear();
    detokenizer_.init(perception.get_config(), perception.get_bpe_engine());
    eot_token_ids_  = perception.get_config().eot_token_ids;
    is_initialized_ = false; // sample_next() is not valid without LmHead
    return true;
}

int32_t RespondingEngine::sample_next(const float *                hidden_vec,
                                      const std::vector<int32_t> & recent_tokens) {
    if (!is_initialized_ || !hidden_vec) return -1;

    // Fast path: on-device greedy argmax (4-byte readback instead of full FP32 vocab logits)
    const SamplerConfig & scfg = sampler_.get_config();
    if (scfg.temperature <= 0.0f && scfg.repeat_penalty <= 1.0f && lm_head_.supports_argmax()) {
        int32_t tid = lm_head_.project_argmax(hidden_vec);
        if (tid >= 0) return tid;
    }

    if (!lm_head_.project(hidden_vec, logits_buf_)) {
        return -1;
    }
    return sampler_.sample(logits_buf_, recent_tokens);
}

bool RespondingEngine::project_logits(const float * hidden_vec, std::vector<float> & out_logits) {
    if (!is_initialized_ || !hidden_vec) return false;
    return lm_head_.project(hidden_vec, out_logits);
}

bool RespondingEngine::verify_argmax_parity(const float *        hidden_vec,
                                            int32_t &            out_project_argmax,
                                            int32_t &            out_device_argmax,
                                            std::vector<float> * out_logits) {
    out_project_argmax = -1;
    out_device_argmax  = -1;
    if (!is_initialized_ || !hidden_vec) return false;
    std::vector<float> local_logits;
    std::vector<float> & buf = out_logits ? *out_logits : local_logits;
    if (!lm_head_.project(hidden_vec, buf) || buf.empty()) return false;
    auto it = std::max_element(buf.begin(), buf.end());
    out_project_argmax = static_cast<int32_t>(std::distance(buf.begin(), it));
    if (lm_head_.supports_argmax()) {
        out_device_argmax = lm_head_.project_argmax(hidden_vec);
        return out_device_argmax == out_project_argmax;
    }
    out_device_argmax = out_project_argmax;
    return true;
}

bool RespondingEngine::is_stop_token(int32_t token_id) const {
    return std::find(eot_token_ids_.begin(), eot_token_ids_.end(), token_id) != eot_token_ids_.end();
}

std::string RespondingEngine::decode_token(int32_t token_id) {
    return detokenizer_.push_token(token_id);
}

std::string RespondingEngine::flush() {
    return detokenizer_.flush();
}

void RespondingEngine::reset() {
    detokenizer_.reset();
}

void RespondingEngine::cleanup() {
    lm_head_.cleanup();
    detokenizer_.reset();
    eot_token_ids_.clear();
    logits_buf_.clear();
    is_initialized_ = false;
}

} // namespace responder
} // namespace opengp
