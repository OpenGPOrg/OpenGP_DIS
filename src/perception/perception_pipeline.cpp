#include "perception/perception_pipeline.h"
#include "gguf.h"
#include <cstdio>
#include <cmath>

namespace opengp {
namespace perception {

PerceptionPipeline::PerceptionPipeline() = default;
PerceptionPipeline::~PerceptionPipeline() = default;

bool PerceptionPipeline::initialize(const std::string & gguf_filepath) {
    model_filepath_ = gguf_filepath;

    struct gguf_init_params params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    struct gguf_context * gctx = gguf_init_from_file(gguf_filepath.c_str(), params);
    if (!gctx) {
        std::fprintf(stderr, "[-] PerceptionPipeline: Failed to open '%s'\n", gguf_filepath.c_str());
        return false;
    }

    // 1. Dynamic Config Parsing
    if (!config_.parse_from_gguf(gctx)) {
        std::fprintf(stderr, "[-] PerceptionPipeline: Failed to parse tokenizer config\n");
        gguf_free(gctx);
        return false;
    }

    // 2. Configure Dynamic Regex Chunker from pre-tokenizer metadata
    regex_chunker_.configure_from_pre(config_.pre_tokenizer);

    // 3. Load BPE Engine
    if (!bpe_engine_.load_from_gguf(gctx, config_)) {
        std::fprintf(stderr, "[-] PerceptionPipeline: Failed to load BPE tables\n");
        gguf_free(gctx);
        return false;
    }

    // 4. Memory-map Embedding Table
    if (!embed_table_.init_from_gguf(gguf_filepath.c_str(), gctx)) {
        std::fprintf(stderr, "[-] PerceptionPipeline: Failed to initialize embedding table\n");
        gguf_free(gctx);
        return false;
    }

    gguf_free(gctx);
    is_initialized_ = true;
    return true;
}

bool PerceptionPipeline::process(const std::string & user_prompt, 
                                 PerceptionOutput & output, 
                                 const std::string & system_prompt,
                                 bool                enable_thinking) {
    if (!is_initialized_) {
        std::fprintf(stderr, "[-] PerceptionPipeline: Pipeline is not initialized!\n");
        return false;
    }

    return process_formatted(PromptTemplate::format(config_, user_prompt, system_prompt, enable_thinking), output);
}

bool PerceptionPipeline::process_messages(const std::vector<ChatMessage> & messages,
                                          PerceptionOutput &               output,
                                          bool                             enable_thinking) {
    if (!is_initialized_) {
        std::fprintf(stderr, "[-] PerceptionPipeline: Pipeline is not initialized!\n");
        return false;
    }

    return process_formatted(PromptTemplate::format_messages(config_, messages, enable_thinking), output);
}

bool PerceptionPipeline::process_formatted(const std::string & formatted_text,
                                           PerceptionOutput &  output) {
    // Stage 2-4: Tokenization (SPM Unigram, Gemma 4 escaped-whitespace BPE, or standard GPT-2 byte-level BPE)
    if (config_.tokenizer_type == TokenizerType::SPM_UNIGRAM) {
        output.chunks    = { formatted_text };
        output.token_ids = bpe_engine_.tokenize_spm(formatted_text, config_.add_space_prefix);
    } else if (config_.escape_whitespaces) {
        output.chunks    = { formatted_text };
        output.token_ids = bpe_engine_.tokenize_escaped_bpe(formatted_text, config_.add_space_prefix);
    } else {
        output.token_ids = bpe_engine_.tokenize_bpe(formatted_text, regex_chunker_, &output.chunks);
    }

    // If model requires BOS (e.g. Gemma 4 or raw completion / SPM) and it's not present at pos 0, inject it
    if (config_.bos_token_id >= 0 && (output.token_ids.empty() || output.token_ids[0] != config_.bos_token_id)) {
        if (config_.add_bos_token || config_.chat_template.empty()) {
            output.token_ids.insert(output.token_ids.begin(), config_.bos_token_id);
        }
    }

    output.n_tokens = output.token_ids.size();
    output.d_model = embed_table_.get_d_model();

    // Stage 5: Position IDs Generation (Deferred RoPE)
    output.pos_ids.resize(output.n_tokens);
    for (size_t i = 0; i < output.n_tokens; ++i) {
        output.pos_ids[i] = (int32_t)i;
    }

    // Stage 6, 7, 8: Host-RAM Row Gathering, Dequantization, and Staging Buffer Assembly
    output.H_0.resize(output.n_tokens * output.d_model);

    // Scaling check (Gemma 1/2/3/4 uses sqrt(d_model), others use 1.0)
    float scale = 1.0f;
    if (config_.general_architecture.find("gemma") != std::string::npos ||
        config_.model_architecture.find("gemma") != std::string::npos) {
        scale = std::sqrt((float)output.d_model);
    }

    bool ok = embed_table_.gather_and_dequant(output.token_ids, output.H_0.data(), scale);
    return ok;
}

bool PerceptionPipeline::embed_token(int32_t token_id, float * out_vec) const {
    if (!is_initialized_ || !out_vec) return false;

    float scale = 1.0f;
    if (config_.general_architecture.find("gemma") != std::string::npos ||
        config_.model_architecture.find("gemma") != std::string::npos) {
        scale = std::sqrt(static_cast<float>(embed_table_.get_d_model()));
    }
    return embed_table_.gather_and_dequant({ token_id }, out_vec, scale);
}

bool PerceptionPipeline::embed_tokens(const std::vector<int32_t> & token_ids,
                                      std::vector<float> &         out_H_0) const {
    if (!is_initialized_ || token_ids.empty()) return false;
    const size_t d_model = embed_table_.get_d_model();
    out_H_0.resize(token_ids.size() * d_model);
    float scale = 1.0f;
    if (config_.general_architecture.find("gemma") != std::string::npos ||
        config_.model_architecture.find("gemma") != std::string::npos) {
        scale = std::sqrt(static_cast<float>(d_model));
    }
    return embed_table_.gather_and_dequant(token_ids, out_H_0.data(), scale);
}

std::string PerceptionPipeline::format_messages(const std::vector<ChatMessage> & messages,
                                                bool                             enable_thinking) const {
    return PromptTemplate::format_messages(config_, messages, enable_thinking);
}

bool PerceptionPipeline::tokenize_raw(const std::string &    text,
                                      std::vector<int32_t> & out_ids,
                                      bool                   add_bos) const {
    if (!is_initialized_) return false;
    if (config_.tokenizer_type == TokenizerType::SPM_UNIGRAM) {
        out_ids = bpe_engine_.tokenize_spm(text, config_.add_space_prefix);
    } else if (config_.escape_whitespaces) {
        out_ids = bpe_engine_.tokenize_escaped_bpe(text, config_.add_space_prefix);
    } else {
        out_ids = bpe_engine_.tokenize_bpe(text, regex_chunker_, nullptr);
    }
    if (add_bos && config_.bos_token_id >= 0 &&
        (out_ids.empty() || out_ids[0] != config_.bos_token_id)) {
        if (config_.add_bos_token || config_.chat_template.empty()) {
            out_ids.insert(out_ids.begin(), config_.bos_token_id);
        }
    }
    return true;
}

} // namespace perception
} // namespace opengp
