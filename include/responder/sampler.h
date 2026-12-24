#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace opengp {
namespace responder {

struct SamplerConfig {
    float    temperature    = 0.0f;  // <= 0.0f selects greedy argmax
    int      top_k          = 40;    // 0 = disabled
    float    top_p          = 0.90f; // >= 1.0f = disabled (Nucleus sampling)
    float    min_p          = 0.05f; // <= 0.0f = disabled
    float    repeat_penalty = 1.15f; // 1.0f = disabled
    size_t   repeat_last_n  = 256;   // Sliding window of recent tokens to penalize
    uint32_t seed           = 42;     // 0 = random seed via std::random_device
};

class Sampler {
public:
    explicit Sampler(const SamplerConfig & config = SamplerConfig{});

    void configure(const SamplerConfig & config);
    const SamplerConfig & get_config() const { return config_; }

    // Mutates `logits` in place (penalty, temperature, filtering) and samples next token ID
    int32_t sample(std::vector<float> & logits, const std::vector<int32_t> & recent_tokens);

private:
    SamplerConfig config_;
    std::mt19937  rng_;

    // Reusable scratch buffers to avoid per-token heap allocations
    std::vector<int32_t>                   seen_recent_;
    std::vector<std::pair<float, int32_t>> candidates_;
    std::vector<float>                     probs_;
};

} // namespace responder
} // namespace opengp
