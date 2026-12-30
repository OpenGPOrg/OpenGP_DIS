#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace opengp {
namespace reasoner {

// Opt-in diagnostic capture configuration (compiled in when OPENGP_ENABLE_DIAGNOSTICS=1).
// Captures exact post-layer residual activations directly from the production compute graph
// without altering graph ops or math.
struct DiagnosticCaptureRequest {
    bool                enabled             = false;
    std::vector<int>    global_layers;      // Global layer indices [0 .. n_layers-1] to capture
    std::vector<size_t> batch_positions;    // Empty = capture all positions in forward(); else absolute sequence indices
    bool                capture_final_norm  = false;
    bool                capture_moe_experts = false;

    bool wants_layer(int global_l) const {
        for (int x : global_layers) {
            if (x == global_l) return true;
        }
        return false;
    }
};

struct DiagnosticCaptureResult {
    // Maps global_layer_idx -> concatenated FP32 rows [n_captured_positions * d_model]
    std::map<int, std::vector<float>>   layer_outputs;
    std::vector<float>                  final_norm;           // [n_captured_positions * d_model]
    std::map<int, std::vector<int32_t>> moe_selected_experts; // global_layer_idx -> [n_captured_positions * k_used]
    size_t                              d_model       = 0;
    size_t                              n_captured    = 0;

    void clear() {
        layer_outputs.clear();
        final_norm.clear();
        moe_selected_experts.clear();
        d_model    = 0;
        n_captured = 0;
    }
};

} // namespace reasoner
} // namespace opengp
