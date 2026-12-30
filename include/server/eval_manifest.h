#pragma once

#include "server/mini_json.h"

#include <cstdint>
#include <string>
#include <vector>

namespace opengp {
namespace server {

struct StageManifestEntry {
    std::string node_id;
    int         layer_start     = 0;
    int         layer_end       = 0;
    bool        is_tail         = false;
    bool        lm_head_on_tail = false;
    std::string backend;
    int         n_resident      = 0;
    int         n_streamed      = 0;
    int         actual_ctx_size = 0;
};

struct RuntimeManifestData {
    std::string mode; // "single_node" | "distributed"
    std::string model_id;
    std::string model_path;
    std::string gguf_sha256;
    std::string vocab_sha256;
    std::string chat_template_sha256;
    std::string arch;
    int         n_layers             = 0;
    int         d_model              = 0;
    uint32_t    vocab_size           = 0;

    std::string backend_name;
    bool        is_gpu               = false;
    bool        is_igpu              = false;
    size_t      ctx_size             = 0;
    std::string kv_precision;
    bool        flash_attn           = false;
    bool        swiglu_fused         = false;
    bool        set_rows             = false;
    std::string lm_head_device;
    bool        prefix_cache_enabled = true;

    // Distributed-only fields
    std::string                     session_id;
    std::string                     planner;
    std::string                     transport;
    std::string                     wire_dtype;
    std::string                     final_dtype;
    std::string                     codec;
    bool                            lm_head_on_tail = false;
    std::vector<StageManifestEntry> stages;
};

inline JsonValue build_runtime_manifest_json(const RuntimeManifestData & d) {
    JsonValue root = JsonValue::object();
    root.set("engine", JsonValue::from_string("opengp"));
#ifdef OPENGP_GIT_COMMIT
    root.set("engine_commit", JsonValue::from_string(OPENGP_GIT_COMMIT));
#else
    root.set("engine_commit", JsonValue::from_string("unknown"));
#endif
#ifdef OPENGP_ENABLE_DIAGNOSTICS
    root.set("diagnostics_enabled", JsonValue::from_bool(true));
#else
    root.set("diagnostics_enabled", JsonValue::from_bool(false));
#endif
    root.set("mode", JsonValue::from_string(d.mode));
    root.set("model_id", JsonValue::from_string(d.model_id));
    root.set("model_path", JsonValue::from_string(d.model_path));
    root.set("gguf_sha256", JsonValue::from_string(d.gguf_sha256));
    root.set("vocab_sha256", JsonValue::from_string(d.vocab_sha256));
    root.set("chat_template_sha256", JsonValue::from_string(d.chat_template_sha256));
    root.set("arch", JsonValue::from_string(d.arch));
    root.set("n_layers", JsonValue::from_int(d.n_layers));
    root.set("d_model", JsonValue::from_int(d.d_model));
    root.set("vocab_size", JsonValue::from_int(static_cast<int64_t>(d.vocab_size)));

    JsonValue hw = JsonValue::object();
    hw.set("backend", JsonValue::from_string(d.backend_name));
    hw.set("is_gpu", JsonValue::from_bool(d.is_gpu));
    hw.set("is_igpu", JsonValue::from_bool(d.is_igpu));
    root.set("hardware", std::move(hw));

    JsonValue inf = JsonValue::object();
    inf.set("ctx_size", JsonValue::from_int(static_cast<int64_t>(d.ctx_size)));
    inf.set("kv_precision", JsonValue::from_string(d.kv_precision));
    inf.set("flash_attn", JsonValue::from_bool(d.flash_attn));
    inf.set("swiglu_fused", JsonValue::from_bool(d.swiglu_fused));
    inf.set("set_rows", JsonValue::from_bool(d.set_rows));
    inf.set("lm_head_device", JsonValue::from_string(d.lm_head_device));
    inf.set("prefix_cache_enabled", JsonValue::from_bool(d.prefix_cache_enabled));
    root.set("inference", std::move(inf));

    if (d.mode == "distributed") {
        JsonValue dist = JsonValue::object();
        dist.set("session_id", JsonValue::from_string(d.session_id));
        dist.set("planner", JsonValue::from_string(d.planner));
        dist.set("transport", JsonValue::from_string(d.transport));
        dist.set("stages", JsonValue::from_int(static_cast<int64_t>(d.stages.size())));
        dist.set("wire", JsonValue::from_string(d.wire_dtype));
        dist.set("final", JsonValue::from_string(d.final_dtype));
        dist.set("codec", JsonValue::from_string(d.codec));
        dist.set("lm_head", JsonValue::from_string(d.lm_head_on_tail ? "tail" : "head"));

        JsonValue parts = JsonValue::array();
        JsonValue stage_details = JsonValue::array();
        for (const auto & st : d.stages) {
            JsonValue rng = JsonValue::array();
            rng.push_back(JsonValue::from_int(st.layer_start));
            rng.push_back(JsonValue::from_int(st.layer_end));
            parts.push_back(std::move(rng));

            JsonValue sd = JsonValue::object();
            sd.set("node_id", JsonValue::from_string(st.node_id));
            sd.set("layer_start", JsonValue::from_int(st.layer_start));
            sd.set("layer_end", JsonValue::from_int(st.layer_end));
            sd.set("is_tail", JsonValue::from_bool(st.is_tail));
            sd.set("lm_head_on_tail", JsonValue::from_bool(st.lm_head_on_tail));
            sd.set("backend", JsonValue::from_string(st.backend));
            sd.set("n_resident", JsonValue::from_int(st.n_resident));
            sd.set("n_streamed", JsonValue::from_int(st.n_streamed));
            sd.set("actual_ctx_size", JsonValue::from_int(st.actual_ctx_size));
            stage_details.push_back(std::move(sd));
        }
        dist.set("layer_partitions", std::move(parts));
        dist.set("stage_details", std::move(stage_details));
        root.set("distributed", std::move(dist));

        // Convenience deployment summary matching opengp_eval YAML schema directly
        JsonValue dep = JsonValue::object();
        dep.set("stages", JsonValue::from_int(static_cast<int64_t>(d.stages.size())));
        dep.set("lm_head", JsonValue::from_string(d.lm_head_on_tail ? "tail" : "head"));
        dep.set("wire", JsonValue::from_string(d.wire_dtype));
        dep.set("final", JsonValue::from_string(d.final_dtype));
        dep.set("codec", JsonValue::from_string(d.codec));
        root.set("deployment", std::move(dep));
    }

    return root;
}

} // namespace server
} // namespace opengp
