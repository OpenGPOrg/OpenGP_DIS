#pragma once

#include <cstddef>
#include <ostream>
#include <vector>

namespace opengp {
namespace distributed {

struct StepTiming {
    double head_fwd_ms       = 0.0;
    double encode_send_ms    = 0.0;
    double ack_wait_ms       = 0.0; // Pre-compute ACT_ACK wait (~1 WAN RTT when ACK enabled)
    double remote_compute_ms = 0.0; // Post-ACK remote compute + return delivery (or full remote if no ACK)
    double decode_wire_ms    = 0.0;

    double remote_total_ms() const { return ack_wait_ms + remote_compute_ms; }
};

class DecodeTimingAccumulator {
public:
    void record_sample(double sample_ms);
    void record_embed(double embed_ms);
    void record_step(const StepTiming & step);

    void print_prefill_summary(std::ostream & os, const StepTiming & pp, double total_pp_ms) const;
    void print_decode_summary(std::ostream & os,
                              double         total_tg_ms,
                              bool           lm_head_on_tail,
                              bool           uses_ack) const;

private:
    double head_fwd_sum_       = 0.0;
    double encode_send_sum_    = 0.0;
    double ack_wait_sum_       = 0.0;
    double remote_compute_sum_ = 0.0;
    double remote_total_sum_   = 0.0;
    double decode_wire_sum_    = 0.0;
    double sample_sum_         = 0.0;
    double embed_sum_          = 0.0;

    std::vector<double> head_fwd_samples_;
    std::vector<double> ack_wait_samples_;
    std::vector<double> remote_total_samples_;
    std::vector<double> sample_samples_;
};

} // namespace distributed
} // namespace opengp
