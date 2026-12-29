#include "distributed/timing_stats.h"

#include <algorithm>
#include <iomanip>

namespace opengp {
namespace distributed {

namespace {

double pct_of(double part, double total) {
    return (total > 0.0) ? (100.0 * part / total) : 0.0;
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    size_t idx = static_cast<size_t>(p * static_cast<double>(values.size() - 1));
    return values[idx];
}

} // namespace

void DecodeTimingAccumulator::record_sample(double sample_ms) {
    sample_sum_ += sample_ms;
    sample_samples_.push_back(sample_ms);
}

void DecodeTimingAccumulator::record_embed(double embed_ms) {
    embed_sum_ += embed_ms;
}

void DecodeTimingAccumulator::record_step(const StepTiming & step) {
    const double rtot = step.remote_total_ms();
    head_fwd_sum_       += step.head_fwd_ms;
    encode_send_sum_    += step.encode_send_ms;
    ack_wait_sum_       += step.ack_wait_ms;
    remote_compute_sum_ += step.remote_compute_ms;
    remote_total_sum_   += rtot;
    decode_wire_sum_    += step.decode_wire_ms;
    head_fwd_samples_.push_back(step.head_fwd_ms);
    ack_wait_samples_.push_back(step.ack_wait_ms);
    remote_total_samples_.push_back(rtot);
}

void DecodeTimingAccumulator::print_prefill_summary(std::ostream &     os,
                                                    const StepTiming & pp,
                                                    double             total_pp_ms) const {
    os << "[Timing] Prefill: head_fwd=" << std::fixed << std::setprecision(1) << pp.head_fwd_ms
       << " ms (" << pct_of(pp.head_fwd_ms, total_pp_ms) << "%)"
       << " | enc+send=" << pp.encode_send_ms << " ms"
       << " | ack_rtt=" << pp.ack_wait_ms << " ms"
       << " | remote_post_ack=" << pp.remote_compute_ms
       << " ms (total_remote=" << pp.remote_total_ms()
       << " ms, " << pct_of(pp.remote_total_ms(), total_pp_ms) << "%)"
       << " | dec_wire=" << pp.decode_wire_ms << " ms\n";
}

void DecodeTimingAccumulator::print_decode_summary(std::ostream & os,
                                                   double         total_tg_ms,
                                                   bool           lm_head_on_tail,
                                                   bool           uses_ack) const {
    const size_t n_steps   = head_fwd_samples_.size();
    const double inv_steps = (n_steps > 0) ? (1.0 / static_cast<double>(n_steps)) : 0.0;
    const double inv_samp  = !sample_samples_.empty()
                                 ? (1.0 / static_cast<double>(sample_samples_.size()))
                                 : 0.0;

    os << "[Timing] Decode (avg/tok over " << n_steps << " steps, lm_head="
       << (lm_head_on_tail ? "tail" : "head") << "): "
       << "head_fwd=" << std::fixed << std::setprecision(2) << (head_fwd_sum_ * inv_steps)
       << " ms (p50=" << percentile(head_fwd_samples_, 0.50)
       << ", " << std::setprecision(1) << pct_of(head_fwd_sum_, total_tg_ms) << "%)"
       << " | lm_head+sample=" << std::setprecision(2) << (sample_sum_ * inv_samp)
       << " ms (p50=" << percentile(sample_samples_, 0.50)
       << ", " << std::setprecision(1) << pct_of(sample_sum_, total_tg_ms) << "%)"
       << " | enc+send=" << std::setprecision(2) << (encode_send_sum_ * inv_steps) << " ms";
    if (uses_ack) {
        os << " | ack_rtt=" << std::setprecision(2) << (ack_wait_sum_ * inv_steps)
           << " ms (p50=" << percentile(ack_wait_samples_, 0.50) << ")"
           << " | worker+ret=" << std::setprecision(2) << (remote_compute_sum_ * inv_steps) << " ms";
    }
    os << " | remote_tot=" << std::setprecision(2) << (remote_total_sum_ * inv_steps)
       << " ms (p50=" << percentile(remote_total_samples_, 0.50)
       << ", p95=" << percentile(remote_total_samples_, 0.95)
       << ", " << std::setprecision(1) << pct_of(remote_total_sum_, total_tg_ms) << "%)"
       << " | embed=" << std::setprecision(2) << (embed_sum_ * inv_steps) << " ms\n";
}

} // namespace distributed
} // namespace opengp
