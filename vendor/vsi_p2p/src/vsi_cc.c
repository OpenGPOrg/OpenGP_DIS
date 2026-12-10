#include "vsi_cc.h"

#include <math.h>
#include <string.h>

#define MIN_CWND 4.0
#define CUBIC_C  0.4

static double clamp_cwnd(double v, double max_cwnd) {
    if (v < MIN_CWND) {
        return MIN_CWND;
    }
    if (v > max_cwnd) {
        return max_cwnd;
    }
    return v;
}

static uint64_t clamp_u64(uint64_t v, uint64_t lo, uint64_t hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

int cc_parse_algo(const char *name, CcAlgo *out) {
    if (name == NULL || out == NULL) {
        return -1;
    }
    if (strcmp(name, "reno") == 0 || strcmp(name, "newreno") == 0) {
        *out = CC_RENO;
        return 0;
    }
    if (strcmp(name, "cubic") == 0) {
        *out = CC_CUBIC;
        return 0;
    }
    if (strcmp(name, "bbr") == 0) {
        *out = CC_BBR;
        return 0;
    }
    return -1;
}

const char *cc_algo_name(CcAlgo algo) {
    switch (algo) {
        case CC_RENO:  return "newreno";
        case CC_CUBIC: return "cubic";
        case CC_BBR:   return "bbr";
        default:       return "unknown";
    }
}

void cc_init_config(CongestionController *cc, CcAlgo algo,
                    uint32_t max_window, uint32_t initial_cwnd,
                    uint32_t rto_min_ms, uint32_t rto_max_ms,
                    bool pacing_enabled, uint64_t now_us) {
    memset(cc, 0, sizeof(*cc));
    cc->algo = algo;
    cc->max_cwnd = (double)max_window;
    double init_w = (double)initial_cwnd;
    cc->cwnd = (cc->max_cwnd < init_w) ? cc->max_cwnd : init_w;
    if (cc->cwnd < MIN_CWND) {
        cc->cwnd = MIN_CWND;
    }
    cc->ssthresh = cc->max_cwnd;
    cc->peak_cwnd = cc->cwnd;

    cc->has_rtt = false;
    cc->srtt_us = 20000;
    cc->rttvar_us = 10000;
    cc->min_rtt_us = UINT64_MAX;
    cc->rto_min_us = (uint64_t)rto_min_ms * 1000ULL;
    cc->rto_max_us = (uint64_t)rto_max_ms * 1000ULL;
    cc->rto_us = clamp_u64(100000ULL, cc->rto_min_us, cc->rto_max_us);
    cc->pacing_enabled = pacing_enabled;

    cc->bbr_mode = BBR_STARTUP;
    cc->pacing_gain = 2.89;
    cc->bbr_round_start_us = now_us;
    cc->bbr_cycle_stamp_us = now_us;
    cc->bbr_min_rtt_stamp_us = now_us;
    cc->ack_every_n = 16;
}

void cc_set_ack_every(CongestionController *cc, uint32_t ack_every_n) {
    if (cc == NULL) {
        return;
    }
    cc->ack_every_n = (ack_every_n >= 1) ? ack_every_n : 1;
}

void cc_init(CongestionController *cc, CcAlgo algo, uint32_t max_window, uint64_t now_us) {
    cc_init_config(cc, algo, max_window, 20, 20, 1000, true, now_us);
}

static void update_bbr(CongestionController *cc, uint32_t newly_acked,
                       uint64_t rtt_us, uint32_t in_flight, uint64_t now_us) {
    static const double probe_gains[8] = {1.25, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

    /* Track ACK-aggregation burst size (extra_acked) over last 10 ACKs */
    cc->extra_acked_samples[cc->extra_acked_idx] = newly_acked;
    cc->extra_acked_idx = (cc->extra_acked_idx + 1) % 10;
    uint32_t max_burst = 0;
    for (int i = 0; i < 10; i++) {
        if (cc->extra_acked_samples[i] > max_burst) {
            max_burst = cc->extra_acked_samples[i];
        }
    }
    uint32_t extra_cap = cc->ack_every_n;
    if (extra_cap < 16) {
        extra_cap = 16;
    }
    cc->extra_acked = (max_burst > extra_cap) ? extra_cap : max_burst;

    cc->bbr_delivered_in_round += newly_acked;

    uint64_t round_elapsed = now_us - cc->bbr_round_start_us;
    uint64_t round_target = (cc->min_rtt_us != UINT64_MAX && cc->min_rtt_us > 500)
                                ? cc->min_rtt_us
                                : 500;

    if (round_elapsed >= round_target &&
        cc->bbr_delivered_in_round >= (uint32_t)(cc->cwnd * 0.5)) {
        double sample_bw = ((double)cc->bbr_delivered_in_round * 1e6) / (double)round_elapsed;
        cc->bw_samples[cc->bw_idx] = sample_bw;
        cc->bw_idx = (cc->bw_idx + 1) % 10;

        double max_bw = 0.0;
        for (int i = 0; i < 10; i++) {
            if (cc->bw_samples[i] > max_bw) {
                max_bw = cc->bw_samples[i];
            }
        }
        cc->btl_bw_pps = max_bw;

        cc->bbr_round_start_us = now_us;
        cc->bbr_delivered_in_round = 0;

        if (cc->bbr_mode == BBR_STARTUP) {
            if (cc->btl_bw_pps >= cc->bbr_full_bw * 1.25) {
                cc->bbr_full_bw = cc->btl_bw_pps;
                cc->bbr_full_bw_rounds = 0;
            } else {
                cc->bbr_full_bw_rounds++;
                if (cc->bbr_full_bw_rounds >= 3 ||
                    (cc->min_rtt_us >= 5000ULL && cc->min_rtt_us != UINT64_MAX &&
                     cc->srtt_us >= (cc->min_rtt_us * 2 + 10000ULL) &&
                     cc->bbr_full_bw_rounds >= 1)) {
                    cc->bbr_mode = BBR_DRAIN;
                    cc->pacing_gain = 0.35;
                }
            }
        }
    }

    uint64_t rtt_ref = (cc->min_rtt_us != UINT64_MAX) ? cc->min_rtt_us : rtt_us;
    uint64_t cycle_period = (rtt_ref > round_target) ? rtt_ref : round_target;
    uint64_t bdp_rtt = rtt_ref;
    if (bdp_rtt < 1000ULL && cc->btl_bw_pps > 30000.0 && cc->srtt_us > bdp_rtt) {
        bdp_rtt = cc->srtt_us;
    }
    double bdp = (cc->btl_bw_pps * (double)bdp_rtt) / 1e6;
    if (bdp < 10.0) {
        bdp = 10.0;
    }
    double eff_extra = (double)cc->extra_acked;
    if (cc->btl_bw_pps > 0.0 && eff_extra > bdp) {
        eff_extra = bdp;
    }

    if (cc->bbr_mode == BBR_DRAIN) {
        if ((double)in_flight <= bdp + eff_extra) {
            cc->bbr_mode = BBR_PROBE_BW;
            cc->bbr_cycle_idx = 0;
            cc->pacing_gain = probe_gains[0];
            cc->bbr_cycle_stamp_us = now_us;
        }
    } else if (cc->bbr_mode == BBR_PROBE_BW) {
        if (now_us - cc->bbr_cycle_stamp_us >= cycle_period) {
            cc->bbr_cycle_idx = (cc->bbr_cycle_idx + 1) % 8;
            cc->pacing_gain = probe_gains[cc->bbr_cycle_idx];
            cc->bbr_cycle_stamp_us = now_us;
        }
        if (now_us - cc->bbr_min_rtt_stamp_us >= 10000000ULL) {
            cc->bbr_mode = BBR_PROBE_RTT;
            cc->pacing_gain = 1.0;
            cc->bbr_probe_rtt_done_us = now_us + 200000ULL;
        }
    } else if (cc->bbr_mode == BBR_PROBE_RTT) {
        if (now_us >= cc->bbr_probe_rtt_done_us) {
            cc->bbr_min_rtt_stamp_us = now_us;
            cc->bbr_mode = BBR_PROBE_BW;
            cc->pacing_gain = probe_gains[cc->bbr_cycle_idx];
            cc->bbr_cycle_stamp_us = now_us;
        }
    }

    if (cc->bbr_mode == BBR_PROBE_RTT) {
        double probe_cwnd = fmax(MIN_CWND, (double)cc->ack_every_n);
        cc->cwnd = fmin(probe_cwnd, cc->max_cwnd);
    } else if (cc->bbr_mode == BBR_STARTUP) {
        cc->cwnd += (double)newly_acked;
        if (cc->btl_bw_pps > 0.0) {
            double cap = fmax(3.0 * bdp + eff_extra, (double)cc->ack_every_n * 2.0);
            if (cc->cwnd > cap) {
                cc->cwnd = cap;
            }
        }
    } else {
        bool wan_link = (cc->min_rtt_us >= 5000ULL && cc->min_rtt_us != UINT64_MAX);
        double cwnd_gain = wan_link
                               ? ((cc->pacing_gain > 1.0) ? 2.0 : 1.5)
                               : ((cc->pacing_gain > 1.0) ? 2.25 : 2.0);
        double target = cwnd_gain * bdp + eff_extra;
        if (target < 20.0) {
            target = 20.0;
        }
        cc->cwnd = target;
    }
}

void cc_on_ack(CongestionController *cc, uint32_t newly_acked,
               uint32_t base_seq, uint64_t rtt_us,
               uint32_t in_flight, uint64_t now_us) {
    if (rtt_us > 0) {
        if (rtt_us < cc->min_rtt_us) {
            cc->min_rtt_us = rtt_us;
            cc->bbr_min_rtt_stamp_us = now_us;
        }
        if (!cc->has_rtt) {
            cc->has_rtt = true;
            cc->srtt_us = rtt_us;
            cc->rttvar_us = rtt_us / 2;
        } else {
            uint64_t abs_err = (cc->srtt_us > rtt_us)
                                   ? (cc->srtt_us - rtt_us)
                                   : (rtt_us - cc->srtt_us);
            cc->rttvar_us = (3 * cc->rttvar_us + abs_err) / 4;
            cc->srtt_us = (7 * cc->srtt_us + rtt_us) / 8;
        }
        uint64_t var_term = (4 * cc->rttvar_us > 1000ULL) ? (4 * cc->rttvar_us) : 1000ULL;
        cc->rto_us = clamp_u64(cc->srtt_us + var_term + 5000ULL,
                               cc->rto_min_us, cc->rto_max_us);

        cc->rtt_sum_us += rtt_us;
        cc->rtt_samples++;
    }

    if (cc->in_recovery && base_seq >= cc->recovery_end_seq) {
        cc->in_recovery = false;
    }

    if (newly_acked == 0) {
        return;
    }

    switch (cc->algo) {
        case CC_RENO:
            if (cc->cwnd < cc->ssthresh) {
                cc->cwnd += (double)newly_acked;
            } else {
                cc->cwnd += (double)newly_acked / cc->cwnd;
            }
            break;

        case CC_CUBIC:
            if (cc->cwnd < cc->ssthresh) {
                cc->cwnd += (double)newly_acked;
            } else {
                if (cc->cubic_epoch_start_us == 0) {
                    cc->cubic_epoch_start_us = now_us;
                    cc->cubic_w_max = cc->cwnd;
                    cc->cubic_k = 0.0;
                }
                double t = (double)(now_us - cc->cubic_epoch_start_us) / 1e6;
                double dt = t - cc->cubic_k;
                double w_cubic = CUBIC_C * dt * dt * dt + cc->cubic_w_max;
                double reno_est = cc->cwnd + ((double)newly_acked / cc->cwnd);
                cc->cwnd = fmax(w_cubic, reno_est);
            }
            break;

        case CC_BBR:
            update_bbr(cc, newly_acked, rtt_us, in_flight, now_us);
            break;
    }

    cc->cwnd = clamp_cwnd(cc->cwnd, cc->max_cwnd);
    if (cc->cwnd > cc->peak_cwnd) {
        cc->peak_cwnd = cc->cwnd;
    }
}

void cc_on_loss(CongestionController *cc, uint32_t next_seq, uint64_t now_us) {
    if (cc->algo == CC_BBR) {
        if (cc->bbr_mode == BBR_STARTUP && cc->btl_bw_pps > 0.0 &&
            cc->min_rtt_us >= 5000ULL && cc->min_rtt_us != UINT64_MAX) {
            cc->bbr_mode = BBR_DRAIN;
            cc->pacing_gain = 0.35;
        }
        return;
    }
    if (cc->in_recovery || (now_us - cc->last_loss_us) < cc->srtt_us) {
        return;
    }

    cc->in_recovery = true;
    cc->recovery_end_seq = next_seq;
    cc->last_loss_us = now_us;

    switch (cc->algo) {
        case CC_RENO:
            cc->ssthresh = clamp_cwnd(cc->cwnd * 0.5, cc->max_cwnd);
            cc->cwnd = cc->ssthresh;
            break;

        case CC_CUBIC:
            cc->cubic_w_max = cc->cwnd;
            cc->cwnd = clamp_cwnd(cc->cwnd * 0.7, cc->max_cwnd);
            cc->ssthresh = cc->cwnd;
            cc->cubic_k = cbrt((0.3 * cc->cubic_w_max) / CUBIC_C);
            cc->cubic_epoch_start_us = now_us;
            break;

        case CC_BBR:
            break;
    }
}

uint64_t cc_pacing_interval_us(const CongestionController *cc) {
    if (!cc->pacing_enabled || cc->srtt_us < 200) {
        return 0;
    }
    if (cc->algo == CC_BBR && cc->btl_bw_pps > 0.0) {
        double rate = cc->pacing_gain * cc->btl_bw_pps;
        if (rate > 50000.0) {
            return 0;
        }
        if (rate > 1.0) {
            return (uint64_t)(1e6 / rate);
        }
    }
    /* RFC 9002 §7.7: 2.0x in Slow Start, 1.25x in Congestion Avoidance */
    double gain = (cc->cwnd < cc->ssthresh) ? 2.0 : 1.25;
    double denom = cc->cwnd * gain;
    if (denom < 1.0) {
        denom = 1.0;
    }
    uint64_t interval = (uint64_t)((double)cc->srtt_us / denom);
    return (interval < 20ULL) ? 0 : interval;
}

uint32_t cc_effective_window(const CongestionController *cc) {
    uint32_t w = (uint32_t)cc->cwnd;
    if (w < 4) {
        w = 4;
    }
    if ((double)w > cc->max_cwnd) {
        w = (uint32_t)cc->max_cwnd;
    }
    return w;
}

double cc_avg_rtt_ms(const CongestionController *cc) {
    if (cc->rtt_samples == 0) {
        return (double)cc->srtt_us / 1000.0;
    }
    return ((double)cc->rtt_sum_us / (double)cc->rtt_samples) / 1000.0;
}
