#ifndef VSI_CC_H
#define VSI_CC_H

/* Empirical Profile Tuning Notes (from congestion_m_exp matrix):
 * - wifi (57.55 MB bn.zip): BBR (max_window=256, ack_every_n=32) reached
 *   45.36 Mbps @ 47.7 ms avg_rtt (retx=262), beating TCP (32.2-43.8 Mbps @
 *   105-155 ms avg_rtt) and CUBIC (35.34 Mbps @ 30.8 ms avg_rtt).
 * - ethernet (1 Gbps Cat6 direct, 6.18 GB ubu.iso): NewReno (max_window=256,
 *   ack_every_n=16) reached 936.46-946.68 Mbps @ 2.8-4.4 ms avg_rtt (CUBIC
 *   934.6-937.0 Mbps), beating TCP (920.2-939.9 Mbps @ 4.4-5.3 ms avg_rtt).
 * - low_latency (1 Gbps Cat6 direct): BBR (max_window=128, ack_every_n=8) held
 *   0.32 ms avg_rtt (16x lower than TCP) while delivering 696.91 Mbps.
 */

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CC_RENO = 0,
    CC_CUBIC = 1,
    CC_BBR = 2
} CcAlgo;

typedef enum {
    BBR_STARTUP = 0,
    BBR_DRAIN = 1,
    BBR_PROBE_BW = 2,
    BBR_PROBE_RTT = 3
} BbrMode;

typedef struct {
    CcAlgo   algo;
    double   cwnd;
    double   ssthresh;
    double   max_cwnd;
    double   peak_cwnd;

    /* RTT estimation (microseconds) */
    bool     has_rtt;
    uint64_t srtt_us;
    uint64_t rttvar_us;
    uint64_t min_rtt_us;
    uint64_t rto_us;
    uint64_t rto_min_us;
    uint64_t rto_max_us;
    bool     pacing_enabled;
    uint64_t rtt_sum_us;
    uint64_t rtt_samples;

    /* Loss-recovery guard: at most one backoff per RTT */
    bool     in_recovery;
    uint32_t recovery_end_seq;
    uint64_t last_loss_us;

    /* CUBIC state */
    double   cubic_w_max;
    double   cubic_k;
    uint64_t cubic_epoch_start_us;

    /* BBR state */
    BbrMode  bbr_mode;
    double   btl_bw_pps;
    double   bw_samples[10];
    int      bw_idx;
    double   pacing_gain;
    int      bbr_cycle_idx;
    uint64_t bbr_cycle_stamp_us;
    uint64_t bbr_min_rtt_stamp_us;
    uint64_t bbr_round_start_us;
    uint32_t bbr_delivered_in_round;
    double   bbr_full_bw;
    int      bbr_full_bw_rounds;
    uint64_t bbr_probe_rtt_done_us;

    /* BBR ACK-aggregation compensation (extra_acked) */
    uint32_t extra_acked_samples[10];
    int      extra_acked_idx;
    uint32_t extra_acked;
    uint32_t ack_every_n;
} CongestionController;

int         cc_parse_algo(const char *name, CcAlgo *out);
const char *cc_algo_name(CcAlgo algo);

void     cc_init(CongestionController *cc, CcAlgo algo, uint32_t max_window, uint64_t now_us);
void     cc_init_config(CongestionController *cc, CcAlgo algo,
                          uint32_t max_window, uint32_t initial_cwnd,
                          uint32_t rto_min_ms, uint32_t rto_max_ms,
                          bool pacing_enabled, uint64_t now_us);
void     cc_set_ack_every(CongestionController *cc, uint32_t ack_every_n);
void     cc_on_ack(CongestionController *cc, uint32_t newly_acked,
                   uint32_t base_seq, uint64_t rtt_us,
                   uint32_t in_flight, uint64_t now_us);
void     cc_on_loss(CongestionController *cc, uint32_t next_seq, uint64_t now_us);
uint64_t cc_pacing_interval_us(const CongestionController *cc);
uint32_t cc_effective_window(const CongestionController *cc);
double   cc_avg_rtt_ms(const CongestionController *cc);

#ifdef __cplusplus
}
#endif

#endif // VSI_CC_H
