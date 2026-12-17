#define _GNU_SOURCE

#include "vsi_transfer.h"
#include "vsi_p2p_net.h"
#include "vsi_util.h"

#include <errno.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
/* macOS lacks ppoll(); emulate with poll() (sigmask unused by callers). */
static int ppoll(struct pollfd *fds, nfds_t nfds, const struct timespec *ts, const void *sigmask) {
    (void)sigmask;
    int ms = -1;
    if (ts) {
        long long t = (long long)ts->tv_sec * 1000LL + (ts->tv_nsec + 999999L) / 1000000L;
        ms = t > 0x7fffffffLL ? 0x7fffffff : (int)t;
    }
    return poll(fds, nfds, ms);
}
#endif

#define MAX_SLOT_RETRIES   40
#define MAX_RETX_PER_PASS  8
#define RTO_SCAN_INTERVAL  2000
#define HS_MAX_RETRIES     10
#define HS_TIMEOUT_MS      500
#define FIN_MAX_RETRIES    12
#define FIN_TIMEOUT_MS     250
#define SEND_FILE_BUF_SZ   (256 * 1024)
#define RECV_FILE_BUF_SZ   (256 * 1024)
#define RECV_DRAIN_BATCH   64
#define RECV_POLL_IDLE_MS  5
#define RECV_IDLE_ABORT_US 20000000ULL

typedef enum {
    SLOT_EMPTY = 0,
    SLOT_IN_FLIGHT = 1,
    SLOT_ACKED = 2
} SlotState;

typedef struct {
    SlotState state;
    uint32_t  seq;
    size_t    len;
    size_t    pkt_len;
    uint64_t  sent_us;
    int       retries;
    bool      retransmitted;
    uint8_t   pkt[MAX_PACKET_V3];
} SendSlot;

typedef struct {
    bool     occupied;
    uint32_t seq;
    size_t   len;
    uint8_t  data[MAX_PAYLOAD_V3];
} RecvSlot;

static uint64_t xfer_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000ULL);
}

static void configure_sockbufs(int sockfd, uint32_t kb) {
    int buf_sz = (int)(kb * 1024U);
    setsockopt(sockfd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(sockfd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    int actual_snd = 0;
    int actual_rcv = 0;
    socklen_t optlen = sizeof(int);
    if (getsockopt(sockfd, SOL_SOCKET, SO_SNDBUF, &actual_snd, &optlen) == 0 &&
        getsockopt(sockfd, SOL_SOCKET, SO_RCVBUF, &actual_rcv, &optlen) == 0) {
        if (actual_snd < buf_sz || actual_rcv < buf_sz) {
            static bool warned_clamp = false;
            if (!warned_clamp) {
                warned_clamp = true;
                p2p_log("Transfer",
                        "Warning: socket buffer clamped (requested=%d B, snd=%d B, rcv=%d B; check net.core.rmem_max/wmem_max)",
                        buf_sz, actual_snd, actual_rcv);
            }
        }
    }
}

static int send_slot_packet(const P2PEstablishedLink *link, const SendSlot *slot) {
    ssize_t sent = sendto(link->udp_sockfd, slot->pkt, slot->pkt_len, 0,
                          (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
    return (sent < 0) ? -1 : 0;
}

static void pump_ws_keepalive(P2PWsClient *ws) {
    if (ws == NULL || !ws->connected || ws->sockfd < 0) {
        return;
    }
    char ws_buf[2048];
    if (p2p_ws_recv_text(ws, ws_buf, sizeof(ws_buf)) < 0) {
        printf("\n");
        p2p_log("Transfer", "Warning: signaling WebSocket closed during transfer");
    }
}

static int do_transfer_handshake(const P2PEstablishedLink *link,
                                 uint16_t req_window, uint16_t req_ack_every,
                                 uint64_t file_size, const char *dst_path,
                                 uint16_t *agreed_window, uint16_t *agreed_ack_every,
                                 uint64_t *hs_rtt_us) {
    uint8_t tx_buf[MAX_PACKET_V3];
    ssize_t hello_len = encode_hello_v3(tx_buf, sizeof(tx_buf), link->conn_id,
                                        req_window, req_ack_every,
                                        file_size, dst_path);
    if (hello_len < 0) {
        return -1;
    }

    struct pollfd pfd = { .fd = link->udp_sockfd, .events = POLLIN };
    uint8_t rx_buf[MAX_PACKET_V3];

    for (int attempt = 1; attempt <= HS_MAX_RETRIES; attempt++) {
        uint64_t t_sent = xfer_now_us();
        if (sendto(link->udp_sockfd, tx_buf, (size_t)hello_len, 0,
                   (const struct sockaddr *)&link->peer_addr, link->peer_addr_len) < 0) {
            perror("sendto HELLO failed");
            return -1;
        }

        uint64_t deadline = t_sent + (uint64_t)HS_TIMEOUT_MS * 1000ULL;
        while (true) {
            uint64_t t = xfer_now_us();
            if (t >= deadline) {
                break;
            }
            int wait_ms = (int)((deadline - t + 999ULL) / 1000ULL);
            int pr = poll(&pfd, 1, wait_ms);
            if (pr <= 0) {
                break;
            }

            ssize_t n = recvfrom(link->udp_sockfd, rx_buf, sizeof(rx_buf), MSG_DONTWAIT, NULL, NULL);
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                continue;
            }

            PacketV3 pkt;
            if (decode_packet_v3(rx_buf, (size_t)n, &pkt) < 0 ||
                pkt.conn_id != link->conn_id || pkt.type != PKT_HELLO_ACK) {
                continue;
            }

            if (pkt.status != HELLO_OK) {
                p2p_log("Transfer", "Handshake rejected by peer (status=%u)", pkt.status);
                return -1;
            }

            *agreed_window = (pkt.max_window > 0 && pkt.max_window < req_window)
                                 ? pkt.max_window
                                 : req_window;
            *agreed_ack_every = pkt.ack_every;
            *hs_rtt_us = xfer_now_us() - t_sent;
            if (*hs_rtt_us == 0) {
                *hs_rtt_us = 1;
            }
            return 0;
        }
    }

    p2p_log("Transfer", "ERROR Handshake timed out after %d attempts", HS_MAX_RETRIES);
    return -1;
}

static void print_sender_progress(const char *algo_name, size_t done, size_t total,
                                  int *last_pct, uint32_t cwnd, uint64_t srtt_us,
                                  uint64_t retx, struct timespec t_start) {
    int pct = (total > 0) ? (int)(((unsigned long long)done * 100ULL) / total) : 100;
    if (pct > 100) pct = 100;
    if (pct < 0) pct = 0;
    if (pct == *last_pct) {
        return;
    }
    *last_pct = pct;

    struct timespec t_cur;
    clock_gettime(CLOCK_MONOTONIC, &t_cur);
    double elapsed_s = elapsed_sec(t_start, t_cur);

    const int width = 28;
    int filled = (pct * width) / 100;
    char bar[29];
    for (int i = 0; i < width; i++) {
        bar[i] = (i < filled) ? '#' : '.';
    }
    bar[width] = '\0';

    double done_mb = (double)done / (1024.0 * 1024.0);
    double total_mb = (double)total / (1024.0 * 1024.0);
    double mbps = (elapsed_s > 0.001) ? (((double)done * 8.0) / (elapsed_s * 1000000.0)) : 0.0;
    double rtt_ms = (double)srtt_us / 1000.0;
    printf("\r[VSI-TX:%s] [%s] %3d%% (%.2f/%.2f MB) %.2f Mbps cwnd=%u rtt=%.2fms retx=%llu   ",
           algo_name, bar, pct, done_mb, total_mb, mbps, cwnd, rtt_ms,
           (unsigned long long)retx);
    fflush(stdout);
}

static void print_recv_progress(size_t done, uint64_t total, int *last_pct,
                                struct timespec t_start) {
    int pct = (total > 0) ? (int)(((unsigned long long)done * 100ULL) / total) : 100;
    if (pct > 100) pct = 100;
    if (pct < 0) pct = 0;
    if (pct == *last_pct) {
        return;
    }
    *last_pct = pct;

    struct timespec t_cur;
    clock_gettime(CLOCK_MONOTONIC, &t_cur);
    double elapsed_s = elapsed_sec(t_start, t_cur);

    const int width = 28;
    int filled = (pct * width) / 100;
    char bar[29];
    for (int i = 0; i < width; i++) {
        bar[i] = (i < filled) ? '#' : '.';
    }
    bar[width] = '\0';

    double done_mb = (double)done / (1024.0 * 1024.0);
    double total_mb = (double)total / (1024.0 * 1024.0);
    double mbps = (elapsed_s > 0.001) ? (((double)done * 8.0) / (elapsed_s * 1000000.0)) : 0.0;
    printf("\r[VSI-RX] [%s] %3d%% (%.2f/%.2f MB) %.2f Mbps   ",
           bar, pct, done_mb, total_mb, mbps);
    fflush(stdout);
}

static int send_fin_and_wait(const P2PEstablishedLink *link, uint32_t fin_seq) {
    uint8_t fin_buf[HEADER_SIZE_V3];
    ssize_t fin_len = encode_fin_v3(fin_buf, sizeof(fin_buf), link->conn_id, fin_seq);
    if (fin_len < 0) {
        return -1;
    }

    struct pollfd pfd = { .fd = link->udp_sockfd, .events = POLLIN };
    uint8_t rx_buf[MAX_PACKET_V3];

    for (int attempt = 1; attempt <= FIN_MAX_RETRIES; attempt++) {
        if (sendto(link->udp_sockfd, fin_buf, (size_t)fin_len, 0,
                   (const struct sockaddr *)&link->peer_addr, link->peer_addr_len) < 0) {
            perror("sendto FIN failed");
            return -1;
        }

        uint64_t deadline = xfer_now_us() + (uint64_t)FIN_TIMEOUT_MS * 1000ULL;
        while (true) {
            uint64_t t = xfer_now_us();
            if (t >= deadline) {
                break;
            }
            int wait_ms = (int)((deadline - t + 999ULL) / 1000ULL);
            int pr = poll(&pfd, 1, wait_ms);
            if (pr <= 0) {
                break;
            }
            ssize_t n = recvfrom(link->udp_sockfd, rx_buf, sizeof(rx_buf), MSG_DONTWAIT, NULL, NULL);
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                continue;
            }
            PacketV3 pkt;
            if (decode_packet_v3(rx_buf, (size_t)n, &pkt) == 0 &&
                pkt.conn_id == link->conn_id &&
                pkt.type == PKT_SACK_V3 && pkt.seq >= fin_seq + 1) {
                return 0;
            }
        }
    }

    p2p_log("Transfer", "ERROR Failed to receive FIN ACK for seq=%u", fin_seq);
    return -1;
}

static uint64_t backoff_rto_us(const CongestionController *cc, int retries) {
    uint32_t shift = (retries > 0 && retries < 6) ? (uint32_t)retries : (retries >= 6 ? 6U : 0U);
    uint64_t r = cc->rto_us << shift;
    if (r > cc->rto_max_us) {
        r = cc->rto_max_us;
    }
    return r;
}

int vsi_transfer_send_file(const P2PEstablishedLink *link,
                           const char *src_path, const char *dst_path,
                           const CcConfig *cc_cfg, P2PWsClient *ws) {
    if (link == NULL || link->udp_sockfd < 0 || src_path == NULL || dst_path == NULL || cc_cfg == NULL) {
        return -1;
    }

    FILE *fp = fopen(src_path, "rb");
    if (fp == NULL) {
        perror("fopen src_path failed");
        return -1;
    }
    setvbuf(fp, NULL, _IOFBF, SEND_FILE_BUF_SZ);

    struct stat st;
    if (fstat(fileno(fp), &st) < 0) {
        perror("fstat failed");
        fclose(fp);
        return -1;
    }
    size_t file_size = (size_t)st.st_size;

    CcConfig cfg = *cc_cfg;
    configure_sockbufs(link->udp_sockfd, cfg.socket_buf_kb);

    char peer_s[96];
    p2p_format_sockaddr(&link->peer_addr, peer_s, sizeof(peer_s));
    p2p_log("Transfer", "Initiating send_file '%s' (%.2f MB) -> %s:'%s' (profile=%s, algo=%s)",
            src_path, (double)file_size / (1024.0 * 1024.0), peer_s, dst_path,
            cfg.profile_name, cc_algo_name(cfg.algo));

    uint16_t agreed_window = (uint16_t)cfg.max_window;
    uint16_t agreed_ack_every = (uint16_t)cfg.ack_every_n;
    uint64_t hs_rtt_us = 0;

    if (do_transfer_handshake(link, (uint16_t)cfg.max_window, (uint16_t)cfg.ack_every_n,
                              (uint64_t)file_size, dst_path,
                              &agreed_window, &agreed_ack_every, &hs_rtt_us) < 0) {
        fclose(fp);
        return -1;
    }

    uint32_t max_window = agreed_window;
    SendSlot *slots = calloc(max_window, sizeof(SendSlot));
    if (slots == NULL) {
        perror("calloc slots failed");
        fclose(fp);
        return -1;
    }

    CongestionController cc;
    uint64_t t_init = xfer_now_us();
    cc_init_config(&cc, cfg.algo, max_window, cfg.initial_cwnd,
                   cfg.rto_min_ms, cfg.rto_max_ms, cfg.pacing_enabled, t_init);
    cc_set_ack_every(&cc, agreed_ack_every);
    cc_on_ack(&cc, 0, 0, hs_rtt_us, 0, t_init);

    p2p_log("Transfer", "Transfer handshake OK (conn_id=%016llx, win=%u, ack_every=%u, hs_rtt=%.2fms)",
            (unsigned long long)link->conn_id, max_window, agreed_ack_every,
            (double)hs_rtt_us / 1000.0);

    uint32_t base = 0;
    uint32_t next_seq = 0;
    uint32_t packets_in_flight = 0;
    bool eof_reached = false;
    size_t total_bytes = 0;
    size_t acked_bytes = 0;
    uint64_t total_retx = 0;
    int last_pct = -1;
    uint64_t next_send_us = t_init;
    uint64_t last_rto_scan_us = t_init;
    uint32_t peer_max_seq = max_window;
    uint64_t last_win_probe_us = t_init;

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    struct pollfd pfds[2];
    pfds[0].fd = link->udp_sockfd;
    pfds[0].events = POLLIN;
    nfds_t nfds = 1;
    if (ws != NULL && ws->connected && ws->sockfd >= 0) {
        pfds[1].fd = ws->sockfd;
        pfds[1].events = POLLIN;
        nfds = 2;
    }
    uint8_t rx_buf[MAX_PACKET_V3];

    while (!eof_reached || base < next_seq) {
        uint64_t t_now = xfer_now_us();
        uint32_t eff_win = cc_effective_window(&cc);

        while (!eof_reached && (next_seq - base) < max_window &&
               next_seq < peer_max_seq &&
               packets_in_flight < eff_win) {
            t_now = xfer_now_us();
            if (t_now < next_send_us) {
                break;
            }

            SendSlot *slot = &slots[next_seq % max_window];
            size_t bytes_read = fread(slot->pkt + HEADER_SIZE_V3, 1, MAX_PAYLOAD_V3, fp);
            if (bytes_read > 0) {
                ssize_t enc = encode_data_v3(slot->pkt, sizeof(slot->pkt),
                                             link->conn_id, next_seq, NULL, bytes_read);
                if (enc < 0) {
                    free(slots);
                    fclose(fp);
                    return -1;
                }
                slot->state = SLOT_IN_FLIGHT;
                slot->seq = next_seq;
                slot->len = bytes_read;
                slot->pkt_len = (size_t)enc;
                slot->sent_us = t_now;
                slot->retries = 0;
                slot->retransmitted = false;

                if (send_slot_packet(link, slot) < 0) {
                    perror("sendto failed");
                    free(slots);
                    fclose(fp);
                    return -1;
                }
                total_bytes += bytes_read;
                next_seq++;
                packets_in_flight++;

                uint64_t pacing = cc_pacing_interval_us(&cc);
                next_send_us = (t_now > next_send_us ? t_now : next_send_us) + pacing;
                eff_win = cc_effective_window(&cc);
            } else {
                if (ferror(fp)) {
                    perror("fread failed");
                    free(slots);
                    fclose(fp);
                    return -1;
                }
                eof_reached = true;
            }
        }

        t_now = xfer_now_us();
        if (!eof_reached && packets_in_flight == 0 && next_seq >= peer_max_seq &&
            (t_now - last_win_probe_us) >= 200000ULL) {
            uint8_t probe_buf[WINDOW_UPDATE_SIZE];
            ssize_t plen = encode_window_update_v3(probe_buf, sizeof(probe_buf), link->conn_id, 0);
            if (plen > 0) {
                sendto(link->udp_sockfd, probe_buf, (size_t)plen, 0,
                       (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
            }
            last_win_probe_us = t_now;
        }

        struct timespec ts_wait = { .tv_sec = 0, .tv_nsec = 5000000L };
        t_now = xfer_now_us();
        if (!eof_reached && (next_seq - base) < max_window &&
            next_seq < peer_max_seq &&
            packets_in_flight < eff_win) {
            if (t_now >= next_send_us) {
                ts_wait.tv_nsec = 0;
            } else {
                uint64_t wait_us = next_send_us - t_now;
                if (wait_us > 5000ULL) {
                    wait_us = 5000ULL;
                }
                ts_wait.tv_nsec = (long)(wait_us * 1000ULL);
            }
        }

        if (ppoll(pfds, nfds, &ts_wait, NULL) > 0) {
            if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
                pump_ws_keepalive(ws);
                if (!ws->connected) {
                    nfds = 1;
                }
            }
            if (pfds[0].revents & POLLIN) {
            while (true) {
                ssize_t n = recvfrom(link->udp_sockfd, rx_buf, sizeof(rx_buf), MSG_DONTWAIT, NULL, NULL);
                if (n < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) {
                        break;
                    }
                    break;
                }

                PacketV3 pkt;
                if (decode_packet_v3(rx_buf, (size_t)n, &pkt) < 0 ||
                    pkt.conn_id != link->conn_id) {
                    continue;
                }
                if (pkt.type == PKT_WINDOW_UPDATE) {
                    if (pkt.max_seq_allowed > peer_max_seq) {
                        peer_max_seq = pkt.max_seq_allowed;
                    }
                    continue;
                }
                if (pkt.type != PKT_SACK_V3) {
                    continue;
                }
                if (pkt.max_seq_allowed > peer_max_seq) {
                    peer_max_seq = pkt.max_seq_allowed;
                }

                uint64_t rx_now = xfer_now_us();
                uint32_t newly_acked = 0;
                uint64_t rtt_sample = 0;
                uint32_t largest_acked = 0;
                bool has_largest = false;

                uint32_t cum_target = (pkt.seq < next_seq) ? pkt.seq : next_seq;
                while (base < cum_target) {
                    SendSlot *slot = &slots[base % max_window];
                    if (slot->state != SLOT_EMPTY) {
                        if (slot->state == SLOT_IN_FLIGHT) {
                            newly_acked++;
                            if (packets_in_flight > 0) {
                                packets_in_flight--;
                            }
                            if (!slot->retransmitted && rx_now > slot->sent_us) {
                                rtt_sample = rx_now - slot->sent_us;
                            }
                        }
                        acked_bytes += slot->len;
                        slot->state = SLOT_EMPTY;
                    }
                    largest_acked = base;
                    has_largest = true;
                    base++;
                }

                for (uint8_t r = 0; r < pkt.num_ranges; r++) {
                    uint32_t start = pkt.ranges[r].start;
                    uint32_t end = pkt.ranges[r].end;
                    if (start > end || next_seq == 0 || end < base) {
                        continue;
                    }
                    if (start < base) start = base;
                    if (end >= next_seq) end = next_seq - 1;
                    if (!has_largest || end > largest_acked) {
                        largest_acked = end;
                        has_largest = true;
                    }
                    for (uint32_t s = start; s <= end; s++) {
                        SendSlot *slot = &slots[s % max_window];
                        if (slot->state == SLOT_IN_FLIGHT && slot->seq == s) {
                            slot->state = SLOT_ACKED;
                            newly_acked++;
                            if (packets_in_flight > 0) {
                                packets_in_flight--;
                            }
                            if (!slot->retransmitted && rx_now > slot->sent_us) {
                                rtt_sample = rx_now - slot->sent_us;
                            }
                        }
                    }
                }

                while (base < next_seq) {
                    SendSlot *slot = &slots[base % max_window];
                    if (slot->state != SLOT_ACKED) {
                        break;
                    }
                    acked_bytes += slot->len;
                    slot->state = SLOT_EMPTY;
                    base++;
                }

                cc_on_ack(&cc, newly_acked, base, rtt_sample, packets_in_flight, rx_now);

                if (has_largest && largest_acked > base) {
                    uint64_t first_thresh = (cc.srtt_us / 2) + (2 * cc.rttvar_us);
                    if (first_thresh < 2000ULL) first_thresh = 2000ULL;

                    bool hole_lost = false;
                    int retx_count = 0;
                    for (uint32_t s = base; s < largest_acked && retx_count < MAX_RETX_PER_PASS; s++) {
                        SendSlot *slot = &slots[s % max_window];
                        if (slot->state != SLOT_IN_FLIGHT) {
                            continue;
                        }
                        uint64_t thresh = slot->retransmitted
                                              ? backoff_rto_us(&cc, slot->retries)
                                              : first_thresh;
                        if (thresh < 10000ULL && slot->retransmitted) {
                            thresh = 10000ULL;
                        }
                        if ((rx_now - slot->sent_us) >= thresh) {
                            slot->retries++;
                            if (slot->retries > MAX_SLOT_RETRIES) {
                                printf("\n");
                                p2p_log("Transfer", "ERROR Max retries exceeded for seq=%u", slot->seq);
                                free(slots);
                                fclose(fp);
                                return -1;
                            }
                            if (send_slot_packet(link, slot) < 0) {
                                perror("sendto hole retransmit failed");
                                free(slots);
                                fclose(fp);
                                return -1;
                            }
                            slot->sent_us = rx_now;
                            slot->retransmitted = true;
                            total_retx++;
                            retx_count++;
                            hole_lost = true;
                        }
                    }
                    if (hole_lost) {
                        cc_on_loss(&cc, next_seq, rx_now);
                    }
                }

                print_sender_progress(cc_algo_name(cfg.algo), acked_bytes, file_size, &last_pct,
                                      cc_effective_window(&cc), cc.srtt_us, total_retx,
                                      t_start);
            }
            }
        }

        t_now = xfer_now_us();
        if ((t_now - last_rto_scan_us) >= RTO_SCAN_INTERVAL) {
            last_rto_scan_us = t_now;
            bool rto_lost = false;
            int retx_count = 0;
            for (uint32_t s = base; s < next_seq && retx_count < MAX_RETX_PER_PASS; s++) {
                SendSlot *slot = &slots[s % max_window];
                if (slot->state == SLOT_IN_FLIGHT) {
                    uint64_t slot_rto = backoff_rto_us(&cc, slot->retries);
                    if ((t_now - slot->sent_us) >= slot_rto) {
                        slot->retries++;
                        if (slot->retries > MAX_SLOT_RETRIES) {
                            printf("\n");
                            p2p_log("Transfer", "ERROR Max retries exceeded for seq=%u", slot->seq);
                            free(slots);
                            fclose(fp);
                            return -1;
                        }
                        if (send_slot_packet(link, slot) < 0) {
                            perror("sendto RTO retransmit failed");
                            free(slots);
                            fclose(fp);
                            return -1;
                        }
                        slot->sent_us = t_now;
                        slot->retransmitted = true;
                        total_retx++;
                        retx_count++;
                        rto_lost = true;
                    }
                }
            }
            if (rto_lost) {
                cc_on_loss(&cc, next_seq, t_now);
            }
        }
    }

    if (send_fin_and_wait(link, next_seq) < 0) {
        free(slots);
        fclose(fp);
        return -1;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    if (last_pct >= 0) {
        printf("\n");
    }

    char tag[64];
    snprintf(tag, sizeof(tag), "VSI-P2P:%s Sender", cc_algo_name(cfg.algo));
    print_summary(tag, total_bytes, elapsed_sec(t_start, t_end));

    double min_rtt_ms = (cc.min_rtt_us != UINT64_MAX) ? ((double)cc.min_rtt_us / 1000.0) : 0.0;
    double avg_rtt_ms = cc_avg_rtt_ms(&cc);
    printf("[VSI-P2P:%s Stats] peak_cwnd=%.1f min_rtt=%.2fms avg_rtt=%.2fms retransmits=%llu\n",
           cc_algo_name(cfg.algo), cc.peak_cwnd, min_rtt_ms, avg_rtt_ms,
           (unsigned long long)total_retx);
    fflush(stdout);

    free(slots);
    fclose(fp);
    return 0;
}

static uint8_t build_sack_ranges(const RecvSlot *slots, uint32_t max_window,
                                 uint32_t expected_seq, uint32_t ooo_buffered,
                                 SackRangeV3 *ranges) {
    if (ooo_buffered == 0) {
        return 0;
    }

    uint8_t count = 0;
    bool in_run = false;
    uint32_t run_start = 0, run_end = 0;

    for (uint32_t off = 1; off < max_window; off++) {
        uint32_t s = expected_seq + off;
        const RecvSlot *slot = &slots[s % max_window];
        bool present = (slot->occupied && slot->seq == s);
        if (present) {
            if (!in_run) {
                in_run = true;
                run_start = s;
            }
            run_end = s;
        } else if (in_run) {
            if (count < MAX_SACK_RANGES_V3) {
                ranges[count].start = run_start;
                ranges[count].end = run_end;
                count++;
            }
            in_run = false;
        }
    }
    if (in_run && count < MAX_SACK_RANGES_V3) {
        ranges[count].start = run_start;
        ranges[count].end = run_end;
        count++;
    }
    return count;
}

static uint32_t compute_max_seq_allowed(uint32_t max_window, uint32_t ack_every_n,
                                        uint32_t expected_seq, uint32_t ooo_buffered,
                                        bool disk_stalled) {
    uint32_t free_slots = (max_window > ooo_buffered) ? (max_window - ooo_buffered) : 0;
    if (disk_stalled) {
        uint32_t half = free_slots / 2;
        free_slots = (half > ack_every_n) ? half : ack_every_n;
        if (free_slots > max_window) {
            free_slots = max_window;
        }
    }
    return expected_seq + free_slots;
}

static void recv_send_sack(const P2PEstablishedLink *link, uint32_t cum_ack,
                           uint32_t max_seq_allowed, const SackRangeV3 *ranges, uint8_t nr) {
    uint8_t buf[MAX_SACK_PACKET_V3];
    ssize_t len = encode_sack_v3(buf, sizeof(buf), link->conn_id,
                                 cum_ack, max_seq_allowed, ranges, nr);
    if (len > 0) {
        sendto(link->udp_sockfd, buf, (size_t)len, 0,
               (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
    }
}

static void recv_send_window_update(const P2PEstablishedLink *link, uint32_t max_seq_allowed) {
    uint8_t buf[WINDOW_UPDATE_SIZE];
    ssize_t len = encode_window_update_v3(buf, sizeof(buf), link->conn_id, max_seq_allowed);
    if (len > 0) {
        sendto(link->udp_sockfd, buf, (size_t)len, 0,
               (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
    }
}

static void recv_send_hello_ack(const P2PEstablishedLink *link, uint16_t win,
                                uint16_t ack_every, uint8_t status) {
    uint8_t buf[HELLO_ACK_SIZE];
    ssize_t len = encode_hello_ack_v3(buf, sizeof(buf), link->conn_id, win, ack_every, status);
    if (len > 0) {
        sendto(link->udp_sockfd, buf, (size_t)len, 0,
               (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
    }
}

int vsi_transfer_recv_file(const P2PEstablishedLink *link,
                           const PacketV3 *hello_pkt,
                           const CcConfig *cc_cfg, P2PWsClient *ws) {
    if (link == NULL || link->udp_sockfd < 0 || hello_pkt == NULL || cc_cfg == NULL) {
        return -1;
    }

    const char *dst_path = hello_pkt->filename;
    if (dst_path[0] == '\0') {
        recv_send_hello_ack(link, 0, 0, HELLO_ERR);
        return -1;
    }

    configure_sockbufs(link->udp_sockfd, cc_cfg->socket_buf_kb);

    uint32_t agreed_win = (hello_pkt->max_window >= 16 && hello_pkt->max_window < cc_cfg->max_window)
                              ? hello_pkt->max_window
                              : cc_cfg->max_window;
    uint32_t ack_every_n = (cc_cfg->ack_every_n <= agreed_win) ? cc_cfg->ack_every_n : agreed_win;

    FILE *fp = fopen(dst_path, "wb");
    if (fp == NULL) {
        perror("fopen destination path failed");
        recv_send_hello_ack(link, 0, 0, HELLO_ERR);
        return -1;
    }
    setvbuf(fp, NULL, _IOFBF, RECV_FILE_BUF_SZ);

    RecvSlot *slots = calloc(agreed_win, sizeof(RecvSlot));
    if (slots == NULL) {
        fclose(fp);
        recv_send_hello_ack(link, 0, 0, HELLO_ERR);
        return -1;
    }

    p2p_log("Transfer", "Incoming file -> '%s' (%.2f MB, win=%u, ack_every=%u)",
            dst_path, (double)hello_pkt->file_size / (1024.0 * 1024.0),
            agreed_win, ack_every_n);
    recv_send_hello_ack(link, (uint16_t)agreed_win, (uint16_t)ack_every_n, HELLO_OK);

    uint32_t expected_seq = 0;
    uint32_t max_seq_allowed = agreed_win;
    uint32_t unacked_count = 0;
    uint32_t ooo_count = 0;
    uint32_t ooo_buffered = 0;
    size_t total_bytes = 0;
    int last_pct = -1;
    bool started = false;
    struct timespec t_start = {0, 0}, t_end = {0, 0};
    uint64_t last_rx_us = xfer_now_us();

    struct pollfd pfds[2];
    pfds[0].fd = link->udp_sockfd;
    pfds[0].events = POLLIN;
    nfds_t nfds = 1;
    if (ws != NULL && ws->connected && ws->sockfd >= 0) {
        pfds[1].fd = ws->sockfd;
        pfds[1].events = POLLIN;
        nfds = 2;
    }
    uint8_t rx_buf[MAX_PACKET_V3];
    bool done = false;
    int exit_code = 0;

    while (!done) {
        int pr = poll(pfds, nfds, RECV_POLL_IDLE_MS);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            perror("poll failed");
            exit_code = -1;
            break;
        }

        if (pr > 0 && nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            pump_ws_keepalive(ws);
            if (!ws->connected) {
                nfds = 1;
            }
            if (!(pfds[0].revents & POLLIN)) {
                continue;
            }
        }

        uint64_t t_now = xfer_now_us();
        if (pr == 0) {
            if (unacked_count > 0) {
                SackRangeV3 ranges[MAX_SACK_RANGES_V3];
                uint8_t nr = build_sack_ranges(slots, agreed_win, expected_seq,
                                               ooo_buffered, ranges);
                max_seq_allowed = compute_max_seq_allowed(agreed_win, ack_every_n,
                                                          expected_seq, ooo_buffered, false);
                recv_send_sack(link, expected_seq, max_seq_allowed, ranges, nr);
                unacked_count = 0;
            } else {
                uint32_t new_max = compute_max_seq_allowed(agreed_win, ack_every_n,
                                                           expected_seq, ooo_buffered, false);
                if (new_max > max_seq_allowed) {
                    max_seq_allowed = new_max;
                    recv_send_window_update(link, max_seq_allowed);
                }
            }
            if ((t_now - last_rx_us) >= RECV_IDLE_ABORT_US) {
                printf("\n");
                p2p_log("Transfer", "ERROR Receive idle timeout (20s)");
                exit_code = -1;
                break;
            }
            continue;
        }

        bool any_valid = false;
        bool batch_wrote = false;
        uint64_t batch_t0 = t_now;

        for (int batch = 0; batch < RECV_DRAIN_BATCH && !done; batch++) {
            ssize_t n = recvfrom(link->udp_sockfd, rx_buf, sizeof(rx_buf), MSG_DONTWAIT, NULL, NULL);
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                break;
            }

            PacketV3 pkt;
            if (decode_packet_v3(rx_buf, (size_t)n, &pkt) < 0 ||
                pkt.conn_id != link->conn_id) {
                continue;
            }

            any_valid = true;

            if (pkt.type == PKT_HELLO && expected_seq == 0) {
                recv_send_hello_ack(link, (uint16_t)agreed_win, (uint16_t)ack_every_n, HELLO_OK);
                continue;
            }

            if (pkt.type == PKT_WINDOW_UPDATE) {
                max_seq_allowed = compute_max_seq_allowed(agreed_win, ack_every_n,
                                                          expected_seq, ooo_buffered, false);
                recv_send_window_update(link, max_seq_allowed);
                continue;
            }

            if (pkt.type == PKT_DATA_V3) {
                if (!started) {
                    clock_gettime(CLOCK_MONOTONIC, &t_start);
                    started = true;
                }

                bool send_sack_now = false;
                bool disk_stalled = false;

                if (pkt.seq == expected_seq) {
                    if (pkt.payload_len > 0) {
                        if (fwrite(pkt.payload, 1, pkt.payload_len, fp) != pkt.payload_len) {
                            perror("fwrite failed");
                            exit_code = -1;
                            done = true;
                            break;
                        }
                        batch_wrote = true;
                        total_bytes += pkt.payload_len;
                    }
                    expected_seq++;
                    unacked_count++;
                    ooo_count = 0;

                    while (true) {
                        RecvSlot *slot = &slots[expected_seq % agreed_win];
                        if (!slot->occupied || slot->seq != expected_seq) {
                            break;
                        }
                        if (slot->len > 0) {
                            if (fwrite(slot->data, 1, slot->len, fp) != slot->len) {
                                perror("fwrite failed");
                                exit_code = -1;
                                done = true;
                                break;
                            }
                            batch_wrote = true;
                            total_bytes += slot->len;
                        }
                        slot->occupied = false;
                        if (ooo_buffered > 0) {
                            ooo_buffered--;
                        }
                        expected_seq++;
                        unacked_count++;
                    }
                    if (done) {
                        break;
                    }
                } else if (pkt.seq > expected_seq && pkt.seq < expected_seq + agreed_win) {
                    RecvSlot *slot = &slots[pkt.seq % agreed_win];
                    if (!slot->occupied || slot->seq != pkt.seq) {
                        if (!slot->occupied) {
                            ooo_buffered++;
                        }
                        slot->occupied = true;
                        slot->seq = pkt.seq;
                        slot->len = pkt.payload_len;
                        if (pkt.payload_len > 0) {
                            memcpy(slot->data, pkt.payload, pkt.payload_len);
                        }
                    }
                    ooo_count++;
                    if (ooo_count <= 3 || (ooo_count % 4) == 0) {
                        send_sack_now = true;
                    }
                } else if (pkt.seq < expected_seq) {
                    send_sack_now = true;
                }

                if (send_sack_now || unacked_count >= ack_every_n) {
                    if (batch_wrote) {
                        uint64_t t_chk = xfer_now_us();
                        if ((t_chk - batch_t0) >= 5000ULL) {
                            disk_stalled = true;
                        }
                        batch_t0 = t_chk;
                        batch_wrote = false;
                        last_rx_us = t_chk;
                    }
                    SackRangeV3 ranges[MAX_SACK_RANGES_V3];
                    uint8_t nr = build_sack_ranges(slots, agreed_win, expected_seq,
                                                   ooo_buffered, ranges);
                    max_seq_allowed = compute_max_seq_allowed(agreed_win, ack_every_n,
                                                              expected_seq, ooo_buffered, disk_stalled);
                    recv_send_sack(link, expected_seq, max_seq_allowed, ranges, nr);
                    unacked_count = 0;

                    print_recv_progress(total_bytes, hello_pkt->file_size, &last_pct, t_start);
                }
            } else if (pkt.type == PKT_FIN_V3) {
                if (pkt.seq == expected_seq) {
                    fflush(fp);
                    struct timespec ts_gap = {0, 2000000L};
                    for (int k = 0; k < 3; k++) {
                        recv_send_sack(link, expected_seq + 1,
                                       expected_seq + agreed_win, NULL, 0);
                        if (k < 2) {
                            nanosleep(&ts_gap, NULL);
                        }
                    }

                    clock_gettime(CLOCK_MONOTONIC, &t_end);
                    if (!started) {
                        t_start = t_end;
                    }
                    print_recv_progress(total_bytes, hello_pkt->file_size, &last_pct, t_start);
                    if (last_pct >= 0) {
                        printf("\n");
                    }
                    print_summary("VSI-P2P Receiver", total_bytes, elapsed_sec(t_start, t_end));
                    fflush(stdout);
                    done = true;
                } else {
                    SackRangeV3 ranges[MAX_SACK_RANGES_V3];
                    uint8_t nr = build_sack_ranges(slots, agreed_win, expected_seq,
                                                   ooo_buffered, ranges);
                    max_seq_allowed = compute_max_seq_allowed(agreed_win, ack_every_n,
                                                              expected_seq, ooo_buffered, false);
                    recv_send_sack(link, expected_seq, max_seq_allowed, ranges, nr);
                }
            } else if (pkt.type == PKT_CLOSE_V3) {
                exit_code = -1;
                done = true;
            }
        }

        if (!done && any_valid) {
            last_rx_us = xfer_now_us();
        }
    }

    fclose(fp);
    free(slots);
    return exit_code;
}

static void send_keepalive_pong(const P2PEstablishedLink *link) {
    uint8_t pong[P2P_KEEPALIVE_SIZE];
    pong[0] = (uint8_t)P2P_PKT_KEEPALIVE_PONG;
    uint64_t cid = link->conn_id;
    for (int i = 0; i < 8; i++) {
        pong[1 + i] = (uint8_t)((cid >> ((7 - i) * 8)) & 0xFFU);
    }
    pong[9] = 0; pong[10] = 0; pong[11] = 0; pong[12] = 0;
    sendto(link->udp_sockfd, pong, sizeof(pong), 0,
           (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
}

int vsi_transfer_send_buf(const P2PEstablishedLink *link,
                          const uint8_t *buf, size_t len,
                          const CcConfig *cc_cfg, P2PWsClient *ws) {
    if (link == NULL || link->udp_sockfd < 0 || cc_cfg == NULL || (len > 0 && buf == NULL)) {
        return -1;
    }

    CcConfig cfg = *cc_cfg;
    configure_sockbufs(link->udp_sockfd, cfg.socket_buf_kb);

    size_t total_pkts = (len == 0) ? 0 : ((len + MAX_PAYLOAD_V3 - 1) / MAX_PAYLOAD_V3);
    uint16_t req_ack_every = (uint16_t)cfg.ack_every_n;
    if (total_pkts > 0 && total_pkts < req_ack_every) {
        req_ack_every = (uint16_t)total_pkts;
    }
    if (req_ack_every == 0) {
        req_ack_every = 1;
    }

    uint16_t agreed_window = (uint16_t)cfg.max_window;
    uint16_t agreed_ack_every = req_ack_every;
    uint64_t hs_rtt_us = 0;

    if (do_transfer_handshake(link, (uint16_t)cfg.max_window, req_ack_every,
                              (uint64_t)len, "__buf__",
                              &agreed_window, &agreed_ack_every, &hs_rtt_us) < 0) {
        return -1;
    }

    uint32_t max_window = agreed_window;
    SendSlot *slots = calloc(max_window, sizeof(SendSlot));
    if (slots == NULL) {
        return -1;
    }

    CongestionController cc;
    uint64_t t_init = xfer_now_us();
    cc_init_config(&cc, cfg.algo, max_window, cfg.initial_cwnd,
                   cfg.rto_min_ms, cfg.rto_max_ms, cfg.pacing_enabled, t_init);
    cc_set_ack_every(&cc, agreed_ack_every);
    cc_on_ack(&cc, 0, 0, hs_rtt_us, 0, t_init);

    uint32_t base = 0;
    uint32_t next_seq = 0;
    uint32_t packets_in_flight = 0;
    size_t   src_offset = 0;
    bool     eof_reached = (len == 0);
    uint64_t next_send_us = t_init;
    uint64_t last_rto_scan_us = t_init;
    uint32_t peer_max_seq = max_window;
    uint64_t last_win_probe_us = t_init;

    struct pollfd pfds[2];
    pfds[0].fd = link->udp_sockfd;
    pfds[0].events = POLLIN;
    nfds_t nfds = 1;
    if (ws != NULL && ws->connected && ws->sockfd >= 0) {
        pfds[1].fd = ws->sockfd;
        pfds[1].events = POLLIN;
        nfds = 2;
    }
    uint8_t rx_buf[MAX_PACKET_V3];

    while (!eof_reached || base < next_seq) {
        uint64_t t_now = xfer_now_us();
        uint32_t eff_win = cc_effective_window(&cc);

        while (!eof_reached && (next_seq - base) < max_window &&
               next_seq < peer_max_seq &&
               packets_in_flight < eff_win) {
            t_now = xfer_now_us();
            if (t_now < next_send_us) {
                break;
            }

            size_t rem = len - src_offset;
            size_t chunk = (rem > MAX_PAYLOAD_V3) ? MAX_PAYLOAD_V3 : rem;
            if (chunk > 0) {
                SendSlot *slot = &slots[next_seq % max_window];
                memcpy(slot->pkt + HEADER_SIZE_V3, buf + src_offset, chunk);
                ssize_t enc = encode_data_v3(slot->pkt, sizeof(slot->pkt),
                                             link->conn_id, next_seq, NULL, chunk);
                if (enc < 0) {
                    free(slots);
                    return -1;
                }
                slot->state = SLOT_IN_FLIGHT;
                slot->seq = next_seq;
                slot->len = chunk;
                slot->pkt_len = (size_t)enc;
                slot->sent_us = t_now;
                slot->retries = 0;
                slot->retransmitted = false;

                if (send_slot_packet(link, slot) < 0) {
                    free(slots);
                    return -1;
                }
                src_offset += chunk;
                next_seq++;
                packets_in_flight++;

                uint64_t pacing = cc_pacing_interval_us(&cc);
                next_send_us = (t_now > next_send_us ? t_now : next_send_us) + pacing;
                eff_win = cc_effective_window(&cc);
            }
            if (src_offset >= len) {
                eof_reached = true;
            }
        }

        t_now = xfer_now_us();
        if (!eof_reached && packets_in_flight == 0 && next_seq >= peer_max_seq &&
            (t_now - last_win_probe_us) >= 200000ULL) {
            uint8_t probe_buf[WINDOW_UPDATE_SIZE];
            ssize_t plen = encode_window_update_v3(probe_buf, sizeof(probe_buf), link->conn_id, 0);
            if (plen > 0) {
                sendto(link->udp_sockfd, probe_buf, (size_t)plen, 0,
                       (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
            }
            last_win_probe_us = t_now;
        }

        struct timespec ts_wait = { .tv_sec = 0, .tv_nsec = 5000000L };
        t_now = xfer_now_us();
        if (!eof_reached && (next_seq - base) < max_window &&
            next_seq < peer_max_seq &&
            packets_in_flight < eff_win) {
            if (t_now >= next_send_us) {
                ts_wait.tv_nsec = 0;
            } else {
                uint64_t wait_us = next_send_us - t_now;
                if (wait_us > 5000ULL) {
                    wait_us = 5000ULL;
                }
                ts_wait.tv_nsec = (long)(wait_us * 1000ULL);
            }
        }

        if (ppoll(pfds, nfds, &ts_wait, NULL) > 0) {
            if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
                pump_ws_keepalive(ws);
                if (!ws->connected) {
                    nfds = 1;
                }
            }
            if (pfds[0].revents & POLLIN) {
                while (true) {
                    ssize_t n = recvfrom(link->udp_sockfd, rx_buf, sizeof(rx_buf), MSG_DONTWAIT, NULL, NULL);
                    if (n <= 0) {
                        break;
                    }
                    if ((size_t)n >= P2P_KEEPALIVE_SIZE && rx_buf[0] == (uint8_t)P2P_PKT_KEEPALIVE_PING) {
                        send_keepalive_pong(link);
                        continue;
                    }

                    PacketV3 pkt;
                    if (decode_packet_v3(rx_buf, (size_t)n, &pkt) < 0 ||
                        pkt.conn_id != link->conn_id) {
                        continue;
                    }
                    if (pkt.type == PKT_WINDOW_UPDATE) {
                        if (pkt.max_seq_allowed > peer_max_seq) {
                            peer_max_seq = pkt.max_seq_allowed;
                        }
                        continue;
                    }
                    if (pkt.type != PKT_SACK_V3) {
                        continue;
                    }
                    if (pkt.max_seq_allowed > peer_max_seq) {
                        peer_max_seq = pkt.max_seq_allowed;
                    }

                    uint64_t rx_now = xfer_now_us();
                    uint32_t newly_acked = 0;
                    uint64_t rtt_sample = 0;
                    uint32_t largest_acked = 0;
                    bool has_largest = false;

                    uint32_t cum_target = (pkt.seq < next_seq) ? pkt.seq : next_seq;
                    while (base < cum_target) {
                        SendSlot *slot = &slots[base % max_window];
                        if (slot->state != SLOT_EMPTY) {
                            if (slot->state == SLOT_IN_FLIGHT) {
                                newly_acked++;
                                if (packets_in_flight > 0) {
                                    packets_in_flight--;
                                }
                                if (!slot->retransmitted && rx_now > slot->sent_us) {
                                    rtt_sample = rx_now - slot->sent_us;
                                }
                            }
                            slot->state = SLOT_EMPTY;
                        }
                        largest_acked = base;
                        has_largest = true;
                        base++;
                    }

                    for (uint8_t r = 0; r < pkt.num_ranges; r++) {
                        uint32_t start = pkt.ranges[r].start;
                        uint32_t end = pkt.ranges[r].end;
                        if (start > end || next_seq == 0 || end < base) {
                            continue;
                        }
                        if (start < base) start = base;
                        if (end >= next_seq) end = next_seq - 1;
                        if (!has_largest || end > largest_acked) {
                            largest_acked = end;
                            has_largest = true;
                        }
                        for (uint32_t s = start; s <= end; s++) {
                            SendSlot *slot = &slots[s % max_window];
                            if (slot->state == SLOT_IN_FLIGHT && slot->seq == s) {
                                slot->state = SLOT_ACKED;
                                newly_acked++;
                                if (packets_in_flight > 0) {
                                    packets_in_flight--;
                                }
                                if (!slot->retransmitted && rx_now > slot->sent_us) {
                                    rtt_sample = rx_now - slot->sent_us;
                                }
                            }
                        }
                    }

                    while (base < next_seq) {
                        SendSlot *slot = &slots[base % max_window];
                        if (slot->state != SLOT_ACKED) {
                            break;
                        }
                        slot->state = SLOT_EMPTY;
                        base++;
                    }

                    cc_on_ack(&cc, newly_acked, base, rtt_sample, packets_in_flight, rx_now);

                    if (has_largest && largest_acked > base) {
                        uint64_t first_thresh = (cc.srtt_us / 2) + (2 * cc.rttvar_us);
                        if (first_thresh < 2000ULL) first_thresh = 2000ULL;

                        bool hole_lost = false;
                        int retx_count = 0;
                        for (uint32_t s = base; s < largest_acked && retx_count < MAX_RETX_PER_PASS; s++) {
                            SendSlot *slot = &slots[s % max_window];
                            if (slot->state != SLOT_IN_FLIGHT) {
                                continue;
                            }
                            uint64_t thresh = slot->retransmitted
                                                  ? backoff_rto_us(&cc, slot->retries)
                                                  : first_thresh;
                            if (thresh < 10000ULL && slot->retransmitted) {
                                thresh = 10000ULL;
                            }
                            if ((rx_now - slot->sent_us) >= thresh) {
                                slot->retries++;
                                if (slot->retries > MAX_SLOT_RETRIES) {
                                    free(slots);
                                    return -1;
                                }
                                if (send_slot_packet(link, slot) < 0) {
                                    free(slots);
                                    return -1;
                                }
                                slot->sent_us = rx_now;
                                slot->retransmitted = true;
                                retx_count++;
                                hole_lost = true;
                            }
                        }
                        if (hole_lost) {
                            cc_on_loss(&cc, next_seq, rx_now);
                        }
                    }
                }
            }
        }

        t_now = xfer_now_us();
        if ((t_now - last_rto_scan_us) >= RTO_SCAN_INTERVAL) {
            last_rto_scan_us = t_now;
            bool rto_lost = false;
            int retx_count = 0;
            for (uint32_t s = base; s < next_seq && retx_count < MAX_RETX_PER_PASS; s++) {
                SendSlot *slot = &slots[s % max_window];
                if (slot->state == SLOT_IN_FLIGHT) {
                    uint64_t slot_rto = backoff_rto_us(&cc, slot->retries);
                    if ((t_now - slot->sent_us) >= slot_rto) {
                        slot->retries++;
                        if (slot->retries > MAX_SLOT_RETRIES) {
                            free(slots);
                            return -1;
                        }
                        if (send_slot_packet(link, slot) < 0) {
                            free(slots);
                            return -1;
                        }
                        slot->sent_us = t_now;
                        slot->retransmitted = true;
                        retx_count++;
                        rto_lost = true;
                    }
                }
            }
            if (rto_lost) {
                cc_on_loss(&cc, next_seq, t_now);
            }
        }
    }

    int fin_rc = send_fin_and_wait(link, next_seq);
    free(slots);
    return (fin_rc == 0) ? 0 : -1;
}

int vsi_transfer_recv_buf(const P2PEstablishedLink *link,
                          uint8_t **out_buf, size_t *out_len,
                          size_t max_len, int timeout_ms,
                          const CcConfig *cc_cfg, P2PWsClient *ws) {
    if (link == NULL || link->udp_sockfd < 0 || out_buf == NULL || out_len == NULL || cc_cfg == NULL) {
        return -1;
    }
    *out_buf = NULL;
    *out_len = 0;

    configure_sockbufs(link->udp_sockfd, cc_cfg->socket_buf_kb);

    uint8_t rx_buf[MAX_PACKET_V3];
    PacketV3 hello_pkt;
    bool got_hello = false;

    uint64_t t_wait_start = xfer_now_us();
    uint64_t t_wait_deadline = (timeout_ms >= 0) ? (t_wait_start + (uint64_t)timeout_ms * 1000ULL) : UINT64_MAX;

    struct pollfd hpfd = { .fd = link->udp_sockfd, .events = POLLIN };
    while (!got_hello) {
        int wait_ms = -1;
        if (timeout_ms >= 0) {
            uint64_t now = xfer_now_us();
            if (now >= t_wait_deadline) {
                return 1; // clean timeout
            }
            wait_ms = (int)((t_wait_deadline - now + 999ULL) / 1000ULL);
        }
        int pr = poll(&hpfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) {
            return 1; // clean timeout
        }

        while (true) {
            ssize_t n = recvfrom(link->udp_sockfd, rx_buf, sizeof(rx_buf), MSG_DONTWAIT, NULL, NULL);
            if (n <= 0) {
                break;
            }
            if ((size_t)n >= P2P_KEEPALIVE_SIZE && rx_buf[0] == (uint8_t)P2P_PKT_KEEPALIVE_PING) {
                send_keepalive_pong(link);
                continue;
            }
            PacketV3 pkt;
            if (decode_packet_v3(rx_buf, (size_t)n, &pkt) < 0 || pkt.conn_id != link->conn_id) {
                continue;
            }
            if (pkt.type == PKT_CLOSE_V3) {
                return -1;
            }
            if (pkt.type == PKT_HELLO) {
                hello_pkt = pkt;
                got_hello = true;
                break;
            }
        }
    }

    if (hello_pkt.file_size > max_len) {
        recv_send_hello_ack(link, 0, 0, HELLO_ERR);
        return -1;
    }

    size_t target_len = (size_t)hello_pkt.file_size;
    uint8_t *dst_buf = malloc(target_len > 0 ? target_len : 1);
    if (dst_buf == NULL) {
        recv_send_hello_ack(link, 0, 0, HELLO_ERR);
        return -1;
    }

    uint32_t agreed_win = (hello_pkt.max_window >= 16 && hello_pkt.max_window < cc_cfg->max_window)
                              ? hello_pkt.max_window
                              : cc_cfg->max_window;
    uint32_t ack_every_n = (hello_pkt.ack_every >= 1 && hello_pkt.ack_every <= agreed_win)
                               ? hello_pkt.ack_every
                               : ((cc_cfg->ack_every_n <= agreed_win) ? cc_cfg->ack_every_n : agreed_win);

    RecvSlot *slots = calloc(agreed_win, sizeof(RecvSlot));
    if (slots == NULL) {
        free(dst_buf);
        recv_send_hello_ack(link, 0, 0, HELLO_ERR);
        return -1;
    }

    recv_send_hello_ack(link, (uint16_t)agreed_win, (uint16_t)ack_every_n, HELLO_OK);

    uint32_t expected_seq = 0;
    uint32_t max_seq_allowed = agreed_win;
    uint32_t unacked_count = 0;
    uint32_t ooo_count = 0;
    uint32_t ooo_buffered = 0;
    size_t   total_bytes = 0;
    uint64_t last_rx_us = xfer_now_us();

    struct pollfd pfds[2];
    pfds[0].fd = link->udp_sockfd;
    pfds[0].events = POLLIN;
    nfds_t nfds = 1;
    if (ws != NULL && ws->connected && ws->sockfd >= 0) {
        pfds[1].fd = ws->sockfd;
        pfds[1].events = POLLIN;
        nfds = 2;
    }

    bool done = false;
    int exit_code = 0;

    while (!done) {
        int pr = poll(pfds, nfds, RECV_POLL_IDLE_MS);
        if (pr < 0) {
            if (errno == EINTR) continue;
            exit_code = -1;
            break;
        }

        if (pr > 0 && nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            pump_ws_keepalive(ws);
            if (!ws->connected) {
                nfds = 1;
            }
            if (!(pfds[0].revents & POLLIN)) {
                continue;
            }
        }

        uint64_t t_now = xfer_now_us();
        if (pr == 0) {
            if (unacked_count > 0) {
                SackRangeV3 ranges[MAX_SACK_RANGES_V3];
                uint8_t nr = build_sack_ranges(slots, agreed_win, expected_seq, ooo_buffered, ranges);
                max_seq_allowed = compute_max_seq_allowed(agreed_win, ack_every_n, expected_seq, ooo_buffered, false);
                recv_send_sack(link, expected_seq, max_seq_allowed, ranges, nr);
                unacked_count = 0;
            } else {
                uint32_t new_max = compute_max_seq_allowed(agreed_win, ack_every_n, expected_seq, ooo_buffered, false);
                if (new_max > max_seq_allowed) {
                    max_seq_allowed = new_max;
                    recv_send_window_update(link, max_seq_allowed);
                }
            }
            if ((t_now - last_rx_us) >= RECV_IDLE_ABORT_US) {
                exit_code = -1;
                break;
            }
            continue;
        }

        bool any_valid = false;
        for (int batch = 0; batch < RECV_DRAIN_BATCH && !done; batch++) {
            ssize_t n = recvfrom(link->udp_sockfd, rx_buf, sizeof(rx_buf), MSG_DONTWAIT, NULL, NULL);
            if (n <= 0) {
                break;
            }
            if ((size_t)n >= P2P_KEEPALIVE_SIZE && rx_buf[0] == (uint8_t)P2P_PKT_KEEPALIVE_PING) {
                send_keepalive_pong(link);
                continue;
            }

            PacketV3 pkt;
            if (decode_packet_v3(rx_buf, (size_t)n, &pkt) < 0 || pkt.conn_id != link->conn_id) {
                continue;
            }
            any_valid = true;

            if (pkt.type == PKT_HELLO && expected_seq == 0) {
                recv_send_hello_ack(link, (uint16_t)agreed_win, (uint16_t)ack_every_n, HELLO_OK);
                continue;
            }

            if (pkt.type == PKT_WINDOW_UPDATE) {
                max_seq_allowed = compute_max_seq_allowed(agreed_win, ack_every_n, expected_seq, ooo_buffered, false);
                recv_send_window_update(link, max_seq_allowed);
                continue;
            }

            if (pkt.type == PKT_DATA_V3) {
                bool send_sack_now = false;
                if (pkt.seq == expected_seq) {
                    if (pkt.payload_len > 0) {
                        if (total_bytes + pkt.payload_len > target_len) {
                            exit_code = -1;
                            done = true;
                            break;
                        }
                        memcpy(dst_buf + total_bytes, pkt.payload, pkt.payload_len);
                        total_bytes += pkt.payload_len;
                    }
                    expected_seq++;
                    unacked_count++;
                    ooo_count = 0;

                    while (true) {
                        RecvSlot *slot = &slots[expected_seq % agreed_win];
                        if (!slot->occupied || slot->seq != expected_seq) {
                            break;
                        }
                        if (slot->len > 0) {
                            if (total_bytes + slot->len > target_len) {
                                exit_code = -1;
                                done = true;
                                break;
                            }
                            memcpy(dst_buf + total_bytes, slot->data, slot->len);
                            total_bytes += slot->len;
                        }
                        slot->occupied = false;
                        if (ooo_buffered > 0) ooo_buffered--;
                        expected_seq++;
                        unacked_count++;
                    }
                    if (done) break;
                } else if (pkt.seq > expected_seq && pkt.seq < expected_seq + agreed_win) {
                    RecvSlot *slot = &slots[pkt.seq % agreed_win];
                    if (!slot->occupied || slot->seq != pkt.seq) {
                        if (!slot->occupied) ooo_buffered++;
                        slot->occupied = true;
                        slot->seq = pkt.seq;
                        slot->len = pkt.payload_len;
                        if (pkt.payload_len > 0) {
                            memcpy(slot->data, pkt.payload, pkt.payload_len);
                        }
                    }
                    ooo_count++;
                    if (ooo_count <= 3 || (ooo_count % 4) == 0) {
                        send_sack_now = true;
                    }
                } else if (pkt.seq < expected_seq) {
                    send_sack_now = true;
                }

                if (send_sack_now || unacked_count >= ack_every_n) {
                    SackRangeV3 ranges[MAX_SACK_RANGES_V3];
                    uint8_t nr = build_sack_ranges(slots, agreed_win, expected_seq, ooo_buffered, ranges);
                    max_seq_allowed = compute_max_seq_allowed(agreed_win, ack_every_n, expected_seq, ooo_buffered, false);
                    recv_send_sack(link, expected_seq, max_seq_allowed, ranges, nr);
                    unacked_count = 0;
                }
            } else if (pkt.type == PKT_FIN_V3) {
                if (pkt.seq == expected_seq) {
                    struct timespec ts_gap = {0, 1000000L};
                    for (int k = 0; k < 3; k++) {
                        recv_send_sack(link, expected_seq + 1, expected_seq + agreed_win, NULL, 0);
                        if (k < 2) nanosleep(&ts_gap, NULL);
                    }
                    done = true;
                } else {
                    SackRangeV3 ranges[MAX_SACK_RANGES_V3];
                    uint8_t nr = build_sack_ranges(slots, agreed_win, expected_seq, ooo_buffered, ranges);
                    max_seq_allowed = compute_max_seq_allowed(agreed_win, ack_every_n, expected_seq, ooo_buffered, false);
                    recv_send_sack(link, expected_seq, max_seq_allowed, ranges, nr);
                }
            } else if (pkt.type == PKT_CLOSE_V3) {
                exit_code = -1;
                done = true;
            }
        }

        if (!done && any_valid) {
            last_rx_us = xfer_now_us();
        }
    }

    free(slots);
    if (exit_code == 0 && total_bytes == target_len) {
        *out_buf = dst_buf;
        *out_len = total_bytes;
        return 0;
    }
    free(dst_buf);
    return -1;
}
