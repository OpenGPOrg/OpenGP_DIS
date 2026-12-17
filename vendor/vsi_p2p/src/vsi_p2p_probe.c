#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include "vsi_p2p_probe.h"
#include "vsi_p2p_net.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    int                     sock;
    int                     family;
    uint32_t                pair_id;
    uint64_t                pair_prio;
    struct sockaddr_storage remote_addr;
    socklen_t               remote_len;
    uint64_t                tx_nonce;
    uint64_t                first_tx_us;
    uint64_t                last_tx_us;
    int                     tx_count;
    bool                    got_resp;
    bool                    sent_resp;
    uint64_t                rtt_us;
} CandidatePair;

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000ULL);
}

static uint64_t random_u64(void) {
    uint64_t v = 0;
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        ssize_t n = read(fd, &v, sizeof(v));
        close(fd);
        if (n == (ssize_t)sizeof(v) && v != 0) {
            return v;
        }
    }
    v = now_us() ^ ((uint64_t)getpid() << 32) ^ 0x9E3779B97F4A7C15ULL;
    return (v == 0) ? 1ULL : v;
}

static void write_u32_be(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFU);
    p[1] = (uint8_t)((v >> 16) & 0xFFU);
    p[2] = (uint8_t)((v >> 8) & 0xFFU);
    p[3] = (uint8_t)(v & 0xFFU);
}

static uint32_t read_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) |
           (uint32_t)p[3];
}

static void write_u64_be(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        p[i] = (uint8_t)((v >> (56 - i * 8)) & 0xFFU);
    }
}

static uint64_t read_u64_be(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        v = (v << 8) | (uint64_t)p[i];
    }
    return v;
}

static ssize_t encode_probe_msg(uint8_t *out, size_t cap, uint8_t type,
                                uint64_t conn_id, uint32_t pair_id,
                                uint8_t flag, uint64_t nonce) {
    if (out == NULL || cap < P2P_PROBE_REQ_SIZE) {
        return -1;
    }
    memset(out, 0, P2P_PROBE_REQ_SIZE);
    out[0] = type;
    write_u64_be(out + 1, conn_id);
    write_u32_be(out + 9, pair_id);
    out[13] = flag;
    write_u64_be(out + 14, nonce);
    return P2P_PROBE_REQ_SIZE;
}

static ssize_t encode_probe_confirm(uint8_t *out, size_t cap,
                                    uint64_t conn_id, uint32_t pair_id,
                                    uint32_t nominated) {
    if (out == NULL || cap < P2P_PROBE_CONFIRM_SIZE) {
        return -1;
    }
    out[0] = P2P_PKT_PROBE_CONFIRM;
    write_u64_be(out + 1, conn_id);
    write_u32_be(out + 9, pair_id);
    write_u32_be(out + 13, nominated);
    return P2P_PROBE_CONFIRM_SIZE;
}

static int parse_candidate_sockaddr(const P2PCandidate *cand,
                                    struct sockaddr_storage *ss, socklen_t *len_out) {
    memset(ss, 0, sizeof(*ss));
    if (strcmp(cand->family, "ipv6") == 0) {
        struct sockaddr_in6 *s6 = (struct sockaddr_in6 *)ss;
        s6->sin6_family = AF_INET6;
        s6->sin6_port = htons(cand->port);
        if (inet_pton(AF_INET6, cand->ip, &s6->sin6_addr) != 1) {
            return -1;
        }
        *len_out = sizeof(struct sockaddr_in6);
        return AF_INET6;
    }
    if (strcmp(cand->family, "ipv4") == 0) {
        struct sockaddr_in *s4 = (struct sockaddr_in *)ss;
        s4->sin_family = AF_INET;
        s4->sin_port = htons(cand->port);
        if (inet_pton(AF_INET, cand->ip, &s4->sin_addr) != 1) {
            return -1;
        }
        *len_out = sizeof(struct sockaddr_in);
        return AF_INET;
    }
    return -1;
}

static bool sockaddr_equal(const struct sockaddr_storage *a, const struct sockaddr_storage *b) {
    if (a->ss_family != b->ss_family) {
        return false;
    }
    if (a->ss_family == AF_INET6) {
        const struct sockaddr_in6 *a6 = (const struct sockaddr_in6 *)a;
        const struct sockaddr_in6 *b6 = (const struct sockaddr_in6 *)b;
        return a6->sin6_port == b6->sin6_port &&
               memcmp(&a6->sin6_addr, &b6->sin6_addr, sizeof(a6->sin6_addr)) == 0;
    }
    if (a->ss_family == AF_INET) {
        const struct sockaddr_in *a4 = (const struct sockaddr_in *)a;
        const struct sockaddr_in *b4 = (const struct sockaddr_in *)b;
        return a4->sin_port == b4->sin_port &&
               a4->sin_addr.s_addr == b4->sin_addr.s_addr;
    }
    return false;
}

static int cmp_pairs_desc(const void *pa, const void *pb) {
    const CandidatePair *a = (const CandidatePair *)pa;
    const CandidatePair *b = (const CandidatePair *)pb;
    if (a->pair_prio > b->pair_prio) {
        return -1;
    }
    if (a->pair_prio < b->pair_prio) {
        return 1;
    }
    return 0;
}

static int build_checklist(int sock6, int sock4,
                           const P2PCandidate *local_cands, int num_local,
                           const P2PCandidate *peer_cands, int num_peer,
                           CandidatePair *pairs, int max_pairs) {
    int count = 0;
    for (int i = 0; i < num_local && count < max_pairs; i++) {
        for (int j = 0; j < num_peer && count < max_pairs; j++) {
            if (strcmp(local_cands[i].family, peer_cands[j].family) != 0) {
                continue;
            }
            int fam = (strcmp(local_cands[i].family, "ipv6") == 0) ? AF_INET6 : AF_INET;
            int sock = (fam == AF_INET6) ? sock6 : sock4;
            if (sock < 0) {
                continue;
            }

            struct sockaddr_storage ss;
            socklen_t sslen = 0;
            if (parse_candidate_sockaddr(&peer_cands[j], &ss, &sslen) != fam) {
                continue;
            }

            bool dup = false;
            for (int k = 0; k < count; k++) {
                if (pairs[k].sock == sock && sockaddr_equal(&pairs[k].remote_addr, &ss)) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }

            uint32_t lo = (local_cands[i].prio < peer_cands[j].prio)
                              ? local_cands[i].prio
                              : peer_cands[j].prio;
            uint32_t hi = (local_cands[i].prio > peer_cands[j].prio)
                              ? local_cands[i].prio
                              : peer_cands[j].prio;

            CandidatePair *p = &pairs[count];
            memset(p, 0, sizeof(*p));
            p->sock = sock;
            p->family = fam;
            p->pair_id = (uint32_t)(count + 1);
            p->pair_prio = ((uint64_t)lo << 32) | (uint64_t)hi;
            p->remote_addr = ss;
            p->remote_len = sslen;
            p->tx_nonce = random_u64();
            count++;
        }
    }
    if (count > 1) {
        qsort(pairs, (size_t)count, sizeof(CandidatePair), cmp_pairs_desc);
        for (int i = 0; i < count; i++) {
            pairs[i].pair_id = (uint32_t)(i + 1);
        }
    }
    return count;
}

static void close_unused_sock(int keep_sock, int sock6, int sock4) {
    if (sock6 >= 0 && sock6 != keep_sock) {
        p2p_log("P2P Probe", "Closing unused IPv6 socket fd=%d", sock6);
        close(sock6);
    }
    if (sock4 >= 0 && sock4 != keep_sock) {
        p2p_log("P2P Probe", "Closing unused IPv4 socket fd=%d", sock4);
        close(sock4);
    }
}

int p2p_establish_direct_udp(int sock6, int sock4,
                             uint64_t conn_id, bool is_controlling,
                             const P2PCandidate *local_cands, int num_local,
                             const P2PCandidate *peer_cands, int num_peer,
                             int timeout_ms, P2PEstablishedLink *out_link) {
    if (out_link == NULL) {
        return -1;
    }
    memset(out_link, 0, sizeof(*out_link));
    out_link->udp_sockfd = -1;

    CandidatePair pairs[P2P_MAX_PAIRS];
    int num_pairs = build_checklist(sock6, sock4,
                                    local_cands, num_local,
                                    peer_cands, num_peer,
                                    pairs, P2P_MAX_PAIRS);
    if (num_pairs <= 0) {
        p2p_log("P2P Probe", "ERROR No matching IPv6/IPv4 candidate pairs to check");
        close_unused_sock(-1, sock6, sock4);
        return -1;
    }

    p2p_log("P2P Probe", "Starting checklist: %d pair(s) (conn_id=%016llx, role=%s, timeout=%dms)",
            num_pairs, (unsigned long long)conn_id,
            is_controlling ? "controlling" : "controlled", timeout_ms);
    for (int i = 0; i < num_pairs; i++) {
        char addr_s[96];
        p2p_format_sockaddr(&pairs[i].remote_addr, addr_s, sizeof(addr_s));
        p2p_log("P2P Probe", "  pair[%u]: fd=%d %s -> %s (nonce=%016llx prio=%llu)",
                pairs[i].pair_id, pairs[i].sock,
                (pairs[i].family == AF_INET6) ? "ipv6" : "ipv4",
                addr_s, (unsigned long long)pairs[i].tx_nonce,
                (unsigned long long)pairs[i].pair_prio);
    }

    uint64_t t_start = now_us();
    uint64_t t_deadline = t_start + (uint64_t)timeout_ms * 1000ULL;
    bool inbound_req_seen = false;
    bool received_confirm = false;
    int confirm_sock = -1;
    struct sockaddr_storage confirm_addr;
    socklen_t confirm_len = 0;
    int winning_idx = -1;
    int total_req_tx = 0;
    int total_req_rx = 0;
    int total_resp_tx = 0;
    int total_resp_rx = 0;

    while (now_us() < t_deadline) {
        uint64_t t_now = now_us();

        /* 1. Send / retransmit paced PROBE_REQ packets across all candidate pairs */
        for (int i = 0; i < num_pairs; i++) {
            CandidatePair *p = &pairs[i];
            if (p->got_resp || p->tx_count >= 12) {
                continue;
            }
            uint64_t interval_us = (p->tx_count == 0) ? 0ULL : 200000ULL;
            if (p->tx_count > 0 && (t_now - p->last_tx_us) < interval_us) {
                continue;
            }

            uint8_t buf[P2P_PROBE_REQ_SIZE];
            ssize_t len = encode_probe_msg(buf, sizeof(buf), P2P_PKT_PROBE_REQ,
                                           conn_id, p->pair_id,
                                           is_controlling ? 1 : 0, p->tx_nonce);
            if (len > 0) {
                char dst_s[96];
                p2p_format_sockaddr(&p->remote_addr, dst_s, sizeof(dst_s));
                ssize_t sent = sendto(p->sock, buf, (size_t)len, 0,
                                      (const struct sockaddr *)&p->remote_addr, p->remote_len);
                if (p->tx_count == 0) {
                    p->first_tx_us = t_now;
                }
                p->last_tx_us = t_now;
                p->tx_count++;
                if (sent < 0) {
                    p2p_log("P2P Probe", "-> TX PKT_PROBE_REQ pair[%u] #%d to %s FAILED: %s",
                            p->pair_id, p->tx_count, dst_s, strerror(errno));
                } else {
                    total_req_tx++;
                    p2p_log("P2P Probe", "-> TX PKT_PROBE_REQ pair[%u] #%d to %s (nonce=%016llx)",
                            p->pair_id, p->tx_count, dst_s, (unsigned long long)p->tx_nonce);
                }
            }
        }

        /* 2. Poll sock6 and sock4 for PROBE_REQ / PROBE_RESP / PROBE_CONFIRM */
        struct pollfd pfds[2];
        int nfds = 0;
        if (sock6 >= 0) {
            pfds[nfds].fd = sock6;
            pfds[nfds].events = POLLIN;
            nfds++;
        }
        if (sock4 >= 0) {
            pfds[nfds].fd = sock4;
            pfds[nfds].events = POLLIN;
            nfds++;
        }
        if (nfds == 0) {
            break;
        }

        int pr = poll(pfds, (nfds_t)nfds, 25);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            p2p_log("P2P Probe", "ERROR poll failed: %s", strerror(errno));
            break;
        }

        if (pr > 0) {
            for (int f = 0; f < nfds; f++) {
                if ((pfds[f].revents & POLLIN) == 0) {
                    continue;
                }
                int fd = pfds[f].fd;
                while (true) {
                    uint8_t rx[P2P_MAX_UDP_PACKET];
                    struct sockaddr_storage src;
                    socklen_t srclen = sizeof(src);
                    ssize_t n = recvfrom(fd, rx, sizeof(rx), MSG_DONTWAIT,
                                         (struct sockaddr *)&src, &srclen);
                    if (n < 0) {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) {
                            break;
                        }
                        break;
                    }
                    if (n < P2P_PROBE_CONFIRM_SIZE) {
                        continue;
                    }
                    uint8_t ptype = rx[0];
                    uint64_t rcid = read_u64_be(rx + 1);
                    uint32_t rpair = read_u32_be(rx + 9);
                    char src_str[96];
                    p2p_format_sockaddr(&src, src_str, sizeof(src_str));

                    if (rcid != conn_id) {
                        p2p_log("P2P Probe", "DROP pkt type=%u from %s (mismatched conn_id=%016llx)",
                                ptype, src_str, (unsigned long long)rcid);
                        continue;
                    }

                    uint64_t rx_now = now_us();

                    if (ptype == P2P_PKT_PROBE_REQ && n >= P2P_PROBE_REQ_SIZE) {
                        uint64_t peer_nonce = read_u64_be(rx + 14);
                        total_req_rx++;
                        p2p_log("P2P Probe", "<- RX PKT_PROBE_REQ on fd=%d from %s (pair=%u nonce=%016llx)",
                                fd, src_str, rpair, (unsigned long long)peer_nonce);

                        uint8_t resp[P2P_PROBE_REQ_SIZE];
                        ssize_t rlen = encode_probe_msg(resp, sizeof(resp), P2P_PKT_PROBE_RESP,
                                                        conn_id, rpair,
                                                        is_controlling ? 1 : 0, peer_nonce);
                        if (rlen > 0) {
                            ssize_t rs = sendto(fd, resp, (size_t)rlen, 0,
                                                (const struct sockaddr *)&src, srclen);
                            if (rs > 0) {
                                total_resp_tx++;
                                p2p_log("P2P Probe", "-> TX PKT_PROBE_RESP to %s (echo_nonce=%016llx)",
                                        src_str, (unsigned long long)peer_nonce);
                            } else {
                                p2p_log("P2P Probe", "-> TX PKT_PROBE_RESP to %s FAILED: %s",
                                        src_str, strerror(errno));
                            }
                        }
                        inbound_req_seen = true;

                        for (int i = 0; i < num_pairs; i++) {
                            if (pairs[i].sock == fd && sockaddr_equal(&pairs[i].remote_addr, &src)) {
                                pairs[i].sent_resp = true;
                            }
                        }
                    } else if (ptype == P2P_PKT_PROBE_RESP && n >= P2P_PROBE_RESP_SIZE) {
                        uint64_t echo_nonce = read_u64_be(rx + 14);
                        total_resp_rx++;
                        for (int i = 0; i < num_pairs; i++) {
                            if (pairs[i].sock == fd && pairs[i].tx_nonce == echo_nonce) {
                                if (!pairs[i].got_resp) {
                                    pairs[i].got_resp = true;
                                    pairs[i].remote_addr = src;
                                    pairs[i].remote_len = srclen;
                                    pairs[i].rtt_us = rx_now - pairs[i].first_tx_us;
                                    if (pairs[i].rtt_us == 0) {
                                        pairs[i].rtt_us = 1;
                                    }
                                    p2p_log("P2P Probe",
                                            "<- RX PKT_PROBE_RESP pair[%u] from %s (nonce MATCH, BIDIRECTIONAL VERIFIED, rtt=%.2fms)",
                                            pairs[i].pair_id, src_str,
                                            (double)pairs[i].rtt_us / 1000.0);
                                }
                                if (winning_idx < 0 || pairs[i].pair_prio > pairs[winning_idx].pair_prio) {
                                    winning_idx = i;
                                }
                                break;
                            }
                        }
                    } else if (ptype == P2P_PKT_PROBE_CONFIRM && n >= P2P_PROBE_CONFIRM_SIZE) {
                        uint32_t nom = read_u32_be(rx + 13);
                        p2p_log("P2P Probe", "<- RX PKT_PROBE_CONFIRM from %s (pair=%u nominated=%u)",
                                src_str, rpair, nom);
                        if (nom == 1U) {
                            received_confirm = true;
                            confirm_sock = fd;
                            confirm_addr = src;
                            confirm_len = srclen;
                        }
                    }
                }
            }
        }

        /* 3. Check termination / nomination conditions */
        if (is_controlling) {
            if (winning_idx >= 0 && inbound_req_seen) {
                CandidatePair *w = &pairs[winning_idx];
                char win_str[96];
                p2p_format_sockaddr(&w->remote_addr, win_str, sizeof(win_str));
                uint8_t cbuf[P2P_PROBE_CONFIRM_SIZE];
                ssize_t clen = encode_probe_confirm(cbuf, sizeof(cbuf), conn_id, w->pair_id, 1U);
                if (clen > 0) {
                    struct timespec gap = {0, 1000000L};
                    for (int k = 0; k < 3; k++) {
                        sendto(w->sock, cbuf, (size_t)clen, 0,
                               (const struct sockaddr *)&w->remote_addr, w->remote_len);
                        if (k < 2) {
                            nanosleep(&gap, NULL);
                        }
                    }
                    p2p_log("P2P Probe", "-> TX PKT_PROBE_CONFIRM x3 to %s (nominated pair[%u])",
                            win_str, w->pair_id);
                }

                out_link->udp_sockfd = w->sock;
                out_link->addr_family = w->family;
                out_link->peer_addr = w->remote_addr;
                out_link->peer_addr_len = w->remote_len;
                out_link->conn_id = conn_id;
                out_link->is_controlling = true;
                out_link->initial_rtt_us = w->rtt_us;

                close_unused_sock(w->sock, sock6, sock4);
                return 0;
            }
        } else {
            if (winning_idx >= 0 && (received_confirm || pairs[winning_idx].sent_resp)) {
                CandidatePair *w = &pairs[winning_idx];
                if (received_confirm && confirm_sock == w->sock) {
                    w->remote_addr = confirm_addr;
                    w->remote_len = confirm_len;
                }
                char win_str[96];
                p2p_format_sockaddr(&w->remote_addr, win_str, sizeof(win_str));
                p2p_log("P2P Probe", "Selected verified path pair[%u] -> %s", w->pair_id, win_str);

                out_link->udp_sockfd = w->sock;
                out_link->addr_family = w->family;
                out_link->peer_addr = w->remote_addr;
                out_link->peer_addr_len = w->remote_len;
                out_link->conn_id = conn_id;
                out_link->is_controlling = false;
                out_link->initial_rtt_us = w->rtt_us;

                close_unused_sock(w->sock, sock6, sock4);
                return 0;
            }
            if (received_confirm && inbound_req_seen && confirm_sock >= 0) {
                char win_str[96];
                p2p_format_sockaddr(&confirm_addr, win_str, sizeof(win_str));
                p2p_log("P2P Probe", "Adopted peer-nominated path -> %s", win_str);

                out_link->udp_sockfd = confirm_sock;
                out_link->addr_family = confirm_addr.ss_family;
                out_link->peer_addr = confirm_addr;
                out_link->peer_addr_len = confirm_len;
                out_link->conn_id = conn_id;
                out_link->is_controlling = false;
                out_link->initial_rtt_us = 1000ULL;

                close_unused_sock(confirm_sock, sock6, sock4);
                return 0;
            }
        }
    }

    p2p_log("P2P Probe",
            "TIMEOUT after %d ms -> FAILED_DIRECT (tx_req=%d rx_req=%d tx_resp=%d rx_resp=%d)",
            timeout_ms, total_req_tx, total_req_rx, total_resp_tx, total_resp_rx);
    close_unused_sock(-1, sock6, sock4);
    return -1;
}

int p2p_verify_post_handoff(const P2PEstablishedLink *link) {
    if (link == NULL || link->udp_sockfd < 0) {
        return -1;
    }

    const char *msg = link->is_controlling ? "VSI_P2P_PING" : "VSI_P2P_PONG";
    size_t msg_len = strlen(msg);

    uint8_t tx[P2P_HEADER_SIZE + 64];
    tx[0] = P2P_PKT_APP_VERIFY;
    write_u64_be(tx + 1, link->conn_id);
    write_u32_be(tx + 9, link->is_controlling ? 1U : 2U);
    memcpy(tx + P2P_HEADER_SIZE, msg, msg_len);
    size_t tx_len = P2P_HEADER_SIZE + msg_len;

    char peer_s[96];
    p2p_format_sockaddr(&link->peer_addr, peer_s, sizeof(peer_s));

    struct pollfd pfd = { .fd = link->udp_sockfd, .events = POLLIN };
    uint64_t deadline = now_us() + 3000000ULL;
    uint64_t last_tx = 0;
    bool got_peer_verify = false;
    bool sent_verify = false;

    while (now_us() < deadline) {
        uint64_t t_now = now_us();
        if (!got_peer_verify || !sent_verify) {
            if ((link->is_controlling || got_peer_verify) && (t_now - last_tx) >= 100000ULL) {
                sendto(link->udp_sockfd, tx, tx_len, 0,
                       (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
                p2p_log("P2P Verify", "-> TX '%s' to %s on fd=%d",
                        msg, peer_s, link->udp_sockfd);
                last_tx = t_now;
                sent_verify = true;
            }
        }

        if (got_peer_verify && sent_verify) {
            if (!link->is_controlling) {
                sendto(link->udp_sockfd, tx, tx_len, 0,
                       (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
            }
            p2p_log("P2P Verify", "Post-handoff bidirectional packet verification PASSED");
            return 0;
        }

        int pr = poll(&pfd, 1, 50);
        if (pr <= 0) {
            continue;
        }
        uint8_t rx[P2P_MAX_UDP_PACKET];
        struct sockaddr_storage src;
        socklen_t srclen = sizeof(src);
        ssize_t n = recvfrom(link->udp_sockfd, rx, sizeof(rx), MSG_DONTWAIT,
                             (struct sockaddr *)&src, &srclen);
        if (n < P2P_HEADER_SIZE) {
            continue;
        }
        uint8_t ptype = rx[0];
        uint64_t rcid = read_u64_be(rx + 1);
        if (rcid != link->conn_id) {
            continue;
        }

        if (ptype == P2P_PKT_PROBE_REQ && n >= P2P_PROBE_REQ_SIZE) {
            uint32_t rpair = read_u32_be(rx + 9);
            uint64_t rnonce = read_u64_be(rx + 14);
            uint8_t resp[P2P_PROBE_REQ_SIZE];
            ssize_t rlen = encode_probe_msg(resp, sizeof(resp), P2P_PKT_PROBE_RESP,
                                            link->conn_id, rpair,
                                            link->is_controlling ? 1 : 0, rnonce);
            if (rlen > 0) {
                sendto(link->udp_sockfd, resp, (size_t)rlen, 0,
                       (const struct sockaddr *)&src, srclen);
            }
            continue;
        }

        if (ptype == P2P_PKT_APP_VERIFY) {
            char payload[65];
            size_t plen = (size_t)(n - P2P_HEADER_SIZE);
            if (plen >= sizeof(payload)) {
                plen = sizeof(payload) - 1;
            }
            memcpy(payload, rx + P2P_HEADER_SIZE, plen);
            payload[plen] = '\0';
            char src_str[96];
            p2p_format_sockaddr(&src, src_str, sizeof(src_str));
            p2p_log("P2P Verify", "<- RX '%s' from %s on fd=%d",
                    payload, src_str, link->udp_sockfd);
            got_peer_verify = true;
            if (!sent_verify) {
                sendto(link->udp_sockfd, tx, tx_len, 0,
                       (const struct sockaddr *)&link->peer_addr, link->peer_addr_len);
                p2p_log("P2P Verify", "-> TX '%s' to %s on fd=%d",
                        msg, peer_s, link->udp_sockfd);
                sent_verify = true;
            }
        }
    }

    p2p_log("P2P Verify", "TIMEOUT waiting for post-handoff verification packet");
    return -1;
}
