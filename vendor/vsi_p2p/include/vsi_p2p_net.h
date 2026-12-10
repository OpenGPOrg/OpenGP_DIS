#ifndef P2P_NET_H
#define P2P_NET_H

#include "vsi_p2p_types.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Timestamped, auto-flushed logger: "[HH:MM:SS.mmm] [tag] ..." */
void p2p_log(const char *tag, const char *fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
;

/* Populate cached public IPv6 at startup via getifaddrs() and optional external check. */
void p2p_net_init_ipv6_cache(char *cached_ipv6, size_t cap, bool run_external_check);

/* Bind lazy UDP sockets for peer-to-peer use only (never connects to control plane). */
int p2p_bind_udp_sockets(int *sock6_out, uint16_t *port6_out,
                         int *sock4_out, uint16_t *port4_out,
                         bool enable_ipv4);

/* Gather prioritized candidates for bound UDP sockets. Returns candidate count. */
int p2p_gather_candidates(const char *cached_ipv6,
                          uint16_t port6, uint16_t port4,
                          bool allow_loopback, bool enable_ipv4,
                          P2PCandidate *out_cands, int max_cands);

/* Helper to format sockaddr_storage to "ip:port". */
void p2p_format_sockaddr(const struct sockaddr_storage *ss, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* P2P_NET_H */
