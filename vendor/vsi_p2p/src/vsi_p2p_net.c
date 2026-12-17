#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include "vsi_p2p_net.h"

#include <arpa/inet.h>
#include <errno.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

void p2p_log(const char *tag, const char *fmt, ...) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm_now;
    localtime_r(&ts.tv_sec, &tm_now);
    long ms = ts.tv_nsec / 1000000L;

    printf("[%02d:%02d:%02d.%03ld] [%s] ",
           tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec, ms, tag);

    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);

    putchar('\n');
    fflush(stdout);
}

static bool is_ipv6_gua(const struct in6_addr *addr) {
    if (IN6_IS_ADDR_LOOPBACK(addr) ||
        IN6_IS_ADDR_LINKLOCAL(addr) ||
        IN6_IS_ADDR_MULTICAST(addr) ||
        IN6_IS_ADDR_UNSPECIFIED(addr)) {
        return false;
    }
    /* Global Unicast 2000::/3 */
    return (addr->s6_addr[0] & 0xE0U) == 0x20U;
}

static bool is_ipv4_usable(const struct in_addr *addr) {
    uint32_t ip = ntohl(addr->s_addr);
    if ((ip >> 24) == 127U || ip == 0U) {
        return false;
    }
    if ((ip >> 16) == 0xA9FEU) {
        return false;
    }
    return true;
}

void p2p_net_init_ipv6_cache(char *cached_ipv6, size_t cap, bool run_external_check) {
    if (cached_ipv6 == NULL || cap == 0) {
        return;
    }
    cached_ipv6[0] = '\0';

    /* 1. Fast local enumeration via getifaddrs() (< 0.1 ms) */
    struct ifaddrs *ifaddr = NULL;
    if (getifaddrs(&ifaddr) == 0) {
        for (struct ifaddrs *ifa = ifaddr; ifa != NULL; ifa = ifa->ifa_next) {
            if (ifa->ifa_addr == NULL || (ifa->ifa_flags & IFF_UP) == 0 ||
                (ifa->ifa_flags & IFF_LOOPBACK) != 0) {
                continue;
            }
            if (ifa->ifa_addr->sa_family == AF_INET6) {
                const struct sockaddr_in6 *sin6 = (const struct sockaddr_in6 *)ifa->ifa_addr;
                if (is_ipv6_gua(&sin6->sin6_addr)) {
                    char ip[64];
                    if (inet_ntop(AF_INET6, &sin6->sin6_addr, ip, sizeof(ip)) != NULL) {
                        p2p_log("P2P Net", "Interface '%s' IPv6 GUA: %s", ifa->ifa_name, ip);
                        if (cached_ipv6[0] == '\0') {
                            snprintf(cached_ipv6, cap, "%s", ip);
                        }
                    }
                }
            }
        }
        freeifaddrs(ifaddr);
    }

    if (!run_external_check) {
        return;
    }

    /* 2. Optional startup external confirmation (cached in memory) */
    p2p_log("P2P Net", "Running startup external IPv6 check (curl -6 https://ifconfig.me)...");
    FILE *fp = popen("curl -6 -s --max-time 3 https://ifconfig.me 2>/dev/null", "r");
    if (fp != NULL) {
        char buf[128] = {0};
        if (fgets(buf, sizeof(buf), fp) != NULL) {
            size_t len = strcspn(buf, "\r\n \t");
            buf[len] = '\0';
            struct in6_addr test6;
            if (len > 0 && inet_pton(AF_INET6, buf, &test6) == 1) {
                snprintf(cached_ipv6, cap, "%s", buf);
                p2p_log("P2P Net", "External IPv6 confirmed & cached: %s", cached_ipv6);
            } else {
                p2p_log("P2P Net", "External IPv6 check returned no valid IPv6");
            }
        }
        pclose(fp);
    }
}

int p2p_bind_udp_sockets(int *sock6_out, uint16_t *port6_out,
                         int *sock4_out, uint16_t *port4_out,
                         bool enable_ipv4) {
    if (sock6_out == NULL || port6_out == NULL || sock4_out == NULL || port4_out == NULL) {
        return -1;
    }
    *sock6_out = -1;
    *port6_out = 0;
    *sock4_out = -1;
    *port4_out = 0;

    int s6 = socket(AF_INET6, SOCK_DGRAM, 0);
    if (s6 >= 0) {
        int reuse = 1;
        int v6only = 1;
        setsockopt(s6, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        setsockopt(s6, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));

        struct sockaddr_in6 addr6;
        memset(&addr6, 0, sizeof(addr6));
        addr6.sin6_family = AF_INET6;
        addr6.sin6_addr = in6addr_any;
        addr6.sin6_port = 0;

        if (bind(s6, (struct sockaddr *)&addr6, sizeof(addr6)) == 0) {
            socklen_t len6 = sizeof(addr6);
            if (getsockname(s6, (struct sockaddr *)&addr6, &len6) == 0) {
                *sock6_out = s6;
                *port6_out = ntohs(addr6.sin6_port);
                p2p_log("P2P Net", "Bound P2P UDP IPv6 socket fd=%d on [::]:%u",
                        s6, *port6_out);
            } else {
                close(s6);
            }
        } else {
            p2p_log("P2P Net", "WARN bind AF_INET6 UDP failed: %s", strerror(errno));
            close(s6);
        }
    }

    if (enable_ipv4) {
        int s4 = socket(AF_INET, SOCK_DGRAM, 0);
        if (s4 >= 0) {
            int reuse = 1;
            setsockopt(s4, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

            struct sockaddr_in addr4;
            memset(&addr4, 0, sizeof(addr4));
            addr4.sin_family = AF_INET;
            addr4.sin_addr.s_addr = htonl(INADDR_ANY);
            addr4.sin_port = 0;

            if (bind(s4, (struct sockaddr *)&addr4, sizeof(addr4)) == 0) {
                socklen_t len4 = sizeof(addr4);
                if (getsockname(s4, (struct sockaddr *)&addr4, &len4) == 0) {
                    *sock4_out = s4;
                    *port4_out = ntohs(addr4.sin_port);
                    p2p_log("P2P Net", "Bound P2P UDP IPv4 socket fd=%d on 0.0.0.0:%u",
                            s4, *port4_out);
                } else {
                    close(s4);
                }
            } else {
                p2p_log("P2P Net", "WARN bind AF_INET UDP failed: %s", strerror(errno));
                close(s4);
            }
        }
    }

    if (*sock6_out < 0 && *sock4_out < 0) {
        p2p_log("P2P Net", "ERROR Failed to bind either IPv6 or IPv4 UDP socket");
        return -1;
    }
    return 0;
}

static void add_candidate(P2PCandidate *out, int *count, int max_cands,
                          const char *family, const char *type,
                          const char *ip, uint16_t port, uint32_t prio) {
    if (*count >= max_cands || port == 0 || ip[0] == '\0') {
        return;
    }
    for (int i = 0; i < *count; i++) {
        if (strcmp(out[i].family, family) == 0 &&
            strcmp(out[i].ip, ip) == 0 &&
            out[i].port == port) {
            return;
        }
    }
    P2PCandidate *c = &out[*count];
    memset(c, 0, sizeof(*c));
    snprintf(c->id, sizeof(c->id), "c%d", *count + 1);
    snprintf(c->family, sizeof(c->family), "%s", family);
    snprintf(c->type, sizeof(c->type), "%s", type);
    snprintf(c->ip, sizeof(c->ip), "%s", ip);
    c->port = port;
    c->prio = prio;
    (*count)++;

    p2p_log("P2P Net", "Gathered candidate %s: family=%s type=%s ip=%s port=%u prio=%u",
            c->id, c->family, c->type, c->ip, c->port, c->prio);
}

int p2p_gather_candidates(const char *cached_ipv6,
                          uint16_t port6, uint16_t port4,
                          bool allow_loopback, bool enable_ipv4,
                          P2PCandidate *out_cands, int max_cands) {
    if (out_cands == NULL || max_cands <= 0) {
        return 0;
    }
    int count = 0;

    if (port6 > 0 && cached_ipv6 != NULL && cached_ipv6[0] != '\0') {
        add_candidate(out_cands, &count, max_cands,
                      "ipv6", "host", cached_ipv6, port6, 2147483647U);
    }

    struct ifaddrs *ifaddr = NULL;
    if (getifaddrs(&ifaddr) == 0) {
        uint32_t prio6 = 2130706431U;
        uint32_t prio4 = 2113929215U;
        for (struct ifaddrs *ifa = ifaddr; ifa != NULL && count < max_cands; ifa = ifa->ifa_next) {
            if (ifa->ifa_addr == NULL || (ifa->ifa_flags & IFF_UP) == 0) {
                continue;
            }
            if ((ifa->ifa_flags & IFF_LOOPBACK) != 0) {
                continue;
            }
            if (ifa->ifa_addr->sa_family == AF_INET6 && port6 > 0) {
                const struct sockaddr_in6 *sin6 = (const struct sockaddr_in6 *)ifa->ifa_addr;
                if (is_ipv6_gua(&sin6->sin6_addr)) {
                    char ip[64];
                    if (inet_ntop(AF_INET6, &sin6->sin6_addr, ip, sizeof(ip)) != NULL) {
                        add_candidate(out_cands, &count, max_cands,
                                      "ipv6", "host", ip, port6, prio6--);
                    }
                }
            } else if (enable_ipv4 && ifa->ifa_addr->sa_family == AF_INET && port4 > 0) {
                const struct sockaddr_in *sin4 = (const struct sockaddr_in *)ifa->ifa_addr;
                if (is_ipv4_usable(&sin4->sin_addr)) {
                    char ip[64];
                    if (inet_ntop(AF_INET, &sin4->sin_addr, ip, sizeof(ip)) != NULL) {
                        add_candidate(out_cands, &count, max_cands,
                                      "ipv4", "host", ip, port4, prio4--);
                    }
                }
            }
        }
        freeifaddrs(ifaddr);
    }

    if (allow_loopback) {
        if (port6 > 0) {
            add_candidate(out_cands, &count, max_cands,
                          "ipv6", "host", "::1", port6, 1000000U);
        }
        if (enable_ipv4 && port4 > 0) {
            add_candidate(out_cands, &count, max_cands,
                          "ipv4", "host", "127.0.0.1", port4, 900000U);
        }
    }

    return count;
}

void p2p_format_sockaddr(const struct sockaddr_storage *ss, char *out, size_t cap) {
    if (ss == NULL || out == NULL || cap == 0) {
        return;
    }
    char ip[64] = {0};
    uint16_t port = 0;
    if (ss->ss_family == AF_INET6) {
        const struct sockaddr_in6 *s6 = (const struct sockaddr_in6 *)ss;
        inet_ntop(AF_INET6, &s6->sin6_addr, ip, sizeof(ip));
        port = ntohs(s6->sin6_port);
        snprintf(out, cap, "[%s]:%u", ip, port);
    } else if (ss->ss_family == AF_INET) {
        const struct sockaddr_in *s4 = (const struct sockaddr_in *)ss;
        inet_ntop(AF_INET, &s4->sin_addr, ip, sizeof(ip));
        port = ntohs(s4->sin_port);
        snprintf(out, cap, "%s:%u", ip, port);
    } else {
        snprintf(out, cap, "<unknown>");
    }
}
