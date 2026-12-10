#ifndef VSI_P2P_TYPES_H
#define VSI_P2P_TYPES_H

#include <stdbool.h>
#include <stdint.h>
#include <sys/socket.h>

#ifdef __cplusplus
extern "C" {
#endif

#define P2P_MAX_CANDIDATES     16
#define P2P_MAX_PAIRS          32
#define P2P_HEADER_SIZE        13
#define P2P_PROBE_REQ_SIZE     25
#define P2P_PROBE_RESP_SIZE    25
#define P2P_PROBE_CONFIRM_SIZE 17
#define P2P_KEEPALIVE_SIZE     13
#define P2P_MAX_UDP_PACKET     1500

typedef enum {
    P2P_PKT_PROBE_REQ      = 8,
    P2P_PKT_PROBE_RESP     = 9,
    P2P_PKT_PROBE_CONFIRM  = 10,
    P2P_PKT_APP_VERIFY     = 11,
    P2P_PKT_KEEPALIVE_PING = 12,
    P2P_PKT_KEEPALIVE_PONG = 13
} P2PPacketType;

typedef enum {
    P2P_STATE_IDLE = 0,
    P2P_STATE_REGISTERED = 1,
    P2P_STATE_INVITING = 2,
    P2P_STATE_INVITED = 3,
    P2P_STATE_CHECKING = 4,
    P2P_STATE_ESTABLISHED = 5,
    P2P_STATE_TRANSFERRING = 6,
    P2P_STATE_PATH_LOST = 7,
    P2P_STATE_FAILED_DIRECT = 8
} P2PState;

typedef enum {
    P2P_NET_IPV6_ONLY   = 0,
    P2P_NET_IPV6_PREFER = 1,
    P2P_NET_IPV4_ONLY   = 2
} P2PNetMode;

typedef struct {
    char     id[16];
    char     family[8];   /* "ipv6" or "ipv4" */
    char     type[16];    /* "host" or "srflx" */
    char     ip[64];
    uint16_t port;
    uint32_t prio;
} P2PCandidate;

typedef struct {
    int                     udp_sockfd;
    int                     addr_family;      /* AF_INET6 or AF_INET */
    struct sockaddr_storage peer_addr;
    socklen_t               peer_addr_len;
    uint64_t                conn_id;
    bool                    is_controlling;
    uint64_t                initial_rtt_us;
} P2PEstablishedLink;

typedef struct {
    bool     enabled;
    uint32_t interval_sec;
    uint32_t max_misses;
    bool     adaptive;
    uint32_t max_interval_sec;
} P2PKeepaliveConfig;

typedef struct {
    char               node_id[65];
    char               server_host[256];
    uint16_t           server_port;
    char               target_peer[65];
    char               cc_config_path[256];
    char               profile[64];
    P2PNetMode         net_mode;
    bool               auto_accept;
    bool               allow_loopback;
    bool               enable_ipv6_cache;
    bool               enable_ipv4;
    P2PKeepaliveConfig keepalive;
} P2PConfig;

/* Reserved hook for future bandwidth-managed relay fallback when FAILED_DIRECT occurs */
typedef int (*P2PRelayAllocateFn)(uint64_t conn_id, void *user_ctx);

#ifdef __cplusplus
}
#endif

#endif /* VSI_P2P_TYPES_H */
