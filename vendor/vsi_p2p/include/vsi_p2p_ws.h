#ifndef P2P_WS_H
#define P2P_WS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int  sockfd;
    bool connected;
} P2PWsClient;

/* Connect to ws://<host>:<port>/ using getaddrinfo(AF_UNSPEC) (IPv4 & IPv6). */
int  p2p_ws_connect(P2PWsClient *ws, const char *host, uint16_t port);

/* Send a masked RFC 6455 text frame. */
int  p2p_ws_send_text(P2PWsClient *ws, const char *text, size_t len);

/* Send a masked PONG frame in reply to server PING. */
int  p2p_ws_send_pong(P2PWsClient *ws, const uint8_t *data, size_t len);

/* Send CLOSE frame and close underlying TCP socket. */
void p2p_ws_close(P2PWsClient *ws);

/*
 * Blocking-for-frame-once-readable receive of next text message.
 * Automatically replies to PING frames and skips PONG frames.
 * Returns:
 *   > 0 : bytes read into out_buf (null-terminated)
 *     0 : control frame handled (PING/PONG) or no text payload
 *    -1 : connection closed or fatal error
 */
int  p2p_ws_recv_text(P2PWsClient *ws, char *out_buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* P2P_WS_H */
