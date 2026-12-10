#ifndef VSI_TRANSFER_H
#define VSI_TRANSFER_H

#include "vsi_p2p_config.h"
#include "vsi_p2p_types.h"
#include "vsi_p2p_ws.h"
#include "vsi_protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Send src_path over an already-established P2P UDP link (IPv6 or IPv4),
 * instructing the peer to save it at absolute dst_path.
 * Optional ws (may be NULL) is pumped for WebSocket PING/PONG heartbeats.
 * Retains link->udp_sockfd on return. Returns 0 on success, -1 on failure.
 */
int vsi_transfer_send_file(const P2PEstablishedLink *link,
                           const char *src_path, const char *dst_path,
                           const CcConfig *cc_cfg, P2PWsClient *ws);

/*
 * Receive a file initiated by an incoming PKT_HELLO on link->udp_sockfd,
 * writing to hello_pkt->filename (absolute destination path).
 * Optional ws (may be NULL) is pumped for WebSocket PING/PONG heartbeats.
 * Retains link->udp_sockfd on return. Returns 0 on success, -1 on failure.
 */
int vsi_transfer_recv_file(const P2PEstablishedLink *link,
                           const PacketV3 *hello_pkt,
                           const CcConfig *cc_cfg, P2PWsClient *ws);

/*
 * Send an in-memory buffer over an already-established P2P UDP link.
 * Reuses VSI-QUIC BBR/CUBIC/NewReno + SACK + MAX_DATA without any disk I/O.
 * Returns 0 on success, -1 on failure.
 */
int vsi_transfer_send_buf(const P2PEstablishedLink *link,
                          const uint8_t *buf, size_t len,
                          const CcConfig *cc_cfg, P2PWsClient *ws);

/*
 * Wait up to timeout_ms for an incoming PKT_HELLO on link->udp_sockfd and receive
 * the full payload into a newly malloc()'d *out_buf (*out_len bytes).
 * Caller owns *out_buf and must free() it.
 * Returns: 0 on success, 1 on timeout waiting for PKT_HELLO, -1 on error/close.
 */
int vsi_transfer_recv_buf(const P2PEstablishedLink *link,
                          uint8_t **out_buf, size_t *out_len,
                          size_t max_len, int timeout_ms,
                          const CcConfig *cc_cfg, P2PWsClient *ws);

#ifdef __cplusplus
}
#endif

#endif /* VSI_TRANSFER_H */
