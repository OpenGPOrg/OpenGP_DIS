#ifndef P2P_PROBE_H
#define P2P_PROBE_H

#include "vsi_p2p_types.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Execute simultaneous UDP hole punching and strict bidirectional verification.
 * Retains the winning socket in out_link->udp_sockfd and closes the unused socket.
 * Returns 0 on ESTABLISHED, -1 on timeout/failure (closes both sockets).
 */
int p2p_establish_direct_udp(int sock6, int sock4,
                             uint64_t conn_id, bool is_controlling,
                             const P2PCandidate *local_cands, int num_local,
                             const P2PCandidate *peer_cands, int num_peer,
                             int timeout_ms, P2PEstablishedLink *out_link);

/*
 * Exchange at least one validated post-establishment UDP packet on the retained link
 * to prove bidirectional application readiness prior to handing off to vsi_quic.
 */
int p2p_verify_post_handoff(const P2PEstablishedLink *link);

#ifdef __cplusplus
}
#endif

#endif /* P2P_PROBE_H */
