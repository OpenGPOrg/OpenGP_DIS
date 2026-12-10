#ifndef VSI_P2P_CONFIG_H
#define VSI_P2P_CONFIG_H

#include "vsi_cc.h"
#include "vsi_p2p_types.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char     profile_name[64];
    CcAlgo   algo;
    uint32_t max_window;
    uint32_t ack_every_n;
    uint32_t initial_cwnd;
    uint32_t rto_min_ms;
    uint32_t rto_max_ms;
    uint32_t socket_buf_kb;
    bool     pacing_enabled;
} CcConfig;

void        cc_config_defaults(CcConfig *cfg);
int         cc_config_load(const char *path, const char *profile_override, CcConfig *cfg);

int         p2p_parse_net_mode(const char *str, P2PNetMode *out);
const char *p2p_net_mode_name(P2PNetMode mode);
void        p2p_config_defaults(P2PConfig *cfg);
int         p2p_config_load(const char *path, P2PConfig *cfg);

#ifdef __cplusplus
}
#endif

#endif /* VSI_P2P_CONFIG_H */
