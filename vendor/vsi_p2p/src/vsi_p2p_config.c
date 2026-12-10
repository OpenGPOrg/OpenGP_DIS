#include "vsi_p2p_config.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void cc_config_defaults(CcConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->profile_name, sizeof(cfg->profile_name), "default");
    cfg->algo = CC_BBR;
    cfg->max_window = 512;
    cfg->ack_every_n = 16;
    cfg->initial_cwnd = 20;
    cfg->rto_min_ms = 20;
    cfg->rto_max_ms = 1000;
    cfg->socket_buf_kb = 1024;
    cfg->pacing_enabled = true;
}

static const char *skip_ws(const char *p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        p++;
    }
    return p;
}

static const char *find_json_key(const char *start, const char *end, const char *key) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    size_t plen = strlen(pattern);

    const char *p = start;
    bool in_str = false;
    int depth = 0;

    while (p < end) {
        if (*p == '"' && (p == start || p[-1] != '\\')) {
            if (!in_str && depth == 0 && (size_t)(end - p) >= plen &&
                strncmp(p, pattern, plen) == 0) {
                const char *after = skip_ws(p + plen);
                if (after < end && *after == ':') {
                    return skip_ws(after + 1);
                }
            }
            in_str = !in_str;
        } else if (!in_str) {
            if (*p == '{' || *p == '[') {
                depth++;
            } else if (*p == '}' || *p == ']') {
                depth--;
            }
        }
        p++;
    }
    return NULL;
}

static int parse_json_string(const char *val, const char *end, char *out, size_t out_cap) {
    if (val == NULL || val >= end || *val != '"') {
        return -1;
    }
    val++;
    size_t i = 0;
    while (val < end && *val != '"') {
        if (*val == '\\' && (val + 1) < end) {
            val++;
        }
        if (i + 1 < out_cap) {
            out[i++] = *val;
        }
        val++;
    }
    if (val >= end || *val != '"') {
        return -1;
    }
    out[i] = '\0';
    return 0;
}

static int parse_json_u32(const char *val, const char *end, uint32_t *out) {
    if (val == NULL || val >= end || !isdigit((unsigned char)*val)) {
        return -1;
    }
    char *num_end = NULL;
    unsigned long v = strtoul(val, &num_end, 10);
    if (num_end == val || num_end > end) {
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int parse_json_bool(const char *val, const char *end, bool *out) {
    if (val == NULL || val >= end) {
        return -1;
    }
    if ((size_t)(end - val) >= 4 && strncmp(val, "true", 4) == 0) {
        *out = true;
        return 0;
    }
    if ((size_t)(end - val) >= 5 && strncmp(val, "false", 5) == 0) {
        *out = false;
        return 0;
    }
    return -1;
}

static int find_matching_brace(const char *open_brace, const char *limit, const char **close_out) {
    if (open_brace == NULL || open_brace >= limit || *open_brace != '{') {
        return -1;
    }
    int depth = 0;
    bool in_str = false;
    const char *p = open_brace;
    while (p < limit) {
        if (*p == '"' && (p == open_brace || p[-1] != '\\')) {
            in_str = !in_str;
        } else if (!in_str) {
            if (*p == '{') {
                depth++;
            } else if (*p == '}') {
                depth--;
                if (depth == 0) {
                    *close_out = p;
                    return 0;
                }
            }
        }
        p++;
    }
    return -1;
}

static char *read_json_file(const char *path, long *size_out) {
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        perror("fopen config failed");
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long fsz = ftell(fp);
    if (fsz <= 0 || fsz > 1024 * 1024) {
        fprintf(stderr, "Invalid config file size: %s\n", path);
        fclose(fp);
        return NULL;
    }
    rewind(fp);

    char *buf = malloc((size_t)fsz + 1);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[fsz] = '\0';
    fclose(fp);
    *size_out = fsz;
    return buf;
}

int cc_config_load(const char *path, const char *profile_override, CcConfig *cfg) {
    if (path == NULL || cfg == NULL) {
        return -1;
    }

    long fsz = 0;
    char *buf = read_json_file(path, &fsz);
    if (buf == NULL) {
        return -1;
    }

    const char *root_open = skip_ws(buf);
    const char *root_close = NULL;
    if (find_matching_brace(root_open, buf + fsz, &root_close) < 0) {
        fprintf(stderr, "Malformed JSON root in %s\n", path);
        free(buf);
        return -1;
    }

    cc_config_defaults(cfg);

    char target_profile[64] = {0};
    if (profile_override != NULL && profile_override[0] != '\0') {
        snprintf(target_profile, sizeof(target_profile), "%s", profile_override);
    } else {
        const char *ap = find_json_key(root_open + 1, root_close, "active_profile");
        if (parse_json_string(ap, root_close, target_profile, sizeof(target_profile)) < 0) {
            fprintf(stderr, "Missing 'active_profile' in %s\n", path);
            free(buf);
            return -1;
        }
    }
    snprintf(cfg->profile_name, sizeof(cfg->profile_name), "%s", target_profile);

    const char *profs_val = find_json_key(root_open + 1, root_close, "profiles");
    const char *profs_close = NULL;
    if (find_matching_brace(profs_val, root_close, &profs_close) < 0) {
        fprintf(stderr, "Missing 'profiles' object in %s\n", path);
        free(buf);
        return -1;
    }

    const char *prof_val = find_json_key(profs_val + 1, profs_close, target_profile);
    const char *prof_close = NULL;
    if (find_matching_brace(prof_val, profs_close, &prof_close) < 0) {
        fprintf(stderr, "Profile '%s' not found in %s\n", target_profile, path);
        free(buf);
        return -1;
    }

    const char *p_start = prof_val + 1;
    const char *val = NULL;

    char algo_str[32] = {0};
    if ((val = find_json_key(p_start, prof_close, "algo")) != NULL) {
        if (parse_json_string(val, prof_close, algo_str, sizeof(algo_str)) < 0 ||
            cc_parse_algo(algo_str, &cfg->algo) < 0) {
            fprintf(stderr, "Invalid 'algo' in profile '%s'\n", target_profile);
            free(buf);
            return -1;
        }
    }

    if ((val = find_json_key(p_start, prof_close, "max_window")) != NULL) {
        if (parse_json_u32(val, prof_close, &cfg->max_window) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(p_start, prof_close, "ack_every_n")) != NULL) {
        if (parse_json_u32(val, prof_close, &cfg->ack_every_n) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(p_start, prof_close, "initial_cwnd")) != NULL) {
        if (parse_json_u32(val, prof_close, &cfg->initial_cwnd) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(p_start, prof_close, "rto_min_ms")) != NULL) {
        if (parse_json_u32(val, prof_close, &cfg->rto_min_ms) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(p_start, prof_close, "rto_max_ms")) != NULL) {
        if (parse_json_u32(val, prof_close, &cfg->rto_max_ms) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(p_start, prof_close, "socket_buf_kb")) != NULL) {
        if (parse_json_u32(val, prof_close, &cfg->socket_buf_kb) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(p_start, prof_close, "pacing_enabled")) != NULL) {
        if (parse_json_bool(val, prof_close, &cfg->pacing_enabled) < 0) {
            free(buf);
            return -1;
        }
    }

    free(buf);

    if (cfg->max_window < 16 || cfg->max_window > 4096 ||
        cfg->ack_every_n < 1 || cfg->ack_every_n > cfg->max_window ||
        cfg->initial_cwnd < 4 || cfg->initial_cwnd > cfg->max_window ||
        cfg->rto_min_ms < 5 || cfg->rto_min_ms > 5000 ||
        cfg->rto_max_ms < cfg->rto_min_ms || cfg->rto_max_ms > 10000 ||
        cfg->socket_buf_kb < 64 || cfg->socket_buf_kb > 16384) {
        fprintf(stderr, "Config values out of valid range in profile '%s'\n", target_profile);
        return -1;
    }

    return 0;
}

int p2p_parse_net_mode(const char *str, P2PNetMode *out) {
    if (str == NULL || out == NULL) {
        return -1;
    }
    if (strcmp(str, "ipv6_only") == 0) {
        *out = P2P_NET_IPV6_ONLY;
        return 0;
    }
    if (strcmp(str, "ipv6_prefer") == 0) {
        *out = P2P_NET_IPV6_PREFER;
        return 0;
    }
    if (strcmp(str, "ipv4_only") == 0) {
        *out = P2P_NET_IPV4_ONLY;
        return 0;
    }
    return -1;
}

const char *p2p_net_mode_name(P2PNetMode mode) {
    switch (mode) {
        case P2P_NET_IPV6_ONLY:   return "ipv6_only";
        case P2P_NET_IPV6_PREFER: return "ipv6_prefer";
        case P2P_NET_IPV4_ONLY:   return "ipv4_only";
        default:                  return "unknown";
    }
}

void p2p_config_defaults(P2PConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->node_id, sizeof(cfg->node_id), "peer-%d", (int)getpid());
    snprintf(cfg->server_host, sizeof(cfg->server_host), "127.0.0.1");
    cfg->server_port = 8765;
    snprintf(cfg->cc_config_path, sizeof(cfg->cc_config_path), "cc_config.json");
    snprintf(cfg->profile, sizeof(cfg->profile), "wifi");
    cfg->net_mode = P2P_NET_IPV6_ONLY;
    cfg->auto_accept = false;
    cfg->allow_loopback = false;
    cfg->enable_ipv6_cache = false;
    cfg->enable_ipv4 = false;
    cfg->keepalive.enabled = true;
    cfg->keepalive.interval_sec = 25;
    cfg->keepalive.max_misses = 3;
    cfg->keepalive.adaptive = false;
    cfg->keepalive.max_interval_sec = 120;
}

int p2p_config_load(const char *path, P2PConfig *cfg) {
    if (path == NULL || cfg == NULL) {
        return -1;
    }

    long fsz = 0;
    char *buf = read_json_file(path, &fsz);
    if (buf == NULL) {
        return -1;
    }

    const char *root_open = skip_ws(buf);
    const char *root_close = NULL;
    if (find_matching_brace(root_open, buf + fsz, &root_close) < 0) {
        fprintf(stderr, "Malformed JSON root in %s\n", path);
        free(buf);
        return -1;
    }

    p2p_config_defaults(cfg);
    const char *r_start = root_open + 1;
    const char *val = NULL;

    if ((val = find_json_key(r_start, root_close, "node_id")) != NULL) {
        if (parse_json_string(val, root_close, cfg->node_id, sizeof(cfg->node_id)) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(r_start, root_close, "server_host")) != NULL) {
        if (parse_json_string(val, root_close, cfg->server_host, sizeof(cfg->server_host)) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(r_start, root_close, "server_port")) != NULL) {
        uint32_t p32 = 0;
        if (parse_json_u32(val, root_close, &p32) < 0 || p32 == 0 || p32 > 65535) {
            fprintf(stderr, "Invalid 'server_port' in %s\n", path);
            free(buf);
            return -1;
        }
        cfg->server_port = (uint16_t)p32;
    }
    if ((val = find_json_key(r_start, root_close, "cc_config")) != NULL) {
        if (parse_json_string(val, root_close, cfg->cc_config_path, sizeof(cfg->cc_config_path)) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(r_start, root_close, "profile")) != NULL) {
        if (parse_json_string(val, root_close, cfg->profile, sizeof(cfg->profile)) < 0) {
            free(buf);
            return -1;
        }
    }
    if ((val = find_json_key(r_start, root_close, "auto_accept")) != NULL) {
        if (parse_json_bool(val, root_close, &cfg->auto_accept) < 0) {
            free(buf);
            return -1;
        }
    }

    const char *net_val = find_json_key(r_start, root_close, "network");
    if (net_val != NULL) {
        const char *net_close = NULL;
        if (find_matching_brace(net_val, root_close, &net_close) < 0) {
            fprintf(stderr, "Malformed 'network' object in %s\n", path);
            free(buf);
            return -1;
        }
        const char *ns = net_val + 1;
        char mode_str[32] = {0};
        if ((val = find_json_key(ns, net_close, "mode")) != NULL) {
            if (parse_json_string(val, net_close, mode_str, sizeof(mode_str)) < 0 ||
                p2p_parse_net_mode(mode_str, &cfg->net_mode) < 0) {
                fprintf(stderr, "Invalid network.mode in %s\n", path);
                free(buf);
                return -1;
            }
        }
        if ((val = find_json_key(ns, net_close, "allow_loopback")) != NULL) {
            if (parse_json_bool(val, net_close, &cfg->allow_loopback) < 0) {
                free(buf);
                return -1;
            }
        }
        if ((val = find_json_key(ns, net_close, "ipv6_startup_check")) != NULL) {
            if (parse_json_bool(val, net_close, &cfg->enable_ipv6_cache) < 0) {
                free(buf);
                return -1;
            }
        }
    }
    cfg->enable_ipv4 = (cfg->net_mode != P2P_NET_IPV6_ONLY);

    const char *ka_val = find_json_key(r_start, root_close, "keepalive");
    if (ka_val != NULL) {
        const char *ka_close = NULL;
        if (find_matching_brace(ka_val, root_close, &ka_close) < 0) {
            fprintf(stderr, "Malformed 'keepalive' object in %s\n", path);
            free(buf);
            return -1;
        }
        const char *ks = ka_val + 1;
        if ((val = find_json_key(ks, ka_close, "enabled")) != NULL) {
            if (parse_json_bool(val, ka_close, &cfg->keepalive.enabled) < 0) {
                free(buf);
                return -1;
            }
        }
        if ((val = find_json_key(ks, ka_close, "interval_sec")) != NULL) {
            if (parse_json_u32(val, ka_close, &cfg->keepalive.interval_sec) < 0) {
                free(buf);
                return -1;
            }
        }
        if ((val = find_json_key(ks, ka_close, "max_misses")) != NULL) {
            if (parse_json_u32(val, ka_close, &cfg->keepalive.max_misses) < 0) {
                free(buf);
                return -1;
            }
        }
        if ((val = find_json_key(ks, ka_close, "adaptive")) != NULL) {
            if (parse_json_bool(val, ka_close, &cfg->keepalive.adaptive) < 0) {
                free(buf);
                return -1;
            }
        }
        if ((val = find_json_key(ks, ka_close, "max_interval_sec")) != NULL) {
            if (parse_json_u32(val, ka_close, &cfg->keepalive.max_interval_sec) < 0) {
                free(buf);
                return -1;
            }
        }
    }

    free(buf);

    if (cfg->keepalive.interval_sec < 1 || cfg->keepalive.interval_sec > 3600 ||
        cfg->keepalive.max_misses < 1 || cfg->keepalive.max_misses > 20 ||
        cfg->keepalive.max_interval_sec < cfg->keepalive.interval_sec ||
        cfg->keepalive.max_interval_sec > 3600) {
        fprintf(stderr, "Keepalive settings out of range in %s\n", path);
        return -1;
    }

    return 0;
}
