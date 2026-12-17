#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include "vsi_p2p_ws.h"
#include "vsi_p2p_net.h"

#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static int read_random_bytes(uint8_t *out, size_t len) {
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        size_t got = 0;
        while (got < len) {
            ssize_t n = read(fd, out + got, len - got);
            if (n <= 0) {
                break;
            }
            got += (size_t)n;
        }
        close(fd);
        if (got == len) {
            return 0;
        }
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t seed = (uint64_t)ts.tv_nsec ^ ((uint64_t)getpid() << 16);
    for (size_t i = 0; i < len; i++) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        out[i] = (uint8_t)(seed >> 32);
    }
    return 0;
}

static void base64_encode(const uint8_t *in, size_t len, char *out) {
    static const char tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t j = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t b0 = in[i];
        uint32_t b1 = (i + 1 < len) ? in[i + 1] : 0;
        uint32_t b2 = (i + 2 < len) ? in[i + 2] : 0;
        uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out[j++] = tbl[(triple >> 18) & 0x3FU];
        out[j++] = tbl[(triple >> 12) & 0x3FU];
        out[j++] = (i + 1 < len) ? tbl[(triple >> 6) & 0x3FU] : '=';
        out[j++] = (i + 2 < len) ? tbl[triple & 0x3FU] : '=';
    }
    out[j] = '\0';
}

static int send_all(int fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

static int recv_exact(int fd, uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, buf + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            return -1;
        }
        got += (size_t)n;
    }
    return 0;
}

static int send_ws_frame(P2PWsClient *ws, uint8_t opcode, const uint8_t *data, size_t len) {
    if (ws == NULL || !ws->connected || ws->sockfd < 0) {
        return -1;
    }

    uint8_t header[14];
    size_t hlen = 0;
    header[hlen++] = (uint8_t)(0x80U | (opcode & 0x0FU));

    if (len < 126) {
        header[hlen++] = (uint8_t)(0x80U | len);
    } else if (len <= 0xFFFFU) {
        header[hlen++] = (uint8_t)(0x80U | 126U);
        header[hlen++] = (uint8_t)((len >> 8) & 0xFFU);
        header[hlen++] = (uint8_t)(len & 0xFFU);
    } else {
        header[hlen++] = (uint8_t)(0x80U | 127U);
        for (int i = 7; i >= 0; i--) {
            header[hlen++] = (uint8_t)(((uint64_t)len >> (i * 8)) & 0xFFU);
        }
    }

    uint8_t mask[4];
    read_random_bytes(mask, sizeof(mask));
    memcpy(header + hlen, mask, 4);
    hlen += 4;

    if (send_all(ws->sockfd, header, hlen) < 0) {
        ws->connected = false;
        return -1;
    }
    if (len > 0 && data != NULL) {
        uint8_t *masked = malloc(len);
        if (masked == NULL) {
            return -1;
        }
        for (size_t i = 0; i < len; i++) {
            masked[i] = data[i] ^ mask[i & 3U];
        }
        int rc = send_all(ws->sockfd, masked, len);
        free(masked);
        if (rc < 0) {
            ws->connected = false;
            return -1;
        }
    }
    return 0;
}

int p2p_ws_connect(P2PWsClient *ws, const char *host, uint16_t port) {
    if (ws == NULL || host == NULL || port == 0) {
        return -1;
    }
    memset(ws, 0, sizeof(*ws));
    ws->sockfd = -1;

    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%u", port);

    p2p_log("P2P WS", "Resolving signaling server %s:%s (AF_UNSPEC)...", host, port_str);

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo *res = NULL;
    int gai = getaddrinfo(host, port_str, &hints, &res);
    if (gai != 0) {
        p2p_log("P2P WS", "ERROR getaddrinfo(%s:%s): %s", host, port_str, gai_strerror(gai));
        return -1;
    }

    int fd = -1;
    char resolved_str[96] = {0};
    for (struct addrinfo *rp = res; rp != NULL; rp = rp->ai_next) {
        struct sockaddr_storage ss;
        memset(&ss, 0, sizeof(ss));
        memcpy(&ss, rp->ai_addr, rp->ai_addrlen);
        p2p_format_sockaddr(&ss, resolved_str, sizeof(resolved_str));

        fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) {
            continue;
        }
        p2p_log("P2P WS", "Connecting TCP socket fd=%d (%s) -> %s",
                fd, (rp->ai_family == AF_INET6) ? "AF_INET6" : "AF_INET", resolved_str);
        if (connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
            break;
        }
        p2p_log("P2P WS", "TCP connect to %s failed: %s", resolved_str, strerror(errno));
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);

    if (fd < 0) {
        p2p_log("P2P WS", "ERROR Could not connect to %s:%u", host, port);
        return -1;
    }
    p2p_log("P2P WS", "TCP connected to %s (fd=%d)", resolved_str, fd);

    uint8_t nonce[16];
    read_random_bytes(nonce, sizeof(nonce));
    char key_b64[32];
    base64_encode(nonce, sizeof(nonce), key_b64);

    char req[1024];
    int rlen = snprintf(req, sizeof(req),
                        "GET / HTTP/1.1\r\n"
                        "Host: %s:%u\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        "Sec-WebSocket-Key: %s\r\n"
                        "Sec-WebSocket-Version: 13\r\n\r\n",
                        host, port, key_b64);
    if (rlen <= 0 || send_all(fd, (const uint8_t *)req, (size_t)rlen) < 0) {
        close(fd);
        return -1;
    }

    char resp[2048];
    size_t got = 0;
    bool headers_done = false;
    while (got + 1 < sizeof(resp)) {
        ssize_t n = recv(fd, resp + got, 1, 0);
        if (n <= 0) {
            close(fd);
            return -1;
        }
        got += (size_t)n;
        resp[got] = '\0';
        if (got >= 4 && strcmp(resp + got - 4, "\r\n\r\n") == 0) {
            headers_done = true;
            break;
        }
    }
    if (!headers_done || strstr(resp, " 101 ") == NULL) {
        p2p_log("P2P WS", "ERROR Handshake failed:\n%s", resp);
        close(fd);
        return -1;
    }

    p2p_log("P2P WS", "WebSocket handshake OK (101 Switching Protocols)");
    ws->sockfd = fd;
    ws->connected = true;
    return 0;
}

int p2p_ws_send_text(P2PWsClient *ws, const char *text, size_t len) {
    return send_ws_frame(ws, 0x1, (const uint8_t *)text, len);
}

int p2p_ws_send_pong(P2PWsClient *ws, const uint8_t *data, size_t len) {
    return send_ws_frame(ws, 0xA, data, (len > 125) ? 125 : len);
}

void p2p_ws_close(P2PWsClient *ws) {
    if (ws == NULL) {
        return;
    }
    if (ws->connected && ws->sockfd >= 0) {
        uint8_t code[2] = {0x03, 0xE8};
        send_ws_frame(ws, 0x8, code, 2);
    }
    if (ws->sockfd >= 0) {
        close(ws->sockfd);
        ws->sockfd = -1;
    }
    ws->connected = false;
}

int p2p_ws_recv_text(P2PWsClient *ws, char *out_buf, size_t cap) {
    if (ws == NULL || !ws->connected || ws->sockfd < 0 || out_buf == NULL || cap == 0) {
        return -1;
    }

    uint8_t hdr[2];
    if (recv_exact(ws->sockfd, hdr, 2) < 0) {
        ws->connected = false;
        return -1;
    }

    uint8_t opcode = hdr[0] & 0x0FU;
    bool masked = (hdr[1] & 0x80U) != 0;
    uint64_t len = hdr[1] & 0x7FU;

    if (len == 126) {
        uint8_t ext[2];
        if (recv_exact(ws->sockfd, ext, 2) < 0) {
            ws->connected = false;
            return -1;
        }
        len = ((uint64_t)ext[0] << 8) | ext[1];
    } else if (len == 127) {
        uint8_t ext[8];
        if (recv_exact(ws->sockfd, ext, 8) < 0) {
            ws->connected = false;
            return -1;
        }
        len = 0;
        for (int i = 0; i < 8; i++) {
            len = (len << 8) | ext[i];
        }
    }

    uint8_t mask[4] = {0};
    if (masked && recv_exact(ws->sockfd, mask, 4) < 0) {
        ws->connected = false;
        return -1;
    }

    if (len >= cap) {
        uint8_t tmp[256];
        uint64_t rem = len;
        while (rem > 0) {
            size_t chunk = (rem > sizeof(tmp)) ? sizeof(tmp) : (size_t)rem;
            if (recv_exact(ws->sockfd, tmp, chunk) < 0) {
                ws->connected = false;
                return -1;
            }
            rem -= chunk;
        }
        return 0;
    }

    if (len > 0 && recv_exact(ws->sockfd, (uint8_t *)out_buf, (size_t)len) < 0) {
        ws->connected = false;
        return -1;
    }
    if (masked) {
        for (size_t i = 0; i < (size_t)len; i++) {
            out_buf[i] ^= (char)mask[i & 3U];
        }
    }
    out_buf[len] = '\0';

    if (opcode == 0x8) {
        p2p_log("P2P WS", "RX CLOSE frame from server");
        ws->connected = false;
        return -1;
    }
    if (opcode == 0x9) {
        p2p_ws_send_pong(ws, (const uint8_t *)out_buf, (size_t)len);
        return 0;
    }
    if (opcode == 0xA) {
        return 0;
    }
    return (int)len;
}
