#include "vsi_protocol.h"

#include <string.h>

static void write_u16_be(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)((v >> 8) & 0xFFU);
    p[1] = (uint8_t)(v & 0xFFU);
}

static uint16_t read_u16_be(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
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

static void write_header_v3(uint8_t *out, uint8_t type, uint64_t conn_id, uint32_t seq) {
    out[0] = type;
    write_u64_be(out + 1, conn_id);
    write_u32_be(out + 9, seq);
}

ssize_t encode_hello_v3(uint8_t *out, size_t cap, uint64_t conn_id,
                        uint16_t max_window, uint16_t ack_every,
                        uint64_t file_size, const char *filename) {
    if (out == NULL) {
        return -1;
    }
    size_t fname_len = (filename != NULL) ? strlen(filename) : 0;
    if (fname_len > MAX_FILENAME_V3) {
        fname_len = MAX_FILENAME_V3;
    }
    size_t total = HELLO_FIXED_SIZE + fname_len;
    if (total > cap) {
        return -1;
    }

    write_header_v3(out, PKT_HELLO, conn_id, 0);
    write_u16_be(out + 13, max_window);
    write_u16_be(out + 15, ack_every);
    write_u64_be(out + 17, file_size);
    write_u16_be(out + 25, (uint16_t)fname_len);
    if (fname_len > 0) {
        memcpy(out + HELLO_FIXED_SIZE, filename, fname_len);
    }
    return (ssize_t)total;
}

ssize_t encode_hello_ack_v3(uint8_t *out, size_t cap, uint64_t conn_id,
                            uint16_t agreed_max_window, uint16_t agreed_ack_every,
                            uint8_t status) {
    if (out == NULL || cap < HELLO_ACK_SIZE) {
        return -1;
    }
    write_header_v3(out, PKT_HELLO_ACK, conn_id, 0);
    write_u16_be(out + 13, agreed_max_window);
    write_u16_be(out + 15, agreed_ack_every);
    out[17] = status;
    return HELLO_ACK_SIZE;
}

ssize_t encode_data_v3(uint8_t *out, size_t cap, uint64_t conn_id, uint32_t seq,
                       const uint8_t *payload, size_t len) {
    if (out == NULL || len > MAX_PAYLOAD_V3) {
        return -1;
    }
    size_t total = HEADER_SIZE_V3 + len;
    if (total > cap) {
        return -1;
    }
    write_header_v3(out, PKT_DATA_V3, conn_id, seq);
    if (len > 0 && payload != NULL) {
        memcpy(out + HEADER_SIZE_V3, payload, len);
    }
    return (ssize_t)total;
}

ssize_t encode_sack_v3(uint8_t *out, size_t cap, uint64_t conn_id, uint32_t cum_ack,
                       uint32_t max_seq_allowed, const SackRangeV3 *ranges, uint8_t num_ranges) {
    if (out == NULL || num_ranges > MAX_SACK_RANGES_V3) {
        return -1;
    }
    if (num_ranges > 0 && ranges == NULL) {
        return -1;
    }
    size_t total = SACK_HEADER_V3 + (size_t)num_ranges * 8;
    if (total > cap) {
        return -1;
    }

    write_header_v3(out, PKT_SACK_V3, conn_id, cum_ack);
    write_u32_be(out + 13, max_seq_allowed);
    out[17] = num_ranges;

    size_t off = SACK_HEADER_V3;
    for (uint8_t i = 0; i < num_ranges; i++) {
        write_u32_be(out + off, ranges[i].start);
        write_u32_be(out + off + 4, ranges[i].end);
        off += 8;
    }
    return (ssize_t)total;
}

ssize_t encode_window_update_v3(uint8_t *out, size_t cap, uint64_t conn_id,
                                uint32_t max_seq_allowed) {
    if (out == NULL || cap < WINDOW_UPDATE_SIZE) {
        return -1;
    }
    write_header_v3(out, PKT_WINDOW_UPDATE, conn_id, 0);
    write_u32_be(out + 13, max_seq_allowed);
    return WINDOW_UPDATE_SIZE;
}

ssize_t encode_fin_v3(uint8_t *out, size_t cap, uint64_t conn_id, uint32_t seq) {
    if (out == NULL || cap < HEADER_SIZE_V3) {
        return -1;
    }
    write_header_v3(out, PKT_FIN_V3, conn_id, seq);
    return HEADER_SIZE_V3;
}

ssize_t encode_close_v3(uint8_t *out, size_t cap, uint64_t conn_id, uint32_t reason) {
    if (out == NULL || cap < HEADER_SIZE_V3) {
        return -1;
    }
    write_header_v3(out, PKT_CLOSE_V3, conn_id, reason);
    return HEADER_SIZE_V3;
}

int decode_packet_v3(const uint8_t *raw, size_t raw_len, PacketV3 *pkt) {
    if (raw == NULL || pkt == NULL || raw_len < HEADER_SIZE_V3 || raw_len > MAX_PACKET_V3) {
        return -1;
    }

    pkt->type = raw[0];
    pkt->conn_id = read_u64_be(raw + 1);
    pkt->seq = read_u32_be(raw + 9);

    switch (pkt->type) {
        case PKT_HELLO: {
            if (raw_len < HELLO_FIXED_SIZE) {
                return -1;
            }
            pkt->max_window = read_u16_be(raw + 13);
            pkt->ack_every = read_u16_be(raw + 15);
            pkt->file_size = read_u64_be(raw + 17);
            uint16_t fname_len = read_u16_be(raw + 25);
            if (fname_len > MAX_FILENAME_V3 || raw_len != (size_t)HELLO_FIXED_SIZE + fname_len) {
                return -1;
            }
            if (fname_len > 0) {
                memcpy(pkt->filename, raw + HELLO_FIXED_SIZE, fname_len);
            }
            pkt->filename[fname_len] = '\0';
            return 0;
        }

        case PKT_HELLO_ACK:
            if (raw_len != HELLO_ACK_SIZE) {
                return -1;
            }
            pkt->max_window = read_u16_be(raw + 13);
            pkt->ack_every = read_u16_be(raw + 15);
            pkt->status = raw[17];
            return 0;

        case PKT_DATA_V3:
            pkt->payload_len = raw_len - HEADER_SIZE_V3;
            pkt->payload = (pkt->payload_len > 0) ? (raw + HEADER_SIZE_V3) : NULL;
            return 0;

        case PKT_SACK_V3: {
            if (raw_len < SACK_HEADER_V3) {
                return -1;
            }
            pkt->max_seq_allowed = read_u32_be(raw + 13);
            uint8_t nr = raw[17];
            if (nr > MAX_SACK_RANGES_V3 || raw_len != SACK_HEADER_V3 + (size_t)nr * 8) {
                return -1;
            }
            pkt->num_ranges = nr;
            size_t off = SACK_HEADER_V3;
            for (uint8_t i = 0; i < nr; i++) {
                pkt->ranges[i].start = read_u32_be(raw + off);
                pkt->ranges[i].end = read_u32_be(raw + off + 4);
                off += 8;
            }
            return 0;
        }

        case PKT_WINDOW_UPDATE:
            if (raw_len != WINDOW_UPDATE_SIZE) {
                return -1;
            }
            pkt->max_seq_allowed = read_u32_be(raw + 13);
            return 0;

        case PKT_FIN_V3:
        case PKT_CLOSE_V3:
            return (raw_len == HEADER_SIZE_V3) ? 0 : -1;

        default:
            return -1;
    }
}
