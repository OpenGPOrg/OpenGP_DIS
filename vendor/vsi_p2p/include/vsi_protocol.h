#ifndef VSI_PROTOCOL_H
#define VSI_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#include <sys/types.h>

#define HEADER_SIZE_V3     13
#define MAX_PAYLOAD_V3     1400
#define MAX_PACKET_V3      (HEADER_SIZE_V3 + MAX_PAYLOAD_V3)

#define MAX_SACK_RANGES_V3 16
#define SACK_HEADER_V3     18
#define MAX_SACK_PACKET_V3 (SACK_HEADER_V3 + MAX_SACK_RANGES_V3 * 8)

#define MAX_FILENAME_V3    512
#define HELLO_FIXED_SIZE   27
#define HELLO_ACK_SIZE     18
#define WINDOW_UPDATE_SIZE 17

typedef enum {
    PKT_HELLO         = 1,
    PKT_HELLO_ACK     = 2,
    PKT_DATA_V3       = 3,
    PKT_SACK_V3       = 4,
    PKT_FIN_V3        = 5,
    PKT_CLOSE_V3      = 6,
    PKT_WINDOW_UPDATE = 7
} PacketTypeV3;

typedef enum {
    HELLO_OK   = 0,
    HELLO_BUSY = 1,
    HELLO_ERR  = 2
} HelloStatus;

typedef struct {
    uint32_t start;
    uint32_t end;
} SackRangeV3;

typedef struct {
    uint8_t        type;
    uint64_t       conn_id;
    uint32_t       seq;             /* DATA/FIN: seq; SACK: cum_ack; CLOSE: reason */
    uint16_t       max_window;      /* HELLO / HELLO_ACK */
    uint16_t       ack_every;       /* HELLO / HELLO_ACK */
    uint64_t       file_size;       /* HELLO */
    uint8_t        status;          /* HELLO_ACK */
    char           filename[MAX_FILENAME_V3 + 1]; /* HELLO (supports abs dest path) */
    uint8_t        num_ranges;      /* SACK */
    uint32_t       max_seq_allowed; /* SACK / WINDOW_UPDATE flow-control credit */
    SackRangeV3    ranges[MAX_SACK_RANGES_V3];
    size_t         payload_len;     /* DATA */
    const uint8_t *payload;         /* Zero-copy pointer into rx_buf */
} PacketV3;

ssize_t encode_hello_v3(uint8_t *out, size_t cap, uint64_t conn_id,
                        uint16_t max_window, uint16_t ack_every,
                        uint64_t file_size, const char *filename);
ssize_t encode_hello_ack_v3(uint8_t *out, size_t cap, uint64_t conn_id,
                            uint16_t agreed_max_window, uint16_t agreed_ack_every,
                            uint8_t status);
ssize_t encode_data_v3(uint8_t *out, size_t cap, uint64_t conn_id, uint32_t seq,
                       const uint8_t *payload, size_t len);
ssize_t encode_sack_v3(uint8_t *out, size_t cap, uint64_t conn_id, uint32_t cum_ack,
                       uint32_t max_seq_allowed, const SackRangeV3 *ranges, uint8_t num_ranges);
ssize_t encode_window_update_v3(uint8_t *out, size_t cap, uint64_t conn_id,
                                uint32_t max_seq_allowed);
ssize_t encode_fin_v3(uint8_t *out, size_t cap, uint64_t conn_id, uint32_t seq);
ssize_t encode_close_v3(uint8_t *out, size_t cap, uint64_t conn_id, uint32_t reason);

int     decode_packet_v3(const uint8_t *raw, size_t raw_len, PacketV3 *pkt);

#ifdef __cplusplus
}
#endif

#endif /* VSI_PROTOCOL_H */
