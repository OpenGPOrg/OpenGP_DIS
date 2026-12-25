#pragma once

#include "distributed/communicator.h"
#include "distributed/config.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace opengp {
namespace distributed {

struct RestoredCheckpointBlob {
    uint32_t             start_pos = 0;
    uint32_t             n_tokens  = 0;
    std::vector<uint8_t> payload;
};

// Clean abstraction for talking to the passive RS+Kademlia storage cluster.
class IPassiveStorageClient {
public:
    virtual ~IPassiveStorageClient() = default;

    virtual bool store_group_checkpoint(const std::string &          group_key,
                                        const std::string &          cp_id,
                                        uint32_t                     start_pos,
                                        uint32_t                     n_tokens,
                                        const std::vector<uint8_t> & payload,
                                        int                          rs_k,
                                        int                          rs_m,
                                        int                          timeout_ms) = 0;

    virtual bool restore_group(const std::string &                   group_key,
                               std::vector<RestoredCheckpointBlob> & out_blobs,
                               int                                   timeout_ms) = 0;
};

// Pure POSIX HTTP/1.1 client speaking to the local `rs-p2p client-daemon` sidecar.
class HttpPassiveStorageClient : public IPassiveStorageClient {
public:
    explicit HttpPassiveStorageClient(std::string base_url);

    bool store_group_checkpoint(const std::string &          group_key,
                                const std::string &          cp_id,
                                uint32_t                     start_pos,
                                uint32_t                     n_tokens,
                                const std::vector<uint8_t> & payload,
                                int                          rs_k,
                                int                          rs_m,
                                int                          timeout_ms) override;

    bool restore_group(const std::string &                   group_key,
                       std::vector<RestoredCheckpointBlob> & out_blobs,
                       int                                   timeout_ms) override;

private:
    std::string host_;
    int         port_ = 7070;
    bool        valid_ = false;
};

// Binary framing helpers for packing a batch of WireActivationMsg into one checkpoint blob.
bool pack_activation_batch(const std::vector<WireActivationMsg> & msgs,
                           size_t                                 max_payload_bytes,
                           std::vector<uint8_t> &                 out_blob);

bool unpack_activation_batch(const std::vector<uint8_t> &     blob,
                             size_t                           max_payload_bytes,
                             std::vector<WireActivationMsg> & out_msgs);

// Async boundary activation checkpoint buffer for a single active (non-tail) node.
// Buffers outgoing activations for lastlayer = stage.layer_end - 1:
//   - Flushes prefill (step_id == 0) immediately as cp0
//   - Flushes every checkpoint_tokens (default 32) decode tokens as cp1, cp2, ...
//   - Retains the unflushed tail in RAM until the passive cluster confirms HTTP 200,
//     so prev_node_id can send it directly to a replacement node on SEND_TAIL_ACTIVATIONS.
class ActivationCheckpointBuffer {
public:
    ActivationCheckpointBuffer() = default;
    ~ActivationCheckpointBuffer();

    ActivationCheckpointBuffer(const ActivationCheckpointBuffer &) = delete;
    ActivationCheckpointBuffer & operator=(const ActivationCheckpointBuffer &) = delete;

    void start_session(const std::string &             session_id,
                       int                             last_layer,
                       const PassiveCheckpointConfig & cfg,
                       size_t                          max_payload_bytes);

    void stop_session();

    void set_verbose(bool verbose);

    void record_step(const WireActivationMsg & msg);

    // Returns all buffered activations whose start position >= from_pos, ordered by start_pos.
    std::vector<WireActivationMsg> get_tail_from(size_t from_pos) const;

    bool        enabled() const;
    std::string group_key() const;

private:
    struct BufferedItem {
        uint32_t          start_pos = 0;
        uint32_t          end_pos   = 0;
        uint32_t          n_tokens  = 0;
        bool              queued    = false;
        WireActivationMsg msg;
    };

    struct UploadJob {
        std::string          group_key;
        std::string          cp_id;
        uint32_t             start_pos = 0;
        uint32_t             end_pos   = 0;
        uint32_t             n_tokens  = 0;
        std::vector<uint8_t> blob;
    };

    void upload_loop();

    mutable std::mutex                     mu_;
    std::condition_variable                cv_;
    bool                                   running_           = false;
    bool                                   enabled_           = false;
    bool                                   verbose_           = true;
    PassiveCheckpointConfig                cfg_;
    std::string                            group_key_;
    size_t                                 max_payload_bytes_ = 64ULL * 1024ULL * 1024ULL;
    uint32_t                               next_cp_seq_       = 0;
    std::vector<BufferedItem>              tail_items_;
    std::deque<UploadJob>                  upload_queue_;
    std::unique_ptr<IPassiveStorageClient> client_;
    std::thread                            worker_;
};

} // namespace distributed
} // namespace opengp
