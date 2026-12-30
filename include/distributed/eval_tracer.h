#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace opengp {
namespace distributed {

// Opt-in wire audit tap for distributed lossless/lossy compression verification.
// Attached to ICommunicator only when --trace-wire is enabled (zero overhead when nullptr).
class WireAuditTap {
public:
    WireAuditTap() = default;

    bool init(const std::string & wire_dir, const std::string & self_node_id);
    void set_active_case(const std::string & case_id);
    bool is_enabled() const { return enabled_; }

    // Called by communicator right after OutgoingFrame::prepare() on sender
    void record_send(const std::string & peer_node_id,
                     uint32_t            step_id,
                     uint32_t            next_layer,
                     uint8_t             msg_type,
                     uint8_t             dtype,
                     const uint8_t *     original_payload,
                     size_t              original_bytes,
                     size_t              wire_payload_bytes,
                     const std::string & codec);

    // Called by communicator right after IncomingFrame::restore() on receiver
    void record_recv(const std::string & peer_node_id,
                     uint32_t            step_id,
                     uint32_t            next_layer,
                     uint8_t             msg_type,
                     uint8_t             dtype,
                     const uint8_t *     restored_payload,
                     size_t              restored_bytes,
                     size_t              wire_payload_bytes,
                     const std::string & codec,
                     bool                restore_ok);

    uint64_t send_count() const { return send_count_.load(std::memory_order_relaxed); }
    uint64_t recv_count() const { return recv_count_.load(std::memory_order_relaxed); }
    uint64_t compressed_send_count() const { return compressed_send_count_.load(std::memory_order_relaxed); }
    void     reset_counters();

private:
    std::string sanitize(const std::string & s) const;

    bool                  enabled_ = false;
    std::string           wire_dir_;
    std::string           self_node_id_;
    mutable std::mutex    mu_;
    std::string           active_case_ = "default";
    std::atomic<uint64_t> send_seq_{0};
    std::atomic<uint64_t> recv_seq_{0};
    std::atomic<uint64_t> send_count_{0};
    std::atomic<uint64_t> recv_count_{0};
    std::atomic<uint64_t> compressed_send_count_{0};
};

} // namespace distributed
} // namespace opengp
