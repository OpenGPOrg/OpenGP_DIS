#pragma once

#include "distributed/config.h"
#include "server/mini_json.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace opengp {
namespace distributed {

struct FaultEvent {
    std::string session_id;
    std::string failed_node_id;
    std::string reporter_node_id;
    int         failed_layer_start = -1;
    int         failed_layer_end   = -1;
    uint32_t    step_id            = 0;
    uint32_t    packet_id          = 0;
    std::string reason; // "ack_timeout" | "ws_disconnect" | "heartbeat_stale" | "peer_report"
};

class IFaultDetectionStrategy {
public:
    virtual ~IFaultDetectionStrategy() = default;

    virtual const char * name() const = 0;
    virtual bool requires_ack() const { return false; }

    virtual void on_packet_sent(const std::string & peer_id,
                                uint32_t            packet_id,
                                uint32_t            step_id,
                                size_t              payload_bytes = 0) = 0;
    virtual void on_ack_received(const std::string & peer_id,
                                 uint32_t            packet_id) = 0;
    virtual void on_coordinator_event(const server::JsonValue & msg) = 0;
    virtual std::vector<FaultEvent> tick(std::chrono::steady_clock::time_point now) = 0;
    virtual void reset_session(const std::string & session_id) = 0;
};

// Default data-plane fallback: times pre-compute ACT_ACK delivery from next_node_id.
class AckTimeoutStrategy : public IFaultDetectionStrategy {
public:
    explicit AckTimeoutStrategy(int ack_timeout_ms = 5000);

    const char * name() const override { return "ack_timeout"; }
    bool requires_ack() const override { return true; }

    void on_packet_sent(const std::string & peer_id,
                        uint32_t            packet_id,
                        uint32_t            step_id,
                        size_t              payload_bytes = 0) override;
    void on_ack_received(const std::string & peer_id,
                         uint32_t            packet_id) override;
    void on_coordinator_event(const server::JsonValue & msg) override;
    std::vector<FaultEvent> tick(std::chrono::steady_clock::time_point now) override;
    void reset_session(const std::string & session_id) override;

    // Scales the base ack_timeout_ms_ for large frames (> 64 KiB, e.g. multi-token Prefill)
    // so slow WAN links do not trigger false-positive ack_timeout faults while small decode
    // packets keep the exact configured ack_timeout_ms_.
    int effective_timeout_ms(size_t payload_bytes) const;

private:
    struct PendingAck {
        uint32_t                              step_id = 0;
        std::chrono::steady_clock::time_point deadline;
        bool                                  reported = false;
    };

    int                                                        ack_timeout_ms_ = 5000;
    std::string                                                session_id_;
    std::map<std::pair<std::string, uint32_t>, PendingAck>     pending_;
};

// Control-plane strategy: ingests Coordinator NODE_FAULT broadcasts.
class CoordinatorHealthStrategy : public IFaultDetectionStrategy {
public:
    const char * name() const override { return "coordinator"; }
    bool requires_ack() const override { return false; }

    void on_packet_sent(const std::string & peer_id,
                        uint32_t            packet_id,
                        uint32_t            step_id,
                        size_t              payload_bytes = 0) override;
    void on_ack_received(const std::string & peer_id,
                         uint32_t            packet_id) override;
    void on_coordinator_event(const server::JsonValue & msg) override;
    std::vector<FaultEvent> tick(std::chrono::steady_clock::time_point now) override;
    void reset_session(const std::string & session_id) override;

private:
    std::string             session_id_;
    std::vector<FaultEvent> pending_faults_;
};

// Composite strategy: runs multiple strategies in parallel and unions their fault reports.
class CompositeFaultStrategy : public IFaultDetectionStrategy {
public:
    void add_strategy(std::unique_ptr<IFaultDetectionStrategy> strategy);

    const char * name() const override { return "composite"; }
    bool requires_ack() const override;

    void on_packet_sent(const std::string & peer_id,
                        uint32_t            packet_id,
                        uint32_t            step_id,
                        size_t              payload_bytes = 0) override;
    void on_ack_received(const std::string & peer_id,
                         uint32_t            packet_id) override;
    void on_coordinator_event(const server::JsonValue & msg) override;
    std::vector<FaultEvent> tick(std::chrono::steady_clock::time_point now) override;
    void reset_session(const std::string & session_id) override;

private:
    std::vector<std::unique_ptr<IFaultDetectionStrategy>> strategies_;
};

// Thread-safe Facade — the single entry point used by DistributedExecutor.
class FaultDetectionFacade {
public:
    FaultDetectionFacade();

    void configure(const FaultDetectionConfig & cfg);
    void set_strategy(std::unique_ptr<IFaultDetectionStrategy> strategy);

    bool uses_ack() const;
    std::string strategy_name() const;

    void reset_session(const std::string & session_id);
    uint32_t register_outgoing_packet(const std::string & peer_id,
                                      uint32_t            step_id,
                                      size_t              payload_bytes = 0);
    void register_outgoing_packet_with_id(const std::string & peer_id,
                                          uint32_t            packet_id,
                                          uint32_t            step_id,
                                          size_t              payload_bytes = 0);
    void register_incoming_ack(const std::string & peer_id, uint32_t packet_id);
    void ingest_coordinator_event(const server::JsonValue & msg);

    bool poll_for_fault(FaultEvent & out_event);
    bool has_fault() const;

private:
    mutable std::mutex                       mu_;
    std::unique_ptr<IFaultDetectionStrategy> strategy_;
    std::string                              session_id_;
    uint32_t                                 next_packet_id_ = 1;
    bool                                     has_fault_      = false;
    FaultEvent                               last_fault_;
};

} // namespace distributed
} // namespace opengp
