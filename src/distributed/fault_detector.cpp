#include "distributed/fault_detector.h"

#include <algorithm>
#include <set>

namespace opengp {
namespace distributed {

namespace {
std::string jstr_fd(const server::JsonValue & obj, const char * key, const std::string & def = "") {
    if (!obj.is_object()) return def;
    const auto * v = obj.find(key);
    return (v && v->is_string()) ? v->as_string() : def;
}

int jint_fd(const server::JsonValue & obj, const char * key, int def = 0) {
    if (!obj.is_object()) return def;
    const auto * v = obj.find(key);
    return (v && v->is_number()) ? static_cast<int>(v->as_int(def)) : def;
}
} // namespace

// ---------------------------------------------------------------------------
// AckTimeoutStrategy
// ---------------------------------------------------------------------------

AckTimeoutStrategy::AckTimeoutStrategy(int ack_timeout_ms)
    : ack_timeout_ms_(ack_timeout_ms > 0 ? ack_timeout_ms : 5000) {}

int AckTimeoutStrategy::effective_timeout_ms(size_t payload_bytes) const {
    // Small frames (all single-token decode packets <= 64 KiB) keep exact ack_timeout_ms_.
    constexpr size_t   kSmallFrameThresholdBytes = 64ULL * 1024ULL;
    // Conservative 64 KiB/s (~0.52 Mbps) WAN transfer floor for multi-token Prefill bursts.
    constexpr uint64_t kMinWanBytesPerSec        = 64ULL * 1024ULL;
    const uint64_t     kMaxTimeoutMs             = static_cast<uint64_t>(std::max(ack_timeout_ms_, 120000));

    if (payload_bytes <= kSmallFrameThresholdBytes) {
        return ack_timeout_ms_;
    }
    const uint64_t excess_bytes = static_cast<uint64_t>(payload_bytes - kSmallFrameThresholdBytes);
    const uint64_t extra_ms     = ((excess_bytes * 1000ULL) + kMinWanBytesPerSec - 1ULL) / kMinWanBytesPerSec;
    const uint64_t total_ms     = static_cast<uint64_t>(ack_timeout_ms_) + extra_ms;
    return static_cast<int>(std::min(total_ms, kMaxTimeoutMs));
}

void AckTimeoutStrategy::on_packet_sent(const std::string & peer_id,
                                        uint32_t            packet_id,
                                        uint32_t            step_id,
                                        size_t              payload_bytes) {
    const int  timeout_ms = effective_timeout_ms(payload_bytes);
    const auto deadline   = std::chrono::steady_clock::now() +
                            std::chrono::milliseconds(timeout_ms);
    pending_[std::make_pair(peer_id, packet_id)] = PendingAck{step_id, deadline, false};
}

void AckTimeoutStrategy::on_ack_received(const std::string & peer_id,
                                         uint32_t            packet_id) {
    pending_.erase(std::make_pair(peer_id, packet_id));
}

void AckTimeoutStrategy::on_coordinator_event(const server::JsonValue & msg) {
    (void)msg;
}

std::vector<FaultEvent> AckTimeoutStrategy::tick(std::chrono::steady_clock::time_point now) {
    std::vector<FaultEvent> out;
    for (auto & kv : pending_) {
        PendingAck & p = kv.second;
        if (!p.reported && now >= p.deadline) {
            p.reported = true;
            FaultEvent ev;
            ev.session_id     = session_id_;
            ev.failed_node_id = kv.first.first;
            ev.packet_id      = kv.first.second;
            ev.step_id        = p.step_id;
            ev.reason         = "ack_timeout";
            out.push_back(std::move(ev));
        }
    }
    return out;
}

void AckTimeoutStrategy::reset_session(const std::string & session_id) {
    session_id_ = session_id;
    pending_.clear();
}

// ---------------------------------------------------------------------------
// CoordinatorHealthStrategy
// ---------------------------------------------------------------------------

void CoordinatorHealthStrategy::on_packet_sent(const std::string & peer_id,
                                               uint32_t            packet_id,
                                               uint32_t            step_id,
                                               size_t              payload_bytes) {
    (void)peer_id;
    (void)packet_id;
    (void)step_id;
    (void)payload_bytes;
}

void CoordinatorHealthStrategy::on_ack_received(const std::string & peer_id,
                                                uint32_t            packet_id) {
    (void)peer_id;
    (void)packet_id;
}

void CoordinatorHealthStrategy::on_coordinator_event(const server::JsonValue & msg) {
    if (jstr_fd(msg, "type") != "NODE_FAULT") return;

    const std::string ev_session = jstr_fd(msg, "session_id");
    if (!session_id_.empty() && !ev_session.empty() && ev_session != session_id_) {
        return;
    }

    FaultEvent ev;
    ev.session_id         = ev_session.empty() ? session_id_ : ev_session;
    ev.failed_node_id     = jstr_fd(msg, "failed_node_id");
    ev.reporter_node_id   = jstr_fd(msg, "reporter_node_id", "coordinator");
    ev.failed_layer_start = jint_fd(msg, "failed_layer_start", -1);
    ev.failed_layer_end   = jint_fd(msg, "failed_layer_end", -1);
    ev.step_id            = static_cast<uint32_t>(std::max(0, jint_fd(msg, "step_id", 0)));
    ev.reason             = jstr_fd(msg, "reason", "coordinator_fault");

    if (!ev.failed_node_id.empty()) {
        pending_faults_.push_back(std::move(ev));
    }
}

std::vector<FaultEvent> CoordinatorHealthStrategy::tick(std::chrono::steady_clock::time_point now) {
    (void)now;
    std::vector<FaultEvent> out;
    out.swap(pending_faults_);
    return out;
}

void CoordinatorHealthStrategy::reset_session(const std::string & session_id) {
    session_id_ = session_id;
    pending_faults_.clear();
}

// ---------------------------------------------------------------------------
// CompositeFaultStrategy
// ---------------------------------------------------------------------------

void CompositeFaultStrategy::add_strategy(std::unique_ptr<IFaultDetectionStrategy> strategy) {
    if (strategy) {
        strategies_.push_back(std::move(strategy));
    }
}

bool CompositeFaultStrategy::requires_ack() const {
    for (const auto & s : strategies_) {
        if (s && s->requires_ack()) return true;
    }
    return false;
}

void CompositeFaultStrategy::on_packet_sent(const std::string & peer_id,
                                            uint32_t            packet_id,
                                            uint32_t            step_id,
                                            size_t              payload_bytes) {
    for (auto & s : strategies_) {
        if (s) s->on_packet_sent(peer_id, packet_id, step_id, payload_bytes);
    }
}

void CompositeFaultStrategy::on_ack_received(const std::string & peer_id,
                                             uint32_t            packet_id) {
    for (auto & s : strategies_) {
        if (s) s->on_ack_received(peer_id, packet_id);
    }
}

void CompositeFaultStrategy::on_coordinator_event(const server::JsonValue & msg) {
    for (auto & s : strategies_) {
        if (s) s->on_coordinator_event(msg);
    }
}

std::vector<FaultEvent> CompositeFaultStrategy::tick(std::chrono::steady_clock::time_point now) {
    std::vector<FaultEvent> out;
    std::set<std::pair<std::string, std::string>> seen;
    for (auto & s : strategies_) {
        if (!s) continue;
        auto faults = s->tick(now);
        for (auto & f : faults) {
            const auto key = std::make_pair(f.failed_node_id, f.reason);
            if (seen.insert(key).second) {
                out.push_back(std::move(f));
            }
        }
    }
    return out;
}

void CompositeFaultStrategy::reset_session(const std::string & session_id) {
    for (auto & s : strategies_) {
        if (s) s->reset_session(session_id);
    }
}

// ---------------------------------------------------------------------------
// FaultDetectionFacade
// ---------------------------------------------------------------------------

FaultDetectionFacade::FaultDetectionFacade() {
    FaultDetectionConfig def;
    configure(def);
}

void FaultDetectionFacade::configure(const FaultDetectionConfig & cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cfg.mode == "ack_timeout") {
        strategy_ = std::make_unique<AckTimeoutStrategy>(cfg.ack_timeout_ms);
    } else if (cfg.mode == "coordinator") {
        strategy_ = std::make_unique<CoordinatorHealthStrategy>();
    } else {
        // Default: "composite" (also fallback for any unrecognized mode)
        auto comp = std::make_unique<CompositeFaultStrategy>();
        comp->add_strategy(std::make_unique<AckTimeoutStrategy>(cfg.ack_timeout_ms));
        comp->add_strategy(std::make_unique<CoordinatorHealthStrategy>());
        strategy_ = std::move(comp);
    }
    if (strategy_) {
        strategy_->reset_session(session_id_);
    }
    has_fault_  = false;
    last_fault_ = FaultEvent{};
}

void FaultDetectionFacade::set_strategy(std::unique_ptr<IFaultDetectionStrategy> strategy) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!strategy) {
        strategy_ = std::make_unique<AckTimeoutStrategy>();
    } else {
        strategy_ = std::move(strategy);
    }
    strategy_->reset_session(session_id_);
    has_fault_  = false;
    last_fault_ = FaultEvent{};
}

bool FaultDetectionFacade::uses_ack() const {
    std::lock_guard<std::mutex> lk(mu_);
    return strategy_ ? strategy_->requires_ack() : false;
}

std::string FaultDetectionFacade::strategy_name() const {
    std::lock_guard<std::mutex> lk(mu_);
    return strategy_ ? strategy_->name() : "none";
}

void FaultDetectionFacade::reset_session(const std::string & session_id) {
    std::lock_guard<std::mutex> lk(mu_);
    session_id_     = session_id;
    next_packet_id_ = 1;
    has_fault_      = false;
    last_fault_     = FaultEvent{};
    if (strategy_) {
        strategy_->reset_session(session_id_);
    }
}

uint32_t FaultDetectionFacade::register_outgoing_packet(const std::string & peer_id,
                                                        uint32_t            step_id,
                                                        size_t              payload_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t pid = next_packet_id_++;
    if (next_packet_id_ == 0) next_packet_id_ = 1;
    if (strategy_) {
        strategy_->on_packet_sent(peer_id, pid, step_id, payload_bytes);
    }
    return pid;
}

void FaultDetectionFacade::register_outgoing_packet_with_id(const std::string & peer_id,
                                                            uint32_t            packet_id,
                                                            uint32_t            step_id,
                                                            size_t              payload_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (strategy_) {
        strategy_->on_packet_sent(peer_id, packet_id, step_id, payload_bytes);
    }
}

void FaultDetectionFacade::register_incoming_ack(const std::string & peer_id,
                                                 uint32_t            packet_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (strategy_) {
        strategy_->on_ack_received(peer_id, packet_id);
    }
}

void FaultDetectionFacade::ingest_coordinator_event(const server::JsonValue & msg) {
    std::lock_guard<std::mutex> lk(mu_);
    if (strategy_) {
        strategy_->on_coordinator_event(msg);
    }
}

bool FaultDetectionFacade::poll_for_fault(FaultEvent & out_event) {
    std::lock_guard<std::mutex> lk(mu_);
    if (has_fault_) {
        out_event = last_fault_;
        return true;
    }
    if (!strategy_) return false;
    auto faults = strategy_->tick(std::chrono::steady_clock::now());
    if (!faults.empty()) {
        last_fault_ = std::move(faults.front());
        has_fault_  = true;
        out_event   = last_fault_;
        return true;
    }
    return false;
}

bool FaultDetectionFacade::has_fault() const {
    std::lock_guard<std::mutex> lk(mu_);
    return has_fault_;
}

} // namespace distributed
} // namespace opengp
