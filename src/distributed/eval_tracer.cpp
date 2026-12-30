#include "distributed/eval_tracer.h"
#include "common/eval_utils.h"

#include <cstdio>
#include <fstream>
#include <sstream>

namespace opengp {
namespace distributed {

namespace {
std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '"')       out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else                out.push_back(static_cast<char>(c));
    }
    return out;
}

bool write_binary_atomic(const std::string & path, const uint8_t * data, size_t len) {
    const std::string tmp = path + ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (data && len > 0) {
        f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(len));
    }
    f.flush();
    if (!f.good()) {
        f.close();
        std::remove(tmp.c_str());
        return false;
    }
    f.close();
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}
} // namespace

bool WireAuditTap::init(const std::string & wire_dir, const std::string & self_node_id) {
    if (wire_dir.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    wire_dir_     = wire_dir;
    self_node_id_ = self_node_id;
    if (!eval::ensure_directory(wire_dir_ + "/send") ||
        !eval::ensure_directory(wire_dir_ + "/recv")) {
        return false;
    }
    enabled_ = true;
    return true;
}

void WireAuditTap::set_active_case(const std::string & case_id) {
    std::lock_guard<std::mutex> lk(mu_);
    active_case_ = case_id.empty() ? "default" : case_id;
}

void WireAuditTap::reset_counters() {
    send_count_.store(0, std::memory_order_relaxed);
    recv_count_.store(0, std::memory_order_relaxed);
    compressed_send_count_.store(0, std::memory_order_relaxed);
}

std::string WireAuditTap::sanitize(const std::string & s) const {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? "node" : out;
}

void WireAuditTap::record_send(const std::string & peer_node_id,
                               uint32_t            step_id,
                               uint32_t            next_layer,
                               uint8_t             msg_type,
                               uint8_t             dtype,
                               const uint8_t *     original_payload,
                               size_t              original_bytes,
                               size_t              wire_payload_bytes,
                               const std::string & codec) {
    if (!enabled_ || !original_payload || original_bytes == 0) return;
    // Only record activation tensors (ACT_INTERMEDIATE=1, ACT_FINAL_HIDDEN=2, ACT_EVAL_FINAL_BATCH=6)
    if (msg_type != 1 && msg_type != 2 && msg_type != 6) return;

    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t seq  = send_seq_.fetch_add(1, std::memory_order_relaxed);
    const std::string edge =
        sanitize(self_node_id_) + "-" + sanitize(peer_node_id) +
        "-L" + std::to_string(next_layer) + "-T" + std::to_string(static_cast<int>(msg_type));
    const std::string rel =
        "send/" + sanitize(active_case_) + "_" + edge + "_s" + std::to_string(step_id) +
        "_" + std::to_string(seq) + ".bin";
    const std::string full = wire_dir_ + "/" + rel;
    if (!write_binary_atomic(full, original_payload, original_bytes)) return;

    const std::string sha = eval::sha256_bytes(original_payload, original_bytes);
    std::ofstream jf(wire_dir_ + "/send_packets.jsonl", std::ios::app);
    if (jf) {
        jf << "{\"case\":\"" << json_escape(active_case_)
           << "\",\"edge\":\"" << json_escape(edge)
           << "\",\"step\":" << step_id
           << ",\"seq\":" << seq
           << ",\"msg_type\":" << static_cast<int>(msg_type)
           << ",\"dtype\":" << static_cast<int>(dtype)
           << ",\"original\":\"" << json_escape(rel)
           << "\",\"original_bytes\":" << original_bytes
           << ",\"payload_bytes\":" << wire_payload_bytes
           << ",\"sha256\":\"" << sha
           << "\",\"codec\":\"" << json_escape(codec) << "\"}\n";
    }
    send_count_.fetch_add(1, std::memory_order_relaxed);
    if (codec != "raw") {
        compressed_send_count_.fetch_add(1, std::memory_order_relaxed);
    }
}

void WireAuditTap::record_recv(const std::string & peer_node_id,
                               uint32_t            step_id,
                               uint32_t            next_layer,
                               uint8_t             msg_type,
                               uint8_t             dtype,
                               const uint8_t *     restored_payload,
                               size_t              restored_bytes,
                               size_t              wire_payload_bytes,
                               const std::string & codec,
                               bool                restore_ok) {
    if (!enabled_ || !restored_payload || restored_bytes == 0) return;
    if (msg_type != 1 && msg_type != 2 && msg_type != 6) return;

    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t seq = recv_seq_.fetch_add(1, std::memory_order_relaxed);
    const std::string edge =
        sanitize(peer_node_id) + "-" + sanitize(self_node_id_) +
        "-L" + std::to_string(next_layer) + "-T" + std::to_string(static_cast<int>(msg_type));
    const std::string rel =
        "recv/" + sanitize(active_case_) + "_" + edge + "_s" + std::to_string(step_id) +
        "_" + std::to_string(seq) + ".bin";
    const std::string full = wire_dir_ + "/" + rel;
    if (!write_binary_atomic(full, restored_payload, restored_bytes)) return;

    const std::string sha = eval::sha256_bytes(restored_payload, restored_bytes);
    std::ofstream jf(wire_dir_ + "/recv_packets.jsonl", std::ios::app);
    if (jf) {
        jf << "{\"case\":\"" << json_escape(active_case_)
           << "\",\"edge\":\"" << json_escape(edge)
           << "\",\"step\":" << step_id
           << ",\"seq\":" << seq
           << ",\"msg_type\":" << static_cast<int>(msg_type)
           << ",\"dtype\":" << static_cast<int>(dtype)
           << ",\"restored\":\"" << json_escape(rel)
           << "\",\"restored_bytes\":" << restored_bytes
           << ",\"payload_bytes\":" << wire_payload_bytes
           << ",\"sha256\":\"" << sha
           << "\",\"restore_ok\":" << (restore_ok ? "true" : "false")
           << ",\"codec\":\"" << json_escape(codec) << "\"}\n";
    }
    recv_count_.fetch_add(1, std::memory_order_relaxed);
}

} // namespace distributed
} // namespace opengp
