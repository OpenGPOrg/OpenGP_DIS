#include "distributed/passive_checkpoint.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace opengp {
namespace distributed {

namespace {

void write_u32_le(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

uint32_t read_u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

std::string url_encode(const std::string & s) {
    std::ostringstream oss;
    static const char hex[] = "0123456789ABCDEF";
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            oss << static_cast<char>(c);
        } else {
            oss << '%' << hex[(c >> 4) & 0xF] << hex[c & 0xF];
        }
    }
    return oss.str();
}

int connect_tcp(const std::string & host, int port, int timeout_ms) {
    struct addrinfo hints {};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo * res = nullptr;
    const std::string port_str = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0) {
        return -1;
    }

    int fd = -1;
    for (struct addrinfo * p = res; p; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) {
            break;
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    (void)timeout_ms;
    return fd;
}

bool send_all_bytes(int fd, const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool http_post(const std::string &          host,
               int                          port,
               const std::string &          path_and_query,
               const std::vector<uint8_t> & body,
               int                          timeout_ms,
               int &                        out_status,
               std::vector<uint8_t> &       out_body) {
    out_status = 0;
    out_body.clear();

    int fd = connect_tcp(host, port, timeout_ms);
    if (fd < 0) return false;

    std::ostringstream req;
    req << "POST " << path_and_query << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: application/octet-stream\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    const std::string hdr = req.str();

    bool ok = send_all_bytes(fd, hdr.data(), hdr.size()) &&
              (body.empty() || send_all_bytes(fd, body.data(), body.size()));
    if (!ok) {
        ::close(fd);
        return false;
    }

    std::vector<uint8_t> raw;
    uint8_t chunk[16384];
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 30000);
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            ::close(fd);
            return false;
        }
        const int wait_ms = static_cast<int>(
            std::min<int64_t>(1000, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
        struct pollfd pfd { fd, POLLIN, 0 };
        int pr = ::poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        raw.insert(raw.end(), chunk, chunk + n);
    }
    ::close(fd);

    const std::string sep = "\r\n\r\n";
    auto it = std::search(raw.begin(), raw.end(), sep.begin(), sep.end());
    if (it == raw.end()) return false;

    std::string resp_hdr(raw.begin(), it);
    size_t sp1 = resp_hdr.find(' ');
    if (sp1 == std::string::npos) return false;
    out_status = std::atoi(resp_hdr.c_str() + sp1 + 1);

    const uint8_t * bstart = &(*(it + sep.size()));
    const size_t blen = static_cast<size_t>(raw.end() - (it + sep.size()));
    out_body.assign(bstart, bstart + blen);
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// HttpPassiveStorageClient
// ---------------------------------------------------------------------------

HttpPassiveStorageClient::HttpPassiveStorageClient(std::string base_url) {
    if (base_url.rfind("http://", 0) == 0) {
        base_url = base_url.substr(7);
    }
    size_t slash = base_url.find('/');
    if (slash != std::string::npos) {
        base_url = base_url.substr(0, slash);
    }
    size_t colon = base_url.rfind(':');
    if (colon != std::string::npos) {
        host_ = base_url.substr(0, colon);
        port_ = std::atoi(base_url.substr(colon + 1).c_str());
    } else {
        host_ = base_url;
        port_ = 7070;
    }
    valid_ = !host_.empty() && port_ > 0 && port_ <= 65535;
}

bool HttpPassiveStorageClient::store_group_checkpoint(const std::string &          group_key,
                                                      const std::string &          cp_id,
                                                      uint32_t                     start_pos,
                                                      uint32_t                     n_tokens,
                                                      const std::vector<uint8_t> & payload,
                                                      int                          rs_k,
                                                      int                          rs_m,
                                                      int                          timeout_ms) {
    if (!valid_) return false;
    std::ostringstream path;
    path << "/v1/checkpoint/store?group_key=" << url_encode(group_key)
         << "&checkpoint_id=" << url_encode(cp_id)
         << "&start_pos=" << start_pos
         << "&n_tokens=" << n_tokens
         << "&k=" << rs_k
         << "&m=" << rs_m;

    int status = 0;
    std::vector<uint8_t> resp;
    if (!http_post(host_, port_, path.str(), payload, timeout_ms, status, resp)) {
        return false;
    }
    return status >= 200 && status < 300;
}

bool HttpPassiveStorageClient::restore_group(const std::string &                   group_key,
                                             std::vector<RestoredCheckpointBlob> & out_blobs,
                                             int                                   timeout_ms) {
    out_blobs.clear();
    if (!valid_) return false;

    const std::string path = "/v1/checkpoint/restore-group?group_key=" + url_encode(group_key);
    int status = 0;
    std::vector<uint8_t> raw;
    if (!http_post(host_, port_, path, {}, timeout_ms, status, raw)) {
        return false;
    }
    if (status < 200 || status >= 300 || raw.size() < 4) {
        return false;
    }

    const uint32_t count = read_u32_le(raw.data());
    size_t off = 4;
    out_blobs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (off + 12 > raw.size()) {
            out_blobs.clear();
            return false;
        }
        RestoredCheckpointBlob b;
        b.start_pos = read_u32_le(raw.data() + off);
        b.n_tokens  = read_u32_le(raw.data() + off + 4);
        const uint32_t len = read_u32_le(raw.data() + off + 8);
        off += 12;
        if (off + len > raw.size()) {
            out_blobs.clear();
            return false;
        }
        b.payload.assign(raw.data() + off, raw.data() + off + len);
        off += len;
        out_blobs.push_back(std::move(b));
    }
    return true;
}

// ---------------------------------------------------------------------------
// Binary activation batch packing
// ---------------------------------------------------------------------------

bool pack_activation_batch(const std::vector<WireActivationMsg> & msgs,
                           size_t                                 max_payload_bytes,
                           std::vector<uint8_t> &                 out_blob) {
    out_blob.clear();
    write_u32_le(out_blob, static_cast<uint32_t>(msgs.size()));
    for (const auto & m : msgs) {
        std::vector<uint8_t> framed;
        if (!serialize_wire_msg(m, max_payload_bytes, framed)) {
            out_blob.clear();
            return false;
        }
        write_u32_le(out_blob, static_cast<uint32_t>(framed.size()));
        out_blob.insert(out_blob.end(), framed.begin(), framed.end());
    }
    return true;
}

bool unpack_activation_batch(const std::vector<uint8_t> &     blob,
                             size_t                           max_payload_bytes,
                             std::vector<WireActivationMsg> & out_msgs) {
    out_msgs.clear();
    if (blob.size() < 4) return false;
    const uint32_t count = read_u32_le(blob.data());
    size_t off = 4;
    out_msgs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (off + 4 > blob.size()) {
            out_msgs.clear();
            return false;
        }
        const uint32_t flen = read_u32_le(blob.data() + off);
        off += 4;
        if (off + flen > blob.size()) {
            out_msgs.clear();
            return false;
        }
        WireActivationMsg msg;
        if (!deserialize_wire_msg(blob.data() + off, flen, max_payload_bytes, msg)) {
            out_msgs.clear();
            return false;
        }
        off += flen;
        out_msgs.push_back(std::move(msg));
    }
    return true;
}

// ---------------------------------------------------------------------------
// ActivationCheckpointBuffer
// ---------------------------------------------------------------------------

ActivationCheckpointBuffer::~ActivationCheckpointBuffer() {
    stop_session();
}

void ActivationCheckpointBuffer::start_session(const std::string &             session_id,
                                               int                             last_layer,
                                               const PassiveCheckpointConfig & cfg,
                                               size_t                          max_payload_bytes) {
    stop_session();
    std::lock_guard<std::mutex> lk(mu_);
    cfg_               = cfg;
    enabled_           = cfg.enabled && !session_id.empty() && last_layer >= 0;
    group_key_         = session_id + "_" + std::to_string(last_layer);
    max_payload_bytes_ = max_payload_bytes > 0 ? max_payload_bytes : (64ULL * 1024ULL * 1024ULL);
    next_cp_seq_       = 0;
    tail_items_.clear();
    upload_queue_.clear();

    if (enabled_) {
        client_  = std::make_unique<HttpPassiveStorageClient>(cfg_.daemon_url);
        running_ = true;
        worker_  = std::thread(&ActivationCheckpointBuffer::upload_loop, this);
    }
}

void ActivationCheckpointBuffer::stop_session() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        running_ = false;
        cv_.notify_all();
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    std::lock_guard<std::mutex> lk(mu_);
    enabled_ = false;
    tail_items_.clear();
    upload_queue_.clear();
    client_.reset();
}

bool ActivationCheckpointBuffer::enabled() const {
    std::lock_guard<std::mutex> lk(mu_);
    return enabled_;
}

void ActivationCheckpointBuffer::set_verbose(bool verbose) {
    std::lock_guard<std::mutex> lk(mu_);
    verbose_ = verbose;
}

std::string ActivationCheckpointBuffer::group_key() const {
    std::lock_guard<std::mutex> lk(mu_);
    return group_key_;
}

void ActivationCheckpointBuffer::record_step(const WireActivationMsg & msg) {
    if (msg.msg_type != WireMsgType::ACT_INTERMEDIATE || msg.pos_ids.empty()) return;

    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_) return;

    const uint32_t start_pos = static_cast<uint32_t>(std::max<int32_t>(0, msg.pos_ids.front()));
    const uint32_t n_tok     = msg.n_tokens;
    const uint32_t end_pos   = start_pos + n_tok;

    // On a new conversation reset (pos 0), discard stale tail items.
    if (start_pos == 0 && !tail_items_.empty()) {
        tail_items_.clear();
    }

    BufferedItem item;
    item.start_pos = start_pos;
    item.end_pos   = end_pos;
    item.n_tokens  = n_tok;
    item.queued    = false;
    item.msg       = msg;
    tail_items_.push_back(std::move(item));

    // Count unqueued buffered tokens.
    uint32_t unqueued_tokens = 0;
    for (const auto & it : tail_items_) {
        if (!it.queued) unqueued_tokens += it.n_tokens;
    }

    const int threshold = (cfg_.checkpoint_tokens > 0) ? cfg_.checkpoint_tokens : 32;
    const bool flush_now = (msg.step_id == 0) || (static_cast<int>(unqueued_tokens) >= threshold);
    if (!flush_now) return;

    std::vector<WireActivationMsg> batch;
    uint32_t b_start = 0;
    uint32_t b_end   = 0;
    uint32_t b_toks  = 0;
    bool first = true;
    for (auto & it : tail_items_) {
        if (it.queued) continue;
        if (first) {
            b_start = it.start_pos;
            first   = false;
        }
        b_end   = std::max(b_end, it.end_pos);
        b_toks += it.n_tokens;
        it.queued = true;
        batch.push_back(it.msg);
    }

    if (batch.empty()) return;

    UploadJob job;
    job.group_key = group_key_;
    job.cp_id     = "cp" + std::to_string(next_cp_seq_++);
    job.start_pos = b_start;
    job.end_pos   = b_end;
    job.n_tokens  = b_toks;
    if (pack_activation_batch(batch, max_payload_bytes_, job.blob)) {
        upload_queue_.push_back(std::move(job));
        cv_.notify_one();
    }
}

std::vector<WireActivationMsg> ActivationCheckpointBuffer::get_tail_from(size_t from_pos) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<WireActivationMsg> out;
    for (const auto & it : tail_items_) {
        if (it.start_pos >= from_pos) {
            out.push_back(it.msg);
        }
    }
    std::sort(out.begin(), out.end(), [](const WireActivationMsg & a, const WireActivationMsg & b) {
        const int32_t pa = a.pos_ids.empty() ? 0 : a.pos_ids.front();
        const int32_t pb = b.pos_ids.empty() ? 0 : b.pos_ids.front();
        return pa < pb;
    });
    return out;
}

void ActivationCheckpointBuffer::upload_loop() {
    while (true) {
        UploadJob job;
        PassiveCheckpointConfig local_cfg;
        IPassiveStorageClient * raw_client = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return !running_ || !upload_queue_.empty(); });
            if (upload_queue_.empty()) {
                if (!running_) break;
                continue;
            }
            job        = std::move(upload_queue_.front());
            upload_queue_.pop_front();
            local_cfg  = cfg_;
            raw_client = client_.get();
        }

        if (!raw_client) continue;
        const bool ok = raw_client->store_group_checkpoint(
            job.group_key, job.cp_id, job.start_pos, job.n_tokens,
            job.blob, local_cfg.rs_k, local_cfg.rs_m, local_cfg.http_timeout_ms);

        if (ok) {
            std::lock_guard<std::mutex> lk(mu_);
            // Prune confirmed items from in-memory tail only after passive cluster confirms HTTP 200.
            tail_items_.erase(
                std::remove_if(tail_items_.begin(), tail_items_.end(),
                               [&](const BufferedItem & it) { return it.end_pos <= job.end_pos; }),
                tail_items_.end());
            if (verbose_) {
                std::fprintf(stdout, "[Checkpoint] Stored %s/%s (pos=[%u..%u), %u toks, %zu bytes)\n",
                             job.group_key.c_str(), job.cp_id.c_str(),
                             job.start_pos, job.end_pos, job.n_tokens, job.blob.size());
            }
        } else {
            // Keep items in RAM (mark unqueued) so direct tail replay from prev_node_id still has them.
            std::lock_guard<std::mutex> lk(mu_);
            for (auto & it : tail_items_) {
                if (it.start_pos >= job.start_pos && it.end_pos <= job.end_pos) {
                    it.queued = false;
                }
            }
            std::fprintf(stderr, "[!] [Checkpoint] Failed to store %s/%s — retained in RAM for tail replay\n",
                         job.group_key.c_str(), job.cp_id.c_str());
        }
    }
}

} // namespace distributed
} // namespace opengp
