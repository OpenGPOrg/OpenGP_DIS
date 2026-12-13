#include "distributed/vsi_communicator.h"
#include "server/mini_json.h"
#include "vsi_p2p_net.h"
#include "vsi_p2p_probe.h"
#include "vsi_transfer.h"

#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ifaddrs.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <set>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace opengp {
namespace distributed {

namespace {
using opengp::server::JsonValue;

std::string jstr(const JsonValue * obj, const char * key, const std::string & def = "") {
    if (!obj || !obj->is_object()) return def;
    const JsonValue * v = obj->find(key);
    return (v && v->is_string()) ? v->as_string() : def;
}

int jint(const JsonValue * obj, const char * key, int def = 0) {
    if (!obj || !obj->is_object()) return def;
    const JsonValue * v = obj->find(key);
    return (v && v->is_number()) ? static_cast<int>(v->as_int(def)) : def;
}

JsonValue candidates_to_json(const P2PCandidate * cands, int n) {
    JsonValue arr = JsonValue::array();
    for (int i = 0; i < n; ++i) {
        JsonValue c = JsonValue::object();
        c.set("id", JsonValue::from_string(cands[i].id));
        c.set("family", JsonValue::from_string(cands[i].family));
        c.set("type", JsonValue::from_string(cands[i].type));
        c.set("ip", JsonValue::from_string(cands[i].ip));
        c.set("port", JsonValue::from_int(cands[i].port));
        c.set("prio", JsonValue::from_int(static_cast<int64_t>(cands[i].prio)));
        arr.push_back(std::move(c));
    }
    return arr;
}

int json_to_candidates(const JsonValue * arr, P2PCandidate * out_cands, int max_cands) {
    if (!arr || !arr->is_array()) return 0;
    int count = 0;
    for (const auto & item : arr->as_array()) {
        if (count >= max_cands || !item.is_object()) break;
        P2PCandidate & c = out_cands[count];
        std::memset(&c, 0, sizeof(c));
        std::snprintf(c.id, sizeof(c.id), "%s", jstr(&item, "id").c_str());
        std::snprintf(c.family, sizeof(c.family), "%s", jstr(&item, "family").c_str());
        std::snprintf(c.type, sizeof(c.type), "%s", jstr(&item, "type").c_str());
        std::snprintf(c.ip, sizeof(c.ip), "%s", jstr(&item, "ip").c_str());
        c.port = static_cast<uint16_t>(jint(&item, "port", 0));
        c.prio = static_cast<uint32_t>(jint(&item, "prio", 0));
        ++count;
    }
    return count;
}

bool parse_host_port_item(const std::string & item, std::string & out_ip, uint16_t & out_port) {
    std::string s = item;
    if (s.empty()) return false;
    if (s.front() == '[') {
        size_t rb = s.find(']');
        if (rb == std::string::npos || rb + 2 >= s.size() || s[rb + 1] != ':') return false;
        out_ip = s.substr(1, rb - 1);
        out_port = static_cast<uint16_t>(std::atoi(s.substr(rb + 2).c_str()));
        return !out_ip.empty() && out_port > 0;
    }
    size_t colon = s.rfind(':');
    if (colon == std::string::npos) return false;
    out_ip = s.substr(0, colon);
    out_port = static_cast<uint16_t>(std::atoi(s.substr(colon + 1).c_str()));
    return !out_ip.empty() && out_port > 0;
}

std::vector<std::pair<std::string, uint16_t>> split_endpoints(const std::string & csv) {
    std::vector<std::pair<std::string, uint16_t>> out;
    size_t start = 0;
    while (start < csv.size()) {
        size_t comma = csv.find(',', start);
        std::string tok = (comma == std::string::npos) ? csv.substr(start) : csv.substr(start, comma - start);
        std::string ip;
        uint16_t port = 0;
        if (parse_host_port_item(tok, ip, port)) {
            out.emplace_back(ip, port);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

bool is_ipv6_str(const std::string & ip) {
    return ip.find(':') != std::string::npos;
}

void send_lan_pkt_to(int fd, const std::string & ip, uint16_t port,
                     uint8_t type, uint64_t conn_id, uint16_t p6, uint16_t p4,
                     const std::string & from_id, const std::string & to_id) {
    if (fd < 0 || ip.empty() || port == 0) return;
    if (from_id.size() > 64 || to_id.size() > 64) return;

    uint8_t buf[256];
    const uint32_t magic = 0x4F47504CU; // "OGPL"
    std::memcpy(buf + 0, &magic, 4);
    buf[4] = type;
    std::memcpy(buf + 5, &conn_id, 8);
    std::memcpy(buf + 13, &p6, 2);
    std::memcpy(buf + 15, &p4, 2);
    buf[17] = static_cast<uint8_t>(from_id.size());
    buf[18] = static_cast<uint8_t>(to_id.size());
    size_t off = 19;
    std::memcpy(buf + off, from_id.data(), from_id.size());
    off += from_id.size();
    std::memcpy(buf + off, to_id.data(), to_id.size());
    off += to_id.size();

    struct sockaddr_storage ss {};
    socklen_t sslen = 0;
    if (is_ipv6_str(ip)) {
        auto * sin6 = reinterpret_cast<struct sockaddr_in6 *>(&ss);
        sin6->sin6_family = AF_INET6;
        sin6->sin6_port = htons(port);
        if (::inet_pton(AF_INET6, ip.c_str(), &sin6->sin6_addr) != 1) return;
        sslen = sizeof(struct sockaddr_in6);
    } else {
        // If fd is AF_INET6 dual-stack, send via IPv4-mapped IPv6 address ::ffff:a.b.c.d
        struct in_addr in4 {};
        if (::inet_pton(AF_INET, ip.c_str(), &in4) != 1) return;
        auto * sin6 = reinterpret_cast<struct sockaddr_in6 *>(&ss);
        sin6->sin6_family = AF_INET6;
        sin6->sin6_port = htons(port);
        sin6->sin6_addr.s6_addr[10] = 0xff;
        sin6->sin6_addr.s6_addr[11] = 0xff;
        std::memcpy(&sin6->sin6_addr.s6_addr[12], &in4, 4);
        sslen = sizeof(struct sockaddr_in6);
    }
    ::sendto(fd, buf, off, MSG_DONTWAIT, reinterpret_cast<const struct sockaddr *>(&ss), sslen);
}

bool decode_lan_pkt(const uint8_t * data, size_t len,
                    const struct sockaddr_storage & src,
                    uint8_t & out_type, uint64_t & out_cid,
                    uint16_t & out_p6, uint16_t & out_p4,
                    std::string & out_from, std::string & out_to,
                    std::string & out_ip, uint16_t & out_port) {
    if (len < 19) return false;
    uint32_t magic = 0;
    std::memcpy(&magic, data, 4);
    if (magic != 0x4F47504CU) return false;
    out_type = data[4];
    std::memcpy(&out_cid, data + 5, 8);
    std::memcpy(&out_p6, data + 13, 2);
    std::memcpy(&out_p4, data + 15, 2);
    uint8_t fl = data[17], tl = data[18];
    if (19 + static_cast<size_t>(fl) + static_cast<size_t>(tl) != len) return false;
    out_from.assign(reinterpret_cast<const char *>(data + 19), fl);
    out_to.assign(reinterpret_cast<const char *>(data + 19 + fl), tl);

    char ipbuf[INET6_ADDRSTRLEN] = {};
    if (src.ss_family == AF_INET6) {
        const auto * s6 = reinterpret_cast<const struct sockaddr_in6 *>(&src);
        out_port = ntohs(s6->sin6_port);
        if (IN6_IS_ADDR_V4MAPPED(&s6->sin6_addr)) {
            struct in_addr in4 {};
            std::memcpy(&in4, &s6->sin6_addr.s6_addr[12], 4);
            ::inet_ntop(AF_INET, &in4, ipbuf, sizeof(ipbuf));
        } else {
            ::inet_ntop(AF_INET6, &s6->sin6_addr, ipbuf, sizeof(ipbuf));
        }
        out_ip = ipbuf;
    } else if (src.ss_family == AF_INET) {
        const auto * s4 = reinterpret_cast<const struct sockaddr_in *>(&src);
        out_port = ntohs(s4->sin_port);
        ::inet_ntop(AF_INET, &s4->sin_addr, ipbuf, sizeof(ipbuf));
        out_ip = ipbuf;
    } else {
        return false;
    }
    return true;
}

} // namespace

VsiP2pCommunicator::~VsiP2pCommunicator() {
    close_all();
}

bool VsiP2pCommunicator::ensure_signaling_connected() {
    if (sig_ws_.is_connected()) {
        return true;
    }

    for (int attempt = 0; attempt < 8; ++attempt) {
        if (!sig_ws_.connect(cfg_.vsi_p2p.signaling_ws_url, cfg_.connect_timeout_ms)) {
            std::fprintf(stderr, "[-] VsiP2pCommunicator: failed to connect to signaling server at '%s'\n",
                         cfg_.vsi_p2p.signaling_ws_url.c_str());
            sig_ws_.close();
            return false;
        }

        JsonValue payload = JsonValue::object();
        payload.set("node_id", JsonValue::from_string(self_node_id_));
        JsonValue reg = JsonValue::object();
        reg.set("type", JsonValue::from_string("REGISTER"));
        reg.set("payload", std::move(payload));

        if (!sig_ws_.send_text(reg.dump())) {
            std::fprintf(stderr, "[-] VsiP2pCommunicator: failed to send REGISTER to signaling server\n");
            sig_ws_.close();
            return false;
        }

        std::string raw;
        if (sig_ws_.recv_text(raw, 10000) <= 0) {
            std::fprintf(stderr, "[-] VsiP2pCommunicator: timed out waiting for signaling REGISTER_OK\n");
            sig_ws_.close();
            return false;
        }

        JsonValue resp;
        std::string jerr;
        if (JsonValue::parse(raw, resp, jerr)) {
            if (jstr(&resp, "type") == "REGISTER_OK") {
                return true;
            }
            const JsonValue * err_pl = resp.find("payload");
            if (jstr(&resp, "type") == "REGISTER_ERR" &&
                jstr(err_pl, "code") == "CODE_ID_IN_USE" &&
                attempt + 1 < 8) {
                sig_ws_.close();
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                continue;
            }
        }

        std::fprintf(stderr, "[-] VsiP2pCommunicator: signaling registration failed: %s\n", raw.c_str());
        sig_ws_.close();
        return false;
    }

    sig_ws_.close();
    return false;
}

bool VsiP2pCommunicator::ensure_lan_socket_bound(const CommunicatorConfig & cfg) {
    if (lan_fd_ >= 0) {
        return true;
    }

    std::memset(cached_ipv6_, 0, sizeof(cached_ipv6_));
    p2p_net_init_ipv6_cache(cached_ipv6_, sizeof(cached_ipv6_), false);

    int fd = ::socket(AF_INET6, SOCK_DGRAM, 0);
    if (fd >= 0) {
        int reuse = 1;
        int v6only = 0; // Dual-stack so ::ffff:a.b.c.d and native IPv6 share one rendezvous port
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        ::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));

        struct sockaddr_in6 addr {};
        addr.sin6_family = AF_INET6;
        addr.sin6_addr   = in6addr_any;
        addr.sin6_port   = htons(static_cast<uint16_t>(std::max(0, cfg.listen_port)));
        if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
            addr.sin6_port = 0; // Fallback to ephemeral port if configured port is busy
            if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
                ::close(fd);
                fd = -1;
            }
        }
        if (fd >= 0) {
            struct sockaddr_in6 bound {};
            socklen_t blen = sizeof(bound);
            if (::getsockname(fd, reinterpret_cast<struct sockaddr *>(&bound), &blen) == 0) {
                lan_port_ = ntohs(bound.sin6_port);
            }
            lan_fd_ = fd;
        }
    }

    // Gather local LAN endpoints to advertise in Coordinator peer_directory
    std::vector<std::string> eps;
    std::set<std::string> seen;
    auto add_ep = [&](const std::string & ep) {
        if (!ep.empty() && seen.insert(ep).second) eps.push_back(ep);
    };

    if (lan_port_ > 0) {
        if (cached_ipv6_[0] != '\0') {
            add_ep("[" + std::string(cached_ipv6_) + "]:" + std::to_string(lan_port_));
        }
        if (cfg.vsi_p2p.enable_ipv4 && !cfg.advertise_host.empty()) {
            add_ep(cfg.advertise_host + ":" + std::to_string(lan_port_));
        }
        struct ifaddrs * ifa = nullptr;
        if (::getifaddrs(&ifa) == 0 && ifa) {
            for (struct ifaddrs * p = ifa; p != nullptr; p = p->ifa_next) {
                if (!p->ifa_addr || !(p->ifa_flags & IFF_UP)) continue;
                bool is_lo = (p->ifa_flags & IFF_LOOPBACK) != 0;
                if (is_lo && !cfg.vsi_p2p.allow_loopback) continue;
                char ipbuf[INET6_ADDRSTRLEN] = {};
                if (p->ifa_addr->sa_family == AF_INET6) {
                    const auto * s6 = reinterpret_cast<const struct sockaddr_in6 *>(p->ifa_addr);
                    if (IN6_IS_ADDR_LINKLOCAL(&s6->sin6_addr)) continue;
                    if (IN6_IS_ADDR_LOOPBACK(&s6->sin6_addr) && !cfg.vsi_p2p.allow_loopback) continue;
                    if (::inet_ntop(AF_INET6, &s6->sin6_addr, ipbuf, sizeof(ipbuf))) {
                        add_ep("[" + std::string(ipbuf) + "]:" + std::to_string(lan_port_));
                    }
                } else if (cfg.vsi_p2p.enable_ipv4 && p->ifa_addr->sa_family == AF_INET) {
                    const auto * s4 = reinterpret_cast<const struct sockaddr_in *>(p->ifa_addr);
                    uint32_t ipn = ntohl(s4->sin_addr.s_addr);
                    if ((ipn >> 16) == 0xA9FE) continue; // skip 169.254.x.x
                    if ((ipn >> 24) == 127 && !cfg.vsi_p2p.allow_loopback) continue;
                    if (::inet_ntop(AF_INET, &s4->sin_addr, ipbuf, sizeof(ipbuf))) {
                        add_ep(std::string(ipbuf) + ":" + std::to_string(lan_port_));
                    }
                }
            }
            ::freeifaddrs(ifa);
        }
    }

    advertised_lan_ep_.clear();
    for (size_t i = 0; i < eps.size(); ++i) {
        if (i > 0) advertised_lan_ep_.push_back(',');
        advertised_lan_ep_ += eps[i];
    }
    return true;
}

bool VsiP2pCommunicator::pre_register_init(const CommunicatorConfig & cfg) {
    cfg_ = cfg;
    return ensure_lan_socket_bound(cfg);
}

std::string VsiP2pCommunicator::advertised_endpoint() const {
    return advertised_lan_ep_;
}

bool VsiP2pCommunicator::init(const CommunicatorConfig & cfg, const std::string & self_node_id) {
    cfg_          = cfg;
    self_node_id_ = self_node_id;

    cc_config_defaults(&cc_cfg_);
    if (!cfg_.vsi_p2p.config_path.empty()) {
        cc_config_load(cfg_.vsi_p2p.config_path.c_str(),
                       cfg_.vsi_p2p.cc_profile.empty() ? nullptr : cfg_.vsi_p2p.cc_profile.c_str(),
                       &cc_cfg_);
    }

    ensure_lan_socket_bound(cfg);

    std::printf("[VSI_P2P] Ready for '%s' (profile=%s, ipv6=%s, lan_port=%u, wan_signaling=%s)\n",
                self_node_id_.c_str(),
                cc_cfg_.profile_name,
                cached_ipv6_[0] ? cached_ipv6_ : "none",
                static_cast<unsigned>(lan_port_),
                cfg_.vsi_p2p.signaling_ws_url.empty() ? "disabled" : cfg_.vsi_p2p.signaling_ws_url.c_str());
    return true;
}

void VsiP2pCommunicator::update_peer_directory(const std::unordered_map<std::string, std::string> & id_to_endpoint) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & kv : id_to_endpoint) {
        peer_endpoints_[kv.first] = kv.second;
    }
}

bool VsiP2pCommunicator::try_establish_lan_direct(const std::string & peer_id, bool initiate, int timeout_ms) {
    if (lan_fd_ < 0) return false;

    std::string ep_csv;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = peer_endpoints_.find(peer_id);
        if (it != peer_endpoints_.end()) ep_csv = it->second;
    }
    auto peer_eps = split_endpoints(ep_csv);
    if (initiate && peer_eps.empty()) {
        return false;
    }

    int sock6 = -1, sock4 = -1;
    uint16_t port6 = 0, port4 = 0;
    if (p2p_bind_udp_sockets(&sock6, &port6, &sock4, &port4, cfg_.vsi_p2p.enable_ipv4) < 0) {
        return false;
    }

    P2PCandidate local_cands[P2P_MAX_CANDIDATES];
    int num_local = p2p_gather_candidates(cached_ipv6_, port6, port4,
                                          cfg_.vsi_p2p.allow_loopback,
                                          cfg_.vsi_p2p.enable_ipv4,
                                          local_cands, P2P_MAX_CANDIDATES);
    if (num_local <= 0) {
        if (sock6 >= 0) ::close(sock6);
        if (sock4 >= 0) ::close(sock4);
        return false;
    }

    uint64_t conn_id = 0;
    LanPacket peer_pkt {};
    bool got_peer = false;

    if (initiate) {
        conn_id = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count()) ^
            ((++attempt_seq_) * 0x9E3779B97F4A7C15ULL);
        if (conn_id == 0) conn_id = 1;
        // Drain any stale packets for this peer from earlier failed attempts
        pending_lan_syns_.erase(peer_id);
        pending_lan_acks_.erase(peer_id);
    } else {
        // Drain any stale ACK for this peer; keep valid SYN only if it has a non-zero conn_id
        pending_lan_acks_.erase(peer_id);
        auto it_syn = pending_lan_syns_.find(peer_id);
        if (it_syn != pending_lan_syns_.end() && it_syn->second.conn_id == 0) {
            pending_lan_syns_.erase(it_syn);
        }
    }

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    auto next_send = std::chrono::steady_clock::now();

    while (!got_peer) {
        if (!initiate) {
            auto it_syn = pending_lan_syns_.find(peer_id);
            if (it_syn != pending_lan_syns_.end() && it_syn->second.conn_id != 0) {
                peer_pkt = it_syn->second;
                pending_lan_syns_.erase(it_syn);
                conn_id = peer_pkt.conn_id;
                got_peer = true;
                break;
            }
        } else {
            auto it_ack = pending_lan_acks_.find(peer_id);
            if (it_ack != pending_lan_acks_.end() && it_ack->second.conn_id == conn_id) {
                peer_pkt = it_ack->second;
                pending_lan_acks_.erase(it_ack);
                got_peer = true;
                break;
            }
        }

        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;

        // Both sides transmit LAN_SYN periodically to punch through local ufw/iptables conntrack
        if (now >= next_send) {
            for (const auto & ep : peer_eps) {
                if (!cfg_.vsi_p2p.enable_ipv4 && !is_ipv6_str(ep.first)) continue;
                send_lan_pkt_to(lan_fd_, ep.first, ep.second, 1, conn_id, port6, port4, self_node_id_, peer_id);
            }
            next_send = now + std::chrono::milliseconds(200);
        }

        int rem = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd { lan_fd_, POLLIN, 0 };
        int pr = ::poll(&pfd, 1, std::min(rem, 100));
        if (pr <= 0) continue;

        uint8_t rx[256];
        struct sockaddr_storage src {};
        socklen_t slen = sizeof(src);
        ssize_t n = ::recvfrom(lan_fd_, rx, sizeof(rx), MSG_DONTWAIT,
                               reinterpret_cast<struct sockaddr *>(&src), &slen);
        if (n <= 0) continue;

        LanPacket pkt {};
        if (!decode_lan_pkt(rx, static_cast<size_t>(n), src,
                            pkt.type, pkt.conn_id, pkt.port6, pkt.port4,
                            pkt.from_id, pkt.to_id, pkt.sender_ip, pkt.sender_port)) {
            continue;
        }
        if (pkt.to_id != self_node_id_) continue;

        if (pkt.type == 1) {
            if (!initiate && pkt.from_id == peer_id && pkt.conn_id != 0) {
                peer_pkt = pkt;
                conn_id = pkt.conn_id;
                got_peer = true;
            } else if (initiate && pkt.from_id == peer_id) {
                // Responder's firewall-punch SYN arrived; immediately reply with our SYN(conn_id)
                send_lan_pkt_to(lan_fd_, pkt.sender_ip, pkt.sender_port,
                                1, conn_id, port6, port4, self_node_id_, peer_id);
            } else if (pkt.conn_id != 0) {
                pending_lan_syns_[pkt.from_id] = pkt;
            }
        } else if (pkt.type == 2) {
            if (initiate && pkt.from_id == peer_id && pkt.conn_id == conn_id) {
                peer_pkt = pkt;
                got_peer = true;
            } else {
                pending_lan_acks_[pkt.from_id] = pkt;
            }
        }
    }

    if (!got_peer) {
        if (sock6 >= 0) ::close(sock6);
        if (sock4 >= 0) ::close(sock4);
        return false;
    }

    if (!initiate) {
        // Responder sends ACK(conn_id) back 3x so Initiator receives our ports + matching conn_id
        for (int i = 0; i < 3; ++i) {
            send_lan_pkt_to(lan_fd_, peer_pkt.sender_ip, peer_pkt.sender_port,
                            2, conn_id, port6, port4, self_node_id_, peer_id);
        }
    }

    // Match the exact address family that succeeded in LAN_SYN/LAN_ACK so both peers agree
    P2PCandidate peer_cands[P2P_MAX_CANDIDATES];
    int num_peer = 0;
    std::set<std::string> added_ips;
    const bool use_v6_family = is_ipv6_str(peer_pkt.sender_ip) && peer_pkt.port6 > 0;
    auto push_cand = [&](const std::string & ip, uint16_t port, uint32_t prio) {
        if (num_peer >= P2P_MAX_CANDIDATES || ip.empty() || port == 0) return;
        std::string key = ip + ":" + std::to_string(port);
        if (!added_ips.insert(key).second) return;
        P2PCandidate & c = peer_cands[num_peer++];
        std::memset(&c, 0, sizeof(c));
        std::snprintf(c.id, sizeof(c.id), "lan%d", num_peer);
        std::snprintf(c.family, sizeof(c.family), "%s", is_ipv6_str(ip) ? "ipv6" : "ipv4");
        std::snprintf(c.type, sizeof(c.type), "host");
        std::snprintf(c.ip, sizeof(c.ip), "%s", ip.c_str());
        c.port = port;
        c.prio = prio;
    };

    if (use_v6_family) {
        push_cand(peer_pkt.sender_ip, peer_pkt.port6, 2147483647U);
    } else if (!is_ipv6_str(peer_pkt.sender_ip) && peer_pkt.port4 > 0 && cfg_.vsi_p2p.enable_ipv4) {
        push_cand(peer_pkt.sender_ip, peer_pkt.port4, 2113929215U);
    }
    if (num_peer == 0) {
        for (const auto & ep : peer_eps) {
            if (is_ipv6_str(ep.first) && peer_pkt.port6 > 0) {
                push_cand(ep.first, peer_pkt.port6, 2130706430U);
            } else if (!is_ipv6_str(ep.first) && peer_pkt.port4 > 0 && cfg_.vsi_p2p.enable_ipv4) {
                push_cand(ep.first, peer_pkt.port4, 2100000000U);
            }
        }
    }

    if (num_peer == 0) {
        if (sock6 >= 0) ::close(sock6);
        if (sock4 >= 0) ::close(sock4);
        return false;
    }

    P2PEstablishedLink link {};
    if (p2p_establish_direct_udp(sock6, sock4, conn_id, initiate,
                                 local_cands, num_local, peer_cands, num_peer,
                                 2000, &link) < 0) {
        return false;
    }
    if (p2p_verify_post_handoff(&link) < 0) {
        if (link.udp_sockfd >= 0) ::close(link.udp_sockfd);
        return false;
    }

    std::printf("[VSI_P2P] Direct LAN UDP established with '%s' (bypassed cloud signaling)\n",
                peer_id.c_str());
    std::lock_guard<std::mutex> lk(mu_);
    links_[peer_id] = link;
    return true;
}

bool VsiP2pCommunicator::establish_with_peer(const std::string & peer_id, bool initiate) {
    int sock6 = -1, sock4 = -1;
    uint16_t port6 = 0, port4 = 0;
    if (p2p_bind_udp_sockets(&sock6, &port6, &sock4, &port4, cfg_.vsi_p2p.enable_ipv4) < 0) {
        std::fprintf(stderr, "[-] VsiP2pCommunicator: p2p_bind_udp_sockets failed\n");
        return false;
    }

    P2PCandidate local_cands[P2P_MAX_CANDIDATES];
    int num_local = p2p_gather_candidates(cached_ipv6_, port6, port4,
                                          cfg_.vsi_p2p.allow_loopback,
                                          cfg_.vsi_p2p.enable_ipv4,
                                          local_cands, P2P_MAX_CANDIDATES);
    if (num_local <= 0) {
        std::fprintf(stderr, "[-] VsiP2pCommunicator: no local UDP candidates gathered (check allow_loopback / ipv6 / enable_ipv4)\n");
        if (sock6 >= 0) ::close(sock6);
        if (sock4 >= 0) ::close(sock4);
        return false;
    }

    std::string my_attempt_id;
    if (initiate) {
        my_attempt_id = self_node_id_ + "_" + peer_id + "_" + std::to_string(++attempt_seq_);
        JsonValue payload = JsonValue::object();
        payload.set("target_id", JsonValue::from_string(peer_id));
        payload.set("attempt_id", JsonValue::from_string(my_attempt_id));
        payload.set("candidates", candidates_to_json(local_cands, num_local));
        JsonValue req = JsonValue::object();
        req.set("type", JsonValue::from_string("CONNECT_REQ"));
        req.set("payload", std::move(payload));
        if (!sig_ws_.send_text(req.dump())) {
            if (sock6 >= 0) ::close(sock6);
            if (sock4 >= 0) ::close(sock4);
            return false;
        }
    } else {
        // Check if invite already buffered
        auto it_inv = pending_invites_.find(peer_id);
        if (it_inv != pending_invites_.end()) {
            my_attempt_id = it_inv->second;
            pending_invites_.erase(it_inv);
        }
    }

    // Wait for CONNECT_INVITE (if responder) and then CONNECT_READY
    bool accepted_sent = initiate;
    JsonValue ready_payload;
    bool got_ready = false;

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(30000);
    while (!got_ready) {
        if (!initiate && !accepted_sent && !my_attempt_id.empty()) {
            JsonValue payload = JsonValue::object();
            payload.set("attempt_id", JsonValue::from_string(my_attempt_id));
            payload.set("candidates", candidates_to_json(local_cands, num_local));
            JsonValue acc = JsonValue::object();
            acc.set("type", JsonValue::from_string("CONNECT_ACCEPT"));
            acc.set("payload", std::move(payload));
            if (!sig_ws_.send_text(acc.dump())) break;
            accepted_sent = true;
        }

        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        int rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());

        std::string raw;
        int r = sig_ws_.recv_text(raw, std::min(rem_ms, 5000));
        if (r < 0) break;
        if (r == 0) continue;

        JsonValue msg;
        std::string jerr;
        if (!JsonValue::parse(raw, msg, jerr)) continue;
        std::string mtype = jstr(&msg, "type");
        const JsonValue * pl = msg.find("payload");

        if (mtype == "CONNECT_INVITE") {
            std::string from_id = jstr(pl, "from_id");
            std::string aid     = jstr(pl, "attempt_id");
            if (from_id == peer_id && !initiate && my_attempt_id.empty()) {
                my_attempt_id = aid;
            } else if (!from_id.empty()) {
                pending_invites_[from_id] = aid;
            }
        } else if (mtype == "CONNECT_READY") {
            std::string ready_peer = jstr(pl, "peer_id");
            std::string ready_aid  = jstr(pl, "attempt_id");
            if (ready_peer == peer_id && (my_attempt_id.empty() || ready_aid == my_attempt_id)) {
                ready_payload = *pl;
                got_ready = true;
            }
        } else if (mtype == "CONNECT_ERROR") {
            std::string code = jstr(pl, "code");
            std::string emsg = jstr(pl, "message");
            // Retry briefly if peer hasn't registered with signaling yet
            if (code == "PEER_OFFLINE" && initiate) {
                std::fprintf(stderr, "[!] VsiP2pCommunicator: '%s' not yet on signaling (%s)\n",
                             peer_id.c_str(), emsg.c_str());
            } else {
                std::fprintf(stderr, "[-] VsiP2pCommunicator CONNECT_ERROR (%s): %s\n",
                             code.c_str(), emsg.c_str());
            }
            break;
        }
    }

    if (!got_ready) {
        if (sock6 >= 0) ::close(sock6);
        if (sock4 >= 0) ::close(sock4);
        return false;
    }

    std::string conn_hex       = jstr(&ready_payload, "conn_id");
    std::string role           = jstr(&ready_payload, "role");
    uint64_t    conn_id        = std::strtoull(conn_hex.c_str(), nullptr, 16);
    bool        is_controlling = (role == "controlling");

    P2PCandidate peer_cands[P2P_MAX_CANDIDATES];
    int num_peer = json_to_candidates(ready_payload.find("peer_candidates"),
                                      peer_cands, P2P_MAX_CANDIDATES);

    P2PEstablishedLink link {};
    if (p2p_establish_direct_udp(sock6, sock4, conn_id, is_controlling,
                                 local_cands, num_local, peer_cands, num_peer,
                                 cfg_.vsi_p2p.probe_timeout_ms, &link) < 0) {
        std::fprintf(stderr, "[-] VsiP2pCommunicator: UDP hole punch failed with '%s'\n", peer_id.c_str());
        return false;
    }

    if (p2p_verify_post_handoff(&link) < 0) {
        std::fprintf(stderr, "[-] VsiP2pCommunicator: post-handoff verify failed with '%s'\n", peer_id.c_str());
        if (link.udp_sockfd >= 0) ::close(link.udp_sockfd);
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    links_[peer_id] = link;
    return true;
}

bool VsiP2pCommunicator::prepare_links(const std::string & prev_node_id,
                                       const std::string & next_node_id,
                                       const std::string & head_node_id) {
    std::set<std::string> peers_needed;
    for (const auto & p : { prev_node_id, next_node_id, head_node_id }) {
        if (!p.empty() && p != self_node_id_) {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = links_.find(p);
            if (it == links_.end() || it->second.udp_sockfd < 0) {
                peers_needed.insert(p);
            }
        }
    }

    if (peers_needed.empty()) {
        return true;
    }

    // 1. Try direct LAN UDP rendezvous first (zero signaling server traffic on same LAN)
    // Allow generous timeout when no WAN signaling fallback is configured (e.g. 3+ nodes across cloud Coordinator)
    const int lan_timeout_ms = cfg_.vsi_p2p.signaling_ws_url.empty() ? 5000 : 2500;
    std::vector<std::string> wan_peers;
    for (const std::string & peer_id : peers_needed) {
        bool initiate = (self_node_id_ < peer_id);
        bool lan_ok = false;
        for (int attempt = 0; attempt < 3 && !lan_ok; ++attempt) {
            lan_ok = try_establish_lan_direct(peer_id, initiate, lan_timeout_ms);
        }
        if (!lan_ok) {
            wan_peers.push_back(peer_id);
        }
    }

    bool all_ok = true;
    if (!wan_peers.empty()) {
        if (cfg_.vsi_p2p.signaling_ws_url.empty()) {
            std::fprintf(stderr,
                         "[-] VsiP2pCommunicator: direct LAN UDP timed out for '%s' and signaling_ws_url is empty\n",
                         wan_peers.front().c_str());
            pending_lan_syns_.clear();
            pending_lan_acks_.clear();
            return false;
        }
        // 2. Fallback to VSI_P2P cloud signaling + UDP hole punching for WAN peers
        if (!ensure_signaling_connected()) {
            pending_lan_syns_.clear();
            pending_lan_acks_.clear();
            return false;
        }
        for (const std::string & peer_id : wan_peers) {
            bool initiate = (self_node_id_ < peer_id);
            bool ok = false;
            for (int attempt = 0; attempt < 15 && !ok; ++attempt) {
                if (!ensure_signaling_connected()) {
                    break;
                }
                ok = establish_with_peer(peer_id, initiate);
                if (!ok && attempt + 1 < 15) {
                    std::fprintf(stderr, "[!] Retrying VSI_P2P WAN link setup with '%s'...\n", peer_id.c_str());
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));
                }
            }
            if (!ok) {
                all_ok = false;
                break;
            }
        }
        sig_ws_.close();
    }

    pending_invites_.clear();
    pending_lan_syns_.clear();
    pending_lan_acks_.clear();
    if (all_ok) {
        start_keepalive_thread();
    }
    return all_ok;
}

bool VsiP2pCommunicator::send_packet(const std::string & peer_node_id, const WireActivationMsg & msg) {
    P2PEstablishedLink link {};
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = links_.find(peer_node_id);
        if (it == links_.end() || it->second.udp_sockfd < 0) {
            std::fprintf(stderr, "[-] VsiP2pCommunicator: no established link to '%s'\n", peer_node_id.c_str());
            return false;
        }
        link = it->second;
    }

    const size_t max_bytes = static_cast<size_t>(cfg_.max_message_mb) * 1024ULL * 1024ULL;
    std::vector<uint8_t> framed;
    if (!serialize_wire_msg(msg, max_bytes, framed)) {
        std::fprintf(stderr, "[-] VsiP2pCommunicator: failed to serialize WireActivationMsg\n");
        return false;
    }

    if (vsi_transfer_send_buf(&link, framed.data(), framed.size(), &cc_cfg_, nullptr) != 0) {
        return false;
    }
    tx_bytes_.fetch_add(framed.size(), std::memory_order_relaxed);
    tx_packets_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool VsiP2pCommunicator::recv_packet(const std::string & expected_peer_id,
                                     WireActivationMsg & out_msg,
                                     int                 timeout_ms) {
    P2PEstablishedLink link {};
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = links_.find(expected_peer_id);
        if (it == links_.end() || it->second.udp_sockfd < 0) {
            return false;
        }
        link = it->second;
    }

    const size_t max_bytes = static_cast<size_t>(cfg_.max_message_mb) * 1024ULL * 1024ULL + (8ULL * 1024ULL * 1024ULL);
    const int eff_timeout  = (timeout_ms >= 0) ? timeout_ms : cfg_.io_timeout_ms;

    uint8_t * raw_buf = nullptr;
    size_t    raw_len = 0;
    int rc = vsi_transfer_recv_buf(&link, &raw_buf, &raw_len, max_bytes, eff_timeout, &cc_cfg_, nullptr);
    if (rc != 0) {
        return false; // 1 = clean poll timeout, -1 = error
    }

    bool ok = deserialize_wire_msg(raw_buf, raw_len, max_bytes, out_msg);
    std::free(raw_buf);
    if (ok) {
        rx_bytes_.fetch_add(raw_len, std::memory_order_relaxed);
        rx_packets_.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

CommTrafficStats VsiP2pCommunicator::get_traffic_stats() const {
    CommTrafficStats st;
    st.tx_bytes   = tx_bytes_.load(std::memory_order_relaxed);
    st.rx_bytes   = rx_bytes_.load(std::memory_order_relaxed);
    st.tx_packets = tx_packets_.load(std::memory_order_relaxed);
    st.rx_packets = rx_packets_.load(std::memory_order_relaxed);
    return st;
}

void VsiP2pCommunicator::reset_traffic_stats() {
    tx_bytes_.store(0, std::memory_order_relaxed);
    rx_bytes_.store(0, std::memory_order_relaxed);
    tx_packets_.store(0, std::memory_order_relaxed);
    rx_packets_.store(0, std::memory_order_relaxed);
}

void VsiP2pCommunicator::start_keepalive_thread() {
    stop_keepalive_thread();
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (links_.empty()) return;
    }
    ka_stop_ = false;
    ka_thread_ = std::thread(&VsiP2pCommunicator::keepalive_loop, this);
}

void VsiP2pCommunicator::stop_keepalive_thread() {
    {
        std::lock_guard<std::mutex> lk(ka_mu_);
        ka_stop_ = true;
    }
    ka_cv_.notify_all();
    if (ka_thread_.joinable()) {
        ka_thread_.join();
    }
}

void VsiP2pCommunicator::keepalive_loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lk(ka_mu_);
            if (ka_cv_.wait_for(lk, std::chrono::seconds(10), [&]() { return ka_stop_.load(); })) {
                break;
            }
        }
        std::vector<P2PEstablishedLink> snapshot;
        {
            std::lock_guard<std::mutex> lk(mu_);
            snapshot.reserve(links_.size());
            for (const auto & kv : links_) {
                if (kv.second.udp_sockfd >= 0) {
                    snapshot.push_back(kv.second);
                }
            }
        }
        for (const auto & link : snapshot) {
            uint8_t ping[P2P_KEEPALIVE_SIZE] = {};
            ping[0] = static_cast<uint8_t>(P2P_PKT_KEEPALIVE_PING);
            for (int i = 0; i < 8; ++i) {
                ping[1 + i] = static_cast<uint8_t>((link.conn_id >> ((7 - i) * 8)) & 0xFFU);
            }
            ::sendto(link.udp_sockfd, ping, sizeof(ping), MSG_DONTWAIT,
                     reinterpret_cast<const struct sockaddr *>(&link.peer_addr),
                     link.peer_addr_len);
        }
    }
}

void VsiP2pCommunicator::reset_links() {
    stop_keepalive_thread();
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & kv : links_) {
        if (kv.second.udp_sockfd >= 0) {
            ::close(kv.second.udp_sockfd);
            kv.second.udp_sockfd = -1;
        }
    }
    links_.clear();
    pending_invites_.clear();
}

void VsiP2pCommunicator::close_all() {
    reset_links();
    if (lan_fd_ >= 0) {
        ::close(lan_fd_);
        lan_fd_ = -1;
    }
    lan_port_ = 0;
    sig_ws_.close();
}

} // namespace distributed
} // namespace opengp
