#include "distributed/activation_codec.h"
#include "distributed/passive_checkpoint.h"
#include "distributed/tcp_connection.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <sys/socket.h>
#include <sys/uio.h>
#include <thread>

using namespace opengp::distributed;

#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << "Failed at line " << __LINE__ << ": " #condition "\n"; std::abort(); \
} } while (false)

using Bytes = std::vector<uint8_t>;
constexpr size_t limit = 4 * 1024 * 1024;

static WireActivationMsg input(WireDtype dtype) {
    WireActivationMsg m;
    m.session_id = 123456789;
    m.next_layer = 7;
    m.n_tokens = 128;
    m.d_model = 1024;
    m.dtype = dtype;
    m.pos_ids.resize(m.n_tokens);
    std::iota(m.pos_ids.begin(), m.pos_ids.end(), 100);
    const size_t width = dtype == WireDtype::FP16 ? 2 : 4;
    m.payload.resize(m.n_tokens * m.d_model * width);
    // All 65,536 binary16 patterns, including NaN payloads, signed zero and infinities.
    // For binary32 use random words followed by a compressible region.
    std::mt19937 rng(42);
    for (uint32_t i = 0; i < 65536; ++i) {
        const uint32_t word = width == 2 ? i : rng();
        std::memcpy(m.payload.data() + width*i, &word, width);
    }
    return m;
}

static Bytes encode(const WireActivationMsg & m, bool allowed) {
    OutgoingFrame frame;
    CHECK(frame.prepare(m, limit, allowed));
    Bytes b;
    frame.flatten(m, b);
    CHECK(b.size() == 40 + 4*m.pos_ids.size() + frame.payload(m).size());
    return b;
}

static void check_raw(const WireActivationMsg & m) {
    Bytes v1;
    CHECK(serialize_wire_msg(m, limit, v1));
    CHECK(v1[4] == 1 && v1.size() == 40 + 4*m.pos_ids.size() + m.payload.size());
    CHECK(encode(m, true) == v1);
}

static void check_stream(const WireActivationMsg & m) {
    int pair[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    TcpPeerConnection tx(pair[0], false), rx(pair[1], false);
    const auto ack = encode_ack(m.session_id, 0, m.next_layer, 0);
    std::thread writer([&]() {
        for (const auto * msg : {&m, &ack}) {
            OutgoingFrame frame;
            CHECK(frame.prepare(*msg, limit, true));
            const auto & body = frame.payload(*msg);
            iovec parts[] = {{frame.header.data(), frame.header.size()},
                             {const_cast<int32_t *>(msg->pos_ids.data()), 4*msg->pos_ids.size()},
                             {const_cast<uint8_t *>(body.data()), body.size()}};
            CHECK(tx.send_iov(parts, 3));
        }
    });
    for (const auto * expected : {&m, &ack}) {
        IncomingFrame frame;
        WireActivationMsg got;
        uint8_t header[40];
        auto lock = rx.lock_recv();
        CHECK(rx.read_exact_locked(header, sizeof(header), 5000) == 1);
        CHECK(frame.parse(header, limit, true, got));
        got.pos_ids.resize(frame.positions);
        got.payload.resize(frame.payload_bytes);
        if (frame.positions)
            CHECK(rx.read_exact_locked(reinterpret_cast<uint8_t *>(got.pos_ids.data()), 4*frame.positions, 5000) == 1);
        CHECK(rx.read_exact_locked(got.payload.data(), frame.payload_bytes, 5000) == 1);
        lock.unlock();
        CHECK(frame.restore(got));
        CHECK(encode(got, false) == encode(*expected, false));
    }
    writer.join();
}

static void check_codec(WireDtype dtype) {
    auto m = input(dtype);
    const auto original = encode(m, false);
    const auto wire = encode(m, true);
    WireActivationMsg got;
    CHECK(deserialize_wire_msg(wire.data(), wire.size(), limit, got, true));
    CHECK(encode(got, false) == original);
    CHECK(encode(m, false) == original);
    check_stream(m);

    Bytes blob;
    std::vector<WireActivationMsg> restored;
    CHECK(pack_activation_batch({m}, limit, blob));
    CHECK(blob.size() == original.size()+8 && blob[12] == 1);
    CHECK(unpack_activation_batch(blob, limit, restored));
    CHECK(restored.size() == 1 && encode(restored.front(), false) == original);

    if (activation_codec_available()) {
        CHECK(wire[4] == 2 && wire.size() < original.size());
        CHECK(!deserialize_wire_msg(wire.data(), wire.size(), limit, got));
        CHECK(!deserialize_wire_msg(wire.data(), wire.size(), m.payload.size()-1, got, true));
        CHECK(!deserialize_wire_msg(wire.data(), wire.size()-1, limit, got, true));
        const size_t body = 40 + 4*m.pos_ids.size();
        for (size_t i : std::vector<size_t>{4, 5, 6, 7, 16, 20, 24, 32, 36, body, body+m.payload.size()/2, wire.size()-1}) {
            auto damaged = wire;
            damaged[i] ^= 1;
            CHECK(!deserialize_wire_msg(damaged.data(), damaged.size(), limit, got, true));
        }
        auto trailing = wire;
        trailing.insert(trailing.end()-4, 0);
        uint32_t size = static_cast<uint32_t>(trailing.size()-body);
        std::memcpy(trailing.data()+36, &size, 4);
        CHECK(!deserialize_wire_msg(trailing.data(), trailing.size(), limit, got, true));
    } else {
        CHECK(wire == original);
    }

    m.step_id = 1;
    check_raw(m);
    m.step_id = 0;
    m.msg_type = WireMsgType::ACT_TAIL_REPLAY;
    check_raw(m);
    m.msg_type = WireMsgType::ACT_INTERMEDIATE;
    std::mt19937 rng(99);
    for (auto & b : m.payload) b = static_cast<uint8_t>(rng());
    check_raw(m);
    m.n_tokens = 1;
    m.pos_ids.resize(1);
    m.payload.assign(m.d_model * (dtype == WireDtype::FP16 ? 2 : 4), 0);
    check_raw(m);
    m.n_tokens = 2;
    m.d_model = 8;
    m.pos_ids.resize(2);
    m.payload.resize(16 * (dtype == WireDtype::FP16 ? 2 : 4));
    check_raw(m);
}

int main() {
    check_codec(WireDtype::FP16);
    check_codec(WireDtype::FP32);
    check_raw(encode_ack(1, 0, 4, 0));
    check_raw(encode_sampled_token(10, 1, 0, 4));
    check_raw(encode_final_hidden(std::vector<float>(2048, 1), 1, 0, 4, WireDtype::FP32));
    std::cout << "Activation transport passed, compression available: " << activation_codec_available() << "\n";
}
