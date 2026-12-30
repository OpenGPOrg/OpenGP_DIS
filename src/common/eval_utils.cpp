#include "common/eval_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sys/stat.h>
#include <sys/types.h>
#include <cerrno>

namespace opengp {
namespace eval {

namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

uint32_t compute_crc32(const uint8_t * data, size_t len) {
    static uint32_t table[256];
    static bool     inited = false;
    if (!inited) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            table[i] = c;
        }
        inited = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8u);
    }
    return crc ^ 0xFFFFFFFFu;
}

void write_u16_le(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void write_u32_le(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void write_u64_le(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

std::vector<uint32_t> utf8_to_utf32(const std::string & s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        uint32_t cp = 0;
        if (c < 0x80u) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) |
                 ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) {
            cp = ((c & 0x07u) << 18) |
                 ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
            i += 4;
        } else {
            cp = 0xFFFDu;
            i += 1;
        }
        out.push_back(cp);
    }
    return out;
}

} // namespace

Sha256::Sha256() {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
}

void Sha256::transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               (static_cast<uint32_t>(block[4 * i + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch    = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void Sha256::update(const uint8_t * data, size_t len) {
    total_bits_ += static_cast<uint64_t>(len) * 8ULL;
    size_t off = 0;
    if (buf_len_ > 0) {
        size_t take = std::min(64 - buf_len_, len);
        std::memcpy(buf_ + buf_len_, data, take);
        buf_len_ += take;
        off += take;
        if (buf_len_ == 64) {
            transform(buf_);
            buf_len_ = 0;
        }
    }
    while (off + 64 <= len) {
        transform(data + off);
        off += 64;
    }
    if (off < len) {
        buf_len_ = len - off;
        std::memcpy(buf_, data + off, buf_len_);
    }
}

void Sha256::update_u32_le(uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8u) & 0xFFu),
        static_cast<uint8_t>((v >> 16u) & 0xFFu),
        static_cast<uint8_t>((v >> 24u) & 0xFFu)
    };
    update(b, 4);
}

std::string Sha256::final_hex() {
    uint64_t bits = total_bits_;
    uint8_t pad = 0x80u;
    update(&pad, 1);
    uint8_t zero = 0x00u;
    while (buf_len_ != 56) {
        update(&zero, 1);
    }
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
        len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
    }
    update(len_be, 8);

    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(hex[(state_[i] >> shift) & 0xFu]);
        }
    }
    return out;
}

std::string sha256_bytes(const uint8_t * data, size_t len) {
    Sha256 h;
    if (data && len > 0) h.update(data, len);
    return h.final_hex();
}

std::string sha256_string(const std::string & s) {
    return sha256_bytes(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}

std::string sha256_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    Sha256 h;
    std::vector<uint8_t> buf(1024 * 1024);
    while (f) {
        f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize n = f.gcount();
        if (n > 0) h.update(buf.data(), static_cast<size_t>(n));
    }
    return h.final_hex();
}

std::string compute_vocab_sha256(const std::vector<std::string> & id_to_piece,
                                 int32_t                          bos_id,
                                 int32_t                          eos_id) {
    Sha256 h;
    const char tag[] = "opengp-vocab-v1";
    h.update(tag, sizeof(tag)); // includes trailing '\0'
    h.update_u32_le(static_cast<uint32_t>(id_to_piece.size()));
    h.update_i32_le(bos_id);
    h.update_i32_le(eos_id);
    for (const std::string & piece : id_to_piece) {
        h.update_u32_le(static_cast<uint32_t>(piece.size()));
        if (!piece.empty()) {
            h.update(piece.data(), piece.size());
        }
    }
    return h.final_hex();
}

bool NpzWriter::add_raw(const std::string &         name,
                        const std::string &         descr,
                        const std::vector<size_t> & shape,
                        const void *                data,
                        size_t                      nbytes) {
    std::string shape_str = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) {
            shape_str += ",";
        }
    }
    shape_str += ")";

    std::string dict = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape_str + ", }";
    // NPY v1.0 header: 6-byte magic + 2-byte version + 2-byte header_len (total header multiple of 64)
    size_t preamble = 10;
    size_t pad = 64 - ((preamble + dict.size() + 1) % 64);
    if (pad == 64) pad = 0;
    dict.append(pad, ' ');
    dict.push_back('\n');

    Entry entry;
    entry.filename = name + ".npy";
    entry.bytes.reserve(preamble + dict.size() + nbytes);

    static const uint8_t kMagic[6] = { 0x93, 'N', 'U', 'M', 'P', 'Y' };
    entry.bytes.insert(entry.bytes.end(), kMagic, kMagic + 6);
    entry.bytes.push_back(1); // major
    entry.bytes.push_back(0); // minor
    write_u16_le(entry.bytes, static_cast<uint16_t>(dict.size()));
    entry.bytes.insert(entry.bytes.end(), dict.begin(), dict.end());
    if (nbytes > 0 && data) {
        const auto * p = static_cast<const uint8_t *>(data);
        entry.bytes.insert(entry.bytes.end(), p, p + nbytes);
    }
    entry.crc = compute_crc32(entry.bytes.data(), entry.bytes.size());

    // Replace existing entry with same filename if present
    for (auto & existing : entries_) {
        if (existing.filename == entry.filename) {
            existing = std::move(entry);
            return true;
        }
    }
    entries_.push_back(std::move(entry));
    return true;
}

bool NpzWriter::add_f32(const std::string & name, const float * data, const std::vector<size_t> & shape) {
    size_t count = 1;
    for (size_t d : shape) count *= d;
    return add_raw(name, "<f4", shape, data, count * sizeof(float));
}

bool NpzWriter::add_f64(const std::string & name, const double * data, const std::vector<size_t> & shape) {
    size_t count = 1;
    for (size_t d : shape) count *= d;
    return add_raw(name, "<f8", shape, data, count * sizeof(double));
}

bool NpzWriter::add_i32(const std::string & name, const int32_t * data, const std::vector<size_t> & shape) {
    size_t count = 1;
    for (size_t d : shape) count *= d;
    return add_raw(name, "<i4", shape, data, count * sizeof(int32_t));
}

bool NpzWriter::add_i64(const std::string & name, const int64_t * data, const std::vector<size_t> & shape) {
    size_t count = 1;
    for (size_t d : shape) count *= d;
    return add_raw(name, "<i8", shape, data, count * sizeof(int64_t));
}

bool NpzWriter::add_utf32_scalar(const std::string & name, const std::string & s) {
    std::vector<uint32_t> cps = utf8_to_utf32(s);
    if (cps.empty()) cps.push_back(0);
    std::string descr = "<U" + std::to_string(cps.size());
    return add_raw(name, descr, {}, cps.data(), cps.size() * sizeof(uint32_t));
}

bool NpzWriter::save(const std::string & path) const {
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) {
        ensure_directory(path.substr(0, slash));
    }

    const std::string tmp_path = path + ".tmp";
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) return false;

    std::vector<uint64_t> offsets;
    offsets.reserve(entries_.size());
    uint64_t offset = 0;

    // Write local file headers + data (ZIP_STORED, ZIP64 when needed)
    for (const auto & e : entries_) {
        offsets.push_back(offset);
        const uint64_t sz = e.bytes.size();
        const bool need_zip64 = (sz >= 0xFFFFFFFFULL);
        std::vector<uint8_t> lh;
        write_u32_le(lh, 0x04034b50u);              // local file header signature
        write_u16_le(lh, need_zip64 ? 45 : 20);     // version needed
        write_u16_le(lh, 0);                        // flags
        write_u16_le(lh, 0);                        // method = STORED
        write_u16_le(lh, 0);                        // mod time
        write_u16_le(lh, 0);                        // mod date
        write_u32_le(lh, e.crc);
        write_u32_le(lh, need_zip64 ? 0xFFFFFFFFu : static_cast<uint32_t>(sz));
        write_u32_le(lh, need_zip64 ? 0xFFFFFFFFu : static_cast<uint32_t>(sz));
        write_u16_le(lh, static_cast<uint16_t>(e.filename.size()));
        write_u16_le(lh, need_zip64 ? 20 : 0);      // extra len
        lh.insert(lh.end(), e.filename.begin(), e.filename.end());
        if (need_zip64) {
            write_u16_le(lh, 0x0001u); // ZIP64 extended info tag
            write_u16_le(lh, 16);
            write_u64_le(lh, sz);
            write_u64_le(lh, sz);
        }
        out.write(reinterpret_cast<const char *>(lh.data()), static_cast<std::streamsize>(lh.size()));
        if (!e.bytes.empty()) {
            out.write(reinterpret_cast<const char *>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
        offset += lh.size() + sz;
    }

    const uint64_t cd_offset = offset;
    std::vector<uint8_t> cd;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto & e = entries_[i];
        const uint64_t sz = e.bytes.size();
        const uint64_t off = offsets[i];
        const bool need_zip64 = (sz >= 0xFFFFFFFFULL || off >= 0xFFFFFFFFULL);
        std::vector<uint8_t> extra;
        if (need_zip64) {
            write_u16_le(extra, 0x0001u);
            write_u16_le(extra, 24);
            write_u64_le(extra, sz);
            write_u64_le(extra, sz);
            write_u64_le(extra, off);
        }
        write_u32_le(cd, 0x02014b50u);              // central directory signature
        write_u16_le(cd, need_zip64 ? 45 : 20);     // version made by
        write_u16_le(cd, need_zip64 ? 45 : 20);     // version needed
        write_u16_le(cd, 0);                        // flags
        write_u16_le(cd, 0);                        // method = STORED
        write_u16_le(cd, 0);                        // time
        write_u16_le(cd, 0);                        // date
        write_u32_le(cd, e.crc);
        write_u32_le(cd, need_zip64 ? 0xFFFFFFFFu : static_cast<uint32_t>(sz));
        write_u32_le(cd, need_zip64 ? 0xFFFFFFFFu : static_cast<uint32_t>(sz));
        write_u16_le(cd, static_cast<uint16_t>(e.filename.size()));
        write_u16_le(cd, static_cast<uint16_t>(extra.size()));
        write_u16_le(cd, 0);                        // comment len
        write_u16_le(cd, 0);                        // disk start
        write_u16_le(cd, 0);                        // internal attrs
        write_u32_le(cd, 0);                        // external attrs
        write_u32_le(cd, need_zip64 ? 0xFFFFFFFFu : static_cast<uint32_t>(off));
        cd.insert(cd.end(), e.filename.begin(), e.filename.end());
        cd.insert(cd.end(), extra.begin(), extra.end());
    }
    out.write(reinterpret_cast<const char *>(cd.data()), static_cast<std::streamsize>(cd.size()));

    const uint64_t cd_size = cd.size();
    const bool eocd_zip64 = (cd_offset >= 0xFFFFFFFFULL || cd_size >= 0xFFFFFFFFULL || entries_.size() >= 0xFFFFu);
    if (eocd_zip64) {
        const uint64_t z64_eocd_off = cd_offset + cd_size;
        std::vector<uint8_t> z64;
        write_u32_le(z64, 0x06064b50u);
        write_u64_le(z64, 44);
        write_u16_le(z64, 45);
        write_u16_le(z64, 45);
        write_u32_le(z64, 0);
        write_u32_le(z64, 0);
        write_u64_le(z64, entries_.size());
        write_u64_le(z64, entries_.size());
        write_u64_le(z64, cd_size);
        write_u64_le(z64, cd_offset);
        // ZIP64 EOCD locator
        write_u32_le(z64, 0x07064b50u);
        write_u32_le(z64, 0);
        write_u64_le(z64, z64_eocd_off);
        write_u32_le(z64, 1);
        out.write(reinterpret_cast<const char *>(z64.data()), static_cast<std::streamsize>(z64.size()));
    }

    std::vector<uint8_t> eocd;
    write_u32_le(eocd, 0x06054b50u);
    write_u16_le(eocd, 0);
    write_u16_le(eocd, 0);
    write_u16_le(eocd, eocd_zip64 ? 0xFFFFu : static_cast<uint16_t>(entries_.size()));
    write_u16_le(eocd, eocd_zip64 ? 0xFFFFu : static_cast<uint16_t>(entries_.size()));
    write_u32_le(eocd, eocd_zip64 ? 0xFFFFFFFFu : static_cast<uint32_t>(cd_size));
    write_u32_le(eocd, eocd_zip64 ? 0xFFFFFFFFu : static_cast<uint32_t>(cd_offset));
    write_u16_le(eocd, 0);
    out.write(reinterpret_cast<const char *>(eocd.data()), static_cast<std::streamsize>(eocd.size()));
    out.flush();
    if (!out.good()) {
        out.close();
        std::remove(tmp_path.c_str());
        return false;
    }
    out.close();
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

double compute_target_logprob_f64(const float * logits, size_t vocab_size, int32_t target_id) {
    if (!logits || vocab_size == 0 || target_id < 0 || static_cast<size_t>(target_id) >= vocab_size) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double max_val = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < vocab_size; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (!std::isfinite(v)) return std::numeric_limits<double>::quiet_NaN();
        if (v > max_val) max_val = v;
    }
    double sum_exp = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i]) - max_val);
    }
    const double log_z = max_val + std::log(sum_exp);
    const double lp    = static_cast<double>(logits[target_id]) - log_z;
    return (lp > 0.0 && lp < 1e-12) ? 0.0 : lp;
}

bool ensure_directory(const std::string & dir_path) {
    if (dir_path.empty()) return true;
    std::string cur;
    size_t pos = 0;
    if (dir_path[0] == '/') {
        cur = "/";
        pos = 1;
    }
    while (pos <= dir_path.size()) {
        size_t next = dir_path.find('/', pos);
        std::string part = (next == std::string::npos) ? dir_path.substr(pos) : dir_path.substr(pos, next - pos);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        if (next == std::string::npos) break;
        pos = next + 1;
    }
    return true;
}

} // namespace eval
} // namespace opengp
