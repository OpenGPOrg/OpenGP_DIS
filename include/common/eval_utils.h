#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace opengp {
namespace eval {

// -----------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4) — no external OpenSSL dependency
// -----------------------------------------------------------------------------
class Sha256 {
public:
    Sha256();
    void update(const uint8_t * data, size_t len);
    void update(const char * data, size_t len) {
        update(reinterpret_cast<const uint8_t *>(data), len);
    }
    void update_u32_le(uint32_t v);
    void update_i32_le(int32_t v) { update_u32_le(static_cast<uint32_t>(v)); }
    std::string final_hex();

private:
    void transform(const uint8_t block[64]);
    uint32_t state_[8];
    uint64_t total_bits_ = 0;
    uint8_t  buf_[64];
    size_t   buf_len_ = 0;
};

std::string sha256_bytes(const uint8_t * data, size_t len);
std::string sha256_string(const std::string & s);
std::string sha256_file(const std::string & path);

// Canonical cross-engine vocabulary fingerprint (matches llama_eval_exporter exactly).
// Hashes ONLY the ordered token table so engine-defaulted bos_id/eos_id (e.g. llama.cpp
// defaulting missing bos_token_id to 11 on BPE models) cannot cause false mismatches:
//   SHA256("opengp-vocab-v2\0" || u32le(n_vocab) ||
//          for id in 0..n_vocab-1: u32le(len(piece[id])) || bytes(piece[id]))
std::string compute_vocab_sha256(const std::vector<std::string> & id_to_piece,
                                 int32_t                          bos_id = -1,
                                 int32_t                          eos_id = -1);

// -----------------------------------------------------------------------------
// Minimal zero-dependency NumPy .npz (ZIP_STORED + NPY v1.0) writer
// Compatible with numpy.load(..., allow_pickle=False).
// -----------------------------------------------------------------------------
class NpzWriter {
public:
    bool add_f32(const std::string & name, const float * data, const std::vector<size_t> & shape);
    bool add_f64(const std::string & name, const double * data, const std::vector<size_t> & shape);
    bool add_i32(const std::string & name, const int32_t * data, const std::vector<size_t> & shape);
    bool add_i64(const std::string & name, const int64_t * data, const std::vector<size_t> & shape);
    bool add_utf32_scalar(const std::string & name, const std::string & ascii_or_utf8);

    // Atomically write to path (writes path + ".tmp" then renames)
    bool save(const std::string & path) const;

private:
    struct Entry {
        std::string          filename; // "<name>.npy"
        std::vector<uint8_t> bytes;
        uint32_t             crc = 0;
    };
    bool add_raw(const std::string &         name,
                 const std::string &         descr,
                 const std::vector<size_t> & shape,
                 const void *                data,
                 size_t                      nbytes);
    std::vector<Entry> entries_;
};

// Numerically stable FP64 log_softmax target log-probability for a single logits row
double compute_target_logprob_f64(const float * logits, size_t vocab_size, int32_t target_id);

// Ensure directory tree exists (mkdir -p semantics)
bool ensure_directory(const std::string & dir_path);

} // namespace eval
} // namespace opengp
