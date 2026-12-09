// runtime/net_load/batch.cpp - see batch.hpp.
#include "runtime/net_load/batch.hpp"

namespace hyper::net_load {

Batch::Batch() = default;

Batch::Batch(unsigned long long budget_bytes, unsigned long long floor_bytes) {
    set_budget(budget_bytes, floor_bytes);
}

bool Batch::set_batches(int prompt, int decode) {
    if (prompt <= 0 || decode <= 0) {
        reason_ = "batch: row count must be positive";
        return false;
    }
    if (decode > prompt) {
        reason_ = "batch: decode rows above prompt rows";
        return false;
    }
    prompt_batch_ = prompt;
    decode_batch_ = decode;
    return true;
}

unsigned long long Batch::prompt_scratch_bytes(int rows) {
    if (rows <= 0) return 0;
    return static_cast<unsigned long long>(rows) * kPromptRowBytes;
}

unsigned long long Batch::decode_scratch_bytes(int rows) {
    if (rows <= 0) return 0;
    return static_cast<unsigned long long>(rows) * kDecodeRowBytes;
}

unsigned long long Batch::scratch_bytes() const {
    const unsigned long long prompt = prompt_scratch_bytes(prompt_batch_);
    const unsigned long long decode = decode_scratch_bytes(decode_batch_);
    return prompt > decode ? prompt : decode;
}

void Batch::set_budget(unsigned long long budget_bytes, unsigned long long floor_bytes) {
    budget_ = budget_bytes;
    floor_ = floor_bytes;
    // A budget that no longer covers what is out hands the excess back rather
    // than leaving the caller over its own ceiling.
    if (loaned_ > free_bytes()) loaned_ = free_bytes();
}

unsigned long long Batch::free_bytes() const {
    if (budget_ <= floor_) return 0;
    return budget_ - floor_;
}

bool Batch::loan(unsigned long long bytes) {
    const unsigned long long room = free_bytes();
    const unsigned long long out = loaned_ > room ? room : loaned_;
    if (bytes > room - out) {
        reason_ = "loan would starve the " + std::to_string(floor_ / (1024ull * 1024ull)) +
                  " MiB floor";
        return false;
    }
    loaned_ += bytes;
    reason_ = "ok";
    return true;
}

unsigned long long Batch::give_back(unsigned long long bytes) {
    if (bytes >= loaned_) {
        const unsigned long long returned = loaned_;
        loaned_ = 0;
        return returned;
    }
    loaned_ -= bytes;
    return bytes;
}

}  // namespace hyper::net_load
