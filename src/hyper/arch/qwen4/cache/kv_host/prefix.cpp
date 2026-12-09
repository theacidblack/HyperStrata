// src/hyper/arch/qwen4/cache/kv_host/prefix.cpp - the host KV tier's prefix index.
//
// Pure logic: a hash-to-bucket map, exact token comparison behind every hit, and the longest
// prefix of a token list.  Nothing here copies a KV byte or talks to a device; a later stage
// reads the BlockRange this returns and copies host blocks from it.
#include "prefix.hpp"

#include <cstddef>
#include <utility>

namespace hyper {
namespace kv_host {

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

// FNV-1a over the four little-endian bytes of one 32-bit value.  A token id is mixed whole so
// a change anywhere in the id changes the hash.
inline uint64_t mix_u32(uint64_t h, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        h ^= static_cast<uint64_t>((v >> (8 * i)) & 0xFFu);
        h *= kFnvPrime;
    }
    return h;
}

}  // namespace

uint64_t prefix_hash(int32_t first_token, int32_t last_token, const int32_t* ids, int n) {
    uint64_t h = kFnvOffset;
    h = mix_u32(h, static_cast<uint32_t>(first_token));
    for (int i = 0; i < n; ++i) {
        h = mix_u32(h, static_cast<uint32_t>(ids ? ids[i] : 0));
    }
    h = mix_u32(h, static_cast<uint32_t>(last_token));
    return h;
}

PrefixKey key_for(int32_t first_token, int32_t last_token, const std::vector<int32_t>& ids) {
    PrefixKey key;
    key.hash = prefix_hash(first_token, last_token, ids.data(), static_cast<int>(ids.size()));
    key.tokens = ids;
    return key;
}

bool PrefixIndex::insert(const PrefixKey& key, BlockRange range, std::string& err) {
    if (key.tokens.empty()) {
        err = "prefix_key_empty: a prefix key needs at least one token id";
        return false;
    }

    auto found = map_.find(key.hash);
    if (found != map_.end()) {
        auto& bucket = found->second;
        for (Entry& e : bucket) {
            if (e.tokens == key.tokens) {  // the same prefix re-bound: replace the range, keep one entry
                e.range = range;
                err.clear();
                return true;
            }
        }

        // The hash is already spoken for by a different id list.  Storing this one would make
        // the hash ambiguous, so it is refused.  Collisions are real and this is where they are
        // caught.
        ++collisions_;
        err = "prefix_collision: hash is bound to different token ids";
        return false;
    }

    std::vector<Entry> bucket;
    bucket.push_back(Entry{key.tokens, range});
    map_.emplace(key.hash, std::move(bucket));
    ++size_;
    err.clear();
    return true;
}

bool PrefixIndex::lookup(const std::vector<int32_t>& ids, BlockRange& out) {
    if (ids.empty()) {
        ++misses_;
        return false;
    }

    const int n = static_cast<int>(ids.size());

    // The hash state after the opener and each prefix of ids.  state[k] covers ids[0..k), so
    // the key of the length-k prefix is one more mix of ids[k-1] (the closer).  Building the
    // states once keeps the scan below linear in the number of tokens, not quadratic.
    std::vector<uint64_t> state(static_cast<std::size_t>(n) + 1);
    state[0] = mix_u32(kFnvOffset, static_cast<uint32_t>(ids[0]));
    for (int k = 1; k <= n; ++k) {
        state[k] = mix_u32(state[k - 1], static_cast<uint32_t>(ids[k - 1]));
    }

    // Longest first: the first exact match is the answer.
    for (int k = n; k >= 1; --k) {
        const uint64_t hash = mix_u32(state[k], static_cast<uint32_t>(ids[k - 1]));
        const auto it = map_.find(hash);
        if (it == map_.end()) continue;

        for (const Entry& e : it->second) {
            if (static_cast<int>(e.tokens.size()) != k) {
                // A hash hit whose ids are a different length cannot be this prefix.
                ++collisions_;
                continue;
            }
            bool same = true;
            for (int i = 0; i < k; ++i) {
                if (e.tokens[static_cast<std::size_t>(i)] != ids[static_cast<std::size_t>(i)]) {
                    same = false;
                    break;
                }
            }
            if (!same) {
                // Same hash, different ids: a collision, never a reuse.
                ++collisions_;
                continue;
            }
            out = e.range;
            ++hits_;
            return true;
        }
    }

    ++misses_;
    return false;
}

bool PrefixIndex::erase(const PrefixKey& key) {
    const auto it = map_.find(key.hash);
    if (it == map_.end()) return false;
    auto& bucket = it->second;
    for (auto e = bucket.begin(); e != bucket.end(); ++e) {
        if (e->tokens == key.tokens) {
            bucket.erase(e);
            if (bucket.empty()) map_.erase(it);
            if (size_ > 0) --size_;
            return true;
        }
    }
    return false;
}

int PrefixIndex::size() const { return size_; }
int PrefixIndex::collisions() const { return collisions_; }
int PrefixIndex::hits() const { return hits_; }
int PrefixIndex::misses() const { return misses_; }

void PrefixIndex::clear() {
    map_.clear();
    size_ = 0;
    collisions_ = 0;
    hits_ = 0;
    misses_ = 0;
}

}  // namespace kv_host
}  // namespace hyper
