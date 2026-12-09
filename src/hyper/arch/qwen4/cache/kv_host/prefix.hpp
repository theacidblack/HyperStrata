// src/hyper/arch/qwen4/cache/kv_host/prefix.hpp - the host KV tier's prefix index.
//
// A conversation that starts with the same tokens as one already in the cache can reuse the
// host KV blocks that conversation wrote.  Reuse is only safe when the token ids are the same
// ids, not merely a hash that looks the same: a 64-bit hash can collide, and a wrong reuse
// gives fluent wrong text.  So every hit is a hash hit AND an exact token comparison.
//
// PrefixKey carries both: the hash and the token ids it was computed over.  key_for() builds
// one from a conversation's opener, closing token and token list.  PrefixIndex maps a key to
// the host block range (first_block, count) and answers the longest stored prefix of a token
// list, because the longest matching prefix reuses the most KV.
//
// Rules the type keeps:
//   - the same tokens with the same first and last token give the same key;
//   - one changed token gives a different key;
//   - a hash bound to different tokens is a collision: refused at insert and never returned at
//     lookup, named "prefix_collision", and counted;
//   - lookup returns the longest match, and only a match whose ids compare equal.
//
// Pure host bookkeeping: no I/O, no device, no model.  A wrong key is a refusal, never a guess.
#ifndef KV_HOST_PREFIX_HPP
#define KV_HOST_PREFIX_HPP

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace hyper {
namespace kv_host {

// One conversation prefix: the hash of the opener, the token ids and the closer, plus the ids
// themselves so a hash hit can be verified.
struct PrefixKey {
    uint64_t hash = 0;
    std::vector<int32_t> tokens;
};

// A 64-bit FNV-1a hash over: the conversation opener, every token id, then the closing token.
// The opener and closer are mixed as well as the ids so two lists that end in the same token
// still separate, and so a prefix shown to the index carries its own identity.
uint64_t prefix_hash(int32_t first_token, int32_t last_token, const int32_t* ids, int n);

// key_for(first_token, last_token, ids): the hash (above) plus a copy of the ids.
PrefixKey key_for(int32_t first_token, int32_t last_token, const std::vector<int32_t>& ids);

// The host block range a cached prefix occupies.  first_block is -1 and count 0 for none.
struct BlockRange {
    int first_block = -1;
    int count = 0;
};

class PrefixIndex {
public:
    // Bind a key to a block range.  A hash already bound to the SAME tokens replaces the range
    // and keeps one entry.  A hash bound to DIFFERENT tokens is a collision: false, err names
    // it, collisions() grows, and nothing is stored.  An empty id list is refused by name.
    bool insert(const PrefixKey& key, BlockRange range, std::string& err);

    // The longest stored prefix of ids, compared id by id on the hash hit.  A hash hit whose
    // ids differ is a collision: counted, never returned, and the scan moves to a shorter
    // prefix.  Returns false and leaves out untouched when no stored prefix matches.
    bool lookup(const std::vector<int32_t>& ids, BlockRange& out);

    // Forget one key.  Exact ids required, so a collision attempt cannot delete another entry.
    bool erase(const PrefixKey& key);

    int size() const;        // keys stored
    int collisions() const;  // hash hits with different ids, at insert and at lookup
    int hits() const;        // lookups that found a prefix
    int misses() const;      // lookups that found none
    void clear();

private:
    struct Entry {
        std::vector<int32_t> tokens;
        BlockRange range;
    };
    // One hash may in principle be shared by more than one stored entry; the bucket keeps the
    // entries apart so the exact comparison, not the hash, decides a match.
    std::unordered_map<uint64_t, std::vector<Entry>> map_;
    int size_ = 0;
    int collisions_ = 0;
    int hits_ = 0;
    int misses_ = 0;
};

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_PREFIX_HPP
