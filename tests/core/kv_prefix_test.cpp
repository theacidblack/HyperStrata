// tests/core/kv_prefix_test.cpp - the host KV tier's prefix index, host only.
//
// A conversation reuses another's KV only when the token ids match, so the index carries the
// ids beside the hash and compares them on every hit.  The dangerous cases are a hash that
// looks equal over different ids (a collision, which must be refused, not reused) and a shorter
// prefix hiding a longer one (reuse less than possible, but never the wrong bytes).  These
// tests pin both, and the longest-prefix choice, on plain data: no card, no model, no I/O.
#include "../lib/check.hpp"
#include "cache/kv_host/prefix.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::kv_host::BlockRange;
using hyper::kv_host::key_for;
using hyper::kv_host::prefix_hash;
using hyper::kv_host::PrefixIndex;
using hyper::kv_host::PrefixKey;

PrefixKey make_key(std::vector<int32_t> ids) {
    if (ids.empty()) return PrefixKey{};
    return key_for(ids.front(), ids.back(), ids);
}

BlockRange range_of(int first, int count) {
    BlockRange r;
    r.first_block = first;
    r.count = count;
    return r;
}

// Case 1: the same tokens with the same opener and closer make the same key.
void test_same_tokens_same_key() {
    const std::vector<int32_t> ids{11, 22, 33, 44};
    const PrefixKey a = key_for(11, 44, ids);
    const PrefixKey b = key_for(11, 44, ids);
    check_eq(static_cast<long long>(a.hash), static_cast<long long>(b.hash),
             "same tokens: identical hash");
    check(a.tokens == b.tokens, "same tokens: identical ids");

    // The hash is a function of the ids, so it matches the standalone hash function.
    check_eq(static_cast<long long>(a.hash),
             static_cast<long long>(prefix_hash(11, 44, ids.data(), static_cast<int>(ids.size()))),
             "same tokens: key hash equals prefix_hash");
}

// Case 2: one changed token, or a different opener or closer, makes a different key.
void test_one_changed_token() {
    const PrefixKey base = key_for(11, 44, {11, 22, 33, 44});
    check(key_for(11, 44, {11, 22, 99, 44}).hash != base.hash,
          "changed token: one id changed gives a different hash");
    check(key_for(11, 44, {12, 22, 33, 44}).hash != base.hash,
          "changed token: a different opener gives a different hash");
    check(key_for(11, 43, {11, 22, 33, 44}).hash != base.hash,
          "changed token: a different closer gives a different hash");
    check(key_for(11, 44, {11, 22, 33}).hash != base.hash,
          "changed token: a shorter list gives a different hash");
}

// Case 3: a hash already bound to other ids is a collision, refused by name and counted, and
// the entry it collided with is untouched.
void test_collision_refused() {
    PrefixIndex index;
    const PrefixKey stored = key_for(1, 3, {1, 2, 3});
    std::string err;
    check(index.insert(stored, range_of(10, 3), err), "collision: first insert lands");
    check_eq(index.size(), 1, "collision: one entry");

    // Force the collision: same hash, different ids.  This is what a real 64-bit collision is.
    PrefixKey forced;
    forced.hash = stored.hash;
    forced.tokens = {9, 9, 9};
    check(!index.insert(forced, range_of(50, 3), err), "collision: forced hash is refused");
    check_has(err, "prefix_collision", "collision: refusal names the collision");
    check_eq(index.collisions(), 1, "collision: counted once");
    check_eq(index.size(), 1, "collision: the colliding entry was not stored");

    // The original entry still answers for its own ids.
    BlockRange out;
    check(index.lookup({1, 2, 3}, out), "collision: original ids still hit");
    check_eq(out.first_block, 10, "collision: original range is unchanged");
    check_eq(out.count, 3, "collision: original count is unchanged");
}

// Case 4: lookup returns the longest of two stored prefixes.
void test_longest_prefix() {
    PrefixIndex index;
    std::string err;
    check(index.insert(make_key({5, 6, 7, 8}), range_of(100, 4), err), "longest: short prefix stored");
    check(index.insert(make_key({5, 6, 7, 8, 9, 10}), range_of(200, 6), err),
          "longest: long prefix stored");
    check_eq(index.size(), 2, "longest: two entries");

    BlockRange out;
    check(index.lookup({5, 6, 7, 8, 9, 10, 11}, out), "longest: a longer query hits");
    check_eq(out.first_block, 200, "longest: the longer prefix wins");
    check_eq(out.count, 6, "longest: the longer prefix's count");

    check(index.lookup({5, 6, 7, 8, 99}, out), "longest: a diverging query still hits");
    check_eq(out.first_block, 100, "longest: the short prefix is the match");
    check_eq(out.count, 4, "longest: the short prefix's count");

    // A stored prefix longer than the query is not a prefix of it.
    check(!index.lookup({5, 6, 7}, out), "longest: a query shorter than every entry misses");
    check(!index.lookup({5, 6, 7, 99}, out), "longest: a query that diverges before any entry misses");

    check_eq(index.hits(), 2, "longest: two hits counted");
    check_eq(index.misses(), 2, "longest: two misses counted");
}

// Case 5: a re-insert of the same key replaces the range and keeps one entry; erase removes it.
void test_rebind_and_erase() {
    PrefixIndex index;
    std::string err;
    const PrefixKey key = make_key({3, 4, 5});
    check(index.insert(key, range_of(1, 3), err), "rebind: first insert");
    check(index.insert(key, range_of(7, 3), err), "rebind: second insert of the same key");
    check_eq(index.size(), 1, "rebind: still one entry");
    check_eq(index.collisions(), 0, "rebind: same ids are not a collision");

    BlockRange out;
    check(index.lookup({3, 4, 5}, out), "rebind: lookup hits");
    check_eq(out.first_block, 7, "rebind: the newer range is the one stored");

    check(index.erase(key), "erase: the key is removed");
    check_eq(index.size(), 0, "erase: the index is empty");
    check(!index.lookup({3, 4, 5}, out), "erase: the ids no longer hit");
}

// Case 6: an empty key is refused by name, and a miss leaves the caller's range untouched.
void test_refusals() {
    PrefixIndex index;
    std::string err;
    PrefixKey empty;
    check(!index.insert(empty, range_of(0, 0), err), "refusals: an empty key is refused");
    check_has(err, "prefix_key_empty", "refusals: the empty key is named");
    check_eq(index.size(), 0, "refusals: nothing was stored");

    BlockRange out = range_of(42, 7);
    check(!index.lookup({1, 2, 3}, out), "refusals: an unknown prefix misses");
    check_eq(out.first_block, 42, "refusals: a miss leaves the caller's range alone");
    check_eq(out.count, 7, "refusals: a miss leaves the caller's count alone");
}

}  // namespace

int main() {
    test_same_tokens_same_key();
    test_one_changed_token();
    test_collision_refused();
    test_longest_prefix();
    test_rebind_and_erase();
    test_refusals();
    return hyper::test::report("kv_prefix_test");
}
