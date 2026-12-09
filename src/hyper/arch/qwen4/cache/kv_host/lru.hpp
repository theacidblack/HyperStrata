// src/hyper/arch/qwen4/cache/kv_host/lru.hpp - the host KV tier's cross-conversation LRU.
//
// Several conversations share the host KV tier.  When room runs out, the block that has gone
// longest without a touch is the one to give up.  A block that a live step is using right now
// must never be that block, so a block can be pinned: a pinned block is never chosen, and the
// caller knows it stays until it is unpinned.
//
// The set is two intrusive-free std::lists over block ids - one for unpinned blocks in LRU
// order, one for pinned blocks - plus an unordered_map from id to its node.  Every operation is
// O(1): touch splices a node to the front of its own list (no allocation, no copy), pin and
// unpin splice between the two lists, and evict_one pops the back of the unpinned list.
//
// Rules the type keeps:
//   - touch moves a block to the front (most recent);
//   - a pinned block is never chosen by evict_one;
//   - evict_one chooses the oldest unpinned block, or refuses when none is unpinned;
//   - nothing is allocated in touch, and size never exceeds the capacity.
//
// Pure host bookkeeping: no I/O, no device, no model.  It holds ids, not KV bytes.
#ifndef KV_HOST_LRU_HPP
#define KV_HOST_LRU_HPP

#include <list>
#include <unordered_map>

namespace hyper {
namespace kv_host {

// Cumulative across operations.  Each count is the number of calls that took that path, so the
// sum of successes and refusals can be checked by the caller.
struct LruStats {
    int inserts = 0;
    int touches = 0;
    int pins = 0;
    int unpins = 0;
    int evictions = 0;
    int refused = 0;
};

class LruSet {
public:
    // capacity: how many blocks the set may hold at once, pinned or not (<= 0 makes it refuse
    // every insert).  No memory is reserved for ids; the set grows to capacity, never beyond.
    explicit LruSet(int capacity);

    int capacity() const;
    int size() const;    // blocks held, pinned or not
    int pinned() const;  // blocks held pinned
    bool empty() const;
    bool full() const;   // size() >= capacity()

    bool contains(int block) const;
    bool is_pinned(int block) const;

    // Add a block at the front (most recent), unpinned.  false when the id is already held (the
    // set is unchanged) or the set is full; a refusal is counted.
    bool insert(int block);

    // Move a held block to the front of its list (unpinned or pinned).  false when not held.
    // O(1) and allocation free: the list node is spliced, never rebuilt.
    bool touch(int block);

    // Pin a held block: it moves to the pinned list and evict_one will not choose it.
    bool pin(int block);

    // Return a pinned block to the front of the unpinned list.
    bool unpin(int block);

    // Remove the oldest unpinned block into `victim`.  false when every held block is pinned or
    // the set is empty; nothing changes and the refusal is counted.
    bool evict_one(int& victim);

    LruStats stats() const;
    void clear();

private:
    struct Node {
        std::list<int>::iterator it;  // into free_ while unpinned, into held_ while pinned
        bool pinned = false;
    };

    int capacity_;
    std::list<int> free_;  // unpinned blocks; front is most recent, back is the eviction choice
    std::list<int> held_;  // pinned blocks; front is most recent
    std::unordered_map<int, Node> node_;
    LruStats stats_{};
};

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_LRU_HPP
