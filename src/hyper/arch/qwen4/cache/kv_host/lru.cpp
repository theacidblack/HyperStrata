// src/hyper/arch/qwen4/cache/kv_host/lru.cpp - the host KV tier's cross-conversation LRU.
//
// Pure policy: two lists keep the order, the map finds a node, and no operation walks the set.
// The KV bytes stay in the arena; this file only decides which block id is the one to drop.
#include "lru.hpp"

namespace hyper {
namespace kv_host {

LruSet::LruSet(int capacity) : capacity_(capacity < 0 ? 0 : capacity) {}

int LruSet::capacity() const { return capacity_; }
int LruSet::size() const { return static_cast<int>(node_.size()); }
int LruSet::pinned() const { return static_cast<int>(held_.size()); }
bool LruSet::empty() const { return node_.empty(); }
bool LruSet::full() const { return size() >= capacity_; }

bool LruSet::contains(int block) const { return node_.find(block) != node_.end(); }

bool LruSet::is_pinned(int block) const {
    const auto it = node_.find(block);
    return it != node_.end() && it->second.pinned;
}

bool LruSet::insert(int block) {
    if (contains(block) || full()) {
        ++stats_.refused;
        return false;
    }
    free_.push_front(block);
    Node n;
    n.it = free_.begin();
    n.pinned = false;
    node_.emplace(block, n);
    ++stats_.inserts;
    return true;
}

bool LruSet::touch(int block) {
    const auto it = node_.find(block);
    if (it == node_.end()) {
        ++stats_.refused;
        return false;
    }
    std::list<int>& list = it->second.pinned ? held_ : free_;
    // Splice keeps the node itself, so the stored iterator stays valid and nothing allocates.
    if (it->second.it != list.begin()) list.splice(list.begin(), list, it->second.it);
    ++stats_.touches;
    return true;
}

bool LruSet::pin(int block) {
    const auto it = node_.find(block);
    if (it == node_.end() || it->second.pinned) {
        ++stats_.refused;
        return false;
    }
    held_.splice(held_.begin(), free_, it->second.it);
    it->second.it = held_.begin();
    it->second.pinned = true;
    ++stats_.pins;
    return true;
}

bool LruSet::unpin(int block) {
    const auto it = node_.find(block);
    if (it == node_.end() || !it->second.pinned) {
        ++stats_.refused;
        return false;
    }
    // A block that was pinned while in use becomes the most recently used when it is released.
    free_.splice(free_.begin(), held_, it->second.it);
    it->second.it = free_.begin();
    it->second.pinned = false;
    ++stats_.unpins;
    return true;
}

bool LruSet::evict_one(int& victim) {
    if (free_.empty()) {
        ++stats_.refused;
        return false;
    }
    victim = free_.back();  // the unpinned block untouched for the longest
    free_.pop_back();
    node_.erase(victim);
    ++stats_.evictions;
    return true;
}

LruStats LruSet::stats() const { return stats_; }

void LruSet::clear() {
    free_.clear();
    held_.clear();
    node_.clear();
    stats_ = LruStats{};
}

}  // namespace kv_host
}  // namespace hyper
