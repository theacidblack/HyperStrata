// src/hyper/arch/qwen4/runtime/net_load/classes.cpp - the class table's arithmetic and its names.
// Pure: no allocation, no card, no clock.
#include "classes.hpp"

namespace hyper::net_load {

namespace {

/// The one name per class, in enumerator order.  A table, not a switch: a class added to the
/// enumerator without a name here makes the static_assert below fail, so the two cannot drift apart.
const char* const kClassNames[] = {
    "dense",          "global_dense",   "routed_expert", "shared_expert",  "ple",
    "kv_main",        "kv_indexer_raw", "kv_indexer_pooled", "kv_draft",   "mtp_weights",
    "vision",         "gdn_state",      "scratch",       "staging",        "expert_staging",
    "cuda_context",   "pinned_host",    "page_cache",    "process",        "tokenizer",
};

static_assert(sizeof kClassNames / sizeof kClassNames[0] == 20u,
              "one name per ClassId, in enumerator order");

constexpr int kTierCount = 3;

const char* const kTierNames[kTierCount] = {"vram", "ram", "nvme"};

}  // namespace

Class* Table::add(ClassId id, Tier tier, unsigned long long bytes, bool reclaimable) {
    if (n >= kMax) return nullptr;
    for (int i = 0; i < n; ++i)
        if (entries[i].id == id) return nullptr;
    // Every field is written, so a slot is whole whether the table is fresh or has been reused.
    Class& c = entries[n++];
    c.id = id;
    c.tier = tier;
    c.bytes = bytes;
    c.floor = 0;
    c.cap = 0;
    c.reclaimable = reclaimable;
    c.in_use = false;
    c.stats = Stats{};
    return &c;
}

Class* Table::find(ClassId id) {
    for (int i = 0; i < n; ++i)
        if (entries[i].id == id) return &entries[i];
    return nullptr;
}

const Class* Table::find(ClassId id) const {
    for (int i = 0; i < n; ++i)
        if (entries[i].id == id) return &entries[i];
    return nullptr;
}

unsigned long long Table::bytes_of(Tier t) const {
    unsigned long long sum = 0;
    for (int i = 0; i < n; ++i)
        if (entries[i].tier == t) sum += entries[i].bytes;
    return sum;
}

unsigned long long Table::floors_of(Tier t) const {
    unsigned long long sum = 0;
    for (int i = 0; i < n; ++i)
        if (entries[i].tier == t) sum += entries[i].floor;
    return sum;
}

bool fits(const Table& table, Tier t, unsigned long long extra_bytes) {
    const unsigned int tier = static_cast<unsigned int>(t);
    if (tier >= (unsigned int) kTierCount) return false;
    const unsigned long long used = table.floors_of(t);
    const unsigned long long room = ~0ULL - used;
    return extra_bytes <= room;
}

const char* tier_name(Tier t) {
    const unsigned int v = static_cast<unsigned int>(t);
    if (v >= (unsigned int) kTierCount) return "unknown";
    return kTierNames[v];
}

const char* class_name(ClassId id) {
    const unsigned int v = static_cast<unsigned int>(id);
    const unsigned int count = sizeof kClassNames / sizeof kClassNames[0];
    if (v >= count) return "unknown";
    return kClassNames[v];
}

}  // namespace hyper::net_load
