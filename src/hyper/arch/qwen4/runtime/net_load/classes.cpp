// src/hyper/arch/qwen4/runtime/net_load/classes.cpp - the class table's arithmetic, its names and
// its text forms.
// Pure: no card, no clock.  The counter accessors allocate nothing; only the report builders do.
#include "classes.hpp"

namespace hyper::net_load {

namespace {

/// The one name per class, in enumerator order.  A table, not a switch: a class added to the
/// enumerator without a name here makes the static_assert below fail, so the two cannot drift apart.
const char* const kClassNames[] = {
    "dense",           "global_dense",     "routed_expert",     "routed_expert_vram",
    "routed_expert_ram", "shared_expert",   "expert_page_cache", "ple",
    "ple_cache",       "kv_main",          "kv_indexer_raw",    "kv_indexer_pooled",
    "kv_draft",        "kv_host_ram",      "kv_slab_vram",      "mtp_weights",
    "draft_vocab",     "vision",           "gdn_state",         "scratch",
    "graph_scratch",   "staging",          "expert_staging",    "pinned_host",
    "page_cache",      "cold_expert_disk", "parked_conversation", "cuda_context",
    "process",         "tokenizer",
};

static_assert(sizeof kClassNames / sizeof kClassNames[0] == 30u,
              "one name per ClassId, in enumerator order");

constexpr int kTierCount = 3;

const char* const kTierNames[kTierCount] = {"vram", "ram", "nvme"};

constexpr unsigned long long kMib = 1ull << 20;

std::string mib(unsigned long long bytes) { return std::to_string(bytes / kMib); }

// Copy_ms is printed as whole milliseconds: the counters carry a double, but the report is a
// deterministic, locale-free integer so two machines print the same line.
std::string whole_ms(double ms) {
    if (ms <= 0.0) return std::string("0");
    return std::to_string(static_cast<unsigned long long>(ms));
}

}  // namespace

Class* Table::add(ClassId id, Tier tier, unsigned long long bytes, bool reclaimable) {
    return add(id, tier, bytes, 0, 0, reclaimable);
}

Class* Table::add(ClassId id, Tier tier, unsigned long long bytes, unsigned long long floor,
                  unsigned long long cap, bool reclaimable) {
    if (n >= kMax) return nullptr;
    for (int i = 0; i < n; ++i)
        if (entries[i].id == id) return nullptr;
    // Every field is written, so a slot is whole whether the table is fresh or has been reused.
    const int at = n;
    Class& c = entries[at];
    c.id = id;
    c.tier = tier;
    c.bytes = bytes;
    c.floor = floor;
    c.cap = cap;
    c.pinned_bytes = 0;
    c.reclaimable = reclaimable;
    c.in_use = false;
    c.stats = Stats{};
    accounted_[at] = bytes;
    ++n;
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

unsigned long long Table::pinned_of(Tier t) const {
    unsigned long long sum = 0;
    for (int i = 0; i < n; ++i)
        if (entries[i].tier == t) sum += entries[i].pinned_bytes;
    return sum;
}

TierTotals Table::total_by_tier() const {
    TierTotals out;
    for (int i = 0; i < n; ++i) {
        switch (entries[i].tier) {
            case Tier::Vram: out.vram += entries[i].bytes; break;
            case Tier::Ram: out.ram += entries[i].bytes; break;
            case Tier::Nvme: out.nvme += entries[i].bytes; break;
            default: break;
        }
    }
    return out;
}

void Table::add_hit(ClassId id) {
    if (Class* c = find(id)) ++c->stats.hits;
}

void Table::add_miss(ClassId id) {
    if (Class* c = find(id)) ++c->stats.misses;
}

void Table::add_copy_ms(ClassId id, double ms) {
    if (Class* c = find(id)) c->stats.copy_ms += ms;
}

void Table::add_saved_ms(ClassId id, double ms) {
    if (Class* c = find(id)) c->stats.saved_ms += ms;
}

unsigned long long Table::hits(ClassId id) const {
    const Class* c = find(id);
    return c == nullptr ? 0 : c->stats.hits;
}

unsigned long long Table::misses(ClassId id) const {
    const Class* c = find(id);
    return c == nullptr ? 0 : c->stats.misses;
}

double Table::copy_ms(ClassId id) const {
    const Class* c = find(id);
    return c == nullptr ? 0.0 : c->stats.copy_ms;
}

double Table::saved_ms(ClassId id) const {
    const Class* c = find(id);
    return c == nullptr ? 0.0 : c->stats.saved_ms;
}

bool Table::set_bytes(ClassId id, unsigned long long bytes) {
    for (int i = 0; i < n; ++i) {
        if (entries[i].id == id) {
            entries[i].bytes = bytes;
            accounted_[i] = bytes;
            return true;
        }
    }
    return false;
}

void Table::recount() {
    for (int i = 0; i < n; ++i) accounted_[i] = entries[i].bytes;
}

bool Table::verify(const char** who) const {
    if (who != nullptr) *who = nullptr;
    for (int i = 0; i < n; ++i) {
        if (entries[i].bytes != accounted_[i]) {
            if (who != nullptr) *who = class_name(entries[i].id);
            return false;
        }
    }
    return true;
}

std::string Table::line() const {
    std::string out;
    for (int i = 0; i < n; ++i) {
        const Class& c = entries[i];
        if (i != 0) out += '\n';
        out += class_name(c.id);
        out += ' ';
        out += tier_name(c.tier);
        out += ' ';
        out += mib(c.bytes);
        out += '/';
        out += mib(c.cap);
        out += "MiB";
    }
    const TierTotals total = total_by_tier();
    if (n != 0) out += '\n';
    out += "totals vram=";
    out += mib(total.vram);
    out += "MiB ram=";
    out += mib(total.ram);
    out += "MiB nvme=";
    out += mib(total.nvme);
    out += "MiB all=";
    out += mib(total.all());
    out += "MiB";
    return out;
}

std::string Table::detail() const {
    std::string out;
    for (int i = 0; i < n; ++i) {
        const Class& c = entries[i];
        if (i != 0) out += '\n';
        out += class_name(c.id);
        out += ' ';
        out += tier_name(c.tier);
        out += " used=";
        out += mib(c.bytes);
        out += " floor=";
        out += mib(c.floor);
        out += " cap=";
        out += mib(c.cap);
        out += " pinned=";
        out += mib(c.pinned_bytes);
        out += " hits=";
        out += std::to_string(c.stats.hits);
        out += " misses=";
        out += std::to_string(c.stats.misses);
        out += " copy_ms=";
        out += whole_ms(c.stats.copy_ms);
        out += " saved_ms=";
        out += whole_ms(c.stats.saved_ms);
    }
    return out;
}

std::string Table::json() const {
    const TierTotals total = total_by_tier();
    std::string out = "{\"vram\":";
    out += std::to_string(total.vram);
    out += ",\"ram\":";
    out += std::to_string(total.ram);
    out += ",\"nvme\":";
    out += std::to_string(total.nvme);
    out += ",\"classes\":[";
    for (int i = 0; i < n; ++i) {
        const Class& c = entries[i];
        if (i != 0) out += ',';
        out += "{\"id\":\"";
        out += class_name(c.id);
        out += "\",\"tier\":\"";
        out += tier_name(c.tier);
        out += "\",\"used\":";
        out += std::to_string(c.bytes);
        out += ",\"total\":";
        out += std::to_string(c.cap);
        out += '}';
    }
    out += "]}";
    return out;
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
