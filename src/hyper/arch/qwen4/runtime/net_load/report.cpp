// runtime/net_load/report.cpp - see report.hpp.
//
// Integers are formatted with std::to_string and bytes floored by integer
// division, so nothing here reads the locale and nothing orders by pointer.
#include "runtime/net_load/report.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace hyper::net_load {
namespace {

constexpr unsigned long long kMib = 1ull << 20;

std::string mib(unsigned long long bytes) {
    return std::to_string(bytes / kMib);
}

// A tier's cap is the sum of the caps of its classes; no cap prints "0".
unsigned long long cap_of(const Table& table, Tier tier) {
    unsigned long long sum = 0;
    const int n = table.n < Table::kMax ? table.n : Table::kMax;
    for (int i = 0; i < n; ++i) {
        if (table.entries[i].tier == tier) sum += table.entries[i].cap;
    }
    return sum;
}

// The label is literal here, not tier_name(): the line's field names are pinned
// lowercase whatever tier_name() chooses to spell for the detail block.
std::string field(const Table& table, Tier tier, const char* label) {
    const unsigned long long cap = cap_of(table, tier);
    std::string out = label;
    out += '=';
    out += mib(table.bytes_of(tier));
    out += '/';
    out += cap == 0 ? std::string("0") : mib(cap);
    out += "MiB";
    return out;
}

unsigned long long pinned_bytes(const Table& table) {
    unsigned long long sum = 0;
    const int n = table.n < Table::kMax ? table.n : Table::kMax;
    for (int i = 0; i < n; ++i) {
        if (table.entries[i].id == ClassId::PinnedHost) sum += table.entries[i].bytes;
    }
    return sum;
}

std::string bit(bool set) {
    return set ? std::string("1") : std::string("0");
}

std::string class_line(const Class& c) {
    std::string out = tier_name(c.tier);
    out += ' ';
    out += class_name(c.id);
    out += " bytes=";
    out += mib(c.bytes);
    out += " floor=";
    out += mib(c.floor);
    out += " cap=";
    out += mib(c.cap);
    out += " hits=";
    out += std::to_string(c.stats.hits);
    out += " misses=";
    out += std::to_string(c.stats.misses);
    out += " evictions=";
    out += std::to_string(c.stats.evictions);
    out += " preloads=";
    out += std::to_string(c.stats.preloads);
    out += " inuse=";
    out += bit(c.in_use);
    out += " reclaim=";
    out += bit(c.reclaimable);
    return out;
}

// (tier, class_name) order; the id is the final tie-break so two classes that
// share a name still print in a fixed order.
bool before(const Class& a, const Class& b) {
    if (a.tier != b.tier) return static_cast<unsigned>(a.tier) < static_cast<unsigned>(b.tier);
    const int name = std::strcmp(class_name(a.id), class_name(b.id));
    if (name != 0) return name < 0;
    return static_cast<unsigned>(a.id) < static_cast<unsigned>(b.id);
}

}  // namespace

std::string Report::line(const Table& table) const {
    std::string out = "NETLOAD ";
    out += field(table, Tier::Vram, "vram");
    out += ' ';
    out += field(table, Tier::Ram, "ram");
    out += ' ';
    out += field(table, Tier::Nvme, "nvme");
    out += " classes=";
    out += std::to_string(table.n);
    out += " pinned=";
    out += mib(pinned_bytes(table));
    out += "MiB";
    return out;
}

std::string Report::detail(const Table& table) const {
    std::string out = "NETLOAD classes ";
    out += std::to_string(table.n);

    std::vector<const Class*> order;
    const int n = table.n < Table::kMax ? table.n : Table::kMax;
    order.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) order.push_back(&table.entries[i]);
    // Insertion sort: at most kMax entries, and no allocation order leak.
    for (std::size_t i = 1; i < order.size(); ++i) {
        const Class* held = order[i];
        std::size_t j = i;
        while (j > 0 && before(*held, *order[j - 1])) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = held;
    }

    for (const Class* c : order) {
        out += '\n';
        out += class_line(*c);
    }

    out += "\nNETLOAD totals vram=";
    out += mib(table.bytes_of(Tier::Vram));
    out += " ram=";
    out += mib(table.bytes_of(Tier::Ram));
    out += " nvme=";
    out += mib(table.bytes_of(Tier::Nvme));
    out += " all=";
    out += mib(table.bytes_of(Tier::Vram) + table.bytes_of(Tier::Ram) + table.bytes_of(Tier::Nvme));
    return out;
}

}  // namespace hyper::net_load
