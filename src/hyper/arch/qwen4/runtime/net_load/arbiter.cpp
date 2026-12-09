// runtime/net_load/arbiter.cpp - see arbiter.hpp.
//
// One pass over the items, one deterministic sort of the eviction candidates, then
// the cheapest free until the deficit is met.  Every subtraction is guarded so a
// reading smaller than expected degrades to zero instead of wrapping.  The only
// allocation is the explain() report string.
#include "runtime/net_load/arbiter.hpp"

#include <string>

namespace hyper::net_load {
namespace {

// A NaN value must never claim priority and must never sort unpredictably, so it
// reads as the coldest value there is.
double clean_value(double v) { return (v == v) ? v : 0.0; }

// Bytes freed so far plus one class, saturating instead of wrapping.
unsigned long long add_sat(unsigned long long a, unsigned long long b) {
    const unsigned long long room = ~0ull - a;
    return b > room ? ~0ull : a + b;
}

}  // namespace

const char* action_name(Action a) {
    switch (a) {
        case Action::Keep: return "keep";
        case Action::OffloadToRam: return "offload_ram";
        case Action::OffloadToNvme: return "offload_nvme";
        case Action::BringBack: return "bring_back";
    }
    return "unknown";
}

double offload_value(double ms_saved_per_use, double uses_per_step, unsigned long long bytes) {
    if (bytes == 0) return 0.0;
    // A non-positive or NaN factor contributes nothing; never a negative or infinite
    // value, which would reorder the plan on a broken reading.
    if (!(ms_saved_per_use > 0.0) || !(uses_per_step > 0.0)) return 0.0;
    return (ms_saved_per_use * uses_per_step) / static_cast<double>(bytes);
}

Arbiter::Arbiter(Decision* out, int capacity) : out_(out), capacity_(capacity) {}

void Arbiter::reset() {
    n_ = 0;
    nevict_ = 0;
    shortfall_bytes_ = 0;
    shortfall_name_ = "none";
    refusal_ = "none";
    for (int i = 0; i < kMax; ++i) {
        evict_[i] = 0;
        offloaded_[i] = false;
    }
}

void Arbiter::emit(ClassId id, Action action, const char* why) {
    if (out_ == nullptr || n_ >= capacity_) return;
    out_[n_].id = id;
    out_[n_].action = action;
    out_[n_].why = why;
    ++n_;
}

bool Arbiter::ranks_before(const Item& a, const Item& b, double now_ms) const {
    const double av = clean_value(a.value_per_byte);
    const double bv = clean_value(b.value_per_byte);
    if (av != bv) return av < bv;
    // A class that can still come back (RAM) outranks one that is parked on disk.
    const int ad = a.next_use_ms > now_ms ? 0 : 1;
    const int bd = b.next_use_ms > now_ms ? 0 : 1;
    if (ad != bd) return ad < bd;
    return static_cast<unsigned int>(a.id) < static_cast<unsigned int>(b.id);
}

const char* Arbiter::coldest_kept(const Item* items, int n, double now_ms) const {
    int best = -1;
    for (int i = 0; i < n; ++i) {
        if (offloaded_[i] || items[i].vram_bytes == 0) continue;
        if (best < 0 || ranks_before(items[i], items[best], now_ms)) best = i;
    }
    return best < 0 ? "vram" : class_name(items[best].id);
}

int Arbiter::decide(const Item* items, int n, unsigned long long free_bytes, double now_ms) {
    reset();

    if (n < 0 || n > kMax || (n > 0 && items == nullptr)) {
        refusal_ = "items: count outside [0, 32]";
        return -1;
    }
    if (out_ == nullptr || capacity_ <= 0) {
        refusal_ = "decisions: no buffer";
        return -1;
    }
    if (n > capacity_) {
        refusal_ = "decisions: buffer smaller than the item list";
        return -1;
    }

    // Pass one: settle every item that is not a candidate to leave.
    for (int i = 0; i < n; ++i) {
        const Item& it = items[i];
        if (it.read_this_step) {
            emit(it.id, Action::Keep, "read this step");
            continue;
        }
        if (it.next_use_ms > now_ms && it.copy_back_ms > it.next_use_ms - now_ms) {
            // Bringing it back would land past the layer that needs it, so its bytes
            // are not free to give: keep it and look for a warmer class instead.
            emit(it.id, Action::Keep, "copy back would finish late");
            continue;
        }
        if (it.vram_bytes == 0) {
            if (it.next_use_ms > now_ms) {
                emit(it.id, Action::BringBack, "not resident, needed inside its copy window");
            } else {
                emit(it.id, Action::Keep, "not resident, no use in this plan");
            }
            continue;
        }
        if (nevict_ < kMax) evict_[nevict_++] = i;
    }

    // Cheapest to lose first: lowest value per byte, RAM before disk, then ClassId.
    // Selection sort with a strict comparison keeps equal rows in the input order,
    // so a run is reproducible without a clock or a hash.
    for (int i = 0; i < nevict_; ++i) {
        int best = i;
        for (int j = i + 1; j < nevict_; ++j) {
            if (ranks_before(items[evict_[j]], items[evict_[best]], now_ms)) best = j;
        }
        if (best != i) {
            const int swap = evict_[i];
            evict_[i] = evict_[best];
            evict_[best] = swap;
        }
    }

    unsigned long long freed = 0;
    int k = 0;
    for (; k < nevict_; ++k) {
        if (freed >= free_bytes) break;
        const int at = evict_[k];
        const Item& it = items[at];
        const bool live = it.next_use_ms > now_ms;
        if (live) {
            emit(it.id, Action::OffloadToRam, "coldest that can still come back");
        } else {
            emit(it.id, Action::OffloadToNvme, "no use in this plan, parked on disk");
        }
        offloaded_[at] = true;
        freed = add_sat(freed, it.vram_bytes);
    }
    for (; k < nevict_; ++k) {
        emit(items[evict_[k]].id, Action::Keep, "not needed for the deficit");
    }

    // A plan with no items has nothing to free and nothing to refuse: it is a no-op,
    // not a shortfall.  A plan with items that cannot cover the deficit is a shortfall.
    if (n > 0 && freed < free_bytes) {
        shortfall_bytes_ = free_bytes - freed;
        shortfall_name_ = coldest_kept(items, n, now_ms);
    }
    return n_;
}

const Decision& Arbiter::at(int index) const {
    static const Decision kNone{};
    if (out_ == nullptr || index < 0 || index >= n_) return kNone;
    return out_[index];
}

std::string Arbiter::explain() const {
    std::string out;
    for (int i = 0; i < n_; ++i) {
        const Decision& d = out_[i];
        if (!out.empty()) out += '\n';
        out += class_name(d.id);
        out += ' ';
        out += action_name(d.action);
        out += ' ';
        out += d.why;
    }
    return out;
}

}  // namespace hyper::net_load
