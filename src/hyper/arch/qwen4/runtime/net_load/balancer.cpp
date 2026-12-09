// runtime/net_load/balancer.cpp - see balancer.hpp.
//
// One pass of integer arithmetic per tier.  Every subtraction is guarded so a
// reading smaller than expected degrades to zero instead of wrapping.  The same
// inputs give the same shares and the same report; the only allocation is the
// reason and report strings.
#include "runtime/net_load/balancer.hpp"

#include <string>

namespace hyper::net_load {
namespace {

constexpr unsigned long long kMib = 1ull << 20;

// A priority is a weight, not a byte count: clamp it into a band that cannot
// overflow pool * weight on the widest tier a caller can report.
int weight_of(int priority) {
    if (priority < 1) return 1;
    if (priority > 1000) return 1000;
    return priority;
}

unsigned long long add_sat(unsigned long long a, unsigned long long b) {
    const unsigned long long room = ~0ull - a;
    return b > room ? ~0ull : a + b;
}

int tier_index(Tier t) {
    const unsigned int v = static_cast<unsigned int>(t);
    return v < 3u ? static_cast<int>(v) : 2;
}

std::string mib_text(unsigned long long bytes) {
    return std::to_string(bytes / kMib);
}

}  // namespace

const char* reason_name(Reason r) {
    switch (r) {
        case Reason::Floor: return "floor";
        case Reason::Priority: return "priority";
        case Reason::Margin: return "margin";
        case Reason::Explicit: return "explicit";
        case Reason::Refused: return "refused";
    }
    return "unknown";
}

int card_reserve_mib(unsigned long long vram_total_mib) {
    // The engine's own rule for a host whose RAM is not tight: a sixty-fourth of
    // the card, never less than 128 MiB and never more than 768.  A card that
    // reports no capacity keeps the smallest reserve rather than guessing big.
    const unsigned long long sixtyfourth = vram_total_mib / 64ull;
    if (sixtyfourth < static_cast<unsigned long long>(Balancer::kMinReserveMib))
        return Balancer::kMinReserveMib;
    if (sixtyfourth > static_cast<unsigned long long>(Balancer::kMaxReserveMib))
        return Balancer::kMaxReserveMib;
    return static_cast<int>(sixtyfourth);
}

Balancer::Balancer() = default;

bool Balancer::set_supply(const Supply& s) {
    if (s.vram_total_mib != 0 && s.vram_free_mib > s.vram_total_mib) {
        reason_ = "supply: vram_free above vram_total";
        return false;
    }
    supply_ = s;
    return true;
}

bool Balancer::set_margin_mib(unsigned long long mib) {
    if (mib < kMinMarginMib) {
        reason_ = "margin " + std::to_string(mib) + " MiB below the " +
                  std::to_string(kMinMarginMib) + " MiB floor";
        return false;
    }
    margin_mib_ = mib;
    return true;
}

void Balancer::set_margins(unsigned up_pct, unsigned down_pct) {
    up_pct_ = up_pct > 100u ? 100u : up_pct;
    down_pct_ = down_pct > 100u ? 100u : down_pct;
}

void Balancer::set_vram_reserve_mib(int mib) { reserve_override_mib_ = mib; }

int Balancer::vram_reserve_mib() const {
    if (reserve_override_mib_ >= 0) {
        // An explicit value wins the card-size rule, but never below the floor
        // the engine itself keeps: a reserve of zero would hand the card to the
        // driver's own allocations.
        return reserve_override_mib_ < kMinReserveMib ? kMinReserveMib : reserve_override_mib_;
    }
    return card_reserve_mib(supply_.vram_total_mib);
}

bool Balancer::set_explicit(ClassId id, unsigned long long bytes) {
    for (int i = 0; i < pin_n_; ++i) {
        if (pins_[i].id == id) {
            pins_[i].bytes = bytes;
            return true;
        }
    }
    if (pin_n_ >= kMax) {
        reason_ = "explicit: pin table full";
        return false;
    }
    pins_[pin_n_].id = id;
    pins_[pin_n_].bytes = bytes;
    ++pin_n_;
    return true;
}

void Balancer::clear_explicit(ClassId id) {
    for (int i = 0; i < pin_n_; ++i) {
        if (pins_[i].id != id) continue;
        for (int j = i + 1; j < pin_n_; ++j) pins_[j - 1] = pins_[j];
        --pin_n_;
        return;
    }
}

bool Balancer::pinned(ClassId id, unsigned long long* bytes) const {
    for (int i = 0; i < pin_n_; ++i) {
        if (pins_[i].id != id) continue;
        if (bytes != nullptr) *bytes = pins_[i].bytes;
        return true;
    }
    return false;
}

bool Balancer::set_demands(const Demand* demands, int n) {
    if (n < 0 || n > kMax || (n > 0 && demands == nullptr)) {
        reason_ = "demands: count outside [0, " + std::to_string(kMax) + "]";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (demands[i].cap != 0 && demands[i].cap < demands[i].floor) {
            reason_ = std::string("demands: ") + class_name(demands[i].id) +
                      " cap below floor";
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (demands[j].id == demands[i].id) {
                reason_ = std::string("demands: duplicate ") + class_name(demands[i].id);
                return false;
            }
        }
    }
    for (int i = 0; i < n; ++i) demands_[i] = demands[i];
    n_ = n;
    // The hysteresis band is anchored per class id, so a demand set that changes
    // one class's bytes keeps every other class steady and lets the changed one
    // move by the same margin rule.
    return true;
}

unsigned long long Balancer::usable_bytes(Tier t) const {
    if (t == Tier::Vram) {
        unsigned long long free_mib = supply_.vram_free_mib;
        if (supply_.vram_total_mib != 0 && free_mib > supply_.vram_total_mib)
            free_mib = supply_.vram_total_mib;
        const unsigned long long reserve =
            static_cast<unsigned long long>(vram_reserve_mib());
        if (free_mib <= reserve) return 0;
        return (free_mib - reserve) * kMib;
    }
    if (t == Tier::Ram) {
        if (supply_.ram_free_mib <= margin_mib_) return 0;
        return (supply_.ram_free_mib - margin_mib_) * kMib;
    }
    return supply_.nvme_free_mib * kMib;
}

unsigned long long Balancer::usable_mib(Tier t) const { return usable_bytes(t) / kMib; }

unsigned long long Balancer::shortfall_mib(Tier t) const {
    return shortfall_bytes_[tier_index(t)] / kMib;
}

void Balancer::plan_tier(Tier t) {
    const unsigned long long usable = usable_bytes(t);

    // Explicit shares first: they are the caller's decision and win the fill.
    unsigned long long explicit_sum = 0;
    bool explicit_over = false;
    for (int i = 0; i < n_; ++i) {
        if (shares_[i].tier != t || !shares_[i].explicit_share) continue;
        explicit_sum = add_sat(explicit_sum, shares_[i].share);
    }
    if (explicit_sum > usable) explicit_over = true;

    if (explicit_over) {
        // The pinned shares alone do not fit: refuse the whole tier by name
        // rather than honour one pin and silently break another class's floor.
        unsigned long long floors = 0;
        for (int i = 0; i < n_; ++i) {
            if (shares_[i].tier != t || shares_[i].explicit_share) continue;
            floors = add_sat(floors, demands_[i].floor);
        }
        const unsigned long long need = add_sat(explicit_sum, floors);
        const unsigned long long shortfall = need > usable ? need - usable : 0;
        const int ti = tier_index(t);
        shortfall_bytes_[ti] = add_sat(shortfall_bytes_[ti], shortfall);
        for (int i = 0; i < n_; ++i) {
            if (shares_[i].tier != t) continue;
            shares_[i].share = 0;
            shares_[i].reason = Reason::Refused;
            shares_[i].refused = true;
        }
        return;
    }

    const unsigned long long avail = usable - explicit_sum;

    // Floors next.  When the tier cannot cover them, every unpinned class in it
    // is refused and the shortfall is recorded; nothing is half-served.
    unsigned long long floors = 0;
    for (int i = 0; i < n_; ++i) {
        if (shares_[i].tier != t || shares_[i].explicit_share) continue;
        floors = add_sat(floors, demands_[i].floor);
    }
    if (floors > avail) {
        const int ti = tier_index(t);
        shortfall_bytes_[ti] = add_sat(shortfall_bytes_[ti], floors - avail);
        for (int i = 0; i < n_; ++i) {
            if (shares_[i].tier != t || shares_[i].explicit_share) continue;
            shares_[i].share = 0;
            shares_[i].reason = Reason::Refused;
            shares_[i].refused = true;
        }
        return;
    }

    // A floor is a grant.  The rest of the tier is water-filled by priority.
    for (int i = 0; i < n_; ++i) {
        if (shares_[i].tier != t || shares_[i].explicit_share) continue;
        raw_share_[i] = demands_[i].floor;
    }

    unsigned long long pool = avail - floors;
    if (pool > 0) {
        unsigned long long want[kMax];
        unsigned long long weight[kMax];
        bool active[kMax];
        for (int i = 0; i < n_; ++i) {
            want[i] = 0;
            weight[i] = 1;
            active[i] = false;
            if (shares_[i].tier != t || shares_[i].explicit_share) continue;
            const Demand& d = demands_[i];
            unsigned long long target = d.bytes;
            if (d.cap != 0 && d.cap < target) target = d.cap;
            if (target < d.floor) target = d.floor;
            want[i] = target - d.floor;
            weight[i] = static_cast<unsigned long long>(weight_of(d.priority));
            active[i] = want[i] > 0;
        }

        // Each pass hands the capped classes their whole want and reruns the
        // split over the rest, so a class that cannot use its share gives it
        // back instead of the pool being wasted on it.
        for (;;) {
            unsigned long long total_weight = 0;
            int alive = 0;
            for (int i = 0; i < n_; ++i) {
                if (!active[i]) continue;
                total_weight += weight[i];
                ++alive;
            }
            if (alive == 0 || total_weight == 0 || pool == 0) break;

            bool any_capped = false;
            for (int i = 0; i < n_; ++i) {
                if (!active[i]) continue;
                const unsigned long long alloc = (pool * weight[i]) / total_weight;
                if (alloc >= want[i]) any_capped = true;
            }

            if (any_capped) {
                for (int i = 0; i < n_; ++i) {
                    if (!active[i]) continue;
                    const unsigned long long alloc = (pool * weight[i]) / total_weight;
                    if (alloc < want[i]) continue;
                    raw_share_[i] += want[i];
                    pool -= want[i];
                    active[i] = false;
                }
                continue;
            }

            for (int i = 0; i < n_; ++i) {
                if (!active[i]) continue;
                raw_share_[i] += (pool * weight[i]) / total_weight;
            }
            // Integer division leaves less than one byte a class; it is not worth
            // a second pass and dropping it keeps the total inside the tier.
            pool = 0;
        }
    }
}

void Balancer::apply_hysteresis() {
    for (int i = 0; i < n_; ++i) {
        if (shares_[i].refused || shares_[i].explicit_share) continue;
        const unsigned long long idx = static_cast<unsigned long long>(shares_[i].id);
        if (idx >= static_cast<unsigned long long>(Table::kMax)) continue;
        const unsigned long long prev = prev_share_[idx];
        if (prev == 0) continue;

        unsigned long long next = raw_share_[i];
        Reason why = next > demands_[i].floor ? Reason::Priority : Reason::Floor;

        if (next > prev) {
            // Grow only when the gain clears the upward band.
            if ((next - prev) * 100ull <= prev * static_cast<unsigned long long>(up_pct_)) {
                next = prev;
                why = Reason::Margin;
            }
        } else if (next < prev) {
            // Shrink only when the loss clears the downward band.
            if ((prev - next) * 100ull <= prev * static_cast<unsigned long long>(down_pct_)) {
                next = prev;
                why = Reason::Margin;
            }
        }

        // The margin never lets a share fall under its floor or over its cap.
        if (next < demands_[i].floor) {
            next = demands_[i].floor;
            why = Reason::Floor;
        }
        if (demands_[i].cap != 0 && next > demands_[i].cap) {
            next = demands_[i].cap;
            why = Reason::Floor;
        }
        shares_[i].share = next;
        shares_[i].reason = why;
    }
}

void Balancer::trim_overcommit(Tier t) {
    // A held share can leave the tier above its usable bytes.  Give the held
    // classes back toward their fresh share until the tier fits; an explicit
    // share is never trimmed, it was checked when it was granted.
    unsigned long long total = 0;
    for (int i = 0; i < n_; ++i)
        if (shares_[i].tier == t) total = add_sat(total, shares_[i].share);
    const unsigned long long usable = usable_bytes(t);
    if (total <= usable) return;
    unsigned long long excess = total - usable;
    for (int i = 0; i < n_ && excess > 0; ++i) {
        if (shares_[i].tier != t || shares_[i].refused || shares_[i].explicit_share) continue;
        if (shares_[i].share <= raw_share_[i]) continue;
        unsigned long long cut = shares_[i].share - raw_share_[i];
        if (cut > excess) cut = excess;
        shares_[i].share -= cut;
        excess -= cut;
        shares_[i].reason =
            shares_[i].share > demands_[i].floor ? Reason::Priority : Reason::Floor;
    }
}

bool Balancer::compute() {
    reason_ = "ok";
    for (unsigned long long& s : shortfall_bytes_) s = 0;

    for (int i = 0; i < n_; ++i) {
        Share s;
        s.id = demands_[i].id;
        s.tier = demands_[i].tier;
        s.bytes = demands_[i].bytes;
        unsigned long long target = demands_[i].bytes;
        if (demands_[i].cap != 0 && demands_[i].cap < target) target = demands_[i].cap;
        if (target < demands_[i].floor) target = demands_[i].floor;
        s.want = target;
        unsigned long long pin = 0;
        if (pinned(demands_[i].id, &pin)) {
            s.explicit_share = true;
            s.share = pin;
            s.reason = Reason::Explicit;
        }
        shares_[i] = s;
        raw_share_[i] = s.share;
    }

    plan_tier(Tier::Vram);
    plan_tier(Tier::Ram);
    plan_tier(Tier::Nvme);

    // Explicit shares are already final; the fill wrote raw shares for the rest.
    for (int i = 0; i < n_; ++i) {
        if (shares_[i].refused || shares_[i].explicit_share) continue;
        shares_[i].share = raw_share_[i];
        shares_[i].reason =
            raw_share_[i] > demands_[i].floor ? Reason::Priority : Reason::Floor;
    }

    apply_hysteresis();
    trim_overcommit(Tier::Vram);
    trim_overcommit(Tier::Ram);
    trim_overcommit(Tier::Nvme);

    for (int i = 0; i < n_; ++i) {
        const unsigned long long idx = static_cast<unsigned long long>(shares_[i].id);
        if (idx < static_cast<unsigned long long>(Table::kMax))
            prev_share_[idx] = shares_[i].refused ? 0 : shares_[i].share;
    }

    bool refused = false;
    for (int t = 0; t < 3; ++t) {
        if (shortfall_bytes_[t] == 0) continue;
        refused = true;
        if (reason_ == "ok") {
            const Tier tier = static_cast<Tier>(t);
            reason_ = std::string("floor shortfall in ") + tier_name(tier) + ": " +
                      std::to_string(shortfall_bytes_[t] / kMib) + " MiB";
        }
    }
    return !refused;
}

Share Balancer::share_of(ClassId id) const {
    for (int i = 0; i < n_; ++i)
        if (shares_[i].id == id) return shares_[i];
    return Share{};
}

unsigned long long Balancer::trim_target(ClassId id) const {
    for (int i = 0; i < n_; ++i) {
        const Share& s = shares_[i];
        if (s.id != id) continue;
        if (s.tier != Tier::Ram || s.refused) return 0;
        return s.want > s.share ? s.want - s.share : 0;
    }
    return 0;
}

// One runtime step of the auto RAM expert pool, from the free RAM to a new budget in MiB.
//
// The same arithmetic the load-time policy uses: the margin stays back, the rest is
// usable, and the class's floor is a grant the water fill never takes.  The caller's
// demand is every expert outside VRAM, so a tier that can cover it grants it all and
// a tight one grants what is usable.  Two rules keep a noisy reading from moving the
// cache: a move inside the band (the balancer's own 10 percent) keeps the old share,
// and one call moves at most `step_mib`.  A target below the floor is raised to it:
// the engine must keep one routed working set even when the host is under pressure.
unsigned long long step_ram_pool_mib(unsigned long long current_mib,
                                     unsigned long long ram_free_mib,
                                     unsigned long long margin_mib,
                                     unsigned long long floor_mib,
                                     unsigned long long total_mib,
                                     unsigned long long step_mib) {
    // A floor above the demand is not a contradiction: the engine keeps one routed
    // working set even when fewer experts are outside VRAM than that set spans.
    if (floor_mib > total_mib) total_mib = floor_mib;
    if (total_mib == 0) return current_mib;   // no expert outside VRAM: nothing to hold
    if (ram_free_mib == 0) return current_mib;   // the OS did not answer: never guess
    unsigned long long target = 0;
    {
        Balancer b;
        Supply s;
        // The pool already holds current_mib, so the RAM the tier can divide is the
        // free RAM beside it plus what it holds: the load-time reading plus the pool.
        // Only this supply enters the RAM tier's usable bytes; the total is unused.
        const unsigned long long total_free = ram_free_mib + current_mib;
        s.ram_total_mib = total_free;
        s.ram_free_mib = total_free;
        if (!b.set_supply(s)) return current_mib;
        if (margin_mib >= Balancer::kMinMarginMib) b.set_margin_mib(margin_mib);
        Demand d;
        d.id = ClassId::RoutedExpertRam;
        d.tier = Tier::Ram;
        d.bytes = total_mib * kMib;
        d.floor = floor_mib * kMib;
        d.priority = 1;
        if (!b.set_demands(&d, 1)) return current_mib;
        b.compute();
        target = b.share_of(d.id).share / kMib;
    }
    if (target < floor_mib) target = floor_mib;
    if (target > total_mib) target = total_mib;
    // The band is the Balancer's default 10 percent of what is held now: a reading
    // that would move the share less than that is noise, not a memory signal.
    const unsigned long long band = current_mib / 10ull;
    if (target > current_mib && target - current_mib <= band) return current_mib;
    if (target < current_mib && current_mib - target <= band) return current_mib;
    if (step_mib == 0) step_mib = 1;
    if (target > current_mib + step_mib) return current_mib + step_mib;
    if (target + step_mib < current_mib) return current_mib - step_mib;
    return target;
}

std::string Balancer::report() const {
    std::string out;
    unsigned long long byte_total = 0;
    unsigned long long share_total = 0;
    for (int i = 0; i < n_; ++i) {
        const Share& s = shares_[i];
        byte_total = add_sat(byte_total, s.bytes);
        share_total = add_sat(share_total, s.share);
        if (!out.empty()) out += '\n';
        out += class_name(s.id);
        out += ' ';
        out += tier_name(s.tier);
        out += " bytes=";
        out += mib_text(s.bytes);
        out += "MiB share=";
        out += mib_text(s.share);
        out += "MiB reason=";
        out += reason_name(s.reason);
    }
    if (!out.empty()) out += '\n';
    out += "totals bytes=";
    out += mib_text(byte_total);
    out += "MiB share=";
    out += mib_text(share_total);
    out += "MiB";
    return out;
}

}  // namespace hyper::net_load
