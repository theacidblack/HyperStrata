// runtime/net_load/balancer.hpp - who gets the bytes, and why.
//
// The policy decides the total for expert VRAM, the RAM pool and the host KV.
// This file divides one tier's total across the classes that live in it.  It is
// pure arithmetic over the class list in classes.hpp: no CUDA, no Engine, no
// model, no allocation beyond the report string.
//
// The order is fixed so two runs on the same input agree:
//   1. an explicit share the caller pinned wins;
//   2. every class gets its floor, or the whole tier is refused by name when the
//      floors cannot be covered;
//   3. the bytes left over are water-filled by priority, capped at each class's
//      demand (and its cap), so a class that cannot use its share gives it back;
//   4. a small change against the previous share is held by the margin, so the
//      balancer does not churn the cache for noise;
//   5. a RAM class that still falls short of its demand reports how many bytes
//      the caller should trim from the OS page cache before taking real RAM.
//
// Units: the hardware is read in MiB because every tool that reports it does;
// demands and shares are bytes because the class table is bytes.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_BALANCER_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_BALANCER_HPP_

#include <string>

#include "runtime/net_load/classes.hpp"

namespace hyper::net_load {

/// What the machine reports at the decision, in MiB.  A zero is an unknown or an
/// empty tier; the balancer treats it as no room, never as free.
struct Supply {
    unsigned long long vram_total_mib = 0;
    unsigned long long vram_free_mib = 0;
    unsigned long long ram_total_mib = 0;
    unsigned long long ram_free_mib = 0;
    unsigned long long nvme_free_mib = 0;
};

/// Why a share came out where it did.  Floor and Priority are the normal grants;
/// Margin means the previous share was kept because the move was inside the
/// hysteresis band; Explicit means the caller pinned it; Refused means the tier
/// could not cover the floors.
enum class Reason : unsigned char { Floor, Priority, Margin, Explicit, Refused };

/// "floor" | "priority" | "margin" | "explicit" | "refused"; "unknown" off the end.
const char* reason_name(Reason r);

/// One class's demand.  bytes is what it would hold if it had everything; floor
/// is what it may never go below; cap is the most it may hold (0 = no cap);
/// priority is the water-filling weight, higher is more important (0 reads as 1).
struct Demand {
    ClassId id = ClassId::Dense;
    Tier tier = Tier::Vram;
    unsigned long long bytes = 0;
    unsigned long long floor = 0;
    unsigned long long cap = 0;
    int priority = 1;
};

/// One class's result.  bytes echoes the demand; share is what it was given;
/// want is the demand after the cap, the amount the water fill aimed at.
struct Share {
    ClassId id = ClassId::Dense;
    Tier tier = Tier::Vram;
    unsigned long long bytes = 0;
    unsigned long long want = 0;
    unsigned long long share = 0;
    Reason reason = Reason::Floor;
    bool refused = false;
    bool explicit_share = false;
};

/// The reserve a card keeps when the caller names none: clamp(total_mib / 64,
/// 128, 768), the same rule as default_reserve_mib() in engine.cpp for a host
/// whose RAM is not tight.  A 0 total keeps the smallest reserve.
int card_reserve_mib(unsigned long long vram_total_mib);

/// The per-tier balancer.  Build it once, set the supply, set the demands, call
/// compute(); it is deterministic and allocates only the reason/report strings.
class Balancer {
public:
    static constexpr int kMax = Table::kMax;
    static constexpr unsigned long long kMinMarginMib = 512;
    static constexpr unsigned long long kDefaultMarginMib = 1024;
    static constexpr int kMinReserveMib = 128;
    static constexpr int kMaxReserveMib = 768;

    Balancer();

    /// Replace the supply.  False and a named reason when vram_free exceeds
    /// vram_total (a stale reading); the previous supply is kept.
    bool set_supply(const Supply& s);

    /// Host RAM held back from the pool.  Default 1024 MiB; below 512 MiB is
    /// refused by name and the previous value is kept, because a smaller margin
    /// lets the pool push the OS and the page cache toward swap.
    bool set_margin_mib(unsigned long long mib);
    unsigned long long margin_mib() const { return margin_mib_; }

    /// Hysteresis: a share only grows when the move is more than up_pct percent,
    /// and only shrinks when it is more than down_pct percent.  Percent values
    /// above 100 are clamped to 100, so the band is never more than the whole.
    void set_margins(unsigned up_pct, unsigned down_pct);

    /// Pin the VRAM reserve.  A value below 0 means auto (card_reserve_mib).
    void set_vram_reserve_mib(int mib);
    int vram_reserve_mib() const;

    /// Pin one class's share.  An explicit share wins over floor, priority and
    /// cap for that class; it still counts against the tier's total, and when it
    /// does not fit the class is refused by name rather than overcommitting.
    bool set_explicit(ClassId id, unsigned long long bytes);
    void clear_explicit(ClassId id);

    /// Replace the demand set.  False and a named reason when n is outside
    /// [0, kMax], an id repeats, or a cap is below its floor.
    bool set_demands(const Demand* demands, int n);

    /// Divide every tier.  False when any class was refused, which is also when
    /// reason() names the tier and its shortfall.
    bool compute();

    int count() const { return n_; }
    const Share* shares() const { return shares_; }
    Share share_of(ClassId id) const;

    /// Bytes the tier could not cover, in MiB, after the last compute().
    unsigned long long shortfall_mib(Tier t) const;
    /// The tier's usable bytes after the reserve and the RAM margin.
    unsigned long long usable_mib(Tier t) const;

    /// Bytes of OS page cache the caller should drop before taking real RAM for
    /// this class: the part of its capped demand the RAM tier could not grant.
    /// Zero for a class that is not in RAM or is fully served.
    unsigned long long trim_target(ClassId id) const;

    /// The last decision as one line: "ok", the margin refusal, or the tier and
    /// shortfall of a floor refusal.  Never empty after a call.
    const char* reason() const { return reason_.c_str(); }

    /// One line a class plus one totals line, no trailing newline:
    ///   dense vram bytes=2775MiB share=2775MiB reason=floor
    ///   totals bytes=...MiB share=...MiB
    std::string report() const;

private:
    unsigned long long usable_bytes(Tier t) const;
    void plan_tier(Tier t);
    void apply_hysteresis();
    void trim_overcommit(Tier t);
    bool pinned(ClassId id, unsigned long long* bytes) const;

    Supply supply_;
    unsigned long long margin_mib_ = kDefaultMarginMib;
    unsigned up_pct_ = 10;
    unsigned down_pct_ = 10;
    int reserve_override_mib_ = -1;

    Demand demands_[kMax]{};
    int n_ = 0;

    Share shares_[kMax]{};
    unsigned long long raw_share_[kMax]{};
    unsigned long long prev_share_[Table::kMax]{};

    struct Pin {
        ClassId id;
        unsigned long long bytes;
    };
    Pin pins_[kMax]{};
    int pin_n_ = 0;

    unsigned long long shortfall_bytes_[3]{};
    std::string reason_ = "ok";
};

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_BALANCER_HPP_
