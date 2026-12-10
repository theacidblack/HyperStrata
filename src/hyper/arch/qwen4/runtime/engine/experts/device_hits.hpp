// src/hyper/arch/qwen4/runtime/engine/experts/device_hits.hpp - plan a resident expert group on the device.
//
// Upstream, read 2026-12-10 (RAW/ref/strata-src/engine):
//   src/core/verify.cpp:1559-1574  device_plan_ = a layer whose routed experts are all resident is planned on the
//                                  device (STRATA_VERIFY_DEVICE_PLAN, or STRATA_VERIFY_DEVICE_HITS); and
//                                  device_hits_ = its resident hit groups are planned on the device when the PCIe
//                                  share is 0 (--pcie-frac 0).  Both are refused with set_always_publish():
//                                  "the device table may lag the host's while windows are in flight" (:1565).
//   src/core/verify.cpp:1584-1594  the tables: skip_ is a 64-byte device word (a ring counter a group, :1587),
//                                  and slot_off_d_ is the per-slot byte offset table, copied once (:1588-1591).
//   src/core/verify.cpp:3461-3469  resident_plan() writes the group's plan on the card, skip_+grp for skip_.
//   src/core/verify.cpp:3700-3720  the host waits skip_+grp instead of its own flagA/flagB words.
//   src/core/verify.cpp:1284-1291  the plan word: counts(4) | start(cap+1) | dst(cap) | tok(cap) | ptr(cap u64)
//                                  | ptr2(cap u64) | start2(cap+1), cap = window rows x experts a token.
//   T2 slice 1 (RAW/ref/qwen4-upstream-2026-12-10/entry-major-down-design.md section 4.1): ent(cap) appended
//                                  AT THE END, after start2. Append-at-end keeps dst/tok/ptr offsets (133/261/390
//                                  at cap 128) unchanged, so the gate/up planned kernel reads the same word.
//   include/strata/core/device_hits_plan.hpp:33-80  the host reference of what that kernel writes.
//
// What this engine already does.  Two of its paths decide where a group's experts run:
//   - a wholly resident decode pass routes AND plans on the card (moe.cpp card_moe()/moe_card(), the whole lane:
//     picks, d_slots_, and a residency row that zeroes a miss's weight in the mixed lane).  That is this
//     mechanism's shape here, and it is why the arm below is off: the shape Strata's device_plan_ serves is
//     reached through HYPER_QWEN4_DEVICE_ROUTE / _MIXED_ROUTE, not through a second plan.
//   - every other call plans on the host: moe()'s row loop builds the Cached list from L.slot[] (moe.cpp:765-935)
//     and its grouped-slot launches read that array by pointer (moe.cpp:1090-1301).
//
// The kernels are already in the tree: kernels/verify/verify_kernels.cu carries
// resident_plan (:1501, upstream's device plan, skip word and plan_err included), wait_flag_ge_or (:1508),
// copy_i32_from_mapped_unless (:1487) and copy_or_zero_from_mapped (:1493) - the device plan and its three
// consumers, exactly as upstream dispatches them.  C-2a added the mapped ring they write (kPlanRingInts below) and
// one producer launch a layer, and at that slice nothing else: the plan was compared to the host's own rule and
// then dropped, so no answer read it.  C-2 (below) is the consumer that now reads it, gate-gated.
// C-2 completes the consumer in moe_card_eager: after the producer, the device wait
// wait_flag_ge_or(d_skip_ + grp, ring) the design names, then native_mmvq_slots_planned on this group's
// plan-ring word (kernels/native/native_mmvq.cu loads dst/tok/ptr from the plan word) for gate/up, and
// since T2-3 native_mmvq_down_planned on the same word for down, after act+quantize.  Together they
// replace ONLY the gate/up and down ids launches, behind armed+ring+produced-this-call+plan_err==0+
// parity_bad==0 (down also needs gate/up done this call and !mixed()); any refusal keeps that ids launch
// below, byte for byte, and decide() says kDevice only on that gated shape.
//
// What this file is.  The arm reader, the device tables and the boundary decision, kept CUDA-free and header-only
// so a host test can read it and the token path pays one cached bool.  HYPER_QWEN4_VERIFY_DEVICE_HITS=1 asks for
// the device plan; unset, 0, off and no keep the compiled default, which is off.
//
// On every refusal decide() returns kHost with the exact blocker (file:line) named, and the caller keeps
// today's host plan byte for byte.  Only the fully gated final branch returns kDevice, and the eager
// consumer re-gates before it launches (below), so no ungated shape ever reads a plan word.
// The tables are allocated only when the arm is on (load/alloc.cpp), so an unarmed build's memory is today's.
//
// Landed, in the order the blocker demanded it:
//   1. done in C-2a: the mapped plan ring (kPlanRingInts below) and one resident_plan() launch a layer, with the
//      skip word in d_skip_ and the fallback word in the mapped error word.  What a group's plan is checked
//      against is the host's own rule, observed only.
//   2. done in C-2b: moe_card_eager waits the group's skip word after the producer with the device wait
//      the design names ("wait_flag_ge_or(d_skip_ + grp, ring)"), then reads the mapped plan's counts.
//      Eager only (design B3).
//   3. done in C-2: native_mmvq_slots_planned (kernels/native/native_mmvq.cu) loads dst/tok/ptr from the
//      plan word and is switched in for the gate/up ids launch in moe_card_eager, behind the wait block's
//      gates; a refusal keeps that ids launch.
//   4. done in T2-3 (slice 3): native_mmvq_down_planned is switched in for the ids down launch in
//      moe_card_eager after act+quantize, behind the same gates plus gate/up done and !mixed(); a refusal
//      keeps that ids launch.  Host plan construction in moe() stays: C-2c deletes it, owed post-A/B only.
//   5. done in C-2c: hang-proof completion for the armed leg.  The producer appends two marker words after the
//      plan's ent tail (kPlanStampOff/kPlanMarkerOff) and writes them on BOTH dispositions, the refusal one
//      before it returns; the host's producer read is a bounded poll of that marker with a stream health check
//      each iteration, and today's stream sync is kept only as its fallback.  A cap or a stream error raises
//      plan_err, so no consumer is enqueued on an unverified plan.  Unarmed: no marker is written or read.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hyper::qwen4::device_hits {

// Compiled default: off.  The host plan stays the default until a device plan has a same-binary A/B.
inline constexpr bool kDeviceHitsDefault = false;

// Unset returns the compiled default; 0, off and no disarm; any other word arms it.
inline bool parse_armed(const char* value) {
    if (value == nullptr) return kDeviceHitsDefault;
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

// Read once: the first call parses, every later call reads the cached bool.
inline bool armed() {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_VERIFY_DEVICE_HITS"));
    return on;
}

// The device tables this arm needs, in the sizes upstream allocates them:
//   the skip word: 64 bytes, one uint32 a group (verify.cpp:1587); 16 words is the doorbell's own row cap, so a
//   decode window and its draft step both fit one table.  dmalloc() floors an allocation at 256 bytes
//   (runtime/engine.cpp:337), so the VRAM cost is that floor, once.
//   the slot offsets: one entry a slot, copied once (verify.cpp:1588-1591).  This engine already keeps that table
//   as d_slots_ (engine.hpp:1423, allocated at load/alloc.cpp:754, copied at moe.cpp:1621 and :1705), so it is
//   named here and not allocated twice.  Its entries are absolute addresses, so resident_plan() takes it as the
//   offset table with a null cache base.
inline constexpr int kSkipWordBytes = 64;
inline constexpr int kSkipWords = kSkipWordBytes / (int) sizeof(std::uint32_t);
static_assert(kSkipWords == 16, "the skip word is 16 groups: doorbell::kMaxRows rows a window");

// The plan word a device kernel writes, upstream verify.cpp:1284-1291 and device_hits_plan.hpp:44-47: the four
// counts, the group starts, the entry's dst and tok, a pointer a group, start2, and ent (T2 slice 1, at the end).  `cap` is the most entries a
// group holds (window rows x the experts a token routes to: 16 x 8 = 128 here), and the answer is int32 words.
// It sizes the buffer step 1 of the next step allocates; the arithmetic lives here so the kernel, the allocation
// and the test cannot disagree about it.
inline constexpr long long plan_words(long long cap) {
    if (cap < 0) return 0;
    const long long head = 4 + (cap + 1) + cap + cap;   // counts(4) | start(cap+1) | dst(cap) | tok(cap)
    const long long ptr_off = (head + 1) & ~1ll;        // one pad word, then a 64-bit aligned pointer table
    return ptr_off + 4 * cap + (cap + 1) + cap;         // ptr(cap u64) | ptr2(cap u64) | start2(cap+1) | ent(cap)
}

// C-2a: the mapped plan ring one layer's plan is written into (RAW/ref/qwen4-upstream-2026-12-10/
// device-hits-c2-design.md section 2).  kPlanCap is the most entries a group holds, rows_max x top_k =
// card_rows() x n_used_ = 16 x 8 = 128 - the same bound C-1 requires the mixed buffers to grow to, so nothing is
// resized in flight.  One ring holds kSkipWords (16) groups: a layer in flight with slack for a window and its
// draft step, the same count the 64-byte skip word already carries.
//   plan_words(128) = 4 + 129 + 128 + 128 = 389, pad to 390, + 4x128 + 129 + 128(ent) = 1,159 int32 words a group
//                   = 4,636 B a group, and 16 x 1,159 x 4 = 74,176 B a ring of plan words, on top of the 64 B
//                   skip table; C-2c appends its two marker words, so a group holds 1,161 words (4,644 B) and
//                   the ring is 16 x 1,161 x 4 = 74,304 B.
//   Offsets at cap 128, append-at-end: dst 133 | tok 261 | ptr 390 | start2 902 | ent 1031 (unchanged head).
// The arithmetic lives here so the loader, the producer and the test cannot disagree about it.
inline constexpr long long kPlanCap = 128;
inline constexpr int kPlanGroups = kSkipWords;

// C-2c: the completion marker, two words appended AFTER the plan's ent tail, so the plan itself keeps every
// offset byte for byte (dst 133, tok 261, ptr 390, ent 1031 all unchanged).  The producer writes both words on
// BOTH dispositions, and the host's bounded wait reads them in place of a full stream drain.
//   the stamp: this call's ring counter (the producer's own ++plan_ring_ring_, >= 1, one value a call).  A group
//   is reused every kPlanGroups calls, so the stamp is what makes the disposition belong to THIS call: a host
//   that read an older call's word could not mistake it for this one's.  There is no seqtab_gen_ counter in
//   this engine, and the ring already is the generation the wait is for, so the stamp is that counter, not a
//   second one.
//   the disposition: kPlanMarkerOk (the plan word is complete and readable) or kPlanMarkerRefused (the
//   producer refused, no plan is published).  Fixed values; the stamp carries the per-call identity.
inline constexpr long long kPlanStampOff = 1159;    // == plan_words(kPlanCap): the word after ent
inline constexpr long long kPlanMarkerOff = 1160;   // the disposition, written last
inline constexpr long long kPlanMarkerWords = 2;
inline constexpr std::uint32_t kPlanMarkerOk = 1;
inline constexpr std::uint32_t kPlanMarkerRefused = 2;
// The bounded completion wait's iteration cap: a hang bound, never a normal exit.  The producer is one 128-thread
// block (its own comment records ~44 us a call), and one iteration is one cudaStreamQuery, so the cap is orders
// of magnitude the producer's cost; reaching it means the plan is not coming and the sync fallback decides.
inline constexpr int kPlanPollIters = 1 << 13;

inline constexpr long long kPlanWordsPerGroup = plan_words(kPlanCap) + kPlanMarkerWords;
inline constexpr long long kPlanRingInts = (long long) kPlanGroups * kPlanWordsPerGroup;
static_assert(kPlanStampOff == plan_words(kPlanCap), "the stamp is the word after ent: plan_words(128) = 1,159");
static_assert(kPlanMarkerOff == kPlanStampOff + 1, "the disposition follows the stamp, so one fence publishes both");
static_assert(kPlanWordsPerGroup == 1161, "plan_words(128): 389 head, 390 after the pad, plus 512, 129 and ent 128, "
                                          "then the two C-2c marker words");

// What one group's plan looks like at the decision, filled by the loop that already asks where its experts run
// (moe.cpp, right after the router fence).  Stack only: the token path allocates nothing.
struct Facts {
    int rows = 0;               // the call's tokens
    int top_k = 0;              // the experts a token routes to (n_used_)
    int expert_count = 0;       // the layer's experts (n_expert_)
    int resident_experts = 0;   // of those, the ones L.slot[] already holds on the card
    bool slot_table = false;    // d_slots_ exists (engine.hpp:1423)
    bool plan_ring = false;     // the mapped plan ring exists (device_hits::kPlanRingInts, load/alloc.cpp)
    bool all_resident = false;  // all_cached(): no expert of the pass is the CPU's (engine.hpp:864)
    bool published = false;     // the doorbell published this call's picks (moe.cpp:588-644)
    bool windowed = false;      // a verify window is in flight (decode.cpp:859)
    bool recording = false;     // a graph is being captured (graphs.cpp)
    bool block_pass = false;    // a block of guesses (route_block)
};

// Where the group's plan is built.  kHost is today's path; kDevice is the plan this arm asks for.
enum class Plan { kHost, kDevice };

// The boundary itself, named even when it is not crossed, so the code and its test speak of the same place.
struct Decision {
    Plan plan = Plan::kHost;
    const char* host_plan = "";    // where today's plan is built
    const char* device_plan = "";  // what a device plan would write instead
    const char* blocker = "";      // why the plan stays on the host, file:line
};

// The decision.  Every refusal branch returns kHost; `blocker` names the first reason the plan cannot be the
// device's, in the order the work would have to be done.  Only the final gated branch returns kDevice.
inline Decision decide(const Facts& f) {
    Decision d;
    d.host_plan = "the row loop's Cached list and the grouped-slot launches that read it by pointer "
                  "(moe.cpp:765-935, moe.cpp:1090-1301)";
    d.device_plan = "resident_plan() (kernels/verify/verify_kernels.cu:1501) into the plan ring (kPlanRingInts) "
                    "with skip_+grp raised, and wait_flag_ge_or (:1508) in place of the host's fence";
    if (!f.slot_table) {
        // No table, no plan: upstream allocates slot_off_d_ before it plans anything (verify.cpp:1588-1591).
        d.blocker = "no expert slot table on the card (engine.hpp:1423 d_slots_; load/alloc.cpp:754 leaves it "
                    "null when the card had no room for it)";
        return d;
    }
    if (f.all_resident) {
        // The shape upstream calls its all-resident graph (verify.cpp:1522-1548) and refuses device_plan_ for:
        // no expert is the CPU's, so this engine's whole lane already plans the pass on the card with no host
        // plan crossing the bus (moe.cpp:1564-1648).  A second plan would add a launch and save nothing.
        d.blocker = "every routed expert of the pass is resident (engine.hpp:864 all_cached()): the whole lane "
                    "already plans on the card (moe.cpp:1564-1648), upstream's own all-resident refusal "
                    "(verify.cpp:1566)";
        return d;
    }
    if (f.block_pass || f.recording) {
        // A capture replays host pointers; a plan written per call has no consumer inside it.
        d.blocker = "a block pass or a capture: the launches replay host pointers, so a per-call plan has no "
                    "consumer inside them (moe.cpp:1090-1301, mixed_options_ok() moe.cpp:373)";
        return d;
    }
    if (f.published) {
        // The always-publish state, by name: the doorbell holds this call's picks in mapped host memory, so the
        // host's plan is the authoritative one.  Upstream refuses both arms under set_always_publish() for
        // exactly this reason (verify.cpp:1565-1571).
        d.blocker = "the doorbell published this call's picks into mapped host memory (moe.cpp:588-644): the "
                    "host's plan is the authoritative one, the always-publish state upstream refuses a device "
                    "plan under (verify.cpp:1565-1571)";
        return d;
    }
    if (f.windowed) {
        // A window's slots change hands in keep(), so the device table may lag the host's: upstream's stated
        // reason for refusing a device plan next to set_always_publish (verify.cpp:1565).
        d.blocker = "a verify window is in flight (decode.cpp:859 windowed_, keep() decode.cpp:947): its slots "
                    "change hands after the pass, so the device table may lag the host's (verify.cpp:1565)";
        return d;
    }
    if (f.resident_experts < f.expert_count) {
        // Partial residency: the misses are the host pool's list and their rows are the CPU's, so the group's
        // plan is not the device's to make.  Upstream asks for --pcie-frac 0 for the same reason (:1570).
        d.blocker = "partial residency: the misses are the host pool's list and their rows are the CPU's "
                    "(moe.cpp:766-1074), so the group's plan is not the device's to make; upstream's "
                    "device_hits_ asks for --pcie-frac 0 for the same reason (verify.cpp:1570)";
        return d;
    }
    if (!f.plan_ring) {
        // The ring is allocated armed-only at load (load/alloc.cpp, beside d_skip_); with the arm off there is
        // nothing to write into, so a caller that never allocated it keeps the host plan.
        d.blocker = "no mapped plan ring: it is allocated only while the arm is on (load/alloc.cpp, beside "
                    "d_skip_), so resident_plan() has no output and wait_flag_ge_or() no flag";
        return d;
    }
    // Fully resident shape past every refusal above: the one shape this arm exists for, and the gated
    // device path.  This is the ONLY branch that returns kDevice.  The consumer in moe_card_eager takes
    // it only behind its own gates (armed, ring present, produced this call, plan_err==0, parity_bad==0)
    // and only on a planned launch that did not refuse; any refusal keeps the ids launch below it.
    d.plan = Plan::kDevice;
    d.blocker = "device plan taken at the gated eager consumer (moe.cpp moe_card_eager: wait_flag_ge_or after "
                "device_hits_produce, then native_mmvq_slots_planned on the plan-ring group); any gate or "
                "planned-launch refusal keeps the host/native_mmvq_ids launch below it byte for byte";
    return d;
}

}  // namespace hyper::qwen4::device_hits
