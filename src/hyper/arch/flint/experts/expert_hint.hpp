// src/hyper/arch/flint/experts/expert_hint.hpp
//
// The expert cache wants two things it cannot see from one token: which experts are usually picked together, so
// partners can share a slot or a page, and which experts are likely next, so they can be uploaded before they are
// asked for.  This table learns both from the router's own output.  It is a hint and nothing more: no answer, no
// token, no score depends on it.  A wrong hint costs a load that was not needed or a slot that is not ideal.
//
// It is never read on the decode path.  observe() may be called per routed token per layer, but partners() and
// next() are meant for slot fill, swap and idle time only, and decay() for the end of a request or a pass.
//
// What it needs from the caller:
//   - The model's layers and experts per layer, once, at construction.
//   - The chosen expert ids for each routed token, per layer, through observe().
//   - Callers must call reset() when a request's stream ends, so that one request's last token is not counted as
//     the predecessor of the next request's first token.
//   - Calls on one instance must be serialized (see the threading rule below).
//
// What it costs:
//   - observe(): at most n(n-1)/2 pair updates (28 at n=8) plus one ring write.  A few hundred scalar
//     operations in the worst case; each pair update scans kPartners=4 slots.  No allocation, no exceptions,
//     no I/O.
//   - partners(): copies and sorts at most 4 slots.
//   - next(): one scan of the layer's 32-entry ring; the working set is at most 32 * 8 candidates (1 KiB of
//     stack).  This is the most expensive call and it is still idle-time cheap.
//   - decay(): O(table), 16,384 rows by 4 slots, once per pass.
//
// Memory is fixed at construction and never grows.  With kMaxExpertsTotal = 16,384 and kMaxLayers = 64:
//   rows     16,384 * 16 B = 262,144 B
//   ring        64 * 32 * 20 B =  40,960 B
//   bases       65 * 2 B =            130 B
//   heads       64 * 2 B =            128 B
//   layers                        4 B, plus 2 B tail padding
//   total                       303,368 B = 296.3 KiB
// All of it is one object; the caller sizes it once by constructing one.
//
// Threading rule: there is no lock inside.  One instance may be used from any thread, but no two calls may
// overlap, and a reader must not run while observe() or decay() runs.  The caller serializes: for example, one
// loader thread owns the table at fill, swap and idle time, and observe() calls from several worker threads are
// collected and applied by that thread.  This keeps the hot loop branch-light and the layout compact.
//
// Aging: partner counts are 16-bit and saturate.  decay(written) halves every positive count once per 4096
// observations the caller says were written since the last call (steps capped at 15).  Halving rounds up, so a
// partner with any count keeps at least 1 and is never dropped by a single decay call.  Stale partners fall
// behind and are displaced by the min-slot rule in bump().  The next() window is a bounded ring of the last 32
// observations per layer, so it ages by itself; no separate counters are stored for it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

class ExpertHint {
public:
    static constexpr int kMaxLayers = 64;          ///< at most 64 MoE layers
    static constexpr int kMaxExpertsTotal = 16384; ///< at most 16,384 experts across all layers (64 x 256)
    static constexpr int kMaxN = 8;                ///< at most 8 experts routed per token per layer
    static constexpr int kPartners = 4;            ///< partners remembered per expert
    static constexpr int kRing = 32;               ///< observations remembered per layer for next()
    static constexpr int kHalfLife = 4096;         ///< observations that halve a partner count
    static constexpr int kMaxDecaySteps = 15;      ///< guard for one very large decay()

    /// An empty table.  Every call is a no-op until init() runs.
    ExpertHint() noexcept = default;

    /// `counts[l]`: the experts in layer l, at most kMaxExpertsTotal in all and at most kMaxLayers layers.
    /// An out-of-range shape leaves the table empty rather than throwing.  Ids passed to observe() are local to
    /// their layer, so id e of layer l lives in row base[l] + e.
    ExpertHint(int layers, const uint16_t* counts) noexcept { init(layers, counts); }

    /// The same shape for every layer.
    ExpertHint(int layers, int experts_per_layer) noexcept {
        uint16_t counts[kMaxLayers];
        for (int l = 0; l < kMaxLayers; ++l) counts[l] = (uint16_t)experts_per_layer;
        init(layers, counts);
    }

    ExpertHint(const ExpertHint&) = delete;
    ExpertHint& operator=(const ExpertHint&) = delete;

    /// sets the shape; a bad shape leaves the table empty.  Not for use while another call is running.
    void init(int layers, const uint16_t* counts) noexcept {
        layers_ = 0;
        std::memset(base_, 0, sizeof base_);
        std::memset(head_, 0, sizeof head_);
        std::memset(rows_, 0, sizeof rows_);
        std::memset(ring_, 0, sizeof ring_);
        if (!counts || layers <= 0 || layers > kMaxLayers) return;
        uint32_t sum = 0;
        for (int l = 0; l < layers; ++l) {
            base_[l] = (uint16_t)sum;
            sum += counts[l];
            if (sum > (uint32_t)kMaxExpertsTotal) return;
        }
        base_[layers] = (uint16_t)sum;
        layers_ = layers;
    }

    int layers() const noexcept { return layers_; }
    int experts(int layer) const noexcept {
        return (unsigned)layer < (unsigned)layers_ ? base_[layer + 1] - base_[layer] : 0;
    }
    static constexpr size_t size_bytes() noexcept { return sizeof(ExpertHint); }

    /// One routed token, on one layer: the chosen expert ids, n <= kMaxN.  Extra ids, unknown ids and duplicates
    /// are ignored.  Cost is at most n(n-1)/2 pair updates and one ring write.
    void observe(int layer, const uint16_t* picked, int n) noexcept {
        if ((unsigned)layer >= (unsigned)layers_ || !picked || n <= 0) return;
        if (n > kMaxN) n = kMaxN;
        const int cnt = experts(layer);
        const int row0 = base_[layer];
        // compact into a local, bound-checked, duplicate-free set
        uint16_t ids[kMaxN];
        int m = 0;
        for (int i = 0; i < n; ++i) {
            const uint16_t e = picked[i];
            if (e >= cnt) continue;
            bool dup = false;
            for (int j = 0; j < m; ++j) dup = dup || ids[j] == e;
            if (!dup) ids[m++] = e;
        }
        if (m == 0) return;
        // partners: each pair counts both ways
        for (int i = 0; i < m; ++i) {
            for (int j = i + 1; j < m; ++j) {
                bump(rows_[row0 + ids[i]].slot, ids[j]);
                bump(rows_[row0 + ids[j]].slot, ids[i]);
            }
        }
        // next: append to the layer's ring
        if (!next_on_) return;   // the predictor that reads it is off: do not write what nothing will read
        uint16_t serial = (uint16_t)(head_[layer] + 1);
        if (serial == 0) {
            // 16-bit serial wrapped: restart this layer's ring at 1 so that 0 keeps meaning "empty"
            std::memset(ring_[layer], 0, sizeof ring_[layer]);
            serial = 1;
        }
        head_[layer] = serial;
        RingEntry& r = ring_[layer][serial % kRing];
        r.serial = serial;
        r.n = (uint8_t)m;
        for (int i = 0; i < m; ++i) r.ids[i] = ids[i];
    }

    /// Up to k experts that most often share a token with e in this layer, e excluded.  Ties: higher count, then
    /// lower id.  Returns how many were written.
    int partners(int layer, uint16_t e, uint16_t* out, int k) const noexcept {
        if ((unsigned)layer >= (unsigned)layers_ || !out || k <= 0) return 0;
        if (e >= experts(layer)) return 0;
        Slot tmp[kPartners];
        int m = 0;
        for (int i = 0; i < kPartners; ++i) {
            const Slot& s = rows_[base_[layer] + e].slot[i];
            if (s.count != 0) tmp[m++] = s;
        }
        sort_slots(tmp, m);
        if (k > m) k = m;
        for (int i = 0; i < k; ++i) out[i] = tmp[i].id;
        return k;
    }

    /// Up to k experts most often routed in this layer in the tokens that followed a token routing e, e
    /// excluded.  Read from the bounded ring of the last kRing observations of the layer, so it ages with the
    /// stream and costs no counters.  Ties: higher count, then lower id.  Returns how many were written.
    int next(int layer, uint16_t e, uint16_t* out, int k) const noexcept {
        if ((unsigned)layer >= (unsigned)layers_ || !out || k <= 0) return 0;
        if (e >= experts(layer)) return 0;
        Slot acc[kRing * kMaxN] = {};   // 1 KiB, idle time only
        int used = 0;
        const RingEntry* ring = ring_[layer];
        for (int i = 0; i < kRing; ++i) {
            const RingEntry& r = ring[i];
            if (r.serial == 0 || !holds(r, e)) continue;
            const uint16_t want = (uint16_t)(r.serial + 1);
            if (want == 0) continue;                       // wrapped; treat as the end of a stream
            const RingEntry& f = ring[want % kRing];
            if (f.serial != want) continue;                // the following token is not in the ring
            for (int j = 0; j < f.n; ++j) {
                const uint16_t other = f.ids[j];
                if (other == e) continue;
                int p = 0;
                while (p < used && acc[p].id != other) ++p;
                if (p == used) {
                    if (used == kRing * kMaxN) continue;
                    acc[used].id = other;
                    acc[used].count = 1;
                    ++used;
                } else if (acc[p].count != 0xFFFF) {
                    ++acc[p].count;
                }
            }
        }
        sort_slots(acc, used);
        if (k > used) k = used;
        for (int i = 0; i < k; ++i) out[i] = acc[i].id;
        return k;
    }

    /// Ages the partner counts to follow the current workload.  `written`: observations since the last decay;
    /// every kHalfLife of them halves a count, rounding up, so no partner goes to zero in one call.  O(table)
    /// when a step runs, and amortized O(table / kHalfLife) per observation otherwise.
    void decay(int written) noexcept {
        if (written <= 0) return;
        int steps = written / kHalfLife;
        if (steps <= 0) return;
        if (steps > kMaxDecaySteps) steps = kMaxDecaySteps;
        for (int r = 0; r < kMaxExpertsTotal; ++r) {
            for (int i = 0; i < kPartners; ++i) {
                uint16_t& c = rows_[r].slot[i].count;
                for (int s = 0; s < steps; ++s) {
                    if (c <= 1) break;
                    c = (uint16_t)(c - (c >> 1));   // ceil(c / 2), never 0
                }
            }
        }
    }

    /// Ends the stream for this layer: forgets the ring, keeps the partner counts.  Call at a request boundary.
    void reset(int layer) noexcept {
        if ((unsigned)layer >= (unsigned)layers_) return;
        head_[layer] = 0;
        std::memset(ring_[layer], 0, sizeof ring_[layer]);
    }
    void reset() noexcept {
        for (int l = 0; l < layers_; ++l) reset(l);
    }

    /// Whether observe() also records the order stream that next() reads.  The engine reads it only when its
    /// cross-token predictor is on; with the predictor off (the default) the ring would be written on every routed
    /// token of every layer and never read, so it is left alone.  partners() keeps working either way, and next()
    /// returns nothing while this is off.  The size of the table does not depend on it.
    void set_next(bool on) noexcept { next_on_ = on; }
    bool next_enabled() const noexcept { return next_on_; }

    /// Diagnostic only: the stored count of `other` beside e, 0 when absent.
    uint16_t partner_count(int layer, uint16_t e, uint16_t other) const noexcept {
        if ((unsigned)layer >= (unsigned)layers_) return 0;
        if (e >= experts(layer) || other >= experts(layer)) return 0;
        const Slot* s = rows_[base_[layer] + e].slot;
        for (int i = 0; i < kPartners; ++i) {
            if (s[i].count != 0 && s[i].id == other) return s[i].count;
        }
        return 0;
    }

    /// A dependency-free check of partners, next, decay and bounds.  true when every case holds.
    static bool self_test() noexcept {
        ExpertHint h(3, 8);
        if (h.layers() != 3 || h.experts(0) != 8 || h.experts(3) != 0) return false;

        // three tokens in layer 0: {1,2,3}, {1,4}, {2,4}
        const uint16_t t1[] = {1, 2, 3};
        const uint16_t t2[] = {1, 4};
        const uint16_t t3[] = {2, 4};
        h.observe(0, t1, 3);
        h.observe(0, t2, 2);
        h.observe(0, t3, 2);

        uint16_t out[8] = {};
        if (h.partners(0, 1, out, 4) != 3) return false;
        if (out[0] != 2 || out[1] != 3 || out[2] != 4) return false;   // equal counts: lower id first
        if (h.partners(0, 1, out, 2) != 2 || out[0] != 2 || out[1] != 3) return false;
        if (h.partners(0, 2, out, 2) != 2 || out[0] != 1 || out[1] != 3) return false;
        if (h.partner_count(0, 1, 1) != 0) return false;               // e is never its own partner

        // next from the ring: after 1 came {1,4} then {2,4}
        if (h.next(0, 1, out, 2) != 2 || out[0] != 4 || out[1] != 2) return false;
        if (h.next(0, 2, out, 2) != 2 || out[0] != 1 || out[1] != 4) return false;
        if (h.next(0, 4, out, 2) != 1 || out[0] != 2) return false;
        if (h.next(0, 7, out, 2) != 0) return false;                   // never routed

        // layers are separate, and out-of-range arguments are harmless
        if (h.partners(1, 1, out, 4) != 0) return false;
        if (h.partners(9, 1, out, 4) != 0) return false;
        if (h.next(9, 1, out, 4) != 0) return false;
        h.observe(9, t1, 3);
        h.observe(0, nullptr, 3);
        h.observe(0, t1, -1);
        if (h.partners(0, 0, nullptr, 4) != 0) return false;

        // duplicate ids, unknown ids and a long list clamp safely
        const uint16_t messy[] = {5, 5, 6, 200, 6, 7, 9, 10, 11, 12};
        h.observe(0, messy, 10);                                       // n > kMaxN: clamped to 8
        if (h.partner_count(0, 5, 5) != 0) return false;
        if (h.partner_count(0, 6, 200) != 0) return false;             // 200 dropped
        if (h.partner_count(0, 5, 6) != 1) return false;               // 5 and 6 both present, counted once
        if (h.partner_count(0, 5, 2) != 0) return false;               // 2 was left out by the clamp

        // decay halves and never drops a partner in one call
        if (h.partner_count(0, 1, 2) != 1) return false;
        h.decay(ExpertHint::kHalfLife);
        if (h.partner_count(0, 1, 2) != 1) return false;               // ceil(1/2) stays 1
        h.decay(0);
        h.decay(-5);

        // exact aging on a fresh table: 8 -> 4 -> 2
        ExpertHint g(1, 8);
        const uint16_t pair[] = {1, 2};
        for (int i = 0; i < 8; ++i) g.observe(0, pair, 2);
        if (g.partner_count(0, 1, 2) != 8) return false;
        g.decay(ExpertHint::kHalfLife);
        if (g.partner_count(0, 1, 2) != 4) return false;
        g.decay(ExpertHint::kHalfLife);
        if (g.partner_count(0, 1, 2) != 2) return false;
        if (g.partners(0, 1, out, 4) != 1 || out[0] != 2) return false;

        // saturation and the 16-bit serial wrap after a long run
        ExpertHint s(1, 8);
        for (int i = 0; i < 70000; ++i) s.observe(0, pair, 2);
        if (s.partner_count(0, 1, 2) != 0xFFFF) return false;
        if (s.partner_count(0, 2, 1) != 0xFFFF) return false;
        const uint16_t pair2[] = {2, 3};
        s.observe(0, pair2, 2);
        if (s.next(0, 1, out, 1) != 1 || out[0] != 2) return false;

        // reset forgets the ring but keeps partners
        s.reset(0);
        if (s.next(0, 2, out, 4) != 0) return false;
        if (s.partner_count(0, 1, 2) != 0xFFFF) return false;

        // a bad shape leaves an empty table that ignores every call
        const uint16_t big[4] = {6000, 6000, 6000, 6000};
        ExpertHint bad(4, big);
        if (bad.layers() != 0) return false;
        bad.observe(0, pair, 2);
        if (bad.partners(0, 1, out, 4) != 0) return false;
        bad.decay(ExpertHint::kHalfLife);

        return true;
    }

private:
    struct Slot {
        uint16_t id;
        uint16_t count;
    };
    struct Row {
        Slot slot[kPartners];
    };
    struct RingEntry {
        uint16_t serial;          // 0: empty
        uint8_t n;
        uint8_t pad;
        uint16_t ids[kMaxN];
    };

    static void sort_slots(Slot* a, int n) noexcept {
        for (int i = 1; i < n; ++i) {
            const Slot v = a[i];
            int j = i;
            while (j > 0 && (a[j - 1].count < v.count || (a[j - 1].count == v.count && a[j - 1].id > v.id))) {
                a[j] = a[j - 1];
                --j;
            }
            a[j] = v;
        }
    }

    // Count `other` beside one expert in one row.  A known partner gains one.  An unknown one takes the empty
    // slot, or the weakest slot when its count is 1.  Otherwise the weakest slot loses one, so a stable partner
    // survives a stream of one-off partners.
    static void bump(Slot* s, uint16_t other) noexcept {
        for (int i = 0; i < kPartners; ++i) {
            if (s[i].count != 0 && s[i].id == other) {
                if (s[i].count != 0xFFFF) ++s[i].count;
                return;
            }
        }
        int m = 0;
        for (int i = 1; i < kPartners; ++i) {
            if (s[i].count < s[m].count) m = i;
        }
        if (s[m].count <= 1) {
            s[m].id = other;
            s[m].count = 1;
        } else {
            --s[m].count;
        }
    }

    static bool holds(const RingEntry& r, uint16_t e) noexcept {
        for (int i = 0; i < r.n; ++i) {
            if (r.ids[i] == e) return true;
        }
        return false;
    }

    Row rows_[kMaxExpertsTotal] = {};
    RingEntry ring_[kMaxLayers][kRing] = {};
    uint16_t base_[kMaxLayers + 1] = {};
    uint16_t head_[kMaxLayers] = {};
    bool next_on_ = true;              ///< observe() records the order stream next() reads (set_next())
    int layers_ = 0;
};

static_assert(sizeof(uint16_t) == 2, "16-bit counts");
// The pieces, so a layout change is noticed before a run rather than after one.
static_assert(sizeof(ExpertHint) == 303368,
              "expert hint size changed: 16384*16 rows + 64*32*20 ring + 65*2 bases + 64*2 heads + 4 layers, "
              "the next-stream switch living in the tail padding");

}  // namespace strata::poly
