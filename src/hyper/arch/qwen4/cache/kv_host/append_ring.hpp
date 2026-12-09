// src/hyper/arch/qwen4/cache/kv_host/append_ring.hpp - the deferred KV append's bookkeeping.
//
// Why this exists.  A decode token used to wait on a host synchronisation for every attention
// layer: the store packs the token's row into the device stage, copies it once to pinned host
// memory, and synchronises the stream before append() can write it into the authoritative host
// arena (model/attend_store.cpp, kv_store_host - the "host KV staging" sync).  That wait is on the
// token's own critical path, and the token cannot proceed until the host has read bytes the card
// itself just wrote.
//
// The ring moves the append off that path.  The card writes the row into a bounded ring of rows
// that stays on the card; the attention reads the row from the ring (through the slab, or by
// filling the slab row from the ring); and the host appends the same row to its arena on its own
// schedule, one call later, when the copy it needs has long completed.  The ring is bounded and a
// row leaves it as soon as the host has taken it, so this is not a second resident copy of the KV.
//
// The exactness rule is the whole point of the type.  A row may be read from the ring only when
// this ring is the one that wrote it:
//   - a window is a contiguous run of positions [base, produced) of one sequence and one layer;
//   - the producer publishes a run only when it continues the window (pos == produced), so a gap
//     (a draft rollback, a batched head whose rows are not contiguous) is never patched over;
//   - every slot carries the absolute position and the generation it was published in, and a
//     lookup refuses a slot whose generation is not the window's current one, so a stale slot can
//     never be read as a live row;
//   - a consumed row (already appended to the arena) is no longer in the ring: it comes from the
//     host tier, and row() answers -1 for it.
// When the window is full, or the call's rows do not continue it, the caller takes the blocking
// append it took before.  This type only decides; it owns no bytes, touches no device and
// allocates nothing after open().
#ifndef KV_HOST_APPEND_RING_HPP
#define KV_HOST_APPEND_RING_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace hyper {
namespace kv_host {

// Rows the ring holds a layer.  A decode token writes one row a layer and an MTP step a few, so
// eight covers every per-token call, two tokens of slack included; a prompt chunk is larger and
// takes the blocking append, which it amortises over thousands of rows anyway.
inline constexpr int kAppendRingRows = 8;

class AppendRing {
public:
    // layers: independent windows (one per attention layer).  rows: the ring rows a layer.
    void open(int layers, int rows) {
        close();
        if (layers <= 0 || rows <= 0) return;
        layers_ = layers;
        rows_ = rows;
        win_.assign(static_cast<std::size_t>(layers), Win{});
        row_gen_.assign(static_cast<std::size_t>(layers) * static_cast<std::size_t>(rows), 0u);
        row_pos_.assign(static_cast<std::size_t>(layers) * static_cast<std::size_t>(rows), -1);
    }

    void close() {
        layers_ = 0;
        rows_ = 0;
        win_.clear();
        row_gen_.clear();
        row_pos_.clear();
        fallbacks_ = 0;
    }

    bool on() const { return layers_ > 0 && rows_ > 0; }
    int layers() const { return layers_; }
    int rows() const { return rows_; }

    // May this call's n rows at [pos, pos+n) be left in the ring instead of appended now?  True
    // only when the ring is the one that holds this layer's pending run: the window is empty or
    // continues at pos, the sequence is the window's, and the run fits.
    bool can_defer(int layer, int seq, int64_t pos, int n) const {
        if (!on() || layer < 0 || layer >= layers_ || n <= 0 || n > rows_) return false;
        const Win& w = win_[static_cast<std::size_t>(layer)];
        if (pending(layer) != 0) return false;                  // the caller flushes first
        if (w.seq >= 0 && w.seq != seq) return false;           // one sequence a window
        if (pos != w.produced) return false;                    // only a contiguous run: never a gap
        return static_cast<int>(w.produced - w.base) + n <= rows_;
    }

    // Record the n rows the card has written at [pos, pos+n) as produced.  Call after the store is
    // issued, never before can_defer() said yes.
    void publish(int layer, int seq, int64_t pos, int n) {
        if (!on() || layer < 0 || layer >= layers_ || n <= 0) return;
        Win& w = win_[static_cast<std::size_t>(layer)];
        w.seq = seq;
        for (int i = 0; i < n; ++i) {
            const int64_t p = pos + i;
            const int idx = static_cast<int>(p - w.base);
            if (idx < 0 || idx >= rows_) continue;
            row_gen_[slot(layer, idx)] = w.gen;
            row_pos_[slot(layer, idx)] = p;
        }
        w.produced = pos + n;
    }

    // The ring row that holds `pos`, or -1.  -1 means the caller must take the row from the host
    // tier (already appended) or, when the position is still pending, fall back to the blocking
    // append - never read a slot that is not this window's.
    int row(int layer, int seq, int64_t pos) const {
        if (!on() || layer < 0 || layer >= layers_) return -1;
        const Win& w = win_[static_cast<std::size_t>(layer)];
        if (w.seq != seq) return -1;
        if (pos < w.base + w.appended || pos >= w.produced) return -1;
        const int idx = static_cast<int>(pos - w.base);
        if (idx < 0 || idx >= rows_) return -1;
        const std::size_t sl = slot(layer, idx);
        if (row_pos_[sl] != pos || row_gen_[sl] != w.gen) return -1;   // a stale slot: refused
        return idx;
    }

    // Rows written and not yet appended, and where each of them lies.
    int pending(int layer) const {
        if (!on() || layer < 0 || layer >= layers_) return 0;
        const Win& w = win_[static_cast<std::size_t>(layer)];
        return static_cast<int>(w.produced - w.base - w.appended);
    }
    int64_t pending_pos(int layer, int i) const {
        const Win& w = win_[static_cast<std::size_t>(layer)];
        return w.base + w.appended + i;
    }
    int pending_row(int layer, int i) const { return i; }
    int seq(int layer) const { return win_[static_cast<std::size_t>(layer)].seq; }
    int64_t produced(int layer) const { return win_[static_cast<std::size_t>(layer)].produced; }
    uint32_t generation(int layer) const { return win_[static_cast<std::size_t>(layer)].gen; }

    // One row the host has appended to the arena: it leaves the ring.
    void consumed(int layer, int n) {
        if (!on() || layer < 0 || layer >= layers_ || n <= 0) return;
        Win& w = win_[static_cast<std::size_t>(layer)];
        const int64_t room = w.produced - w.base - w.appended;
        if (static_cast<int64_t>(n) > room) n = static_cast<int>(room);
        w.appended += n;
    }

    // A new window: the card's next run starts at row 0 and every slot of the old one is stale.
    // Called with the pending rows appended; a reset while rows are still pending is refused,
    // because those rows would never reach the arena.  pos is where the next run will start.
    void reset(int layer, int64_t pos) {
        if (!on() || layer < 0 || layer >= layers_) return;
        if (pending(layer) != 0) return;
        rebase(layer, win_[static_cast<std::size_t>(layer)].seq, pos);
    }

    // The same, naming the sequence the next run belongs to.  Forced: this is the blocking
    // append's own bookkeeping, and that append has already written every pending row.
    void sync(int layer, int seq, int64_t pos) {
        if (!on() || layer < 0 || layer >= layers_) return;
        rebase(layer, seq, pos);
    }

    // The window no longer describes a contiguous run (a batched head appended scattered rows).
    // Nothing may be deferred until a sync() names the next run: produced is set below zero.
    void forget(int layer) {
        if (!on() || layer < 0 || layer >= layers_) return;
        Win& w = win_[static_cast<std::size_t>(layer)];
        ++w.gen;
        w.base = 0;
        w.produced = -1;
        w.appended = 0;
        w.seq = -1;
    }

    // The slot's generation, for the test that pins the guard: after a reset the slot keeps the
    // old generation while the window's is new, and row() refuses it.
    uint32_t slot_generation(int layer, int idx) const {
        if (!on() || layer < 0 || layer >= layers_ || idx < 0 || idx >= rows_) return 0;
        return row_gen_[slot(layer, idx)];
    }

    int fallbacks() const { return fallbacks_; }
    void note_fallback() { ++fallbacks_; }

    // HYPER_QWEN4_KV_ASYNC: on unless an explicit off word, because the ring is the default path
    // for the host tier.  =0 (or off/no) takes the blocking append byte for byte.
    static bool parse_armed(const char* value) {
        if (value == nullptr || *value == '\0') return true;
        if (std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "off") == 0) return false;
        if (std::strcmp(value, "no") == 0) return false;
        return true;
    }
    // Read once: the arm cannot change under a run, and a store call must not read the environment.
    static bool armed() {
        static const bool on = parse_armed(std::getenv("HYPER_QWEN4_KV_ASYNC"));
        return on;
    }

private:
    struct Win {
        int seq = -1;
        int64_t base = 0;      // the position of ring row 0
        int64_t produced = 0;  // one past the last row the card wrote
        int64_t appended = 0;  // rows of this window the host has appended
        uint32_t gen = 0;      // the window's generation; a slot from another one is refused
    };
    std::size_t slot(int layer, int idx) const {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(rows_) +
               static_cast<std::size_t>(idx);
    }
    // One place that moves the window, so the generation always moves with it.
    void rebase(int layer, int seq, int64_t pos) {
        Win& w = win_[static_cast<std::size_t>(layer)];
        ++w.gen;
        w.base = pos;
        w.produced = pos;
        w.appended = 0;
        w.seq = seq;
    }
    int layers_ = 0;
    int rows_ = 0;
    std::vector<Win> win_;
    std::vector<uint32_t> row_gen_;  // layers * rows: the generation each slot was published in
    std::vector<int64_t> row_pos_;   // layers * rows: the position each slot holds, -1 empty
    int fallbacks_ = 0;
};

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_APPEND_RING_HPP
