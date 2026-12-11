// src/hyper/arch/inkling2/cache/kv_host/page_table.hpp - the host KV tier's residency bookkeeping.
// Copy of qwen35's's page_table, tailored for Inkling2's slot-indexed dense ring (claim_ring below);
// duplication over sharing (AGENTS.md).
//
// The KV has three physical tiers: VRAM (a small hot slab of slots), host RAM (authoritative for a
// block that is not in the slab) and NVMe (last resort, only for blocks that will not be used soon).
// A block that has never been seen is Missing.  This class tracks where each block lives and owns
// the VRAM slot pool.  It answers the two questions a later copy stage acts on, and nothing else:
// which selected blocks are already hot, and which slot an absent one may claim.  It never copies,
// never touches a device and never allocates after construction.
//
// The block -> Res state is the authority.  A slot pool entry is the VRAM detail of that state: a
// block is a VRAM hit only when its Res is Vram AND a slot holds it.  A block in Ram is a host hit;
// one in Nvme is a cold hit; a Missing block is a miss.
//
// The dangerous answers are these, so the rules below are the whole point of the type:
//   - a block this call has touched is never handed out as a victim;
//   - an eviction is deterministic, so the same state always picks the same slot;
//   - a selection larger than the slab still reports every block, counting the ones it could not
//     place as overflow, so the caller reads them from host directly and never gets a wrong answer.
//
// The replacement policy is CLOCK with a recorded epoch: a slot's ref bit buys exactly one pass
// (end_call clears it), and among evictable slots the oldest epoch wins, ties by slot index.
//
// A block is keyed by (sequence, block), not by block alone.  Concurrent sequences sit at the same
// positions, so a block-only key would map two sequences to one state row and one slab slot and both
// would be corrupted.  The table stores the sequence's state in one array indexed seq * max_blocks +
// block, so sequence s and t never share a row.  The VRAM slot pool stays one physical pool shared by
// all sequences, and each slot records which (sequence, block) it holds.  With one sequence (seq 0)
// the index is seq * max_blocks + block = block and every row, slot order and eviction order is what a
// block-only key gave before: a single-sequence build is indistinguishable from the old tree.
#ifndef KV_HOST_PAGE_TABLE_HPP
#define KV_HOST_PAGE_TABLE_HPP

#include <cstddef>
#include <vector>

namespace hyper {
namespace kv_host {

// Where a block's authoritative bytes live.
enum class Res { Vram = 0, Ram = 1, Nvme = 2, Missing = 3 };

// One VRAM hot-slab slot and the logical block it currently holds.
struct Slot {
    int block = -1;                // logical block id, -1 = empty slot
    int seq = -1;                  // the sequence that owns `block`, -1 = empty slot
    unsigned long long epoch = 0;  // the call number it was last touched
    bool ref = false;              // CLOCK reference bit: set on use, cleared when given a second chance
};

// Per-block residency state, indexed by dense block id.
struct BlockState {
    Res res = Res::Missing;
    int slot = -1;                 // VRAM slot index while resident in the slab, else -1
    unsigned long long epoch = 0;  // the call number it was last touched
    unsigned int visits = 0;       // how many calls have touched it
};

class PageTable {
public:
    // slots: how many blocks the VRAM hot slab holds (>= 1).  max_blocks: the dense block id space
    // (ids in [0, max_blocks)).  seqs: how many sequences have their own state rows (>= 1, default 1
    // keeps the old single-sequence shape and size).  All memory is taken here and never again.
    PageTable(int slots, int max_blocks, int seqs = 1);

    void reset();

    // The blocks of `seq` this call selected (from QSA).  Scores each distinct block by where it lives
    // and records its epoch.  Returns the VRAM hits (Res::Vram and held in a slot).  A block in Ram is a
    // host hit, one in Nvme a cold hit, a Missing one a miss.  Absent blocks are NOT loaded here; a
    // later stage copies them.  Duplicate ids count once, and a second call with the same epoch does
    // not recount.  All methods below take the sequence last, defaulting to 0.
    int begin_call(const int* blocks, int n, unsigned long long epoch, int seq = 0);

    // For a miss, claim a VRAM slot for this (sequence, block): returns the slot index, or -1 when the
    // slab is full AND every slot is in use this call (caller then counts an overflow and reads from
    // host directly, never a wrong answer).  Never evicts a block marked in use this call.  This does
    // NOT change the block's Res: the caller copies the bytes and then calls set_residence(Vram).  An
    // evicted block loses its slab copy, so its Res falls back to Ram (host bytes still exist).
    int claim(int block, unsigned long long epoch, int seq = 0);

    // Mark a block's resident slot as in use this call (so CLOCK cannot evict it).
    void mark_in_use(int block, int seq = 0);

    // Inkling2 ring claim (blueprint §6): take slot `want` for `block`, evicting its holder,
    // unless the holder is in use this call or pinned (then -1, counted overflow: the caller
    // refuses the chunk rather than answering from the wrong slot). Returns `want` on success.
    // Res is unchanged, exactly as claim(): the caller copies, then set_residence(Vram).
    int claim_ring(int block, int want, unsigned long long epoch, int seq = 0);

    // Fresh-write placement (Inkling2 store path): claim_ring plus Res::Vram in one step. A block
    // the store just wrote into its ring slot IS resident - there is no later copy for this call
    // to race - so the two-step claim-then-set_residence can never leave a VRAM slot reading as
    // Missing and trigger a spurious gather over live rows. Eviction rules are claim_ring's.
    int place_ring(int block, int want, unsigned long long epoch, int seq = 0);

    // --- K1 slice 2: the pin hold --------------------------------------------------------------
    // in_use_ dies with the call (begin_call and end_call both clear it), so a slot resolve() named
    // for row r is unprotected the moment resolve() returns: row r+1's resolve may evict it while
    // row r's attention has not run yet.  A pin is that protection, kept OUTSIDE the call window:
    //   - begin_call() and end_call() never touch a pin, so a pin taken by row r's resolve survives
    //     row r+1's begin_call/claim/end_call;
    //   - victim() never returns a pinned slot, so claim() cannot hand row r's slot to another block
    //     and fill_block_rows() cannot remap row r's positions onto it (the exact corruption the
    //     async-ahead gather would cause);
    //   - the pin is reference counted, because two rows of one chunk may name the same block.  A
    //     caller pins the blocks it resolved and unpins exactly that list; pin/unpin are symmetric
    //     and a block with no slot is a no-op on both sides.
    // A pin is per (sequence, block) like every other row here, and each sequence owns its own table
    // built on its own slab quota, so a pin can only protect a slot inside its own sequence's range
    // and can never keep another sequence from evicting its own block.  This is the invariant that
    // lets the gather move to a second stream (slice 3) without touching the allocation policy.
    // set_residence() refuses to free a pinned slot: an explicit demotion cannot invalidate a hold.
    // pin() returns the slot it pinned, or -1 when the block holds none.
    int pin(int block, int seq = 0);
    // One pin released.  Decrements only when the block holds a slot and its count is above zero, so
    // an unbalanced unpin is a no-op, never an underflow.
    void unpin(int block, int seq = 0);
    // The pin count of a raw slot index, for the tests and for a caller that holds slots rather than
    // blocks.  Out of range is 0.
    int pinned(int slot) const;

    // End of call: clear in-use marks, apply the CLOCK second chance (a slot whose ref bit is set has
    // it cleared; a slot whose ref bit is clear becomes evictable, oldest epoch first).  Pins are
    // NOT cleared here: that is the whole point of the hold (see pin()).
    void end_call();

    // O(1) duplicate detection for one call's selection.  begin_call() took the selection and
    // resolve() walks it again; each pass calls new_pass() to start a fresh tick, then first_seen()
    // answers true for the first sight of a (seq, block) in that pass.  The old check compared
    // every id against all earlier ids, which is quadratic in the selection (513 ids, twice a row
    // a layer) and was a host cost on the host-KV prefill path.  An id outside the table is never
    // stamped; its callers keep their own duplicate rule for it.
    void new_pass();
    bool first_seen(int block, int seq = 0);

    // Host-side residency, independent of the VRAM slot pool.
    Res residence(int block, int seq = 0) const;       // Res::Missing when the id is out of range
    void set_residence(int block, Res r, int seq = 0); // the caller moves a block after a copy; out of range is a no-op

    bool resident(int block, int seq = 0) const;  // holds a VRAM slot (any Res); the caller sets Res::Vram after the copy
    int slot_of(int block, int seq = 0) const;    // -1 when it holds no slot
    int block_at(int slot) const;    // -1 when empty or out of range

    int hits() const;       // Res::Vram in a slot
    int host_hits() const;  // Res::Ram
    int cold_hits() const;  // Res::Nvme
    int misses() const;     // Res::Missing
    int evictions() const;
    int overflow() const;
    int slots() const;
    int max_blocks() const;
    int seqs() const;
    int occupied() const;   // slots currently holding a block

    // Deterministic victim choice for the next eviction: lowest (epoch, then slot index).
    // Never returns an in-use slot; returns -1 when none is evictable.
    //
    // Fairness across sequences is NOT partitioned: the victim is the globally oldest slot, so a
    // sequence that keeps claiming can evict every other sequence's blocks once their epochs are
    // older.  That is the same "one hot stream wins the slab" behaviour the single-sequence tier had
    // between blocks, now across sequences.  Splitting it would need a per-sequence slab quota and is
    // a policy change, so it is left as-is and named here rather than made worse silently.
    int victim() const;

private:
    // State row for (sequence, block): one array, sequence-major.  With seqs_ == 1 this is exactly
    // block, so the single-sequence shape and bytes are unchanged.
    std::size_t at(int block, int seq) const {
        return static_cast<std::size_t>(seq) * static_cast<std::size_t>(max_blocks_) +
               static_cast<std::size_t>(block);
    }
    int slots_;
    int max_blocks_;
    int seqs_;
    int occupied_;
    std::vector<BlockState> block_;
    std::vector<Slot> slot_;
    std::vector<unsigned char> in_use_;  // this call's pins, kept out of Slot to keep Slot as declared
    // K1 slice 2: the pin hold, one count a slot.  It is NOT cleared by begin_call()/end_call():
    // that is what lets a slot resolved for row r stay out of row r+1's victim choice.  See pin().
    std::vector<unsigned int> pin_;
    // The duplicate pass: seen_ holds, for each (seq, block), the tick of the last pass that visited
    // it.  tick_ is advanced by new_pass(); a match is a duplicate.  tick_ wrapping only makes one
    // stale tick read as a duplicate; it wraps after 4,294,967,295 passes, so the reset it triggers
    // is unreachable in a run and costs nothing.
    std::vector<unsigned int> seen_;
    unsigned int tick_ = 0;
    int hits_;
    int host_hits_;
    int cold_hits_;
    int misses_;
    int evictions_;
    int overflow_;
    unsigned long long began_epoch_;
    bool begun_;
};

// Pure policy, no state change: what a block becomes when it is pushed down a tier.
// Vram -> Ram, Ram -> Nvme, Nvme -> Nvme (idempotent).  Missing has nothing to demote and stays.
inline Res next_demotion(Res r) {
    switch (r) {
        case Res::Vram: return Res::Ram;
        case Res::Ram: return Res::Nvme;
        case Res::Nvme: return Res::Nvme;
        default: return Res::Missing;
    }
}

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_PAGE_TABLE_HPP
