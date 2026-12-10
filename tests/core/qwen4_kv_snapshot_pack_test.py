"""tests/core/qwen4_kv_snapshot_pack_test.py - R4 slices 1-2: the lossless KV snapshot pack.

Arm HYPER_QWEN4_KV_SNAPSHOT_PACK (off by default, exact word "1" only).  On, a saved row carries each
pooled indexer row at resident-effective density - one share (pooled_row / ratio) a token, the shares
of one block concatenating in token order to the pooled row - instead of reserving a whole pooled row
a token.  At the shipped shape that drops 54 B/layer/token of zero pooled padding: the saved row goes
7,920 -> 7,326 B/tok (594 B/tok across 11 layers) while the resident format is unchanged and a load
expands the shares back into the resident pooled rows.  Off is today's snapshot byte for byte: every
packed branch sits behind the one arm bool and the unpacked bodies are untouched.

The stride stays constant, which is what lets the existing sites carry the packed row unchanged: the
conversation store sizes pieces and refuses mismatched headers by row_bytes(), the engine wrapper
offsets the next card by n * card_row_bytes(), and the session binding hashes row_bytes().  Parking
was the one site that could not carry an arbitrary subrange, so R4 slice 2 (design: pick (c), boundary
park) gives the engine a snapshot quantum: Qwen4 reports 4 while the arm is armed and 1 otherwise.
park() then ends at the last checkpoint that is also a quantum boundary and starts at the saved edge
rounded down to one, so no block is split across two blobs; a range that is empty, or a conversation
with no boundary checkpoint, is not parked (today's false answer).  Unpacked, the quantum is 1 and
park()'s body is today's byte for byte.  The Python simulation below replays the C++ slice layout and
proves both halves: whole-conversation pieces and boundary blobs round-trip bit for bit on every
completed block, and the old two-blob mid-block park sequence is unrepresentable.

What is pinned here: the arm and its off default, the 7,920 -> 7,326 arithmetic, the packed branches,
the untouched unpacked bodies behind the arm, the host-tier refusal kept, the round-trip caller sites,
the snapshot quantum and park's boundary rounding, the --defaults / --help registration.  Source-shape
plus a host simulation, no card and no model.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"

# The slice layout, replayed host-side exactly as attend_store.cpp does it (pooled row 8, ratio 4,
# share 2 in the simulation; the byte arithmetic at the reference shape is pinned separately below).
RATIO = 4
POOLED = 8
SHARE = POOLED // RATIO


def orig_pooled(n_blocks: int) -> list[bytes]:
    return [bytes((b * 37 + i * 11 + 3) % 256 for i in range(POOLED)) for b in range(n_blocks)]


def pack_piece(rows: list[bytes], first: int, n: int, resident_len: int) -> bytes:
    plane = bytearray(n * SHARE)
    for i in range(n):
        t = first + i
        b = t // RATIO
        if (b + 1) * RATIO <= resident_len:  # packed_pool_block_valid
            s = t % RATIO
            plane[i * SHARE:(i + 1) * SHARE] = rows[b][s * SHARE:(s + 1) * SHARE]
    return bytes(plane)


def load_piece(resident: list[bytearray], plane: bytes, frm: int, count: int, first: int, n: int) -> None:
    if n <= 0:
        return
    b_lo, b_hi = first // RATIO, (first + n - 1) // RATIO
    t_lo = max(frm, b_lo * RATIO)
    t_hi = min(frm + count, (b_hi + 1) * RATIO)
    for t in range(t_lo, t_hi):
        b = t // RATIO
        s = t % RATIO
        off = (t - frm) * SHARE
        resident[b][s * SHARE:(s + 1) * SHARE] = plane[off:off + SHARE]


def main() -> int:
    s = Suite("qwen4_kv_snapshot_pack")
    layout = (SRC / "model/qwen4_layout.hpp").read_text(encoding="utf-8")
    store = (SRC / "model/attend_store.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")
    session = (SRC / "runtime/cli/session.cpp").read_text(encoding="utf-8")
    kv = (SRC / "runtime/engine/kv.cpp").read_text(encoding="utf-8")
    conv = (SRC / "cache/conversations.hpp").read_text(encoding="utf-8")
    eng = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    qhpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    qsa = (SRC / "attention/qwen4_qsa.hpp").read_text(encoding="utf-8")

    # --- the arm: exact word "1" only, off by default, read once in attend_store.
    s.has(layout, "inline bool kv_snapshot_pack_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\\0'; }",
          "only the exact word 1 arms the pack; unset/0/empty keep today's snapshot")
    s.has(store, "static const bool on = qwen4::kv_snapshot_pack_armed(std::getenv(\"HYPER_QWEN4_KV_SNAPSHOT_PACK\"));",
          "attend_store reads the arm once, by its own name")
    s.has(defaults, "inline constexpr bool kEnvKvSnapshotPackDefault = false;",
          "the compiled default is off")
    s.has(defaults, "return default_on_off(qwen4::kv_snapshot_pack_armed(nullptr));",
          "the --defaults row prints the helper's own answer for unset, not a copy")

    # --- the arithmetic at the shipped shape (11 attention blocks, block 40 included).
    kv_per_layer = 2 * ((2 * 256) // 2 + 2 * (256 // 32) * 2)          # q4_0 K+V, attend_store.cpp
    kv_row = 11 * kv_per_layer
    unpacked = kv_row + 11 * (72 + 72)                                  # raw + a whole pooled row a layer
    packed = kv_row + 11 * (72 + 72 // 4)                               # raw + one pooled share a layer
    s.eq(kv_per_layer, 576, "q4_0 KV is 576 B/tok/layer")
    s.eq(kv_row, 6336, "q4_0 KV is 6,336 B/tok over 11 layers")
    s.eq(unpacked, 7920, "today's saved row is 7,920 B/tok")
    s.eq(packed, 7326, "the packed saved row is 7,326 B/tok, the resident-effective density")
    s.eq(unpacked - packed, 594, "the pack drops exactly the 594 B/tok of pooled padding")
    s.eq((unpacked - packed) // 11, 54, "54 B/layer/token: 72 pooled reserved against 18 resident-effective")
    s.has(store, "6,336 + 11 * (72 + 18) = 7,326 B/tok at the shipped shape",
          "the sizing site states the arithmetic it implements")
    s.has(layout, "inline int64_t indexer_packed_share(int64_t pooled_row, int ratio) {",
          "the share rule lives in the layout header beside IndexerRows")
    s.has(layout, "return share < 0 ? -1 : g.raw_row + share;",
          "a packed indexer row is the raw row plus one share, or refused (-1)")
    s.has(layout, "inline bool packed_pool_block_valid(int64_t block, int64_t ratio, int64_t pos) {",
          "the completed-block rule is the layout header's, shared by save and test")

    # --- card_row_bytes: the packed stride branches here and nowhere else counts sizes.
    s.has(store, "if (kv_snapshot_pack_on()) {", "card_row_bytes branches on the arm")
    s.has(store, "return (size_t) ((int64_t) kv + packed_idx);", "the packed stride is kv plus the packed indexer sum")
    s.has(store, "return (size_t) qwen4::indexer_state_row_bytes((int64_t) kv, idx_layers, idx);",
          "the unpacked stride is the old return, verbatim")
    s.check(store.index("return (size_t) ((int64_t) kv + packed_idx);")
            < store.index("return (size_t) qwen4::indexer_state_row_bytes((int64_t) kv, idx_layers, idx);"),
            "off falls through the packed branch to today's return untouched")
    s.eq(store.count("HYPER_QWEN4_KV_SNAPSHOT_PACK=1 refused by name: a saved indexer "), 3,
         "an indivisible pooled row is refused by name at the sizer, the save and the load")
    s.has(store, "\"layer's pooled row is not divisible by its compress ratio, so no \"",
          "the refusal names why no constant packed stride exists there")

    # --- the host KV tier refusal is kept, by name, on both card paths (a packed row cannot ride it).
    s.eq(store.count("HYPER_KV_HOST (the host KV tier) addresses the KV by block, not by "), 2,
         "save and load still refuse the card-row path under the host tier, pack or no pack")

    # --- save: shares in token order out of one resident copy; raw plane unchanged; off body intact.
    s.has(store, "std::vector<uint8_t> plane((size_t) n * (size_t) share, 0);",
          "the packed pooled plane is n shares, zeroed (incomplete blocks stay zero, as today)")
    s.has(store, "if (qwen4::packed_pool_block_valid(b, ratio, pos()))",
          "a share is taken only from a pooled row completed in the resident cache")
    s.has(store, "dst += raw_n + plane.size();", "the packed save advances by raw plane plus share plane")
    save_at = store.index("uint8_t* Qwen4::save_indexer_rows")
    s.check(save_at < store.index("if (kv_snapshot_pack_on()) {", save_at)
            < store.index("std::memset(dst + raw_n, 0, pool_n);", save_at),
            "the packed save branch precedes, and does not touch, the unpacked save body")
    s.has(store, "std::memset(dst + raw_n, 0, pool_n);",
          "off, the pooled reservation is still zeroed exactly as today (byte-identical off path)")

    # --- load: shares expand back over the resident rows; off body intact.
    s.has(store, "const size_t piece_bytes = (size_t) count * ((size_t) g.raw_row + (size_t) share);",
          "a packed piece is count packed rows a layer, the constant stride the store expects")
    s.has(store, "const int64_t t_lo = std::max<int64_t>(from, b_lo * ratio);",
          "the load gathers shares from the whole saved piece, not only the requested range")
    s.has(store, "src + (size_t) count * (size_t) g.raw_row + (size_t) (t - from) * (size_t) share,",
          "a token's share sits at its token offset in the packed pooled plane")
    load_at = store.index("const uint8_t* Qwen4::load_indexer_rows")
    s.check(load_at < store.index("if (kv_snapshot_pack_on()) {", load_at)
            < store.index('throw std::logic_error("load indexer: a requested block is outside the saved piece");', load_at),
            "the packed load branch precedes, and does not touch, the unpacked load body")

    # --- the round-trip sites that carry the constant stride unchanged.
    s.has(kv, "if (next_) next_->save_rows(first, n, dst + (size_t) n * card_row_bytes());",
          "the wrapper's next-card offset reads card_row_bytes(), so the packed stride flows through kv.cpp unchanged")
    s.has(kv, "if (next_) next_->load_rows(src + (size_t) count * card_row_bytes(), from, count, first, n);",
          "the load wrapper offsets by the same packed stride")
    s.has(conv, "return n == 0 ? 0 : sizeof(Saved) + n * 4 + marks_saved(s) * (8 + e_.state_bytes()) + n * e_.row_bytes();",
          "the store sizes a saved conversation by row_bytes(), packed or not")
    s.has(conv, "if (head.row_bytes != row || head.state_bytes != state || head.tokens == 0 ||",
          "the store still refuses a header whose row stride differs - a packed file under an unpacked run is refused, never misread")
    s.eq(conv.count("e_.load_rows(buf.get(), first, m, first, m);") + conv.count("e_.load_rows(r.blob->data(), r.first, r.count, a, b - a);"),
         3, "restore loads pieces in order and from_pinned/enter load blobs in order - the sequential loads the shares rely on")

    # --- session binding: row already carries the stride; the arm is named only when on (off binds as before).
    s.has(session, 'b.u64("row", engine.row_bytes());', "the binding hashes the row stride")
    s.has(session, 'if (hyper::qwen4::kv_snapshot_pack_armed(std::getenv("HYPER_QWEN4_KV_SNAPSHOT_PACK")))',
          "the binding names the arm by its own read")
    s.has(session, 'b.u64("kv-snapshot-pack", 1);', "an armed run binds the pack explicitly")
    s.check(session.index('b.u64("row", engine.row_bytes());')
            < session.index('b.u64("kv-snapshot-pack", 1);')
            < session.index('b.u64("state", engine.state_bytes());'),
            "the pack field sits between row and state, and exists only when armed: off is byte-identical")

    # --- the snapshot quantum: one Engine virtual, Qwen4's number, read from the pack arm the file already owns.
    s.has(eng, "virtual size_t snapshot_quantum() const { return 1; }",
          "Engine's snapshot quantum defaults to 1, so every other path is unchanged")
    s.check(eng.index("virtual int indexer_basis() const { return 0; }")
            < eng.index("virtual size_t snapshot_quantum() const { return 1; }"),
            "the quantum sits beside indexer_basis, public because the conversation store reads it")
    s.has(qhpp, "size_t snapshot_quantum() const override;", "Qwen4 declares the override")
    s.has(store, "size_t Qwen4::snapshot_quantum() const { return kv_snapshot_pack_on() ? (size_t) qwen4::kQsaRatio : 1; }",
          "Qwen4 answers 4 while the pack is armed and 1 otherwise, beside the packed row code")
    s.has(qsa, "inline constexpr int kQsaRatio = 4;", "the quantum is the indexer's block ratio, 4")
    s.eq(store.count('std::getenv("HYPER_QWEN4_KV_SNAPSHOT_PACK")'), 1,
         "the pack arm is still read exactly once in attend_store; the quantum reuses that bool")
    s.eq(conv.count("HYPER_QWEN4_KV_SNAPSHOT_PACK"), 0,
         "the conversation store no longer reads the pack arm: park asks the engine instead")

    # --- park: the refusal is lifted; a packed blob's ends round to a snapshot-quantum boundary.
    s.check("park refused under" not in conv,
            "the old park refusal by name is gone: a packed conversation parks on a boundary")
    s.has(conv, "const int64_t q = (int64_t) e_.snapshot_quantum();",
          "park asks the engine's quantum, so conversations.hpp needs no arch constant")
    s.has(conv, "if (s.marks[k].pos % q == 0) { end = s.marks[k].pos; break; }",
          "end' is the largest checkpoint that is also a quantum boundary")
    s.has(conv, "from -= from % q;",
          "from' is the saved edge rounded down to a boundary (the overlap writes identical bytes)")
    s.has(conv, "if (end < 0 || end < floor || from >= end) {",
          "no boundary checkpoint, a boundary below branch's floor, or an empty range is today's false answer")
    s.has(conv, "bool park(size_t keep, int64_t floor = -1) {",
          "the floor defaults to none, so every other park caller is unchanged")
    s.has(conv, "if (!park(slots_.size(), at)) return false;",
          "branch passes its copy point as park's floor: a blob that cannot carry rows/state at `at` is refused before any cut")
    s.has(conv, "a packed blob ends on a snapshot-quantum boundary and none is left to save",
          "the skipped line names the boundary rule, not a silent skip")
    s.check(conv.index("if (q > 1) {") < conv.index("from -= from % q;") < conv.index("cut(s, end);"),
            "the rounding runs before any slot is cut, and only in the packed branch")
    s.check(conv.index("if (end < 0 || end < floor || from >= end) {") < conv.index("cut(s, end);"),
            "the false answer comes before cut(), before any slot is changed")
    s.eq(conv.count("from >= end"), 1, "only the packed branch can answer false for an empty range")

    # --- unpacked: q == 1 skips the rounding and keeps today's body statement for statement.
    s.has(conv, "if (o_.park_mib < 1 || o_.park_slots < 1 || s.marks.empty() || s.marks.back().pos < o_.park_min) return false;",
          "the guard is byte-for-byte today's")
    s.has(conv, "const size_t bytes = (size_t) (end - from) * e_.row_bytes();",
          "the blob size is still (end - from) * row_bytes, packed or not")
    s.has(conv, "e_.save_rows(from, end - from, b->data());",
          "the same save_rows call writes the blob")
    s.has(conv, "if (!fit(0, keep)) return false;",
          "the post-park fit and the ordinary false answers are untouched")
    s.has(conv, "if (!cur().seq.empty() && park(slots_.size())) cur_ = take(cur_);",
          "resume/leave still drop the slot on a false park, as before")
    s.has(conv, "if (cur().seq.empty() || !park(i)) slots_[cur_] = Slot{};",
          "enter still clears the slot on a false park, as before")
    park_at = conv.index("bool park(size_t keep, int64_t floor = -1) {")
    s.check(park_at < conv.index("e_.save_rows(from, end - from, b->data());", park_at),
            "the boundary rounding precedes the blob save_rows it rounds for")

    # --- registration: every arm the binary reads is printed.
    s.has(defaults, '{"kv-snapshot-pack", default_kv_snapshot_pack,', "the arm has a --defaults row")
    s.has(defaults, "HYPER_QWEN4_KV_SNAPSHOT_PACK=1 saves conversation rows at the resident-effective indexer density",
          "the --defaults row says what the arm does and that it drops the padding")
    s.has(main_cpp, "  HYPER_QWEN4_KV_SNAPSHOT_PACK off: =1 saves conversation rows without the pooled",
          "the --help line names the arm and its off default")
    s.has(main_cpp, "7,326 B/tok at the defaults against", "the --help line states the packed stride")

    # --- the layout, replayed: whole-conversation pieces round-trip; the park sequence cannot.
    rows = orig_pooled(4)                       # blocks 0..3; a 13-token conversation completes 0..2
    resident = [bytearray(POOLED) for _ in range(4)]
    pieces = [(0, 5), (5, 4), (9, 4)]           # [first, first+n) pieces: cuts at 5 and 9, both mid-block
    for first, m in pieces:
        load_piece(resident, pack_piece(rows, first, m, 13), first, m, first, m)
    for b in range(3):
        s.eq(bytes(resident[b]), rows[b],
             f"whole-save pieces reconstruct completed pooled block {b} bit for bit")
    s.eq(bytes(resident[3]), bytes(POOLED),
         "the trailing incomplete block's shares are zero, as today's save zeroes its reservation")

    resident = [bytearray(POOLED) for _ in range(4)]
    load_piece(resident, pack_piece(rows, 3, 4, 13), 3, 4, 5, 2)   # subrange [5,7) of a piece from 3
    s.eq(bytes(resident[1][:3 * SHARE]), rows[1][:3 * SHARE],
         "a mid-block subrange load gathers the block's shares that lie in the piece (tokens 4,5,6), even before the requested range")
    s.eq(bytes(resident[1][3 * SHARE:]), bytes(SHARE),
         "the slice whose token (7) is in neither the piece nor the range keeps resident bytes (zero here) - the sequential-load invariant")

    # The old slice-1 counterexample: blob [0,6) written at resident length 6 (block 1 incomplete, its
    # shares zeroed), blob [6,12) written at length 12 (block 1 complete).  Sequential loads cannot rebuild
    # block 1: tokens 4-5 were saved before the pooled row existed.  This blob pair is now unrepresentable
    # at a quantum of 4 (6 is not a boundary), which is what the boundary park buys.
    resident = [bytearray(POOLED) for _ in range(4)]
    load_piece(resident, pack_piece(rows, 0, 6, 6), 0, 6, 0, 6)
    load_piece(resident, pack_piece(rows, 6, 6, 12), 6, 6, 6, 6)
    s.eq(bytes(resident[0]), rows[0], "the old counterexample still reconstructs the block completed in blob 1")
    s.check(bytes(resident[1]) != rows[1],
            "PROOF: a blob stanza ending mid-block (6) does not round-trip - tokens 4-5 were saved before its pooled row existed")
    s.check(6 % RATIO != 0,
            "a blob end at 6 is mid-block, so the quantum-4 boundary park can never write it: the counterexample's input is unrepresentable")

    # The boundary law from cache/conversations.hpp, replayed: end' is the largest checkpoint on a boundary,
    # from' is the saved edge rounded down, and an empty range or no boundary checkpoint is false.
    def boundary_end(marks: list[int], q: int) -> int:
        end_ = -1
        for p in reversed(marks):
            if p % q == 0:
                end_ = p
                break
        return end_

    s.eq(boundary_end([0, 4, 6], RATIO), 4,
         "a mid-block last checkpoint (6) rounds DOWN to the boundary checkpoint below it (4)")
    s.eq(boundary_end([0, 4, 8], RATIO), 8, "the largest boundary checkpoint at or below the conversation's end wins")
    s.eq(boundary_end([1, 2, 3], RATIO), -1, "no boundary checkpoint: park answers false (not parked)")
    s.eq(5 - 5 % RATIO, 4, "from' rounds the saved edge at 5 down to 4; the q-1 overlap writes identical bytes")
    s.check(4 >= boundary_end([0, 4, 6], RATIO),
            "an empty range (from' >= end') answers false: the boundary park saves nothing there")
    s.check(boundary_end([4, 12], RATIO) - (5 - 5 % RATIO) > 0,
            "a range with a boundary checkpoint is saved: from' < end'")
    s.check(boundary_end([0, 4, 6], RATIO) < 5,
            "branch's floor: a copy point at 5 has no boundary at or above it below the conversation end, so park is refused before any cut")
    s.check(boundary_end([0, 4, 8], RATIO) >= 8,
            "a copy point the boundary reaches (8) still parks: the copy keeps its rows and its checkpoint")

    # Boundary blobs [0,4), [4,8), [8,12) plus the trailing incomplete block: every complete block round-trips.
    resident = [bytearray(POOLED) for _ in range(4)]
    for first in (0, 4, 8):
        load_piece(resident, pack_piece(rows, first, 4, 12), first, 4, first, 4)
    for b in range(3):
        s.eq(bytes(resident[b]), rows[b],
             f"boundary blob [{4 * b},{4 * (b + 1)}) reconstructs completed pooled block {b} bit for bit")
    s.eq(bytes(resident[3]), bytes(POOLED),
         "the trailing incomplete block stays zero across boundary blobs, as the save writes it")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
