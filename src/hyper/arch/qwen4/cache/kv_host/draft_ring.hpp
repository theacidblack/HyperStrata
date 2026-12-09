// src/hyper/arch/qwen4/cache/kv_host/draft_ring.hpp - the drafter's own KV region.
//
// The MTP drafter proposes a short run of rows ahead of the trunk.  Those rows go into a KV
// region of their own, a fixed ring of blocks, never into the trunk's blocks.  When the trunk
// rejects a draft row, the ring rolls those rows back; because the ring is a separate region by
// construction, a rejected draft row cannot touch a kept row.  That separation is the whole
// reason this type exists - a rollback that overlapped the main KV would silently drop a kept
// token and answer wrongly.
//
// The ring is bookkeeping only: it owns no KV bytes and touches no device.  A ring row lives at
// a block id this type hands out; a later stage writes the bytes at that block.
//
// Rules the type keeps:
//   - begin() sets the marker at the current write head and clears the pass count;
//   - advance() appends one row and reports the block it lands in, wrapping at the end;
//   - a full ring overwrites its oldest block before the new row lands, so it never refuses a
//     live row (the oldest draft rows were the least likely to be accepted);
//   - rollback(rows) drops exactly `rows` rows of this pass, never past the marker;
//   - rollback past the rows written this pass is refused by name and changes nothing;
//   - live_blocks() counts the blocks holding a live row, including a partially filled last one.
#ifndef KV_HOST_DRAFT_RING_HPP
#define KV_HOST_DRAFT_RING_HPP

#include <cstdint>
#include <string>

namespace hyper {
namespace kv_host {

class DraftRing {
public:
    // blocks: how many blocks the ring holds (0 makes it off).  rows_per_block: the rows one
    // block holds (0 makes it off).  No bytes are allocated; the ids are the ring's own.
    DraftRing(int blocks, int rows_per_block);

    bool on() const;
    int blocks() const;
    int rows_per_block() const;
    int64_t capacity_rows() const;  // blocks * rows_per_block

    // Start a draft pass at the current write head.  The marker becomes the floor a rollback of
    // this pass can reach, and the pass row count starts at 0.
    void begin();

    // Append one row.  Returns the block id (0..blocks()-1) the row lands in, or -1 when the
    // ring is off.  A full ring drops its oldest block first, so advance never fails.
    int advance();

    // Drop `rows` rows written since begin().  false and err = "draft_ring_over_rollback" when
    // rows is negative or larger than the rows this pass wrote; the ring is unchanged.  On
    // success the write head moves back by exactly `rows`, never below the marker.
    bool rollback(int rows, std::string& err);

    int rows_written() const;  // rows written since begin()
    int64_t live_rows() const;  // rows the ring still holds
    int live_blocks() const;    // distinct blocks holding a live row, partial last block included
    int64_t marker() const;     // absolute row index of the pass marker
    int64_t write_pos() const;  // absolute row index of the next row to write

    int refusals() const;  // rollbacks refused, so a caller can see a bad draft did not apply
    void reset();          // forget every row, the marker and the counters

private:
    int blocks_;
    int rows_per_block_;
    int64_t base_ = 0;       // absolute row index of the oldest live row
    int64_t end_ = 0;        // absolute row index of the next row to write
    int64_t mark_ = 0;       // absolute row index of the last begin()
    int pass_rows_ = 0;      // rows written since the last begin()
    int refusals_ = 0;
};

}  // namespace kv_host
}  // namespace hyper

#endif  // KV_HOST_DRAFT_RING_HPP
