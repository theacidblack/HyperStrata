// src/hyper/arch/qwen4/cache/kv_host/draft_ring.cpp - the drafter's own KV region.
//
// Pure bookkeeping over an absolute row counter.  The ring is a window [base_, end_) of at most
// blocks * rows_per_block rows; advancing past the window drops the oldest block, and rolling
// back moves the head toward the marker.  No KV byte is read or written here.
#include "draft_ring.hpp"

namespace hyper {
namespace kv_host {

DraftRing::DraftRing(int blocks, int rows_per_block)
    : blocks_(blocks < 0 ? 0 : blocks), rows_per_block_(rows_per_block < 0 ? 0 : rows_per_block) {}

bool DraftRing::on() const { return blocks_ > 0 && rows_per_block_ > 0; }

int DraftRing::blocks() const { return blocks_; }
int DraftRing::rows_per_block() const { return rows_per_block_; }

int64_t DraftRing::capacity_rows() const {
    return static_cast<int64_t>(blocks_) * static_cast<int64_t>(rows_per_block_);
}

void DraftRing::begin() {
    mark_ = end_;
    pass_rows_ = 0;
}

int DraftRing::advance() {
    if (!on()) return -1;

    // The new row would land on top of the oldest block: give that block up first.  Draft rows
    // are speculative, so an old one is the right thing to lose, and advance never has to fail.
    if (end_ - base_ >= capacity_rows()) base_ += rows_per_block_;

    const int block = static_cast<int>((end_ / rows_per_block_) % blocks_);
    ++end_;
    ++pass_rows_;
    return block;
}

bool DraftRing::rollback(int rows, std::string& err) {
    if (rows < 0 || rows > pass_rows_) {
        ++refusals_;
        err = "draft_ring_over_rollback: more rows than this pass wrote";
        return false;
    }
    end_ -= rows;
    pass_rows_ -= rows;
    // A wrapped ring may already have dropped the rows a large rollback would return to; the
    // live window can never be empty below the oldest block the ring still holds.
    if (base_ > end_) base_ = end_;
    err.clear();
    return true;
}

int DraftRing::rows_written() const { return pass_rows_; }

int64_t DraftRing::live_rows() const { return end_ - base_; }

int DraftRing::live_blocks() const {
    const int64_t rows = live_rows();
    if (rows <= 0 || rows_per_block_ <= 0) return 0;
    const int64_t whole = (rows + rows_per_block_ - 1) / rows_per_block_;  // a partial last block counts
    return whole > blocks_ ? blocks_ : static_cast<int>(whole);
}

int64_t DraftRing::marker() const { return mark_; }
int64_t DraftRing::write_pos() const { return end_; }

int DraftRing::refusals() const { return refusals_; }

void DraftRing::reset() {
    base_ = 0;
    end_ = 0;
    mark_ = 0;
    pass_rows_ = 0;
    refusals_ = 0;
}

}  // namespace kv_host
}  // namespace hyper
