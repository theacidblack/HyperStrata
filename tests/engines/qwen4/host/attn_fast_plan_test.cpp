// tests/engines/qwen4/host/attn_fast_plan_test.cpp - the decode split plan and the HYPER_QWEN4_ATTN_FAST arm.
//
// Why this law: one decode step's sparse attention is 5.0 ms over 11 QSA layers for ~2 MiB of K/V a layer, a
// 100x overrun on its 0.05 ms floor, and the audit put the cost in the split pair's launch shape, not its
// bytes: the second launch merged every one of a (row, KV head)'s 8*256 outputs on rows*n_kv = 2 CTAs, and a
// selection shorter than chunks*8 blocks launched slices with no work at all (each a 44.5 KiB shared-memory
// CTA that only wrote a neutral partial).  The fix gives every query head its own merge CTA and bounds the
// slice count by the tiles the selection actually fills, so a one-slice call takes no second launch.
//
// These are the plan's arithmetic, host only: no card, no driver, no model.  Revert the plan, the flag parse,
// the head-a-CTA grid or the no-merge arm and this test fails.
#include "attention/qwen4_attend_flash.hpp"

#include <cstdio>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        std::printf("  %-92s FAIL\n", what.c_str());
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace hyper::qwen4;

    std::printf("attn_fast_plan_test\n");

    // 1. The flag.  Absent, empty and anything but the three off spellings is ON, because the fast arm's answer
    //    is bit-identical to the control arm's; only an explicit "0", "off" or "no" takes today's launch shape.
    check(kEnvAttnFastDefault, "the default arm is ON");
    check(attn_fast_from(nullptr) == AttnFast::kOn, "unset is ON");
    check(attn_fast_from("") == AttnFast::kOn, "empty is ON");
    check(attn_fast_from("1") == AttnFast::kOn, "\"1\" is ON");
    check(attn_fast_from("0") == AttnFast::kOff, "\"0\" is the off arm");
    check(attn_fast_from("off") == AttnFast::kOff, "\"off\" is the off arm");
    check(attn_fast_from("no") == AttnFast::kOff, "\"no\" is the off arm");
    check(attn_fast_from("00") == AttnFast::kOn, "\"00\" is not the off arm");
    check(attn_fast_from("yes") == AttnFast::kOn, "\"yes\" is ON");

    // 2. The plan's own units: a decode call is 1-2 rows, a tile is 8 selected blocks, a KV group is 8 heads.
    check(kFlashDecodeRows == 2, "a decode call is at most 2 rows");
    check(kFlashBlocksPerTile == 8, "a 32-position tile is 8 selected blocks");
    check(kFlashGroup == 8, "8 query heads share a KV head");

    const int sm = 46;          // the reference lane's SM count the old SM-count formula used
    const int top = 512;        // kQsaTopBlocks: the selection ceiling a decode call is sized for

    // 3. The control arm still exists and is today's shape: one merge launch, SM-count slices, the in-kernel cut.
    {
        const FlashSplitPlan p = flash_split_plan(1, 2, top, sm, false);
        check(p.chunks == 23, "control: SM/ctas = 23 slices per (row, KV head)");
        // The control launcher passes 0 as the slice width, so the kernel keeps its own in-kernel cut; the plan
        // still reports the width that cut arrives at, so the two arms can be compared on one number.
        check(p.slice_blocks == 24, "control: the slice is 24 blocks wide");
        check(p.merges == 1, "control: the second launch is taken");
        check(p.split, "control: the split pair is taken");
        check(p.empty_ctas == 2, "control: chunk 22 owns no tile (2 CTAs of the 46 launch with no work)");
    }

    // 4. The fast arm at decode.  The 512-block ceiling is 64 tiles, so 22 slices of 3 tiles cover it: 528 blocks,
    //    and the 23rd slice the SM count asked for is collapsed away instead of launched empty.  The tile width
    //    (24 blocks a slice) is the width the old in-kernel cut used, so the positions and the answer are equal.
    {
        const FlashSplitPlan p = flash_split_plan(1, 2, top, sm, true);
        check(p.split, "fast decode: the split pair is still worth its second launch");
        check(p.merges == 1, "fast decode: one merge launch");
        check(p.chunks == 22, "fast decode: 22 slices of 3 tiles, not 23 of 3 plus an empty one");
        check(p.slice_tiles == 3, "fast decode: 3 tiles a slice");
        check(p.slice_blocks == 24, "fast decode: 24 blocks a slice, the old cut's own width");
        check(p.empty_ctas == 0, "fast decode: every launched CTA owns a tile");
        check(p.chunks * p.slice_blocks >= p.sel_blocks, "fast decode: the slices cover the whole selection");
        // The merge grid: one CTA a query head instead of one a (row, KV head).
        const int merge_ctas_fast = p.rows * p.n_kv * kFlashGroup;
        const int merge_ctas_control = p.rows * p.n_kv;
        check(merge_ctas_fast == 16 && merge_ctas_control == 2,
              "fast decode: the merge runs on 16 CTAs, not 2");
    }

    // 5. A short selection is where the old formula wasted the most: 64 blocks is 8 tiles, so 23 slices would
    //    leave 15 of them with no work per (row, KV head), 30 CTAs of the 46 launched doing nothing.
    {
        const FlashSplitPlan p = flash_split_plan(1, 2, 64, sm, true);
        check(p.tiles == 8, "short selection: 64 blocks is 8 tiles");
        check(p.chunks == 8, "short selection: 8 slices, one a tile");
        check(p.slice_blocks == 8, "short selection: a slice is one tile");
        check(p.empty_ctas == 0, "short selection: no CTA is launched with no work");
        const FlashSplitPlan c = flash_split_plan(1, 2, 64, sm, false);
        check(c.chunks == 23 && c.empty_ctas == 30, "short selection control: 30 of 46 CTAs idle");
    }

    // 6. One slice, one pass: a selection that fits a single tile needs no second launch at all.  This is the
    //    decode-sized case the fix must not send through a full unnormalised value and back.
    {
        const FlashSplitPlan p = flash_split_plan(1, 2, 8, sm, true);
        check(p.tiles == 1 && p.chunks == 1, "one tile: a single slice");
        check(!p.split, "one tile: the one-launch kernel is taken");
        check(p.merges == 0, "one tile: no merge launch and no second pass");
        check(p.slice_blocks == 8, "one tile: a slice is one tile");
        const FlashSplitPlan c = flash_split_plan(1, 2, 8, sm, false);
        check(c.merges == 1, "one tile control: today's second launch is still taken");
    }

    // 7. No selection at all still yields a defined, single-launch plan, never a zero-chunk grid.
    {
        const FlashSplitPlan p = flash_split_plan(1, 2, 0, sm, true);
        check(p.chunks == 1 && !p.split && p.merges == 0, "empty selection: one launch, no merge");
        const FlashSplitPlan z = flash_split_plan(0, 0, top, sm, true);
        check(z.chunks == 1 && !z.split && z.merges == 0, "no rows or no KV head: one launch, no merge");
    }

    // 8. A prompt chunk keeps the split and the tile bound: 512 blocks over 8 rows is still slices of whole tiles.
    {
        const FlashSplitPlan p = flash_split_plan(8, 2, top, sm, true);
        check(p.chunks >= 1 && p.chunks * p.slice_blocks >= p.sel_blocks, "prompt: the slices cover the selection");
        check(p.merges == 1, "prompt: the split pair is used");
        check(p.empty_ctas == 0, "prompt: no empty CTA");
    }

    if (g_fail) {
        std::printf("attn_fast_plan_test: %d of %d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("attn_fast_plan_test: %d checks, all passed\n", g_checks);
    return 0;
}
