// src/core/window_budget_test.cpp - the shared arithmetic a speculative window is sized and restored by.  Host
// only: no card, no model, no Engine.
//
// Two defects this pins, each of which changed an answer while every run still looked reproducible:
//
//   * the expert cache was sized after the window's scratch was allocated, so --window 4 left the card holding fewer
//     experts than --window 1 and the GPU/CPU split, and with it a layer's rounding, moved.  The scratch is now
//     sized for the widest window on every run, so the cache is the same for every --window.
//   * sizing the snapshots for the widest window gave a dense-snapshot model window - 1 records (7 for window 8),
//     which took 251 MiB from Qwen4's expert cache at its default window of 4.  The records are now capped at the
//     same three a window of four needed, for every model, so the widest window takes no more than the default.
//   * step()'s replay keys ran past the slot block that was sized for 3*window + batch + 1, so with guesses and a
//     batch they overlapped the next head's recordings.  The block is now sized for step()'s rows.
//
// The last section reads the engine's split sources, as qwen4_state_test.cpp does, so the fix cannot be
// reverted in the source while these laws still pass.
#include "hyper/core/window_budget.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "window_budget_test: %s\n", what);
        ++failures;
    } else {
        std::printf("  ok   %s\n", what);
    }
}

std::string read_source(const char* name) {
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dir = here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4" / "runtime";
    std::ifstream in((dir / name).string(), std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "window_budget_test: cannot open %s\n", (dir / name).string().c_str());
        ++failures;
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

}  // namespace

int main() {
    using namespace hyper::core;

    // The window scratch is the same for every --window: the snapshots and logit rows are sized for the widest
    // window.  If they were sized for --window, the expert cache would shrink as the window grows and the GPU/CPU
    // split (and the answer) would move.
    {
        const size_t rec = size_t(4) << 20, vocab = 250000;
        const size_t widest = window_scratch_bytes(kWindowMax, rec, vocab, false, 3, 0, false);
        bool same = true, windows_sized = true;
        for (int w = 1; w <= kWindowMax; ++w) {
            same = same && window_scratch_bytes(w, rec, vocab, false, 3, 0, false) == widest;
            windows_sized = windows_sized && window_scratch_window(w) == kWindowMax;
        }
        check(same, "the window scratch takes the same bytes for every --window");
        check(windows_sized, "the scratch is sized for the widest window, not for --window");
        check(window_snap_places(4, true, 3) == 3 && window_snap_places(1, true, 3) == 3,
              "a spread model allocates the same snapshot places for window 1 and 4");
        check(window_snap_places(4, false, 3) == 3 && window_snap_places(1, false, 3) == 3,
              "a dense-snapshot model allocates the same snapshot places for window 1 and 4");
        // The regression: a dense model used to take window - 1 records (7 for window 8), so sizing the scratch
        // for the widest window took 251 MiB from Qwen4's expert cache at its default window of 4.  The cap is
        // three for every model, so the widest window needs no more records than the default already paid for.
        bool capped = true;
        for (int w = 1; w <= kWindowMax; ++w)
            capped = capped && window_snap_places(w, false, 3) == 3 && window_snap_places(w, true, 3) == 3;
        check(capped, "every window and every model allocates exactly the snapshot cap, not one record a token");
        check(window_snap_places(kWindowMax, false, 3) == window_snap_places(4, false, 3),
              "a dense model's window 8 takes no more snapshot records than its default window 4");
        check(window_logit_rows(1, 0, false) == (size_t) kWindowMax &&
                  window_logit_rows(4, 0, false) == (size_t) kWindowMax,
              "the logits are sized for the widest window");
        check(window_logit_rows(4, 8, true) == 18,
              "step()'s two rows a sequence still take more logits than the window");
    }

    // The snapshots: all but the last token, or spread when there are fewer places than that.
    {
        check(window_snap_bits(1, 7) == 0u, "a window of 1 leaves no snapshot");
        check(window_snap_bits(2, 7) == 1u, "a window of 2 snapshots after its first token");
        check(window_snap_bits(4, 7) == 0x7u, "a window of 4 with places for each snapshots 0, 1 and 2");
        check(window_snap_bits(8, 3) == ((1u << 0) | (1u << 3) | (1u << 6)),
              "a window of 8 with three places spreads them over the window, both ends anchored");
        check((window_snap_bits(8, 3) & (1u << 7)) == 0u, "the last token never leaves a snapshot");
        check(window_snap_bits(8, 1) == 1u, "one place stays at token 0 so keep(1) always has a snapshot");
    }

    // keep(n) restores the highest snapshot below n and replays the rest.  The state it restores is after `from`
    // tokens, so replaying tokens [from, n) leaves the state after n; `from == n` needs no replay.
    {
        bool ok = true;
        for (int t = 2; t <= kWindowMax; ++t)
            for (int places : {t - 1, 1, 2, 3})
                for (int n = 1; n < t; ++n) {
                    const int from = window_keep_from(t, n, places);
                    const int slot = window_keep_slot(t, n, places);
                    ok = ok && slot >= 0 && from >= 1 && from <= n;
                    // the record is the state after token (from - 1), and that token did leave one
                    ok = ok && (window_snap_bits(t, places) & (1u << (from - 1))) != 0u;
                    // the record is the (slot + 1)-th snapshot at or below from - 1: none below it was skipped
                    ok = ok && std::popcount(window_snap_bits(t, places) & ((1u << from) - 1u)) == slot + 1;
                }
        check(ok, "keep(n) restores the state after token from-1 and replays from..n-1");
        check(window_keep_from(8, 8, 3) == 7 && window_keep_slot(8, 8, 3) == 2,
              "keeping all 8 restores after token 6 and replays only token 7");
        check(window_keep_from(4, 2, 7) == 2 && window_keep_slot(4, 2, 7) == 1,
              "keeping 2 of 4 restores after token 1 with nothing to replay");
    }

    // The replay slots: run()'s whole calls [0, window), its halves [window, 3*window), and step()'s rows after
    // them.  step() may have two rows a sequence, so its block is 2*(batch+1) long, not batch+1.
    {
        bool ok = true, old_overlaps = false;
        for (int w = 1; w <= kWindowMax; ++w)
            for (int b = 0; b <= 64; ++b) {
                const size_t slots = window_replay_slots(w, b);
                const size_t step_rows = (size_t) 2 * (b + 1);
                ok = ok && slots >= (size_t) 3 * w + step_rows;
                ok = ok && (size_t) 3 * w + step_rows - 1 < slots;
                ok = ok && (size_t) 3 * w <= slots;
                const size_t old_slots = (size_t) 3 * w + (size_t) b + 1;
                if ((size_t) 3 * w + step_rows - 1 >= old_slots) old_overlaps = true;
            }
        check(ok, "every window and step row has its own replay slot");
        check(old_overlaps, "the old 3*window + batch + 1 block ran into the next head's recordings");
    }

    // The engine must use these rules; a revert to the old literals fails here.
    // The engine split (2026-12-09): snapshot/logit sizing is in runtime/engine/load/alloc.cpp,
    // the replay slots in runtime/engine/graphs.cpp and keep() in runtime/engine/decode.cpp.
    {
        const std::string alloc = read_source("engine/load/alloc.cpp");
        const std::string graphs = read_source("engine/graphs.cpp");
        const std::string decode = read_source("engine/decode.cpp");
        check(has(alloc, "window_snap_places(opt_.window"), "load/alloc.cpp sizes the snapshots by the window rule");
        check(has(alloc, "window_logit_rows(opt_.window"), "load/alloc.cpp sizes the logits by the window rule");
        check(has(graphs, "window_replay_slots(opt_.window"), "graphs.cpp sizes the replay slots by the window rule");
        check(has(decode, "window_keep_from(win_, n") && has(decode, "window_keep_slot(win_, n"),
              "keep() restores through the snapshot rule");
        check(!has(alloc, "std::min(opt_.window - 1, kSnapPlaces)"),
              "load/alloc.cpp no longer sizes the snapshots by --window");
        check(!has(graphs, "3 * wn + (size_t) opt_.batch + 1"),
              "graphs.cpp no longer sizes the replay slots by batch + 1");
    }

    if (failures == 0) std::printf("window_budget_test: ok\n");
    return failures == 0 ? 0 : 1;
}
