// tests/engines/qwen4/host/prefill_room_test.cpp - the prefill room against the decode floor.
//
// The 1536-slot floor protects decode from the cache collapse (1950..1965 slots at 36..43 t/s,
// 1005 slots at 2.4 t/s).  Held through a prompt read it starved the read instead: 2.80 GiB kept,
// 44 MiB free under a 192 MiB reserve, no wide staging buffer, no prompt slices, and prefill fell
// 961 -> 650 t/s on the same rig.  HYPER_QWEN4_PREFILL_ROOM lets the phase swap and the read's
// staging lend take the room they ask for, then applies the floor again at the read's end.
//
// This test fails when the phase is capped by the floor, when the floor is not restored before
// decode, or when the flag stops defaulting on with a =0 control.  Pure helper plus a source pin:
// no card, no server, no model file.
#include "runtime/engine/experts/vram_hysteresis.hpp"

#include "../../../lib/check.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::report;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using hyper::qwen4::cache_shrink_bytes;
    using hyper::qwen4::floor_applies;
    using hyper::qwen4::floor_restore_bytes;

    const size_t mib = size_t(1) << 20;
    const size_t gib = size_t(1) << 30;
    const size_t want = 512 * mib;   // what the phase swap asks the squeezed cache for
    const size_t squeezed = 2 * gib; // 1005 slots, the collapsed run
    const int slots = 1005;

    // Today's floor refuses the phase swap whole: the state the fix starts from.
    check_eq((long long) cache_shrink_bytes(want, squeezed, slots, true), 0,
             "the floor refuses the phase swap on a squeezed cache");

    // During the read the floor stands aside and the swap takes what it asked for, not a clamp.
    check(!floor_applies(true, true, true), "a read with the flag on stands the floor aside");
    check_eq((long long) cache_shrink_bytes(want, squeezed, slots, floor_applies(true, true, true)),
             (long long) want, "the phase swap is not capped by the floor");

    // Outside the read the floor is back, and =0 keeps it for the whole read: today's behaviour.
    check(floor_applies(true, true, false), "the floor returns when the read ends");
    check(floor_applies(true, false, true), "=0 caps the phase swap at the floor");
    check_eq((long long) cache_shrink_bytes(want, squeezed, slots, floor_applies(true, false, true)), 0,
             "=0 keeps today's refusal on a squeezed cache");

    // The floor is applied again after the read: a cache under it owes bytes back, one at or above
    // it owes none (the 3.5 GiB healthy band).
    check(floor_restore_bytes(squeezed, slots) > 0, "the floor is re-applied to a below-floor cache");
    check_eq((long long) floor_restore_bytes(7 * gib / 2, 1950), 0, "a cache at the floor owes no restore");

    // The flag's default is on, read once, and only "0" is the control arm.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path dev =
        here.parent_path().parent_path().parent_path().parent_path().parent_path();
    const std::filesystem::path qwen4 = dev / "src" / "hyper" / "arch" / "qwen4";
    const std::string header = read_source(qwen4 / "runtime" / "engine" / "experts" / "vram_hysteresis.hpp");
    check_has(header, "HYPER_QWEN4_PREFILL_ROOM", "the flag is named");
    check_has(header, "return !(v && v[0] == '0');", "unset or non-zero is on, only =0 is off");
    check_has(header, "static const bool on", "the flag is read once");

    const std::string defaults = read_source(qwen4 / "runtime" / "cli" / "defaults.hpp");
    check_has(defaults, "kEnvPrefillRoomDefault = true", "--defaults prints the flag on");
    check_has(defaults, "{\"prefill-room\", default_prefill_room", "--defaults has its row");

    const std::string main_src = read_source(qwen4 / "runtime" / "cli" / "main.cpp");
    check_has(main_src, "HYPER_QWEN4_PREFILL_ROOM    on: =0 caps a phase swap", "--help names the flag");

    const std::string cache = read_source(qwen4 / "runtime" / "engine" / "experts" / "cache_size.cpp");
    check_has(cache, "qwen4::floor_applies(cache_floor_on(), qwen4::prefill_room_on()",
              "shrink_cache lets the floor stand aside for the read");
    check_has(cache, "read_active_ || phase_shrunk_", "the read and the phase are the borrow window");

    // The staging-slice fund: free VRAM above the reserve first, then this runner's cache lend under
    // the arena's floor and 60% cap.  One runner with a healthy cache funds the second slice the
    // lookahead needs; a runner whose cache is at or under the floor (the 8-runner / 1M-context end)
    // funds none and keeps sequential staging.
    {
        using hyper::qwen4::slice_fund;
        const size_t keep = 192 * mib;
        const size_t slice = 400 * mib;  // one layer's experts, the wide staging slice
        const auto one = slice_fund(100 * mib, keep, slice, 1, 3 * gib);
        check_eq(one.slices, 1, "a healthy cache lends the second slice free VRAM cannot");
        check_eq((long long) one.lend, (long long) slice, "the lend is the slice, free VRAM covered none");
        const auto free_one = slice_fund(keep + 500 * mib, keep, slice, 1, 3 * gib);
        check_eq(free_one.slices, 1, "free VRAM funds the slice when it is there");
        check_eq((long long) free_one.lend, 0, "no lend when free VRAM covers the slice");
        const auto none = slice_fund(100 * mib, keep, slice, 1, 768 * mib);
        check_eq(none.slices, 0, "a cache at the 768 MiB floor lends no slice (many runners)");
        check_eq((long long) none.lend, 0, "no slices, no lend");
        const auto tiny = slice_fund(100 * mib, keep, slice, 1, 300 * mib);
        check_eq(tiny.slices, 0, "a sub-floor cache (1M context share) lends no slice");
        const auto capped = slice_fund(0, keep, slice, 3, 3 * gib);
        check_eq(capped.slices, 3, "the fund takes every slice the ask and the cap allow");
        check_eq((long long) capped.lend, (long long) (3 * slice), "no free VRAM: the lend is every slice");
    }

    const std::string prompt = read_source(qwen4 / "runtime" / "engine" / "prompt.cpp");
    check_has(prompt, "qwen4::slice_fund(free_b, keep, slice, want, arena_.mapped)",
              "the read funds its staging slices from the runner's own cache lend");
    check_has(prompt, "float* hb = ((c - c0) & 1) && h_r2_ != nullptr ? h_r2_ : h_r_;",
              "the grouped read alternates two pinned embed buffers");
    check_has(prompt, "float* hb = ((c & 1) && h_r2_ != nullptr) ? h_r2_ : h_r_;",
              "the plain read alternates two pinned embed buffers too");
    check_has(prompt, "if (!host && c > 0 && (h_r2_ == nullptr || c >= 2))",
              "the plain read waits only when a pinned buffer is refilled");
    check_has(prompt, "if (c > c0 && (h_r2_ == nullptr || c - c0 >= 2))",
              "the embed stream waits only when a pinned buffer is refilled");
    check_has(prompt, "stage_lent += had - arena_.mapped;", "the slice lend is recorded for stage_restore");
    const size_t begin = prompt.find("void Engine::begin_prefill_phase");
    const size_t begin_end = prompt.find("void Engine::grow_after_read", begin == std::string::npos ? 0 : begin);
    check(begin != std::string::npos && begin_end != std::string::npos && begin_end > begin,
          "begin_prefill_phase is bounded");
    if (begin != std::string::npos && begin_end > begin) {
        const std::string body = prompt.substr(begin, begin_end - begin);
        const size_t mark = body.find("phase_shrunk_ = true");
        const size_t swap = body.find("shrink_cache(want)");
        check(mark != std::string::npos && swap != std::string::npos && mark < swap,
              "the phase is marked before the swap, so the floor is already aside");
    }
    const size_t end_at = prompt.find("void Engine::end_prefill_phase");
    const size_t end_end = prompt.find("// Phase 2:", end_at == std::string::npos ? 0 : end_at);
    check(end_at != std::string::npos && end_end != std::string::npos && end_end > end_at,
          "end_prefill_phase is bounded");
    if (end_at != std::string::npos && end_end > end_at) {
        check_has(prompt.substr(end_at, end_end - end_at), "qwen4::floor_restore_bytes",
                  "the floor is re-applied in end_prefill_phase");
    }
    const size_t grow_at = prompt.find("void Engine::grow_after_read");
    const size_t grow_end = prompt.find("void Engine::end_prefill_phase", grow_at == std::string::npos ? 0 : grow_at);
    check(grow_at != std::string::npos && grow_end != std::string::npos && grow_end > grow_at,
          "grow_after_read is bounded");
    if (grow_at != std::string::npos && grow_end > grow_at) {
        check_has(prompt.substr(grow_at, grow_end - grow_at), "qwen4::floor_restore_bytes",
                  "a read below the phase line still restores the floor");
    }

    return report("prefill_room_test");
}
