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

    const std::string prompt = read_source(qwen4 / "runtime" / "engine" / "prompt.cpp");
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
