// dev/tests/engines/qwen4/host/prefill_stats_test.cpp - the prompt path's variance line, its sync
// batching and its device-side router picks: the three off-by-default arms, the wait arithmetic, the
// one-snapshot rule and the determinism of the snapshot math, all without a card.
//
// What this pins, by deliverable:
//
//   1. The arms.  HYPER_QWEN4_PREFILL_STATS, HYPER_QWEN4_PREFILL_SYNC_BATCH and
//      HYPER_QWEN4_PREFILL_DEVICE_ROUTE are off unless the word is exactly "1": unset, empty, "0" and
//      every other word keep today's sequences byte for byte.  Reverting an arm's parse to on-by-default
//      fails here first.
//   2. The stats line.  PrefillStats accumulates calls, groups, the free VRAM at each group's start, the
//      lent bytes, the swap and the waits, formats one line, and the same accumulator formats the same
//      bytes twice.  In prompt.cpp the format call has exactly one site, inside print_stats_once(),
//      which every read() exit reaches and which prints at most once: the line is once a read, never
//      per call or per group (the per-group free read only notes into the accumulator).
//   3. The sync arithmetic (F8).  For 8 calls in 2 groups with no marks, the grouped path's stream
//      syncs are 5 legacy (entry, final, staging drain, two restore joins) against 2 batched (entry,
//      staging drain), and its event waits are 8 legacy (one await_h_r a call) against 9 batched (the
//      calls plus the one chunk-event wait).  The batched counts do not grow with the group count.
//   4. The router readback (F9).  At the shipped prompt shape (1,024 rows, 256 experts, width 2,048,
//      top-8) the scores plus input copy is 9,437,184 bytes a layer and the device picks are 32,768;
//      the device ids are kept only with the arm on, a card route, a prompt-sized call and no CPU-share
//      expert.  In moe.cpp the device branch (g_dev_route, route_card into d_ids_) sits before the
//      legacy copy2 of rl_/xn_ and moe() consumes it as device_picks, beside the fused picks.
//   5. Determinism.  prefill_free_after() and prefill_arena_have() are pure: the same snapshot and the
//      same spent bytes give the same decision twice, and a spent larger than the snapshot saturates at
//      zero instead of wrapping.  In prompt.cpp every grouped sizing decision reads the one snapshot
//      (have_free_snapshot, prefill_free_after at the slices, the group width and the arena), never a
//      fresh live read a decision.
//
// Host only: no card, no model, no engine, no sleep.
//
//   g++ -std=c++20 -I src/hyper/arch/qwen4 tests/engines/qwen4/host/prefill_stats_test.cpp -o prefill_stats_test
//   ./prefill_stats_test
//
// CMake target: qwen4_prefill_stats_test (one add_executable line in dev/CMakeLists.txt, not added here).

#include "kernels/prefill/prefill_stats.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

std::string read_source(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

int count_of(const std::string& text, const std::string& needle) {
    int n = 0;
    for (std::size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size()))
        ++n;
    return n;
}

bool contains(const std::string& text, const char* needle) { return text.find(needle) != std::string::npos; }

}  // namespace

int main() {
    using namespace hyper::qwen4;

    // ---- the three arms: off by default, on only for exactly "1" ----------------------------------------
    check(!prefill_stats_armed(nullptr), "stats arm: unset is off");
    check(!prefill_sync_batch_armed(nullptr), "sync-batch arm: unset is off");
    check(!prefill_device_route_armed(nullptr), "device-route arm: unset is off");
    check(!prefill_stats_armed(""), "stats arm: empty is off");
    check(!prefill_sync_batch_armed(""), "sync-batch arm: empty is off");
    check(!prefill_device_route_armed(""), "device-route arm: empty is off");
    check(!prefill_stats_armed("0"), "stats arm: 0 is off");
    check(!prefill_sync_batch_armed("0"), "sync-batch arm: 0 is off");
    check(!prefill_device_route_armed("0"), "device-route arm: 0 is off");
    check(prefill_stats_armed("1"), "stats arm: 1 is on");
    check(prefill_sync_batch_armed("1"), "sync-batch arm: 1 is on");
    check(prefill_device_route_armed("1"), "device-route arm: 1 is on");
    check(!prefill_stats_armed("true"), "stats arm: a word that is not 1 is off");
    check(!prefill_sync_batch_armed("yes"), "sync-batch arm: a word that is not 1 is off");
    check(!prefill_device_route_armed("10"), "device-route arm: 10 is not 1");

    // ---- F9 arithmetic at the shipped shape: 1,024 rows, 256 experts, width 2,048, top-8 ------------------
    check(prefill_router_scores_bytes(1024, 256) == 1048576, "router scores at a prompt batch are 1,048,576 bytes");
    check(prefill_router_input_bytes(1024, 2048) == 8388608, "router input at a prompt batch is 8,388,608 bytes");
    check(prefill_router_scores_bytes(1024, 256) + prefill_router_input_bytes(1024, 2048) == 9437184,
          "scores plus input, the legacy copy, are 9,437,184 bytes a layer");
    check(prefill_device_ids_bytes(1024, 8) == 32768, "device picks at a prompt batch are 32,768 bytes");
    check(prefill_device_ids_kept(true, 1024, false, true), "device ids kept: arm, card route, prompt-sized, no spare");
    check(!prefill_device_ids_kept(false, 1024, false, true), "device ids dropped: the arm is off");
    check(!prefill_device_ids_kept(true, 1024, true, true), "device ids dropped: a CPU-share expert needs the host rows");
    check(!prefill_device_ids_kept(true, 1024, false, false), "device ids dropped: no card route");
    check(!prefill_device_ids_kept(true, 16, false, true), "device ids dropped: a decode-sized call keeps the doorbell");
    check(prefill_router_scores_bytes(0, 256) == 0 && prefill_router_input_bytes(1024, 0) == 0,
          "a zero shape copies nothing instead of wrapping");

    // ---- F8 arithmetic: 8 calls in 2 groups, no marks -----------------------------------------------------
    check(prefill_grouped_stream_syncs(8, 2, 0, false) == 5,
          "legacy stream syncs for 8 calls in 2 groups: entry, final, staging drain, two restore joins");
    check(prefill_grouped_stream_syncs(8, 2, 0, true) == 2,
          "batched stream syncs for 8 calls in 2 groups: entry and the staging drain only");
    check(prefill_grouped_stream_syncs(8, 2, 1, false) == 6, "one mark adds its one save sync, legacy");
    check(prefill_grouped_stream_syncs(8, 2, 1, true) == 3, "one mark adds its one save sync, batched");
    check(prefill_grouped_stream_syncs(8, 1, 0, true) == prefill_grouped_stream_syncs(8, 2, 0, true),
          "batched waits do not grow with the group count");
    check(prefill_grouped_event_waits(8, false) == 8, "legacy event waits: one await_h_r a call");
    check(prefill_grouped_event_waits(8, true) == 9, "batched event waits: the calls plus one chunk wait");
    check(prefill_grouped_stream_syncs(0, 0, 0, true) == 0 && prefill_grouped_event_waits(0, true) == 0,
          "an empty read waits on nothing");

    // ---- determinism: the snapshot math is pure ------------------------------------------------------------
    const std::size_t free_a = prefill_free_after(1000, 300);
    const std::size_t free_b = prefill_free_after(1000, 300);
    check(free_a == 700 && free_b == 700, "the same snapshot and spent give the same free twice");
    const std::size_t arena_a = prefill_arena_have(1000, 300, 200);
    const std::size_t arena_b = prefill_arena_have(1000, 300, 200);
    check(arena_a == 500 && arena_b == 500, "the same snapshot gives the same arena twice");
    check(prefill_free_after(100, 300) == 0, "spent past the snapshot saturates at zero, never wraps");
    check(prefill_arena_have(1000, 300, 900) == 0, "a keep past the free leaves no arena");

    // ---- the accumulator and its one line --------------------------------------------------------------------
    PrefillStats s;
    s.begin(8, 8192);
    s.note_group_free((std::size_t) 1500 << 20);
    s.note_group_free((std::size_t) 900 << 20);
    s.note_lent((std::size_t) 256 << 20);
    s.note_swap(true);
    s.finish(8192.0);
    check(s.calls == 8 && s.tokens == 8192, "the accumulator holds the read's calls and tokens");
    check(s.groups == 2 && s.free_seen == 2, "two groups noted their free VRAM");
    check(s.free_mib[0] == 1500 && s.free_mib[1] == 900, "the free list is in group order");
    check(s.lent_bytes == ((std::size_t) 256 << 20), "the lent bytes accumulate");
    check(s.swap_taken == 1 && s.swap_skipped == 0, "the swap is taken once");
    check(s.ms_per_token == 1.0, "8,192 ms over 8,192 tokens is 1 ms a token");

    char line_a[640] = "";
    char line_b[640] = "";
    prefill_stats_format(s, line_a, sizeof line_a);
    prefill_stats_format(s, line_b, sizeof line_b);
    check(std::strcmp(line_a, line_b) == 0, "the same accumulator formats the same line twice");
    check(std::strstr(line_a, "calls 8") != nullptr, "the line names the calls");
    check(std::strstr(line_a, "groups 2") != nullptr, "the line names the groups");
    check(std::strstr(line_a, "1500 900") != nullptr, "the line carries the free list in order");
    check(std::strstr(line_a, "lent 256 MiB") != nullptr, "the line carries the lent bytes");
    check(std::strstr(line_a, "swap taken 1 skipped 0") != nullptr, "the line carries the swap");
    check(std::strstr(line_a, "stream syncs 0") != nullptr, "the line carries the stream sync count");

    // Counting is armed per read on the reading thread; off, the notes are free and change nothing.
    prefill_stats_tls_on() = false;
    prefill_note_stream_sync();
    check(prefill_stats_tls().stream_syncs == 0, "a note with the arm off touches no counter");
    prefill_stats_tls_on() = true;
    prefill_stats_tls().begin(8, 8192);
    prefill_note_stream_sync();
    prefill_note_stream_sync();
    prefill_note_event_wait();
    check(prefill_stats_tls().stream_syncs == 2 && prefill_stats_tls().event_waits == 1,
          "notes with the arm on count the waits");
    prefill_stats_tls_on() = false;

    // ---- the sources this test protects ----------------------------------------------------------------------
    // The shadow of the tests/engines/qwen4/host folder: four parents up is dev/.
    const std::string here = __FILE__;
    const std::size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const std::size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string hdr = read_source(dev + "/src/hyper/arch/qwen4/kernels/prefill/prefill_stats.hpp");
    const std::string prompt = read_source(dev + "/src/hyper/arch/qwen4/runtime/engine/prompt.cpp");
    const std::string moe = read_source(dev + "/src/hyper/arch/qwen4/runtime/engine/experts/moe.cpp");

    check(!hdr.empty(), "prefill_stats.hpp was read");
    check(contains(hdr, "HYPER_QWEN4_PREFILL_STATS"), "source: the stats arm's env word lives in the header");
    check(contains(hdr, "HYPER_QWEN4_PREFILL_SYNC_BATCH"), "source: the sync-batch arm's env word lives in the header");
    check(contains(hdr, "HYPER_QWEN4_PREFILL_DEVICE_ROUTE"),
          "source: the device-route arm's env word lives in the header");
    check(count_of(hdr, "hyper: qwen4 prefill stats:") == 1, "source: the stats line is formatted in one place");

    check(!prompt.empty(), "prompt.cpp was read");
    check(count_of(prompt, "prefill_stats_format") == 1,
          "source: prompt.cpp formats the stats line at one site, in print_stats_once (once a read, never per call)");
    check(count_of(prompt, "print_stats_once()") >= 6,
          "source: every read() exit prints the stats line by the once-only guard");
    check(contains(prompt, "stats_printed"), "source: the once-only guard stands in read()");
    check(count_of(prompt, "note_group_free") == 1,
          "source: the per-group free read only notes the accumulator, once, at the group's start");
    check(contains(prompt, "cudaEventRecord(chunk_ev"), "source: one chunk event recorded a group (F8)");
    check(contains(prompt, "cudaEventSynchronize(chunk_ev)"), "source: the chunk event waited once in stage_restore (F8)");
    check(contains(prompt, "chunk_final = true"), "source: the final join becomes the chunk wait on the success path (F8)");
    check(count_of(prompt, "have_free_snapshot") >= 4,
          "source: the one snapshot feeds the slices, the group width and the arena (determinism)");
    check(count_of(prompt, "prefill_free_after") >= 2,
          "source: the group width and the arena size from the snapshot, not from live reads");
    check(contains(prompt, "prefill_note_stream_sync"), "source: prompt.cpp counts its stream syncs for the line");

    check(!moe.empty(), "moe.cpp was read");
    check(contains(moe, "g_dev_route"), "source: moe.cpp holds the device-route picks in its pinned buffers (F9)");
    check(contains(moe, "route_card(il, n, d_ids_, d_wts_)"), "source: moe_router routes on the card (F9)");
    check(contains(moe, "device_picks"), "source: moe() consumes the device picks where it consumed fused picks (F9)");
    const std::size_t dev_at = moe.find("g_dev_route.h_ids, rr, d_wts_");
    const std::size_t legacy_at = moe.find("copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_)");
    check(dev_at != std::string::npos && legacy_at != std::string::npos && dev_at < legacy_at,
          "source: the device picks copy stands before the legacy scores copy in moe_router (F9)");

    std::printf("prefill_stats_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
