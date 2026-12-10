// tests/engines/qwen4/host/seq_state_test.cpp - the per-sequence state table's arithmetic and laws.
//
// One sequence today holds its GDN recurrent state, the conv history behind it and the PLE ring in
// buffers a bind replays (model/qwen4.cpp, runtime/cache_plan.hpp); that is the blocker ARCH.md names
// for 2-3 concurrent runners. runtime/multi/seq_state.hpp is the host table that shape needs. This test
// pins, with no card and no model:
//
//   1. the exact bytes: GDN state 30 layers x 32 x 128 x 128 floats, conv history 30 x 3 x 8192 floats,
//      PLE history 9 rows and PLE ring 32 rows of 8192 floats, and the context terms at 131072/262144
//      for 2, 3 and 4 sequences (the fixed state does not move with context; only KV+indexer does);
//   2. the arm HYPER_QWEN4_SEQ_STATE is off unless it is exactly "1";
//   3. a fifth sequence is refused by name, printed, and changes nothing; a budget that cannot hold
//      the asked runners is refused by name with both numbers;
//   4. swap_out/swap_in round-trips pointers, ring cursor and position, and a stale generation (an
//      older swap_out token, or a row invalidate() has forgotten) is refused instead of handed a row.
//
// Host only: the table header and implementation, plus three engine sources read as text.
#include "runtime/multi/seq_state.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

using namespace hyper::qwen4;

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool has(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

}  // namespace

int main() {
    // ---- 1. the exact bytes, one sequence -----------------------------------------------------------
    const SeqStateSizes one = seq_state_sizes(1, 131072);
    check(one.gdn_state_bytes == 62914560, "GDN state a sequence is 62,914,560 B (30 x 32 x 128 x 128 floats)");
    check(one.gdn_conv_bytes == 2949120, "conv history a sequence is 2,949,120 B (30 x 3 x 8192 floats)");
    check(one.ple_hist_bytes == 294912, "PLE history a sequence is 294,912 B (9 x 8192 floats)");
    check(one.ple_ring_bytes == 1048576, "PLE ring a sequence is 1,048,576 B (32 x 8192 floats)");
    check(one.fixed_state_bytes == 67207168, "fixed state a sequence is 67,207,168 B and does not depend on context");
    check(one.kv_bytes == 830472192, "q4_0 KV at 131072 is 830,472,192 B a sequence (6336 B a token)");
    check(one.indexer_bytes == 129761280, "q4_0 indexer at 131072 is 129,761,280 B a sequence (990 B a token)");
    check(one.per_sequence_bytes == 1027440640, "one sequence at 131072 totals 1,027,440,640 B");

    // The same fixed state at the other context: only the context terms move.
    const SeqStateSizes one256 = seq_state_sizes(1, 262144);
    check(one256.fixed_state_bytes == one.fixed_state_bytes, "the fixed state is identical at 262144 and 131072");
    check(one256.kv_bytes == 1660944384 && one256.indexer_bytes == 259522560,
          "KV+indexer at 262144 exactly doubles the 131072 terms");
    check(one256.per_sequence_bytes == 1987674112, "one sequence at 262144 totals 1,987,674,112 B");

    // 2, 3 and 4 sequences at both contexts: total = per-sequence x count, literals from the shape.
    struct Case {
        int n;
        int64_t ctx;
        size_t total;
    };
    const Case cases[] = {
        {2, 131072, 2054881280}, {3, 131072, 3082321920}, {4, 131072, 4109762560},
        {2, 262144, 3975348224}, {3, 262144, 5963022336}, {4, 262144, 7950696448},
    };
    for (const Case& c : cases) {
        const SeqStateSizes s = seq_state_sizes(c.n, c.ctx);
        check(s.total_bytes == c.total, "total for " + std::to_string(c.n) + " sequences at " +
                                            std::to_string(c.ctx) + " is " + std::to_string(c.total) + " B");
        check(s.total_bytes == s.per_sequence_bytes * (size_t) c.n,
              "total is per-sequence x count at " + std::to_string(c.ctx));
        check(s.fixed_state_bytes * (size_t) c.n ==
                  (size_t) c.n * 67207168ull,
              "fixed-state share scales with count only, at " + std::to_string(c.ctx));
    }
    check(seq_state_sizes(0, 131072).total_bytes == 0 && seq_state_sizes(2, 0).total_bytes == 0,
          "an invalid count or context sizes to zero, never a guessed number");

    // ---- 2. the arm: off unless exactly "1" ----------------------------------------------------------
    check(!seq_state_armed(nullptr), "HYPER_QWEN4_SEQ_STATE unset is off (the default)");
    check(!seq_state_armed(""), "an empty HYPER_QWEN4_SEQ_STATE is off");
    check(!seq_state_armed("0"), "HYPER_QWEN4_SEQ_STATE=0 is off");
    check(!seq_state_armed("yes"), "HYPER_QWEN4_SEQ_STATE=yes is off: only \"1\" arms it");
    check(seq_state_armed("1"), "HYPER_QWEN4_SEQ_STATE=1 arms the per-sequence table");

    // ---- 3. admission: the ninth sequence and a blown budget are refused by name ----------------------
    check(seq_state_admitted(4, 131072, 0), "four sequences are admitted when no budget is supplied");
    check(seq_state_admitted(3, 131072, 0), "three sequences are admitted when no budget is supplied");
    check(seq_state_admitted(8, 131072, 0), "eight sequences are admitted when no budget is supplied");
    check(!seq_state_admitted(9, 131072, 0), "a ninth sequence is refused");
    const std::string ninth = seq_state_admission_refusal(9, 131072, 0);
    check(has(ninth, "refuses sequence 9"), "the ninth-sequence refusal names the sequence it refuses");
    check(has(ninth, "at most 8 sequences"), "the ninth-sequence refusal names the cap of 8");
    check(has(ninth, "1-4 on an 8 GB card"), "the refusal names the card-sized ladder");
    check(has(ninth, "HYPER_QWEN4_SEQ_STATE"), "the ninth-sequence refusal names the arm");

    const uint64_t two_gib = 2ull << 31;
    check(seq_state_admitted(2, 131072, two_gib), "two sequences at 131072 fit a 2 GiB budget");
    check(!seq_state_admitted(3, 131072, two_gib), "three sequences at 131072 do not fit a 2 GiB budget");
    const std::string blown = seq_state_admission_refusal(3, 131072, two_gib);
    check(has(blown, "exceeds the budget"), "the budget refusal says the ask exceeds the budget");
    check(has(blown, "3082321920"), "the budget refusal prints the bytes it needs");
    check(has(blown, "2147483648"), "the budget refusal prints the budget it was given");

    // The table refuses a ninth row the same way, prints it (see stderr), and admits nothing.
    SeqStateTable table;
    check(table.capacity() == 8, "the table holds at most eight sequences");
    check(table.admitted() == 0 && table.row(0) != nullptr && !table.row(0)->ready,
          "a fresh table admits nothing and every row starts not ready");
    check(table.row(0)->gdn_state_bytes == 62914560 && table.row(0)->recurrent_bytes == 65863680,
          "a row carries the GDN state and recurrent (state+conv) byte sizes");
    check(table.row(0)->ple_hist_bytes == 294912 && table.row(0)->ple_ring_bytes == 1048576,
          "a row carries the PLE history and ring byte sizes");

    static float rec_a[16], hist_a[16], ring_a[16];
    static float rec_b[16], hist_b[16], ring_b[16];
    SeqStatePointers pa;
    pa.recurrent = rec_a;
    pa.ple_hist = hist_a;
    pa.ple_ring = ring_a;
    pa.ple_pos = 41;
    pa.ple_ring_cursor = 41 % 32;
    std::string err;
    check(table.admit(0, pa, err), "sequence 0 is admitted with all three buffers");
    check(table.admitted() == 1 && table.row(0)->generation == 1, "admission makes the row ready at generation 1");
    check(!table.admit(8, pa, err), "admitting a ninth row (index 8) is refused");
    check(has(err, "refuses sequence 9") && has(err, "at most 8 sequences"),
          "the refused ninth row carries the printed reason");
    check(table.admitted() == 1, "the refused ninth row changed nothing");
    check(!table.admit_count(9, 131072, 0, err) && has(err, "refuses sequence 9"),
          "admit_count refuses nine sequences by name");
    check(table.admit_count(2, 262144, 0, err), "admit_count admits two sequences at 262144");

    // ---- 4. swap round trip, ring cursor, and the stale generation -----------------------------------
    SeqStatePointers bound;
    check(table.swap_in(0, 1, bound, err), "swap_in with the admission generation rebinds the row");
    check(bound.recurrent == rec_a && bound.ple_hist == hist_a && bound.ple_ring == ring_a,
          "swap_in hands back the admitted pointers");
    check(bound.ple_pos == 41 && bound.ple_ring_cursor == 9, "swap_in carries position 41 at ring slot 9");

    check(table.advance_ple_ring(0, 1, 100, err), "the ring advances to position 100");
    check(table.row(0)->ple_pos == 100 && table.row(0)->ple_ring_cursor == 4,
          "position 100 lands in ring slot 4 (100 % 32)");

    // A caller works on its own bound pointers, then parks them back: generation 1 -> 2.
    rec_a[0] = 7.0f;
    SeqStatePointers work;
    work.recurrent = rec_b;
    work.ple_hist = hist_b;
    work.ple_ring = ring_b;
    work.ple_pos = 100;
    work.ple_ring_cursor = 4;
    uint64_t gen2 = 0;
    check(table.swap_out(0, 1, work, gen2, err) && gen2 == 2, "swap_out parks the bound pointers at generation 2");
    check(table.row(0)->ple_ring == ring_b, "the parked row names the worked-on ring");

    SeqStatePointers back;
    check(!table.swap_in(0, 1, back, err), "the pre-swap generation is stale and swap_in refuses it");
    check(has(err, "stale generation 1"), "the stale refusal names the generation it was handed");
    check(back.recurrent == nullptr, "a refused swap_in leaves the caller's pointers untouched");
    check(table.swap_in(0, 2, back, err), "swap_in with the generation swap_out returned rebinds the row");
    check(back.recurrent == rec_b && back.ple_hist == hist_b && back.ple_ring == ring_b &&
              back.ple_pos == 100 && back.ple_ring_cursor == 4,
          "the round trip restores pointers, position and cursor exactly");

    check(!table.advance_ple_ring(0, 1, 101, err), "a stale generation cannot advance the ring");
    table.invalidate(0);
    check(!table.row(0)->ready && table.row(0)->recurrent == nullptr && table.row(0)->generation == 3,
          "invalidate forgets the row and rises its generation");
    check(!table.swap_in(0, 2, back, err), "the generation from before invalidate is refused");
    check(table.admitted() == 0, "no row is admitted after invalidate");

    // ---- the engine sources this arithmetic mirrors ---------------------------------------------------
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();  // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path arch = dev / "src/hyper/arch/qwen4";

    std::string model, header, loader;
    check(read_file(arch / "model/qwen4.cpp", model), "model/qwen4.cpp is readable");
    check(read_file(arch / "qwen4.hpp", header), "qwen4.hpp is readable");
    check(read_file(arch / "model/loader.cpp", loader), "model/loader.cpp is readable");
    if (!model.empty()) {
        check(has(model, "size_t(3) * conv_dim_"), "the engine's conv history is 3 x conv_dim (8192) a layer");
        check(has(model, "size_t(v_heads_) * s_dim_ * s_dim_"),
              "the engine's delta state is v_heads x s_dim x s_dim a layer");
        check(has(model, "size_t n_gdn_) * (size_t(3) * conv_dim_"),
              "recurrent_floats() is n_gdn x (3 x conv_dim + v_heads x s_dim x s_dim)");
    }
    if (!header.empty()) check(has(header, "kPleRingRows = 32"), "the engine's PLE ring is 32 rows");
    if (!loader.empty())
        check(has(loader, "ple_hist_rows_ = (kPleTaps - 1) * shape_.ple_ngram"),
              "the engine's PLE history rows are (taps - 1) x ngram = 9");

    std::string self_h, self_cpp;
    check(read_file(arch / "runtime/multi/seq_state.hpp", self_h), "seq_state.hpp is readable");
    check(read_file(arch / "runtime/multi/seq_state.cpp", self_cpp), "seq_state.cpp is readable");
    check(has(self_h, "HYPER_QWEN4_SEQ_STATE"), "the header names the arm");
    check(has(self_cpp, "HYPER_QWEN4_SEQ_STATE refuses sequence"),
          "refusals are printed with the arm's name, never silent");

    std::printf("seq_state_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
