// tests/engines/qwen4/host/ple_row_dispatch_test.cpp - the PLE block hashes each row from that row's sequence.
//
// The batched head (HYPER_QWEN4_BATCH_HEADS=1) was refused while the PLE table was on, because ple_apply() hashed a
// call's rows from one pointer pair of the bound sequence and one p0.  It now hashes each row from that row's own
// sequence: its PleRing and its conv history, through seq_buf(), and the row's own previous tokens.  These are the
// laws that fail when that is reverted:
//
//   1. rows_cross() is true exactly when two rows name different sequences;
//   2. ple_apply() routes a crossing call one row at a time, at that row's own sequence and position;
//   3. the span reaches the history and the ring through seq_buf(seq, ...), and writes only its own ring's slot;
//   4. batch_heads() no longer refuses the PLE table;
//   5. the history and the ring are requests of the cache plan (a bind gives each sequence its own).
//
// Host only: one header and three engine sources read as text.  No card, no model.  The arithmetic the span runs is
// pinned on a card by tests/core/qwen4_ple_block_batch_test.cpp (a chunk equals one call each, bit for bit) and by
// a batched-vs-solo run of --check-batch.
#include "runtime/ple_rows.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool has(const std::string& text, const std::string& what) {
    return text.find(what) != std::string::npos;
}

std::string body(const std::string& text, const std::string& start, const std::string& end) {
    const size_t a = text.find(start);
    if (a == std::string::npos) return {};
    const size_t b = text.find(end, a + start.size());
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

// A call's row, as much of engine.hpp's Row as the rule reads.
struct Row {
    int seq = 0;
    long long pos = 0;
};

}  // namespace

int main() {
    std::printf("ple_row_dispatch_test\n");

    // 1. Whose rows a call has.  Only a call of two or more rows can cross; one sequence's rows never do, so a
    //    solo request and a window keep the n-row path byte for byte.
    {
        const Row one[1] = {{2, 0}};
        const Row same[3] = {{2, 10}, {2, 11}, {2, 12}};
        const Row crossed[3] = {{2, 10}, {3, 10}, {2, 11}};
        const Row last[3] = {{2, 10}, {2, 11}, {3, 12}};
        check(!hyper::qwen4::rows_cross<Row>(nullptr, 3), "no rows never cross");
        check(!hyper::qwen4::rows_cross(one, 1), "one row never crosses: the solo path is untouched");
        check(!hyper::qwen4::rows_cross(same, 3), "a call of one sequence's rows does not cross");
        check(hyper::qwen4::rows_cross(crossed, 3), "a second row of another sequence crosses");
        check(hyper::qwen4::rows_cross(last, 3), "a crossing in the last row only still crosses");
    }

    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path unit = dev / "src/hyper/arch/qwen4";

    std::string qwen4cpp, qwen4hpp;
    check(read_file(unit / "model" / "qwen4.cpp", qwen4cpp), "model/qwen4.cpp is readable");
    check(read_file(unit / "qwen4.hpp", qwen4hpp), "qwen4.hpp is readable");
    if (qwen4cpp.empty() || qwen4hpp.empty()) {
        std::printf("ple_row_dispatch_test: %d checks, %d FAIL\n", g_checks, g_fail);
        return 1;
    }

    // 2. The dispatch: a crossing call runs the one-sequence span once a row, at that row's own sequence, position
    //    and token, and lands it in that row's place in r_.
    {
        const std::string apply =
            body(qwen4cpp, "void Qwen4::ple_apply(int n)", "void Qwen4::ple_apply_span(");
        check(!apply.empty(), "ple_apply() has a body");
        check(has(apply, "qwen4::rows_cross(rows_of_, n)"), "ple_apply() asks whether the call's rows cross");
        check(has(apply, "ple_apply_span(1, rows_of_[r].seq, rows_of_[r].pos, tok_ + r, r)"),
              "a crossing call runs one row on that row's own sequence, position, token and row place");
        check(has(apply, "ple_apply_span(n, bound(), pos_, tok_, 0)"),
              "every other call is the one-sequence span, unchanged");
    }

    // 3. The span's sequence state: the history and the ring are resolved through seq_buf for the sequence it was
    //    given, and nothing in it reads a bound-sequence buffer directly.
    {
        const std::string span = body(qwen4cpp, "// One sequence's rows: the hash, the gather",
                                      "}  // namespace hyper");
        check(!span.empty(), "ple_apply_span() has a body");
        check(has(span, "seq_buf(seq, ple_hist_)"), "the conv history is that sequence's own buffer");
        check(has(span, "seq_buf(seq, ple_ring_)"), "the position ring is that sequence's own buffer");
        check(!has(span, "ple_ring_ +") && !has(span, "ple_hist_ +"),
              "the span never offsets the bound sequence's pointer directly");
        check(has(span, "ring + slot_r * hce"), "the ring write lands in its own sequence's ring");
        check(has(span, "hist + (size_t) i * hce"), "the session copy is read from its own sequence's ring");
        check(has(span, "row0 + t"), "a row's residual write lands in that row's place in r_");
        check(has(span, "ring_tok(p0 - 1)"),
              "the hash's first predecessor is that sequence's token at that row's own position");
    }

    // 4. The gate: the batched head no longer refuses the PLE table, and its comment says why it may not.
    {
        const std::string gate = body(qwen4hpp, "inline bool Qwen4::batch_heads() const", "// The raw indexer bytes");
        check(!gate.empty(), "batch_heads() has a body");
        check(!has(gate, "ple_on_"), "batch_heads() no longer refuses when the PLE table is on");
        const std::string doc = body(qwen4hpp, "// The one-call head's arm.", "inline bool Qwen4::batch_heads() const");
        check(has(doc, "ple_apply() hashes each row from that row's own sequence"),
              "the arm's comment states the row rule it now relies on");
        check(has(doc, "HYPER_QWEN4_QSA=2"),
              "the sparse-QSA condition is still named: the dense path reads the bound sequence's cache");
    }

    // 5. The plan owns the two PLE buffers, so a bind gives each sequence its own.
    {
        const std::string derive =
            body(qwen4cpp, "void Qwen4::derive_caches()", "void Qwen4::install_caches()");
        check(has(derive, "qwen4::CacheSlot::kPleHist") && has(derive, "qwen4::CacheSlot::kPleRing"),
              "the derive path requests the PLE history and ring, so the bind replays them per sequence");
        const std::string scratch = body(qwen4cpp, "void Qwen4::assign_scratch()", "void Qwen4::save_layer(");
        check(!has(scratch, "seq_alloc((size_t) ple_hist_rows_"),
              "assign_scratch() no longer allocates the PLE buffers a bind would never replay");
    }

    std::printf("ple_row_dispatch_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
