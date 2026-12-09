// tests/core/qwen4_state_test.cpp - Qwen4's session rows and its position rule.  Host only: no card, no
// model, no Engine.
//
// The indexer cache is saved beside the KV rows as n raw rows and the pooled rows of the blocks that complete
// in the window.  This test builds synthetic caches, saves them through the same arithmetic the split model
// sources use (card_row_bytes() and the session save/load in model/attend_store.cpp), clears them, restores
// them (whole pieces and arbitrary subranges) and asserts every byte is identical.  It
// also pins the row stride's growth, because that is what makes Conversations::read_start() refuse an older
// state file instead of reading it as this layout.
//
// H1: Engine::shift_rows() moves pos_ itself; the unit must not add the shift again.  The whole window and each
// half give row r the same absolute position.
#include "model/qwen4_layout.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::string source_dir() {
    const std::filesystem::path here = __FILE__;
    return (here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4").string();
}

std::string read_source(const char* name) {
    const std::string path = source_dir() + "/" + name;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::printf("  FAIL: cannot open %s\n", path.c_str());
        ++g_fail;
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// Build a cache with deterministic bytes.  Raw rows and pooled rows differ so a misplaced copy shows.
struct Cache {
    std::vector<uint8_t> bytes;
    int64_t raw_bytes = 0;
};

Cache make_cache(int64_t n_ctx, const hyper::qwen4::IndexerRows& g, int ratio) {
    Cache c;
    c.raw_bytes = n_ctx * g.raw_row;
    c.bytes.resize((size_t) (c.raw_bytes + (n_ctx / ratio) * g.pooled_row));
    for (int64_t t = 0; t < n_ctx; ++t)
        for (int64_t b = 0; b < g.raw_row; ++b) c.bytes[(size_t) (t * g.raw_row + b)] = (uint8_t) (17 + t * 3 + b);
    for (int64_t k = 0; k < n_ctx / ratio; ++k)
        for (int64_t b = 0; b < g.pooled_row; ++b)
            c.bytes[(size_t) (c.raw_bytes + k * g.pooled_row + b)] = (uint8_t) (200 + k * 5 + b);
    return c;
}

// save_indexer_rows(): within a window, n raw rows then the packed pooled rows of its complete blocks.
std::vector<uint8_t> save_window(const Cache& c, const hyper::qwen4::IndexerRows& g, int ratio,
                                 int64_t first, int64_t n) {
    std::vector<uint8_t> out((size_t) (n * g.row_bytes()), 0xEE);
    std::memcpy(out.data(), c.bytes.data() + (size_t) (first * g.raw_row), (size_t) (n * g.raw_row));
    std::memset(out.data() + (size_t) (n * g.raw_row), 0, (size_t) (n * g.pooled_row));
    const hyper::qwen4::BlockSpan span = hyper::qwen4::complete_blocks(first, n, ratio);
    if (!span.empty())
        std::memcpy(out.data() + (size_t) (n * g.raw_row),
                    c.bytes.data() + (size_t) c.raw_bytes + (size_t) (span.b0 * g.pooled_row),
                    (size_t) (span.count * g.pooled_row));
    return out;
}

// load_indexer_rows(): request rows [first, first+n) out of the saved piece [from, from+count).
void load_window(Cache& c, const hyper::qwen4::IndexerRows& g, int ratio, const std::vector<uint8_t>& piece,
                 int64_t from, int64_t count, int64_t first, int64_t n) {
    std::memcpy(c.bytes.data() + (size_t) (first * g.raw_row),
                piece.data() + (size_t) ((first - from) * g.raw_row), (size_t) (n * g.raw_row));
    const hyper::qwen4::BlockSpan pspan = hyper::qwen4::complete_blocks(from, count, ratio);
    const hyper::qwen4::BlockSpan span = hyper::qwen4::complete_blocks(first, n, ratio);
    if (!span.empty()) {
        const size_t src = (size_t) (count * g.raw_row) +
                           (size_t) ((span.b0 - pspan.b0) * g.pooled_row);
        std::memcpy(c.bytes.data() + (size_t) c.raw_bytes + (size_t) (span.b0 * g.pooled_row),
                    piece.data() + src, (size_t) (span.count * g.pooled_row));
    }
}

}  // namespace

int main() {
    using namespace hyper;
    std::printf("qwen4_state_test\n");

    // --------------------------------------------------------------------------------------------- H1
    {
        const int64_t p = 100;
        const int64_t n = 6;
        std::vector<int64_t> whole;
        for (int64_t r = 0; r < n; ++r) whole.push_back(qwen4::row_position(p, r));
        bool whole_ok = true;
        for (int64_t r = 0; r < n; ++r) whole_ok = whole_ok && whole[(size_t) r] == p + r;
        check(whole_ok, "H1: a whole call of 6 rows from 100 puts row r at 100 + r");

        // The halves path: Engine::shift_rows() has already moved pos_ by the half's offset when the half runs.
        std::vector<int64_t> halves;
        const int64_t h = n / 2;
        for (const int64_t first : {int64_t{0}, h}) {
            const int64_t pos = p + first;   // one shift, as Engine::shift_rows() applies it
            for (int64_t r = first; r < first + h && r < n; ++r)
                halves.push_back(qwen4::row_position(pos, r - first));
        }
        check(halves == whole, "H1: the two halves give every row the whole call's position");

        // The defect: a second shift on the unit's side doubles the half offset.
        bool double_differs = false;
        for (int64_t r = h; r < n; ++r)
            if (qwen4::row_position(p + 2 * h, r - h) != whole[(size_t) r]) double_differs = true;
        check(double_differs, "H1: adding the shift twice would move a half's rows past their places");

        const std::string hpp = read_source("qwen4.hpp");
        const std::string cpp = read_source("model/qwen4.cpp");
        check(!has(hpp, "row_shift_") && !has(hpp, "call_pos("),
              "H1: qwen4.hpp carries no second position shift");
        check(!has(cpp, "Qwen4::shift_rows") && !has(cpp, "call_pos("),
              "H1: qwen4.cpp does not override shift_rows() or re-add it");
    }

    // --------------------------------------------------------------------------------------------- H3
    {
        check(qwen4::final_mixer_needed(false, false) && qwen4::final_mixer_needed(true, false) &&
                  qwen4::final_mixer_needed(false, true),
              "H3: the final mixer is needed until both handles are present");
        check(!qwen4::final_mixer_needed(true, true), "H3: both handles present means no second upload");
        // The loader moved to model/loader.cpp when model/qwen4.cpp was split (2026-12-09).
        const std::string cpp = read_source("model/loader.cpp");
        check(!has(cpp, "il == 0"), "H3: no global tensor hangs off block 0's visit");
        check(has(cpp, "qwen4::final_mixer_needed(") && has(cpp, "hi_ == n_layer_"),
              "H3: the final mixer loads on the first visited block, under out_norm_'s condition");
    }

    // --------------------------------------------------------------------------------------------- C2
    {
        const int ratio = 4;
        const qwen4::IndexerRows g = qwen4::indexer_rows(8, 2);
        check(g.raw_row == 16 && g.pooled_row == 16 && g.row_bytes() == 32,
              "C2: an 8-value key at 2 bytes costs 16 raw + 16 pooled = 32 bytes a token");
        const int64_t n_ctx = 40;
        Cache original = make_cache(n_ctx, g, ratio);
        Cache restored = make_cache(n_ctx, g, ratio);
        std::fill(restored.bytes.begin(), restored.bytes.end(), 0xEE);

        // One piece for the whole range.
        const std::vector<uint8_t> piece = save_window(original, g, ratio, 0, n_ctx);
        check(piece.size() == (size_t) (n_ctx * g.row_bytes()), "C2: a 40-row piece is 40 rows of 32 bytes");
        load_window(restored, g, ratio, piece, 0, n_ctx, 0, n_ctx);
        check(restored.bytes == original.bytes, "C2: save, clear, restore gives every indexer byte back");

        // Two pieces cut at row 20, as a session save cuts at piece_rows.
        std::fill(restored.bytes.begin(), restored.bytes.end(), 0xEE);
        for (const auto& cut : {std::pair<int64_t, int64_t>{0, 20}, {20, 20}}) {
            const std::vector<uint8_t> p = save_window(original, g, ratio, cut.first, cut.second);
            load_window(restored, g, ratio, p, cut.first, cut.second, cut.first, cut.second);
        }
        check(restored.bytes == original.bytes, "C2: two arbitrary pieces restore the same cache");

        // A subrange of a saved piece, as from_pinned() loads only the rows it lacks.
        std::fill(restored.bytes.begin(), restored.bytes.end(), 0xEE);
        const std::vector<uint8_t> whole = save_window(original, g, ratio, 0, n_ctx);
        const int64_t first = 5, n = 10;
        load_window(restored, g, ratio, whole, 0, n_ctx, first, n);
        bool subrange = true;
        for (int64_t t = 0; t < n_ctx; ++t) {
            const bool touched = t >= first && t < first + n;
            if (!touched) continue;
            for (int64_t b = 0; b < g.raw_row; ++b)
                subrange = subrange &&
                           restored.bytes[(size_t) (t * g.raw_row + b)] == original.bytes[(size_t) (t * g.raw_row + b)];
        }
        const qwen4::BlockSpan span = qwen4::complete_blocks(first, n, ratio);
        for (int64_t k = span.b0; k < span.b0 + span.count; ++k)
            for (int64_t b = 0; b < g.pooled_row; ++b)
                subrange = subrange && restored.bytes[(size_t) (restored.raw_bytes + k * g.pooled_row + b)] ==
                                             original.bytes[(size_t) (original.raw_bytes + k * g.pooled_row + b)];
        check(subrange, "C2: a subrange load restores its rows and its complete blocks");

        // Every range's block span agrees with a brute-force walk.
        bool spans_ok = true;
        for (int64_t f = 0; f < 25; ++f)
            for (int64_t rows = 1; rows < 15; ++rows) {
                const qwen4::BlockSpan s = qwen4::complete_blocks(f, rows, ratio);
                int64_t want = 0;
                for (int64_t b = 0; b < 20; ++b) {
                    const int64_t last = b * ratio + ratio - 1;
                    if (last >= f && last <= f + rows - 1) ++want;
                }
                if (s.count != want) spans_ok = false;
            }
        check(spans_ok, "C2: complete_blocks() agrees with a walk over every completion token");

        // The old state file carried the KV row stride only.  The new stride is longer, so read_start()'s
        // row_bytes equality check refuses it; the unit never sees it as this layout.
        const int64_t kv_row = 576;
        const int64_t layered = qwen4::indexer_state_row_bytes(kv_row, 2, g);
        check(layered == kv_row + 2 * 32, "C2: the saved row stride counts both layers' indexer rows");
        check(layered != kv_row, "C2: an older KV-only row stride cannot equal this build's; it is refused");
        // card_row_bytes() moved to model/attend_store.cpp when model/qwen4.cpp was split (2026-12-09).
        check(has(read_source("model/attend_store.cpp"), "qwen4::indexer_state_row_bytes("),
              "C2: card_row_bytes() reports the indexer rows in the arithmetic");
    }

    // --------------------------------------------------------------------------------------------- C4
    // Block 40's indexer pool is a QSA pool like the trunk's; it is written and read only when the
    // drafter's own selection runs.  It must travel with the saved state, or a restored drafter scores
    // another conversation's keys and its acceptance collapses.  One rule decides the row stride and
    // both copies.
    {
        check(qwen4::indexer_layer_saved(3, 40, true, true, false),
              "C4: a trunk layer's used pool is saved with the drafter's QSA off");
        check(qwen4::indexer_layer_saved(3, 40, true, true, true),
              "C4: ... and with it on");
        check(!qwen4::indexer_layer_saved(1, 40, false, true, true),
              "C4: a layer without a pool is never saved");
        check(!qwen4::indexer_layer_saved(1, 40, true, false, true),
              "C4: a layer with no raw cache is never saved");
        check(qwen4::indexer_layer_saved(40, 40, true, true, true),
              "C4: block 40's used pool is saved when the drafter's QSA runs");
        check(!qwen4::indexer_layer_saved(40, 40, true, true, false),
              "C4: block 40's pool is not reserved or copied when the drafter's QSA is off");
        check(!qwen4::indexer_layer_saved(41, 40, true, true, true),
              "C4: a block past the drafter is never saved");
        // The session save/load moved to model/attend_store.cpp when model/qwen4.cpp was split (2026-12-09).
        const std::string cpp = read_source("model/attend_store.cpp");
        int uses = 0;
        for (size_t at = cpp.find("qwen4::indexer_layer_saved("); at != std::string::npos;
             at = cpp.find("qwen4::indexer_layer_saved(", at + 1))
            ++uses;
        check(uses == 3, "C4: the row stride, the save and the load share one predicate, so they agree");
        check(!has(cpp, "block 40 is dense; its indexer cache is never read"),
              "C4: no stale note claims the drafter's pool is unused");
    }

    if (g_fail) {
        std::printf("qwen4_state_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_state_test: %d checks, all passed\n", g_checks);
    return 0;
}
