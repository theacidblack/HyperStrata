// tests/core/qwen4_ple_test.cpp - Qwen4's PLE hash, IQ4_NL row decode and unbuffered table reader, on a
// synthetic 72-byte-row table in a temp folder.  No GPU, no model, no 10.7 GiB download.
//
// The optional real-file check takes the shard-2 path as argv[1] (or QWEN4_PLE_SHARD2): it opens the real
// table through the production checks, reads three rows and asserts the byte count is three 4 KiB pages.
#include "qwen4_ple.hpp"
#include "qwen4_ple_block.hpp"

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::poly::qwen4;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-qwen4-ple-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

/// Rows the synthetic table has.  16 heads of 64 rows end at 1024; 32 rows after that are padding.
constexpr int64_t kSyntheticRows = 1056;
constexpr int64_t kSyntheticHeadRows = 1024;
constexpr int64_t kPrefix = 4096;  ///< the synthetic file starts the table at a non-zero page-aligned byte

uint8_t row_byte(int64_t row, int j) {
    return (uint8_t) ((row * 131 + j * 7 + 13) & 0xFF);
}

PleTableMeta synthetic_meta(int64_t data_start) {
    PleTableMeta m;
    m.data_start = data_start;
    m.tensor_offset = 0;
    m.rows = kSyntheticRows;
    m.head_dim = kPleHeadDim;
    m.n_head = kPleHeads;
    for (int h = 0; h < kPleHeads; ++h) {
        m.head_vocab[h] = 64;
        m.head_offset[h] = (int64_t) h * 64;
    }
    return m;
}

std::string write_table(const fs::path& path, int64_t prefix) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    for (int64_t i = 0; i < prefix; ++i) f.put((char) 0);
    for (int64_t r = 0; r < kSyntheticRows; ++r)
        for (int j = 0; j < kPleRowBytes; ++j) f.put((char) row_byte(r, j));
    f.close();
    return path.string();
}

void test_hash_rules() {
    std::printf("hash and rows\n");
    const PleTableMeta m = PleTableMeta::facts();

    uint32_t a[kPleHeads], b[kPleHeads];
    ple_rows_for_context(m, 100, 200, 300, a);
    ple_rows_for_context(m, 100, 200, 300, b);
    check(std::memcmp(a, b, sizeof a) == 0, "the same token twice returns the same 16 rows");

    bool in_head = true, distinct_groups = true;
    for (int h = 0; h < kPleHeads; ++h) {
        if ((int64_t) a[h] < m.head_offset[h] || (int64_t) a[h] >= m.head_offset[h] + m.head_vocab[h])
            in_head = false;
    }
    for (int g = 0; g < 8; ++g)
        if (a[g] == a[g + 8]) distinct_groups = false;
    check(in_head, "every row lies inside its own head's range");
    check(distinct_groups, "a bigram row and a trigram row are never the same row");

    uint32_t order1[kPleHeads], order2[kPleHeads];
    ple_rows_for_context(m, 100, 200, 300, order1);
    ple_rows_for_context(m, 100, 300, 200, order2);
    check(std::memcmp(order1, order2, sizeof order1) != 0,
          "predecessor order matters: (t,200,300) differs from (t,300,200)");

    uint32_t pos0[kPleHeads], eos_prev[kPleHeads];
    ple_rows_for_context(m, 42, -1, -1, pos0);
    ple_rows_for_context(m, 42, kPleEos, 777, eos_prev);
    check(std::memcmp(pos0, eos_prev, sizeof pos0) == 0,
          "position 0 uses EOS for both predecessors, and an EOS at t-1 cuts t-2 to EOS too");

    uint32_t eos_self[kPleHeads];
    ple_rows_for_context(m, kPleEos, 11, 12, eos_self);
    check(std::memcmp(eos_self, pos0, sizeof pos0) != 0,
          "the token's own EOS does not cut its own predecessors");

    // The 498 padding rows are unreachable: over many tokens every row is below the head sum.
    std::mt19937 rng(20261204);
    std::uniform_int_distribution<int32_t> tok(0, 248319);
    bool below_sum = true;
    int64_t max_row = 0;
    for (int i = 0; i < 20000; ++i) {
        const int32_t t = tok(rng), p1 = tok(rng), p2 = tok(rng);
        uint32_t rows[kPleHeads];
        ple_rows_for_context(m, t, p1, p2, rows);
        for (int h = 0; h < kPleHeads; ++h) {
            if ((int64_t) rows[h] >= kPleHeadRowsSum) below_sum = false;
            if ((int64_t) rows[h] > max_row) max_row = (int64_t) rows[h];
        }
    }
    check(below_sum && max_row < kPleHeadRowsSum,
          "20000 random tokens never address a row past 160003086 (the 498 padding rows)");

    // rows_for_token reads t and its predecessors from one array and agrees with rows_for_context.
    const int32_t ids[4] = {11, 12, 13, 14};
    PleTable unopened;
    uint32_t via_array[kPleHeads], via_context[kPleHeads];
    const bool got = unopened.rows_for_token(ids, 4, 3, via_array);
    unopened.rows_for_context(14, 13, 12, via_context);
    check(got && std::memcmp(via_array, via_context, sizeof via_array) == 0,
          "rows_for_token(array, position) agrees with rows_for_context");
    check(!unopened.rows_for_token(ids, 4, 4, via_array), "rows_for_token refuses a position at or past n");
}

void test_iq4_nl_decode() {
    std::printf("IQ4_NL row decode\n");
    const int8_t k[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    uint8_t row[kPleRowBytes] = {};
    for (int b = 0; b < 4; ++b) {
        row[b * 18] = 0x00;      // d = 1.0 (f16 bits 0x3C00), little endian
        row[b * 18 + 1] = 0x3C;
        for (int j = 0; j < 16; ++j) row[b * 18 + 2 + j] = (uint8_t) j;  // low nibble j, high nibble 0
    }
    float out[kPleHeadDim];
    ple_decode_iq4_nl_row(row, out);
    bool ok = true;
    for (int b = 0; b < 4; ++b) {
        for (int j = 0; j < 16; ++j) {
            if (out[b * 32 + j] != (float) k[j]) ok = false;
            if (out[b * 32 + j + 16] != (float) k[0]) ok = false;
        }
    }
    check(ok, "d=1.0: low nibbles take elements 0..15, high nibbles 16..31 (split halves)");

    uint8_t zero[kPleRowBytes] = {};
    ple_decode_iq4_nl_row(zero, out);
    bool all_zero = true;
    for (float v : out)
        if (v != 0.f) all_zero = false;
    check(all_zero, "a zero scale decodes to zeros, not a NaN or a sign flip");
}

void test_formats() {
    std::printf("quant-derived formats and strides\n");
    struct Row {
        int type;
        int64_t stride;
    };
    const Row rows[] = {{kPleF32, 512},  {kPleF16, 256},  {kPleBF16, 256}, {kPleF8_E4M3, 128},
                        {kPleQ4_0, 72},  {kPleQ5_0, 88},  {kPleQ5_1, 96},  {kPleQ8_0, 136},
                        {kPleIQ4_NL, 72}};
    bool strides_ok = true;
    for (const Row& r : rows)
        if (ple_row_bytes_for(r.type, kPleHeadDim) != r.stride) {
            std::printf("    %s: stride %lld, want %lld\n", ple_type_name(r.type),
                        (long long) ple_row_bytes_for(r.type, kPleHeadDim), (long long) r.stride);
            strides_ok = false;
        }
    check(strides_ok, "every legal row format derives its FACTS stride from its block geometry");

    // F32: the identity.
    {
        float in[kPleHeadDim];
        for (int i = 0; i < kPleHeadDim; ++i) in[i] = (float) i * 0.5f;
        float out[kPleHeadDim];
        check(ple_dequant_row(kPleF32, (const uint8_t*) in, kPleHeadDim, out) &&
                  std::memcmp(in, out, sizeof in) == 0,
              "F32 decodes as the same bytes");
    }
    // BF16 1.0 and 2.0.
    {
        uint8_t row[2] = {0x80, 0x3F};  // 1.0
        float out[1];
        check(ple_dequant_row(kPleBF16, row, 1, out) && out[0] == 1.f, "BF16 0x3F80 is 1.0");
        row[0] = 0x00;
        row[1] = 0x40;  // 2.0
        check(ple_dequant_row(kPleBF16, row, 1, out) && out[0] == 2.f, "BF16 0x4000 is 2.0");
    }
    // F16 1.0.
    {
        uint8_t row[2] = {0x00, 0x3C};
        float out[1];
        check(ple_dequant_row(kPleF16, row, 1, out) && out[0] == 1.f, "F16 0x3C00 is 1.0");
    }
    // F8_E4M3: 1.0 is 0x38, -2.0 is 0xC0, 448 is 0x7E.
    {
        struct F8 {
            uint8_t b;
            float v;
        } f8[] = {{0x38, 1.f}, {0xC0, -2.f}, {0x7E, 448.f}, {0x00, 0.f}};
        bool ok = true;
        for (const F8& e : f8) {
            float out[1];
            if (!ple_dequant_row(kPleF8_E4M3, &e.b, 1, out) || out[0] != e.v) ok = false;
        }
        check(ok, "F8_E4M3 decodes 1.0, -2.0, 448 and 0");
    }
    // Q8_0: d = 1.0, codes 0..31.
    {
        uint8_t row[34] = {};
        row[0] = 0x00;
        row[1] = 0x3C;
        for (int j = 0; j < 32; ++j) row[2 + j] = (uint8_t) j;
        float out[kPleHeadDim];
        bool ok = ple_dequant_row(kPleQ8_0, row, 32, out);
        for (int j = 0; j < 32 && ok; ++j)
            if (out[j] != (float) j) ok = false;
        check(ok, "Q8_0 d=1.0 decodes codes as their own value");
    }
    // Q4_0: d = 1.0, nibble j low and high.
    {
        uint8_t row[18] = {};
        row[0] = 0x00;
        row[1] = 0x3C;
        for (int j = 0; j < 16; ++j) row[2 + j] = (uint8_t) (0x11 * j & 0xFF);
        float out[32];
        bool ok = ple_dequant_row(kPleQ4_0, row, 32, out);
        // low nibble of qs[j] is element j, high nibble is j+16; value (code - 8).
        for (int j = 0; j < 16 && ok; ++j) {
            if (out[j] != (float) ((int) (row[2 + j] & 0x0F) - 8)) ok = false;
            if (out[j + 16] != (float) ((int) (row[2 + j] >> 4) - 8)) ok = false;
        }
        check(ok, "Q4_0 splits the nibbles into elements j and j+16, offset by 8");
    }
    // Q5_0 and Q5_1: the fifth bit from qh, and Q5_1's minimum.
    {
        uint8_t row[24] = {};
        row[0] = 0x00;
        row[1] = 0x3C;  // d = 1.0
        row[2] = 0x01;  // qh[0]: element 0 has its fifth bit
        float out[32];
        bool ok = ple_dequant_row(kPleQ5_0, row, 32, out);
        // element 0: code 16, minus 16 = 0. element 1: code 0, minus 16 = -16.
        check(ok && out[0] == 0.f && out[1] == -16.f, "Q5_0 adds qh's fifth bit and subtracts 16");
        // Q5_1: d = 1.0, m = 0.5 (0x3800), element 0 code 16.
        std::memset(row, 0, sizeof row);
        row[0] = 0x00;
        row[1] = 0x3C;
        row[2] = 0x00;
        row[3] = 0x38;
        row[4] = 0x01;
        ok = ple_dequant_row(kPleQ5_1, row, 32, out);
        check(ok && out[0] == 16.5f && out[1] == 0.5f, "Q5_1 adds the block minimum instead of -16");
    }
    // Ternary is refused by name; an unknown type by number.
    {
        const std::string tq = ple_type_refusal(kPleTQ1_0);
        const std::string un = ple_type_refusal(99);
        check(tq.find("ternary") != std::string::npos && tq.find("TQ1_0") != std::string::npos,
              "a ternary block type is refused by name");
        check(un.find("99") != std::string::npos, "an unknown type is refused by number");
    }
}

void test_refusals(const std::string& small_path) {
    std::printf("production refusals and the FACTS note\n");
    PleTable t;
    std::string err;

    // A ternary table is refused by name, before any file is touched.
    PleTableMeta ternary = PleTableMeta::facts();
    ternary.type = kPleTQ2_0;
    const bool r1 = !t.open(small_path, ternary, 1 << 20, err);
    check(r1 && err.find("ternary") != std::string::npos && err.find("TQ2_0") != std::string::npos,
          "a ternary row type is refused by name");

    // A row wider than one page cannot be served by this reader.  The width stays 128; the explicit
    // row_bytes override is what makes the row too wide.
    PleTableMeta wide = PleTableMeta::facts();
    wide.type = kPleF32;
    wide.head_dim = kPleHeadDim;
    wide.row_bytes = 8192;  // 8192 bytes a row
    const bool r2 = !t.open(small_path, wide, 1 << 20, err);
    check(r2 && err.find("8192") != std::string::npos && err.find("page") != std::string::npos,
          "a row wider than one page is refused, naming the stride");

    // A head width that is not a whole number of blocks.
    PleTableMeta odd = PleTableMeta::facts();
    odd.head_dim = 100;
    const bool r3 = !t.open(small_path, odd, 1 << 20, err);
    check(r3 && err.find("100") != std::string::npos && err.find("128") != std::string::npos,
          "a head width that is not whole blocks is refused by value and by the 128 the unit gathers");

    // A table of another row width would gather at the wrong width: 256 is refused, naming both values.
    PleTableMeta wide256 = synthetic_meta(0);
    wide256.head_dim = 256;
    const bool r3b = !t.open(small_path, wide256, 1 << 20, err);
    check(r3b && err.find("256") != std::string::npos && err.find("128") != std::string::npos,
          "a 256-wide table is refused, naming 256 and the expected 128");

    // A head count that is not (ngram - 1) * heads_per_ngram is refused, naming both counts.
    PleTableMeta wrong_heads = synthetic_meta(0);
    wrong_heads.n_head = 15;  // 3 n-grams of 8 heads is 16
    const bool r3c = !t.open(small_path, wrong_heads, 1 << 20, err);
    check(r3c && err.find("15") != std::string::npos && err.find("16") != std::string::npos,
          "a table with 15 heads is refused, naming 15 and the expected 16");

    // The real width and head count pass: 128 values a row, 16 heads from 3 n-grams of 8.
    PleTable real_shape;
    const bool r3d = real_shape.open_synthetic(small_path, synthetic_meta(0), 1 << 20, err);
    check(r3d && real_shape.is_open() && real_shape.meta().head_dim == 128 && real_shape.meta().n_head == 16,
          "the real 128-wide, 16-head shape opens" + (r3d ? "" : (": " + err)));
    real_shape.close();

    PleTableMeta wrong_offsets = PleTableMeta::facts();
    wrong_offsets.head_offset[3] += 1;
    const bool r4 = !t.open(small_path, wrong_offsets, 1 << 20, err);
    check(r4 && err.find("head_offset[3]") != std::string::npos,
          "a head offset that is not the running sum is refused");

    PleTableMeta wrong_vocab = PleTableMeta::facts();
    wrong_vocab.head_vocab[15] = 10100000;  // makes head 15 end well past the table
    const bool r5 = !t.open(small_path, wrong_vocab, 1 << 20, err);
    check(r5 && err.find("past the table's") != std::string::npos, "a head past the row count is refused");

    // A real geometry against this tiny file: it must be refused for its size, naming both numbers.
    const bool r6 = !t.open(small_path, PleTableMeta::facts(), 1 << 20, err);
    check(r6 && err.find("11520258048") != std::string::npos,
          "the real geometry on a small file is refused, naming the bytes needed");

    // A valid different shape is a note, not a refusal: covered by test_shape_note().
    check(!t.is_open(), "a refused table stays closed");
}

/// The PLE block's shared rules: the gate shape and the conv's tap/weight mapping.  The device kernels call
/// these same inline functions, so a revert of the indexing fails here.
void test_block_math() {
    std::printf("PLE block: gate and conv taps\n");
    check(std::fabs(ple_gate_of(0.f) - 1.f / (1.f + std::exp(-1e-3f))) < 1e-6f,
          "a zero score is sigmoid(sqrt(1e-6)), the floor the rule names");
    check(std::fabs(ple_gate_of(4.f) - 1.f / (1.f + std::exp(-2.f))) < 1e-6f,
          "a positive score is sigmoid(+sqrt(s)), not sigmoid(s)");
    check(std::fabs(ple_gate_of(-4.f) - 1.f / (1.f + std::exp(2.f))) < 1e-6f,
          "a negative score is sigmoid(-sqrt(|s|))");

    check(ple_conv_weight_index(3, 2, 4) == 14, "the conv weight is tap-fast: channel*taps + tap");
    check(ple_conv_source_row(9, 0, 3, 4, 3) == 9, "the newest tap is the current row");
    check(ple_conv_source_row(9, 0, 0, 4, 3) == 0, "the oldest tap is 9 rows back (3*(taps-1))");
    check(ple_conv_source_row(3, 0, 0, 4, 3) == -6, "a tap before the history reaches is negative");

    // A one-channel conv over a 12-row buffer: rows 9 and 10 are the current positions.
    const int taps = 4, dil = 3, hist = 9, rows = 2, hc = 1, e = 1;
    float norm[11], out[2];
    for (int r = 0; r < 11; ++r) norm[r] = (float) r;
    const float w[4] = {1.f, 10.f, 100.f, 1000.f};
    for (int r = 0; r < rows; ++r) {
        float acc = 0.f;
        for (int k = 0; k < taps; ++k) {
            const int src = ple_conv_source_row(hist, r, k, taps, dil);
            acc += w[ple_conv_weight_index(0, k, taps)] * norm[src];
        }
        out[r] = acc;
    }
    check(out[0] == 9630.f && out[1] == 10741.f,
          "the 4-tap dilation-3 conv reads rows t, t-3, t-6, t-9 with the newest tap last");
}

void test_shape_note(const fs::path& dir) {
    std::printf("a valid non-FACTS shape loads with a note\n");
    const fs::path path = dir / "ple-shape-note.bin";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    const int64_t rows = 32;
    const int stride = 136;  // Q8_0, 128 values
    std::vector<uint8_t> one((size_t) stride);
    for (int j = 0; j < stride; ++j) one[(size_t) j] = (uint8_t) (j * 3 + 1);
    for (int64_t r = 0; r < rows; ++r) f.write((const char*) one.data(), stride);
    f.close();

    PleTableMeta m = PleTableMeta::facts();
    m.data_start = 0;
    m.tensor_offset = 0;
    m.rows = rows;
    m.type = kPleQ8_0;
    m.row_bytes = 0;
    for (int h = 0; h < kPleHeads; ++h) {
        m.head_offset[h] = h * 2;
        m.head_vocab[h] = 2;
    }
    PleTable t;
    std::string err;
    const bool o = t.open(path.string(), m, 1 << 20, err);
    check(o && t.is_open(), "a 32-row Q8_0 table opens" + (o ? "" : (": " + err)));
    if (o) {
        check(t.meta().note.find("Q8_0") != std::string::npos && t.meta().note.find("136") != std::string::npos &&
                  t.meta().note.find("32") != std::string::npos,
              "the note names the type, the stride and the row count that differ from FACTS");
        // A row id inside head 0 reads its 136 bytes from data_start + row*136.
        const uint32_t r1 = 1;
        std::vector<uint8_t> got((size_t) stride);
        check(t.gather_raw(&r1, 1, got.data()) && got == one, "the derived 136-byte stride reads the right row");
        t.close();
    }
}

void test_reader(const fs::path& dir) {
    std::printf("unbuffered reader, synthetic table\n");
    const std::string path = write_table(dir / "ple-synthetic.bin", kPrefix);
    PleTableMeta m = synthetic_meta(kPrefix);

    PleTable t;
    std::string err;
    const bool opened = t.open_synthetic(path, m, 1 << 20, err);
    check(opened, "open_synthetic on a " + std::to_string(kSyntheticRows) + "-row table" +
                      (opened ? "" : (": " + err)));
    if (!opened) return;
    check(t.is_open() && t.meta().rows == kSyntheticRows, "the open table reports its geometry");
    check(PleTable::queue_depth() == kPlePagesInFlight && kPlePagesInFlight == 256,
          "the configured in-flight queue depth is the claimed 256 pages");

    // Read a spread of rows and compare the raw bytes with the file.
    std::vector<uint32_t> rows;
    for (int i = 0; i < 16; ++i) rows.push_back((uint32_t) (i * 61 + 7));
    std::vector<uint8_t> raw(rows.size() * kPleRowBytes);
    const uint64_t before = t.stats().bytes_read;
    const bool g1 = t.gather_raw(rows.data(), (int) rows.size(), raw.data());
    bool bytes_ok = g1;
    for (size_t i = 0; i < rows.size() && bytes_ok; ++i)
        for (int j = 0; j < kPleRowBytes; ++j)
            if (raw[i * kPleRowBytes + (size_t) j] != row_byte((int64_t) rows[i], j)) bytes_ok = false;
    check(bytes_ok, "16 gathered rows are byte-identical to the file at data_start + row*72");

    const uint64_t read1 = t.stats().bytes_read - before;
    check(t.stats().page_reads > 0 && read1 % 4096 == 0 && read1 <= rows.size() * 2 * 4096,
          "the read is positioned and page-sized: " + std::to_string(read1) + " bytes in " +
              std::to_string(t.stats().page_reads) + " page reads");

    // Same rows again: the cache serves them, no further device bytes.
    const uint64_t before2 = t.stats().bytes_read;
    const uint64_t hits2 = t.stats().cache_hits;
    std::vector<uint8_t> raw2(raw.size());
    const bool g2 = t.gather_raw(rows.data(), (int) rows.size(), raw2.data());
    check(g2 && raw2 == raw && t.stats().bytes_read == before2 &&
              t.stats().cache_hits == hits2 + rows.size(),
          "the same rows a second time cost zero device bytes (all 16 from the cache)");

    // Decoded gather agrees with the decoder on the same raw row.
    std::vector<float> vec(16 * kPleHeadDim);
    const bool g3 = t.gather(rows.data(), 16, vec.data());
    bool vec_ok = g3;
    for (int i = 0; i < 16 && vec_ok; ++i) {
        float ref[kPleHeadDim];
        ple_decode_iq4_nl_row(raw.data() + (size_t) i * kPleRowBytes, ref);
        // Compare bits, not values: the synthetic bytes can hold a NaN f16 scale and NaN != NaN.
        if (std::memcmp(vec.data() + (size_t) i * kPleHeadDim, ref, sizeof ref) != 0) vec_ok = false;
    }
    check(vec_ok, "gather() writes 16x128 floats, head-slowest, equal to the row decoder");

    // A row that crosses a 4096-byte boundary is two page reads and still lands byte-exact.
    int64_t straddler = -1;
    for (int64_t r = 0; r < kSyntheticRows; ++r) {
        const int64_t abs = kPrefix + r * kPleRowBytes;
        if (abs % 4096 > 4096 - kPleRowBytes) {
            straddler = r;
            break;
        }
    }
    if (straddler >= 0) {
        const uint64_t b0 = t.stats().bytes_read;
        const uint64_t s0 = t.stats().straddles;
        const uint32_t one = (uint32_t) straddler;
        bool ok = t.gather_raw(&one, 1, raw.data());
        for (int j = 0; j < kPleRowBytes && ok; ++j)
            if (raw[(size_t) j] != row_byte(straddler, j)) ok = false;
        check(ok && t.stats().bytes_read - b0 == 2 * 4096 && t.stats().straddles == s0 + 1,
              "row " + std::to_string(straddler) + " straddles a page: two reads, bytes exact");
    } else {
        check(false, "the synthetic table has a straddling row");
    }

    // Out-of-range rows are zeroed and counted, and never touch the device.  The synthetic table has 32
    // padding rows after the last head; row ids at or past `rows` must not be addressed by the hash, but a
    // bad hash handed to the reader must not read anything.
    const uint64_t before3 = t.stats().bytes_read;
    const uint32_t bad[2] = {(uint32_t) kSyntheticRows, (uint32_t) kSyntheticRows + 10};
    std::memset(raw.data(), 0xAA, 2 * kPleRowBytes);
    const bool g4 = t.gather_raw(bad, 2, raw.data());
    bool zeroed = g4;
    for (size_t i = 0; i < 2 * kPleRowBytes; ++i)
        if (raw[i] != 0) zeroed = false;
    check(zeroed && t.stats().out_of_range == 2 && t.stats().bytes_read == before3,
          "an out-of-range row is zeroed and counted without a device read");

    const PleTable::Stats st = t.stats();
    check(st.bytes_read % 4096 == 0 && st.bytes_read == st.page_reads * 4096,
          "bytes_read is always page_reads * 4096 (" + std::to_string(st.bytes_read) + " bytes)");
    check(!kPleUsesFileMapping, "the reader has no mapping path (kPleUsesFileMapping == false)");

    t.close();
    check(!t.is_open(), "close() closes the read handle");

    // A non-zero row-0 offset: this is the 192-byte shard-2 landmine, tested at 4096 so it cannot pass by
    // accident.  Row 0 must be read at data_start + row*72.
    PleTable off;
    PleTableMeta mo = synthetic_meta(kPrefix);
    const bool o = off.open_synthetic(path, mo, 0, err);
    bool off_ok = o;
    if (o) {
        const uint32_t r0 = 0;
        uint8_t b0[kPleRowBytes];
        off_ok = off.gather_raw(&r0, 1, b0);
        for (int j = 0; j < kPleRowBytes && off_ok; ++j)
            if (b0[j] != row_byte(0, j)) off_ok = false;
        off.close();
    }
    check(off_ok, "row 0 is read at data_start + 0, not at byte 0 of the shard");

    // Cache budget: the cache never exceeds the requested bytes, and a small budget still serves every row.
    PleTable small;
    const size_t budget = 4096;
    const bool so = small.open_synthetic(path, m, budget, err);
    check(so && small.cache_bytes() <= budget && small.cache_entries() * 76 == small.cache_bytes(),
          "cache stays inside its byte cap: " + std::to_string(small.cache_bytes()) + " <= " +
              std::to_string(budget) + " bytes");
    if (so) {
        std::mt19937 rng(77);
        std::uniform_int_distribution<uint32_t> pick(0, (uint32_t) kSyntheticRows - 1);
        std::vector<uint32_t> many(600);
        for (uint32_t& r : many) r = pick(rng);
        std::vector<uint8_t> got(many.size() * kPleRowBytes);
        const bool gm = small.gather_raw(many.data(), (int) many.size(), got.data());
        bool many_ok = gm;
        for (size_t i = 0; i < many.size() && many_ok; ++i)
            for (int j = 0; j < kPleRowBytes; ++j)
                if (got[i * kPleRowBytes + (size_t) j] != row_byte((int64_t) many[i], j)) many_ok = false;
        check(many_ok, "600 random rows still gather byte-exact through a 4 KiB cache");
        check(small.cache_bytes() <= budget, "the cap still holds after 600 rows");
        check(small.stats().bytes_read <= many.size() * 2 * 4096, "no whole-table read: " +
                                                                      std::to_string(small.stats().bytes_read) +
                                                                      " bytes for 600 rows");

        // A long ahead/gather sequence must never push the cache past its budget.
        std::mt19937 rng2(78);
        std::uniform_int_distribution<uint32_t> pick2(0, (uint32_t) kSyntheticRows - 1);
        bool cap_ok = true;
        std::vector<uint32_t> batch(16);
        std::vector<uint8_t> got2(batch.size() * kPleRowBytes);
        uint64_t rows_done = 0;
        for (int step = 0; step < 300 && cap_ok; ++step) {
            for (uint32_t& r : batch) r = pick2(rng2);
            if (!small.ahead(batch.data(), (int) batch.size())) {
                cap_ok = false;
                break;
            }
            if (!small.gather_raw(batch.data(), (int) batch.size(), got2.data())) cap_ok = false;
            rows_done += batch.size();
            if (small.cache_bytes() > budget) cap_ok = false;
        }
        check(cap_ok, "the cache never exceeds its budget over " + std::to_string(rows_done) +
                          " ahead/gather rows (" + std::to_string(small.cache_bytes()) + " <= " +
                          std::to_string(budget) + " bytes)");
        small.close();
    }
}

/// ahead() pre-issues the next gather's pages: the same bytes come back, and the gather reaps that batch
/// instead of reading the file a second time.
void test_ahead(const fs::path& dir) {
    std::printf("ahead: pre-issued reads\n");
    const std::string path = write_table(dir / "ple-ahead.bin", kPrefix);
    PleTableMeta m = synthetic_meta(kPrefix);
    std::vector<uint32_t> rows;
    for (int i = 0; i < 16; ++i) rows.push_back((uint32_t) (i * 61 + 7));

    std::string err;
    std::vector<uint8_t> plain(rows.size() * kPleRowBytes);
    PleTable without;
    const bool o1 = without.open_synthetic(path, m, 1 << 20, err);
    const bool g1 = o1 && without.gather_raw(rows.data(), (int) rows.size(), plain.data());
    check(g1, "the plain 16-row gather reads" + (g1 ? "" : (": " + err)));
    if (o1) without.close();

    PleTable with;
    const bool o2 = with.open_synthetic(path, m, 1 << 20, err);
    check(o2, "the ahead table opens" + (o2 ? "" : (": " + err)));
    if (!o2) return;

    const uint64_t pages_before = with.stats().page_reads;
    const bool pre = with.ahead(rows.data(), (int) rows.size());
    const uint64_t pages_after_ahead = with.stats().page_reads;
    check(pre && pages_after_ahead == pages_before,
          "ahead(16) issues its pages and returns before reaping any of them");

    std::vector<uint8_t> got(rows.size() * kPleRowBytes);
    const bool g2 = with.gather_raw(rows.data(), (int) rows.size(), got.data());
    check(g1 && g2 && got == plain, "ahead(16) followed by gather returns the same bytes as a plain gather");

    std::set<uint64_t> expected;
    for (uint32_t row : rows) {
        const int64_t abs = kPrefix + (int64_t) row * kPleRowBytes;
        expected.insert((uint64_t) (abs / 4096));
        if (abs % 4096 > 4096 - kPleRowBytes) expected.insert((uint64_t) (abs / 4096 + 1));
    }
    const uint64_t pages = with.stats().page_reads - pages_before;
    check(pages == expected.size(),
          "the gather reaped ahead's " + std::to_string(expected.size()) + " unique pages with no second read (" +
              std::to_string(pages) + " pages)");

    const uint64_t pages_after_gather = with.stats().page_reads;
    std::vector<uint8_t> again(rows.size() * kPleRowBytes);
    const bool g3 = with.gather_raw(rows.data(), (int) rows.size(), again.data());
    check(g3 && again == plain && with.stats().page_reads == pages_after_gather,
          "the rows ahead prefetched stay cache hits on the next gather");
    with.close();
}

/// P2's contract: a chunk's row list is exactly the concatenation of its tokens' lists (the predecessor chain
/// carries across the chunk boundary, EOS cut included), and one gather over that list equals a gather a token.
void test_chunked_gather(const fs::path& dir) {
    std::printf("chunked hash and gather\n");
    const std::string path = write_table(dir / "ple-chunk.bin", kPrefix);
    PleTableMeta m = synthetic_meta(kPrefix);
    PleTable t;
    std::string err;
    if (!t.open_synthetic(path, m, 1 << 20, err)) {
        check(false, "the chunked table opens: " + err);
        return;
    }
    const int32_t toks[23] = {11, 12, 13, 14, 15, kPleEos, 17, 18, 19, 20, 21,
                              22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33};
    const int n = 23, chunk = 7, nhead = kPleHeads;
    std::vector<uint32_t> per_token((size_t) n * nhead), chunked((size_t) n * nhead);
    int32_t p1 = -1, p2 = -1;
    for (int i = 0; i < n; ++i) {
        ple_rows_for_context(m, toks[i], p1, p2, per_token.data() + (size_t) i * nhead);
        p2 = p1;
        p1 = toks[i];
    }
    p1 = p2 = -1;
    for (int t0 = 0; t0 < n; t0 += chunk) {
        const int c = std::min(chunk, n - t0);
        for (int r = 0; r < c; ++r) {
            ple_rows_for_context(m, toks[t0 + r], p1, p2, chunked.data() + (size_t) (t0 + r) * nhead);
            p2 = p1;
            p1 = toks[t0 + r];
        }
    }
    check(per_token == chunked, "a chunk's rows equal its tokens' rows in order (EOS cut carried across chunks)");

    for (uint32_t& r : per_token) r %= (uint32_t) kSyntheticHeadRows;
    chunked = per_token;
    // Rebuild the chunked list from the per-token list (same values) so gather compares the two call shapes.
    const size_t width = (size_t) nhead * kPleHeadDim;
    std::vector<float> one((size_t) n * width), many((size_t) n * width);
    bool per_ok = true;
    for (int i = 0; i < n; ++i)
        per_ok = per_ok && t.gather(per_token.data() + (size_t) i * nhead, nhead, one.data() + (size_t) i * width);
    bool chunk_ok = true;
    for (int t0 = 0; t0 < n; t0 += chunk) {
        const int c = std::min(chunk, n - t0);
        chunk_ok = chunk_ok && t.gather(chunked.data() + (size_t) t0 * nhead, c * nhead,
                                        many.data() + (size_t) t0 * width);
    }
    check(per_ok && chunk_ok && std::memcmp(one.data(), many.data(), one.size() * sizeof(float)) == 0,
          "one gather over 7 tokens' rows equals 7 single-token gathers, bit for bit");
    t.close();
}

/// The streaming guarantee over 200 decode tokens: 16 rows a token, never more than two pages a row, and the
/// byte count is the device's, not the table's.
void test_streaming(const fs::path& dir, const std::string& path) {
    std::printf("streaming: bytes a decode token over 200 steps\n");
    PleTable t;
    std::string err;
    PleTableMeta m = synthetic_meta(kPrefix);
    if (!t.open_synthetic(path, m, 1 << 20, err)) {
        check(false, "the streaming table opens: " + err);
        return;
    }
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int32_t> tok(0, 1000);  // only the head rows this synthetic table owns
    uint64_t before = t.stats().bytes_read;
    uint64_t rows_i = 0;
    const int steps = 200;
    int32_t prev1 = -1, prev2 = -1;
    for (int i = 0; i < steps; ++i) {
        const int32_t id = tok(rng);
        uint32_t rows[kPleHeads];
        t.rows_for_context(id, prev1, prev2, rows);
        for (int h = 0; h < kPleHeads; ++h) rows[h] %= (uint32_t) kSyntheticHeadRows;
        std::vector<float> emb((size_t) kPleHeads * kPleHeadDim);
        if (!t.gather(rows, kPleHeads, emb.data())) {
            check(false, "gather at step " + std::to_string(i));
            break;
        }
        rows_i += kPleHeads;
        prev2 = prev1;
        prev1 = id;
    }
    const uint64_t used = t.stats().bytes_read - before;
    const double per_token = (double) used / steps;
    const double per_row = (double) used / (double) rows_i;
    check(used % 4096 == 0, "every byte read is a whole 4096-byte page (" + std::to_string(used) + " bytes)");
    check(per_row <= 2.0 * 4096.0,
          "bytes a row stay within two pages (a straddle): " + std::to_string(per_row) + " B/row");
    check(per_token <= 16.0 * 2.0 * 4096.0,
          "bytes a 16-row token stay within 16 two-page rows: " + std::to_string(per_token) + " B/token");
    std::printf("  streaming: %llu bytes for %d tokens = %.0f B/token, %.0f B/row, %llu hits, %llu misses\n",
                (unsigned long long) used, steps, per_token, per_row,
                (unsigned long long) t.stats().cache_hits, (unsigned long long) t.stats().cache_misses);
    t.close();
}

/// The two subsystem labels, their startup lines and their per-request lines, from the reader's counters.
void test_subsystem_lines(const fs::path& dir) {
    std::printf("subsystem log lines\n");
    PleTable closed;
    check(closed.open_line().empty(), "a closed table has no PLE line");
    check(ple_live_table() == nullptr, "a synthetic open is not the process's live table");

    const std::string path = write_table(dir / "ple-lines.bin", kPrefix);
    PleTable t;
    std::string err;
    PleTableMeta m = synthetic_meta(kPrefix);
    const size_t budget = size_t(8) << 20;
    const bool o = t.open_synthetic(path, m, budget, err);
    check(o, "the line test's table opens" + (o ? "" : (": " + err)));
    if (!o) return;

    const std::string line = t.open_line();
    char gib[32];
    std::snprintf(gib, sizeof gib, "%.2f GiB",
                  (double) kSyntheticRows * kPleRowBytes / (double) (size_t(1) << 30));
    check(line.rfind("ple: ", 0) == 0, "the table's line carries its own ple: label: " + line);
    check(line.find(std::to_string(kSyntheticRows) + " rows x " + std::to_string(kPleHeadDim) + " iq4_nl") !=
              std::string::npos,
          "the row count and shape come from the table that was opened");
    check(line.find(gib) != std::string::npos && line.find("160003584") == std::string::npos,
          "the GiB size is rows x stride, not the FACTS constant");
    check(line.find("cache " + std::to_string(t.cache_bytes() >> 20) + " MiB") != std::string::npos,
          "the cache size is the budget open() actually rounded to");
    check(line.find("no mapping") != std::string::npos, "the line says the table is not mapped");
    // The reader's builder is the only startup summary: one line, one ple: label, no second "table streamed"
    // fragment the unit would print beside it.
    check(line.find('\n') == std::string::npos && line.find("streamed from") != std::string::npos,
          "the startup summary is exactly one streamed-table line");

    // Per request, from the counters this request moved, not from a constant.
    const PleTable::Stats before = t.stats();
    const uint32_t rows[4] = {0u, 10u, 100u, 1000u};
    std::vector<uint8_t> raw(4 * kPleRowBytes);
    const bool got = t.gather_raw(rows, 4, raw.data());
    const uint64_t pages = t.stats().page_reads - before.page_reads;
    const uint64_t bytes = t.stats().bytes_read - before.bytes_read;
    const std::string req = ple_request_line(t, before, 4, 2.0);
    char pages_s[48], mib_s[48];
    std::snprintf(pages_s, sizeof pages_s, "%llu pages read", (unsigned long long) pages);
    std::snprintf(mib_s, sizeof mib_s, "%.2f MiB", (double) bytes / (1024.0 * 1024.0));
    check(got && req.rfind("ple: ", 0) == 0, "a request that read rows gets a ple: line: " + req);
    check(req.find(pages_s) != std::string::npos && req.find(mib_s) != std::string::npos,
          "the page and MiB numbers are this request's counters");
    check(req.find("cache hit") != std::string::npos, "a used table reports its cache share");
    const PleTable::Stats quiet = t.stats();
    check(ple_request_line(t, quiet, 1, 1.0).empty(), "a request that read no row gets no PLE line");

    // The repeat lookup's labels: its own lines, distinct from the table's.
    const std::string start = strata::poly::lookup_start_line(true, 2, 8, 7);
    check(start == "lookup: repeat match 2, window 8, guesses 7, no weights",
          "the lookup's start line carries the flags it runs with: " + start);
    check(strata::poly::lookup_start_line(false, 2, 8, 7) == "lookup: off", "an off lookup says off");
    const std::string looked = strata::poly::lookup_request_line(41, 33, 10);
    check(looked == "lookup: 41 proposals, 33 accepted (80%), 3.3 tokens/step",
          "the lookup's request line comes from its proposal counters: " + looked);
    check(strata::poly::lookup_request_line(0, 0, 0).empty(), "a request that proposed nothing gets no lookup line");
    check(line.rfind("lookup:", 0) != 0 && start.rfind("ple:", 0) != 0,
          "the PLE and lookup labels are distinct");
}

void test_real(const std::string& path) {
    std::printf("real shard-2 check\n");
    PleTable t;
    std::string err;
    const bool o = t.open(path, PleTableMeta::facts(), kPleDefaultCacheBytes, err);
    check(o, "the real table opens through the production checks" + (o ? "" : (": " + err)));
    if (!o) return;

    const uint32_t rows[3] = {0u, 50000000u, 160003000u};
    std::vector<uint8_t> raw(3 * kPleRowBytes);
    const bool g = t.gather_raw(rows, 3, raw.data());

    // An independent oracle: a buffered seek and read of the same three rows.
    std::ifstream f(path, std::ios::binary);
    bool same = g && f.good();
    for (int i = 0; i < 3 && same; ++i) {
        uint8_t want[kPleRowBytes];
        f.seekg((std::streamoff) (t.meta().file_offset() + (int64_t) rows[i] * kPleRowBytes));
        f.read((char*) want, kPleRowBytes);
        if (!f || std::memcmp(want, raw.data() + (size_t) i * kPleRowBytes, kPleRowBytes) != 0) same = false;
    }
    check(same, "gathered real rows are byte-identical to a plain buffered read at the same offsets");

    const uint64_t read = t.stats().bytes_read;
    check(g && read == 3 * 4096, "three distant real rows cost three 4 KiB reads (" + std::to_string(read) + " bytes)");
    check(read < 32768, "the real-file check read less than 32 KiB, not the 10.73 GiB table");
    std::printf("  real rows gathered; bytes read: %llu\n", (unsigned long long) read);
    t.close();
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("qwen4_ple_test: hash + dequant + unbuffered reader (synthetic; no GPU, no model)\n");
    test_hash_rules();
    test_iq4_nl_decode();
    test_formats();
    test_block_math();

    TempDir dir;
    const std::string small = write_table(dir.path / "ple-refusal.bin", 0);
    test_refusals(small);
    test_shape_note(dir.path);
    test_reader(dir.path);
    test_ahead(dir.path);
    test_chunked_gather(dir.path);
    test_streaming(dir.path, write_table(dir.path / "ple-stream.bin", kPrefix));
    test_subsystem_lines(dir.path);

    std::string real = argc > 1 ? argv[1] : "";
    if (real.empty()) {
        const char* env = std::getenv("QWEN4_PLE_SHARD2");
        if (env != nullptr) real = env;
    }
    if (!real.empty()) {
        test_real(real);
    } else {
        std::printf("real shard-2 check: skipped (pass the shard path or set QWEN4_PLE_SHARD2)\n");
    }

    std::printf("%s: %d failure%s\n", g_fail == 0 ? "PASS" : "FAIL", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}
