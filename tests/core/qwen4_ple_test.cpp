// tests/core/qwen4_ple_test.cpp - Qwen4's PLE hash, IQ4_NL row decode and the table reader (mapped by default,
// positioned with HYPER_PLE_MMAP=0), on a synthetic 72-byte-row table in a temp folder.  No GPU, no model,
// no 10.7 GiB download.
//
// The optional real-file check takes the shard-2 path as argv[1] (or QWEN4_PLE_SHARD2): it opens the real
// table through the production checks, reads three rows and asserts the byte count is three 4 KiB pages.
#include "ple/qwen4_ple.hpp"
#include "ple/qwen4_ple_block.hpp"
#include "model/qwen4_layout.hpp"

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
using namespace hyper::qwen4;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// Sets or clears one environment variable for this process, so both backings can be opened in one run.
void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

/// Restores one environment variable when the scope ends.
struct EnvGuard {
    std::string name;
    std::string old;
    bool had = false;
    EnvGuard(const char* n, const char* v) : name(n) {
        const char* cur = std::getenv(n);
        had = cur != nullptr;
        old = cur != nullptr ? cur : "";
        set_env(n, v);
    }
    ~EnvGuard() { set_env(name.c_str(), had ? old.c_str() : nullptr); }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("hyper-qwen4-ple-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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

/// T154: the PLE row is sized from the tensor's own type, never the trunk's quant type.  A synthetic header
/// whose trunk is Q4_K and whose PLE tensor is Q8_0 must load with a 136-byte row; a PLE type with no row
/// decoder is refused by its id and its tensor name; IQ4_NL stays 72 bytes a row (10.73 GiB in total).
void test_ple_tensor_type(const fs::path& dir) {
    std::printf("PLE row sized from its tensor, not the trunk\n");
    hyper::Qwen4Shape s;

    hyper::TensorInfo trunk;
    trunk.name = "per_layer_token_embd.weight";
    trunk.type = 12;  // Q4_K: a plausible trunk quant, and no PLE row decoder
    trunk.shape = {128, (uint64_t) kPleRows};
    hyper::read_qwen4_ple_tensor(trunk, s);
    check(s.ple_type == 12 && s.ple_row_bytes == 0,
          "a Q4_K PLE tensor records type 12 and no stride (the trunk type does not size the row)");

    hyper::TensorInfo q8;
    q8.name = "per_layer_token_embd.weight";
    q8.type = kPleQ8_0;
    q8.shape = {128, (uint64_t) kPleRows};
    hyper::read_qwen4_ple_tensor(q8, s);
    check(s.ple_type == kPleQ8_0 && s.ple_row_bytes == 136,
          "a Q8_0 PLE tensor sizes its row at 136 bytes, not the trunk's");

    hyper::TensorInfo iq;
    iq.name = "per_layer_token_embd.weight";
    iq.type = kPleIQ4_NL;
    iq.shape = {128, (uint64_t) kPleRows};
    hyper::read_qwen4_ple_tensor(iq, s);
    check(s.ple_type == kPleIQ4_NL && s.ple_row_bytes == kPleRowBytes &&
              s.ple_row_bytes * (int64_t) kPleRows == 11520258048ll,
          "IQ4_NL stays 72 bytes a row: 160003584 rows x 72 is 11520258048 bytes (10.73 GiB)");

    // The refusal names the type id and the tensor, before a file is touched.
    const std::string refused = ple_type_refusal(12, "per_layer_token_embd.weight");
    check(refused.find("12") != std::string::npos && refused.find("per_layer_token_embd.weight") != std::string::npos,
          "an unsupported PLE type is refused by id and tensor name: " + refused);
    {
        PleTableMeta bad = PleTableMeta::facts();
        bad.type = 12;
        std::string err;
        PleTable t;
        const bool r = !t.open((dir / "ple-q4k.bin").string(), bad, 1 << 20, err);
        check(r && err.find("per_layer_token_embd.weight") != std::string::npos &&
                  err.find("12") != std::string::npos,
              "the opener refuses a Q4_K PLE type by name" + (r ? std::string() : (": " + err)));
    }

    // A Q8_0 table at the tensor's 136-byte stride loads, and its row is read at that stride.
    const fs::path path = dir / "ple-q8.bin";
    const int stride = 136;
    const int64_t rows = 32;
    std::vector<uint8_t> one((size_t) stride);
    for (int j = 0; j < stride; ++j) one[(size_t) j] = (uint8_t) (j * 5 + 3);
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        for (int64_t r = 0; r < rows; ++r) f.write((const char*) one.data(), stride);
    }

    // A row_bytes that disagrees with the PLE type is a stale trunk stride: refused, naming both.
    {
        PleTableMeta stale = PleTableMeta::facts();
        stale.type = kPleQ8_0;
        stale.row_bytes = kPleRowBytes;  // the trunk's 72-byte row, wrongly applied to Q8_0
        std::string err;
        PleTable t;
        const bool r = !t.open(path.string(), stale, 1 << 20, err);
        check(r && err.find("72") != std::string::npos && err.find("136") != std::string::npos,
              "a stride that disagrees with the PLE type is refused, naming both" +
                  (r ? std::string() : (": " + err)));
    }

    hyper::Qwen4Shape s2;
    hyper::read_qwen4_ple_tensor(q8, s2);
    PleTableMeta m = PleTableMeta::facts();
    m.data_start = 0;
    m.tensor_offset = 0;
    m.rows = rows;
    m.type = s2.ple_type;
    m.row_bytes = s2.ple_row_bytes;
    for (int h = 0; h < kPleHeads; ++h) {
        m.head_offset[h] = h * 2;
        m.head_vocab[h] = 2;
    }
    PleTable t;
    std::string err;
    const bool o = t.open_synthetic(path.string(), m, 1 << 20, err);
    check(o && t.is_open() && t.meta().stride() == 136,
          "a Q8_0 PLE table opens with the tensor's 136-byte row" + (o ? "" : (": " + err)));
    if (o) {
        const uint32_t r = 1;
        std::vector<uint8_t> got((size_t) stride);
        check(t.gather_raw(&r, 1, got.data()) && got == one,
              "the 136-byte row is read at tensor_offset + row * 136, not at the FACTS 72");
        t.close();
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

/// The fused post-op against the split sequence on the same inputs.  The split side is written here from
/// the header's scalar rules (norm, gate, tap, weight) the way ple_norm, ple_gate and ple_conv read them;
/// the fused side is ple_postops_ref, the sequence the two fused launches run.  m = 1, 2, 4 and 32, the
/// prefill chunk width.
void test_fused_postops() {
    std::printf("PLE fused post-op: two-launch path against the split sequence\n");
    // The conv+add launch shape.  One row is hc * e = 8192 independent values; the old 256-thread grid
    // covered them with 32 blocks, so this pins the 128-thread grid that fills the 46-SM rig with 64.
    check(ple_postops_conv_blocks(1, 4, 2048) == 64, "a one-row conv+add is 64 blocks, not the old 32");
    check(ple_postops_conv_blocks(1, 4, 2048) > 46, "a one-row conv+add covers the rig's 46 SMs with blocks");
    check(ple_postops_conv_blocks(8, 4, 2048) == 512, "an eight-row conv+add grows with the rows, one thread a value");
    check(ple_postops_conv_blocks(0, 4, 2048) == 0, "no rows, no conv+add block");
    const int hc = 4, e = 16, taps = 4, dil = 3, hist = (taps - 1) * dil, ring_rows = 32;
    const size_t hce = (size_t) hc * (size_t) e;
    const int64_t pos0 = 40;  // not a ring multiple: the history gather has to wrap
    const float eps = 1e-6f;
    std::mt19937 rng(9001u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const auto rel_gap = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) return 1e9f;
        float worst = 0.f;
        for (size_t i = 0; i < a.size(); ++i) {
            const float d = std::fabs(a[i] - b[i]);
            const float s = std::fmax(1.f, std::fmax(std::fabs(a[i]), std::fabs(b[i])));
            worst = std::fmax(worst, d / s);
        }
        return worst;
    };

    const int widths[4] = {1, 2, 4, 32};
    for (int wi = 0; wi < 4; ++wi) {
        const int rows = widths[wi];
        const size_t rowsf = (size_t) rows * hce;
        std::vector<float> key(rowsf), query(rowsf), value((size_t) rows * (size_t) e);
        std::vector<float> gamk(hce), gamq(hce), gamc(hce), w((size_t) e * (size_t) taps);
        std::vector<float> ring0((size_t) ring_rows * hce, 0.f), r0(rowsf);
        for (size_t i = 0; i < rowsf; ++i) {
            key[i] = dist(rng);
            query[i] = dist(rng);
            r0[i] = dist(rng);
        }
        for (size_t i = 0; i < value.size(); ++i) value[i] = dist(rng);
        for (size_t i = 0; i < hce; ++i) {
            gamk[i] = 0.5f + 0.01f * (float) (i % 7);
            gamq[i] = 0.7f + 0.01f * (float) (i % 5);
            gamc[i] = 0.9f + 0.01f * (float) (i % 3);
        }
        for (size_t i = 0; i < w.size(); ++i) w[i] = dist(rng);
        // Only the positions before pos0 hold ring rows: exactly the history the gather must find.
        for (int i = 0; i < hist; ++i) {
            const int64_t p = pos0 - hist + i;
            if (p < 0) continue;
            float* dst = ring0.data() + (size_t) (p % ring_rows) * hce;
            for (size_t j = 0; j < hce; ++j) dst[j] = dist(rng);
        }

        // The split sequence: prefill the conv scratch from the ring, then norm, gate, norm, conv, add.
        const auto split_norm = [&](const float* x, const float* g, float* out, int n) {
            float ss = 0.f;
            for (int i = 0; i < n; ++i) ss += x[i] * x[i];
            const float inv = 1.f / std::sqrt(ss / (float) n + eps);
            for (int i = 0; i < n; ++i) out[i] = x[i] * inv * g[i];
        };
        std::vector<float> s_keyn(rowsf), s_qn(rowsf), s_gated(rowsf);
        std::vector<float> s_norm((size_t) (hist + rows) * hce, 0.f);
        std::vector<float> s_ring = ring0, s_r = r0;
        for (int i = 0; i < hist; ++i) {
            const int64_t p = pos0 - hist + i;
            if (p < 0) continue;
            const float* src = s_ring.data() + (size_t) (p % ring_rows) * hce;
            std::copy(src, src + hce, s_norm.begin() + (size_t) i * hce);
        }
        for (int row = 0; row < rows; ++row) {
            const size_t rb = (size_t) row * hce;
            for (int c = 0; c < hc; ++c) {
                const size_t off = rb + (size_t) c * (size_t) e;
                const size_t co = (size_t) c * (size_t) e;
                split_norm(key.data() + off, gamk.data() + co, s_keyn.data() + off, e);
                split_norm(query.data() + off, gamq.data() + co, s_qn.data() + off, e);
                float dot = 0.f;
                for (int i = 0; i < e; ++i) dot += s_keyn[off + (size_t) i] * s_qn[off + (size_t) i];
                const float g = ple_gate_of(dot / std::sqrt((float) e));
                for (int i = 0; i < e; ++i)
                    s_gated[off + (size_t) i] =
                        value[(size_t) row * (size_t) e + (size_t) i] * g;
            }
            for (int c = 0; c < hc; ++c) {
                const size_t off = rb + (size_t) c * (size_t) e;
                const size_t co = (size_t) c * (size_t) e;
                split_norm(s_gated.data() + off, gamc.data() + co,
                           s_norm.data() + (size_t) (hist + row) * hce + co, e);
            }
        }
        for (int row = 0; row < rows; ++row) {
            const size_t rb = (size_t) row * hce;
            for (int c = 0; c < hc; ++c) {
                for (int i = 0; i < e; ++i) {
                    const size_t ci = (size_t) c * (size_t) e + (size_t) i;
                    float acc = 0.f;
                    for (int k = 0; k < taps; ++k) {
                        const int src = ple_conv_source_row(hist, row, k, taps, dil);
                        if (src < 0) continue;
                        acc += w[ple_conv_weight_index(i, k, taps)] * s_norm[(size_t) src * hce + ci];
                    }
                    const float silu = acc / (1.f + std::exp(-acc));
                    s_r[rb + ci] += s_gated[rb + ci] + silu;
                }
            }
            std::copy(s_norm.begin() + (size_t) (hist + row) * hce,
                      s_norm.begin() + (size_t) (hist + row + 1) * hce,
                      s_ring.begin() + (size_t) ((pos0 + row) % ring_rows) * hce);
        }

        // The fused sequence, the same inputs and the same scratch shape.
        std::vector<float> f_keyn(rowsf), f_qn(rowsf), f_gated(rowsf);
        std::vector<float> f_norm((size_t) (hist + rows) * hce, 0.f);
        std::vector<float> f_ring = ring0, f_r = r0;
        ple_postops_ref(key.data(), query.data(), value.data(), gamk.data(), gamq.data(), gamc.data(),
                        w.data(), f_keyn.data(), f_qn.data(), f_gated.data(), f_norm.data(), f_ring.data(),
                        ring_rows, pos0, f_r.data(), hc, e, taps, dil, rows, hist, eps);

        const std::string tag = " (m=" + std::to_string(rows) + ")";
        check(rel_gap(f_keyn, s_keyn) <= 1e-5f, "fused normed key equals the split norm" + tag);
        check(rel_gap(f_qn, s_qn) <= 1e-5f, "fused normed query equals the split norm" + tag);
        check(rel_gap(f_gated, s_gated) <= 1e-5f, "fused gate and value broadcast equal the split" + tag);
        check(rel_gap(f_norm, s_norm) <= 1e-5f, "fused conv input equals the split norm(gated)" + tag);
        check(rel_gap(f_r, s_r) <= 1e-5f, "fused conv, silu and residual add equal the split" + tag);
        check(rel_gap(f_ring, s_ring) <= 1e-5f, "fused ring write by position equals the split's" + tag);
    }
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
    // The shipped default budget must buy its full bytes: the set count is the budget over eight entries of
    // 76 bytes (72-byte row plus its key) with no rounding, because the index is mixed and taken modulo the
    // count.  A budget that does not divide exactly is the 152-MiB-of-256 regression, in reverse.
    constexpr size_t kEntry = 4 + 72;
    check(kPleDefaultCacheBytes == (size_t(608) << 20),
          "the PLE row cache default is 608 MiB");
    check(kPleDefaultCacheBytes / (size_t(8) * kEntry) == (size_t(1) << 20),
          "the PLE row cache default divides into 2^20 sets of eight rows");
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
    check(PleTable::queue_depth() == kPlePagesInFlight,
          "the configured in-flight queue depth is the constant the slab and the slot arrays use (" +
              std::to_string(kPlePagesInFlight) + " pages)");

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

    // A mapped cold gather queues its pages before copying them, so the misses overlap instead of paying
    // the device's latency once each.  HYPER_PLE_PREFETCH=0 is the control arm and changes no byte.
    if (t.is_mapped()) {
        check(t.stats().prefetch_calls > 0,
              "a mapped gather prefetches its pages in batches (" + std::to_string(t.stats().prefetch_calls) +
                  " calls for 16 rows)");
        PleTable off;
        std::string off_err;
        EnvGuard no_prefetch("HYPER_PLE_PREFETCH", "0");
        const bool off_open = off.open_synthetic(path, m, 1 << 20, off_err);
        std::vector<uint8_t> raw_off(raw.size());
        const bool off_gather = off_open && off.gather_raw(rows.data(), (int) rows.size(), raw_off.data());
        check(off_gather && raw_off == raw && off.stats().prefetch_calls == 0,
              "HYPER_PLE_PREFETCH=0 reads the same rows with no prefetch call" +
                  (off_gather ? std::string() : (": " + off_err)));
    }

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
    check(t.open_line().find(t.is_mapped() ? "mapped" : "no mapping") != std::string::npos,
          "the startup line names the backing the table was opened with");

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
    EnvGuard positioned("HYPER_PLE_MMAP", "0");  // the ahead ticket is the positioned path's contract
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

/// warm_rows_async(): the pool fills the ROW cache for a token's rows, so the next gather is a pure hit.
/// prefault_async() only touched pages; the gather then paid the fault and the copy on the compute thread.
/// Pinned here: the warmed rows come back byte-identical, the gather hits every one of them and touches no
/// page, the call itself returns before any insert (it queues, it does not block), and HYPER_PLE_WARM_ROWS=0
/// is today's behaviour (the gather misses every row).  A revert to page-only warming fails the hit count.
void test_warm_rows(const fs::path& dir) {
    std::printf("warm rows on the pool\n");
    const std::string path = write_table(dir / "ple-warm.bin", kPrefix);
    PleTableMeta m = synthetic_meta(kPrefix);
    std::vector<uint32_t> rows;
    for (int i = 0; i < 16; ++i) rows.push_back((uint32_t) (i * 97 + 11));

    std::string err;
    std::vector<uint8_t> plain(rows.size() * kPleRowBytes);
    PleTable without;
    const bool o1 = without.open_synthetic(path, m, 1 << 20, err);
    const bool g1 = o1 && without.gather_raw(rows.data(), (int) rows.size(), plain.data());
    check(g1, "the reference 16-row gather reads" + (g1 ? "" : (": " + err)));
    const uint64_t ref_pages = o1 ? without.stats().page_reads : 0;
    if (o1) without.close();
    check(ref_pages > 0, "the reference gather touches pages (the rows are not warm)");

    PleTable warm;
    const bool o2 = warm.open_synthetic(path, m, 1 << 20, err);
    check(o2, "the warm table opens" + (o2 ? "" : (": " + err)));
    if (!o2) return;

    // Queued, not performed: the call returns with the pool still to do the work.  The insert is checked
    // through the gather below, which is the only consumer of the row cache, so this pins "never blocks"
    // without a wall clock.
    warm.warm_rows_async(rows.data(), rows.size());
    check(warm.stats().cache_hits == 0 && warm.stats().page_reads == 0,
          "warm_rows_async() queues its rows and returns without gathering on the caller");
    warm.prefault_wait();

    std::vector<uint8_t> got(rows.size() * kPleRowBytes);
    const bool g2 = warm.gather_raw(rows.data(), (int) rows.size(), got.data());
    check(g1 && g2 && got == plain, "a warmed gather returns the same bytes as a plain gather");
    check(warm.stats().page_reads == 0,
          "the gather of warmed rows touches no page (" + std::to_string(warm.stats().page_reads) + " read)");
    check(warm.stats().cache_hits == rows.size(),
          "every warmed row is a cache hit (" + std::to_string(warm.stats().cache_hits) + " of " +
              std::to_string(rows.size()) + ")");
    warm.close();

    // The control arm: the same call inserts nothing, and the gather pays every page as it does today.
    {
        EnvGuard off("HYPER_PLE_WARM_ROWS", "0");
        PleTable cold;
        const bool o3 = cold.open_synthetic(path, m, 1 << 20, err);
        check(o3, "the control table opens" + (o3 ? "" : (": " + err)));
        if (o3) {
            cold.warm_rows_async(rows.data(), rows.size());
            cold.prefault_wait();
            std::vector<uint8_t> same(rows.size() * kPleRowBytes);
            const bool g3 = cold.gather_raw(rows.data(), (int) rows.size(), same.data());
            check(g1 && g3 && same == plain, "HYPER_PLE_WARM_ROWS=0 returns the same bytes");
            check(cold.stats().cache_hits == 0 && cold.stats().page_reads == ref_pages,
                  "HYPER_PLE_WARM_ROWS=0 is the control arm: no row is warmed, every page is read (" +
                      std::to_string(cold.stats().page_reads) + " pages)");
            cold.close();
        }
    }
}

/// A batch whose completion is lost must recover: the port is abandoned, the file reopened buffered, and the
/// batch retried once.  HYPER_QWEN4_PLE_FAULT injects that loss without waiting for the 8 s deadline, so the
/// test is fast and deterministic: "1" loses the first batch (the retry reads), "2" loses every batch (the
/// retry fails and the reason is reported).  Without the recovery the second gather below fails instantly on
/// a sticky io_lost, which is the engine bug this test pins.
void test_lost_completion(const fs::path& dir) {
    std::printf("lost completion: reopen and retry\n");
    EnvGuard positioned("HYPER_PLE_MMAP", "0");   // the batch and its completion port live on the positioned path
    EnvGuard no_fault("HYPER_QWEN4_PLE_FAULT", nullptr);  // the reference must not inherit a fault from the host
    const std::string path = write_table(dir / "ple-lost.bin", kPrefix);
    PleTableMeta m = synthetic_meta(kPrefix);
    std::vector<uint32_t> rows;
    for (int i = 0; i < 16; ++i) rows.push_back((uint32_t) (i * 61 + 7));
    std::vector<uint32_t> rows2;
    for (int i = 0; i < 16; ++i) rows2.push_back((uint32_t) (i * 57 + 11));

    // Reference bytes from a clean table, through the same gather the armed tables make below.
    std::vector<uint8_t> reference(rows.size() * kPleRowBytes);
    {
        PleTable clean;
        std::string err;
        const bool o = clean.open_synthetic(path, m, 1 << 20, err);
        const bool g = o && clean.gather_raw(rows.data(), (int) rows.size(), reference.data());
        check(g, "the reference gather reads" + (g ? "" : (": " + err)));
        if (o) clean.close();
    }

    // Mode 1: the first batch after open loses its completion; the retry reads, and the next gather runs.
    {
        EnvGuard fault("HYPER_QWEN4_PLE_FAULT", "1");
        PleTable t;
        std::string err;
        const bool o = t.open_synthetic(path, m, 1 << 20, err);
        check(o, "a table with the fault armed opens (the probe is not the injected batch)" +
                     (o ? std::string() : (": " + err)));
        if (o) {
            std::vector<uint8_t> got(rows.size() * kPleRowBytes);
            const bool g1 = t.gather_raw(rows.data(), (int) rows.size(), got.data());
            check(g1 && got == reference, "a lost first batch is retried on the fresh port with the same bytes");
            check(g1 && t.last_error().empty(), "a recovered gather reports no error");
            std::vector<uint8_t> got2(rows2.size() * kPleRowBytes);
            const bool g2 = t.gather_raw(rows2.data(), (int) rows2.size(), got2.data());
            bool exact = g2;
            for (size_t i = 0; i < rows2.size() && exact; ++i)
                for (int j = 0; j < kPleRowBytes; ++j)
                    if (got2[i * kPleRowBytes + (size_t) j] != row_byte((int64_t) rows2[i], j)) exact = false;
            check(exact, "the next gather after a recovered batch also succeeds (the stream is trusted again)");
            t.close();
        }
    }

    // Mode 2: every batch loses its completion, so the single retry fails too and the reason is kept.
    {
        EnvGuard fault("HYPER_QWEN4_PLE_FAULT", "2");
        PleTable t;
        std::string err;
        const bool o = t.open_synthetic(path, m, 1 << 20, err);
        check(o, "a table with the fault made permanent opens");
        if (o) {
            std::vector<uint8_t> got(rows.size() * kPleRowBytes, 0xAA);
            const bool g = t.gather_raw(rows.data(), (int) rows.size(), got.data());
            check(!g, "a completion that never recovers fails the gather instead of returning bytes");
            check(!t.last_error().empty(), "the failed gather carries a reason: " + t.last_error());
            check(t.last_error().find("completion") != std::string::npos,
                  "the reason names the completion stream");
            t.close();
        }
    }

    // The fault withdrawn: a fresh table reads the reference bytes again.
    {
        PleTable t;
        std::string err;
        const bool o = t.open_synthetic(path, m, 1 << 20, err);
        std::vector<uint8_t> got(rows.size() * kPleRowBytes);
        const bool g = o && t.gather_raw(rows.data(), (int) rows.size(), got.data());
        check(g && got == reference, "a fresh table after the fault is withdrawn reads the reference bytes again");
        if (o) t.close();
    }
}

/// The default backing is the file mapping; the positioned reads are the control arm with HYPER_PLE_MMAP=0,
/// and both return the same bytes while touching the same pages.  This fails if the default reverts.
void test_mapping(const fs::path& dir) {
    std::printf("backing: the mapped default against the positioned arm\n");
    const std::string path = write_table(dir / "ple-map.bin", kPrefix);
    PleTableMeta m = synthetic_meta(kPrefix);
    std::string err;

    std::vector<uint32_t> rows;
    for (int i = 0; i < 24; ++i) rows.push_back((uint32_t) (i * 37 + 5));
    std::vector<uint8_t> got(rows.size() * kPleRowBytes);
    std::vector<uint32_t> next_rows;
    for (int i = 0; i < 24; ++i) next_rows.push_back((uint32_t) (kSyntheticHeadRows - 1 - i * 11));

    // The decision: an unset variable means the mapping, and the line says so.
    PleTable mapped;
    {
        EnvGuard unset("HYPER_PLE_MMAP", nullptr);
        const bool om = mapped.open_synthetic(path, m, 1 << 20, err);
        check(om && mapped.is_mapped(), "open without HYPER_PLE_MMAP maps the table" +
                                            (om ? std::string() : (": " + err)));
        if (!om) return;
        const std::string line = mapped.open_line();
        check(line.find("mapped, OS page cache") != std::string::npos && line.find("no mapping") == std::string::npos,
              "the startup line says the table is mapped: " + line);
        check(mapped.stats().page_reads == 0, "open touches no row and reads no page");

        const bool g = mapped.gather_raw(rows.data(), (int) rows.size(), got.data());
        bool exact = g;
        for (size_t i = 0; i < rows.size() && exact; ++i)
            for (int j = 0; j < kPleRowBytes; ++j)
                if (got[i * (size_t) kPleRowBytes + (size_t) j] != row_byte((int64_t) rows[i], j)) exact = false;
        check(exact, "a mapped gather is byte-identical to the file at data_start + row*72");

        const uint64_t map_pages = mapped.stats().page_reads;
        const uint64_t map_bytes = mapped.stats().bytes_read;
        check(map_pages > 0 && map_bytes == map_pages * 4096 && map_bytes <= rows.size() * 2 * 4096,
              "a mapped gather accounts whole 4096-byte pages (" + std::to_string(map_pages) + " pages)");

        // ahead() warms the OS cache and the row cache; the gather after it costs nothing.
        const bool pre = mapped.ahead(next_rows.data(), (int) next_rows.size());
        const uint64_t after_ahead = mapped.stats().bytes_read;
        std::vector<uint8_t> got_next(next_rows.size() * kPleRowBytes);
        const bool g2 = mapped.gather_raw(next_rows.data(), (int) next_rows.size(), got_next.data());
        check(pre && g2 && mapped.stats().bytes_read == after_ahead,
              "ahead() on the mapping warms the rows: the next gather reads no page");

        // prefault() faults a call's pages in, four threads at a time, without copying or caching a row: it is
        // what keeps a prompt pass from paying a demand fault a page on the gather's own thread.  The mapped
        // arm counts the unique pages it touched; the positioned control does nothing (its ahead() batches).
        std::vector<uint32_t> far_rows;
        for (int i = 0; i < 32; ++i) far_rows.push_back((uint32_t) (kSyntheticHeadRows - 2 - i * 13));
        const uint64_t pf0 = mapped.stats().prefault_pages;
        mapped.prefault(far_rows.data(), far_rows.size(), 4);
        const uint64_t pf = mapped.stats().prefault_pages - pf0;
        check(pf > 0 && pf <= far_rows.size() * 2,
              "prefault() on the mapping faults the rows' unique pages (" + std::to_string(pf) + " pages)");
        std::vector<uint8_t> got_far(far_rows.size() * kPleRowBytes);
        const bool g4 = mapped.gather_raw(far_rows.data(), (int) far_rows.size(), got_far.data());
        bool far_exact = g4;
        for (size_t i = 0; i < far_rows.size() && far_exact; ++i)
            for (int j = 0; j < kPleRowBytes; ++j)
                if (got_far[i * (size_t) kPleRowBytes + (size_t) j] != row_byte((int64_t) far_rows[i], j))
                    far_exact = false;
        check(far_exact, "a prefaulted gather is still byte-identical to the file");
        {
            // The asynchronous arm queues the same unique pages and prefault_wait() drains them; it is what a
            // prompt read calls once for its whole span, so later chunks compute while the pages fault in.
            const uint64_t pa = mapped.stats().prefault_pages;
            mapped.prefault_async(far_rows.data(), far_rows.size());
            mapped.prefault_wait();
            const uint64_t queued = mapped.stats().prefault_pages - pa;
            check(queued > 0 && queued <= far_rows.size() * 2,
                  "prefault_async() queues the rows' unique pages and prefault_wait() drains them (" +
                      std::to_string(queued) + " pages)");
        }
        {
            EnvGuard off("HYPER_PLE_PREFAULT", "0");
            const uint64_t pf1 = mapped.stats().prefault_pages;
            mapped.prefault(far_rows.data(), far_rows.size(), 4);
            check(mapped.stats().prefault_pages == pf1,
                  "HYPER_PLE_PREFAULT=0 is the control arm: it faults no page");
        }
        mapped.close();
    }
    check(!mapped.is_mapped(), "close() drops the mapping");

    // The control arm: same bytes and the same page accounting for the same fresh rows, and it says so.
    PleTable positioned;
    {
        EnvGuard off("HYPER_PLE_MMAP", "0");
        const bool op = positioned.open_synthetic(path, m, 1 << 20, err);
        check(op && !positioned.is_mapped(),
              "HYPER_PLE_MMAP=0 selects the positioned path" + (op ? std::string() : (": " + err)));
        if (op) {
            const std::string line = positioned.open_line();
            check(line.find("no mapping") != std::string::npos && line.find("mapped, OS page cache") == std::string::npos,
                  "the positioned startup line says no mapping: " + line);
            std::vector<uint8_t> got2(rows.size() * kPleRowBytes);
            const bool g3 = positioned.gather_raw(rows.data(), (int) rows.size(), got2.data());
            check(g3 && got2 == got, "the positioned and the mapped backings return the same bytes");
            check(positioned.stats().page_reads > 0 &&
                      positioned.stats().bytes_read == positioned.stats().page_reads * 4096 &&
                      positioned.stats().bytes_read <= rows.size() * 2 * 4096,
                  "a positioned gather accounts whole 4096-byte pages (" +
                      std::to_string(positioned.stats().page_reads) + " pages)");
            positioned.prefault(rows.data(), rows.size(), 4);
            check(positioned.stats().prefault_pages == 0,
                  "prefault() is a no-op on the positioned path (ahead() already batches the reads)");
            positioned.close();
        }
    }
}

/// The prefault page list is in first-touch order, not sorted: the pool must fault the pages the first batch
/// needs first.  This is the decision the prompt prefault now makes, and a revert to a sorted unique list
/// fails the order check below.
void test_first_touch_pages() {
    std::printf("prefault page order\n");
    const PleTableMeta m = synthetic_meta(kPrefix);
    // Row 100 comes before row 10, so ascending row order is descending page order: a sorted list cannot
    // match.  Row 100 appears twice and must keep its first position.
    std::vector<uint32_t> rows = {100u, 10u, 100u, 4u};
    // Add a straddling row: it names two pages, first the one it starts on.
    int64_t straddler = -1;
    for (int64_t r = 0; r < kSyntheticRows; ++r) {
        const int64_t abs = kPrefix + r * kPleRowBytes;
        if (abs % 4096 > 4096 - kPleRowBytes) {
            straddler = r;
            break;
        }
    }
    if (straddler >= 0) rows.push_back((uint32_t) straddler);

    std::vector<uint64_t> want;
    std::set<uint64_t> seen;
    const auto add = [&](uint64_t page) {
        if (seen.insert(page).second) want.push_back(page);
    };
    for (uint32_t r : rows) {
        const uint64_t abs = (uint64_t) (kPrefix + (int64_t) r * kPleRowBytes);
        const uint64_t first = abs / 4096u, last = (abs + kPleRowBytes - 1) / 4096u;
        add(first);
        if (last != first) add(last);
    }

    std::vector<uint64_t> got;
    ple_first_touch_pages(m, rows.data(), rows.size(), got);
    check(got == want, "the page list is unique and in the order the rows first name each page");
    bool sorted = true;
    for (size_t i = 1; i < got.size(); ++i)
        if (got[i] < got[i - 1]) sorted = false;
    check(!sorted, "the first-touch list is not a sorted page list (the prepatch order would be sorted)");

    std::vector<uint64_t> none;
    ple_first_touch_pages(m, nullptr, 0, none);
    check(none.empty(), "an empty row list makes an empty page list");
    const uint32_t out_of_range[1] = {(uint32_t) kSyntheticRows};
    ple_first_touch_pages(m, out_of_range, 1, none);
    check(none.empty(), "an out-of-range row names no page");
}

/// The adaptive prefetch ring (HYPER_PLE_PREFETCH_ADAPT): depth follows accuracy, stays in 1..8, a cold page
/// is refused for 32 tokens then allowed, and note_remaining(0) stops new prefetches.  The ring reads the
/// reader's own hit/miss counters; the test feeds them directly.  Off by default, so the unset arm is fixed.
void test_prefetch_ring() {
    std::printf("adaptive prefetch ring\n");
    {
        EnvGuard unset("HYPER_PLE_PREFETCH_ADAPT", nullptr);
        PlePrefetchRing r;
        check(!r.armed() && !r.wants(), "unset HYPER_PLE_PREFETCH_ADAPT leaves the shipped fixed ring (disarmed)");
        check(r.admit(7u), "a disarmed ring admits every page");
    }

    EnvGuard armed("HYPER_PLE_PREFETCH_ADAPT", "1");
    PlePrefetchRing r;
    check(r.armed(), "HYPER_PLE_PREFETCH_ADAPT=1 arms the adaptive ring");

    // pages_per_token = 2, so depth = round(2 * accuracy / 0.5) = round(4 * accuracy).  Each observation is
    // 256 tokens past the last, so every one recomputes.  Accuracy 0..1 gives 1,1,2,2,3,4: monotone, in range.
    int prev = 0;
    bool mono = true;
    int depths[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i <= 5; ++i) {
        const int hits = i * 20, misses = 100 - i * 20;
        r.observe((uint64_t) hits, (uint64_t) misses, 2, (int64_t) i * 256);
        depths[i] = r.depth();
        if (depths[i] < PlePrefetchRing::kMinDepth || depths[i] > PlePrefetchRing::kMaxDepth) mono = false;
        if (i > 0 && depths[i] < prev) mono = false;
        prev = depths[i];
    }
    check(mono, "the adaptive depth is monotone in accuracy and stays in 1..8");
    check(depths[0] == 1 && depths[5] == 4, "accuracy 0 gives depth 1, accuracy 1 gives depth 4 at 2 pages a token");

    // Clamped at both ends.
    r.observe(100, 0, 100, 6 * 256);   // accuracy 1.0, 100 pages a token
    check(r.depth() == PlePrefetchRing::kMaxDepth, "a very high pages-per-token clamps the depth to 8");
    r.observe(100, 0, 0, 7 * 256);
    check(r.depth() == PlePrefetchRing::kMinDepth, "zero pages per token clamps the depth to 1");

    // A page that missed twice in a row is cold for 32 tokens, then admitted again.
    PlePrefetchRing cold;
    cold.note_page(1234u, false);
    check(cold.admit(1234u), "one miss does not make a page cold");
    cold.note_page(1234u, false);
    check(!cold.admit(1234u), "a page that missed twice in a row is not prefetched again");
    cold.observe(100, 0, 2, 32);   // advance the ring clock to 32 tokens
    check(cold.admit(1234u), "the cold page is allowed again after 32 tokens");

    // A hit clears the streak.
    PlePrefetchRing fresh;
    fresh.note_page(9u, false);
    fresh.note_page(9u, true);
    fresh.note_page(9u, false);
    check(fresh.admit(9u), "a hit between misses keeps a page from going cold");

    // note_remaining(0) stops new prefetches.
    PlePrefetchRing n;
    n.observe(100, 0, 4, 512);   // accuracy 1.0 at 4 pages a token: depth 8
    check(n.wants(), "an armed ring with depth wants to prefetch");
    n.note_remaining(0);
    check(!n.wants() && n.draining(), "note_remaining(0) stops new prefetches");
    n.note_remaining(1000);
    check(n.wants(), "a request with tokens left past the ring's hold is not draining");
}

/// prefault_tokens_async(): the pool hashes the tokens and faults their pages without the caller building a
/// row list first.  The bytes a later gather returns are bit-identical to a table that never prefaulted, and
/// HYPER_PLE_PREFAULT=0 stays the control arm.  A revert to caller-side hashing removes the entry point and
/// fails to compile; a revert of the mapping gate fails the positioned no-op check.
void test_prefault_tokens(const fs::path& dir) {
    std::printf("prefault from token ids\n");
    const std::string path = write_table(dir / "ple-prefault-tokens.bin", kPrefix);
    const PleTableMeta m = synthetic_meta(kPrefix);
    const int n = 48;   // one 64-token pool block, so the page count is the whole list's unique pages
    std::vector<int32_t> toks((size_t) n);
    std::mt19937 rng(20261205);
    std::uniform_int_distribution<int32_t> tok(0, 2000);
    for (int32_t& t : toks) t = tok(rng);
    // A first token whose first row is not the lowest page of its own 16 rows: the first-touch list then
    // starts above the global minimum, so a sorted page list cannot begin with the same page.
    const auto page_of_row = [&](uint32_t row) {
        return (uint64_t) (kPrefix + (int64_t) row * kPleRowBytes) / 4096u;
    };
    for (int32_t cand = 0; cand <= 2000; ++cand) {
        uint32_t r[kPleHeads];
        ple_rows_for_context(m, cand, -1, -1, r);
        uint64_t lowest = ~(uint64_t) 0;
        for (int h = 0; h < kPleHeads; ++h) lowest = std::min(lowest, page_of_row(r[h]));
        if (page_of_row(r[0]) > lowest) {
            toks[0] = cand;
            break;
        }
    }

    std::vector<uint32_t> rows((size_t) n * kPleHeads);
    for (int i = 0; i < n; ++i)
        ple_rows_for_context(m, toks[(size_t) i], i >= 1 ? toks[(size_t) i - 1] : -1,
                             i >= 2 ? toks[(size_t) i - 2] : -1, rows.data() + (size_t) i * kPleHeads);
    for (uint32_t& r : rows) r %= (uint32_t) kSyntheticHeadRows;
    const uint64_t want_first = page_of_row(rows[0]);

    std::set<uint64_t> expected_pages;
    for (uint32_t r : rows) {
        const uint64_t abs = (uint64_t) (kPrefix + (int64_t) r * kPleRowBytes);
        const uint64_t first = abs / 4096u, last = (abs + kPleRowBytes - 1) / 4096u;
        expected_pages.insert(first);
        if (last != first) expected_pages.insert(last);
    }
    const uint64_t want_pages = (uint64_t) expected_pages.size();

    std::vector<float> reference((size_t) n * kPleHeads * kPleHeadDim);
    {
        EnvGuard unset_mmap("HYPER_PLE_MMAP", nullptr);
        PleTable plain;
        std::string err;
        const bool o = plain.open_synthetic(path, m, 1 << 20, err);
        const bool g = o && plain.gather(rows.data(), n * kPleHeads, reference.data());
        check(g, "the reference gather (no prefault) reads" + (g ? std::string() : (": " + err)));
        if (o) plain.close();
    }

    const auto arm = [&](const char* prefault_value, bool mapped, const char* label) {
        EnvGuard mmap_env("HYPER_PLE_MMAP", mapped ? nullptr : "0");
        EnvGuard pf_env("HYPER_PLE_PREFAULT", prefault_value);
        PleTable t;
        std::string err;
        const bool o = t.open_synthetic(path, m, 1 << 20, err);
        check(o && t.is_mapped() == mapped, std::string(label) + " opens" + (o ? "" : (": " + err)));
        if (!o) return;
        t.prefault_tokens_async(toks.data(), (size_t) n);
        t.prefault_wait();
        const uint64_t tokens = t.stats().prefault_tokens;
        const uint64_t pages = t.stats().prefault_pages;
        if (mapped && (prefault_value == nullptr || prefault_value[0] != '0')) {
            check(tokens == (uint64_t) n && pages == want_pages,
                  std::string(label) + ": the pool hashed " + std::to_string(tokens) + " tokens and touched " +
                      std::to_string(pages) + " pages (want " + std::to_string(want_pages) + ")");
            if (prefault_value == nullptr) {
                check(t.stats().prefault_first_page == want_first,
                      std::string(label) + ": the first page touched is the first token's first row (" +
                          std::to_string(want_first) + "), not the lowest page (first-touch order)");
            }
        } else {
            check(tokens == 0 && pages == 0, std::string(label) + ": the prefault is a no-op");
        }
        std::vector<float> got((size_t) n * kPleHeads * kPleHeadDim);
        const bool g = t.gather(rows.data(), n * kPleHeads, got.data());
        check(g && std::memcmp(got.data(), reference.data(), got.size() * sizeof(float)) == 0,
              std::string(label) + ": the gather is bit-identical to the never-prefaulted table");
        t.close();
    };
    arm(nullptr, true, "mapped default");
    arm("0", true, "HYPER_PLE_PREFAULT=0");
    arm(nullptr, false, "positioned backing");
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

    // P3: the block runs kPleChunkRows rows a call, wider than the 32-row position ring.  A chunk's history at
    // its start is the previous chunk's last rows, which the ring still holds because the block reads them
    // before it writes; so a chunk's rows and the ring it leaves must be identical to a call a token.
    {
        const int hc = 4, e = 16, taps = 4, dil = 3, hist = (taps - 1) * dil, ring_rows = 32;
        const size_t hce = (size_t) hc * (size_t) e;
        const int64_t pos0 = 40;                 // not a ring multiple: the history gather wraps
        const int width = kPleChunkRows;  // the unit's chunk
        const int total = 2 * width + 5;         // spans three chunks
        const float eps = 1e-6f;
        std::mt19937 rng(20261205);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> key((size_t) total * hce), query((size_t) total * hce);
        std::vector<float> value((size_t) total * (size_t) e);
        std::vector<float> gamk(hce), gamq(hce), gamc(hce), w((size_t) e * (size_t) taps);
        for (float& v : key) v = dist(rng);
        for (float& v : query) v = dist(rng);
        for (float& v : value) v = dist(rng);
        for (size_t i = 0; i < hce; ++i) {
            gamk[i] = 0.5f + 0.01f * (float) (i % 7);
            gamq[i] = 0.7f + 0.01f * (float) (i % 5);
            gamc[i] = 0.9f + 0.01f * (float) (i % 3);
        }
        for (float& v : w) v = dist(rng);
        std::vector<float> ring0((size_t) ring_rows * hce, 0.f);
        for (int i = 0; i < hist; ++i) {
            float* dst = ring0.data() + (size_t) ((pos0 - hist + i) % ring_rows) * hce;
            for (size_t j = 0; j < hce; ++j) dst[j] = dist(rng);
        }

        // One call a token.
        std::vector<float> r_one((size_t) total * hce, 0.f), ring_one = ring0;
        std::vector<float> kn1((size_t) hce), qn1((size_t) hce), gat1((size_t) hce);
        std::vector<float> nb1((size_t) (hist + 1) * hce);
        for (int t = 0; t < total; ++t)
            ple_postops_ref(key.data() + (size_t) t * hce, query.data() + (size_t) t * hce,
                            value.data() + (size_t) t * e, gamk.data(), gamq.data(), gamc.data(), w.data(),
                            kn1.data(), qn1.data(), gat1.data(), nb1.data(), ring_one.data(), ring_rows,
                            pos0 + t, r_one.data() + (size_t) t * hce, hc, e, taps, dil, 1, hist, eps);

        // One call a chunk, the unit's width.
        std::vector<float> r_chunk(r_one.size(), 0.f), ring_chunk = ring0;
        std::vector<float> knc((size_t) width * hce), qnc((size_t) width * hce), gatc((size_t) width * hce);
        std::vector<float> nbc((size_t) (hist + width) * hce);
        for (int t0 = 0; t0 < total; t0 += width) {
            const int rows = std::min(width, total - t0);
            ple_postops_ref(key.data() + (size_t) t0 * hce, query.data() + (size_t) t0 * hce,
                            value.data() + (size_t) t0 * e, gamk.data(), gamq.data(), gamc.data(), w.data(),
                            knc.data(), qnc.data(), gatc.data(), nbc.data(), ring_chunk.data(), ring_rows,
                            pos0 + t0, r_chunk.data() + (size_t) t0 * hce, hc, e, taps, dil, rows, hist, eps);
        }
        check(std::memcmp(r_one.data(), r_chunk.data(), r_one.size() * sizeof(float)) == 0,
              "a chunk's rows equal a call a token across " + std::to_string((total + width - 1) / width) +
                  " chunks of " + std::to_string(width) + " rows");
        check(std::memcmp(ring_one.data(), ring_chunk.data(), ring_one.size() * sizeof(float)) == 0,
              "the ring's history rows are identical after the same tokens a chunk and a token at a time");

        // The chunk and the reader's queue: one chunk gathers width * n_head ids, a row costs a page, and
        // ahead() keeps its async path only when the in-flight bound covers the whole chunk.
        const int worst_pages = width * m.n_head;
        check(kPlePagesInFlight >= worst_pages,
              "one " + std::to_string(width) + "-row chunk's " + std::to_string(worst_pages) +
                  " worst-case pages fit the in-flight bound (" + std::to_string(kPlePagesInFlight) + ")");
        // The block's scratch is hist_rows + a chunk of rows: the fused prepare grid is rows + hist_rows
        // blocks, and a full chunk's last row must still land inside that buffer.
        const int oldest = ple_conv_source_row(hist, width - 1, 0, taps, dil);
        const int newest = ple_conv_source_row(hist, width - 1, taps - 1, taps, dil);
        check(oldest >= 0 && newest == hist + width - 1,
              "a full chunk's rows fit the (hist_rows + kPleChunkRows) norm scratch");
    }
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
    check(line.find(t.is_mapped() ? "mapped" : "no mapping") != std::string::npos,
          "the line names the backing the table was opened with");
    // The reader's builder is the only startup summary: one line, one ple: label, no second "table streamed"
    // fragment the unit would print beside it.
    check(line.find('\n') == std::string::npos && line.find("streamed from") != std::string::npos,
          "the startup summary is exactly one streamed-table line");

    // Per request, from the counters this request moved, not from a constant.  The line reports the reader's
    // bytes a token, never a clock: a request wall under a PLE label made every tuning read wrong.
    const PleTable::Stats before = t.stats();
    const uint32_t rows[4] = {0u, 10u, 100u, 1000u};
    std::vector<uint8_t> raw(4 * kPleRowBytes);
    const bool got = t.gather_raw(rows, 4, raw.data());
    const uint64_t pages = t.stats().page_reads - before.page_reads;
    const uint64_t bytes = t.stats().bytes_read - before.bytes_read;
    const std::string req = ple_request_line(t, before, 4);
    char pages_s[48], mib_s[48], bpt_s[48];
    std::snprintf(pages_s, sizeof pages_s, "%llu %s", (unsigned long long) pages,
                  t.is_mapped() ? "pages mapped" : "pages read");
    std::snprintf(mib_s, sizeof mib_s, "%.2f MiB", (double) bytes / (1024.0 * 1024.0));
    std::snprintf(bpt_s, sizeof bpt_s, "%.0f B/token", (double) bytes / 4.0);
    check(got && req.rfind("ple: ", 0) == 0, "a request that read rows gets a ple: line: " + req);
    check(req.find(pages_s) != std::string::npos && req.find(mib_s) != std::string::npos,
          "the page and MiB numbers are this request's counters");
    check(req.find(bpt_s) != std::string::npos && req.find("ms/token") == std::string::npos,
          "the request line is the reader's bytes a token, not the request wall: " + req);
    check(req.find("cache hit") != std::string::npos, "a used table reports its cache share");
    const PleTable::Stats quiet = t.stats();
    check(ple_request_line(t, quiet, 1).empty(), "a request that read no row gets no PLE line");

    // Two consecutive windows, from the snapshots the printed lines leave: each window's hits, misses, page
    // reads and bytes must sum to the cumulative counters over both windows, and one window's line must carry
    // its own delta, not the cumulative total.
    const PleTable::Stats w0 = t.stats();
    const uint32_t win_a[2] = {0u, 10u};
    t.gather_raw(win_a, 2, raw.data());
    const PleTable::Stats w1 = t.stats();
    const PleWindow wa = ple_window_delta(w1, w0, 2);
    const uint32_t win_b[2] = {100u, 1000u};
    t.gather_raw(win_b, 2, raw.data());
    const PleTable::Stats w2 = t.stats();
    const PleWindow wb = ple_window_delta(w2, w1, 2);
    const PleWindow both = ple_window_delta(w2, w0, 4);
    check(wa.tokens == 2 && wb.tokens == 2 && both.tokens == 4, "the windows carry their own token counts");
    check(both.hits + both.misses == 4, "each window's rows are one hit or one miss: " + std::to_string(both.hits) +
                                           " hits, " + std::to_string(both.misses) + " misses");
    check(wa.hits + wb.hits == both.hits && wa.misses + wb.misses == both.misses,
          "two windows' hit and miss counts sum to the cumulative ones");
    check(wa.page_reads + wb.page_reads == both.page_reads && wa.bytes + wb.bytes == both.bytes,
          "two windows' page and byte counts sum to the cumulative ones");
    const std::string line_a = ple_io_line(wa);
    check(line_a.rfind("hyper: qwen4exp: PLE io: ", 0) == 0, "a window line carries the PLE io label: " + line_a);
    // The formatter rounds B/token, so pin the shape with the exact string it prints for this window.
    char want_buf[224];
    std::snprintf(want_buf, sizeof want_buf,
                  "hyper: qwen4exp: PLE io: %llu tokens, %llu bytes read, %.0f B/token, %llu page reads, "
                  "%llu hits, %llu misses",
                  (unsigned long long) wa.tokens, (unsigned long long) wa.bytes,
                  wa.tokens ? (double) wa.bytes / (double) wa.tokens : 0.0, (unsigned long long) wa.page_reads,
                  (unsigned long long) wa.hits, (unsigned long long) wa.misses);
    check(line_a == want_buf, "a window line is this window's counters, not the cumulative ones: " + line_a);

    // The per-window "PLE io" line: one per prompt call, one per 64 decode tokens.  It used to fire on every
    // call with n > 1, which under MTP is every verify pass; that wrote a line a token into the log from the
    // hot loop.  The rule is inline and host-only, so this pins it without a card.
    check(ple_io_line_due(0, 1024), "a prompt call prints its window line");
    check(!ple_io_line_due(0, 1) && !ple_io_line_due(0, 2) && !ple_io_line_due(0, 4),
          "a 1-4 row MTP pass prints nothing until the token count reaches 64");
    check(ple_io_line_due(64, 1), "a decode step still prints at the 64-token mark");
    check(!ple_io_line_due(63, 31) && ple_io_line_due(0, 32), "the prompt threshold is 32 rows");

    // The repeat lookup's labels: its own lines, distinct from the table's.
    const std::string start = hyper::lookup_start_line(true, 2, 8, 7);
    check(start == "lookup: repeat match 2, window 8, guesses 7, no weights",
          "the lookup's start line carries the flags it runs with: " + start);
    check(hyper::lookup_start_line(false, 2, 8, 7) == "lookup: off", "an off lookup says off");
    const std::string looked = hyper::lookup_request_line(41, 33, 10);
    check(looked == "lookup: 41 proposals, 33 accepted (80%), 3.3 tokens/step",
          "the lookup's request line comes from its proposal counters: " + looked);
    check(hyper::lookup_request_line(0, 0, 0).empty(), "a request that proposed nothing gets no lookup line");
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
    // Unbuffered so a crash names the check it died on: the default full buffering loses the last 4 KiB,
    // which is exactly the output a memory bug needs to hide in.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("qwen4_ple_test: hash + dequant + reader (synthetic; no GPU, no model)\n");
    test_hash_rules();
    test_iq4_nl_decode();
    test_formats();
    test_block_math();
    test_fused_postops();

    TempDir dir;
    const std::string small = write_table(dir.path / "ple-refusal.bin", 0);
    test_ple_tensor_type(dir.path);
    test_refusals(small);
    test_shape_note(dir.path);
    test_reader(dir.path);
    test_ahead(dir.path);
    test_warm_rows(dir.path);
    test_lost_completion(dir.path);
    test_mapping(dir.path);
    test_first_touch_pages();
    test_prefetch_ring();
    test_prefault_tokens(dir.path);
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
