// tests/core/qwen4_kv_formats_test.cpp - Qwen4's three KV cache formats: the bytes each costs a row and a
// token, computed from the model's own shape and the allocation arithmetic in qwen4.cpp, and the rule that a
// fourth format is refused by name instead of being mapped to q4_0.  Host only: no card, no model, no GPU.
//
// The numbers are not retyped constants.  The row sizes below are the two planes alloc_caches() allocates -
// quants/codes plus one fp16 scale a 32-value block - summed over K and V, and the per-token figure multiplies
// that by the model's 11 attention layers.  The source assertions pin the expressions this arithmetic mirrors,
// so a change to the allocation or to the refusal wording fails here.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace fs = std::filesystem;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// The engine source beside this test: tests/core/../../src/hyper, from the compiler's own __FILE__.
fs::path source_dir() {
    const fs::path here = __FILE__;
    return here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4";
}

std::string read_source(const char* name) {
    const std::string path = (source_dir() / name).string();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::printf("  FAIL: cannot open %s\n", path.c_str());
        ++g_fail;
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/// The bytes one token's K and V take in one attention layer, by format, as alloc_caches() sizes them.
/// q4_0: n_kv*head_dim/2 packed nibble bytes + one fp16 scale a 32-value block.
/// q8_0: n_kv*head_dim int8 codes     + the same scale plane.
/// fp16: n_kv*head_dim halves.
struct RowBytes {
    size_t q4 = 0, q8 = 0, fp16 = 0;
};

RowBytes row_bytes(int n_kv, int head_dim) {
    const size_t scales = (size_t) n_kv * ((size_t) head_dim / 32) * sizeof(uint16_t);
    RowBytes r;
    r.q4 = 2 * ((size_t) n_kv * (size_t) head_dim / 2 + scales);
    r.q8 = 2 * ((size_t) n_kv * (size_t) head_dim + scales);
    r.fp16 = 2 * ((size_t) n_kv * (size_t) head_dim * sizeof(uint16_t));
    return r;
}

}  // namespace

int main() {
    std::printf("qwen4_kv_formats_test\n");

    // Qwen4-35B-A3B's attention shape: 2 KV heads of 256 values, 11 attention blocks (read_qwen4_shape and
    // qwen4_geometry_test own those facts).  The bytes are then computed, not typed.
    constexpr int kNkv = 2, kHeadDim = 256, kAttnLayers = 11;
    const RowBytes r = row_bytes(kNkv, kHeadDim);

    check(r.q4 == 576, "q4_0 one attention row is 576 bytes (two planes, K and V)");
    check(r.q8 == 1088, "q8_0 one attention row is 1088 bytes (codes and scales, K and V)");
    check(r.fp16 == 2048, "fp16 one attention row is 2048 bytes (2 * n_kv * head_dim * 2)");

    // The exact fp16 expression the requirement names, independent of the struct above.
    check(r.fp16 == (size_t) 2 * (size_t) kNkv * (size_t) kHeadDim * (size_t) 2,
          "fp16 row is exactly 2 x n_kv x head_dim x 2 bytes");

    check(r.q4 * kAttnLayers == 6336, "q4_0 costs 6336 bytes a token over 11 attention layers");
    check(r.q8 * kAttnLayers == 11968, "q8_0 costs 11968 bytes a token over 11 attention layers");
    check(r.fp16 * kAttnLayers == 22528, "fp16 costs 22528 bytes a token over 11 attention layers");

    // The format ordering and the ratios the model page quotes, derived from the rows above.
    check(r.q4 < r.q8 && r.q8 < r.fp16, "the formats are ordered q4_0 < q8_0 < fp16");
    check(r.q8 - r.q4 == (size_t) kNkv * (size_t) kHeadDim,
          "q8_0's excess over q4_0 is exactly the wider code plane (n_kv * head_dim)");

    // Every format is a real branch in alloc_caches(): a distinct cache allocation per format.
    const std::string qwen4 = read_source("model/qwen4.cpp");
    check(has(qwen4, "B.k_codes = (int8_t*) kv_alloc(codes_row, 1)"),
          "allocation has a q8_0 branch with its own code planes");
    check(has(qwen4, "B.k_quants = (uint8_t*) kv_alloc(quants_row, 1)"),
          "allocation has a q4_0 branch with its own packed planes");
    check(has(qwen4, "B.keys = (uint16_t*) kv_alloc(row, 1)"),
          "allocation has an fp16 branch with its own half planes");

    // The allocation expressions this test mirrors.  If one moves, the computed rows are no longer the code's.
    check(has(qwen4, "(size_t) n_kv_ * head_dim_ / 2 + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t)"),
          "q4_0's row expression is still the quants plane plus the scale plane");
    // The engine split (2026-12-09): card_row_bytes() moved to model/attend_store.cpp and that is the
    // only TU the q8_0 row expression now lives in.
    const std::string store = read_source("model/attend_store.cpp");
    check(has(store, "(size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t)"),
          "q8_0's row expression is still the codes plane plus the scale plane");
    check(has(qwen4, "const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);"),
          "fp16's row expression is still n_kv * head_dim halves");

    // 4. Refusal: a format outside the three is thrown with all three names, before any allocation.
    check(has(qwen4,
              "opt_.kv_format != KvFmt::kQ4_0 && opt_.kv_format != KvFmt::kQ8_0 && opt_.kv_format != KvFmt::kFp16"),
          "alloc_caches() guards the format against exactly q4_0, q8_0 and fp16");
    check(has(qwen4, "Qwen4's KV cache is q4_0 by default; --kv q8_0 or --kv fp16 are the only other"),
          "the refusal names q4_0, q8_0 and fp16");
    check(has(qwen4, "this run asked for neither"), "the refusal says the run asked for an unlisted format");

    // The command line refuses an unknown name by name too, instead of selecting a default.
    const std::string main_cpp = read_source("runtime/cli/args.cpp");
    check(has(main_cpp, "unknown format (use fp16, q8_0, q4_0, int8 or int8k)"),
          "an unknown --kv name is refused with the list of formats");
    check(has(main_cpp, "std::exit(2);"), "the unknown --kv name stops the parse instead of falling through");

    // int8/int8k parse to a format the engine then refuses by name; they never become q4_0.
    // The engine split (2026-12-09): the format refusal moved to runtime/engine/load/alloc.cpp.
    const std::string engine_cpp = read_source("runtime/engine/load/alloc.cpp");
    check(has(engine_cpp, "--kv int8 and --kv int8k are not supported by this engine; use q4_0 or q8_0"),
          "int8/int8k is refused by name, pointing at q4_0/q8_0 rather than mapping to one");

    std::printf("qwen4_kv_formats_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
