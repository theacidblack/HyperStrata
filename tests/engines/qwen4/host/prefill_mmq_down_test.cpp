// dev/tests/engines/qwen4/host/prefill_mmq_down_test.cpp - the staged-tile prefill MMQ down
// projection's host law: the arm, the refusals, and the tile/scratch arithmetic at Qwen4's shapes,
// plus a source pin that its block walk is kernels/misc/kernels.cu's moe_q5k_dot walk.
//
// What this pins. kernels/prefill/prefill_mmq_down.hpp/.cu launch only under
// HYPER_QWEN4_PREFILL_MMQ_DOWN (off by default), only for IQ4_XS gate/up (23) with Q5_K down (13),
// and only when n_ff is a whole number of 256-value super-blocks; every refusal leaves the existing
// MMQ path to run byte for byte. The tile at n_ff 512 / n_embd 2048 is 128 threads, 32 staged down
// rows, 8-entry prompt chunks and 18,944 bytes of shared memory, and its per-row walk - kqs, the
// kbx stride, the dot call, the warp-partial order, the final dm.x * sumf_d - dm.y * sumf_m - is
// moe_row_dot_t_multi<3>'s / moe_q5k_dot's text, so a row here is the row the existing down kernel
// writes. If the walk in either file moves, this test fails before a parity test has to.
//
// Host only: no card, no model, no engine, no sleep.
//
//   g++ -std=c++20 -Isrc/hyper/arch/qwen4 tests/engines/qwen4/host/prefill_mmq_down_test.cpp -o prefill_mmq_down_test
//   ./prefill_mmq_down_test
//
// CMake target: qwen4_prefill_mmq_down_test (registered by one add_executable line in dev/CMakeLists.txt).

#include "kernels/prefill/prefill_mmq_down.hpp"

#include <cstdint>
#include <cstdio>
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

bool has(const std::string& src, const char* needle) { return src.find(needle) != std::string::npos; }

}  // namespace

int main() {
    using namespace hyper::qwen4;

    // ---- the arm: HYPER_QWEN4_PREFILL_MMQ_DOWN, off by default ---------------------------------------
    check(!kPrefillMmqDownDefault, "the compiled default is off");
    check(!prefill_mmq_down_armed(nullptr), "unset leaves the arm off");
    check(!prefill_mmq_down_armed(""), "empty leaves the arm off");
    check(!prefill_mmq_down_armed("0"), "\"0\" is off");
    check(prefill_mmq_down_armed("1"), "\"1\" is on");
    check(!prefill_mmq_down_armed("off"), "\"off\" is off");
    check(prefill_mmq_down_armed("on"), "\"on\" is on");

    // ---- the refusals: shapes and types ---------------------------------------------------------------
    // Qwen4's trunk layer (MODEL.md section 4): n_embd 2048, n_ff 512, gate/up IQ4_XS, down Q5_K.
    check(prefill_mmq_down_supported(2048, 512, 23, 13), "2048 x 512, types 23/13 is taken");
    check(!prefill_mmq_down_supported(2048, 384, 23, 13), "n_ff 384 (%256 != 0) is refused");
    check(!prefill_mmq_down_supported(2048, 640, 23, 13), "n_ff 640 (the sibling width, %256 != 0) is refused");
    check(!prefill_mmq_down_supported(2048, 512, 12, 13), "Q4_K gate/up (12) is refused");
    check(!prefill_mmq_down_supported(2048, 512, 23, 12), "Q4_K down (12) is refused");
    check(!prefill_mmq_down_supported(2048, 512, 13, 13), "block 40's all-Q5_K pair (13/13) is refused");
    check(!prefill_mmq_down_supported(1792, 512, 23, 13), "n_embd 1792 (%256 != 0) is refused");
    check(!prefill_mmq_down_supported(2048, 0, 23, 13), "n_ff 0 is refused");
    check(!prefill_mmq_down_supported(0, 512, 23, 13), "n_embd 0 is refused");

    // ---- tile and scratch arithmetic at n_ff 512, n_embd 2048 ------------------------------------------
    constexpr int n_embd = 2048;
    constexpr int n_ff = 512;
    check(kPrefillMmqDownQk == 256, "a super-block is 256 values");
    check(kPrefillMmqDownIq4XsBytes == 136 && kPrefillMmqDownQ5kBytes == 176, "IQ4_XS 136 B, Q5_K 176 B a block");
    check(prefill_mmq_down_row_bytes(n_ff) == 352, "a down row is 2 Q5_K blocks = 352 bytes at n_ff 512");
    check(prefill_mmq_down_gu_row_bytes(n_embd) == 1088, "a gate/up row is 8 IQ4_XS blocks = 1,088 bytes at n_embd 2048");
    // One expert's file bytes (MODEL.md section 4): gate + up + down = 1,835,008 B = 1.75 MiB.
    check(2 * std::size_t(n_ff) * prefill_mmq_down_gu_row_bytes(n_embd) +
                  std::size_t(n_embd) * prefill_mmq_down_row_bytes(n_ff) == 1835008,
          "one trunk expert is 1,835,008 bytes (gate, up, down)");
    check(n_ff / kPrefillMmqDownQk == 2, "2 Q5_K super-blocks a down row");
    check(n_ff / kPrefillMmqDownBlock == 16, "16 Q8_1 blocks an intermediate row (36 bytes each)");
    check(kPrefillMmqDownThreads == 128 && kPrefillMmqDownWarps == 4, "the block is 128 threads, 4 warps a row");
    check(kPrefillMmqDownTileRows == 32 && kPrefillMmqDownPromptTile == 8, "the tile is 32 down rows x 8-entry chunks");
    check(prefill_mmq_down_blocks(n_embd) == 64, "grid x is ceil(2048 / 32) = 64 row tiles an expert group");

    // Shared memory: weights 32 * 352, activations 8 * 16 * 36, partials 3 * 32 * 8 floats.
    constexpr std::size_t w_bytes = 32 * 352;        // 11,264
    constexpr std::size_t x_bytes = 8 * 16 * 36;     // 4,608
    constexpr std::size_t p_bytes = 3 * 32 * 8 * 4;  // 3,072
    check(w_bytes == 11264 && x_bytes == 4608 && p_bytes == 3072, "the three segments are 11,264 / 4,608 / 3,072 bytes");
    check(prefill_mmq_down_smem_bytes(n_ff) == 18944, "shared memory at n_ff 512 is 18,944 bytes");
    check(prefill_mmq_down_smem_bytes(n_ff) == w_bytes + x_bytes + p_bytes,
          "the segments are already 16-byte aligned, so the figure is their sum");
    check(prefill_mmq_down_smem_bytes(n_ff) <= kPrefillMmqDownMaxSmemBytes, "the figure is under the launch cap");
    // Why 46 SMs fit it: sm_86 gives 100 KiB of shared memory an SM; five blocks resident an SM
    // (5 * 18,944 = 94,720 B) where the reference 512-thread tile takes the SM alone.
    check(5 * prefill_mmq_down_smem_bytes(n_ff) <= 100 * 1024, "five blocks fit an SM's 100 KiB (sm_86)");
    check(6 * prefill_mmq_down_smem_bytes(n_ff) > 100 * 1024, "a sixth block does not fit");

    // Caller scratch at a 1,024-row prompt: 1,024 * 8 routed picks = 8,192 entries.
    constexpr int64_t entries = 1024 * 8;
    check(prefill_mmq_down_hq_bytes(entries, n_ff) == 4718592, "hq scratch is 8,192 * 16 * 36 = 4,718,592 bytes");
    check(prefill_mmq_down_out_bytes(entries, n_embd) == 67108864, "out scratch is 8,192 * 2,048 * 4 = 67,108,864 bytes");

    // ---- source pins: the block walk is moe_q5k_dot's walk --------------------------------------------
    // The shadow of the tests/engines/qwen4/host folder: four parents up is dev/.
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string oracle = read_source(dev + "/src/hyper/arch/qwen4/kernels/misc/kernels.cu");
    const std::string mine = read_source(dev + "/src/hyper/arch/qwen4/kernels/prefill/prefill_mmq_down.cu");
    const std::string hdr = read_source(dev + "/src/hyper/arch/qwen4/kernels/prefill/prefill_mmq_down.hpp");

    check(!oracle.empty(), "kernels/misc/kernels.cu was read");
    check(!mine.empty(), "prefill_mmq_down.cu was read");
    check(!hdr.empty(), "prefill_mmq_down.hpp was read");

    // The oracle rows (kernels.cu moe_row_dot_t_multi<3> / moe_q5k_dot), then the same text in ours.
    check(has(oracle, "const int kqs = 2 * (tid % 16);"), "source: oracle kqs = 2 * (tid % 16)");
    check(has(mine, "const int kqs = 2 * (tid % 16);"), "source: the tile copies the oracle's kqs assignment");
    check(has(oracle, "for (int kbx = tid / 16; kbx < blocks_per_row; kbx += 8) {"), "source: oracle kbx walk, stride 8");
    check(has(mine, "for (int kbx = tid / 16; kbx < blocks_per_row; kbx += 8) {"), "source: the tile copies the oracle's kbx walk");
    check(has(oracle, "tmp[e] += moe_q5k_dot(reinterpret_cast<const MoeQ5K*>(wb), xb, kqs);"),
          "source: oracle applies each super-block to every entry");
    check(has(mine, "tmp[e] += moe_q5k_dot(reinterpret_cast<const PrefillQ5K*>(wb), xb, kqs);"),
          "source: the tile applies each staged super-block to every entry");
    check(has(oracle, "return dm.x * sumf_d - dm.y * sumf_m;"), "source: oracle moe_q5k_dot epilogue");
    check(has(mine, "return dm.x * sumf_d - dm.y * sumf_m;"), "source: the tile's moe_q5k_dot epilogue is the oracle's");
    check(has(oracle, "const int dot1 = HYPER_DP4A(v0i, u[2 * i], HYPER_DP4A(v1i, u[2 * i + 1], 0));"),
          "source: oracle dot1 nesting");
    check(has(mine, "const int dot1 = HYPER_DP4A(v0i, u[2 * i], HYPER_DP4A(v1i, u[2 * i + 1], 0));"),
          "source: the tile copies the oracle's dot1 nesting");
    // Warp partials in warp order, then the XOR tree (both files).
    check(has(mine, "for (int l = 0; l < kPrefillMmqDownWarps - 1; ++l) v += part["),
          "source: the tile adds warp partials in warp order");
    check(has(mine, "vals[e] = prefill_warp_sum(v);"), "source: the tile finishes with the warp XOR tree");
    // Staging: the weights are copied into shared memory before the entry loop and read from there.
    check(has(mine, "wdst[i] = wsrc[i];"), "source: the weight tile is staged into shared memory");
    check(has(mine, "xdst[b] = xsrc[b];"), "source: each prompt chunk's activations are staged");
    check(has(mine, "moe_q5k_row_dot_multi(s_w + std::size_t(r) * d_row, xs, ne, nb, tid, part, vals);"),
          "source: rows are dotted from the staged tile, not the blob");
    // The arm's name and the refusals live in the header the launch reads.
    check(has(hdr, "HYPER_QWEN4_PREFILL_MMQ_DOWN"), "source: the header names the arm");
    check(has(hdr, "if (n_ff % kPrefillMmqDownQk != 0) return false;"), "source: the %256 refusal is in supported()");
    check(has(hdr, "gu_type != kPrefillMmqDownGuType || down_type != kPrefillMmqDownType"), "source: the 23/13 refusal is in supported()");
    check(has(mine, "if (!prefill_mmq_down_supported(a.n_embd, a.n_ff, a.gu_type, a.down_type)) return;"),
          "source: the launch refuses what supported() refuses");
    check(has(mine, "if (!prefill_mmq_down_on()) return;"), "source: the launch refuses while the arm is off");

    std::printf("prefill_mmq_down_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
