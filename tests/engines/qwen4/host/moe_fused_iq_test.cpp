// dev/tests/engines/qwen4/host/moe_fused_iq_test.cpp - the fused IQ pair's gate, tiles, arm default and its two
// prompt call sites.
//
// What this pins. kernels/moe/moe_fused_iq.hpp takes exactly one geometry: IQ4_XS gate/up (GGUF 23,
// 136 B a 256-value block) with a Q5_K down (13, 176 B), n_embd and n_ff whole super-blocks. The gate
// refuses n_ff that is not a multiple of 256 (Flash-Next's 640 included) and every other type pair -
// including Strata's own UD-IQ4_XS pair (IQ4_XS gate/up, Q4_K down), which this engine's geometry does
// not run. The tiles cover the Qwen4 widths exactly (16 gate/up blocks of 32 rows over n_ff 512, 32 down
// blocks of 64 rows over n_embd 2048) and a group's chunk never exceeds 8 entries. The arm
// HYPER_QWEN4_MOE_FUSED_IQ is off by default and read once. The kernels walk the same per-entry order
// as kernels/misc/kernels.cu (the moe_iq4xs_dot / moe_q5k_dot helpers, kbx strides 16 and 8), quoted
// below from both sources, so a parity test can gate the pair bit for bit.
//
// Host only: no card, no model, no engine.
//
//   g++ -std=c++20 -Isrc/hyper/arch/qwen4 tests/engines/qwen4/host/moe_fused_iq_test.cpp -o moe_fused_iq_test
//   ./moe_fused_iq_test
//
// CMake target: moe_fused_iq_test (registered by one hyper_add_suite_test line in dev/CMakeLists.txt).

#include "kernels/moe/moe_fused_iq.hpp"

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

bool has(const std::string& text, const std::string& needle) { return text.find(needle) != std::string::npos; }

int count_of(const std::string& text, const std::string& needle) {
    int n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

}  // namespace

int main() {
    using namespace hyper::qwen4;

    // ---- block bytes and row strides, from the GGUF layouts (kernels/misc/kernels.cu moe_type_bytes) --
    check(moe_fused_iq_block_bytes(23) == 136, "IQ4_XS is 136 bytes a 256-value block");
    check(moe_fused_iq_block_bytes(13) == 176, "Q5_K is 176 bytes a 256-value block");
    check(moe_fused_iq_block_bytes(12) == 0 && moe_fused_iq_block_bytes(8) == 0 && moe_fused_iq_block_bytes(0) == 0,
          "types this pair does not take have no block size here");
    check(moe_fused_iq_gu_row_bytes(2048) == 1088, "a gate/up row is 8 IQ4_XS blocks, 1,088 bytes");
    check(moe_fused_iq_down_row_bytes(512) == 352, "a down row is 2 Q5_K blocks, 352 bytes");
    // One expert: 512 gate rows + 512 up rows + 2,048 down rows = the trunk expert's 1,835,008 bytes
    // (cache_slot_size_test.cpp's trunk_raw), so the strides agree with the slot arithmetic.
    const std::size_t expert_bytes =
        2 * std::size_t(512) * moe_fused_iq_gu_row_bytes(2048) + std::size_t(2048) * moe_fused_iq_down_row_bytes(512);
    check(expert_bytes == 1835008, "one expert is 1,835,008 bytes at these row strides");

    // ---- the gate: weights and widths -------------------------------------------------------------------
    check(moe_fused_iq_supported(2048, 512, 23, 13), "Qwen4's pair (2048, 512, IQ4_XS, Q5_K) is taken");
    check(!moe_fused_iq_supported(2048, 384, 23, 13), "n_ff 384 is refused: not a multiple of 256");
    check(!moe_fused_iq_supported(2048, 640, 23, 13), "n_ff 640 (Flash-Next) is refused: not a multiple of 256");
    check(!moe_fused_iq_supported(2048, 511, 23, 13), "n_ff 511 is refused");
    check(!moe_fused_iq_supported(2047, 512, 23, 13), "n_embd 2047 is refused: not a whole super-block");
    check(!moe_fused_iq_supported(2048, 512, 12, 13), "a Q4_K gate/up (12) is refused");
    check(!moe_fused_iq_supported(2048, 512, 8, 13), "a Q8_0 gate/up (8) is refused");
    check(!moe_fused_iq_supported(2048, 512, 23, 12), "a Q4_K down (12) is refused: Strata's UD-IQ4_XS pair is not this engine's");
    check(!moe_fused_iq_supported(2048, 512, 23, 8), "a Q8_0 down (8) is refused");
    check(!moe_fused_iq_supported(0, 512, 23, 13) && !moe_fused_iq_supported(2048, 0, 23, 13),
          "a zero width is refused");
    check(!moe_fused_iq_supported(-256, 512, 23, 13), "a negative width is refused");

    // ---- tiles and the group chunk bound -----------------------------------------------------------------
    check(kMoeFusedIqGuTile == 32 && kMoeFusedIqDownTile == 64, "the tiles are 32 gate/up rows and 64 down rows");
    check(kMoeFusedIqThreads == 128 && kMoeFusedIqWarps == 4, "one row's dot runs on 4 warps, 128 threads");
    check(moe_fused_iq_gu_blocks(512) == 16, "the gate/up launch has 16 blocks over n_ff 512");
    check(moe_fused_iq_gu_blocks(512) * kMoeFusedIqGuTile == 512, "the gate/up tiles cover n_ff exactly");
    check(moe_fused_iq_down_blocks(2048) == 32, "the down launch has 32 blocks over n_embd 2048");
    check(moe_fused_iq_down_blocks(2048) * kMoeFusedIqDownTile == 2048, "the down tiles cover n_embd exactly");
    check(kMoeFusedIqGroupMax == 8, "a group chunk holds at most 8 entries");
    for (int r = 1; r <= 33; ++r)
        check(moe_fused_iq_group_chunk(r) == (r < 8 ? r : 8), "chunk(remaining) is min(8, remaining)");
    check(moe_fused_iq_group_chunk(0) == 0, "an empty remainder chunks to nothing");
    {
        int left = 9, chunks = 0, last = 0;
        while (left > 0) {
            last = moe_fused_iq_group_chunk(left);
            left -= last;
            ++chunks;
        }
        check(chunks == 2 && last == 1, "9 entries chunk as 8 then 1");
    }

    // ---- the arm: off by default, one word to turn it on --------------------------------------------------
    check(kMoeFusedIqDefault == false, "the compiled default is off");
    check(moe_fused_iq_armed(nullptr) == false, "unset is off");
    check(moe_fused_iq_armed("") == false, "empty is off");
    check(moe_fused_iq_armed("0") == false && moe_fused_iq_armed("off") == false, "0 and off are off");
    check(moe_fused_iq_armed("1") == true && moe_fused_iq_armed("on") == true, "1 and on are on");

    // ---- the source this test protects ----------------------------------------------------------------------
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string hpp = read_source(dev + "/src/hyper/arch/qwen4/kernels/moe/moe_fused_iq.hpp");
    const std::string cu = read_source(dev + "/src/hyper/arch/qwen4/kernels/moe/moe_fused_iq.cu");
    const std::string misc = read_source(dev + "/src/hyper/arch/qwen4/kernels/misc/kernels.cu");
    const std::string rows =
        read_source(dev + "/src/hyper/arch/qwen4/runtime/engine/experts/rows.cpp");

    check(!hpp.empty() && !cu.empty() && !misc.empty() && !rows.empty(), "all four sources were read");

    // The arm name, its off default and its one read.
    check(has(hpp, "HYPER_QWEN4_MOE_FUSED_IQ"), "source: the arm is named HYPER_QWEN4_MOE_FUSED_IQ");
    check(has(hpp, "kMoeFusedIqDefault = false"), "source: the compiled default is off");
    check(has(hpp, "std::getenv(\"HYPER_QWEN4_MOE_FUSED_IQ\")"), "source: the arm is read once, in moe_fused_iq_on()");
    check(!has(hpp, "#include <cuda"), "source: the header stays host-safe (no CUDA include)");

    // The gate's refusals, in the header the host test includes.
    check(has(hpp, "moe_fused_iq_supported(int n_embd, int n_ff, uint32_t gu_type, uint32_t down_type)"),
          "source: the gate takes (n_embd, n_ff, gu_type, down_type)");
    check(has(hpp, "gu_type != kMoeFusedIqGuType || down_type != kMoeFusedIqDownType"),
          "source: types other than 23/13 are refused");
    check(has(hpp, "n_ff % kMoeFusedIqQk != 0"), "source: n_ff that is not a multiple of 256 is refused");

    // The same per-entry order as kernels/misc/kernels.cu: the same dot helpers and the same kbx walks.
    for (const char* helper : {"moe_iq4xs_dot", "moe_q5k_dot"}) {
        check(has(cu, helper) && has(misc, helper), std::string("source: both files dot with ") + helper);
    }
    for (const char* walk : {"kbx += 16", "kbx += 8"}) {
        check(has(cu, walk) && has(misc, walk), std::string("source: both files walk with ") + walk);
    }
    check(has(cu, "for (int kbx = tid / 8;") && has(cu, "for (int kbx = tid / 16;"),
          "source: the IQ walk starts at tid / 8 and the Q5_K walk at tid / 16, as kernels.cu's");
    check(has(cu, "moe_fused_iq_gu_kernel") && has(cu, "moe_fused_iq_down_kernel"),
          "source: the pair is one gate/up kernel and one down kernel");
    check(has(cu, "void moe_fused_iq_launch(const MoeFusedIqArgs& a, void* stream)"),
          "source: the launch entry point is moe_fused_iq_launch(args, stream)");
    check(!has(cu, "#include \"strata/") && !has(hpp, "#include \"strata/"),
          "source: no Strata header is included; the unit is self-contained");

    // ---- the caller: wired at both prompt legs, arm-gated, MMQ fallback retained ------------------------
    check(has(rows, "#include \"kernels/moe/moe_fused_iq.hpp\""),
          "source: rows.cpp includes the pair's header");
    check(has(rows, "moe_fused_iq_on() &&"),
          "source: rows.cpp gates the pair on HYPER_QWEN4_MOE_FUSED_IQ (arm off launches nothing)");
    check(has(rows, "moe_fused_iq_supported(n_embd_, n_ff_exp_, (uint32_t) L.gu_type, (uint32_t) L.d_type)"),
          "source: rows.cpp passes the layer's own gu/down types to the shape gate");
    // The cached class run and the staged round each launch the pair: two call sites.
    check(count_of(rows, "moe_fused_iq_launch(fa, st_)") == 2,
          "source: the pair is called at the cached class run and the staged twin");
    check(has(rows, "if (iq_ok && !mf_ok && rc > 0)"),
          "source: the cached caller sits behind the arm and the older pair's own arm");
    check(has(rows, "if (iq_ok && !mf_ok && !gg_take)"),
          "source: the staged caller sits behind the arm (the card-built plan keeps MMQ)");
    check(has(rows, "moe_fused_iq_last_launches() == 2"),
          "source: a cached class run counts the pair only when both launches were enqueued");
    // The fallback: the two down statements (cached and staged) are still in the file, byte for byte.
    check(has(rows, "mmq_->mul(slot_of(r.j) + gu2"),
          "source: the cached unfused down MMQ statement is retained as the fallback");
    check(has(rows, "mmq_->mul(stage_base() + down_at"),
          "source: the staged unfused down MMQ statement is retained as the fallback");
    // Gate before down: the pair's two kernels in one launch order.
    const size_t gu_at = cu.find("moe_fused_iq_gu_kernel<<<");
    const size_t d_at = cu.find("moe_fused_iq_down_kernel<<<");
    check(gu_at != std::string::npos && d_at != std::string::npos && gu_at < d_at,
          "source: the gate/up kernel is launched before the down kernel");
    // The check site passes the args' types, not the compiled constants (moe_fused_iq.cu:318's defect).
    check(has(cu, "moe_fused_iq_supported(a.n_embd, a.n_ff, a.gu_type, a.d_type)"),
          "source: the launch gate passes a.gu_type/a.d_type, not the compiled constants");
    check(!has(cu, "moe_fused_iq_supported(a.n_embd, a.n_ff, kMoeFusedIqGuType, kMoeFusedIqDownType)"),
          "source: the compiled constants are no longer the launch gate's arguments");
    check(has(hpp, "uint32_t gu_type") && has(hpp, "uint32_t down_type"),
          "source: MoeFusedIqArgs carries the caller's gu_type and down_type");

    std::printf("moe_fused_iq_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
