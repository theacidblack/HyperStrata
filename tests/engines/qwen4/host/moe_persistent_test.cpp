// dev/tests/engines/qwen4/host/moe_persistent_test.cpp - the persistent MoE layer's gate, work
// units, grid bound and arm default.
//
// What this pins. kernels/moe/moe_persistent.hpp takes exactly one geometry: IQ4_XS gate/up
// (GGUF 23, 136 B a 256-value block) with a Q5_K down (13, 176 B), n_ff a multiple of 256, each
// width a whole number of super-blocks, and one activation image inside the shared-memory
// ceiling. A layer of 8 entries at n_ff 512 and n_embd 2048 is 8 * 16 gate/up units plus
// 8 * 32 down units - 384 queued units - and the grid is 4 CTAs a SM: 184 CTAs on the 46-SM
// owner rig, never more blocks than units. The arm HYPER_QWEN4_MOE_PERSISTENT is on by
// default and read once. The kernel walks the same per-entry order as
// kernels/misc/kernels.cu (moe_row_dot_multi / moe_row_dot_t_multi, the moe_iq4xs_dot /
// moe_q5k_dot helpers, kbx strides 16 and 8) and carries the queue its structure names: the
// ticket, the per-entry arrival spin, and the last block resetting ticket, exit count and
// counters in that order - all pinned as source text below, because the host cannot run the
// kernel. A parity test on a card gates the bits; this test gates the contract they run under.
//
// Host only: no card, no model, no engine, no sleep.
//
//   g++ -std=c++20 -Isrc/hyper/arch/qwen4 tests/engines/qwen4/host/moe_persistent_test.cpp -o moe_persistent_test
//   ./moe_persistent_test
//
// CMake target: qwen4_moe_persistent_test (registration is the wiring pass's line, not this
// file's: the BUILD.txt and CMakeLists.txt lines are named in the ship report).

#include "kernels/moe/moe_persistent.hpp"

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

}  // namespace

int main() {
    using namespace hyper::qwen4;

    // ---- block bytes and row strides, from the GGUF layouts (kernels/misc/kernels.cu moe_type_bytes) --
    check(moe_persistent_block_bytes(23) == 136, "IQ4_XS is 136 bytes a 256-value block");
    check(moe_persistent_block_bytes(13) == 176, "Q5_K is 176 bytes a 256-value block");
    check(moe_persistent_block_bytes(12) == 0 && moe_persistent_block_bytes(8) == 0 && moe_persistent_block_bytes(0) == 0,
          "types this layer does not take have no block size here");
    check(moe_persistent_gu_row_bytes(2048) == 1088, "a gate/up row is 8 IQ4_XS blocks, 1,088 bytes");
    check(moe_persistent_down_row_bytes(512) == 352, "a down row is 2 Q5_K blocks, 352 bytes");
    const std::size_t expert_bytes =
        2 * std::size_t(512) * moe_persistent_gu_row_bytes(2048) + std::size_t(2048) * moe_persistent_down_row_bytes(512);
    check(expert_bytes == 1835008, "one expert is 1,835,008 bytes at these row strides");

    // ---- the gate: types and widths, refused by name --------------------------------------------------
    check(moe_persistent_supported(2048, 512, 23, 13), "Qwen4's pair (2048, 512, IQ4_XS, Q5_K) is taken");
    check(!moe_persistent_supported(2048, 384, 23, 13), "n_ff 384 is refused: not a multiple of 256");
    check(!moe_persistent_supported(2048, 640, 23, 13), "n_ff 640 (Flash-Next) is refused: not a multiple of 256");
    check(!moe_persistent_supported(2048, 511, 23, 13), "n_ff 511 is refused");
    check(!moe_persistent_supported(2047, 512, 23, 13), "n_embd 2047 is refused: not a whole super-block");
    check(!moe_persistent_supported(2048, 512, 12, 13), "a Q4_K gate/up (12) is refused");
    check(!moe_persistent_supported(2048, 512, 8, 13), "a Q8_0 gate/up (8) is refused");
    check(!moe_persistent_supported(2048, 512, 23, 12), "a Q4_K down (12) is refused");
    check(!moe_persistent_supported(2048, 512, 23, 8), "a Q8_0 down (8) is refused");
    check(!moe_persistent_supported(0, 512, 23, 13) && !moe_persistent_supported(2048, 0, 23, 13),
          "a zero width is refused");
    check(!moe_persistent_supported(-256, 512, 23, 13), "a negative width is refused");
    check(moe_persistent_smem_bytes(512) == 5696, "the activation image stages in 5,696 bytes at n_ff 512");
    check(!moe_persistent_supported(2048, 65536, 23, 13),
          "an activation image past the shared-memory ceiling is refused");

    // ---- work units: 8 entries x n_ff 512 --------------------------------------------------------------
    check(kMoePersistentGuTile == 32 && kMoePersistentDownTile == 64, "the tiles are 32 gate/up rows and 64 down rows");
    check(kMoePersistentThreads == 128 && kMoePersistentWarps == 4, "one row's dot runs on 4 warps, 128 threads");
    check(moe_persistent_gu_units_per_entry(512) == 16, "a gate/up unit an entry at n_ff 512 is 16 (512 / 32)");
    check(moe_persistent_down_units_per_entry(2048) == 32, "a down unit an entry at n_embd 2048 is 32 (2048 / 64)");
    check(8 * moe_persistent_gu_units_per_entry(512) == 128, "8 entries carry 128 gate/up units");
    check(8 * moe_persistent_down_units_per_entry(2048) == 256, "8 entries carry 256 down units");
    check(moe_persistent_units(8, 2048, 512) == 384, "8 entries x n_ff 512 queue 384 work units in all");
    check(moe_persistent_ctr_words(8) == 10, "8 entries need a ticket, an exit count and 8 arrival counters");

    // ---- the grid bound at 46 SMs -----------------------------------------------------------------------
    check(kMoePersistentCtasPerSm == 4, "the grid multiplier is the q4_moe.cu default (Q4_FUSED_BLK=4)");
    check(moe_persistent_ctas(46, 384) == 184, "46 SMs with 384 units launch 184 CTAs");
    check(moe_persistent_ctas(46, 384) <= 4 * 46, "the grid stays at or under the 4-a-SM bound on 46 SMs");
    check(moe_persistent_ctas(46, 10) == 10, "never more blocks than work units");
    check(moe_persistent_ctas(0, 384) == 0 && moe_persistent_ctas(46, 0) == 0, "no SMs or no units: no grid");

    // ---- the arm: OFF by default (2026-12-11 output corruption), explicit opt-in only -------------------
    check(kMoePersistentDefault == false, "the compiled default is off");
    check(moe_persistent_armed(nullptr) == false, "unset is off (the compiled default)");
    check(moe_persistent_armed("") == false, "empty is off (the compiled default)");
    check(moe_persistent_armed("0") == false && moe_persistent_armed("off") == false &&
              moe_persistent_armed("no") == false && moe_persistent_armed("false") == false,
          "0, off, no and false are the control arm");
    check(moe_persistent_armed("1") == true && moe_persistent_armed("on") == true &&
              moe_persistent_armed("yes") == true && moe_persistent_armed("true") == true,
          "1, on, yes and true are on");
    check(moe_persistent_armed("anything") == false, "any other word is off: opt-in needs an explicit on-word");

    // ---- the source this test protects ----------------------------------------------------------------------
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string hpp = read_source(dev + "/src/hyper/arch/qwen4/kernels/moe/moe_persistent.hpp");
    const std::string cu = read_source(dev + "/src/hyper/arch/qwen4/kernels/moe/moe_persistent.cu");
    const std::string misc = read_source(dev + "/src/hyper/arch/qwen4/kernels/misc/kernels.cu");

    check(!hpp.empty() && !cu.empty() && !misc.empty(), "all three sources were read");

    // The arm name, its on default and its one read.
    check(has(hpp, "HYPER_QWEN4_MOE_PERSISTENT"), "source: the arm is named HYPER_QWEN4_MOE_PERSISTENT");
    check(has(hpp, "kMoePersistentDefault = false"), "source: the compiled default is off");
    check(has(hpp, "std::getenv(\"HYPER_QWEN4_MOE_PERSISTENT\")"), "source: the arm is read once, in moe_persistent_on()");
    check(!has(hpp, "#include <cuda"), "source: the header stays host-safe (no CUDA include)");

    // The gate's refusals, in the header the host test includes.
    check(has(hpp, "moe_persistent_supported(int n_embd, int n_ff, uint32_t gu_type, uint32_t down_type)"),
          "source: the gate takes (n_embd, n_ff, gu_type, down_type)");
    check(has(hpp, "gu_type != kMoePersistentGuType || down_type != kMoePersistentDownType"),
          "source: types other than 23/13 are refused");
    check(has(hpp, "n_ff % kMoePersistentQk != 0"), "source: n_ff that is not a multiple of 256 is refused");

    // The same per-entry order as kernels/misc/kernels.cu: the same dot helpers and the same kbx walks.
    for (const char* helper : {"moe_iq4xs_dot", "moe_q5k_dot"}) {
        check(has(cu, helper) && has(misc, helper), std::string("source: both files dot with ") + helper);
    }
    for (const char* walk : {"kbx += 16", "kbx += 8"}) {
        check(has(cu, walk) && has(misc, walk), std::string("source: both files walk with ") + walk);
    }
    check(has(cu, "for (int kbx = tid / 8;") && has(cu, "for (int kbx = tid / 16;"),
          "source: the IQ walk starts at tid / 8 and the Q5_K walk at tid / 16, as kernels.cu's");

    // The queue: ticket, arrival spin, and the last block's reset in that order. The reset pin
    // is positional - a reset that cleared the counters before the ticket, or no reset at all,
    // would leave ctr dirty for the next launch and hang it on a stale ticket.
    check(has(cu, "s_unit = atomicAdd(&ctr[0], 1)"), "source: tid 0 takes the next work unit off ctr[0]");
    check(has(cu, "atomicAdd(&ctr[2 + p], 1)"), "source: a finished gate/up unit lands entry p's arrival counter");
    check(has(cu, "while (ld_volatile_int(&ctr[2 + p]) < u1) __nanosleep(64);"),
          "source: a down unit spins on entry p's arrival counter before it builds the image");
    const std::string::size_type exit_at = cu.find("atomicAdd(&ctr[1], 1)");
    const std::string::size_type ticket_at = cu.find("ctr[0] = 0;");
    const std::string::size_type counters_at = cu.find("for (int i = 0; i < n_entries; ++i) ctr[2 + i] = 0;");
    check(exit_at != std::string::npos && ticket_at != std::string::npos && counters_at != std::string::npos,
          "source: the last block resets the ticket and the counters");
    check(exit_at < ticket_at && ticket_at < counters_at,
          "source: the reset is ordered - exit count, then ticket, then the arrival counters");
    check(has(cu, "== static_cast<int>(gridDim.x) - 1"), "source: only the last block out resets");

    check(has(cu, "moe_persistent_kernel"), "source: the layer is one kernel");
    check(has(cu, "bool moe_persistent_launch(const MoePersistentArgs& a, void* stream)"),
          "source: the launch entry point is moe_persistent_launch(args, stream)");
    check(!has(cu, "#include \"strata/") && !has(hpp, "#include \"strata/") &&
              !has(cu, "#include <strata") && !has(hpp, "#include <strata"),
          "source: no inherited engine header is included; the unit is self-contained");

    std::printf("moe_persistent_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
