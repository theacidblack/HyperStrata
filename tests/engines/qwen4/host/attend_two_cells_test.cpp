// dev/tests/engines/qwen4/host/attend_two_cells_test.cpp - the two-cell decode arm's host-visible promises:
// the default-off switch, the KV-format fallback table, the chunk/scratch arithmetic, the selection rule the
// new kernel states, and a host reduce12 checked against hand-computed sums.
//
// What this pins, one fact at a time:
// - HYPER_QWEN4_ATTEND_TWO_CELLS is read once and compiled OFF: absent, empty, the off spellings and any
//   unrecognised value leave it off; only 1/on/true/yes turn it on (attend_two_from, kEnvAttendTwoDefault).
// - The fallback table trait 14 needs: q4_0 takes the two-cell kernel only when armed; q8_0 and fp16 keep the
//   existing flash/mask arms armed or not; anything else is refused by name. The table is checked both as
//   attend_two_route() answers and as source text in the header and the .cu, and the .cu must not grow
//   q8_0/fp16 two-cell launchers.
// - The selection rule the .cu states - top 512 complete blocks plus the trailing incomplete block, walked
//   by AttendMaskWalk - is read out of the .cu source, so deleting the rule or the walk fails here.
// - reduce12 as a pure host butterfly over 32 lanes: at three inputs whose sums are exact in float, every
//   head's scattered output equals the hand-computed 12-head sum. The third input is a tie (every head sums
//   to the same 32.0) with every output finite - no NaN anywhere.
//
// Host only: no card, no model, no engine. The device kernel's speed and its GPU parity are PENDING a build
// and a same-binary A/B; nothing here measures either.
//
//   g++ -std=c++20 -I src/hyper/arch/qwen4 tests/engines/qwen4/host/attend_two_cells_test.cpp -o attend_two_cells_test
//   ./attend_two_cells_test
//
// CMake target: attend_two_cells_test (registered by one hyper_add_suite_test line in dev/CMakeLists.txt).

#include "attention/qwen4_attend_two.hpp"

#include <cmath>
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

// ---- the host reduce12 ------------------------------------------------------------------------------
// The device butterfly (qwen4_attend_two.cu, reduce12) replayed lane by lane: part[lane][h] is lane's
// partial sum for head h (heads 8..15 are the zero pad in the kernel; here heads 0..11 are real and 12..15
// stay zero, as the test inputs build them). Each stage pairs lane with lane^offset and adds the same two
// operands the shuffle form adds, so the host result must match the hand sums below bit for bit on inputs
// whose every partial sum is exact in float.
int host_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

void host_reduce12(const float in[32][16], float out[32]) {
    float r8[32][8];
    for (int lane = 0; lane < 32; ++lane) {
        const bool hi = (lane & 16) != 0;
        const int partner = lane ^ 16;
        const bool phi = (partner & 16) != 0;
        for (int i = 0; i < 8; ++i)
            r8[lane][i] = (hi ? in[lane][i + 8] : in[lane][i]) + (phi ? in[partner][i] : in[partner][i + 8]);
    }
    float r4[32][4];
    for (int lane = 0; lane < 32; ++lane) {
        const bool hi = (lane & 8) != 0;
        const int partner = lane ^ 8;
        const bool phi = (partner & 8) != 0;
        for (int i = 0; i < 4; ++i)
            r4[lane][i] = (hi ? r8[lane][i + 4] : r8[lane][i]) + (phi ? r8[partner][i] : r8[partner][i + 4]);
    }
    float r2[32][2];
    for (int lane = 0; lane < 32; ++lane) {
        const bool hi = (lane & 4) != 0;
        const int partner = lane ^ 4;
        const bool phi = (partner & 4) != 0;
        for (int i = 0; i < 2; ++i)
            r2[lane][i] = (hi ? r4[lane][i + 2] : r4[lane][i]) + (phi ? r4[partner][i] : r4[partner][i + 2]);
    }
    float r1[32];
    for (int lane = 0; lane < 32; ++lane) {
        const bool hi2 = (lane & 2) != 0;
        const int partner = lane ^ 2;
        const bool phi2 = (partner & 2) != 0;
        r1[lane] = (hi2 ? r2[lane][1] : r2[lane][0]) + (phi2 ? r2[partner][0] : r2[partner][1]);
    }
    for (int lane = 0; lane < 32; ++lane) out[lane] = r1[lane] + r1[lane ^ 1];
}

// Lane l ends holding head host_head_of_lane(l); lanes l and l^1 agree. expected[h] is the hand sum.
void check_reduce12(const float in[32][16], const float expected[16], const char* what) {
    float out[32];
    host_reduce12(in, out);
    for (int lane = 0; lane < 32; ++lane) {
        const int h = host_head_of_lane(lane);
        check(std::isfinite(out[lane]), std::string(what) + ": lane output is finite (no NaN)");
        check(out[lane] == expected[h],
              std::string(what) + ": lane " + std::to_string(lane) + " holds head " + std::to_string(h) +
                  "'s hand-computed sum " + std::to_string(expected[h]));
    }
}

}  // namespace

int main() {
    using namespace hyper::qwen4;

    // ---- geometry the kernel is written for -----------------------------------------------------------
    check(kTwoDim == 256, "the two-cell kernel is written for 256-value heads");
    check(kTwoGroup == 8, "eight query heads a KV head (16 over 2)");
    check(kTwoChunk == 64, "64 KV cells a chunk CTA");
    check(kTwoPartFloats == 2064, "one chunk partial is 2*8 + 8*256 = 2064 floats");
    check(attend_two_supported(256, 16, 2), "16 heads over 2 KV heads at dim 256 is supported");
    check(!attend_two_supported(256, 16, 3), "16 over 3 is not a whole group of 8, refused by the shape check");
    check(!attend_two_supported(128, 16, 2), "dim 128 is not this kernel");

    // ---- the arm: read once, compiled default OFF -------------------------------------------------------
    check(!kEnvAttendTwoDefault, "the compiled default of HYPER_QWEN4_ATTEND_TWO_CELLS is OFF");
    check(attend_two_from(nullptr) == AttendTwoArm::kOff, "absent env leaves the two-cell arm off");
    check(attend_two_from("") == AttendTwoArm::kOff, "empty env leaves the two-cell arm off");
    check(attend_two_from("0") == AttendTwoArm::kOff, "\"0\" leaves the two-cell arm off");
    check(attend_two_from("off") == AttendTwoArm::kOff, "\"off\" leaves the two-cell arm off");
    check(attend_two_from("no") == AttendTwoArm::kOff, "\"no\" leaves the two-cell arm off");
    check(attend_two_from("garbage") == AttendTwoArm::kOff, "an unrecognised value leaves the arm off");
    check(attend_two_from("1") == AttendTwoArm::kOn, "\"1\" turns the two-cell arm on");
    check(attend_two_from("on") == AttendTwoArm::kOn, "\"on\" turns the two-cell arm on");
    check(attend_two_from("true") == AttendTwoArm::kOn, "\"true\" turns the two-cell arm on");
    check(attend_two_from("yes") == AttendTwoArm::kOn, "\"yes\" turns the two-cell arm on");

    // ---- the KV-format fallback table -------------------------------------------------------------------
    check(attend_two_route(kAttendTwoFmtQ4, true) == AttendTwoRoute::kTwoCells,
          "q4_0 armed takes the two-cell kernel");
    check(attend_two_route(kAttendTwoFmtQ4, false) == AttendTwoRoute::kExistingArm,
          "q4_0 disarmed keeps the existing arms unchanged");
    check(attend_two_route(kAttendTwoFmtQ8, true) == AttendTwoRoute::kExistingArm,
          "q8_0 armed still keeps the existing arms (no two-cell q8_0 kernel)");
    check(attend_two_route(kAttendTwoFmtQ8, false) == AttendTwoRoute::kExistingArm,
          "q8_0 disarmed keeps the existing arms unchanged");
    check(attend_two_route(kAttendTwoFmtF16, true) == AttendTwoRoute::kExistingArm,
          "fp16 armed still keeps the existing arms (no two-cell fp16 kernel)");
    check(attend_two_route(kAttendTwoFmtF16, false) == AttendTwoRoute::kExistingArm,
          "fp16 disarmed keeps the existing arms unchanged");
    check(attend_two_route(99, true) == AttendTwoRoute::kRefuseByName, "an unknown format is refused by name");
    check(attend_two_route(-1, false) == AttendTwoRoute::kRefuseByName, "a negative format is refused by name");
    check(std::string(attend_two_format_name(kAttendTwoFmtQ4)) == "q4_0", "format 0 names q4_0");
    check(std::string(attend_two_format_name(kAttendTwoFmtQ8)) == "q8_0", "format 1 names q8_0");
    check(std::string(attend_two_format_name(kAttendTwoFmtF16)) == "fp16", "format 2 names fp16");
    check(std::string(attend_two_format_name(99)) == "unknown", "an unknown format names itself unknown");
    const std::string refusal = attend_two_refusal(99);
    check(has(refusal, "unknown KV format 99"), "the refusal names the unknown format value");
    check(has(refusal, "(expected q4_0, q8_0 or fp16)"), "the refusal names the formats that exist");

    // ---- chunk count and scratch ------------------------------------------------------------------------
    check(attend_two_chunk_count(512) == 33, "512 selected blocks plus the trailing block fill 33 chunks of 64");
    check(attend_two_chunk_count(16) == 2, "64 + trailing positions spill into a second chunk");
    check(attend_two_chunk_count(15) == 1, "60 + trailing 4 positions fit one chunk exactly");
    check(attend_two_chunk_count(0) == 1, "no selection ceiling launches one chunk (the dense walk runs there)");
    check(attend_two_chunk_count(-3) == 1, "a negative selection ceiling launches one chunk");
    // 4 rows x 2 KV heads x 33 chunks x 2064 floats x 4 bytes.
    check(attend_two_q4_scratch(4, 16, 2, 256, 512) == (size_t) 2179584,
          "a four-row decode call sizes 2,179,584 bytes of two-cell scratch");
    check(attend_two_q4_scratch(4, 16, 2, 128, 512) == 0, "an unsupported dim sizes no scratch");
    check(attend_two_q4_scratch(0, 16, 2, 256, 512) == 0, "zero rows size no scratch");

    // ---- the source this test protects ----------------------------------------------------------------------
    // The shadow of the tests/engines/qwen4/host folder: four parents up is dev/.
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {  // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string hpp = read_source(dev + "/src/hyper/arch/qwen4/attention/qwen4_attend_two.hpp");
    const std::string cu = read_source(dev + "/src/hyper/arch/qwen4/attention/qwen4_attend_two.cu");
    check(!hpp.empty(), "qwen4_attend_two.hpp was read");
    check(!cu.empty(), "qwen4_attend_two.cu was read");

    check(has(hpp, "HYPER_QWEN4_ATTEND_TWO_CELLS"), "source: the arm reads HYPER_QWEN4_ATTEND_TWO_CELLS");
    check(has(hpp, "inline constexpr bool kEnvAttendTwoDefault = false;"),
          "source: the compiled default is OFF");
    check(has(hpp, "static const bool on = attend_two_from(std::getenv(\"HYPER_QWEN4_ATTEND_TWO_CELLS\"))"),
          "source: the env is read once into one static");
    check(has(hpp, "return armed ? AttendTwoRoute::kTwoCells : AttendTwoRoute::kExistingArm;"),
          "source: q4_0 takes the new kernel only when armed");
    check(has(hpp, "if (kv_fmt == kAttendTwoFmtQ8 || kv_fmt == kAttendTwoFmtF16) return "
                   "AttendTwoRoute::kExistingArm;"),
          "source: q8_0 and fp16 keep the existing arms at either arm state");
    check(has(hpp, "return AttendTwoRoute::kRefuseByName;"), "source: an unknown format is refused by name");
    check(has(hpp, "attend_two: unknown KV format "), "source: the refusal text names the format");

    check(has(cu, "top 512 complete blocks"), "source: the .cu states the top-512 complete blocks rule");
    check(has(cu, "kQsaTopBlocks"), "source: the .cu names the kQsaTopBlocks ceiling the caller passes");
    check(has(cu, "plus the trailing incomplete block"), "source: the .cu states the trailing incomplete block");
    check(has(cu, "AttendMaskWalk"), "source: the selection is walked by AttendMaskWalk, as flash/mask walk it");
    check(has(cu, "two KV cells a step"), "source: the score phase steps two KV cells at a time");
    check(has(cu, "base += kWarps * 2"), "source: the two-cell step advances a warp pair per iteration");
    check(has(cu, "for (; c + 4 <= n_here; c += 4)"), "source: the value fold takes four cells at a time");
    check(has(cu, "two_fold_cell(acc, &spt[c * kTwoGroup], v0);"),
          "source: the four-cell fold folds in ascending cell order");
    check(has(cu, "__shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16)"),
          "source: reduce12 exists with warp_sum's pairing order");
    check(has(cu, "if (!attend_two_enabled()) return false;"),
          "source: the launcher enqueues nothing while the arm is off, so the fallback is unchanged");
    check(has(cu, "bool attend_two_q4("), "source: the q4_0 two-cell launcher exists");
    check(!has(cu, "attend_two_q8"), "source: no two-cell q8_0 launcher exists to shadow the q8_0 arms");
    check(!has(cu, "attend_two_f16"), "source: no two-cell fp16 launcher exists to shadow the fp16 arms");
    check(!has(hpp, "attend_two_q8") && !has(hpp, "attend_two_f16"),
          "source: the header declares no q8_0/fp16 two-cell launcher");

    // ---- reduce12 against hand-computed sums ------------------------------------------------------------
    check(host_head_of_lane(0) == 0 && host_head_of_lane(2) == 1 && host_head_of_lane(16) == 8 &&
              host_head_of_lane(30) == 15 && host_head_of_lane(31) == 15,
          "the lane-to-head map the scatter writes by");

    float in1[32][16];
    float expect1[16] = {0};
    for (int lane = 0; lane < 32; ++lane) {
        for (int h = 0; h < 16; ++h) in1[lane][h] = h < 12 ? (float) (lane + 32 * h) : 0.0f;
    }
    // sum over lanes of (lane + 32h) = 496 + 1024h, exact integers in float.
    for (int h = 0; h < 12; ++h) expect1[h] = (float) (496 + 1024 * h);
    check(expect1[0] == 496.0f && expect1[5] == 5616.0f && expect1[11] == 11760.0f,
          "hand sums for the integer input: 496, 5616 and 11760 at heads 0, 5 and 11");
    check_reduce12(in1, expect1, "reduce12 integer input");

    float in2[32][16];
    float expect2[16] = {0};
    for (int lane = 0; lane < 32; ++lane) {
        for (int h = 0; h < 16; ++h)
            in2[lane][h] = h < 12 ? ((lane & 1) ? 0.125f : 0.0625f) * (float) (h + 1) : 0.0f;
    }
    // 16 even lanes at 1/16 and 16 odd lanes at 1/8 give 3*(h+1), exact binary fractions.
    for (int h = 0; h < 12; ++h) expect2[h] = (float) (3 * (h + 1));
    check(expect2[0] == 3.0f && expect2[11] == 36.0f, "hand sums for the fraction input: 3 and 36 at heads 0 and 11");
    check_reduce12(in2, expect2, "reduce12 fraction input");

    // The tie: every head's partials are identical (1.0 a lane), so all twelve sums tie at 32.0.
    float in3[32][16];
    float expect3[16] = {0};
    for (int lane = 0; lane < 32; ++lane) {
        for (int h = 0; h < 16; ++h) in3[lane][h] = h < 12 ? 1.0f : 0.0f;
    }
    for (int h = 0; h < 12; ++h) expect3[h] = 32.0f;
    check_reduce12(in3, expect3, "reduce12 tie input (all heads equal, NaN-free)");

    std::printf("attend_two_cells_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
