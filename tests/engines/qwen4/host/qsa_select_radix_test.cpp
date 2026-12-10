// dev/tests/engines/qwen4/host/qsa_select_radix_test.cpp - the radix form QSA select arm's
// host-visible promises, held to hand-worked values.
//
// What this pins, without a card:
//   - the arm HYPER_QWEN4_QSA_SELECT_RADIX and its compiled OFF default: absent, empty, the off
//     spellings and anything unrecognised leave it off; only 1/on/true/yes turn it on
//     (qsa_radix_arm_from, kEnvQsaRadixDefault), read once in qsa_radix_enabled(); arm off (or a
//     shape/stride that is not ours) makes every launcher in the .cu return false before any
//     launch, so the caller keeps the existing selector;
//   - trap 6: a block key is the mean of its 4 raw keys BEFORE RMSNorm and BEFORE RoPE, rotated
//     at 4b with NEOX pairs (trap 11) - pinned by a mean-then-norm case whose norm-then-mean
//     answer differs, and a rope case at positions 4b vs the block's last token;
//   - trap 7: the score is (1/sqrt(128)) * sum_h ReLU(q_idx . kbar) on a tiny fixed key set - a
//     negative head dot contributes 0, the sum is scaled, and two identical keys tie bit for bit;
//   - trap 8: top 512 complete blocks plus the trailing incomplete block, always; below 2049
//     positions every block is selected; at the 512 boundary a deliberate tie keeps the lower
//     block index and drops the higher (host oracle, header);
//   - the scratch arithmetic for 512 blocks: the register select's shared bytes, its register
//     reach in blocks and tokens, and the picked-ids bytes at the 512 budget.
//
// Host only: no card, no model, no engine, no sleep. Expected values are worked by hand below;
// the header's pure functions are checked against them, and source pins tie the same promises to
// the shipped header/kernel text, in cache_slot_size_test's style.
//
//   g++ -std=c++20 -I src/hyper/arch/qwen4 tests/engines/qwen4/host/qsa_select_radix_test.cpp -o qsa_select_radix_test
//   ./qsa_select_radix_test
//
// CMake target: qsa_select_radix_test (registered by one hyper_add_suite_test line in
// dev/CMakeLists.txt with the qwen4 include directories; not added by the change that wrote this
// test, so the lines are named in its report).

#include "attention/qwen4_qsa_select_radix.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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

bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol * (1.0f + std::fabs(b)); }

std::string read_source(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool has(const std::string& text, const std::string& needle) { return text.find(needle) != std::string::npos; }

bool contains_block(const hyper::qwen4::QsaSelection& sel, int32_t b) {
    for (int i = 0; i < sel.n_block; ++i)
        if (sel.block[i] == b) return true;
    return false;
}

}  // namespace

int main() {
    using namespace hyper::qwen4;

    // ---- geometry: this port's constants are the engine's, not a sibling's ----------------------
    check(kQsaRadixDim == 128 && kQsaDim == 128, "indexer keys are 128-wide (MQA)");
    check(kQsaRadixHeads == 4 && kQsaHeads == 4, "indexer query heads are 4");
    check(kQsaRadixRatio == 4 && kQsaRatio == 4, "ratio 4 pools indexer keys only");
    check(kQsaRadixTopBlocks == 512 && kQsaTopBlocks == 512, "512 complete blocks at ratio 4");
    check(kQsaRadixTopTokens == 2048 && kQsaTopTokens == 2048, "the 2048-token budget");
    check(near(qsa_radix_scale(), 1.0f / std::sqrt(128.0f), 1e-7f), "trap 7 scale is 1/sqrt(128)");

    // ---- the arm and its OFF default --------------------------------------------------------------
    check(qsa_radix_arm_from(nullptr) == QsaRadixArm::kOff, "absent env leaves the radix select arm off");
    check(qsa_radix_arm_from("") == QsaRadixArm::kOff, "empty env leaves the radix select arm off");
    check(qsa_radix_arm_from("0") == QsaRadixArm::kOff, "\"0\" leaves the arm off");
    check(qsa_radix_arm_from("off") == QsaRadixArm::kOff, "\"off\" leaves the arm off");
    check(qsa_radix_arm_from("no") == QsaRadixArm::kOff, "\"no\" leaves the arm off");
    check(qsa_radix_arm_from("garbage") == QsaRadixArm::kOff, "an unrecognised value leaves the arm off");
    check(qsa_radix_arm_from("1") == QsaRadixArm::kOn, "\"1\" turns the arm on");
    check(qsa_radix_arm_from("on") == QsaRadixArm::kOn, "\"on\" turns the arm on");
    check(qsa_radix_arm_from("true") == QsaRadixArm::kOn, "\"true\" turns the arm on");
    check(qsa_radix_arm_from("yes") == QsaRadixArm::kOn, "\"yes\" turns the arm on");
    check(kEnvQsaRadixDefault == false, "the compiled default of the arm is OFF");

    // ---- the shape/stride gate: false before any launch when the shape is not ours ----------------
    check(qsa_radix_shape_ok(128, 4, 4, 256, QsaCacheFmt::kF16), "f16 at stride 256 bytes is ours");
    check(qsa_radix_shape_ok(128, 4, 4, 136, QsaCacheFmt::kQ8_0), "q8_0 at stride 136 bytes is ours");
    check(qsa_radix_shape_ok(128, 4, 4, 72, QsaCacheFmt::kQ4_0), "q4_0 at stride 72 bytes is ours");
    check(!qsa_radix_shape_ok(256, 4, 4, 512, QsaCacheFmt::kF16), "a 256-wide indexer head is not ours");
    check(!qsa_radix_shape_ok(128, 8, 4, 256, QsaCacheFmt::kF16), "8 indexer heads is not ours");
    check(!qsa_radix_shape_ok(128, 4, 8, 256, QsaCacheFmt::kF16), "ratio 8 is not ours");
    check(!qsa_radix_shape_ok(128, 4, 4, 512, QsaCacheFmt::kF16), "a wider pooled stride is not ours");
    check(!qsa_radix_shape_ok(128, 4, 4, 72, QsaCacheFmt::kF16), "the q4_0 stride under f16 is not ours");
    check(!qsa_radix_shape_ok(0, 0, 0, 0, QsaCacheFmt::kF16), "a zero shape is refused");

    // ---- trap 6: mean of the raw keys BEFORE the norm, rotated at 4b (NEOX pairs, trap 11) -------
    {
        // dim 2, no rotation (rotary 0), gamma 1, eps 0. Raw rows [3,0] [1,0] [0,0] [0,0]:
        // mean-then-norm gives mean [1,0], inv = 1/sqrt(1/2) = sqrt(2), out [sqrt(2), 0].
        // Norm-then-mean would give ([1.414,0] + [1.414,0] + 0 + 0)/4 = [0.707, 0] - refused.
        const float raw[8] = {3, 0, 1, 0, 0, 0, 0, 0};
        const float gamma[2] = {1, 1};
        float out[2] = {0, 0};
        qsa_pool_block(raw, 4, 2, 0, 0, gamma, 1.f, 0.f, out);
        check(near(out[0], std::sqrt(2.0f), 1e-6f), "trap 6: pooled key is the mean BEFORE the norm");
        check(near(out[1], 0.f, 1e-6f), "trap 6: the zero channel stays zero");
        check(std::fabs(out[0] - 0.70710678f) > 0.1f, "trap 6: not the norm-then-mean answer");
    }
    {
        // dim 4, rotary 4 (pairs p with p+2), theta_scale 1 so both pairs take angle = pos.
        // Block b = 1 rotates at 4b = 4, not at its last token 7. Mean [1,0,0,0] norms to
        // [2,0,0,0] (inv = 1/sqrt(1/4) = 2); the pair (0,2) at angle 4 gives [2cos4, 0, 2sin4, 0].
        const float raw[16] = {4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const float gamma[4] = {1, 1, 1, 1};
        float out[4] = {0, 0, 0, 0};
        qsa_pool_block(raw, 4, 4, 4, 4, gamma, 1.f, 0.f, out);
        check(near(out[0], 2.0f * std::cos(4.0f), 1e-6f), "trap 6/11: rotated at 4b, pair p with p+half");
        check(near(out[2], 2.0f * std::sin(4.0f), 1e-6f), "trap 6/11: the partner value carries the sine");
        check(std::fabs(out[0] - 2.0f * std::cos(7.0f)) > 0.1f, "trap 6: not rotated at the last token");
        check(near(out[1], 0.f, 1e-6f) && near(out[3], 0.f, 1e-6f), "trap 6: quiet channels stay quiet");
    }

    // ---- trap 7: the rectified score on a tiny fixed key set --------------------------------------
    {
        // One query, 4 heads of 128 (all zero except dims 0 and 1) against block keys:
        //   head 0: q = [2,-1]  head 1: q = [-3,0]  head 2: q = [0,4]  head 3: q = [0,0]
        // block A k = [1,1]: dots 1, -3, 4, 0 -> ReLU sum 1 + 0 + 4 + 0 = 5 (a negative head dot
        // contributes 0, never a negative score), scaled by 1/sqrt(128).
        // block B k = [-1,0]: dots -2, 3, 0, 0 -> ReLU sum 3. Block C k = [-1,-1]: dots -1, 3,
        // -4, 0 -> ReLU sum 3. B and C tie. Block D k = [0,0] scores exactly 0.
        std::vector<float> q(4 * 128, 0.f);
        q[0 * 128 + 0] = 2.f;  q[0 * 128 + 1] = -1.f;
        q[1 * 128 + 0] = -3.f;
        q[2 * 128 + 1] = 4.f;
        std::vector<float> ka(128, 0.f), kb(128, 0.f), kc(128, 0.f), kd(128, 0.f);
        ka[0] = 1.f;  ka[1] = 1.f;
        kb[0] = -1.f;
        kc[0] = -1.f; kc[1] = -1.f;
        const float scale = 1.0f / std::sqrt(128.0f);
        const float sa = qsa_radix_score_heads(q.data(), ka.data());
        const float sb = qsa_radix_score_heads(q.data(), kb.data());
        const float sc2 = qsa_radix_score_heads(q.data(), kc.data());
        const float sd = qsa_radix_score_heads(q.data(), kd.data());
        check(near(sa, 5.0f * scale, 1e-6f), "trap 7: (1/sqrt128) * (ReLU 1 + ReLU -3 + ReLU 4 + 0)");
        check(near(sb, 3.0f * scale, 1e-6f), "trap 7: a flipped key flips which head drops out");
        check(near(sc2, 3.0f * scale, 1e-6f), "trap 7: B and C tie at 3 * scale");
        check(sd == 0.0f, "trap 7: no head fires, the score is exactly 0, never negative");
        check(sa > sb && sb == sc2, "trap 7: the ordering the selector ranks by");
    }

    // ---- trap 8: top 512 plus the tail, below-2049, and the boundary tie ---------------------------
    {
        // Below 2049 positions every block is selected (512 complete blocks at 2048 tokens).
        std::vector<float> score(512, 1.f);
        QsaSelection sel;
        check(qsa_radix_below_all(2048), "trap 8: 2048 positions is below 2049");
        check(!qsa_radix_below_all(2049), "trap 8: 2049 positions is the stated edge");
        check(!qsa_radix_below_all(-1), "trap 8: a negative count is not below-all");
        check(qsa_radix_select_oracle(score.data(), 512, 2047, &sel), "oracle accepts 512 blocks at pos 2047");
        check(sel.n_block == 512, "below 2049: all 512 complete blocks are selected");
        check(sel.block[0] == 0 && sel.block[511] == 511, "below 2049: ascending identity");
        check(!sel.has_tail(), "pos 2047 ends on a block boundary: no tail");
        // One token in: 2049 positions, still 512 complete blocks plus a 1-token tail.
        check(qsa_radix_select_oracle(score.data(), 512, 2048, &sel), "oracle accepts pos 2048");
        check(sel.n_block == 512 && sel.has_tail() && sel.tail_first == 2048 && sel.tail_last == 2048,
              "2049 positions: every complete block plus its 1-token tail");
    }
    {
        // Past the budget: 513 complete blocks, distinct descending scores, plus a 3-token tail.
        // Top 512 by score is blocks 0..511; the tail rides beside them, never in the budget.
        std::vector<float> score(513);
        for (int b = 0; b < 513; ++b) score[(size_t) b] = (float) (513 - b);
        QsaSelection sel;
        check(qsa_radix_select_oracle(score.data(), 513, 2054, &sel), "oracle accepts 513 blocks at pos 2054");
        check(sel.n_block == 512, "past the budget: exactly 512 complete blocks");
        check(sel.block[0] == 0 && sel.block[511] == 511, "descending scores keep blocks 0..511");
        check(!contains_block(sel, 512), "the lowest-scored complete block drops out");
        check(sel.has_tail() && sel.tail_first == 2052 && sel.tail_last == 2054, "the trailing block is always kept");
    }
    {
        // The deliberate tie at the boundary: blocks 511 and 512 get bit-identical scores from the
        // rectified oracle on identical keys; blocks 0..510 score higher. Top 512 must keep the
        // lower index (511) and drop 512. n = 513 blocks at pos 2051 (2052 tokens, no tail).
        std::vector<float> q(4 * 128, 0.f);
        q[0] = 1.f;  // head 0 reads dim 0 only
        std::vector<float> ktie(128, 0.f);
        ktie[0] = 1.f;
        const float tie_score = qsa_radix_score_heads(q.data(), ktie.data());
        std::vector<float> score(513);
        for (int b = 0; b < 511; ++b) score[(size_t) b] = tie_score + (float) (511 - b);
        score[511] = tie_score;
        score[512] = qsa_radix_score_heads(q.data(), ktie.data());  // identical key, identical score
        check(score[511] == score[512], "the tie is deliberate: bit-identical scores at the boundary");
        QsaSelection sel;
        check(qsa_radix_select_oracle(score.data(), 513, 2051, &sel), "oracle accepts the tie field at pos 2051");
        check(sel.n_block == 512, "the tie field keeps exactly 512 blocks");
        check(contains_block(sel, 511), "tie at the boundary: the lower block index wins");
        check(!contains_block(sel, 512), "tie at the boundary: the higher block index drops");
        check(!sel.has_tail(), "pos 2051 ends on a boundary: no tail");
        // Ascending order, whatever order the ranks were found in.
        bool ascending = true;
        for (int i = 1; i < sel.n_block; ++i) ascending = ascending && sel.block[i - 1] < sel.block[i];
        check(ascending, "the selection is emitted ascending by block");
    }
    {
        // The order key the card radix walks: monotone in the score, NaN below every finite
        // value, -0.0 folded onto +0.0 - the radix map, so its threshold picks the oracle's set.
        check(qsa_radix_order_key(2.f) > qsa_radix_order_key(1.f), "order key rises with the score");
        check(qsa_radix_order_key(1.f) > qsa_radix_order_key(0.f), "order key: positive above zero");
        check(qsa_radix_order_key(0.f) > qsa_radix_order_key(-1.f), "order key: zero above negative");
        const float inf = std::numeric_limits<float>::infinity();
        check(qsa_radix_order_key(-1.f) > qsa_radix_order_key(-inf), "order key: negative above -inf");
        const float nan = std::nanf("");
        check(qsa_radix_order_key(nan) < qsa_radix_order_key(-inf), "order key: NaN ranks last");
        check(qsa_radix_order_key(-0.0f) == qsa_radix_order_key(0.0f), "order key: -0.0 folds to +0.0");
        // Refusals.
        QsaSelection sel;
        const float one[1] = {1.f};
        check(!qsa_radix_select_oracle(nullptr, 1, 3, &sel), "oracle refuses a null score row");
        check(!qsa_radix_select_oracle(one, 2, 3, &sel), "oracle refuses blocks past the complete count");
        check(!qsa_radix_select_oracle(one, -1, 3, &sel), "oracle refuses a negative block count");
    }

    // ---- scratch arithmetic for 512 blocks ---------------------------------------------------------
    check(qsa_radix_select_shared_bytes() == (size_t) 32908, "shared bytes: (32 warps * 256 bins + 33 + 2) * 4");
    check(qsa_radix_select_shared_bytes() < (size_t) 48 * 1024, "the shared stage fits an un-opted CTA");
    check(qsa_radix_select_ids_bytes(512) == (size_t) 2048, "512 picked ids are 2048 bytes");
    check(qsa_radix_select_ids_bytes(0) == 0 && qsa_radix_select_ids_bytes(-1) == 0, "no budget, no ids bytes");
    check(kQsaRadixThreads == 1024 && kQsaRadixPer == 33, "1024 threads at 33 keys a thread");
    check(kQsaRadixMaxBlocksReg == 33792, "the register reach is 1024 * 33 blocks");
    check(kQsaRadixMaxBlocksReg * kQsaRadixRatio == 135168, "33792 blocks are 135168 tokens");
    check(kQsaRadixMaxBlocksReg >= 131072 / 4, "the shipped 131072 context (32768 blocks) fits the reach");
    {
        QsaSelection probe;
        check(sizeof(probe.block) == (size_t) 512 * sizeof(int32_t),
              "a QsaSelection holds exactly the 512-block budget");
    }

    // ---- the source this test protects -------------------------------------------------------------
    const std::string here = __FILE__;
    const size_t cut = here.find_last_of("/\\");
    std::string dir = cut == std::string::npos ? std::string(".") : here.substr(0, cut);
    for (int i = 0; i < 4; ++i) {   // host -> qwen4 -> engines -> tests -> dev
        const size_t up = dir.find_last_of("/\\");
        if (up != std::string::npos) dir = dir.substr(0, up);
    }
    const std::string dev = dir;
    const std::string hpp = read_source(dev + "/src/hyper/arch/qwen4/attention/qwen4_qsa_select_radix.hpp");
    const std::string cu = read_source(dev + "/src/hyper/arch/qwen4/attention/qwen4_qsa_select_radix.cu");
    const std::string qsa = read_source(dev + "/src/hyper/arch/qwen4/attention/qwen4_qsa.hpp");

    check(!hpp.empty(), "qwen4_qsa_select_radix.hpp was read");
    check(!cu.empty(), "qwen4_qsa_select_radix.cu was read");
    check(!qsa.empty(), "qwen4_qsa.hpp was read");

    check(has(hpp, "std::getenv(\"HYPER_QWEN4_QSA_SELECT_RADIX\")"), "source: the arm reads its env name");
    check(has(hpp, "static const bool on = qsa_radix_arm_from"), "source: the arm is read once");
    check(has(hpp, "kEnvQsaRadixDefault = false"), "source: the compiled default is OFF");
    check(has(cu, "if (!qsa_radix_enabled()) return false;"), "source: arm off refuses before any launch");
    check(has(cu, "qsa_radix_shape_ok"), "source: the shape/stride gate stands in the score launcher");
    check(has(hpp, "BEFORE RMSNorm and BEFORE RoPE"), "source: trap 6 is stated in the header");
    check(has(hpp, "top 512 COMPLETE blocks plus the trailing incomplete block"),
          "source: trap 8 is stated in the header");
    check(has(qsa, "score[i,b] = (1/sqrt(128))"), "source: trap 7's scale is the engine rule being kept");
    check(has(qsa, "mean_{t=4b..4b+3}"), "source: trap 6's pooling is the engine rule being kept");

    // The device kernel's tie rule and block weighting, as text: a >thr block is kept, a ==thr
    // block only while budget remains, scanned in chunk order (lowest index first). And the two
    // the radix forms this port must NOT grow: a boosted tail score, and cell ids at a block stride.
    check(has(cu, "key[j] > thr"), "source: the radix keeps every block over the threshold");
    check(has(cu, "key[j] == thr && eq_left > 0"), "source: tied blocks fill the budget lowest-first");
    check(!has(cu, "1e9"), "source: no boosted tail score crept into the kernel");
    check(!has(cu, "b * R + c"), "source: no cell-weighted emit (whole blocks only)");
    check(has(cu, "qsa_radix_order_key"), "source: the card walks the same order key as the oracle");
    check(has(cu, "radix_choose_topk_digit"), "source: the radix digit choice is the ported form");
    check(has(cu, "qsa_radix_score_kernel"), "source: the radix warp score kernel exists");
    check(has(cu, "-INFINITY"), "source: unscored blocks are written -inf, never picked");

    std::printf("qsa_select_radix_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
