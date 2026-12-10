// tests/engines/qwen4/host/mixed_tail_test.cpp - the tail rule is one law for both of Qwen4's expert lanes.
//
// moe() applies --tail-skip, --tail-skip auto and --skip-weight to the entries whose expert is outside VRAM: a
// resident pick is computed on the card and is never dropped, and an expert is left out only when every token of
// the call that routed it ranks it in the tail (or weighs it under the bar).  The kept picks keep the router's
// weights; nothing is renormalised, so the row is short by the dropped weight.
//
// HYPER_QWEN4_MIXED_ROUTE routes the same call on the card and hands the host only the misses, so the tail rule
// has to land on that list.  qwen4::mixed_tail_plan() (runtime/engine/experts/card_route.hpp) is the one place
// this lane reads those options and it asks runtime/tail_policy.hpp for the decision itself.  This file holds it to
// the host path on a synthetic routing, and fails when the lane stops calling it or the refusal comes back.
//
// Host only: no card, no driver, no model.
#include "runtime/engine/experts/card_route.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

using namespace hyper;

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string s = ss.str();
    out.clear();
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') continue;
        out.push_back(s[i]);
    }
    return true;
}

bool has(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

constexpr int kNExpert = 256;
constexpr int kUsed = 8;
constexpr int kRows = 2;
constexpr int kPick = kRows * kUsed;

// The layer's slot table as qwen4::slot reads it: experts 0..3 are in VRAM, the rest are misses.  Only 0, 1 and 3
// appear in this routing, so the fixture matches the routing the comment below describes.
struct FakeSlots {
    const uint8_t* p[kNExpert] = {};
    explicit FakeSlots(int resident) {
        for (int e = 0; e < resident; ++e) p[e] = (const uint8_t*) (uintptr_t) (0x1000u + (unsigned) e * 0x100u);
    }
    const uint8_t* const* data() const { return p; }
};

// Two tokens, 8 picks each.  0, 1 and 3 are resident; 3 sits in the tail of both tokens.  240 is in token 0's
// tail and token 1's first choice; 200 and 5 are misses the router places above the skip.
const int32_t kIds[kPick] = {0, 200, 201, 240, 1, 210, 220, 3, 240, 5, 6, 7, 3, 8, 9, 10};
const float kWts[kPick] = {0.31f, 0.27f, 0.12f, 0.10f, 0.08f, 0.05f, 0.04f, 0.03f,
                           0.40f, 0.20f, 0.10f, 0.09f, 0.08f, 0.05f, 0.04f, 0.04f};

float share_of(const float* wts, int pick, int used) {
    const int row = pick / used;
    float all = 0.f;
    for (int k = 0; k < used; ++k) all += wts[(size_t) row * used + k];
    return all > 0.f ? wts[pick] / all : 1.f;
}

// moe()'s own path, as a pure rule: the host entries are the picks with no slot, tail_drops_all() decides over
// them, and a dropped entry is not computed while every kept entry keeps the router's weight.
struct Plan {
    bool drop[kPick] = {};
    float eff[kPick] = {};   // the weight the row finally carries: the router's, or an exact zero
};

Plan host_plan(const int32_t* ids, const float* wts, const uint8_t* const* slot, int rr, int used,
               const qwen4::MixedTailRule& r) {
    Plan out;
    for (int i = 0; i < rr; ++i) out.eff[i] = wts[i];
    int host[kPick];
    int n_host = 0;
    for (int i = 0; i < rr; ++i)
        if (ids[i] >= 0 && slot[ids[i]] == nullptr) host[n_host++] = i;
    for (int i = 0; i < n_host; ++i) {
        const int32_t e = ids[host[i]];
        bool low = true;
        if (r.skip_weight > 0.f) {
            for (int j = 0; j < n_host && low; ++j) {
                if (ids[host[j]] != e) continue;
                low = share_of(wts, host[j], used) < r.skip_weight;
            }
        } else {
            hyper::core::TailDrop probe;
            probe.auto_mode = r.tail_skip_auto;
            probe.rows = r.rows;
            probe.requested = r.tail_skip;
            low = hyper::core::tail_drops_all(probe, n_host, [&](int j, int& place, float& share) {
                if (ids[host[j]] != e) return false;   // another expert's entry for another token
                place = host[j] % used;
                share = share_of(wts, host[j], used);
                return true;
            });
        }
        if (low) {
            out.drop[host[i]] = true;
            out.eff[host[i]] = 0.f;
        }
    }
    return out;
}

// The mixed lane's own path: the card zeroes every miss by its residency scale, the host receives the misses and
// leaves the plan's dropped picks out of its list.  A resident pick is never in that list.
Plan lane_plan(const int32_t* ids, const float* wts, const uint8_t* const* slot, int rr, int used,
               const qwen4::MixedTailRule& r, int& n_dropped) {
    Plan out;
    uint8_t mask[kPick] = {};
    n_dropped = qwen4::mixed_tail_plan(ids, wts, slot, rr, used, r, mask);
    for (int i = 0; i < rr; ++i) out.drop[i] = mask[i] != 0;
    // the card's sum: a resident pick carries its weight, a miss carries an exact zero
    for (int i = 0; i < rr; ++i) out.eff[i] = slot[ids[i]] != nullptr ? wts[i] : 0.f;
    qwen4::MixedMiss miss[kPick];
    const int n_miss = qwen4::mixed_pick_misses(ids, wts, slot, rr, used, miss, rr);
    for (int i = 0; i < n_miss; ++i) {
        const int pick = miss[i].row * used + miss[i].place;
        if (!out.drop[pick]) out.eff[pick] = miss[i].w;   // the CPU adds it, as moe() would have
    }
    return out;
}

bool same_plan(const Plan& a, const Plan& b, int rr, bool skip_dropped_weights) {
    for (int i = 0; i < rr; ++i) {
        if (a.drop[i] != b.drop[i]) return false;
        if (skip_dropped_weights && !a.drop[i] && a.eff[i] != b.eff[i]) return false;
    }
    return true;
}

qwen4::MixedTailRule rule(int tail_skip, bool auto_mode, float skip_weight, int rows) {
    qwen4::MixedTailRule r;
    r.tail_skip = tail_skip;
    r.tail_skip_auto = auto_mode;
    r.skip_weight = skip_weight;
    r.rows = rows;
    return r;
}

}  // namespace

int main() {
    std::printf("mixed_tail_test\n");
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path eng = dev / "src/hyper/arch/qwen4";
    FakeSlots slots(4);

    // 1. tail_skip = 2: the host path's dropped set, and the weights the rest keep.
    {
        const qwen4::MixedTailRule r = rule(2, false, 0.f, kRows);
        const Plan h = host_plan(kIds, kWts, slots.data(), kPick, kUsed, r);
        int dropped = 0;
        for (int i = 0; i < kPick; ++i) dropped += h.drop[i] ? 1 : 0;
        check(dropped == 8, "host: tail-skip 2 leaves out the eight misses the router placed at 2 or later");
        const int want[8] = {2, 5, 6, 10, 11, 13, 14, 15};   // 201, 210, 220, 6, 7, 8, 9, 10
        bool set_ok = true;
        int at = 0;
        for (int i = 0; i < kPick; ++i)
            if (h.drop[i]) {
                if (at >= 8 || i != want[at]) set_ok = false;
                ++at;
            }
        check(set_ok, "host: the dropped set is exactly those picks");
        check(!h.drop[1] && h.eff[1] == kWts[1], "host: a miss the router places above the skip still runs");
        check(!h.drop[3] && h.eff[3] == kWts[3],
              "host: a miss in one token's tail runs when another token places it first");
        check(!h.drop[7] && h.eff[7] == kWts[7] && !h.drop[4] && !h.drop[12],
              "host: a resident pick in the tail still runs - the skip only spares a host read");
        check(h.eff[2] == 0.f && h.eff[10] == 0.f, "host: a dropped pick contributes nothing");
        float t0 = 0.f, t1 = 0.f;
        for (int k = 0; k < kUsed; ++k) t0 += h.eff[k];
        for (int k = kUsed; k < kPick; ++k) t1 += h.eff[k];
        check(std::abs(t0 - 0.79f) < 1e-6f && std::abs(t1 - 0.68f) < 1e-6f,
              "host: kept weights are the router's own - the row is short by the dropped weight, not renormalised");

        // 2. The mixed lane's plan: the same flags, the same list, the same final weights.
        int n_dropped = 0;
        const Plan l = lane_plan(kIds, kWts, slots.data(), kPick, kUsed, r, n_dropped);
        check(n_dropped == 8, "lane: mixed_tail_plan() leaves out the same eight picks");
        check(same_plan(h, l, kPick, true), "lane: the dropped set and the final weights agree with the host, exactly");
        qwen4::MixedMiss miss[kPick];
        const int n_miss = qwen4::mixed_pick_misses(kIds, kWts, slots.data(), kPick, kUsed, miss, kPick);
        int kept = 0;
        for (int i = 0; i < n_miss; ++i)
            if (!h.drop[miss[i].row * kUsed + miss[i].place]) {
                const int32_t want_id = kept == 0 ? 200 : kept == 1 ? 240 : kept == 2 ? 240 : 5;
                check(miss[i].id == want_id, "lane: the CPU's list holds the misses the tail keeps");
                ++kept;
            }
        check(kept == 4 && n_miss == 12, "lane: twelve misses, eight dropped, four left for the CPU");
        check(miss[0].id == 200 && miss[0].place == 1 && miss[1].id == 201 && miss[1].place == 2 &&
                  miss[2].id == 240 && miss[2].place == 3,
              "lane: a miss carries the router's place, so the plan can name it");
    }

    // 3. Identity: with no rule set the lane's plan is the unskipped one, pick for pick.
    {
        const qwen4::MixedTailRule r = rule(0, false, 0.f, kRows);
        check(!qwen4::mixed_tail_armed(r), "tail-skip 0 arms nothing");
        int n_dropped = -1;
        const Plan l = lane_plan(kIds, kWts, slots.data(), kPick, kUsed, r, n_dropped);
        check(n_dropped == 0, "tail-skip 0 drops nothing");
        const Plan h = host_plan(kIds, kWts, slots.data(), kPick, kUsed, rule(0, false, 0.f, kRows));
        check(same_plan(h, l, kPick, true), "tail-skip 0: the host path and the lane agree pick for pick");
        bool all_run = true;
        for (int i = 0; i < kPick; ++i)
            if (l.eff[i] != kWts[i]) all_run = false;
        check(all_run, "tail-skip 0: every pick carries the weight the router gave it");
        const Plan none = host_plan(kIds, kWts, slots.data(), kPick, kUsed, qwen4::MixedTailRule{});
        bool same_as_none = true;
        for (int i = 0; i < kPick; ++i) same_as_none = same_as_none && none.eff[i] == kWts[i] && !none.drop[i];
        check(same_as_none, "the empty rule is the identity plan on the host too");
    }

    // 4. One law for every arm: auto's place and share, --skip-weight's share, and an explicit cap under auto.
    {
        const qwen4::MixedTailRule arms[5] = {rule(2, false, 0.f, kRows), rule(4, false, 0.f, kRows),
                                              rule(0, true, 0.f, kRows), rule(3, true, 0.f, kRows),
                                              rule(0, false, 0.06f, kRows)};
        for (int a = 0; a < 5; ++a) {
            int n_dropped = 0;
            const Plan l = lane_plan(kIds, kWts, slots.data(), kPick, kUsed, arms[a], n_dropped);
            const Plan h = host_plan(kIds, kWts, slots.data(), kPick, kUsed, arms[a]);
            check(same_plan(h, l, kPick, true), "arm " + std::to_string(a) + ": the lane's plan is the host's");
        }
        // A prompt read never drops under auto, whatever the places.
        const qwen4::MixedTailRule read = rule(0, true, 0.f, 32);
        int n_dropped = 0;
        const Plan l = lane_plan(kIds, kWts, slots.data(), kPick, kUsed, read, n_dropped);
        check(n_dropped == 0, "auto on a prompt read drops nothing: the read is exact");
        // An expert outside VRAM under the weight bar for no token runs; under it for one token it is dropped.
        const qwen4::MixedTailRule by_w = rule(0, false, 0.06f, kRows);
        const float light[kPick] = {0.31f, 0.27f, 0.02f, 0.02f, 0.08f, 0.02f, 0.02f, 0.03f,
                                    0.40f, 0.20f, 0.02f, 0.02f, 0.08f, 0.02f, 0.02f, 0.02f};
        const Plan hm = host_plan(kIds, light, slots.data(), kPick, kUsed, by_w);
        int lm = 0;
        const Plan ll = lane_plan(kIds, light, slots.data(), kPick, kUsed, by_w, lm);
        check(same_plan(hm, ll, kPick, true) && lm > 0, "--skip-weight: the lane drops the same under-weight misses");
    }

    // 5. Source half: the lane still calls the one rule, and the refusal stays gone.  Reverting it fails here.
    {
        std::string moe, header;
        check(read_file(eng / "runtime/engine/experts/moe.cpp", moe), "moe.cpp is readable");
        check(read_file(eng / "runtime/engine/experts/card_route.hpp", header), "card_route.hpp is readable");
        if (moe.empty() || header.empty()) {
            std::printf("mixed_tail_test: %d checks, %d FAIL\n", g_checks, g_fail);
            return 1;
        }
        check(has(moe, "qwen4::mixed_tail_plan(g_mixed.h_ids, g_mixed.h_w, L.slot.data(), rr, n_used_,"),
              "moe_card() applies mixed_tail_plan() to the picks the card routed");
        check(has(moe, "tail.tail_skip = opt_.tail_skip;") && has(moe, "tail.skip_weight = opt_.skip_weight;"),
              "the lane reads the same three options moe() reads");
        check(has(moe, "stats_.tail_experts += n_drop;"), "a dropped pick is counted as moe() counts it");
        check(has(moe, "if (!drop[(size_t) miss[i].row * n_used_ + (size_t) miss[i].place]) miss[kept++] = miss[i];"),
              "a dropped pick leaves the CPU's list, so it is not computed twice");
        const size_t oks = moe.find("bool mixed_options_ok(");
        check(oks != std::string::npos, "mixed_options_ok() is found");
        const std::string ok = oks == std::string::npos ? std::string() : moe.substr(oks, 400);
        check(!has(ok, "tail_skip") && !has(ok, "skip_weight"),
              "mixed_options_ok() no longer refuses the tail options");
        check(has(ok, "block || recording || split || split_stage") && has(ok, "o.dump") && has(ok, "o.cache_bias"),
              "the options whose answer differs still keep today's moe() path");
        check(has(header, "hyper::core::tail_drops(d)"),
              "the lane asks runtime/tail_policy.hpp for the decision: one threshold, not two");
    }

    // 4. Auto mode, place 1: the second choice drops only under its own small share, so a light one
    // goes and a weighty one stays.  Reverting the place-1 bar to the place-2 one fails both.
    {
        const int32_t ids[kPick] = {8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15};
        const float light[kPick] = {0.55f, 0.02f, 0.10f, 0.10f, 0.09f, 0.08f, 0.04f, 0.02f,
                                    0.55f, 0.02f, 0.10f, 0.10f, 0.09f, 0.08f, 0.04f, 0.02f};
        const float heavy[kPick] = {0.52f, 0.05f, 0.10f, 0.10f, 0.09f, 0.08f, 0.04f, 0.02f,
                                    0.52f, 0.05f, 0.10f, 0.10f, 0.09f, 0.08f, 0.04f, 0.02f};
        const qwen4::MixedTailRule r = rule(0, true, 0.f, 2);
        const Plan a = host_plan(ids, light, slots.data(), kPick, kUsed, r);
        check(a.drop[1], "auto: a place-1 miss the router barely weighs is left out");
        check(!a.drop[0], "auto: the first choice always runs");
        const Plan b = host_plan(ids, heavy, slots.data(), kPick, kUsed, r);
        check(!b.drop[1], "auto: a place-1 miss at 5%% of the weight is fetched");
        // A prompt read is exact whatever the share: the same routing at 9 rows drops nothing.
        const qwen4::MixedTailRule rd = rule(0, true, 0.f, 9);
        const Plan c = host_plan(ids, light, slots.data(), kPick, kUsed, rd);
        int dropped = 0;
        for (int i = 0; i < kPick; ++i) dropped += c.drop[i] ? 1 : 0;
        check(dropped == 0, "auto: a prompt read drops nothing at any place or share");
    }

    if (g_fail) {
        std::printf("mixed_tail_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("mixed_tail_test: %d checks, all passed\n", g_checks);
    return 0;
}
