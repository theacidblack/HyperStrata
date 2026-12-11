// tests/engines/qwen35/host/qwen35_router_cache_test.cpp - the router-cache + heat-law port's pins, one per
// mechanism in the expert-flow blueprint (docs/expert-flow-blueprint-2026-12-11.md):
//   heat counting at exactly two choke points (decode moe(), prompt moe_rows() fold), spec-aware;
//   the coldest rule (fewest session picks, oldest last-fire) replacing follow()'s victim order under the arm;
//   fresh-zero at load, fold-back into the profile at unload, live counter never seeded;
//   the pick-time ask (router_cache_ask) before the classify loop, deduped by coming_;
//   the RAM/NVMe lane split with per-lane counters, single follower as the =0 control;
//   the CPU-share cap (0.10 router-on / 0.95 legacy, refusals to the same default).
// Every check is a source-shape assertion that fails when its mechanism is reverted.  Host only: no card,
// no model.  The GPU behaviour itself is gated by the owner's coherence + same-binary A/B (PENDING).

#include "../../../lib/check.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

size_t count_of(const std::string& hay, const std::string& needle) {
    size_t n = 0, at = 0;
    while ((at = hay.find(needle, at)) != std::string::npos) {
        ++n;
        at += needle.size();
    }
    return n;
}

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

}  // namespace

int main() {
    const std::filesystem::path here = __FILE__;
    std::filesystem::path dev = here.parent_path();
    while (!dev.empty() && !std::filesystem::exists(dev / "src" / "hyper" / "arch" / "qwen35")) dev = dev.parent_path();
    const std::filesystem::path root = dev / "src" / "hyper" / "arch" / "qwen35";
    const std::string engine = read_source(root / "runtime/engine.cpp");
    const std::string follow = read_source(root / "runtime/engine_follow.cpp");
    const std::string header = read_source(root / "runtime/engine.hpp");
    const std::string heat = read_source(root / "experts/session_heat.hpp");
    const std::string cli = read_source(root / "runtime/main.cpp");
    check(!engine.empty() && !follow.empty() && !header.empty() && !heat.empty(), "sources readable");

    // --- heat counting: exactly two note_pick sites, both arm-gated, both spec-aware -------------------
    check(count_of(engine, "heat_.note_pick") == 2, "two heat counting sites (decode + prompt)");
    check(count_of(engine, "if (qwen35_heat_evict_arm()) heat_.note_pick") == 2,
          "both heat sites gated by the exact-1 arm");
    check(has(engine, "if (!block_pass_) {") && has(engine, "++use_[(size_t) il * n_expert_ + e];"),
          "decode site sits inside moe()'s use_ choke point");
    check(has(heat, "class SessionHeat") && has(heat, "bool colder(") && has(heat, "kNeverFired"),
          "the coldest ranking primitive exists (count, then last-fire)");

    // --- lifecycle: fresh zero at load, never seeded, folded back at unload -----------------------------
    check(has(engine, "heat_.reset(layers_.size() * n_expert_);"), "heat zeroed at load");
    check(has(engine, "if (qwen35_heat_evict_arm())\n        for (size_t i = 0; i < e->heat_.size()"),
          "session heat folded into the profile hot term at save");
    check(has(engine, "for (size_t i = 0; i < heat_.size(); ++i) mix((uint64_t) heat_.use(i));"),
          "fold-back is in the unchanged-session checksum (identity of the skip is kept)");

    // --- coldest rule in follow(): out list ordered by heat, admission by the ranking --------------------
    check(has(follow, "const bool heat_law = qwen35_heat_evict_arm() && !heat_.empty();"),
          "follow() takes the heat-law branch under the arm");
    check(has(follow, "heat_.colder((size_t) a.il * ne + (size_t) a.e, (size_t) b.il * ne + (size_t) b.e)"),
          "out list ordered coldest-first by the heat law");
    check(has(follow, "} else if (heat_law) {"), "classic margin admission kept as the arm-off branch");
    check(has(follow, "if (heat_.colder((size_t) in.il * ne + (size_t) in.e, oi)) continue;"),
          "admission: in wins only when not colder than the coldest resident");

    // --- pick-time ask: pre-pass in moe(), dedupe, point-of-use wait widened ------------------------------
    check(has(engine, "if (router_cache_on() && !block_pass_ && n >= 1 && n <= 16"),
          "moe() pre-pass gated (arm, not block pass, decode-shaped rows)");
    check(has(engine, "if (router_cache_ask(il, (int) e))"), "pre-pass asks each distinct non-resident pick");
    check(has(follow, "bool Engine::router_cache_ask(int il, int e)"), "the ask exists in the follow TU");
    check(count_of(follow, "s->at.store(Swap::kAsked);") >= 2,
          "asks use the one kAsked store discipline (follow + router)");
    check(has(engine, "if ((prefetch_on_ || router_cache_on()) && !block_pass_ && !L.slot[e])"),
          "point-of-use wait covers pick-time asks");

    // --- lanes: self-driving pipelines, dispatcher never waits, single follower as control ----------------
    check(has(follow, "void Engine::follow_loop_lanes()"), "lane dispatcher exists");
    check(has(follow, "const int lane = s->from >= 0 ? 0 : 1;"), "lane chosen by ask-time source residency");
    check(has(follow, "lane_queue_[lane].push_back(s);"), "dispatcher assigns to lane queues, never waits a read");
    check(has(follow, "lane_queue_[lane].pop_front();"), "lanes drain their own queues");
    check(has(header, "static constexpr int kLanePins = 4;"), "deep pipeline: 4 pinned buffers a lane");
    check(has(follow, "buf = (buf + 1) % kLanePins;"), "buffers round-robin so read(N+1) overlaps upload(N)");
    check(has(follow, "++stats_.router_ram_copies;") && has(follow, "++stats_.router_nvme_copies;"),
          "per-lane completion counters");
    check(has(header, "uint64_t router_ram_copies = 0, router_nvme_copies = 0;"),
          "lane counters are Stats fields (printed per request)");
    check(has(follow, "if (lanes_on_) { follow_loop_lanes(); return; }"),
          "=0 lanes keeps today's single follower byte for byte");
    check(has(engine, "lane_th_[0] = std::thread([this] { lane_loop(0); });") &&
              has(engine, "lane_th_[1] = std::thread([this] { lane_loop(1); });"),
          "two lane threads spawned in start_swaps");
    check(has(follow, "cudaStreamWaitEvent(cp, (cudaEvent_t) ev_swap_guard_, 0)"),
          "slot-overwrite guard waited before the lane H2D");
    check(has(cli, "\"(RAM lane %llu, NVMe lane %llu), \""), "lane copies printed in the CLI summary");

    // --- counting completeness: the card-routed path folds heat, every call --------------------------------
    check(has(follow, "if (heat) heat_.note_pick(il * (size_t) n_expert_ + (size_t) e, answer_written_);"),
          "fold_card_ids counts heat on the moe_card path");
    check(has(engine, "card_learn_now_ = qwen35_heat_evict_arm() || ((++card_seen_ % 128) == 0);"),
          "card copy-back runs every call under the heat arm (1-in-128 only for the policy sample)");
    check(count_of(engine, "heat_.note_pick") == 2, "exactly two direct counting sites (3rd is the fold)");

    // --- hit-rate gates under the heat law: rating-era floors bypassed --------------------------------------
    check(has(follow, "if (!heat_law && in.recent < kSwapMin) continue;"), "admission floor bypassed under heat");
    check(has(follow, "(!heat_law && in.rating <= 0.0)"), "rating>0 test bypassed under heat (cold start)");
    check(has(follow, "heat_law ? heat_.use(i) > 0 : (rerank ? r > 0.f : r >= kSwapMin)"),
          "in-list eligibility by session picks under heat");
    check(has(follow, "if (heat_law || !rerank || age_.empty() || age_[i] >= every)"),
          "slot-age gate bypassed under heat");

    // --- audit fixes: anti-churn tie rule, session-boundary zeroing, destructor lane sync --------------------
    check(has(follow, "heat_.use(ii) == heat_.use(oi) && heat_.last_fire(ii) <= heat_.last_fire(oi)"),
          "tie (equal count, older-or-equal fire) is not admission: no equal-swap ping-pong");
    check(has(engine, "if (qwen35_heat_evict_arm()) heat_.reset(heat_.size());"),
          "reset() zeroes heat: no ranking carries across a session boundary / restore");
    check(has(engine, "if (lane_st_[lane]) cudaStreamSynchronize(cs(lane_st_[lane]));\n    stage_join();"),
          "destructor syncs lane streams before VRAM frees under in-flight lane copies");

    // --- prewarm: bounded queue, dedupe beside coming_ ----------------------------------------------------
    check(has(follow, "if (prewarm_q_.size() >= 64) return;"), "prewarm queue is bounded, refuse-new");
    check(has(header, "std::vector<uint8_t> prewarm_state_;"), "prewarm dedupe state beside coming_");

    // --- CPU-share cap: parse defaults and the single clamp site ------------------------------------------
    check(has(header, "const float dflt = router_cache_on() ? 0.10f : 0.95f;"),
          "cap default 0.10 router-on / 0.95 legacy");
    check(has(header, "if (end == v || *end != '\\0' || !(f >= 0.f) || f > 1.f) return dflt;"),
          "junk/negative/>1/NaN refused to the default");
    check(count_of(engine, "cpu_share_cap()") == 2, "cap read at the pick and at the update ceiling only");
    check(has(engine, "(double) cpu_share_cap()"), "picked share clamped where it is read");

    // --- arms: default-on main system, exact 0 is the only off --------------------------------------------
    check(has(header, "std::getenv(\"HYPER_QWEN35_ROUTER_CACHE\")") &&
              has(header, "std::getenv(\"HYPER_QWEN35_ROUTER_LANES\")") &&
              has(header, "std::getenv(\"HYPER_QWEN35_CPU_PREWARM\")") &&
              has(header, "std::getenv(\"HYPER_QWEN35_CPU_SHARE_CAP\")"),
          "all four knobs read in engine.hpp");
    check(has(header, "return !(v != nullptr && v[0] == '0' && v[1] == '\\0');"),
          "router cache: exact 0 off, everything else on (main system)");
    check(has(heat, "return !(v != nullptr && v[0] == '0' && v[1] == '\\0');"),
          "heat law: exact 0 off, everything else on (main system)");
    check(has(header, "v[0] == '1' && v[1] == '\\0'"), "prewarm stays exact-1 opt-in");

    // --- unification: one ranking, heat branch first, full victim scan -------------------------------------
    check(has(follow, "if (heat_law) {\n                // The heat law admits by the ranking itself"),
          "heat-law admission precedes the policy branch (one ranking while on)");
    check(count_of(follow, "if (heat_.colder((size_t) in.il * ne + (size_t) in.e, oi)) continue;") == 1,
          "exactly one heat-law admission test in follow()");
    check(has(follow, "for (int vl = 0; vl < (int) layers_.size(); ++vl) {") &&
              !has(follow, "victim_il < 0; ++vl"),
          "router_cache_ask victim scan covers every same-size layer (no early exit)");

    return hyper::test::finish();
}
