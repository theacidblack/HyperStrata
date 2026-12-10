// tests/core/draft_prefetch_test.cpp - the draft-fed expert prediction path, as pure policy logic.
//
// A verify window's guessed tokens are future token-window inputs.  The engine feeds each guess through the
// confirmed-only context predictor before the window runs (decode.cpp, Engine::window), so the experts that
// suffix routed the last time it was accepted are named early enough for the existing prefetch pool.  This
// file pins the five laws that path must keep, and each check fails if the law is reverted:
//
//   1. a future row's prediction is keyed on the window that ENDS at that draft token, not on row 0's;
//   2. predicting against a draft row stores no table row (only keep() learns), so a rejected draft that is
//      predicted again after its channel has faded still proposes nothing until a confirmed row is learned;
//   3. a rejected draft's predictions fade out of the probation channel on fade_prediction(), while the
//      confirmed window it read from survives;
//   4. the path is off unless the context predictor is enabled (the arm's other half, HYPER_EXPERT_PREFETCH,
//      is the engine-side gate that lets a predicted copy use the pool's copy stream);
//   5. the prediction set is bounded: kPolicyLayerMax ids per layer per window, and the probation byte budget
//      refuses a predicted copy that would overrun it.
#include "experts/policy/predictors.hpp"

#include "../lib/check.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

int main() {
    using namespace hyper::core;
    using hyper::test::check;
    using hyper::test::check_eq;
    using hyper::test::check_has;

    // The ring holds seven accepted ids; a call of three tokens has row 0 as the token about to be written
    // and rows 1 and 2 as drafts.  With eight accepted ids the ring after context_accept() is full, so the
    // window ending at row 1 is {3,4,5,6,7,8,t0,t1} and the one ending at row 2 adds t2.  Those are the
    // exact future windows the engine keys on when it feeds w[1] and w[2] of a verify window.
    const std::int32_t accepted[kPolicyContextIds] = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::int32_t tok[3] = {101, 102, 103};   // t0 picked, t1/t2 the block's drafts
    const std::uint32_t win_row1[kPolicyContextIds] = {3, 4, 5, 6, 7, 8, 101, 102};
    const std::uint32_t win_row2[kPolicyContextIds] = {4, 5, 6, 7, 8, 101, 102, 103};
    const int ids_layer0[] = {0, 1};
    const int ids_layer1[] = {0, 1};

    // ---- 1. a draft row's prediction uses the window that ends at that draft token ---------------------------
    {
        ExpertPolicy p;
        p.resize(4, 2);   // two layers of two experts
        p.enable_predictors(false, true, false);
        p.context_accept(accepted, kPolicyContextIds);   // the ring the engine holds from the call before
        p.context_learn_window(win_row1, 0, ids_layer0, 2);   // the suffix was accepted once, for layer 0
        p.context_learn_window(win_row2, 1, ids_layer1, 2);   // and the next suffix for layer 1
        p.context_begin(tok, 3);
        p.context_predict_row(1);
        p.context_predict_row(2);
        check(p.predicted(0) > 0.f && p.predicted(1) > 0.f,
              "row 1's draft token is the last id of the window that proposes layer 0's experts");
        check(p.predicted(2) > 0.f && p.predicted(3) > 0.f,
              "row 2's draft token is the last id of its own window for layer 1");
        check_eq((long long) p.guess_notes(), 4,
                 "each proposed expert is one guess note, and no row notes an expert it did not propose");

        // The same policy asked for row 0 must not serve row 1's entry: the last id differs (t0 vs t1).
        ExpertPolicy q;
        q.resize(4, 2);
        q.enable_predictors(false, true, false);
        q.context_accept(accepted, kPolicyContextIds);
        q.context_learn_window(win_row1, 0, ids_layer0, 2);
        q.context_begin(tok, 3);
        q.context_predict_row(0);
        check(q.predicted(0) == 0.f && q.predicted(1) == 0.f,
              "row 0's window does not match the entry keyed on the draft token");
    }

    // ---- 2. predicting a draft row stores no table row -----------------------------------------------------
    {
        ExpertPolicy p;
        p.resize(4, 2);
        p.enable_predictors(false, true, false);
        p.context_accept(accepted, kPolicyContextIds);
        p.context_begin(tok, 3);
        p.context_predict_row(1);
        check(p.predicted(0) == 0.f,
              "a window never learned proposes nothing, so predicting alone cannot invent a table row");
        p.fade_prediction((std::int64_t) (kPolicyGuessHalf * 8.f));
        p.context_predict_row(1);
        check(p.predicted(0) == 0.f,
              "a second prediction of an unlearned draft window still proposes nothing");
        p.context_learn_window(win_row1, 0, ids_layer0, 2);   // the confirmed row
        p.context_predict_row(1);
        check(p.predicted(0) > 0.f,
              "only context_learn_window teaches the row, and then the same draft window proposes again");
    }

    // ---- 3. a rejected draft's predictions fade; the confirmed window survives ------------------------------
    {
        ExpertPolicy p;
        p.resize(4, 2);
        p.enable_predictors(false, true, false);
        p.context_accept(accepted, kPolicyContextIds);
        p.context_learn_window(win_row1, 0, ids_layer0, 2);
        p.context_begin(tok, 3);
        p.context_predict_row(1);
        check(p.predicted(0) > 0.f, "the draft prediction is present before the reject");
        p.fade_prediction((std::int64_t) (kPolicyGuessHalf * 8.f));
        check(p.predicted(0) == 0.f && p.predicted(1) == 0.f,
              "a rejected draft's guesses fade out of the probation channel");
        p.context_predict_row(1);
        check(p.predicted(0) > 0.f,
              "the confirmed window the draft read from is not dropped by the reject");

        // A confirmed prediction is consumed by observe() and counted as a guess hit, never twice.
        const std::int64_t before = p.guess_hits();
        p.note_prediction(0, kPolicyGuessShare);
        p.observe(0);
        check_eq((long long) (p.guess_hits() - before), 1,
                 "the pass that routes a predicted expert confirms exactly one guess");
        check(p.predicted(0) == 0.f, "confirmation clears the guess channel for that expert");
    }

    // ---- 4. the predictor switch is the gate ----------------------------------------------------------------
    {
        ExpertPolicy off;
        off.resize(4, 2);
        off.enable_predictors(false, false, false);
        off.context_learn_window(win_row1, 0, ids_layer0, 2);
        off.context_begin(tok, 3);
        off.context_predict_row(1);
        check(off.predicted(0) == 0.f, "with the context predictor off a draft row proposes nothing");

        ExpertPolicy on;
        on.resize(4, 2);
        on.enable_predictors(false, true, false);
        on.context_accept(accepted, kPolicyContextIds);
        on.context_learn_window(win_row1, 0, ids_layer0, 2);
        on.context_begin(tok, 3);
        on.context_predict_row(1);
        check(on.predicted(0) > 0.f, "with it on the same row proposes its experts");
    }

    // ---- 5. one window's prediction set and the probation budget are bounded --------------------------------
    {
        // A learned row stores at most kPolicyLayerMax ids; a 16-id routing teaches only the first eight.
        ExpertPolicy p;
        p.resize(32, 16);   // two layers of sixteen
        p.enable_predictors(false, true, false);
        p.context_accept(accepted, kPolicyContextIds);
        int wide[16];
        for (int i = 0; i < 16; ++i) wide[i] = i;
        p.context_learn_window(win_row1, 0, wide, 16);
        p.context_begin(tok, 3);
        p.context_predict_row(1);
        int proposed = 0;
        for (std::size_t i = 0; i < 32; ++i)
            if (p.predicted(i) > 0.f) ++proposed;
        check_eq((long long) proposed, (long long) kPolicyLayerMax,
                 "one window proposes at most kPolicyLayerMax experts for its layer");

        // The probation byte budget is the other bound: a predicted copy over stage_room() is refused.
        p.set_stage_budget(1000.f);   // stage_room() is budget * stage_conf(), 500 at the 0.5 start
        check(p.stage_candidate(0, 400.f), "a predicted expert inside the probation budget may be staged");
        p.note_staged(0, 400.f);
        check(!p.stage_candidate(1, 400.f), "a second copy that would overrun the byte budget is refused");
        check(p.stage_candidate(1, 100.f), "one that fits the room left is still allowed");
    }

    // ---- 6. the one engine caller, pinned: without it the policy path above is dead code ---------------------
    {
        std::filesystem::path dir = std::filesystem::path(__FILE__).parent_path();
        bool found = false;
        for (int up = 0; up < 8 && !dir.empty(); ++up, dir = dir.parent_path()) {
            std::ifstream in(dir / "src" / "hyper" / "arch" / "qwen4" / "runtime" / "engine" / "decode.cpp",
                             std::ios::binary);
            if (!in) continue;
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            check_has(text, "context_predict_row",
                      "decode.cpp feeds a verify window's drafts through the context predictor");
            check_has(text, "prefetch_on_ && cache_gen_ >= 2 && pred_context_",
                      "the draft feed is gated by the prefetch arm and the v2 context predictor");
            found = true;
            break;
        }
        check(found, "decode.cpp was found beside the test source");
    }

    return hyper::test::report("draft_prefetch_test");
}
