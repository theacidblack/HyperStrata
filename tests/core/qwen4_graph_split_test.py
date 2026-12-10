"""tests/core/qwen4_graph_split_test.py - the two-graphs-split-at-the-router arm and its honest boundary.

Strata cuts a layer's capture at the router: `pre` ends with the doorbell rung, the host computes its CPU
experts on the published ids, `post` combines them with this layer's weights
(RAW/ref/strata-src/engine/src/core/session.cpp:333-336).  Capturing the two together is impossible there
because moe_combine needs the pool's answer and the pool needs the router.  This engine captures the whole
window pass as ONE graph, and only when every routed expert is resident, because a mixed layer's host work
lives inside moe_card().

This test pins the arm (HYPER_QWEN4_GRAPH_SPLIT, off by default), the boundary plan() now cuts at
(moe_sum() -> host seam -> moe_add()), the real four-part split in moe.cpp (plan -> pre -> seam -> post),
the fallback that makes every refusal and the arm off run today's moe_card() body byte for byte, the two
capture sites in graphs.cpp's run() and the same cut's capture sites in step() (S1, the batched/MTP-rows
path), and the arm's --defaults row and --help line.

Source-shape test, no card and no model.  It fails when the arm goes away, when plan() cuts outside its
gates, when a split function disappears or is reordered, when the eager fallback stops being called, when
the capture sites move out of graphs.cpp, or when the arm loses its help/defaults rows.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_graph_split")
    split = (SRC / "runtime/engine/graph_split.hpp").read_text(encoding="utf-8")
    graphs = (SRC / "runtime/engine/graphs.cpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- the arm: one compiled default off, one environment read, the off spellings, one cached bool.
    s.has(split, 'kGraphSplitDefault = false;', "the compiled default is off")
    s.has(split, "std::getenv(\"HYPER_QWEN4_GRAPH_SPLIT\")", "the arm reads its own variable")
    s.has(split, "static const bool on = parse_armed(", "the arm is parsed once and cached")
    s.has(split, 'std::strcmp(value, "0") == 0', "=0 disarms the arm")
    s.has(split, 'std::strcmp(value, "off") == 0', "off disarms the arm")
    s.has(split, 'std::strcmp(value, "no") == 0', "no disarms the arm")
    s.has(split, "if (value == nullptr) return kGraphSplitDefault;", "unset is the compiled default, not a second rule")
    s.has(split, "namespace hyper::qwen4::graph_split", "the helper stays this engine's own")
    s.lacks(split, "#include <cuda", "the boundary decision is CUDA-free, so a host test can read it")

    # --- the plan: kTwo only inside its gates, kSingle everywhere else, and the seam named by enqueue.
    s.has(split, "RAW/ref/strata-src/engine/src/core/session.cpp:333-336", "the upstream two-graph split is named")
    s.has(split, "enum class Cut { kSingle, kTwo };", "the decision names both cuts")
    s.has(split, 'p.pre_end = "moe_sum() (moe.cpp)', "the pre graph's last enqueue is moe_sum()")
    s.has(split, 'p.post_start = "moe_add() (moe.cpp)', "the post graph's first enqueue is moe_add()")
    s.has(split, "if (!armed()) return p;", "the arm off is kSingle, byte for byte")
    s.has(split, "if (f.rows < 2) {", "a one-row call is no window and keeps kSingle")
    s.has(split, "if (f.host_layers > 0) {", "a host-routed layer keeps kSingle")
    s.has(split, "if (f.block || f.split || f.split_stage || f.dump || f.cache_bias) {",
          "the options the mixed lane refuses also refuse the cut")
    s.has(split, "if (f.moe_layers == 0) {", "a pass with no MoE layer keeps kSingle")
    s.has(split, "if (f.mixed_layers == 0) {", "an all-resident pass keeps kSingle (no seam, no win)")
    s.has(split, "p.cut = Cut::kTwo;", "the one accepted shape returns the real two-graph cut")
    check_body = split[split.index("inline Plan plan(const PassFacts& f) {"):]
    s.check(check_body.index("if (!armed())") < check_body.index("if (f.rows < 2)") <
            check_body.index("if (f.host_layers > 0)") <
            check_body.index("if (f.block || f.split") <
            check_body.index("if (f.moe_layers == 0)") <
            check_body.index("if (f.mixed_layers == 0)") <
            check_body.index("p.cut = Cut::kTwo;"),
            "plan's refusals are ordered before the one accepted shape")

    # --- the real split: four named parts on the engine, and the wrapper sequences plan -> pre -> seam -> post.
    s.has(engine_hpp, "enum class CardCut { kNone, kWhole, kMixed };", "the engine names the card lane's three cuts")
    s.has(engine_hpp, "bool moe_card_eager(Layer& L, int il, int n);", "today's body is retained as the fallback")
    s.has(engine_hpp, "CardCut moe_card_plan(Layer& L, int il, int n);", "the host half is declared")
    s.has(engine_hpp, "void moe_card_pre(Layer& L, int il, int n, CardCut cut);", "the pre body is declared")
    s.has(engine_hpp, "int moe_card_seam(Layer& L, int il, int n);", "the seam is declared and returns the misses")
    s.has(engine_hpp, "void moe_card_post(int n);", "the post body is declared")
    s.has(engine_hpp, "std::vector<void*> card_pre;", "the pre graph slots live on the layer")
    s.has(engine_hpp, "std::vector<void*> card_post;", "the post graph slots live on the layer")
    s.has(engine_hpp, "bool card_split_poisoned_ = false;", "a moved pointer poisons the cut for the process")

    s.has(moe, '#include "runtime/engine/graph_split.hpp"', "moe.cpp reads the boundary decision")
    s.has(moe, "Engine::CardCut Engine::moe_card_plan(", "the host half is defined")
    s.has(moe, "void Engine::moe_card_pre(", "the pre body is defined")
    s.has(moe, "int Engine::moe_card_seam(", "the seam is defined")
    s.has(moe, "void Engine::moe_card_post(int n) { moe_add(n); }", "the post body is moe_add() alone")
    s.has(moe, "bool Engine::moe_card_eager(Layer& L, int il, int n) {", "today's body is retained, unchanged")
    s.has(moe, "if (L.card == 0) return false;", "the fallback keeps its own first refusal")
    s.has(moe, "if (!qwen4::graph_split::armed() || card_split_poisoned_) return moe_card_eager(L, il, n);",
          "arm off and a poisoned lane call the fallback")
    s.has(moe, "if (cut == CardCut::kNone) return moe_card_eager(L, il, n);",
          "a refused plan calls the fallback")
    s.has(moe, "if (L.card == 0) return moe_card_eager(L, il, n);",
          "a route_card() refusal calls the fallback")
    wrapper_at = moe.index("bool Engine::moe_card(Layer& L, int il, int n) {")
    wrapper = moe[wrapper_at:moe.index("bool Engine::moe_card_eager(", wrapper_at)]
    s.check(wrapper.index("moe_card_plan(L, il, n)") < wrapper.index("moe_card_pre(L, il, n, cut)") <
            wrapper.index("moe_card_seam(L, il, n)") < wrapper.index("moe_card_post(n)"),
            "moe_card() runs plan, then pre, then the seam, then post")
    s.check("if (n_miss > 0) moe_card_post(n);" in wrapper,
            "post launches only when the seam found a miss")
    s.check("if (cut == CardCut::kMixed)" in wrapper, "only the mixed lane takes the seam and post")
    s.check(wrapper.index("moe_card_pre(L, il, n, cut)") <
            wrapper.index("if (L.card == 0) return moe_card_eager(L, il, n);"),
            "moe_card() tests L.card == 0 after the pre body, the refusal the capture sites mirror")

    # --- the pre body ends at moe_sum(); the seam holds the poll, compaction and CPU experts; the order holds.
    pre_at = moe.index("void Engine::moe_card_pre(")
    pre = moe[pre_at:moe.index("// The host seam between the two launches", pre_at)]
    s.has(pre, "copy2(d_ids_, g_mixed.h_ids, rr, d_wts_, g_mixed.h_w, rr, st_);",
          "pre still copies the picks to the host")
    s.has(pre, "copy2(xn_, h_x_, n * n_embd_, nullptr, nullptr, 0, st_);", "pre still copies the input rows")
    s.has(pre, "cudaEventRecord(g_mixed.landed, cs(st_))", "the landed event is recorded inside the pre body")
    s.has(pre, "moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);", "pre ends at moe_sum()")
    s.check(pre.index("cudaEventRecord(g_mixed.landed") < pre.index("moe_sum(d_, d_wts_"),
            "the event fires after the small copy, before the sum")
    s.lacks(pre, "cudaEventQuery(g_mixed.landed)", "the host poll is never inside the captured pre body")
    s.lacks(pre, "cpu_experts(", "the CPU experts are never inside the captured pre body")

    seam_at = moe.index("int Engine::moe_card_seam(")
    seam = moe[seam_at:moe.index("// The captured post half", seam_at)]
    s.has(seam, "cudaEventQuery(g_mixed.landed)", "the seam polls the landed event")
    s.has(seam, "mixed_pick_misses(g_mixed.h_ids, g_mixed.h_w", "the seam compacts the misses")
    s.has(seam, "mixed_tail_plan(", "the seam applies the host tail rule")
    s.has(seam, "cpu_experts(*workers_, host, n_host, n,", "the seam runs the CPU experts")
    s.has(seam, "std::fill(h_cpu_, h_cpu_ + (size_t) n * n_embd_, 0.f);",
          "the CPU sum is cleared before the experts run")
    s.check(seam.index("cudaEventQuery(g_mixed.landed)") < seam.index("cpu_experts(*workers_, host, n_host, n,"),
            "the seam's order is poll, then the CPU experts")
    s.lacks(seam, "moe_add(n)", "moe_add() is the post body, not the seam")

    # --- the caller: asked once a pass, after the residency gate, before the capture; the cut is used on_card.
    s.has(graphs, '#include "runtime/engine/graph_split.hpp"', "graphs.cpp includes the boundary helper")
    s.has(graphs, "bool whole = card && replay && !looped && !card_learn_now_;",
          "the whole-pass condition is still the one the engine had")
    s.has(graphs, "whole = L.fixed && (!L.moe || L.card == 1);",
          "the residency test is still the real dependency")
    s.has(graphs, "if (qwen4::graph_split::armed()) {", "the arm is consulted as one block")
    s.has(graphs, "if (L.card == 2) ++facts.mixed_layers;",
          "the facts read the lane card_moe() chose, the shape this rig runs")
    s.has(graphs, "facts.block = block_pass_;", "the facts carry the block refusal")
    s.has(graphs, "facts.split = split_moe_;", "the facts carry the split lane refusal")
    s.has(graphs, "facts.split_stage = split_stage_ != nullptr;", "the facts carry the split stage refusal")
    s.has(graphs, "facts.dump = opt_.dump;", "the facts carry the dump refusal")
    s.has(graphs, "facts.cache_bias = opt_.cache_bias > 0.f;", "the facts carry the cache-bias refusal")
    s.has(graphs, "const qwen4::graph_split::Plan split = qwen4::graph_split::plan(facts);",
          "the pass asks the boundary helper for its cut")
    s.has(graphs, "split_cut = split.cut;", "the per-layer capture site reads the pass's cut")
    s.has(graphs, "whole = whole && split.cut == qwen4::graph_split::Cut::kSingle;",
          "a cut pass withholds the single capture, never bakes host work into a graph")
    s.has(graphs, '"hyper: qwen4 graph split: single, blocker: %s\\n"',
          "an armed-but-uncut pass says why in its own log, not as a silent no-op")
    s.has(graphs, "static thread_local bool told = false;", "the report is one line a thread, not one a call")

    # --- the two capture sites, in graphs.cpp's per-layer card lane, named by the calls they wrap.
    s.has(graphs, "replay && L.card == 2 && split_cut == qwen4::graph_split::Cut::kTwo",
          "the mixed lane takes the cut only when the pass planned it")
    s.has(graphs, "L.card_pre[rec] = record([&] { moe_card_pre(L, il, m, CardCut::kMixed); });",
          "the pre body is one captured graph")
    s.has(graphs, "const int n_miss = moe_card_seam(L, il, m);", "the seam runs between the two launches")
    s.has(graphs, "L.card_post[rec] = record([&] { moe_card_post(m); });",
          "the post body is a second captured graph")
    s.check(graphs.index("moe_card_pre(L, il, m, CardCut::kMixed)") <
            graphs.index("const int n_miss = moe_card_seam(L, il, m)") <
            graphs.index("moe_card_post(m)"),
            "the capture site's order is pre, the host seam, then post")
    s.has(graphs, '"graph split pre"', "the pre launch is named in its cudaGraphLaunch")
    s.has(graphs, '"graph split post"', "the post launch is named in its cudaGraphLaunch")
    s.has(graphs, "for (void* p : L.card_pre)", "the graph census counts the pre slots")
    s.has(graphs, "for (void* p : L.card_post)", "the graph census counts the post slots")

    # --- S1: the same cut in step(), the batched/MTP-rows path run() never takes.
    step_at = graphs.index(
        "void Engine::step(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {")
    step = graphs[step_at:]
    s.has(step, "const bool card = R < kStageRows && card_moe(R);", "step still reads the card lane's own gate")
    s.check(step.count("qwen4::graph_split::plan(") == 1, "step asks plan() once a step, not once a layer")
    s.has(step, "facts.rows = R;", "the step's plan carries its own row count")
    s.has(step, "split_cut = qwen4::graph_split::plan(facts).cut;", "the step's cut comes from the same helper")
    s.check(step.index("split_cut = qwen4::graph_split::Cut::kSingle;") <
            step.index("if (qwen4::graph_split::armed())") <
            step.index("split_cut = qwen4::graph_split::plan(facts).cut;"),
            "step stays kSingle unless the armed plan says otherwise")
    s.has(step, "L.card == 2 && replay && split_cut == qwen4::graph_split::Cut::kTwo &&",
          "step's mixed lane takes the cut only when the step planned it")
    s.has(step, "L.card_pre[rec] = record([&] { moe_card_pre(L, il, R, CardCut::kMixed); });",
          "the step's pre body is one captured graph")
    s.has(step, "const int n_miss = moe_card_seam(L, il, R);", "the step runs the seam between the two launches")
    s.has(step, "L.card_post[rec] = record([&] { moe_card_post(R); });",
          "the step's post body is a second captured graph")
    s.check(step.index("moe_card_pre(L, il, R, CardCut::kMixed)") <
            step.index("const int n_miss = moe_card_seam(L, il, R)") <
            step.index("moe_card_post(R)"),
            "the step's capture order is pre, the host seam, then post")
    step_seam = step.index("const int n_miss = moe_card_seam(L, il, R);")
    s.check("if (n_miss > 0) {" in
            step[step_seam:step.index("stats_.gpu_experts += R * n_used_;", step_seam)],
            "the step launches post only when the seam found a miss")
    s.check(step.index("replayed(L.card_moe, rec, [&] { moe_card(L, il, R); })") <
            step.index("L.card == 2 && replay && split_cut == qwen4::graph_split::Cut::kTwo &&") <
            step.index("else if (card && moe_card(L, il, R))"),
            "the cut sits between step's all-resident branch and the eager fallback")
    s.has(step, "if (moe_card_eager(L, il, R))", "a refused step plan calls today's eager body")
    s.has(step, "replayed(L.card_moe, rec, [&] { moe_card(L, il, R); });",
          "step's all-resident card_moe path is untouched")
    s.has(graphs, "moe_card_pre(L, il, m, CardCut::kMixed)", "run()'s own capture site is unchanged")
    s.has(graphs, "const int n_miss = moe_card_seam(L, il, m);", "run()'s seam call is unchanged")

    # --- the refused-capture guard (C-1 probe design, section 1d): a pre body that refused set L.card = 0 and
    # enqueued nothing, so its empty recording is dropped and the layer keeps today's body.  moe_card() refuses
    # at the same point, after the pre body and before the seam; the guard is the same term at both sites.
    guard = "if (L.card == 0) {"
    s.check(graphs.count(guard) == 2, "both capture sites carry the L.card == 0 guard")
    s.check(graphs.count("L.card_pre[rec] = nullptr;") == 2,
            "a refused recording's slot is dropped at both sites, never launched later")
    s.check(graphs.index("L.card_pre[rec] = record([&] { moe_card_pre(L, il, m, CardCut::kMixed); });") <
            graphs.index(guard) <
            graphs.index('ck(cudaGraphLaunch((cudaGraphExec_t) L.card_pre[rec], cs(st_)), "graph split pre");'),
            "run()'s pre launch is gated on L.card == 0, after its recording")
    s.check(step.index("L.card_pre[rec] = record([&] { moe_card_pre(L, il, R, CardCut::kMixed); });") <
            step.index(guard) <
            step.index('ck(cudaGraphLaunch((cudaGraphExec_t) L.card_pre[rec], cs(st_)), "graph split pre");'),
            "step's pre launch is gated on L.card == 0, after its recording")
    s.has(graphs, "else if (!on_card(il, n, (size_t) n - 1) && moe(L, il, n)) moe_add(n);",
          "run()'s refusal falls to the capture-less caller's moe() + moe_add()")
    s.has(step, "if (moe_card_eager(L, il, R)) stats_.gpu_experts += R * n_used_;",
          "step's refusal keeps the eager body the refused plan already calls")
    s.has(step, "else if (moe(L, il, R)) moe_add(R);",
          "step's refusal keeps the host path the else-if chain already runs")

    arm_at = graphs.index("qwen4::graph_split::armed()")
    gate_at = graphs.index("whole = L.fixed && (!L.moe || L.card == 1);")
    capture_at = graphs.index("if (whole) {")
    s.check(gate_at < arm_at < capture_at, "the decision sits between the residency gate and the capture")
    arm = graphs[arm_at:capture_at]
    s.lacks(arm, "cuda", "the boundary decision touches no stream state")

    # --- the fallback: today's single launch is still the one capture, host work and all its refusals.
    capture = graphs[capture_at:graphs.index("if (trim_stack_) pass_used_", capture_at)]
    s.has(capture, "pass = record([&]", "the pass is still recorded once")
    s.has(capture, "moe_card(L, il, n);", "the single capture still calls the card lane")

    # --- the arm is registered where every arm must be: --defaults row and --help line.
    s.has(defaults, '#include "runtime/engine/graph_split.hpp"', "defaults.hpp includes the arm's own rule")
    s.has(defaults, "inline std::string default_graph_split(const Args&) {", "the row has a reader")
    s.has(defaults, "hyper::qwen4::graph_split::parse_armed(nullptr)",
          "the row asks the header's rule, so the printed default cannot drift from the reader")
    s.has(defaults, '{"graph-split", default_graph_split,', "the arm has a --defaults row")
    s.has(main_cpp, '"  HYPER_QWEN4_GRAPH_SPLIT     off: =1 asks for a pre-router graph and a post graph with the',
          "the arm has a --help line")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
