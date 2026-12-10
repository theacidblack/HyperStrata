// tests/engines/qwen4/host/qwen4_steps_guesses_gate_test.cpp - a step with guesses is not conditioned on
// batch_heads().
//
// --batch-mtp could not produce a token: steps_guesses() required batch_heads(), and batch_heads() refuses
// PLE and every lane but the sparse-QSA arm (HYPER_QWEN4_BATCH_HEADS=1).  PLE is a mandatory part of the
// model, so the gate was a "different model" switch, not an optimisation.  The rule now lives in
// runtime/engine/guesses_gate.hpp with no batch_heads term; when batch_heads() is false step() takes the
// per-row head for every row (graphs.cpp), which is exact.
//
// Host only: one pure header and two engine sources read as text.  No card, no driver, no model.
#include "runtime/engine/guesses_gate.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool has(const std::string& text, const std::string& what) {
    return text.find(what) != std::string::npos;
}

// The body of a function, from its definition to `end`; empty when either marker is missing.
std::string body(const std::string& text, const std::string& start, const std::string& end) {
    const size_t a = text.find(start);
    if (a == std::string::npos) return {};
    const size_t b = text.find(end, a + start.size());
    if (b == std::string::npos) return {};
    return text.substr(a, b - a);
}

using hyper::qwen4::engine::GuessesGate;

// The minimal step that can carry guesses: --batch-mtp, a draft block, its input buffer, no block-guess
// mode, the last card, the first card, and a model whose recurrent state leaves a snapshot a sequence.
GuessesGate good() {
    GuessesGate g;
    g.batch_mtp = true;
    g.draft = true;
    g.step_h = true;
    g.rec_n_zero = false;
    g.rows_snaps = true;
    g.step_snap = true;
    return g;
}

}  // namespace

int main() {
    std::printf("qwen4_steps_guesses_gate_test\n");

    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();   // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path engine = dev / "src/hyper/arch/qwen4/runtime/engine";
    const std::filesystem::path unit = dev / "src/hyper/arch/qwen4";

    std::string graphs, decode, qwen4;
    check(read_file(engine / "graphs.cpp", graphs), "graphs.cpp is readable");
    check(read_file(engine / "decode.cpp", decode), "decode.cpp is readable");
    check(read_file(unit / "qwen4.hpp", qwen4), "qwen4.hpp is readable");
    if (graphs.empty() || decode.empty() || qwen4.empty()) {
        std::printf("qwen4_steps_guesses_gate_test: %d checks, %d FAIL\n", g_checks, g_fail);
        return 1;
    }

    // (a) --batch-mtp with PLE on, so batch_heads() is false, still allows a step with guesses.  The gate
    // has no batch_heads term at all: a token-and-guess step passes on the terms that remain.
    {
        const GuessesGate g = good();
        check(g.ok(), "(a) batch_mtp, a draft block and a snapshot allow a step with guesses");
        check(g.missing().empty(), "(a) an allowed step names nothing missing");
    }
    // The gate carries no field a batch_heads() value could set: PLE being on cannot reach it.
    {
        const GuessesGate g = good();
        check(g.ok() && !has(g.missing(), "batch"), "(a) no term reads batch_heads() (PLE on is not a refusal)");
    }

    // (b) the same gate with --batch-mtp off is still refused.
    {
        GuessesGate g = good();
        g.batch_mtp = false;
        check(!g.ok(), "(b) --batch-mtp off refuses a step with guesses");
    }
    // And each of the other terms still refuses on its own.
    {
        GuessesGate g = good();
        g.draft = false;
        check(!g.ok(), "(b) no draft block refuses");
        g = good();
        g.step_h = false;
        check(!g.ok(), "(b) no drafter input buffer refuses");
        g = good();
        g.block_guess = true;
        check(!g.ok(), "(b) block 40's guess mode refuses");
        g = good();
        g.next = true;
        check(!g.ok(), "(b) a next card refuses");
        g = good();
        g.pass = true;
        check(!g.ok(), "(b) a later card refuses");
        g = good();
        g.rows_snaps = false;
        check(!g.ok(), "(b) no per-row snapshot refuses when the model has recurrent state");
        g = good();
        g.step_snap = false;
        check(!g.ok(), "(b) no snapshot buffer refuses when the model has recurrent state");
        g = good();
        g.rec_n_zero = true;
        g.rows_snaps = false;
        g.step_snap = false;
        check(g.ok(), "(b) a model with no recurrent state needs no snapshot");
    }

    // (c) the refusal names what is actually missing, in the order the gate checks.
    {
        GuessesGate g = good();
        g.batch_mtp = false;
        check(g.missing() == "--batch-mtp", "(c) --batch-mtp off names --batch-mtp");
        g = good();
        g.draft = false;
        check(g.missing() == "a draft block", "(c) no draft block names the draft block");
        g = good();
        g.block_guess = true;
        check(g.missing() == "block 40 out of its own guess mode", "(c) block 40's guess mode is named");
        g = good();
        g.step_snap = false;
        check(g.missing() == "a step snapshot per sequence", "(c) a missing snapshot is named");
        check(!has(g.missing(), "one card") && !has(g.missing(), "batch_heads"),
              "(c) the message names no term the gate no longer has");
    }
    // The step and the drafter build the message from the same gate, so neither can drift from it.
    {
        const std::string step = body(graphs, "void Engine::step(const int* seqs", "void Engine::eval(");
        check(!step.empty(), "(c) step() is found");
        check(has(step, "gate.missing()"), "(c) step()'s refusal is the gate's own missing list");
        check(!has(step, "guesses need --batch-mtp, a draft block and one card"),
              "(c) the old fixed message that named a card is gone");
        const std::string draft = body(decode, "void Engine::draft_many(", "void Engine::shift_rows(");
        check(!draft.empty(), "(c) draft_many() is found");
        check(has(draft, "gate.missing()"), "(c) draft_many()'s refusal is the gate's own missing list");
    }

    // The gate itself: steps_guesses() is the header and has no batch_heads() call in it.
    {
        const std::string gate = body(graphs, "bool Engine::steps_guesses() const", "void Engine::step(const int* seqs");
        check(!gate.empty(), "steps_guesses() is found");
        check(has(gate, "qwen4::engine::guesses_gate("), "steps_guesses() is built by guesses_gate()");
        check(!has(gate, "batch_heads()"), "steps_guesses() does not call batch_heads()");
        check(has(gate, "step_snap_ != nullptr") && has(gate, "rows_snaps()") && has(gate, "rec_n_ == 0"),
              "the snapshot term is kept");
    }

    // The per-row head split still holds: the batched head is the batch_heads() arm only, and the else
    // branch walks every row with its own sequence bound.
    {
        check(has(graphs, "if (batch_heads() && R > 1)"), "the batched head is still gated by batch_heads()");
        const size_t at = graphs.find("if (batch_heads() && R > 1)");
        const std::string tail = at == std::string::npos ? std::string{} : graphs.substr(at, 4000);
        check(has(tail, "// One row at a time, each with its own sequence bound"), "the else branch is the per-row head");
        check(has(tail, "for (int i = 0; i < R; ++i) {"), "the per-row head walks every row");
        check(has(tail, "use(rseq[(size_t) i]);"), "each per-row head binds the row's own sequence");
        check(has(tail, "layer_head(L, il, 1);"), "each row runs a single-row head");
    }

    // batch_heads() itself is unchanged: it still refuses PLE.
    {
        const std::string bh = body(qwen4, "inline bool Qwen4::batch_heads() const", "// The raw indexer bytes");
        check(!bh.empty(), "batch_heads() is found");
        check(has(bh, "if (ple_on_) return false;"), "batch_heads() still refuses PLE");
    }

    std::printf("qwen4_steps_guesses_gate_test: %d checks, %d FAIL\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
