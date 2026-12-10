// runtime/engine/guesses_gate.hpp - the rule behind Engine::steps_guesses(), as plain values.
//
// Pinned by tests/engines/qwen4/host/qwen4_steps_guesses_gate_test.cpp.
//
// The rule is deliberately NOT conditioned on batch_heads().  batch_heads() refuses PLE and every
// lane but the sparse-QSA arm (HYPER_QWEN4_BATCH_HEADS=1): it is a "different model" switch, not an
// optimisation a step with guesses needs.  When it is false, step() takes the per-row head for every
// row (graphs.cpp, the else branch of `if (batch_heads() && R > 1)`), which binds each row's own
// sequence and leaves that row's own recurrent snapshot, so it is exact for a token-and-guess step
// on every lane and with PLE on.  Only the batched head path was gated, and only it is lost.
//
// The snapshot term is the same one the code has always had: a step whose rows are written back
// leaves no snapshot when the model has no recurrent state (rec_n_zero); otherwise every sequence's
// snapshot buffer must exist so keep_step() can undo a rejected guess.
#pragma once

#include <string>

namespace hyper {
namespace qwen4 {
namespace engine {

struct GuessesGate {
    bool batch_mtp = false;    // --batch-mtp
    bool draft = false;        // a draft block is loaded
    bool step_h = false;       // the drafter's input buffer exists
    bool block_guess = false;  // block 40 is in its own guess mode (refuses a step's guesses)
    bool next = false;         // this engine is not the last card
    bool pass = false;         // this engine is a later card
    bool rec_n_zero = false;   // the model has no recurrent state
    bool rows_snaps = false;   // a step row can leave a recurrent snapshot
    bool step_snap = false;    // that snapshot buffer exists

    bool snapshots_ok() const { return rec_n_zero || (rows_snaps && step_snap); }

    bool ok() const {
        return batch_mtp && draft && step_h && !block_guess && !next && !pass && snapshots_ok();
    }

    // The names of what is missing, in the order the gate checks them, so a refusal names the
    // actual gap instead of a stale pair of flags.  Empty when ok().
    std::string missing() const {
        std::string out;
        const auto add = [&out](const char* what) {
            if (!out.empty()) out += ", ";
            out += what;
        };
        if (!batch_mtp) add("--batch-mtp");
        if (!draft) add("a draft block");
        if (!step_h) add("the drafter's input buffer");
        if (block_guess) add("block 40 out of its own guess mode");
        if (next) add("the last card");
        if (pass) add("a step on the first card");
        if (!snapshots_ok()) add("a step snapshot per sequence");
        return out;
    }
};

inline GuessesGate guesses_gate(bool batch_mtp, bool draft, bool step_h, bool block_guess, bool next, bool pass,
                                bool rec_n_zero, bool rows_snaps, bool step_snap) {
    GuessesGate g;
    g.batch_mtp = batch_mtp;
    g.draft = draft;
    g.step_h = step_h;
    g.block_guess = block_guess;
    g.next = next;
    g.pass = pass;
    g.rec_n_zero = rec_n_zero;
    g.rows_snaps = rows_snaps;
    g.step_snap = step_snap;
    return g;
}

}  // namespace engine
}  // namespace qwen4
}  // namespace hyper
