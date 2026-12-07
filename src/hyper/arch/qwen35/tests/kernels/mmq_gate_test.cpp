// src/hyper/arch/qwen35/tests/kernels/mmq_gate_test.cpp
//
// The gate every batched expert product passes before it enters llama.cpp's tile kernels
// (kernels/mmq_gate.hpp, called by Engine::batched()).
//
// Why it is pinned here: the tile launcher picks its width for the card it sees now and has no case for a
// card that answers differently than at load; that path is GGML_ABORT("fatal error")
// (ggml/src/ggml-cuda/mmq.cuh:1553, reached from mul_mat_q_case at mmq.cuh:1561 and called at
// kernels/mmq.cu:177).  The load-time flag (Layer::mmq) alone is not enough, so the gate takes the call-time
// answer (Mmq::fits) as its fourth input.  If that input is ever dropped from the gate, the case below with
// tiles_hold == false fails: a stale tile answer would then reach mul_mat_q_case().
//
// Needs no card, no CUDA context and no engine: the gate is a pure function.
//
// usage: hyper_mmq_gate_test   (exit 0: the gate refuses every stale or out-of-range batch)

#include "kernels/mmq_gate.hpp"

#include <cstdio>

using hyper::mmq_batch_gate;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "mmq_gate: %s\n", what);
    ++failures;
}

constexpr int kStage = 32;

// A prompt batch that may take the tiles: every input holds.
bool open_batch(bool tiles_hold = true) { return mmq_batch_gate(true, true, kStage, kStage, tiles_hold); }

}  // namespace

int main() {
    // The one case that must open: a prompt batch, a layer kept for the tiles, and fits() agreeing now.
    check(open_batch(), "a batch that holds everywhere is refused");

    // Any one of the four closing closes the gate.  In particular the fourth: a card that answered
    // differently than at load must fall back to native_mmvq(), never to mul_mat_q_case().
    check(!mmq_batch_gate(false, true, kStage, kStage, true), "no Mmq, and the gate still opened");
    check(!mmq_batch_gate(true, false, kStage, kStage, true), "layer not kept for tiles, and the gate opened");
    check(!mmq_batch_gate(true, true, kStage - 1, kStage, true), "a batch below the stage, and the gate opened");
    check(!mmq_batch_gate(true, true, kStage, kStage, false), "fits() says no now, and the gate opened");

    // The boundary: kStageRows itself opens, one row fewer does not.
    check(mmq_batch_gate(true, true, kStage, kStage, true), "kStageRows itself is refused");
    check(!mmq_batch_gate(true, true, kStage - 1, kStage, true), "kStageRows - 1 is accepted");

    // A long batch with a stale tile answer is still refused: size does not override the re-check.
    check(!mmq_batch_gate(true, true, 4096, kStage, false), "a long batch overrode the re-check");

    // and a stale answer with rows below the stage is refused twice over, in either order.
    check(!mmq_batch_gate(true, true, 1, kStage, false), "a single row with a stale answer opened");

    if (failures != 0) {
        std::fprintf(stderr, "mmq_gate: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("mmq_gate: a stale or short batch never takes the tile kernels\n");
    return 0;
}
