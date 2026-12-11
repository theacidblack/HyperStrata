"""tests/core/qwen4_fused_pick_test.py - the decode pick fused on the card, host sampler kept as control.

The fused lane (2026-12-10): window() used to copy t x n_vocab floats to pinned host memory and sync,
then the session's host sampler scanned each row (~0.4 ms a row).  window_fused() launches
fused_pick_rows (kernels/misc) over the device logits instead: greedy is the exact argmax, sampling
draws from the temperature/top-p/min-p filtered softmax with one host uniform a row, and only ids
and row maxima cross the bus.  The host path stays byte-identical behind HYPER_QWEN4_FUSED_PICK=0
and behind the eligibility gates (penalties need history, top-k needs the host frontier, follow
scripts the picks, a split card hands logits across).

Source-shape test, no card and no model.  It fails when the kernel or its launch goes away, when
the full-vocab copy comes back onto the fused branch, when a gate drops, or when the arm loses its
help/defaults rows.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_fused_pick")
    kernels_hpp = (SRC / "kernels/misc/kernels.hpp").read_text(encoding="utf-8")
    kernels_cu = (SRC / "kernels/misc/kernels.cu").read_text(encoding="utf-8")
    decode = (SRC / "runtime/engine/decode.cpp").read_text(encoding="utf-8")
    session = (SRC / "runtime/cli/session.hpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    alloc = (SRC / "runtime/engine/load/alloc.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- the kernel: declared, defined, rows-generic (1 racer window .. 8 batch slots ride one lane).
    s.has(kernels_hpp, "void fused_pick_rows(const float* logits, int rows, int n, float temperature, float top_p, float min_p, int top_k,",
          "the fused pick is declared")
    k_at = kernels_cu.index("__global__ void fused_pick_kernel(")
    kernel = kernels_cu[k_at:kernels_cu.index("\n}\n", k_at)]
    s.has(kernel, "ids[blockIdx.x]", "one block picks one row: any row count rides the same kernel")
    s.has(kernel, "if (x[i] == m) at = min(at, i);", "greedy is the exact argmax, smallest id on a tie")
    s.has(kernel, "row_max[blockIdx.x] = NAN;", "a poisoned row reports nonfinite, never a silent id")
    s.has(kernel, "chunk_pref[k] <= target", "the draw walks contiguous chunks in id order")
    s.has(kernel, "atomicAdd(&icount[b], 1);", "top-k rides the same bins (audit: the gate starved the lane)")
    s.has(kernel, "ids[blockIdx.x] = got >= 0 ? got : (last >= 0 ? last : top);",
          "a rounded-up uniform falls to the last kept id, never a stale one")
    s.check(kernel.index("__syncthreads();   // audit") < kernel.index("if (bad) atomicOr(&dead, 1);"),
            "shared init is fenced before the poison atomic")
    s.has(kernels_cu, "fused_pick_kernel<<<unsigned(rows), 1024, 0, cs(stream)>>>", "the launch is one block a row")

    # --- the engine: arm consumed once at window() entry, fused branch copies ids only.
    s.has(decode, "void Engine::window_fused(", "window_fused arms one window and calls window()")
    s.has(decode, "const bool fused = fused_arm_ && h_picks_ != nullptr && fused_uniforms_ != nullptr;",
          "window() takes the arm once, at entry")
    tail_at = decode.index("if (fused) {")
    tail = decode[tail_at:decode.index("ck(cudaStreamSynchronize(cs(st_)), \"window\");", tail_at)]
    fused_seg = decode[tail_at:decode.index("} else {", tail_at)]
    s.has(tail, "fused_pick_rows(wlogits_, t, n_vocab_,", "the fused branch picks on the card")
    s.has(tail, "(size_t) t * sizeof(int32_t)", "only t ids cross the bus on the fused branch")
    s.lacks(fused_seg, "n_vocab_ * sizeof(float)", "no full-vocab copy on the fused branch")
    s.has(tail, '"logits"', "the host branch keeps its copy (the control arm)")
    s.has(engine_hpp, "bool fused_pick_ok() const { return !next_ && h_picks_ != nullptr; }",
          "a split card refuses the fused lane")
    s.has(alloc, "h_uniforms_ = (float*) hmalloc(logit_rows * sizeof(float), \"pinned memory\");",
          "the lane's scratch is sized with the logits rows")

    # --- the session gates: every host-only case stays host.
    s.has(session, "HYPER_QWEN4_FUSED_PICK", "the arm has a name")
    s.has(session, "!Sampler::penalizes_for(s)", "penalties (history) keep the host sampler")
    s.lacks(session, "s.top_k < engine.n_vocab()", "no top-k gate: top-k rides the kernel (audit fix)")
    s.has(session, "engine.window_fused(w, use.t, s.temperature, s.top_p, s.min_p, s.top_k, uniforms);",
          "the session arms the fused window with its sampling")
    s.lacks(session, "std::vector<float> uniforms;", "no heap round-trip a round for the uniforms")
    s.has(session, "return pick(engine.logits_of(i));", "the host pick stays as the fallback")

    # --- the arm is registered where every arm must be.
    s.has(defaults, '{"fused-pick", default_fused_pick,', "the arm has a --defaults row")
    s.has(main_cpp, "HYPER_QWEN4_FUSED_PICK", "the arm has a --help line")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
