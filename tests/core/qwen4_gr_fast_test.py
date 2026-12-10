"""tests/core/qwen4_gr_fast_test.py - the GR_FAST arm: float4 routed sum and hyper-connection tail write.

Strata's commit 1103ead (STRATA_POLY_GR_FAST, on for SM < 64) carries three pieces: the float4 MoE
combine (shared gate + routed sum + the GR tail write r = r + b*h in one 128-bit pass, 0-ULP), the
Q4_K/Q5_K GR down specialisations over 144/176-byte blocks, and fence-free GR (PDL).  This engine
ports the first, as HYPER_QWEN4_GR_FAST (on unless =0, default ON), in the two launches its layout already
has: `kernels::moe_sum` over the routed Q5_K down rows, and `qwen4::hc_combine` for the tail write.

Fails when the arm reader or its name goes away, when either vec4 kernel loses its float4 pass, when
a refusal stops falling back to the scalar kernel, when the vec4 element stops using the scalar
kernel's own expression (the 0-ULP claim), or when the arm loses its --help and --defaults rows.
The Q4_K/Q5_K down specialisation is deliberately NOT ported (this unit's hc down is Q8_0); the test
pins that the file says so, so the arm is never read as wider than it is.

Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_gr_fast")
    arm = (SRC / "kernels/misc/gr_fast.hpp").read_text(encoding="utf-8")
    kernels_cu = (SRC / "kernels/misc/kernels.cu").read_text(encoding="utf-8")
    hc_cu = (SRC / "hyper_connections/qwen4_hc.cu").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- the arm: one name, one reader, on unless the exact word "0".
    s.has(arm, "inline bool gr_fast_on()", "the arm reader exists")
    s.has(arm, 'std::getenv("HYPER_QWEN4_GR_FAST")', "the reader reads the arm's name")
    s.has(arm, "return !(v != nullptr && v[0] == '0' && v[1] == '\\0');",
          "unset, empty or any other word is ON; only the exact word 0 disarms it, the control arm")
    s.has(arm, "NOT ported", "the file names what the port does not carry")
    s.has(arm, "Q4KB", "the missing K-quant GR down specialisation is named")
    s.has(arm, "Q8_0", "and why it has no site here: this unit's hc down is Q8_0")
    s.has(arm, "hc_combine_norm_q8_kernel", "the fused tails are named as outside the arm (their RMS order is pinned)")

    # --- the routed sum: float4 kernel, one thread a float4, the scalar kernel's expression and order.
    s.has(kernels_cu, '#include "kernels/misc/gr_fast.hpp"', "the kernels include the arm")
    k_at = kernels_cu.index("__global__ void moe_sum_vec4_kernel(")
    ks = kernels_cu[k_at:kernels_cu.index("\n}\n", k_at)]
    s.has(ks, "for (int k = 0; k < n_used; ++k)", "the float4 sum walks k in the scalar kernel's order")
    s.has(ks, "s.x += wk * xk.x;", "each channel keeps `s += w*x`, so the sum is the scalar kernel's")
    s.has(ks, "a.x += s.x;", "one add into acc a channel, as moe_sum_kernel does")
    s.has(ks, "reinterpret_cast<const float4*>(x + (first + k) * n + (size_t) i * 4)",
          "the down rows are read 128 bits a thread")
    tail_at = kernels_cu.index("void moe_sum(const float* x")
    tail = kernels_cu[tail_at:kernels_cu.index("\n}\n", tail_at)]
    s.has(tail, "if (qwen4::gr_fast_on() && rows > 0 && n > 0 && n_used > 0 && (n & 3) == 0",
          "the arm gates the vec4 launch, and a channel count off a float4 refuses it")
    s.has(tail, "& 15u) == 0", "a row pointer off a 16-byte boundary refuses it")
    s.has(tail, "moe_sum_vec4_kernel<<<", "the vec4 kernel is launched behind the arm")
    s.has(tail, "moe_sum_kernel<<<dim3(grid(n, 256), rows)", "every refusal keeps today's scalar launch")

    # --- the tail write: hc_apply's own expression a element, the same four streams a channel.
    s.has(hc_cu, '#include "kernels/misc/gr_fast.hpp"', "the hc unit includes the arm")
    h_at = hc_cu.index("__global__ void hc_combine_vec4_kernel(")
    hs = hc_cu[h_at:hc_cu.index("\n}\n", h_at)]
    s.has(hs, "rv.x = hc_apply(rv.x, hv.x, bv);", "each element is hc_apply's expression, so r is byte-identical")
    s.has(hs, "for (int s = 0; s < hc; ++s)", "the four streams of a channel are written in order")
    s.has(hs, "const float4 hv = h4[(size_t) t * (size_t) e4 + (size_t) i];", "h is read 128 bits a thread")
    c_at = hc_cu.index("void hc_combine(float* r")
    comb = hc_cu[c_at:hc_cu.index("\n}\n", c_at)]
    s.has(comb, "if (gr_fast_on() && hc > 0 && (e & 3) == 0", "the arm gates the vec4 write-back")
    s.has(comb, "hc_combine_vec4_kernel<<<", "the vec4 kernel is launched behind the arm")
    s.has(comb, "hc_combine_kernel<<<grid, 256", "every refusal keeps today's scalar launch")
    s.lacks(comb, "hc_combine_vec4_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r,",
            "the vec4 launch takes the float4 views, never the float pointers")

    # --- the arm is registered where every arm must be.
    s.has(defaults, '#include "kernels/misc/gr_fast.hpp"', "defaults.hpp includes the reader")
    s.has(defaults, "return default_on_off(hyper::qwen4::gr_fast_on());",
          "the printed default is the reader's own answer, not a second copy")
    s.has(defaults, '{"gr-fast", default_gr_fast,', "the arm has a --defaults row")
    s.has(main_cpp, "HYPER_QWEN4_GR_FAST", "the arm has a --help line")
    s.has(main_cpp, "not ported", "the --help line says the K-quant down half is not in this build")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
