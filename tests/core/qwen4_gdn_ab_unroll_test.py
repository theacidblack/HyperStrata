"""tests/core/qwen4_gdn_ab_unroll_test.py - SMALL_UNR bit1: GDN a/b unroll.

Upstream strata-src verify_kernels.cu:160-165 gates a `#pragma unroll jj<10` fast path on
n==2560, with a runtime-stride fallback loop.  Adapted here for Qwen4 width 2048: gdn_ab_body
gains `bool fast = false`; when fast and n==2048 its inner loop carries `#pragma unroll 8` with
arithmetic identical to the fallback, and otherwise today's runtime loop runs byte for byte.
Armed by HYPER_QWEN4_GDN_AB_UNROLL, on by default, exact word "0" only disarms it, read once via the
header helper at both host launch sites (gdn_ab_multi, gdn_conv_ab_multi).  Registration in
defaults.hpp/--help is owed (orchestrator slice); the header comment carries the help text.

Fails on revert: the fast param, the pragma, the 2048 gate, the unchanged runtime loop text,
the arm helper, or either launch site going away fails a check below.  Unroll on a
runtime-stride loop may not help: the gain is PENDING a same-binary A/B, not asserted here.

Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"

RUNTIME_LOOP = """    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
"""


def main() -> int:
    s = Suite("qwen4_gdn_ab_unroll")
    cu = (SRC / "kernels/verify/verify_kernels.cu").read_text(encoding="utf-8")
    hpp = (SRC / "kernels/verify/verify_kernels.hpp").read_text(encoding="utf-8")

    body_at = cu.index("__device__ __forceinline__ void gdn_ab_body")
    body_end = cu.index("__global__ void __launch_bounds__(64) gdn_ab_multi_kernel", body_at)
    body = cu[body_at:body_end]
    fast_at = body.index("if (fast && n == 2048) {")
    else_at = body.index("    } else {", fast_at)
    fast_branch = body[fast_at:else_at]
    fallback = body[else_at:]

    # --- the fast param: default false, so every caller that omits it keeps today's loop.
    s.has(body, "bool fast = false", "gdn_ab_body's fast param defaults to false")
    s.has(body, "if (fast && n == 2048) {", "the fast branch is gated on fast and Qwen4 width 2048")
    s.lacks(body, "n == 2560", "the upstream 2560 gate is not copied into this width-2048 engine")

    # --- the pragma lives only in the fast branch; identical arithmetic on both sides.
    s.has(fast_branch, "#pragma unroll 8", "the fast branch unrolls its inner loop by 8")
    s.lacks(fallback, "#pragma unroll 8", "the fallback branch carries no unroll pragma")
    s.eq(cu.count("#pragma unroll 8"), 1, "exactly one unroll-8 pragma in the file: no other loop touched")
    fast_lines = [ln.strip() for ln in fast_branch.splitlines()]
    for line in (
        "const uint4 wv = __ldg(w4 + j);",
        "a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);",
        "a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);",
        "a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);",
        "acc[t] = a;",
    ):
        s.check(line in fast_lines, f"fast branch keeps the fallback's arithmetic: {line}")

    # --- the fallback is today's runtime loop, text unchanged, and no third copy exists.
    s.has(fallback, RUNTIME_LOOP, "the fallback loop text is byte-for-byte today's loop")
    s.eq(cu.count("for (int j = lane; j < n / 8; j += 32)"), 2,
         "the a/b inner loop exists twice only: fast branch and its fallback")
    s.eq(body.count("for (int t = 0; t < MAX_T; ++t)"), 4,
         "acc init, fast inner, fallback inner and the reduction: no other t loop added or touched")

    # --- both device callers forward fast; both host launches read the arm once and pass it.
    s.eq(cu.count("beta, n, h_v, T, fast)"), 2, "both kernels forward fast to gdn_ab_body")
    s.has(cu, "int n, int h_v, int T, bool fast) {", "gdn_ab_multi_kernel takes the fast param")
    s.has(cu, "bool fast) {", "gdn_conv_ab_kernel takes the fast param")
    s.eq(cu.count("const bool fast = gdn_ab_unroll_on();"), 2,
         "the arm is read once at each host launch site (gdn_conv_ab_multi, gdn_ab_multi)")
    s.eq(cu.count("n_tok, fast); break;"), 14,
         "all seven launches of each wrapper (cases 1-6 and default) pass fast")

    # --- the arm: on by default, exact word "0" only disarms it; help lives in the header for now.
    s.has(hpp, "inline bool gdn_ab_unroll_on()", "the arm helper exists in verify_kernels.hpp")
    s.has(hpp, 'std::getenv("HYPER_QWEN4_GDN_AB_UNROLL")', "the helper reads the arm's name")
    s.has(hpp, "return !(v != nullptr && v[0] == '0' && v[1] == '\\0');",
          "only the exact word 0 disarms it; unset or any other word takes the fast branch")
    s.has(hpp, "static const bool on", "the arm is read once, not per launch")
    s.has(hpp, "ON by default", "the header records the ON default")
    s.has(hpp, "arithmetic identical to the runtime loop it falls back to",
          "the header records the unroll keeps the runtime loop's arithmetic")

    # --- registration: defaults row + compiled-off pin, --help block; the helper stays single-source.
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    s.has(defaults, '#include "kernels/verify/verify_kernels.hpp"',
          "defaults includes the header that owns the arm helper")
    s.has(defaults, "inline constexpr bool kEnvGdnAbUnrollDefault = true;",
          "defaults carries the compiled-on constant, matching the neighbouring bool arms")
    s.has(defaults, 'static_assert(kEnvGdnAbUnrollDefault, "the GDN a/b unroll is on by default");',
          "the reader pins the compiled-on default (the spec-cost pattern)")
    s.has(defaults, "inline std::string default_gdn_ab_unroll(const Args&) {",
          "default_gdn_ab_unroll is defined")
    s.eq(defaults.count("hyper::kernels::gdn_ab_unroll_on()"), 1,
         "the reader calls the verify helper once; that helper is the arm's single source")
    s.eq(defaults.count('std::getenv("HYPER_QWEN4_GDN_AB_UNROLL")'), 0,
         "defaults never re-reads the arm itself: no second getenv copy")
    s.eq(hpp.count('std::getenv("HYPER_QWEN4_GDN_AB_UNROLL")'), 1,
         "verify_kernels.hpp keeps exactly one getenv for the arm: the count is unchanged")
    s.has(defaults, '{"gdn-ab-unroll", default_gdn_ab_unroll,',
          "the gdn-ab-unroll defaults row exists, in the table's style")
    s.check(defaults.index('"multi-block-argmax",') < defaults.index('"gdn-ab-unroll",')
            < defaults.index('"slots-warp",'),
            "the row sits with its verify neighbours, after multi-block-argmax and before slots-warp")
    s.has(defaults, "HYPER_QWEN4_GDN_AB_UNROLL runs the adapted SMALL_UNR bit1 jj<8 @2048",
          "the row names the arm and the adapted unroll")
    s.has(defaults, "adapted SMALL_UNR bit1 jj<8 @2048", "the row names the adapted unroll and its width")
    s.has(defaults, "(default on)", "the row states the on default")

    s.eq(main.count("HYPER_QWEN4_GDN_AB_UNROLL"), 1, "--help names the arm exactly once")
    help_at = main.find("HYPER_QWEN4_GDN_AB_UNROLL")
    help_block = main[help_at:help_at + 400] if help_at >= 0 else ""
    s.has(help_block, "on: runs adapted SMALL_UNR bit1 jj<8 @2048",
          "the help block states the on default and the adapted unroll")
    s.has(help_block, "adapted SMALL_UNR bit1 jj<8 @2048",
          "the help block names the adapted SMALL_UNR bit1 unroll at 2048")
    s.has(help_block, "A/B pending", "the help block records the gain as PENDING a same-binary A/B")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
