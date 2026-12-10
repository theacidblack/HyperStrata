"""tests/core/qwen4_hc_merge_inject_test.py - S9: the hyper-connection merge and inject share one launch.

Strata's q4lite/q4_glue.hpp:37-40 does the branch merge and the write-back in one launch:
h[c][d] += y[d] * 2*sigmoid(raw[c]/hc).  This engine's write-back already runs one launch with the
next layer's grouped norm and its Q8_1 image (hc_combine_norm_q8), so what is fused here is the inject
weight itself: HYPER_QWEN4_HC_MERGE_INJECT=1 takes hc_merge_inject_norm, which forms b =
2*sigmoid(raw/4) from the raw gate row the read left in hc_u_ instead of reading the b that the read's
epilogue stored in hc_b_*.  Both paths are one launch; the stored b and its read are what the arm
removes, and whether that is faster is a same-binary A/B that has not been run.

What this pins, without a card:
  - the arm HYPER_QWEN4_HC_MERGE_INJECT, read once, on by default, only the exact word "0" disarms it;
  - the fused kernel: one device kernel, one launch, hc_combine_norm_q8_kernel's grid, tree, element
    (hc_apply) and image (hc_q8_block), with b from hc_merge_inject_weight over the read's raw row;
  - the shape gate: 4 streams, rank 256, branch width 2048, stride lr + hc, and any other shape
    refuses before any launch;
  - the refusal order in the entry: arm, then shape or rows, then a null buffer, then the launch;
  - the fallback: the arm's call precedes hc_combine_norm_q8 and hc_combine at both trunk write-back
    sites, and at block 40's three write-backs (model/mtp.cpp) it precedes hc_combine the same way;
    every refusal runs them unchanged, so OFF is today's launches;
  - the liveness rule: only a read whose down product landed in hc_u_ claims its raw rows; the two
    fused reads do not, so the stored b is used there;
  - the trait-5 maths are untouched (hc_inject_weight's 2/(1+exp(-z/hc)), hc_apply's x + b*h);
  - the arm's --defaults row and --help line, and that no other engine learned it.

Source-shape only: no card, no model, no build.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
ARCH = DEV / "src/hyper/arch"


def slice_fn(text: str, start_at: str, end_at: str) -> str:
    """The source between two markers; a missing marker raises rather than pinning nothing."""
    start = text.index(start_at)
    return text[start:text.index(end_at, start)]


def main() -> int:
    s = Suite("qwen4_hc_merge_inject")
    hc_hpp = (SRC / "hyper_connections/qwen4_hc.hpp").read_text(encoding="utf-8")
    hc_cu = (SRC / "hyper_connections/qwen4_hc.cu").read_text(encoding="utf-8")
    block = (SRC / "model/block.cpp").read_text(encoding="utf-8")
    header = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- the arm: one name, one reader, read once, on by default, off only on the exact word "0".
    arm = slice_fn(hc_cu, "bool hc_merge_inject_enabled()", "\n}\n")
    s.has(arm, 'std::getenv("HYPER_QWEN4_HC_MERGE_INJECT")', "the reader reads the arm's name")
    s.has(arm, "static const bool on = [] {", "the arm is read once")
    s.has(arm, "return !(v != nullptr && v[0] == '0' && v[1] == '\\0');",
          "only the exact word 0 disarms it, so unset or any other word takes the fused write-back")
    s.has(hc_hpp, "default ON", "the header declares the ON default")

    # --- the fused kernel: one launch, the twin's grid, tree, element and image.
    s.eq(hc_cu.count("__global__ void hc_merge_inject_norm_kernel("), 1,
         "exactly one fused merge+inject kernel")
    kern = slice_fn(hc_cu, "__global__ void hc_merge_inject_norm_kernel(", "\n}\n")
    s.has(kern, "const int t = blockIdx.y;", "one block a row")
    s.has(kern, "const int s = blockIdx.x;", "one block a stream")
    s.has(kern, "__shared__ float red[256];", "the 256-partial row the grouped norm reduces with")
    s.has(kern, "for (int step = blockDim.x / 2; step > 0; step >>= 1)", "hc_norm's own pairwise tree")
    s.has(kern, "hc_merge_inject_weight(raw[(size_t) t * stride + lr + s], hc)",
          "b is formed from the read's raw gate row, not read from hc_b_*")
    s.has(kern, "const float v = hc_apply(rs[i], hs[i], bs);",
          "the element is hc_apply, the combine step's own expression")
    s.has(kern, "out[i] = rs[i] * inv * g[i];", "the grouped norm is the read's")
    s.has(kern, "hc_q8_block(out[(size_t) blk_i * 32 + lane]", "the Q8_1 image is the fast path's")
    s.lacks(kern, "b[(size_t) t * hc + s]", "the kernel never reads the stored b")

    entry = slice_fn(hc_cu, "bool hc_merge_inject_norm(float* r", "\n}\n")
    s.eq(entry.count("<<<"), 1, "the entry issues one launch")
    s.has(entry, "hc_merge_inject_norm_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(",
          "the launch is the fused kernel, 256 threads")
    s.has(entry, "dim3 grid(hc, rows);", "one block a (row, stream), the twin's grid")

    # --- the shape gate: this model's own geometry, refused by name before any launch.
    s.has(hc_hpp, "constexpr int kHcMergeStreams = 4;", "the header pins four streams")
    s.has(hc_hpp, "constexpr int kHcMergeRank = 256;", "the header pins rank 256")
    s.has(hc_hpp, "constexpr int kHcMergeWidth = 2048;", "the header pins the 2048 branch width")
    s.has(hc_cu, "return hc == kHcMergeStreams && e == kHcMergeWidth && lr == kHcMergeRank && stride == lr + hc;",
          "the matcher refuses any other shape, and a stride that is not lr + hc")

    # --- the refusal order: arm, then shape or rows, then nulls, then the one launch.
    pos_arm = entry.find("if (!hc_merge_inject_enabled()) return false;")
    pos_shape = entry.find("if (!hc_merge_inject_matches(hc, e, lr, stride) || rows <= 0) return false;")
    pos_null = entry.find("if (r == nullptr || y == nullptr || raw == nullptr || gamma == nullptr || xh == nullptr)"
                          " return false;")
    pos_launch = entry.find("hc_merge_inject_norm_kernel<<<")
    s.check(pos_arm != -1, "the entry refuses first on the arm")
    s.check(pos_shape != -1, "then on the shape and the row count")
    s.check(pos_null != -1, "then on a null buffer")
    s.check(-1 not in (pos_arm, pos_shape, pos_null, pos_launch) and
            pos_arm < pos_shape < pos_null < pos_launch,
            "every refusal is before the one launch, in that order")

    # --- the fallback: the arm comes first at both sites, and today's pair survives behind it.
    head = slice_fn(block, "void Qwen4::layer_head(", "int Qwen4::head_key(")
    s.check("if (hc_raw_ok_ && hc_raw_rows_ == n)" in head,
            "the attention write-back takes the arm only on this read's rows")
    s.has(head, "qwen4::hc_merge_inject_norm(r_, ao_, hc_u_, hc_raw_stride_, shape_.hc_lr, fp(L.ffn_norm),",
          "the attention write-back names the fused form with the raw rows and the next norm")
    s.has(head, "combined = qwen4::hc_combine_norm_q8(r_, ao_, hc_b_attn_",
          "a refusal still runs hc_combine_norm_q8 on the stored b")
    s.has(head, "if (!combined) qwen4::hc_combine(r_, ao_, hc_b_attn_",
          "and the plain write-back stays the last fallback")

    tail = slice_fn(block, "void Qwen4::layer_tail(", "\n}\n")
    s.check("if (hc_raw_ok_ && hc_raw_rows_ == n && il + 1 < hi_ && n > 0 && n <= qwen4::kHcFastRows)" in tail,
            "the tail write-back takes the arm in the same window as the fused norm")
    s.has(tail, "qwen4::hc_merge_inject_norm(r_, fo_, hc_u_, hc_raw_stride_, shape_.hc_lr,",
          "the tail write-back names the fused form with the raw rows")
    s.has(tail, "fp(layers_[(size_t) il + 1].attn_norm)", "and the next layer's own norm weight")
    s.has(tail, "fused = qwen4::hc_combine_norm_q8(r_, fo_, hc_b_ffn_",
          "a refusal still runs hc_combine_norm_q8 on the stored b")
    s.has(tail, "qwen4::hc_combine(r_, fo_, hc_b_ffn_", "and the plain write-back stays the last fallback")
    s.has(tail, "hc_tail_il_ = il + 1;", "a fused tail names the next layer so its norm is skipped")

    # --- the MTP sites: the fused form first at block 40's three write-backs, today's combine behind it.
    mtp = (SRC / "model/mtp.cpp").read_text(encoding="utf-8")
    dstep = slice_fn(mtp, "void Qwen4::draft_step(", "void Qwen4::block_attend(")
    s.eq(dstep.count("qwen4::hc_merge_inject_norm("), 1, "draft_step tries the fused form once, at the FFN write-back")
    s.check("if (hc_raw_ok_ && hc_raw_rows_ == 1)" in dstep, "the FFN write-back asks only on this read's raw rows")
    s.check(dstep.index("qwen4::hc_merge_inject_norm(mtp_x_, fo_, hc_u_") <
            dstep.index("qwen4::hc_combine(mtp_x_, fo_, hc_b_ffn_"),
            "the fused FFN call precedes the stored-b fallback")
    s.has(dstep, "fp(B.nextn_hc_norm)", "the fused FFN write-back runs the head mixer's norm")
    s.has(dstep, "head_normed ? hc_xh_ : nullptr", "the head mixer reads that norm, else computes its own")
    s.check("hc_tail_il_ == n_layer_ && hc_tail_rows_ == 1" in dstep,
            "draft_step reads the FFN norm block_attend's fused write-back already computed")
    s.has(dstep, "ffn_normed ? hc_xh_ : nullptr", "the FFN read skips its norm only on that flag")

    battend = slice_fn(mtp, "void Qwen4::block_attend(", "\n}  // namespace hyper")
    s.eq(battend.count("qwen4::hc_merge_inject_norm("), 2, "both block_attend write-backs try the fused form")
    s.check(battend.index("qwen4::hc_merge_inject_norm(mtp_x_, ao_, hc_u_") <
            battend.index("qwen4::hc_combine(mtp_x_, ao_, hc_b_attn_"),
            "the batched attention fused call precedes its fallback")
    s.check(battend.index("qwen4::hc_merge_inject_norm(row, ao_, hc_u_") <
            battend.index("qwen4::hc_combine(row, ao_, hc_b_attn_"),
            "the cross-sequence fused call precedes its fallback")
    s.has(battend, "hc_tail_il_ = normed ? n_layer_ : -1;", "a fused attention write-back names its norm")
    s.has(battend, "fp(B.hc_ffn_norm)", "both attention sites run the FFN read's norm")

    # --- the liveness rule: only a read whose down product landed in hc_u_ claims its raw rows.
    mix = slice_fn(block, "void Qwen4::hc_mix(", "void Qwen4::quant_xn(")
    s.eq(mix.count("keep_raw();"), 3, "exactly the three reads that write hc_u_ mark their raw rows")
    s.has(mix, "hc_raw_ok_ = false;", "the read clears the claim before it decides its branch")
    for fused_read in ("qwen4::hc_read_fused2(", "qwen4::hc_read_fused(resid"):
        at = mix.index(fused_read)
        s.check("keep_raw();" not in mix[at:mix.index("return;", at)],
                f"{fused_read} folds the down product, so it claims no raw rows")
    s.has(header, "bool hc_raw_ok_ = false;", "the claim is one field the read and the sites share")
    s.has(header, "int hc_raw_rows_ = 0;", "with the row count that made it")
    s.has(header, "int hc_raw_stride_ = 0;", "and the product's stride")

    # --- trait 5 maths unchanged: the weight and the element are the shipped expressions.
    s.has(hc_hpp, "return 2.f / (1.f + expf(-z / (float) hc));",
          "hc_inject_weight is still 2*sigmoid(z/hc)")
    s.has(hc_hpp, "QWEN4_HC_HD inline float hc_apply(float x, float h, float b) { return x + b * h; }",
          "hc_apply is still x + b*h")
    s.has(hc_hpp, "h[c][d] += y[d] * 2*sigmoid(raw[c]/hc)",
          "the header names the reference's one-launch form it follows")
    s.has(hc_hpp, "q4_glue.hpp:37-40", "and where that form lives upstream")

    # --- the arm is registered where every arm must be.
    s.has(defaults, "inline constexpr bool kEnvHcMergeInjectDefault = true;",
          "the compiled default is on, one constant")
    s.has(defaults, "inline std::string default_hc_merge_inject(const Args&)", "the row's reader exists")
    s.has(defaults, '{"hc-merge-inject", default_hc_merge_inject,', "the arm has a --defaults row")
    s.has(defaults, "HYPER_QWEN4_HC_MERGE_INJECT writes the hyper-connection branch",
          "the defaults row says what the arm runs")
    s.has(main_cpp, "HYPER_QWEN4_HC_MERGE_INJECT on: writes the hyper-connection write-back",
          "the arm has a --help line")
    s.has(main_cpp, 'hc_combine_norm_q8\\n"',
          "the help line names the control arm it keeps")

    # --- no other engine learned it.
    for unit in ("qwen35/qwen35.hpp", "flint/flint.hpp", "inkling2/inkling2.hpp"):
        text = (ARCH / unit).read_text(encoding="utf-8")
        s.check("HC_MERGE_INJECT" not in text and "hc_merge_inject" not in text,
                f"{unit} keeps its own write-back")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
