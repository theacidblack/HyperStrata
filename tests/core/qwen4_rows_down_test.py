"""tests/core/qwen4_rows_down_test.py - the F2 rows-down kernel slice: shape, arm, refusals, switch wiring.

RAW/ref/qwen4-upstream-2026-12-10/fused-down-f2-design.md section 3 names the slice: kernel
native_mmvq_rows_down_kernel beside the planned-down twins, a wrapper beside native_mmvq_down_planned,
the arm HYPER_QWEN4_ROWS_DOWN exact "1" off, and the identity gate mmvq_rows_down_parity_test.cu. The
switch is wired in rows.cpp at both down sites on the F3-S4 taken leg: the arm, then the taken leg, then
the wrapper's preconditions; any refusal or arm-off keeps today's two mmq_->mul statements byte for byte.

This test fails when:
  - the kernel, the launcher or the wrapper loses its name or its planned-down body fragments;
  - the GEMV body stops being the twin's verbatim (a changed dot/load/warp-sum expression);
  - the plan word stops being counts(4)|start|src|dst|id, one entry a row, sourced by src[e]/dst[e];
  - the arm stops being exact "1", cached once, or off;
  - a refusal by name is dropped (type, experts, cap, entries, baked row cap);
  - rows.cpp loses a rows-down site, the arm>taken>cap gate order, or a down mmq_->mul fallback;
  - the PF fused-IQ block's up_mul is touched, or the parity test stops asserting bit-equal rows and skip 77.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"
KERNELS = SRC / "kernels/native"
PARITY = DEV / "tests/engines/qwen4/kernels/mmvq_rows_down_parity_test.cu"


def main() -> int:
    s = Suite("qwen4_rows_down")
    hpp = (KERNELS / "native_mmvq.hpp").read_text(encoding="utf-8")
    cu = (KERNELS / "native_mmvq.cu").read_text(encoding="utf-8").replace("\r\n", "\n")
    rows = (SRC / "runtime/engine/experts/rows.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")

    # --- 1. header: the wrapper, the plan word and the arm reader exist with the design's shape.
    s.has(hpp, "constexpr int kMmvqRowsDownRowsMax = 256;",
          "the baked cap is one constant, the widest ladder threshold a class run can name")
    s.has(hpp, "struct MmvqRowsDown {", "the rows-down plan is one struct")
    for field, why in (
        ("const int32_t* plan;", "the plan is a device pointer, never a host array"),
        ("const void* const* table;", "the expert weight comes from a device table"),
        ("int experts;", "grid.y is the class run's experts"),
        ("int max_rows;", "the widest expert is host-known before the launch, so the cap refuses by name"),
        ("std::size_t w_offset;", "the down offset in the slot (L.gu2())"),
    ):
        s.has(hpp, field, why)
    s.has(hpp, "bool native_mmvq_rows_down_armed();", "the arm has one reader")
    s.has(hpp, "bool native_mmvq_rows_down(int ggml_type, const MmvqRowsDown& rows, int n_in, int n_out, void* stream);",
          "the wrapper mirrors native_mmvq_down_planned's signature")
    s.has(hpp, "Wired in\n// rows.cpp at both down sites on the F3-S4 taken leg",
          "the header names the switch, the arm and the byte-for-byte fallback")
    s.has(hpp, '"a run wider than the baked cap"', "the refusal list quotes the design's cap wording")

    # --- 2. the kernel: named beside the twin, a block band over n_out and one expert a grid.y slice.
    s.has(cu, "__global__ void native_mmvq_rows_down_kernel(MmvqRowsDown rows, int n_in, int n_out) {",
          "the kernel is named in the design's file")
    s.has(cu, "constexpr int kMmvqRowsDownChunk = kMmvqPlannedDownGroupMax;",
          "the register chunk is the twin's entries budget")
    s.has(cu, "const int row0 = ROWS * int(blockIdx.x);", "a block is a band over the output rows")
    s.has(cu, "const int g = int(blockIdx.y);", "grid.y is one expert of the run")
    s.has(cu, "const int32_t* start = rows.plan + 4;", "counts(4) then start[experts+1] is the plan's head")
    s.has(cu, "const int src_off = 4 + (rows.experts + 1);", "an entry's activation row is src[e]")
    s.has(cu, "const int dst_off = src_off + rows.cap;", "an entry's destination place is dst[e], cap apart")
    s.has(cu, "const int id_off = dst_off + rows.cap;", "the expert id table sits past dst[cap]")
    s.has(cu, "const int g0 = start[g];", "each expert's run is start[g]..start[g+1], never a padded tile")
    s.has(cu, "for (int off = 0; off < total; off += kMmvqRowsDownChunk) {",
          "a run wider than the register chunk walks its own rows, and never a padded tile")
    s.has(cu, "if (total < 1 || total > kMmvqRowsDownRowsMax) return;", "a run past the baked cap is skipped")
    s.has(cu, "std::size_t(rows.plan[src_off + g0 + off + ee]) * rows.x_stride",
          "the activation row is sourced by src[e], never a base plus an ordinal")
    s.has(cu, "std::size_t(rows.plan[dst_off + g0 + off + ee]) * rows.y_stride",
          "the destination is dst[e], so a gapped place lands on the right row")
    s.has(cu, "void launch_rows_down(const MmvqRowsDown& rows, int n_in, int n_out, cudaStream_t s) {",
          "the launcher is one function, beside the twin's")
    s.has(cu, "native_mmvq_rows_down_kernel<F, ROWS, 1><<<grid, threads, 0, s>>>(rows, n_in, n_out);",
          "the launch mirrors the twin's shapes")

    # --- 3. the GEMV body is the planned-down twin's verbatim: same fragments, same sums, same writes.
    body_lines = (
        "const int blocks_per_row = n_in / F::DIV;",
        "for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {",
        "const int kby = kbx * F::KBY;",
        "const int kqs = F::kqs(tid);",
        "const auto wv = B6X<F>::wload(w + block, kqs);",
        "for (int ee = 0; ee < nent; ++ee) tmp[ee][i] += B6X<F>::dot(wv, xv[ee]);",
        "const auto wv = F::load(w + block, kqs);",
        "for (int ee = 0; ee < nent; ++ee) tmp[ee][i] += F::apply(wv, xs[ee] + kby, kqs);",
        "tmp[ee][i] += partial[l][ee][i][threadIdx.x];",
        "tmp[ee][i] = warp_sum(tmp[ee][i]);",
        "if (threadIdx.x == i && row0 + i < n_out) ys[ee][row0 + i] = tmp[ee][i];",
    )
    twin = cu[cu.find("template<typename F, int ROWS, int W>\n__launch_bounds__(W * WARP, (ROWS <= 2 ? 4 : 1))"):
              cu.find("template<typename F>\nvoid launch_slots_planned_down(")]
    mine = cu[cu.find("__global__ void native_mmvq_rows_down_kernel"):
              cu.find("template<typename F>\nvoid launch_rows_down(")]
    for line in body_lines:
        s.has(twin, line, f"the twin still carries the body line: {line[:48]}")
        s.has(mine, line, f"rows-down copies the body line verbatim: {line[:48]}")

    # --- 4. the arm: exact "1", read once, off; the wrapper is dead until the switch.
    s.has(cu, "bool native_mmvq_rows_down_armed() {", "the reader is one function")
    s.has(cu, 'const char* v = std::getenv("HYPER_QWEN4_ROWS_DOWN");',
          "the variable is read in one place")
    s.has(cu, "return v != nullptr && v[0] == '1' && v[1] == '\\0';",
          "only the exact word 1 arms it; unset, empty and 0 leave it off")
    s.has(cu, "// F2 rows-down: DEAD until the rows.cpp switch",
          "the wrapper says it is dead until the rows.cpp switch")

    # --- 5. refusals by name, mirroring planned-down plus the design's two-type list and baked cap.
    wrap_at = cu.find("bool native_mmvq_rows_down(int ggml_type")
    s.check(wrap_at > 0, "the wrapper is in native_mmvq.cu")
    wrap = cu[wrap_at:wrap_at + 2000]
    s.has(wrap, "if (ggml_type != 13 && ggml_type != 23) return false;",
          "only Q5_K and IQ4_XS have a rows-down kernel, as the design names them")
    s.has(wrap, "if (rows.experts < 1 || rows.experts > kMmvqPlannedGroupsMax) {",
          "experts outside 1..16 refuse")
    s.has(wrap, "if (rows.cap < 1) {", "a plan with no capacity refuses")
    s.has(wrap, "if (rows.entries < rows.experts || rows.entries > rows.cap) {",
          "entries outside experts..cap refuse (the plan is one word an entry)")
    s.has(wrap, "if (rows.max_rows < 1 || rows.max_rows > kMmvqRowsDownRowsMax) {",
          "a run wider than the baked cap refuses")
    s.has(wrap, '"native_mmvq_rows_down: run of %d rows exceeds the baked cap %d (or is unknown)\\n"',
          "the cap refusal names itself")

    # --- 6. the switch: both down sites behind the arm and the F3-S4 taken leg, today's mul as the fallback.
    s.eq(rows.count("native_mmvq_rows_down("), 2, "both down sites try the rows-down launch")
    s.eq(rows.count("native_mmvq_rows_down_armed()"), 1, "the one arm reader gates the switch")
    s.has(rows, "native_mmvq_rows_down_armed() && gg_take", "the arm is read before the taken leg")
    arm_at = rows.find("native_mmvq_rows_down_armed()")
    take_at = rows.find("gg_take", arm_at)
    pre_at = rows.find("loc.off >= 0", arm_at)
    s.check(0 <= arm_at < take_at < pre_at, "the gate runs arm > taken leg > the launch preconditions")
    s.eq(rows.count("mmq_->mul("), 5, "the five projections stand, both down fallbacks included")
    s.has(rows, "mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_, d_cb + (size_t) r.c * cb_row + r.j,",
          "the cached down fallback is today's mmq_->mul, byte for byte")
    s.has(rows, "mmq_->mul(stage_base() + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_, n_embd_,",
          "the staged down fallback is today's mmq_->mul, byte for byte")
    s.has(rows, "mmq_->mul(w + L.gu_bytes, ut, ff, n_embd_, stride, m, mqu_, bounds, iota_, rg, most, gu_ + ff, ff2, st_);",
          "the PF fused-IQ block's up_mul is untouched")
    # the builder lays the same word the kernel reads, and the destinations come from d_place device-side.
    s.has(rows, "int32_t* start = p + 4;", "the builder writes counts(4) then start[experts+1]")
    s.has(rows, "int32_t* src = start + experts + 1;", "then src[entries]")
    s.has(rows, "int32_t* dst = src + entries;", "then dst[entries]")
    s.has(rows, "int32_t* id = dst + entries;", "then id[experts]")
    s.has(rows, "start[g] = acc;", "each expert's run start is its exact cumulative count")
    s.has(rows, "src[e] = src_first + e;", "an entry's activation row is src[e], never a padded base")
    s.eq(rows.count('"rows down dst"'), 2, "each down site copies d_place device-side, with no new D2H")
    s.has(rows, 'cudaMemcpyDeviceToDevice, cs(st_)), "rows down dst");',
          "the destination places are a D2D copy of d_place")
    s.has(rows, "kernels::native_quantize_q8_1(hx_, q8_,", "the cached activation gets the native Q8_1 image on the leg")
    s.has(rows, "kernels::native_quantize_q8_1(hx_ + (std::size_t) r0 * ff, q8_,",
          "the staged activation gets it too")

    # --- 7. the parity gate exists and pins what the design's identity (a) asks.
    s.check(PARITY.exists(), "the hardware parity test ships in the kernels folder")
    if PARITY.exists():
        p = PARITY.read_text(encoding="utf-8")
        s.has(p, "return 77;", "the test skips 77 when there is no card")
        s.has(p, "hyper::kernels::native_q5_k_mmvq(", "the reference is native_q5_k_mmvq")
        s.has(p, "std::memcmp(&want[(std::size_t) r * kNout], &got[(std::size_t) r * kNout],",
              "each row is compared bit for bit")
        s.has(p, "constexpr int kCounts[kExperts] = {3, 5, 9};   // 9 > the planned-down group cap of 8",
              "the named case proves a group wider than 8")
        s.has(p, "kMaxRows = 9;", "the padded-tile case is the widest expert (r.most)")
        s.has(p, "experts 0 and 1 share matrix 0", "the shared-weight distinct-row case is present")
        s.has(p, "refusal: run exceeds the baked row cap", "the baked-cap refusal is pinned")

    # --- 8. the arm is named where the user reads it: the compiled constant, the --defaults row and --help.
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8").replace("\r\n", "\n")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")
    s.has(defaults, "inline constexpr bool kEnvRowsDownDefault = false;",
          "the compiled default is one constant, off")
    s.eq(defaults.count('{"rows-down", default_rows_down,'), 1, "the row is in the one table, once")
    s.has(defaults, "HYPER_QWEN4_ROWS_DOWN=1 arms the F2 rows-down down GEMM",
          "the row names the arm and what it does")
    s.has(main_cpp, "HYPER_QWEN4_ROWS_DOWN", "--help names the variable")

    # --- 9. the S10 q8_1 epilogue arm is named where the user reads it, by the same rule (its own constant,
    #        one --defaults row, one --help block); it lands just after rows-down and touches no other arm.
    s.has(defaults, "inline constexpr bool kEnvQ81EpilogueDefault = false;",
          "the q8_1 epilogue default is one constant, off")
    s.eq(defaults.count('{"q81-epilogue", default_q81_epilogue,'), 1, "the q8_1 epilogue row is in the one table, once")
    s.has(defaults, "HYPER_QWEN4_Q81_EPILOGUE=1 runs the routed MoE act and its Q8_1 image",
          "the row names the arm and what it does")
    s.has(main_cpp, "HYPER_QWEN4_Q81_EPILOGUE", "--help names the q8_1 epilogue variable")

    # --- 9b. the C-1 capture probe arm is named the same way (its own constant, one --defaults row, one
    #         --help block); it lands just after the q8_1 epilogue row and touches no other arm.
    s.has(defaults, "inline constexpr bool kEnvCaptureProbeDefault = false;",
          "the capture probe default is one constant, off")
    s.eq(defaults.count('{"capture-probe", default_capture_probe,'), 1,
         "the capture probe row is in the one table, once")
    s.has(defaults, "HYPER_QWEN4_CAPTURE_PROBE=1 arms the C-1 capture legality probe",
          "the row names the arm and what it does")
    s.has(main_cpp, "HYPER_QWEN4_CAPTURE_PROBE", "--help names the capture probe variable")
    s.has(main_cpp, "off: =1 arms the C-1 capture legality probe",
          "--help prints off: and the exact =1 wording the probe reads")

    # --- 10. S10 sites 2-4 (q81-epilogue-s10-design.md section 3): the fused call and the one gate at
    #         all four routed MoE sites, site 1 included and unchanged; sites 2-4 keep today's
    #         act + quantize pair byte for byte as the unset/GELU/non-32 fallback.
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")
    s.eq(moe.count("kernels::experts_act_q8_1("), 4,
         "the fused act + Q8_1 call is at every routed MoE site: 1 eager, 2 cached, 3 split, 4 card-pre")
    gate = "const bool q81_epi = q81_epilogue_arm() && !gelu_ && n_ff_exp_ % 32 == 0;"
    s.eq(moe.count(gate), 4,
         "each site is gated on its own: the arm on, a SwiGLU layer and a width of whole 32-value blocks")
    for act, quant, n, why in (
        ("experts_act(g_, h_, n_ff_exp_, m, limit, &es);",
         "kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, m, st_);", 1, "site 2 cached"),
        ("experts_act(g_split_, act, n_ff_exp_, n_split, limit, &es);",
         "kernels::native_quantize_q8_1(act, q8_split_, n_ff_exp_, n_split, st_);", 1, "site 3 split"),
        ("experts_act(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], &es);",
         "kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);", 2, "site 4 card-pre (and site 1)"),
    ):
        s.eq(moe.count(act), n, f"{why}: the fallback act call survives byte for byte")
        s.eq(moe.count(quant), n, f"{why}: the fallback quantize call survives byte for byte")
    s.eq(moe.count("kernels::experts_act_q8_1(g_, nullptr, q8_, n_ff_exp_, rr, clamp_exp_[(size_t) il], es, false, st_);"), 2,
         "site 1's eager fused call is unchanged (site 4 carries the same line)")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
