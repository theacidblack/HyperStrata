"""tests/core/qwen4_dmtp_tap_test.py - the DMTP tap capture skeleton (TODO.md R3, slice 2).

Slice 2 is the tap and nothing else: the exact site, a read-only copy kernel, the ring's shape
and gate, and the refusal the missing config earns.  Design:
RAW/ref/qwen4-upstream-2026-12-10/dmtp-tap-slice2-design.md.

The design proved (section 1) that this tree carries no target_layer_ids source: N =
len(target_layer_ids) is read from the drafter's own config.json (dmtp_attach.py:130-134), and
nothing here reads it.  So the honest slice is skeleton plus kernel: the arm refuses by name
once, zero taps are taken, nothing is allocated device-side, and today's bytes are unchanged.
The copy kernel and its site land behind the same gate and stay unreachable until a config
source lands.  FFN twin (:500-501) is not touched.

Source-shape only (no card, no model).  Fails when the arm reader, the gate, the copy kernel,
the site order, the refusal text, the no-alloc rule, the FFN-twin pin or the slice-1 seam goes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"

DMTP_RULE = "inline bool dmtp_tap_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\\0'; }"
DMTP_RULE_SESSION = ("inline bool dmtp_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\\0'; }")


def main() -> int:
    s = Suite("qwen4_dmtp_tap")
    qwen4_hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    qwen4_cpp = (SRC / "model/qwen4.cpp").read_text(encoding="utf-8")
    block = (SRC / "model/block.cpp").read_text(encoding="utf-8")
    kernels_hpp = (SRC / "kernels/misc/kernels.hpp").read_text(encoding="utf-8")
    kernels_cu = (SRC / "kernels/misc/kernels.cu").read_text(encoding="utf-8")
    session = (SRC / "runtime/cli/session.hpp").read_text(encoding="utf-8")

    # --- 1. the arm: HYPER_QWEN4_DMTP, the exact word 1, read once, same rule as session.hpp's.
    s.has(qwen4_hpp, 'std::getenv("HYPER_QWEN4_DMTP")', "the unit reads the arm from HYPER_QWEN4_DMTP")
    s.has(qwen4_hpp, DMTP_RULE, "the unit's reader is exact-1: unset, empty and every other word leave it off")
    s.has(qwen4_hpp, "inline bool dmtp_tap_enabled() {", "the one-read arm reader exists in the unit")
    s.has(qwen4_hpp, "static const bool on = dmtp_tap_armed(std::getenv(\"HYPER_QWEN4_DMTP\"));",
          "the reader caches the word, so the hot round reads a bool")
    s.has(session, DMTP_RULE_SESSION, "slice 1's seam reader keeps the same exact-1 rule: the two cannot drift")
    s.has(session, "const bool dmtp_ask = dmtp_enabled();", "slice 1's seam survives untouched")

    # --- 2. the gate on the site: arm && a target list from load, one cached bool when off.
    s.has(block, "if (qwen4::dmtp_tap_enabled()) dmtp_tap(il, n);",
          "the site is gated on the arm; arm off is one cached bool and no call")
    s.eq(block.count("dmtp_tap("), 1, "exactly one tap call exists in the trunk")

    # --- 3. the site's place: after hc_mix (:469-470), before the branch split (:473), never inside a call.
    attn_hc = block.index("hc_mix(r_, L.attn_norm")
    call_end = block.index("tail_norm ? hc_xh_ : nullptr);", attn_hc)
    tap_at = block.index("dmtp_tap(il, n);")
    dbg_at = block.index('dbg("attn_in", il, xn_, n_embd_);')
    branch_at = block.index("if (B.gdn) {")
    s.check(call_end < tap_at, "the tap sits after the attn hc_mix call returned, never inside it")
    s.check(tap_at < dbg_at < branch_at, "the tap sits before the branch split: xn_ is post-HC-mix, pre-attention")
    site = block[attn_hc:branch_at]
    s.has(site, "tail_norm ? hc_xh_ : nullptr);", "the hc_mix call is intact at the tap's site")
    s.lacks(site, "cudaMemcpy", "the site adds no memcpy: the tap is a kernel, not a copy node")
    s.lacks(site, "cudaStreamSynchronize", "the site adds no sync")
    s.lacks(site, "cudaStreamCreate", "the site adds no stream of its own")

    # --- 4. the FFN twin (:500-501) is NOT tapped.
    ffn_hc = block.index("hc_mix(r_, L.ffn_norm")
    router_at = block.index("if (!batched(L, n)) moe_router", ffn_hc)
    s.lacks(block[ffn_hc:router_at], "dmtp_tap", "the FFN twin's hc_mix is not tapped: one reading, named")
    s.check(ffn_hc > branch_at, "the untouched twin is the second hc_mix, after the branch split")

    # --- 5. the refusal by name, once, naming the missing config and the design.
    tap_body_at = qwen4_cpp.index("void Qwen4::dmtp_tap(int il, int n) {")
    tap_body = qwen4_cpp[tap_body_at:qwen4_cpp.index("\n// One arena.", tap_body_at)]
    s.has(tap_body, "dmtp_targets_ <= 0 || dmtp_tap_ == nullptr || dmtp_slot_.empty()",
          "the gate is arm && a list read at load; with no list it is closed")
    s.has(tap_body, "target_layer_ids list, so the tap is refused and nothing is captured",
          "the refusal names the missing target_layer_ids config")
    s.has(tap_body, "RAW/ref/qwen4-upstream-2026-12-10/dmtp-tap-slice2-design.md section 1",
          "the refusal names the design it follows")
    s.eq(tap_body.count("fprintf(stderr"), 1, "one stderr line, on the refusal only")
    s.has(tap_body, "static const bool told = [] {", "the line is said once, not a layer a token")
    s.has(tap_body, "return;", "the refusal returns before any copy is queued: zero taps")

    # --- 6. alloc verdict: nothing device-side this slice, the exact formula recorded for the config slice.
    s.lacks(qwen4_cpp, "dmtp_tap_ = fbuf", "no allocation: the ring lands with the config source, not now")
    s.lacks(qwen4_cpp, "dmtp_tap_ = (float*)", "no device buffer is handed to the ring this slice")
    s.lacks(tap_body, "fbuf(", "the tap itself allocates nothing")
    s.has(qwen4_cpp, "kDmtpRows * (size_t) dmtp_targets_ * (size_t) n_embd_ * sizeof(float)",
          "the deferred alloc carries its exact sizing formula")
    blk_at = qwen4_cpp.index("if (block_layer_) {")
    formula_at = qwen4_cpp.index("kDmtpRows * (size_t) dmtp_targets_ * (size_t) n_embd_ * sizeof(float)")
    s.check(blk_at < formula_at < qwen4_cpp.index("gdn_step() is handed a gate of 1"),
            "the alloc note sits beside mtp_h_'s block, where the ring will be allocated")
    s.has(qwen4_hpp, "float* dmtp_tap_ = nullptr;", "the ring pointer starts null: arm-off allocates nothing")
    s.has(qwen4_hpp, "int dmtp_rows_ = 0;", "the ring holds zero rows until a list is read")
    s.has(qwen4_hpp, "static constexpr int kDmtpRows = 2048;", "the window is upstream's 2048 rows, not the context")
    s.has(qwen4_hpp, "upstream's kTapRows", "the window names its upstream source")

    # --- 7. no invented config: no layer list, no env-parsed list.
    s.lacks(qwen4_hpp + qwen4_cpp, "0, 10, 20, 30, 39", "the upstream test fixture's layer list is not hardcoded")
    s.lacks(tap_body, "getenv", "no environment-parsed layer list: a guessed list would be a fake tap")
    s.has(tap_body, "if (k < 0) return;", "a layer outside the list taps nothing (the design's slot -1)")

    # --- 8. the copy itself: one read-only kernel beside copy2_kernel, plus its declared launcher.
    s.has(kernels_cu, "__global__ void dmtp_tap_copy_kernel(const float* __restrict__ src, float* __restrict__ dst, "
                       "int width, int rows,",
          "the tap copy is a kernel, not a host memcpy")
    s.has(kernels_cu, "const long long* __restrict__ at, long long pos, int ring) {",
          "the destination row is a device value: a captured group cannot carry a host address")
    s.has(kernels_cu, "const long long row = (at ? *at : pos) + i / width;",
          "the kernel takes the position from the card when at is given")
    s.has(kernels_cu, "dst[(ring > 0 ? row % ring : row) * width + i % width] = src[i];",
          "the kernel copies floats and computes nothing")
    kernel_at = kernels_cu.index("__global__ void dmtp_tap_copy_kernel(")
    copy2_at = kernels_cu.index("__global__ void copy2_kernel(")
    body_open = kernels_cu.index("{", kernel_at)
    kernel_body = kernels_cu[kernel_at:kernels_cu.index("\n}", body_open)]
    s.check(copy2_at < kernel_at and kernel_at - copy2_at < 1600,
            "the kernel sits beside copy2_kernel, the nearest similar copy kernel")
    s.eq(kernel_body.count("dst["), 1, "one write, to the ring only")
    s.eq(kernel_body.count(" = src[i];"), 1, "the only value written is src's byte for byte")
    s.eq(kernel_body.count("src["), 1, "src is read once, on the right of that store: no store can reach it")
    s.has(kernels_cu, "void dmtp_tap_copy(const float* src, float* dst, int width, int rows, const long long* at, "
                      "int64_t pos, int ring,",
          "the launcher is declared and defined")
    s.has(kernels_cu, "if (width <= 0 || rows <= 0) return;", "a zero-row call launches nothing")
    s.has(kernels_cu, "dmtp_tap_copy_kernel<<<grid(size_t(width) * size_t(rows), 256), 256, 0, cs(stream)>>>(",
          "the launch is an ordinary tidy-grid launch on the caller's stream")
    s.has(kernels_hpp, "void dmtp_tap_copy(const float* src, float* dst, int width, int rows, const long long* at, "
                       "int64_t pos, int ring,",
          "the kernel's contract is in the header, where model/ sees it")

    # --- 9. the call: the slot block, the ring row, no sync, no memcpy, the stream it was already on.
    s.has(tap_body, "dmtp_tap_copy(xn_, dmtp_tap_ + (size_t) k * (size_t) kDmtpRows * (size_t) n_embd_,",
          "the destination is the target layer's slot block")
    s.has(tap_body, "recording_ ? at_ : nullptr", "a recorded graph reads the position from the card, like the KV store")
    s.has(tap_body, ", kDmtpRows, st_);", "the copy queues on the call's own stream")
    s.lacks(tap_body, "cudaMemcpy", "no memcpy at the launch site")
    s.lacks(tap_body, "cudaStreamSynchronize", "no sync added: the ring is unread until the request ends")
    s.has(tap_body, "if (n <= 0 || n > kDmtpRows)", "a call past the window is refused, never wrapped")
    s.has(tap_body, "the tap refuses rather than wrap", "the refusal names the rule it keeps")
    s.has(tap_body, "if (rows_of_ != nullptr && n_rows_of_ == n)", "a batched call's rows are checked for one sequence")
    s.has(tap_body, "rows_of_[r].seq != rows_of_[0].seq", "a call spanning sequences taps nothing: one ring a runner")

    # --- 10. the members and the hook are declared where the design put them.
    s.has(qwen4_hpp, "void dmtp_tap(int il, int n);", "the tap is a unit method, declared beside mtp_input()")
    s.has(qwen4_hpp, "int dmtp_targets_ = 0;", "N is a member: 0 until the config names its layers")
    s.has(qwen4_hpp, "std::vector<int> dmtp_slot_;", "the slot map is a member, filled from the config at load")
    s.has(qwen4_hpp, "Never a hardcoded layer list", "the header states the rule the slice keeps")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
