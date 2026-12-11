"""tests/core/qwen4_gpu_group_test.py - F3 S1+S2+S3+S4: shadows observe; S3 switches compaction and the plan; S4 takes the switch early.

RAW/ref/qwen4-upstream-2026-12-10/gpu-grouping-f3-design.md section 2 (K1, K2, K3) and section 4 (S1, S2, S3):
moe_route_hist() counts the device-resident routed picks on the card (shared-memory histogram, one block a
256 picks), moe_route_groups() (K2, one block) replicates build_groups/bounds/cb/tb/rel/most from those
device counts, the host counts and groups again, and the two are compared.  S1+S2 observe only, in the C-2a
parity shape.  S3: when the arm is on, K2 ran, this call's compare moved no mismatch word and tab_card holds,
moe_rows_table (K3, reused verbatim) is fed the shadow's device first[] and the tab_card launches read the
shadow bounds/rel/cb/tb, so the host first[] staging and both host plan H2Ds die for that leg only.  The host
grouping loops still run every call (the compare's oracle; S4's fallback source); any gate failing keeps
today's host path, uploads included.  S4: at the router fence, when the arm is on, K2 ran, tab_card holds
and the tiny fetched shadow plan is clean (err 0, counts summing to rr, scalars consistent - design
section 3's eligibility, checked before any host loop or launch), that fetch's wait replaces the fence
drain and the host count/build/assign/cb loops and rel fill are skipped for that leg, the host arrays
the launches read being materialized from the fetched copies; the full compare runs only on unswitched
legs, where the S3 gate stands verbatim.  Any fetch refusal is today's host path, fence included.

This test fails when:
  - the K1 kernel loses its shared histogram, its atomics, its zeroing or its out-of-range err word, or the
    >256-expert global-atomic fallback, or K2 loses its one-block shape, its build_groups/cb/tb order, its
    per-expert first offsets or its most[seg][class] writes, or stops refusing past 1024 experts;
  - the arm stops being exact-"1", off by default, or cached in one static read;
  - the shadow launches leave their slot (after route_card() put the picks on the card, before the ids D2H;
    S2 only on the tab_card path) or the compare leaves its slot (after the host grouping built its plan,
    the first place the host arrays exist);
  - the mismatch counter or the one-line-a-process stderr report goes, the first-mismatch line stops naming
    its field (count, group, first, bounds, cb, tb, rel, most, ...), or the compare starts writing the host
    plan it reads;
  - an arm-off branch stops returning before any allocation, upload or launch (off must launch nothing);
  - the host grouping path (tab_card gate, ids D2H, count_routed_ids, build_groups/assign, cb/tb walks,
    moe_rows_table) is edited around it;
  - the S3 switch loses its gate order (arm, K2 ran, counter-clean this call, tab_card), its K3 call on the
    shadow d_first, its plan repoint to the shadow buffers, or the dead uploads (host first[] staging and
    both tab_card plan H2Ds) stop dying only on the switched leg - fallback must keep every one of them;
  - the S4 early gate loses its order (arm, shadow, K2 ran, tab_card, then the fetch - off short-circuits
    before any fetch), the fetch loses its wait, its counts/err/scalars/group/bounds/cb copies or
    its err/sum/scalars refusals, or it starts launching;
  - the overlapped issue leaves its slot (router fence, before moe_shared, switched leg only), waits the
    wrong event/stream, copies to pageable instead of pinned, or the finish waits before materialization
    or loses the not-issued sync fallback verbatim (arm off = today);
  - a dead host statement (count_routed_ids, build_groups, assign_group_rows, the tb/first writes, the
    rel fill, the cb walk) stops dying only on the taken leg, the fence drain stops being the taken leg's
    only gated wait, the compare gains a host oracle on the taken leg, or the fetched materialization
    (count_, group_, bounds, cb, round_row_, rg, the use_/prompt_use_ folds) goes;
  - the partner hint stops landing after the launches are queued and before buffer reuse;
  - --help, --defaults or the compiled default lose the arm.

Source-shape test, no card and no model.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_gpu_group")
    rows = (SRC / "runtime/engine/experts/rows.cpp").read_text(encoding="utf-8")
    kern = (SRC / "kernels/misc/kernels.cu").read_text(encoding="utf-8")
    kern_h = (SRC / "kernels/misc/kernels.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    def at(text: str, part: str) -> int:
        return text.find(part)

    # --- 1. K1: shared-memory histogram atomics, zeroed by the call, err word, global fallback past 256.
    s.has(kern_h, "void moe_route_hist(const int32_t* ids, int rr, int n_expert, int32_t* count, int32_t* err, void* stream);",
          "the header declares the hist launch beside moe_rows_table")
    s.eq(kern.count("__global__ void moe_route_hist_kernel("), 1, "one shared-hist kernel")
    s.eq(kern.count("__global__ void moe_route_hist_global_kernel("), 1, "one global-atomic fallback kernel")
    s.has(kern, "    __shared__ int hist[256];", "the shared histogram is the design's 256")
    s.has(kern, "if (e >= 0 && e < n_expert) atomicAdd(&hist[e], 1);",
          "in-range picks atomic into the shared hist")
    s.has(kern, "atomicAdd(&count[threadIdx.x], hist[threadIdx.x])",
          "block end folds the shared hist into count")
    s.eq(kern.count("atomicAdd(&count[e], 1)"), 1, "the >256 fallback atomics straight into count, a pick")
    s.eq(kern.count("atomicExch(err, 1)"), 2, "an out-of-range id sets the err word on both arms")
    s.has(kern, "    cudaMemsetAsync(count, 0, (size_t) n_expert * sizeof(int32_t), cs(stream));",
          "the call zeroes count on the stream, so blocks only add")
    s.has(kern, "        moe_route_hist_kernel<<<grid(rr, 256), 256, 0, cs(stream)>>>",
          "one block a 256 picks on the shared arm")
    s.has(kern, "    if (n_expert <= 256)", "the shared arm is taken only where its table holds the range")
    s.check(at(kern, "void moe_rows_table(") < at(kern, "__global__ void moe_route_hist_kernel(")
            < at(kern, "void route_rows("),
            "K1 sits beside moe_rows_table, before route_rows")

    # --- 2. the arm: one variable, one read, exact "1", cached.
    s.eq(rows.count('std::getenv("HYPER_QWEN4_GPU_GROUP")'), 1,
         "the variable is read once, in the reader")
    s.has(rows, "inline bool gpu_group_env(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\\0'; }",
          "the reader takes the exact word 1, so unset, empty and 0 leave it off")
    s.has(rows, '    static const bool on = gpu_group_env(std::getenv("HYPER_QWEN4_GPU_GROUP"));',
          "the value is cached in a static, so no launch path ever calls getenv")
    s.eq(rows.count("gpu_group_on()"), 7,
         "the cached bool is asked by its definition, the two launch gates (hist, offsets), the fetch-issue helper and site, the S4 early gate and the S3 switch gate")

    # --- 3. arm off launches nothing: the gate is the launch helper's first statement, before the scratch
    #        allocation and before the one moe_route_hist call.
    s.eq(rows.count("    moe_route_hist(ids, rr, n_expert, sh->d_count, sh->d_err, stream);"), 1,
         "rows.cpp has the one shadow launch statement, in its helper")
    gate = at(rows, "    if (!gpu_group_on()) return nullptr;   // the arm's branch: no allocation, no launch")
    launch = at(rows, "    moe_route_hist(ids, rr, n_expert, sh->d_count, sh->d_err, stream);")
    alloc = at(rows, "    GpuGroupShadow* sh = gpu_group_shadow_scratch(n_expert);")
    s.check(gate > 0, "the launch helper's gate is its first statement and says so")
    s.check(0 < gate < alloc < launch,
            "off returns before the scratch is allocated and before anything launches")
    s.check(at(rows, "void gpu_group_hist_launch(") < gate < launch,
            "the gate stands inside the launch helper, between its head and its launch")

    # --- 4. shadow call order: after the picks are on the card, before they cross to the host; the compare
    #        after the host counts exist.
    route = at(rows, "    const bool on_card = route_card(il, n, d_ids_, d_wts_);")
    shadow = at(rows, "    GpuGroupShadow* gg_shadow = on_card ? gpu_group_hist_launch(d_ids_, rr, n_expert_, st_) : nullptr;")
    d2h = at(rows, "        copy2(d_ids_, h_ids_, rr, nullptr, nullptr, 0, st_);")
    counted = at(rows, "        count_routed_ids(ids_.data(), rr, n_expert_, count_.data(),")
    grouped = at(rows, "        qwen4::build_groups(group_, n_cached, n_expert_, count_.data(),")
    cbd = at(rows, "            b[n_chan] = at;")
    compared = at(rows, "        gpu_group_hist_compare(gg_shadow, count_.data(), group_.data(), n_cached, n_group, first_.data(), bounds,")
    planned = at(rows, "        ck(cudaMemcpyAsync(tab_ + plan, h_tab_ + plan, plan_len * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),")
    s.check(0 < route < shadow < d2h,
            "the hist launches after ids are on the card and before the host D2H")
    s.check(counted < grouped < compared and cbd < compared < planned,
            "the compare runs only after the host counts, grouping and cb exist, and before the plan crosses")
    s.has(rows, "    if (gg_shadow != nullptr && !gg_take)   // F3 S1+S2 shadow compare (its counter delta gates the S3 switch below)",
          "the compare is skipped whole when nothing launched (arm off included) and on the S4 taken leg (no host oracle there)")

    # --- 5. compare + counter: one stream wait, the small copy back, word-for-word, counter and one line.
    s.has(rows, 'std::atomic<long long> g_gpu_group_mismatch{0};', "the mismatch counter is one process word")
    s.has(rows, "    const long long total = g_gpu_group_mismatch.fetch_add(bad) + bad;",
          "every differing word is counted")
    compare = rows[at(rows, "void gpu_group_hist_compare("):]
    compare = compare[:compare.find("// F3 S4, the tiny fetch")]
    s.has(compare, '    ck(cudaStreamSynchronize(cs(stream)), "gpu group hist");',
          "the shadow takes one stream wait to read its counts (C-2a's shape)")
    s.has(compare, "cudaMemcpy(sh->h_count.data(), sh->d_count, (size_t) n_expert * sizeof(int32_t), cudaMemcpyDeviceToHost)",
          "the counts come back with one small copy")
    s.has(compare, "        if (sh->h_count[(size_t) e] == host_count[e]) continue;",
          "the compare is word-for-word against the host counts")
    s.eq(compare.count("std::fprintf(stderr,"), 1, "one stderr line in the compare, the first-mismatch report")
    s.has(compare, "    static bool said = false;   // one line a process: a mismatch is a finding, not a per-layer log (C-2a)",
          "the line prints once a process")
    s.has(compare, "the host counts stay the grouping's counts", "the line says the host path is untouched")
    s.lacks(compare, "host_count[(size_t) e] =", "the compare never writes the host counts it reads")
    s.lacks(compare, "moe_route_hist(", "the compare launches nothing")

    # --- 6. scratch: the design's new d_count[256] floor, one err word, owned in rows.cpp (no reuse named).
    s.has(rows, "    static thread_local GpuGroupShadow t;",
          "the scratch is thread_local, allocated once on the first armed call")
    s.has(rows, "    const int cap = std::max(n_expert, 256);   // the design's d_count[256] floor, grown only past it",
          "the device scratch is at least the design's 256 experts")
    s.has(rows, "cudaMalloc(&p, (size_t) cap * sizeof(int32_t)) == cudaSuccess &&",
          "one small count allocation")
    s.has(rows, "cudaMalloc(&e, sizeof(int32_t)) == cudaSuccess;", "one err-word allocation beside it")

    # --- 7. fallback intact: the host grouping statements around the shadow are byte-identical.
    for stmt, why in (
        ("    const bool tab_card = on_card && n > 16 && !spare;", "the tab_card gate is unchanged"),
        ("        copy2(d_ids_, h_ids_, rr, nullptr, nullptr, 0, st_);", "the ids D2H is unchanged"),
        ("        count_routed_ids(ids_.data(), rr, n_expert_, count_.data(),",
         "the host count head is unchanged, in the fallback else"),
        ("            moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, d_first_,",
         "the device row table still launches from the host plan (the S3 fallback branch)"),
    ):
        s.eq(rows.count(stmt), 1, f"{why}: exactly one copy, unchanged")
    s.eq(rows.count("qwen4::build_groups(group_, n_cached, n_expert_, count_.data(),"), 1,
         "the host group builder still groups from the host counts")
    s.eq(rows.count("        int at = qwen4::assign_group_rows(group_.data(), 0, n_cached, count_.data(), bounds, first_.data(), 0);"), 1,
         "the host bounds/first assign is unchanged, in the fallback else")
    s.eq(rows.count("            int32_t* b = cb + (size_t) c * cb_row;"), 1, "the host cb walk is unchanged, in the !gg_take guard")
    s.eq(rows.count("                    int32_t* ta = tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);"), 1,
         "the host tb walk is unchanged, in the fallback else")

    # --- 8. registration: compiled default, --defaults row, --help line.
    s.has(defaults, "inline constexpr bool kEnvGpuGroupDefault = false;",
          "the compiled default is one constant, off")
    s.has(defaults, "inline std::string default_gpu_group(const Args&) {", "the --defaults row has a reader")
    s.has(defaults, 'static_assert(!kEnvGpuGroupDefault, "the gpu group hist shadow is off by default");',
          "the row refuses to print a default the arm does not have")
    s.has(defaults, "    return default_on_off(kEnvGpuGroupDefault);",
          "the row prints the compiled default, not the shell's variable")
    s.eq(defaults.count('{"gpu-group", default_gpu_group,'), 1, "the row is in the one table, once")
    s.has(defaults, "HYPER_QWEN4_GPU_GROUP=1 runs the F3 S1 GPU histogram shadow",
          "the row names the arm and the slice")
    s.has(main_cpp, "HYPER_QWEN4_GPU_GROUP", "--help names the variable")
    s.has(main_cpp, "off: =1 runs the F3 S1 GPU histogram shadow", "--help prints the arm with its compiled default")
    s.has(main_cpp, "counts still group and no launch moves (default off)",
          "--help says the shadow moves no launch")

    # --- 9. S2: K2 one-block classify/prefix replicating build_groups/bounds/rel/cb/tb/most into shadow buffers.
    s.has(kern_h, "void moe_route_groups(const int32_t* count, int n_expert, const int32_t* chan, int n_chan, const int32_t* ahead,",
          "the header declares the offsets launch beside moe_route_hist")
    s.eq(kern.count("__global__ void moe_route_groups_kernel("), 1, "one K2 kernel")
    s.eq(kern.count("void moe_route_groups(const int32_t* count, int n_expert,"), 1, "one K2 launch wrapper")
    s.has(kern, "moe_route_groups_kernel<<<1, 1, 0, cs(stream)>>>", "K2 is one block on the caller's stream")
    s.check(at(kern, "void moe_route_hist(") < at(kern, "__global__ void moe_route_groups_kernel(")
            < at(kern, "void route_rows("),
            "K2 sits beside K1, before route_rows")
    s.has(kern, "    if (count == nullptr || n_expert <= 0 || n_expert > 1024 || group == nullptr || first == nullptr ||",
          "the K2 wrapper refuses past the row table's 1024-expert cap")
    k2 = kern[at(kern, "__global__ void moe_route_groups_kernel("):]
    k2 = k2[:k2.find("void route_rows(")]
    s.has(k2, "moe_group_class_of(count[e], thresh, n_thresh) == c", "cached groups: class, then chan order")
    s.has(k2, "if (e >= 0 && e < n_expert && !on_cpu[e])", "then the ahead set, CPU experts excluded")
    s.has(k2, "if (count[e] > 0 && !slot_present[e] && !sent[e] && !on_cpu[e])", "then the tail in id order")
    s.has(k2, "bounds[g] = at;", "the bounds prefix assign")
    s.has(k2, "first[e] = at;", "the per-expert first offset assign")
    s.has(k2, "tb[ta + j] = at;", "the tb first rows")
    s.has(k2, "tb[tr + j] = at - round_row[r];", "the tb rel rows")
    s.has(k2, "rel[idx] = bounds[g] - bounds[round_b[r]];", "the rel table of a one-class round")
    s.check(at(k2, "int atc = 0;") < at(k2, "int32_t* b = cb + c * cb_row;"),
            "cb's running row starts before the class walk")
    s.has(k2, "b[n_chan] = atc;", "each cb class row ends at the running row (atc carries across classes)")
    s.has(k2, "most[sg * classes + moe_group_class_of(rows, thresh, n_thresh)]", "widest rows a segment a class")
    s.has(k2, "scalars[0] = n_cached;", "the scalars word carries n_cached")
    s.has(k2, "scalars[1] = n_group;", "the scalars word carries n_group")

    # --- 10. S2 launch slot + arm-off zero: after the hist in the same on-card block, tab_card only, gate first.
    offsets_call = at(rows, "        gpu_group_offsets_launch(gg_shadow, L, ahead, staged_tiles_.data(), (int) staged_tiles_.size(),")
    s.check(0 < shadow < offsets_call < d2h,
            "the S2 launch follows the hist launch and precedes the ids D2H, on the same stream")
    s.has(rows, "    if (gg_shadow != nullptr && tab_card)   // F3 S2 shadow (observe only; tab_card excludes spare, so on_cpu is 0)",
          "S2 launches only on the tab_card eligibility (spare out, on_cpu 0)")
    s.eq(rows.count("    moe_route_groups(sh->d_count, n_expert, sh->d_chan, n_chan, sh->d_ahead, n_ahead, sh->d_sent, sh->d_oncpu,"), 1,
         "rows.cpp has the one K2 launch statement, in its helper")
    off = rows[at(rows, "void gpu_group_offsets_launch("):]
    off = off[:off.find("// After the host grouping")]
    s.check(0 < at(off, "    if (!gpu_group_on()) return;   // the arm's branch: no allocation, no upload, no launch")
            < at(off, "cudaMemcpyAsync") < at(off, "moe_route_groups(sh->d_count"),
            "arm off returns from the S2 helper's first statement, before any upload or the K2 launch")
    s.has(rows, "    sh->s2_on = false;   // this call's offsets shadow arms only at the S2 launch below (tab_card path)",
          "the hist launch disarms S2 for the call, so a stale flag can never compare")

    # --- 11. S2 scratch: same thread_local struct, outputs + inputs + copy-backs, tb sized for n_tile <= 8.
    for buf in ("d_group", "d_first", "d_bounds", "d_cb", "d_tb", "d_rel", "d_most", "d_scalars",
                "d_chan", "d_ahead", "d_sent", "d_oncpu", "d_slotp", "d_segst", "d_thresh", "d_sthresh"):
        s.has(rows, f"    int32_t* {buf} = nullptr;", f"the shadow scratch owns {buf}")
    s.has(rows, "    const int tb_cap = 16 * (2 * cap + 2) + 4 * cap + 16;",
          "tb is sized once for the widest staged ladder, so S2 never reallocates under the hist")
    s.has(rows, "    std::vector<int32_t> seg_starts;   ///< host copy of the segment starts the S2 launch uploaded",
          "the segment starts are kept host-side for the most oracle")

    # --- 12. S2 compare fields: same counter and one line, now naming its first field; host plan read-only.
    s.has(compare, "if (sh->s2_on && host_group != nullptr", "the offsets compare runs only when S2 launched")
    for field in ("n_cached", "n_group", "group", "first", "bounds", "cb", "tb", "rel", "most"):
        s.has(compare, f'cmp("{field}"', f"the compare checks {field} against the host output")
    s.has(compare, "sh->h_first.data(), sh->d_first", "the per-expert offsets come back for the compare")
    s.has(compare, "sh->h_most.data(), sh->d_most", "most[seg][class] comes back for the compare")
    s.eq(compare.count("g_gpu_group_mismatch.fetch_add(bad)"), 1, "S2 mismatches count on the S1 counter")
    s.has(compare, '"hyper: qwen4: gpu group shadow: %d word(s) differ at layer %d (first field %s index %d: "',
          "the one line names the first mismatching field")
    s.lacks(compare, "host_first[e] =", "the compare never writes the host first offsets it reads")
    s.lacks(compare, "host_bounds[g] =", "the compare never writes the host bounds it reads")

    # --- 13. S3: the compaction switch.  Gate order arm -> K2 ran -> counter-clean this call -> tab_card;
    #        K3 = moe_rows_table reused verbatim on the shadow d_first; dead uploads die on the switched leg
    #        only (host first[] staging, both tab_card plan H2Ds); the host loops still run on unswitched legs
    #        (the compare's oracle; S4's fallback source).
    s.has(rows, "    const long long gg_mismatch_before = g_gpu_group_mismatch.load();",
          "the switch snapshots the one mismatch counter before this call's compare")
    s.eq(rows.count("    const bool gg_switch = gg_take || (gpu_group_on() && gg_shadow != nullptr && gg_shadow->s2_on &&"), 1,
         "the switch gate is one statement: the S4 taken leg, or the S3 gate in parens, arm first (off short-circuits before any shadow read)")
    s.has(rows, "g_gpu_group_mismatch.load() == gg_mismatch_before && tab_card);",
          "clean means the counter did not move this call, and tab_card is the S3 gate's last word")
    gate = rows[at(rows, "    const bool gg_switch ="):at(rows, "    if (gg_switch) {")]
    s.check(0 < gate.find("gg_take") < gate.find("gpu_group_on()") < gate.find("gg_shadow->s2_on")
            < gate.find("gg_mismatch_before && tab_card"),
            "gate order: S4 taken, else arm on, K2 ran this call, counter-clean, tab_card - in that order")
    snap = at(rows, "    const long long gg_mismatch_before = g_gpu_group_mismatch.load();")
    comp2 = at(rows, "        gpu_group_hist_compare(gg_shadow, count_.data(), group_.data(), n_cached, n_group, first_.data(), bounds,")
    switch_at = at(rows, "    const bool gg_switch =")
    s.check(0 < snap < comp2 < switch_at, "snapshot, compare, then gate: clean is judged on this call alone")
    s.check(at(rows, "                rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];") < comp2,
            "the rel fill stands ahead of the compare (its oracle is complete before the switch can read it)")
    s.eq(rows.count("                rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];"), 1,
         "the host rel fill still runs on every unswitched leg, moved ahead of the row table only")
    # K3: one verbatim row-table launch on the shadow first[], in the switched branch; the host launch beside
    # it keeps the staging H2D.  No kernel is added or edited for S3.
    s.eq(kern.count("void moe_rows_table("), 1, "K3 is moe_rows_table reused verbatim: still its one definition")
    comp_block = rows[at(rows, "        int32_t* const dtok = tab_;"):at(rows, "    } else {\n        for (int i = 0; i < rr; ++i) {")]
    s.eq(comp_block.count("            moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, gg_shadow->d_first,"), 1,
         "the switched leg calls moe_rows_table on the K2 shadow's device d_first")
    s.eq(comp_block.count("            moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, d_first_,"), 1,
         "the fallback leg keeps the one host-plan row-table call")
    switched = comp_block[:comp_block.find("        } else {")]
    s.lacks(switched, "cudaMemcpyAsync(d_first_, h_first_",
            "no host first[] staging crosses on the switched leg (that H2D died)")
    s.lacks(switched, "std::copy(first_.begin(), first_.end(), h_first_)", "no pinned first[] fill on the switched leg")
    s.check(0 < comp_block.find("gg_shadow->d_first") < comp_block.find("cudaMemcpyAsync(d_first_, h_first_")
            < comp_block.find("moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, d_first_,"),
            "inside the tab_card block: shadow call first, host staging and host call only in its else")
    s.check(comp2 < switch_at < at(rows, "            moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, gg_shadow->d_first,"),
            "the compare and gate precede the compaction they drive")
    # The device plan feeds the tab_card launches: the four plan locals repoint at the shadow buffers at the
    # switch; tok/place/w stay tab_ (the row table writes them there, the shadow has no such buffers).
    for local, buf in (("d_bounds", "d_bounds"), ("d_rel", "d_rel"), ("d_cb", "d_cb"), ("d_tb", "d_tb")):
        s.eq(rows.count(f"        {local} = gg_shadow->{buf};"), 1,
             f"the switched leg reads {buf} from the shadow buffer")
    s.check(switch_at < at(rows, "        d_bounds = gg_shadow->d_bounds;")
            < at(rows, "            moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, gg_shadow->d_first,"),
            "the repoint stands between the gate and the compaction it feeds")
    for kept in ("d_tok", "d_place", "d_w"):
        s.lacks(rows, f"{kept} = gg_shadow", f"{kept} is never repointed at a shadow buffer (tab_ keeps tok/place/w)")
    # Dead uploads: both tab_card plan H2Ds sit inside `tab_card && !gg_switch`; the !tab_card upload stands as
    # the shared else-if, so every gate failure uploads exactly as today.
    s.eq(rows.count("    if (tab_card && !gg_switch) {"), 1,
         "the tab_card plan upload runs only on the unswitched leg")
    plan_block = rows[at(rows, "    if (tab_card && !gg_switch) {"):at(rows, "    } else if (!tab_card) {")]
    s.has(plan_block, "ck(cudaMemcpyAsync(tab_ + plan, h_tab_ + plan, plan_len * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),",
          "the bounds/rel plan H2D is present in the fallback leg (and absent when switched)")
    s.has(plan_block, "ck(cudaMemcpyAsync(tab_ + tail, h_tab_ + tail, tail_len * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),",
          "the cb/tb plan H2D is present in the fallback leg (and absent when switched)")
    s.eq(rows.count("    } else if (!tab_card) {"), 1, "the non-card leg keeps its whole-table upload as the else-if")
    s.check(comp2 < at(rows, "    if (tab_card && !gg_switch) {"), "the compare precedes the upload it can skip")

    # --- 14. S4: the early switch.  Gate arm -> shadow -> K2 ran -> tab_card -> fetch (off short-circuits
    #        before any fetch); the fetch's wait replaces the fence only on the taken leg; the dead host
    #        statements live only in the fallback branches; the taken branches materialize from the fetch.
    s.eq(rows.count("    const bool gg_take = gpu_group_on() && gg_shadow != nullptr && gg_shadow->s2_on && tab_card &&"), 1,
         "the early gate is one statement, arm first (off short-circuits before any shadow read or fetch)")
    s.has(rows, "gpu_group_fetch_plan(gg_shadow, n_expert_, rr, n_ahead, gg_per_round, st_);",
          "the fetch is the gate's last word, called only when every word before it held")
    take_gate = rows[at(rows, "    const bool gg_take ="):at(rows, "    if (!gg_take) ck(cudaEventSynchronize")]
    s.check(0 < take_gate.find("gpu_group_on()") < take_gate.find("gg_shadow != nullptr")
            < take_gate.find("gg_shadow->s2_on") < take_gate.find("tab_card")
            < take_gate.find("gpu_group_fetch_plan("),
            "early gate order: arm on, shadow launched, K2 ran this call, tab_card, fetched plan clean - in that order")
    s.eq(rows.count('    if (!gg_take) ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");'), 1,
         "the fence drain runs only on the untaken leg (fetch refusal and arm off included), statement unchanged")
    s.check(0 < d2h < at(rows, "    const bool gg_take =") < at(rows, "    if (!gg_take) ck(cudaEventSynchronize")
            < counted,
            "retained order: shadow launches, async ids copy enqueued, early fetch, fence-or-fetch, host grouping only after")
    s.check(at(rows, "    const bool gg_take =") < switch_at
            < at(rows, "            moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, gg_shadow->d_first,"),
            "the early gate precedes the S3 switch and the compaction both legs then share")
    # The fetch helper: one wait, the tiny copies, the design's eligibility refusals, nothing launched.
    s.eq(rows.count("bool gpu_group_fetch_plan(GpuGroupShadow* sh, int n_expert, int rr, int n_ahead, int per_round, void* stream) {"), 1,
         "one fetch helper, beside the compare")
    fetch = rows[at(rows, "bool gpu_group_fetch_plan("):]
    fetch = fetch[:fetch.find("}  // namespace")]
    s.has(fetch, '    ck(cudaStreamSynchronize(cs(stream)), "gpu group hist");',
          "the fetch takes the one stream wait the fence shrinks to (design section 3)")
    for stmt, why in (
        ("cudaMemcpy(sh->h_count.data(), sh->d_count, (size_t) n_expert * sizeof(int32_t),\n                      cudaMemcpyDeviceToHost)",
         "the counts come back (NE ints)"),
        ("cudaMemcpy(&sh->h_err, sh->d_err, sizeof(int32_t), cudaMemcpyDeviceToHost)", "the err word comes back"),
        ("cudaMemcpy(sh->h_scalars.data(), sh->d_scalars, sh->h_scalars.size() * sizeof(int32_t),",
         "the scalars come back"),
        ("cudaMemcpy(sh->h_group.data(), sh->d_group, (size_t) n_expert * sizeof(int32_t), cudaMemcpyDeviceToHost)",
         "group[] comes back for the stage() driver"),
        ("cudaMemcpy(sh->h_bounds.data(), sh->d_bounds, (size_t) (n_expert + 1) * sizeof(int32_t),",
         "bounds comes back for rc/round_row_"),
        ("cudaMemcpy(sh->h_cb.data(), sh->d_cb,", "cb comes back for the fused pair's host reads"),
    ):
        s.has(fetch, stmt, why)
    s.has(fetch, "    if (sh == nullptr || n_expert <= 0 || n_expert > 1024 || rr <= 0 || per_round <= 0) return false;",
          "the design's NE<=1024 eligibility (the row table's cap) refuses before any wait")
    s.has(fetch, "    if (sh->h_err != 0) return false;", "an out-of-range pick refuses (per-call err refusal falls back)")
    s.has(fetch, "    if (sum != rr) return false;", "counts not summing to rr refuse (per-call sum refusal falls back)")
    s.has(fetch, "    if (n_round != sh->h_scalars[3]) return false;", "K2's round count must land on the host round walk")
    s.has(fetch, "    if (sh->h_bounds[0] != 0 || sh->h_bounds[(size_t) n_group] != rr) return false;",
          "the fetched bounds must span the rows")
    s.lacks(fetch, "cudaMemcpyAsync", "the fetch copies sync after its wait; nothing is enqueued async")
    s.lacks(fetch, "count_routed_ids(", "the fetch never recounts on the host")
    s.lacks(fetch, "moe_route_hist(", "the fetch launches nothing")
    s.lacks(fetch, "moe_route_groups(", "the fetch launches nothing (K2 already ran on the stream)")
    # Skipped statements: each dead host leg lacks its statement in the taken branch and keeps it in fallback.
    count_take = rows[at(rows, "    if (gg_take) {\n        // F3 S4: the fetched counts"):at(rows, "    } else {\n        count_routed_ids")]
    s.lacks(count_take, "count_routed_ids(", "no host count on the taken leg")
    s.has(count_take, "std::copy(gg_shadow->h_count.begin(), gg_shadow->h_count.begin() + n_expert_, count_.begin());",
          "count_ is the fetched counts")
    s.has(count_take, "use_row[e] += count_[(size_t) e];", "use_ folds from the fetched counts (design section 3)")
    s.has(count_take, "prompt_row[e] += (float) count_[(size_t) e];", "prompt_use_ folds from the fetched counts")
    group_take = rows[at(rows, "    if (gg_take) {\n        // F3 S4: group order"):at(rows, "    } else {\n        qwen4::build_groups")]
    s.lacks(group_take, "build_groups(", "no host grouping on the taken leg")
    s.has(group_take, "group_.assign(gg_shadow->h_group.begin(), gg_shadow->h_group.begin() + n_group);",
          "group_ is the fetched group order (the stage() driver reads it)")
    s.has(group_take, "n_cached = gg_shadow->h_scalars[0];", "n_cached is the fetched scalar")
    assign_take = rows[at(rows, "    if (gg_take) {\n        // F3 S4: bounds and cb"):at(rows, "    } else {\n        int at = qwen4::assign_group_rows")]
    s.lacks(assign_take, "assign_group_rows(", "no host assign on the taken leg")
    s.lacks(assign_take, "ta[j] = at;", "no host tb/first writes on the taken leg")
    s.has(assign_take, "std::copy(gg_shadow->h_bounds.begin(), gg_shadow->h_bounds.begin() + n_expert_ + 1, bounds);",
          "host bounds is the fetched bounds (rc reads it either way)")
    s.has(assign_take, "gg_shadow->h_cb.begin() + (size_t) qwen4::group_classes() * cb_row, cb);",
          "host cb is the fetched cb (the fused pair reads it)")
    s.has(assign_take, "rg = gg_shadow->h_scalars[4];", "rg is the fetched total-rows scalar")
    s.eq(rows.count("    if (!gg_take) {"), 1, "one untaken guard holds the rel fill and the cb walk")
    rel_cb = rows[at(rows, "    if (!gg_take) {"):at(rows, '    const long long gg_mismatch_before =')]
    s.has(rel_cb, "rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];",
          "the rel fill stands in the untaken guard (dead on the taken leg, device d_rel feeds the launches)")
    s.has(rel_cb, "int32_t* b = cb + (size_t) c * cb_row;", "the cb walk stands in the untaken guard (dead on the taken leg)")
    s.check(at(rows, "    if (!gg_take) {") < at(rows, "                rel[g - n_cached + r] =")
            < comp2,
            "guard, rel fill and cb walk all precede the compare they oracle")
    # Fallback intact: every dead statement still stands exactly once, in its fallback branch.
    for stmt, why in (
        ("count_routed_ids(ids_.data(), rr, n_expert_, count_.data(),", "the host count stands in the fallback else"),
        ("qwen4::build_groups(group_, n_cached, n_expert_, count_.data(),", "the host grouping stands in the fallback else"),
        ("int at = qwen4::assign_group_rows(group_.data(), 0, n_cached, count_.data(), bounds, first_.data(), 0);",
         "the host assign stands in the fallback else"),
        ("first_[(size_t) group_[(size_t) (g0 + j)]] = at;", "the host first/tb writes stand in the fallback else"),
        ("cudaMemcpyAsync(d_first_, h_first_, (size_t) n_expert_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_))",
         "the host first[] staging stands in the compaction fallback (S3)"),
        ("ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), \"router\");", "the fence event record is unchanged"),
    ):
        s.eq(rows.count(stmt), 1, f"{why}: exactly one copy")
    # The partner hint: deferred past the queued launches, joined before buffer reuse (design section 3).
    s.eq(rows.count("hint_.observe(il, he, hn);"), 1, "the partner observe stands once")
    grouping_region = rows[counted:at(rows, "    // The cached experts that have rows, class after class")]
    s.lacks(grouping_region, "hint_.observe(", "no partner observe between the fence and the launches any more")
    s.check(at(rows, "        card();") < at(rows, "hint_.observe(il, he, hn);")
            < at(rows, "    moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);"),
            "the observe lands after card() queued its launches and before moe_sum/buffer reuse")

    # --- 15. S4 overlapped fetch: issue at the fence on the side stream into pinned, before moe_shared;
    #        finish waits ev_fetch only at materialization; not-issued keeps today's sync copies verbatim.
    s.eq(rows.count("bool gpu_group_fetch_issue(GpuGroupShadow* sh, int n_expert, int rr, int per_round, void* fence) {"), 1,
         "one fetch-issue helper, beside the finish")
    issue = rows[at(rows, "bool gpu_group_fetch_issue("):at(rows, "bool gpu_group_fetch_plan(")]
    s.check(0 < at(issue, "    if (!gpu_group_on()) return false;")
            < at(issue, "cudaStreamWaitEvent(sh->side, (cudaEvent_t) fence, 0)")
            < at(issue, "cudaMemcpyAsync(sh->p_count"), "issue: arm gate first, then the fence wait on the side stream, then copies")
    for dst, src in (("sh->p_count, sh->d_count", "counts"), ("sh->p_err, sh->d_err", "err"),
                     ("sh->p_scalars, sh->d_scalars", "scalars"), ("sh->p_group, sh->d_group", "group"),
                     ("sh->p_bounds, sh->d_bounds", "bounds"), ("sh->p_cb, sh->d_cb", "cb")):
        s.has(issue, f"cudaMemcpyAsync({dst}", f"issue copies {src} D2H async on the side stream into pinned")
        s.has(issue, "cudaMemcpyDeviceToHost", f"issue {src} copy is device-to-host")
    s.has(rows, "cudaHostAlloc(&pc, (size_t) cap * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess",
          "issue destinations are pinned (cudaHostAlloc in the scratch, MoeFusedPrompt's shape)")
    s.has(rows, "cudaStreamCreateWithFlags(&sd, cudaStreamNonBlocking) == cudaSuccess",
          "the shadow owns a dedicated non-blocking side stream, created only in the armed scratch alloc")
    s.has(rows, "cudaEventCreateWithFlags(&fe, cudaEventDisableTiming) == cudaSuccess", "the fetch event is created beside it")
    s.has(issue, "    ck(cudaEventRecord(sh->ev_fetch, sh->side), \"gpu group hist\");",
          "the issue records ev_fetch on the side stream after the copies")
    s.lacks(issue, "moe_route_hist(", "the issue launches nothing")
    s.lacks(issue, "moe_route_groups(", "the issue launches nothing (K2 already ran on st_)")
    site = at(rows, "        gpu_group_fetch_issue(gg_shadow, n_expert_, rr, gg_per_round, ev_);")
    gate_site = rows[at(rows, "    if (gpu_group_on() && gg_shadow != nullptr && gg_shadow->s2_on && tab_card)\n        gpu_group_fetch_issue("):site]
    s.check(0 < gate_site.find("gpu_group_on()") < gate_site.find("gg_shadow->s2_on") < gate_site.find("tab_card"),
            "issue site gate: arm first, K2 ran, tab_card (switched leg only); off short-circuits before any issue")
    fence = at(rows, '    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");')
    shared = at(rows, "    moe_shared(L, il, n);")
    take_at = at(rows, "    const bool gg_take =")
    s.check(0 < fence < site < shared < take_at,
            "issue order: router fence recorded, fetch issued, then moe_shared's independent launch, finish only at gg_take")
    s.check(take_at < at(rows, "moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, gg_shadow->d_first,")
            and take_at < at(rows, "experts_act(gu_, hx_, n_ff_exp_, rc, limit, &es);"),
            "dependent launches (K3 moe_rows_table, act) stay after the gg_take finish")
    s.has(fetch, "    ck(cudaEventSynchronize(sh->ev_fetch), \"gpu group hist\");",
          "the finish's one wait is ev_fetch, at materialization")
    s.check(0 < at(fetch, "cudaEventSynchronize(sh->ev_fetch)") < at(fetch, "    if (sh->h_err != 0) return false;"),
            "the ev_fetch wait precedes every eligibility read of the fetched words")
    s.has(fetch, "std::memcpy(sh->h_count.data(), sh->p_count,", "materialization copies pinned counts into h_count")
    s.has(fetch, '    ck(cudaStreamSynchronize(cs(stream)), "gpu group hist");',
          "not-issued finish keeps today's sync stream wait verbatim (arm-off/switched-leg-only fallback)")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
