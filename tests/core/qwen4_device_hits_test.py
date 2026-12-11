"""tests/core/qwen4_device_hits_test.py - the verify-device-hits arm: a resident group's plan on the card.

The reference plans a layer whose routed experts are all resident on the device (verify.cpp:1559-1574, device_plan_;
its partial-residency twin is device_hits_, gated on --pcie-frac 0).  Both are refused with set_always_publish(),
and both need two tables: verify.cpp:1587's 64-byte skip word and :1588-1591's per-slot offset table, copied
once.  This engine reaches the same shape through its whole/mixed card lanes (moe.cpp card_moe()), so the arm
here is opt-in and OFF: HYPER_QWEN4_VERIFY_DEVICE_HITS=1 in runtime/engine/experts/device_hits.hpp asks for the
device plan, the tables are allocated only while it is on, and the decision keeps today's host plan with the
blocker named, because the grouped-slot launches still read the host's Cached array by pointer.

Fails when the arm or its default moves, when the tables stop being sized as upstream sizes them, when the slot
table is allocated a second time, when a refusal stops being named (always-publish and windows in flight first),
when the decision starts claiming a device plan it has no consumer for, when the host plan stops being the path,
when the ring stops being mapped or armed-only, when the producer moves off the route kernel or launches without
the arm, when a refused plan stops falling back to the host, when parity stops being observe-only, when C-2's
consumer switch moves off its post-wait site or loses a gate, when kDevice is claimed outside the gated
branch, when the planned launch is called without the fallback retained, or when the arm loses its
--defaults row and its --help line.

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
    s = Suite("qwen4_device_hits")
    arm = (SRC / "runtime/engine/experts/device_hits.hpp").read_text(encoding="utf-8")
    moe = (SRC / "runtime/engine/experts/moe.cpp").read_text(encoding="utf-8")
    alloc = (SRC / "runtime/engine/load/alloc.cpp").read_text(encoding="utf-8")
    engine = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")

    # --- the arm: one name, one reader, off unless a word arms it.
    s.has(arm, "inline constexpr bool kDeviceHitsDefault = false;",
          "the compiled default is off, as upstream's opt-in arms are")
    s.has(arm, 'std::getenv("HYPER_QWEN4_VERIFY_DEVICE_HITS")', "the reader reads the arm's name")
    s.has(arm, 'return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || '
               'std::strcmp(value, "no") == 0);',
          "0, off and no disarm it; an unset value falls to the compiled default")
    s.has(arm, "if (value == nullptr) return kDeviceHitsDefault;",
          "unset is the compiled default, not a second copy of the rule")
    s.has(arm, "static const bool on = parse_armed(std::getenv(\"HYPER_QWEN4_VERIFY_DEVICE_HITS\"));",
          "armed() parses once and every later call reads the cached bool")
    s.has(arm, "What this engine already does", "the file names the lanes that already plan on the card")

    # --- the tables, sized the way upstream sizes them.
    s.has(arm, "inline constexpr int kSkipWordBytes = 64;",
          "the skip word is 64 bytes (verify.cpp:1587 cudaMalloc(skip_, 64))")
    s.has(arm, "inline constexpr int kSkipWords = kSkipWordBytes / (int) sizeof(std::uint32_t);",
          "the word count is derived from the size, not written twice")
    s.has(arm, 'static_assert(kSkipWords == 16, "the skip word is 16 groups: doorbell::kMaxRows rows a window");',
          "16 words is the doorbell's own row cap, so a window and its draft step fit one table")
    s.has(arm, "the slot offsets: one entry a slot, copied once (verify.cpp:1588-1591)",
          "the second table is named")
    s.has(arm, "as d_slots_ (engine.hpp:1423, allocated at load/alloc.cpp:754, copied at moe.cpp:1621 and :1705)",
          "the slot offset table is this engine's existing d_slots_, so it is not allocated twice")
    s.has(arm, "Its entries are absolute addresses, so resident_plan() takes it as the",
          "a null cache base is why the producer can pass the absolute-address table as offsets")

    # --- the plan word a device kernel writes, upstream verify.cpp:1284-1291.
    s.has(arm, "inline constexpr long long plan_words(long long cap) {",
          "the plan word's size is arithmetic in one place")
    s.has(arm, "const long long head = 4 + (cap + 1) + cap + cap;", "the head is counts, start, dst and tok")
    s.has(arm, "// counts(4) | start(cap+1) | dst(cap) | tok(cap)", "and it is laid out as upstream lays it out")
    s.has(arm, "const long long ptr_off = (head + 1) & ~1ll;",
          "the pointer table starts 64-bit aligned, one pad word after the head")
    s.has(arm, "return ptr_off + 4 * cap + (cap + 1) + cap;",
          "two 64-bit pointer tables, start2, and ent(cap) appended at the end (T2-1)")
    s.has(arm, "// ptr(cap u64) | ptr2(cap u64) | start2(cap+1) | ent(cap)", "the tail is named with ent last")

    # --- C-2a: the mapped plan ring the producer writes, sized from that same arithmetic.
    s.has(arm, "inline constexpr long long kPlanCap = 128;",
          "a group's cap is card_rows() x n_used_ = 16 x 8 = 128 entries")
    s.has(arm, "inline constexpr int kPlanGroups = kSkipWords;", "the ring holds the skip word's own 16 groups")
    s.has(arm, "inline constexpr long long kPlanWordsPerGroup = plan_words(kPlanCap) + kPlanMarkerWords;",
          "a group's words come from plan_words(), not a second copy of the layout, plus C-2c's two markers")
    s.has(arm, "inline constexpr long long kPlanRingInts = (long long) kPlanGroups * kPlanWordsPerGroup;",
          "the ring is the group count times the words a group")
    s.has(arm, 'static_assert(kPlanWordsPerGroup == 1161, "plan_words(128): 389 head, 390 after the pad, plus 512, '
               '129 and ent 128, "',
          "1,161 int32 a group = 4,644 B, so 16 groups = 74,304 B, pinned by the compiler")
    s.has(arm, "dst 133 | tok 261 | ptr 390 | start2 902 | ent 1031 (unchanged head)",
          "append-at-end pin: ent at 1031 leaves dst133/tok261/ptr390 unchanged for the gate/up planned kernel")
    s.has(arm, "= 4,636 B a group, and 16 x 1,159 x 4 = 74,176 B a ring of plan words",
          "the plan word's bytes are stated from the arithmetic, on top of the 64 B skip table")

    # --- C-2c: the completion marker appended after ent, and the bounded wait that reads it.
    s.has(arm, "inline constexpr long long kPlanStampOff = 1159;",
          "the stamp is the word after ent (plan_words(128) = 1,159), so the plan keeps every offset")
    s.has(arm, "inline constexpr long long kPlanMarkerOff = 1160;",
          "the disposition follows the stamp at 1,160")
    s.has(arm, "inline constexpr std::uint32_t kPlanMarkerOk = 1;",
          "success is a fixed word; the stamp carries the per-call identity")
    s.has(arm, "inline constexpr std::uint32_t kPlanMarkerRefused = 2;", "and refusal is a distinct fixed word")
    s.has(arm, "static_assert(kPlanStampOff == plan_words(kPlanCap), \"the stamp is the word after ent",
          "the marker offsets are checked against the plan arithmetic, not written twice")
    s.has(arm, "static_assert(kPlanMarkerOff == kPlanStampOff + 1,", "the two words are adjacent")
    s.has(arm, "inline constexpr int kPlanPollIters = 1 << 13;",
          "the wait's iteration cap is named: a hang bound, never a normal exit")
    s.has(arm, "There is no seqtab_gen_ counter in", "the stamp's justification is stated (no gen counter here)")

    # --- the device side: the decision keeps today's host plan, and says why.
    s.has(arm, "enum class Plan { kHost, kDevice };", "the two owners have names")
    s.has(arm, "Plan plan = Plan::kHost;", "the default is the host plan, which is today's path")
    s.has(arm, "if (!f.slot_table) {", "no slot table refuses first: no table, no plan")
    s.has(arm, "if (f.all_resident) {",
          "an all-resident pass refuses: the whole lane already plans on the card (verify.cpp:1566)")
    s.has(arm, "if (f.block_pass || f.recording) {", "a block pass or a capture refuses")
    s.has(arm, "if (f.published) {",
          "the always-publish state is refused by name, as upstream refuses it (verify.cpp:1565-1571)")
    s.has(arm, "host's plan is the authoritative one, the always-publish state upstream refuses a device \"",
          "and the reason is stated")
    s.has(arm, "if (f.windowed) {", "a verify window in flight refuses: the device table may lag the host's")
    s.has(arm, "if (f.resident_experts < f.expert_count) {", "partial residency refuses (upstream --pcie-frac 0)")
    s.has(arm, "bool plan_ring = false;", "the missing ring is a fact the caller fills, not a hidden assumption")
    s.has(arm, "// the mapped plan ring exists (device_hits::kPlanRingInts, load/alloc.cpp)",
          "and the fact names where the ring is allocated")
    s.has(arm, "if (!f.plan_ring) {", "no plan ring refuses, and names the kernels it leaves without a ring")
    s.has(arm, "kernels/verify/verify_kernels.cu carries",
          "the file names the kernels that are already in the tree")
    s.has(arm, "resident_plan (:1501, upstream's device plan, skip word and plan_err included), "
               "wait_flag_ge_or (:1508),",
          "resident_plan and its wait are named by file and line")
    s.has(arm, "device plan taken at the gated eager consumer (moe.cpp moe_card_eager: wait_flag_ge_or after ",
          "the gated branch's blocker text is the landed consumer, not the owed kernel")
    s.has(arm, "then native_mmvq_slots_planned on the plan-ring group); any gate or ",
          "and names the planned launch on the plan-ring group")
    s.has(arm, "planned-launch refusal keeps the host/native_mmvq_ids launch below it byte for byte",
          "and states the fallback on any gate or planned-launch refusal")
    s.has(arm, "done in C-2: native_mmvq_slots_planned (kernels/native/native_mmvq.cu) loads dst/tok/ptr from the",
          "the header's landed list records the consumer switch")
    s.check(arm.count("= Plan::kDevice") == 1,
            "kDevice is returned exactly once: at the final gated branch")
    s.check(arm.index("= Plan::kDevice") > arm.index("if (!f.plan_ring) {"),
            "and only past every refusal branch, last of all the plan-ring refusal")
    s.lacks(arm, "does not exist yet", "no stale text claims the planned kernel is missing")
    s.lacks(arm, "so decide() stays kHost and no launch reads a plan word",
          "and no stale text says the plan is never taken")

    # --- the plan kernel is wired to one producer, and the refusal word is raised for a skip-word caller too.
    verify_hpp = (SRC / "kernels/verify/verify_kernels.hpp").read_text(encoding="utf-8")
    verify_cu = (SRC / "kernels/verify/verify_kernels.cu").read_text(encoding="utf-8")
    s.has(verify_hpp, "void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, "
                       "int n_expert,",
          "the device plan kernel is declared (skip word and plan_err included)")
    s.has(verify_hpp, "void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream);",
          "the skip-word wait is declared")
    s.has(verify_cu, "resident_plan_kernel<<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, "
                       "res_layer, n_expert, cache_base, slot_off,",
          "and it is launched from resident_plan()")
    s.has(verify_cu, "if (tid == 0 && plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }",
          "the refusal word is raised whether or not the caller passed a skip word (C-2a's host fallback)")

    # --- the tables are allocated once, behind the arm, and an unarmed load spends nothing.
    s.has(engine, "uint32_t* d_skip_ = nullptr;", "the engine owns the skip word")
    s.has(engine, "int32_t* d_plan_ring_ = nullptr;", "and the mapped plan ring's device view")
    s.has(engine, "uint32_t* h_plan_err_ = nullptr;", "and the mapped error word the producer reads")
    s.has(engine, "HYPER_QWEN4_VERIFY_DEVICE_HITS=1 (off by default, runtime/engine/experts/device_hits.hpp)",
          "engine.hpp names the arm it belongs to")
    s.has(alloc, '#include "runtime/engine/experts/device_hits.hpp"', "the loader includes the arm")
    s.has(alloc, "if (qwen4::device_hits::armed()) {", "the allocation is behind the arm")
    s.has(alloc, 'd_skip_ = (uint32_t*) dmalloc(qwen4::device_hits::kSkipWordBytes, "scratch");',
          "the skip word is allocated from the arm's own size constant")
    s.has(alloc, 'ck(cudaMemset(d_skip_, 0, qwen4::device_hits::kSkipWordBytes), "device hits skip word");',
          "and zeroed once, as upstream zeroes it (verify.cpp:1587)")
    s.has(alloc, "const size_t ring_ints = (size_t) qwen4::device_hits::kPlanRingInts;",
          "the ring is sized by the header's arithmetic, not a literal")
    s.has(alloc, "ck(cudaHostAlloc((void**) &h_plan_ring_, ring_bytes, cudaHostAllocMapped), \"device hits plan ring\");",
          "one pinned MAPPED region a load: the host reads the plan back through the mapping")
    s.has(alloc, "ck(cudaHostGetDevicePointer((void**) &d_plan_ring_, h_plan_ring_, 0), \"device hits plan ring\");",
          "and the kernel writes it through the device alias")
    s.has(alloc, "h_plan_err_ = (uint32_t*) (h_plan_ring_ + ring_ints);",
          "the error word is the last int32 of the same region")
    s.has(alloc, 'd_res_idx_ = (int32_t*) dmalloc((size_t) n_expert_ * sizeof(int32_t), "scratch");',
          "the residency word is armed-only too")
    s.has(alloc, "this block does not run and the load is today's, byte for",
          "the off arm is the compiled default and is stated as unchanged")
    s.check(alloc.count("d_slots_ = (void**) dmalloc(") == 1,
            "the slot offset table is allocated once, not a second copy for this arm")
    s.check(alloc.count("cudaHostAlloc((void**) &h_plan_ring_") == 1,
            "the ring is allocated exactly once, at load")

    # --- the dispatch: consulted where the group's hits are about to be planned, and it changes nothing.
    s.has(moe, '#include "runtime/engine/experts/device_hits.hpp"', "moe.cpp includes the arm")
    s.has(moe, "if (qwen4::device_hits::armed()) {", "the dispatch is one cached bool when off")
    s.has(moe, "facts.published = doorbell_pending_ != 0;",
          "the always-publish state is read from the doorbell's own publication")
    s.has(moe, "facts.plan_ring = d_plan_ring_ != nullptr;", "the ring is a fact the call site reads, not assumes")
    s.has(moe, "const qwen4::device_hits::Decision hit_plan = qwen4::device_hits::decide(facts);",
          "the decision is asked, not assumed")
    s.has(moe, "layer %d stays on the host plan (%d of %d experts resident)",
          "the arm reports where the plan stayed, once, with the blocker")
    s.has(moe, "cached[n_cached++] = {s, we, at + t, (int) e};",
          "today's host plan is still built, so the arm's off path is the path that runs")

    # --- C-2a: ONE producer, after the card's route kernel, and it is the arm's to start.
    s.has(moe, "void Engine::device_hits_produce(Layer& L, int il, int n) {", "the producer is one named function")
    s.has(moe, "if (!qwen4::device_hits::armed() || d_plan_ring_ == nullptr || d_slots_ == nullptr || "
               "h_ids_ == nullptr ||",
          "arm off is the first guard: an unarmed build launches nothing")
    s.has(moe, "if (recording_ || block_pass_ || doorbell_pending_ != 0 || windowed_) return;",
          "the decision's own refusals gate the producer (capture, block pass, publication, window)")
    s.has(moe, "if (all_cached()) return;",
          "kWhole refuses: that lane already plans on the card (verify.cpp:1566)")
    s.has(moe, "kernels::resident_plan(d_ids_, rr, n_used_, d_res_idx_, n_expert_, nullptr,",
          "the existing kernel is called with this engine's ids, residency word and slot row")
    s.has(moe, "d_skip_ + grp, ring, st_, d_plan_err_);",
          "the skip word is in d_skip_, the ring value is the counter, the refusal word is mapped")
    s.has(moe, "const uint32_t dh_ring_before = plan_ring_ring_;\n    device_hits_produce(L, il, n);",
          "the call site is the eager card path, right after route_card() and before the first launch, "
          "with the ring counter captured first so a skipped produce cannot look consumed")
    s.check(moe.index("bool Engine::moe_card_eager") < moe.index("device_hits_produce(L, il, n);"),
            "and it sits inside moe_card_eager")
    s.check(moe.count("device_hits_produce(L, il, n);") == 1, "one call site, not a copy per lane")
    s.check(moe.count("kernels::resident_plan(") == 1, "the producer is the kernel's only caller in this file")

    # --- the fallback and the parity: a refused plan returns to the host; a mismatch is observed, never used.
    s.has(moe, "if (*h_plan_err_ != 0) {", "the mapped refusal word is checked after the wait")
    s.has(moe, "++stats_.device_plan_errors;   // no plan: the host list continues exactly as it would have",
          "a refused plan falls back to the host plan and sets nothing")
    s.has(moe, "device_hits_plan_parity(h_ids_, rr, n_used_, L.slot, plan, qwen4::device_hits::kPlanCap, &first_bad);",
          "the plan is compared to the host's own rule")
    s.has(moe, "OBSERVE ONLY", "and the comparison is observe-only by its own words")
    s.has(moe, "stats_.device_plan_parity_bad += bad;", "mismatches are counted in the engine's stats style")
    s.has(moe, "one line a process: a mismatch is a finding, not a per-layer log",
          "with one stderr line, first mismatch only")
    s.has(moe, "the host plan stays the answer's plan", "and nothing claims the plan was taken")
    # --- C-2: the consumer switch in the eager card path, gated, after the wait, fallback retained.
    s.has(moe, "wait the group's skip word (wait_flag_ge_or(d_skip_ + grp, ring)), then",
          "the design's consumer text is quoted at the wait site (device-hits-c2-design.md section 2)")
    s.has(moe, "if (qwen4::device_hits::armed() && d_plan_ring_ != nullptr && h_plan_ring_ != nullptr &&",
          "consumer gate: arm on and ring present, or the block never runs (arm-off zero-call)")
    s.has(moe, "d_skip_ != nullptr && h_plan_err_ != nullptr && plan_ring_ring_ != dh_ring_before &&",
          "and the producer launched this call (ring advanced), not a stale clean word")
    s.has(moe, "*h_plan_err_ == 0 && stats_.device_plan_parity_bad == 0",
          "plan_err and the parity counter gate the wait: any failure keeps today's path")
    s.has(moe, "kernels::wait_flag_ge_or(d_skip_ + dh_grp, dh_ring, d_skip_ + dh_grp, st_);",
          "the design-named device wait on the skip word, stream-ordered on st_")
    s.has(moe, "const int32_t* dh_plan = h_plan_ring_ + (long long) dh_grp * qwen4::device_hits::kPlanWordsPerGroup;",
          "the skip-read takes this group's word from the mapped ring")
    s.has(moe, "const kernels::MmvqPlanned dh_gu{d_plan_ring_ + (long long) dh_grp * qwen4::device_hits::kPlanWordsPerGroup,",
          "the planned entry's plan pointer is this group's word in the device ring")
    s.has(moe, "(int) qwen4::device_hits::kPlanCap, (int) dh_groups, (int) dh_entries,",
          "cap, groups and entries are sourced from the plan word's counts, not a literal")
    s.has(moe, "0, xq_, kernels::native_q8_1_bytes(n_embd_), g_,",
          "the gate/up mirror: offset 0, token activations xq_, output g_")
    s.has(moe, "dh_gu_done = kernels::native_mmvq_slots_planned((int) L.gu_type, dh_gu, n_embd_,",
          "the gated consumer calls the planned launch for the gate/up GEMV")
    s.lacks(moe, "(void) dh_groups;", "the counts are consumed as launch arguments, not read and discarded")
    s.check(moe.index("device_hits_produce(L, il, n);") <
            moe.index("kernels::wait_flag_ge_or(d_skip_ + dh_grp, dh_ring, d_skip_ + dh_grp, st_);"),
            "wait site order: after the producer, before any expert launch could consume the plan")
    s.check(moe.index("kernels::wait_flag_ge_or(d_skip_ + dh_grp, dh_ring, d_skip_ + dh_grp, st_);") <
            moe.index("dh_gu_done = kernels::native_mmvq_slots_planned("),
            "call site after the wait, inside the same gated block")
    s.check(moe.index("if (qwen4::device_hits::armed() && d_plan_ring_ != nullptr") <
            moe.index("dh_gu_done = kernels::native_mmvq_slots_planned("),
            "and inside the armed/ring/produced/plan_err/parity gate (arm-off zero-call)")
    s.check(moe.index("dh_gu_done = kernels::native_mmvq_slots_planned(") <
            moe.index("kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_, "
                      "L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_, st_);",
                      moe.index("bool Engine::moe_card_eager")),
            "and before the retained ids fallback below")
    s.has(moe, "if (!dh_gu_done)", "the fallback ids gate_up launch runs only when the planned launch refused")
    s.check(moe.count("kernels::wait_flag_ge_or(") == 1, "one consumer wait, inside the armed gate")
    s.check(moe.count("kernels::native_mmvq_slots_planned(") == 1,
            "one planned call in moe.cpp: the gated gate/up switch, nowhere else")
    s.check(moe.count("kernels::native_mmvq_ids(") == 6,
            "fallback retained byte-for-byte: pre and eager lanes keep every native_mmvq_ids launch")
    s.lacks(moe, "OWED-BLOCKER: the plan-driven slots launch", "the owed-kernel blocker is gone")
    s.has(moe, "Host plan construction",
          "host plan construction stays this slice, and its deletion is C-2c's")
    s.has(moe, "in moe() stays (C-2c deletes it later).  Eager only (design B3)",
          "with the eager-only reason stated at the switch")

    # --- C-2c: the marker is written on BOTH dispositions, the refusal one before its return, and the host's
    # bounded wait reads it in place of the drain the old slice left.  Reverting any line here is a failure.
    s.has(verify_cu, '#include "runtime/engine/experts/device_hits.hpp"',
          "the kernel takes the marker offsets and values from the one contract, not a copy")
    s.has(verify_cu, "uint32_t* const mark = skip != nullptr ? (uint32_t*) (ent + capx) : nullptr;",
          "the marker is the word after ent (kPlanStampOff), and only a skip-word caller owns one")
    s.has(verify_cu, "if (tid == 0 && mark != nullptr) {",
          "the refusal path writes the marker before its return")
    s.has(verify_cu, "mark[1] = hyper::qwen4::device_hits::kPlanMarkerRefused;",
          "with the distinct refusal word")
    s.has(verify_cu, "mark[1] = hyper::qwen4::device_hits::kPlanMarkerOk;", "and the success path writes the ok word")
    s.check(verify_cu.index("mark[1] = hyper::qwen4::device_hits::kPlanMarkerRefused;") <
            verify_cu.index("if (tid == 0 && plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }",
                            verify_cu.index("mark[1] = hyper::qwen4::device_hits::kPlanMarkerRefused;")),
            "the refusal marker lands before the refusal returns (the *skip = 0 site)")
    s.check(verify_cu.index("*skip = 0;", verify_cu.index("if (s_bad) {")) <
            verify_cu.index("mark[1] = hyper::qwen4::device_hits::kPlanMarkerRefused;"),
            "and after the skip word is zeroed, so neither write can be missed")
    s.check(verify_cu.index("*skip = ring;") <
            verify_cu.index("mark[1] = hyper::qwen4::device_hits::kPlanMarkerOk;"),
            "the success marker is written last, after the skip word it accompanies")
    s.check(verify_cu.count("__threadfence_system();") >= 4,
            "each marker word is published system-wide, so the host's mapped read sees the plan too")

    # --- C-2c: the host's bounded wait.  ONE loop, capped, marker-first, stream health each iteration, and the
    # one sync kept only as its fallback; a timeout or a stream error raises plan_err, so no consumer runs.
    prod = moe[moe.index("void Engine::device_hits_produce"):moe.index("void Engine::moe_card_pre")]
    s.check(prod.index('ck(cudaStreamSynchronize(cs(st_)), "device hits plan");') >
            prod.index("for (int it = 0; it < qwen4::device_hits::kPlanPollIters; ++it) {"),
            "the sync is the fallback below the bounded loop, not the order the armed plan is read by")
    s.check(prod.index("for (int it = 0; it < qwen4::device_hits::kPlanPollIters; ++it) {") <
            prod.index("*h_plan_err_ != 0"),
            "the bounded wait is between the producer launch and the plan_err gates")
    s.has(prod, "volatile uint32_t* const dh_stamp = (volatile uint32_t*) (plan + qwen4::device_hits::kPlanStampOff);",
          "the wait reads the stamp at the header's own offset")
    s.has(prod, "volatile uint32_t* const dh_marker = (volatile uint32_t*) (plan + qwen4::device_hits::kPlanMarkerOff);",
          "and the disposition at its own offset")
    s.has(prod, "if (*dh_stamp == ring) {", "the wait is for THIS call's stamp, never a stale word")
    s.has(prod, "if (*dh_stamp == ring) {   // the stamp did not move while the disposition was read",
          "the stamp is re-read, so a torn marker read is retried, not trusted")
    s.has(prod, "const cudaError_t q = cudaStreamQuery(cs(st_));",
          "each iteration checks the stream's health: never an unbounded spin")
    s.has(prod, "if (q != cudaErrorNotReady) break;", "a stream error leaves the loop for the fallback")
    s.has(prod, "if (!dh_complete) {", "the cap and the stream error share one fallback")
    s.has(prod, "*h_plan_err_ = 1;   // the producer's fallback word, the same word a device refusal raises",
          "the fallback raises the word both consumer gates already read: no consumer on an unverified plan")
    s.has(prod, "if (dh_refused) {", "a marker refusal returns before the parity compare")
    s.check(prod.count("cudaStreamQuery(") == 1, "one health check site in the producer")
    s.check(prod.count("qwen4::device_hits::kPlanPollIters; ++it") == 1, "one capped loop, not a copy per disposition")
    s.check(prod.index("copy2(d_ids_, h_ids_, rr, nullptr, nullptr, 0, st_);   // the host reference's input") <
            prod.index("kernels::resident_plan("),
            "the host reference lands before the plan's launch, so the marker proves both")
    s.check(moe.index("if (qwen4::device_hits::armed() && d_plan_ring_ != nullptr") <
            moe.index("*h_plan_err_ == 0 && stats_.device_plan_parity_bad == 0"),
            "consumer gate order unchanged: produced, then plan_err, then parity")

    # --- slice-2 (b) STOPPED: the producer's stream sync still orders every armed-leg host read of the plan word.
    # No host-visible completion fence exists short of the stream sync, and a device wait cannot order a host read,
    # so the sync stays until a host-visible marker is designed.  These pins make reverting that a test failure.
    sync_at = prod.index('ck(cudaStreamSynchronize(cs(st_)), "device hits plan");')
    s.check(prod.index("kernels::resident_plan(") < sync_at < prod.index("*h_plan_err_ != 0"),
            "the one sync sits between the producer launch and the first host read of the plan_err word")
    s.check(sync_at < prod.index("device_hits_plan_parity("),
            "and before the parity compare, so both host reads are ordered by the full stream drain")
    s.check(moe.count('ck(cudaStreamSynchronize(cs(st_)), "device hits plan");') == 1,
            "one sync site, kept as C-2c's fallback: arm off never reaches the producer")
    s.check(moe.count("kernels::wait_flag_ge_or(") == 1,
            "one device wait, and it is not a substitute for the host fence the two plan_err gates need")
    s.check(moe.index("device_hits_produce(L, il, n);") < moe.index("*h_plan_err_ == 0"),
            "both consumer gates read plan_err only after the producer call that ordered it")

    # --- T2-3 slice 3: planned-down switch in the eager card path, after act+quantize, fallback retained.
    e0 = moe.index("bool Engine::moe_card_eager")
    gu_call = moe.index("dh_gu_done = kernels::native_mmvq_slots_planned(", e0)
    act_call = moe.index("experts_act(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], &es);", e0)
    quant_call = moe.index("kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);", e0)
    down_gate = moe.index("if (qwen4::device_hits::armed() && d_plan_ring_ != nullptr", quant_call)
    down_call = moe.index("dh_down_done = kernels::native_mmvq_down_planned(", quant_call)
    down_seg = moe[quant_call:down_call]
    gate_line = moe[down_gate:moe.index("{", down_gate)]
    s.check(gu_call < act_call < quant_call < down_gate < down_call,
            "slice-3 switch sits after act+quantize (q8_ written) and only where planned gate/up already "
            "succeeded this call")
    s.has(gate_line, "*h_plan_err_ == 0 && stats_.device_plan_parity_bad == 0 && dh_gu_done && !L.mixed()",
          "down gate: C-2 plan_err/parity, then dh_gu_done, then !L.mixed() (the exact nearby predicate)")
    s.check(gate_line.index("qwen4::device_hits::armed()") < gate_line.index("d_plan_ring_ != nullptr")
            < gate_line.index("plan_ring_ring_ != dh_ring_before") < gate_line.index("*h_plan_err_ == 0")
            < gate_line.index("stats_.device_plan_parity_bad == 0") < gate_line.index("dh_gu_done")
            < gate_line.index("!L.mixed()"),
            "down gate order: armed, ring present, produced this call, plan_err, parity, gu done, !mixed")
    s.has(moe, "bool dh_down_done = false;", "the down switch defaults to the ids fallback (arm-off zero-call)")
    s.check("const kernels::MmvqIds down{" in down_seg,
            "the ids down entry is built before the planned attempt, statement-identical to today's")
    s.has(down_seg, "dh_groups >= 1 && dh_groups <= kernels::kMmvqPlannedGroupsMax",
          "down groups gate is the named 16 bound, checked before start[] is read")
    s.has(down_seg, "const int sz = dh_start[g + 1] - dh_start[g];",
          "max_group is host-read from this group's start[] in the mapped ring")
    s.has(down_seg, "dh_max_group >= 1 && dh_max_group <= kernels::kMmvqPlannedDownGroupMax",
          "max_group gate: non-zero (the wrapper refuses 0=unknown) and <=8, the named down cap")
    s.check(down_seg.index("dh_groups <= kernels::kMmvqPlannedGroupsMax")
            < down_seg.index("dh_start[g + 1]"),
            "the groups bound precedes the start[] walk, so a corrupt count cannot walk the ring")
    s.has(down_seg, "(size_t) n_embd_, dh_max_group};",
          "max_group is passed non-zero in the planned entry, never the 0 default that refuses")
    s.check("d_plan_ring_ + (long long) dh_grp * qwen4::device_hits::kPlanWordsPerGroup," in down_seg,
            "ent-aware plan ptr: this group's device ring word at the 1159-word stride")
    s.has(down_seg, "L.gu2(), q8_,", "down w_offset mirrors the ids fallback's L.gu2(), x is the q8_ rows")
    s.has(down_seg, "kernels::native_q8_1_bytes(n_ff_exp_), d_, (size_t) n_embd_, dh_max_group};",
          "down strides mirror the ids fallback: q8_ row bytes, d_ at n_embd_ a row")
    s.has(moe, "dh_down_done = kernels::native_mmvq_down_planned((int) L.d_type, dh_down, n_ff_exp_, n_embd_, st_);",
          "the planned-down call: d_type, n_ff_exp_ in, n_embd_ out, same stream as the ids launch")
    s.check(moe.count("kernels::native_mmvq_down_planned(") == 1,
            "one planned-down caller in moe.cpp, inside the armed gate (arm off makes zero planned-down calls)")
    s.check(down_gate < down_call, "and the armed gate precedes the only planned-down call")
    fb_call = moe.index("kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, n_embd_, st_);", down_call)
    s.check(down_call < fb_call, "the ids down fallback is retained below the planned-down switch")
    s.has(moe[down_call:], "if (!dh_down_done)\n        kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, n_embd_, st_);",
          "any planned-down refusal keeps the ids down launch statement-identical")
    s.has(moe, "const long long ent_off = ptr_off + 4 * capx + (capx + 1);",
          "C-2a parity computes the ent tail offset after start2 (the 1159-word layout)")
    s.has(moe, "const int32_t* ent = pl + ent_off;", "and reads the ent tail from the plan word")
    s.has(moe, "cmp(ent_off + i, ent[i] == h_dst[i]);",
          "ent words are compared to the host rule (grouped entry ordinal) in the parity count")
    s.check(moe.index("int device_hits_plan_parity(") < moe.index("cmp(ent_off + i, ent[i] == h_dst[i]);")
            < moe.index("stats_.device_plan_parity_bad += bad;"),
            "an ent mismatch lands in stats_.device_plan_parity_bad, the counter both switches gate on")

    # --- plan-driven slots kernel (C-2b consumer half): landed and now wired by the switch above.
    mmvq_cu = (SRC / "kernels/native/native_mmvq.cu").read_text(encoding="utf-8")
    mmvq_hpp = (SRC / "kernels/native/native_mmvq.hpp").read_text(encoding="utf-8")
    s.has(mmvq_hpp, "bool native_mmvq_slots_planned(int ggml_type, const MmvqPlanned& planned, int n_in, int n_out, void* stream);",
          "the planned launch is declared beside native_mmvq_slots/native_mmvq_ids")
    s.has(mmvq_hpp, "constexpr int kMmvqPlannedGroupsMax = 16;", "the group refusal bound is device_hits::kPlanGroups")
    s.has(mmvq_hpp, "constexpr int kMmvqPlannedCapMax = 128;", "the cap bound is device_hits::kPlanCap")
    s.has(mmvq_hpp, "struct MmvqPlanned {", "the planned entry is one struct, as MmvqSlots/MmvqIds are")
    s.has(mmvq_hpp, "    std::size_t w_offset;", "the planned entry carries the projection offset (gate/up mirror uses 0)")
    s.has(mmvq_cu, "__global__ void native_mmvq_slots_planned_kernel(MmvqPlanned planned, int n_in, int n_out) {",
          "the planned block kernel exists")
    s.has(mmvq_cu, "__global__ void native_mmvq_slots_planned_warp_kernel(MmvqPlanned planned, int n_in, int n_out) {",
          "and its warp twin exists")
    s.has(mmvq_cu, "void launch_slots_planned(const MmvqPlanned& planned, int n_in, int n_out, cudaStream_t s) {",
          "one templated launch entry, named as launch_slots is")
    s.has(mmvq_cu, "planned_slot_ptrs(planned, int(blockIdx.y))", "index sourcing is the planned_slot_ptrs call")
    # plan-word layout: same offsets resident_plan writes (device_hits.hpp plan_words, cap 128).
    s.has(mmvq_cu, "const int32_t* start = planned.plan + 4;", "start follows counts(4), as in resident_plan")
    s.has(mmvq_cu, "const int head = 4 + (cap + 1) + cap + cap;", "the head is counts, start, dst and tok (device_hits.hpp:96)")
    s.has(mmvq_cu, "const int ptr_off = (head + 1) & ~1;", "ptr starts 64-bit aligned after one pad word (device_hits.hpp:97)")
    s.has(mmvq_cu, "tok_off 261, ptr_off 390 unchanged by the T2-1 append-at-end; ent_off 1031, 1159 words a group",
          "cap=128 offsets quoted from plan_words(128) = 1159 words: 133/261/390 unchanged, ent appended at 1031")
    s.has(mmvq_cu, "const int groups = planned.plan[0];", "the group count is read from counts[0] in the plan word")
    s.has(mmvq_cu, "const int dst = planned.plan[dst_off + entry];", "per-entry dst comes from the plan word")
    s.has(mmvq_cu, "const int tok = planned.plan[tok_off + entry];", "per-entry tok comes from the plan word")
    s.has(mmvq_cu, "ptr[grp]) + planned.w_offset", "per-group ptr comes from the plan word, plus the projection offset")
    # body identity: the GEMV lines verbatim in the original and the planned copy, block and warp.
    blk = mmvq_cu.index("__global__ void native_mmvq_slots_kernel")
    warp = mmvq_cu.index("__global__ void native_mmvq_slots_warp_kernel")
    pblk = mmvq_cu.index("__global__ void native_mmvq_slots_planned_kernel")
    pwarp = mmvq_cu.index("__global__ void native_mmvq_slots_planned_warp_kernel")
    plaunch = mmvq_cu.index("void launch_slots_planned(const MmvqPlanned& planned")
    for line in ("tmp[i] += B6X<F>::dot(B6X<F>::wload(w + block, kqs), xv);",
                 "tmp[i] += F::apply(F::load(w + block, kqs), x + kby, kqs);",
                 "tmp[i] = warp_sum(tmp[i]);",
                 "if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];"):
        s.check(line in mmvq_cu[blk:warp] and line in mmvq_cu[pblk:pwarp],
                f"block GEMV line identical in slots and planned kernels: {line[:44]}")
    for line in ("tmp[i] += B6X<F>::dot(B6X<F>::wload(w + block, kqs), xv);",
                 "tmp[i] += F::apply(F::load(w + block, kqs), x + kby, kqs);",
                 "for (int l = 0; l < WARPS - 1; ++l) tmp[i] += 0.0f;",
                 "if (local == i && row0 + i < n_out) y[row0 + i] = tmp[i];"):
        s.check(line in mmvq_cu[warp:pblk] and line in mmvq_cu[pwarp:plaunch],
                f"warp GEMV line identical in slots and planned kernels: {line[:44]}")
    # refusals by name; the one caller is the gated eager switch above.
    s.has(mmvq_cu, "native_mmvq_slots_planned: groups %d exceeds %d\\n", "groups>16 refuses by name")
    s.has(mmvq_cu, "planned.groups > kMmvqPlannedGroupsMax", "the group gate is the header constant")
    s.has(mmvq_cu, "native_mmvq_slots_planned: entries %d exceeds cap %d\\n", "entries>cap refuses by name")
    s.has(mmvq_cu, "planned.entries > planned.cap", "the entry gate is the plan word's own cap")
    s.has(mmvq_cu, "if (slots_kind(ggml_type) != 1) return false;", "a format with no planned kernel here refuses")
    s.check(moe.count("kernels::native_mmvq_slots_planned(") == 1,
            "exactly one caller in moe.cpp: the gated gate/up consumer switch")
    s.lacks(moe, "launch_slots_planned", "and no direct launch_slots_planned call from moe.cpp")

    # --- T2-1+2: ent producer, planned-down kernel (wired by the slice-3 switch above), parity test source.
    s.has(verify_cu, "int32_t* ent = start2 + capx + 1;", "resident_plan writes ent after start2 (append-at-end)")
    s.has(verify_cu, "ent[out_idx] = tid;", "ent[e] = entry ordinal in call order, from the same walk as dst")
    s.has(verify_cu, "ent[gstart + rank] = i;", "the par twin writes ent identically")
    s.has(mmvq_hpp, "bool native_mmvq_down_planned(int ggml_type, const MmvqPlanned& planned, int n_in, int n_out, void* stream);",
          "the planned-down wrapper is declared beside the gate/up planned wrapper")
    s.has(mmvq_hpp, "bool native_mmvq_slots_planned_down(int ggml_type, const MmvqPlanned& planned, int n_in, int n_out, void* stream);",
          "and under the slots_planned_down name")
    s.has(mmvq_hpp, "constexpr int kMmvqPlannedDownGroupMax = 8;", "the down group-size cap is named in the header")
    s.has(mmvq_hpp, "int max_group = 0;", "the host-known largest group rides the planned entry (trailing, defaulted)")
    s.has(mmvq_cu, "__global__ void native_mmvq_slots_planned_down_kernel(MmvqPlanned planned, int n_in, int n_out) {",
          "the planned-down block kernel exists")
    s.has(mmvq_cu, "__global__ void native_mmvq_slots_planned_down_warp_kernel(MmvqPlanned planned, int n_in, int n_out) {",
          "and its warp twin exists")
    s.has(mmvq_cu, "planned_down_slot_ptrs(planned, g0 + ee)", "index sourcing is the planned_down_slot_ptrs call")
    s.has(mmvq_cu, "const int ent_off = ptr_off + 4 * cap + (cap + 1);", "ent follows start2 in the plan word")
    s.has(mmvq_cu, "const int ent = planned.plan[ent_off + entry];", "the down column index is ent[e]")
    s.has(mmvq_cu, "static_cast<const uint8_t*>(planned.x) + std::size_t(ent) * planned.x_stride",
          "the Q8_1 row is x + ent[e] * x_stride, never tok[e]")
    s.has(mmvq_cu, "const auto wv = F::load(w + block, kqs);", "the weight fragment loads once per (row, kbx)")
    s.has(mmvq_cu, "tmp[ee][i] += F::apply(wv, xs[ee] + kby, kqs);", "then applies to each entry of the group")
    s.has(mmvq_cu, "unsigned(planned.groups)", "group-major grid: blockIdx.y is the group, not the entry")
    s.has(mmvq_cu, "native_mmvq_down_planned: groups %d exceeds %d\\n", "down groups>16 refuses by name")
    s.has(mmvq_cu, "native_mmvq_down_planned: entries %d exceeds cap %d\\n", "down entries>cap refuses by name")
    s.has(mmvq_cu, "native_mmvq_down_planned: group size %d exceeds %d (or is unknown)\\n",
          "down group size >8 (or unknown) refuses by name")
    s.check(mmvq_cu.count("if (slots_kind(ggml_type) != 1) return false;") == 2,
            "kind-1 refusal mirrored: gate/up planned and planned-down wrappers")
    dblk = mmvq_cu.index("__global__ void native_mmvq_slots_planned_down_kernel")
    dwarp = mmvq_cu.index("__global__ void native_mmvq_slots_planned_down_warp_kernel")
    dlaunch = mmvq_cu.index("void launch_slots_planned_down(const MmvqPlanned& planned")
    for line in ("const auto wv = F::load(w + block, kqs);",
                 "tmp[ee][i] += F::apply(wv, xs[ee] + kby, kqs);",
                 "tmp[ee][i] = warp_sum(tmp[ee][i]);"):
        s.check(line in mmvq_cu[pblk:pwarp] or line in mmvq_cu[dblk:dwarp] or line in mmvq_cu[dwarp:dlaunch],
                f"planned-down body line present (block/warp): {line[:44]}")
    s.check("tmp[i] += F::apply(F::load(w + block, kqs), x + kby, kqs);" in mmvq_cu[pwarp:plaunch],
            "gate/up planned warp body unchanged: the down body is its copy with ent sourcing")
    s.check(moe.count("kernels::native_mmvq_down_planned(") == 1,
            "one caller in moe.cpp: the slice-3 eager down switch (the T2-1+2 kernel is no longer dead)")
    s.lacks(moe, "native_mmvq_slots_planned_down", "and not under the slots_planned_down name either")
    s.lacks(moe, "launch_slots_planned_down", "and no direct launch from moe.cpp")
    parity = (DEV / "tests/engines/qwen4/kernels/mmvq_planned_down_parity_test.cu").read_text(encoding="utf-8")
    s.has(parity, "shared-weight distinct-activation", "parity case named: shared weights, distinct Q8_1 activations")
    s.has(parity, "2 experts x 3 entries", "parity shape named: 2 experts x 3 entries")
    s.has(parity, "native_mmvq_down_planned", "parity calls the planned-down wrapper")
    s.has(parity, "native_mmvq_ids", "parity reference is the per-entry ids launch")
    s.has(parity, "return 77", "parity skips 77 without a card")
    s.has(parity, "Registered in CMake", "parity is registered in CMake, stated in the file")
    s.lacks(parity, "NOT registered in CMake", "and not claimed unregistered/source-only")
    s.lacks(parity, "Dead until that switch", "and not claimed dead pending the switch")

    # --- slice-2 (a): the down planned launch's grid.y is the host's copy of counts[0], so the kernel bounds the
    # slice against the plan word itself before reading start[].  Mirrors native_mmvq_rows_down_kernel's g guard.
    s.has(mmvq_cu, "__device__ __forceinline__ bool planned_down_group_run(const MmvqPlanned& planned, int g, int* g0, int* nent) {",
          "the down slice's run is a named check, not an inline clamp copied twice")
    s.has(mmvq_cu, "const int groups = planned.plan[0];",
          "the check reads the group count from the plan word, never the host copy it is asked to trust")
    s.has(mmvq_cu, "if (g < 0 || g >= groups || groups > kMmvqPlannedGroupsMax) return false;",
          "g is inside the word's own group count and the wrapper's 16 bound, so start[g+1] is in the array")
    s.has(mmvq_cu, "if (lo < 0 || hi < lo || hi > planned.cap) return false;",
          "the run's end is bounded by the plan word's own cap, the bound every dst/ent read depends on")
    s.has(mmvq_cu, "if (run < 1 || run > kMmvqPlannedDownGroupMax) return false;",
          "the run is inside the down kernel's per-entry register budget")
    s.lacks(mmvq_cu, "const int nent = start[g + 1] - g0;",
          "the unguarded start[g + 1] read is gone from both down kernels")
    for label, a, b in (("block", dblk, dwarp), ("warp", dwarp, dlaunch)):
        seg = mmvq_cu[a:b]
        s.check("if (!planned_down_group_run(planned, g, &g0, &nent)) return;" in seg,
                f"the {label} down kernel refuses a slice the plan word does not own")
        s.check(seg.index("planned_down_group_run(planned, g") < seg.index("planned_down_slot_ptrs"),
                f"the {label} down kernel bounds before the entry pointers are built")
    s.has(mmvq_cu, "are the host's copies of the plan word's counts",
          "the wrapper states that the grid's group count is a host copy of counts[0]")
    s.has(mmvq_cu, "re-check the run against the word itself (planned_down_group_run)",
          "and states that the kernel, not the wrapper, is where the plan word is trusted")

    # --- the arm is registered where every arm must be, and its default is the header's own answer.
    s.has(defaults, '#include "runtime/engine/experts/device_hits.hpp"', "defaults.hpp includes the reader")
    s.has(defaults, "inline std::string default_verify_device_hits(const Args&) {",
          "the arm has a printed default")
    s.has(defaults, "return default_on_off(hyper::qwen4::device_hits::parse_armed(nullptr));",
          "the printed default is the reader's own answer, not a second copy")
    s.has(defaults, '{"verify-device-hits", default_verify_device_hits,',
          "the arm has a --defaults row")
    s.has(main_cpp, "HYPER_QWEN4_VERIFY_DEVICE_HITS off: =1 asks for a resident expert group's hit plan to be built",
          "the arm has a --help line")
    s.has(main_cpp, "so the plan stays on the host", "the --help line says the plan is not taken yet")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
