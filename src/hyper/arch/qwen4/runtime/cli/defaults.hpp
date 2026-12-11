// src/hyper/arch/qwen4/runtime/cli/defaults.hpp - the launcher defaults this binary was built to run with.
//
// Up to three built engines are kept and the user may roll back. An old engine launched by a newer lab must
// still start, so the engine carries its own defaults and the lab reads them from the binary instead of
// trusting its own tables. --defaults prints them: one row a key, the value, and one line saying what it sets.
//
// A lab newer than the binary must be able to ask which flags and values this build expects, so each row
// reads a default-constructed Args - the same struct the command line writes - and the print cannot drift
// from the parser. A value computed at load (a thread count, a slab) prints its compiled default and says so.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

#include "runtime/cli/cli.hpp"
#include "cache/host/expert_complement.hpp"
#include "cache/kv_host/append_ring.hpp"
#include "cache/kv_host/gather.hpp"
#include "attention/qwen4_qsa.hpp"
#include "attention/qwen4_attend_flash.hpp"
#include "model/qwen4_layout.hpp"
#include "drafter/guesses.hpp"
#include "drafter/qwen4_mtp.hpp"
#include "experts/cpu_experts.hpp"
#include "kernels/misc/gr_fast.hpp"
#include "kernels/native/native_mmvq.hpp"
#include "kernels/misc/kernels.hpp"
#include "kernels/moe/moe_persistent.hpp"
#include "kernels/verify/verify_kernels.hpp"
#include "experts/cpu_iq8.hpp"
#include "experts/cpu_q5k.hpp"
#include "experts/cpu_silu.hpp"
#include "experts/cpu_quant.hpp"
#include "gdn/qwen4_gdn.hpp"
#include "experts/brain/brain_stats.hpp"
#include "experts/brain/conductor.hpp"
#include "experts/brain/expert_predictor.hpp"
#include "experts/policy/layer_bands.hpp"
#include "experts/router_fused.hpp"
#include "ple/qwen4_ple.hpp"
#include "spec/cost_window.hpp"
#include "runtime/doorbell.hpp"
#include "runtime/net_load/executor.hpp"
#include "runtime/engine/experts/chunk_auto.hpp"
#include "runtime/engine/experts/cpu_post.hpp"
#include "runtime/engine/experts/device_hits.hpp"
#include "runtime/engine/experts/prefill_cpu_share.hpp"
#include "runtime/engine/experts/prefill_share_width.hpp"
#include "runtime/engine/experts/prefill_chunk.hpp"
#include "runtime/engine/experts/vram_hysteresis.hpp"
#include "runtime/engine/graph_split.hpp"
#include "runtime/engine/keepwarm.hpp"
#include "runtime/prompt_event_sync.hpp"
#include "platform/device.hpp"
#include "platform/gpu_tier.hpp"

#ifndef HYPER_VERSION
#define HYPER_VERSION "dev"
#endif
#ifndef HYPER_LANE
#define HYPER_LANE "dev"
#endif

namespace hyper::cli {

// One row --defaults prints: the key a launcher reads, a reader for the value this build uses with no
// flags, and a one-line meaning. The reader takes Args so it reads the parser's own default field.
struct DefaultRow {
    const char* name;
    std::string (*value)(const Args&);
    const char* meaning;
};

inline std::string default_version(const Args&) { return std::string(HYPER_VERSION); }
inline std::string default_lane(const Args&) { return std::string(HYPER_LANE); }

// The conversation disk tier's two CLI values (HYPER_QWEN4_CONV_DISK, runtime/cli/session.cpp).  They
// live here, beside the arm's compiled default, because cli.hpp's Args is the parser's own struct and
// this slice adds no shared header: args.cpp writes these two, the RAM-admission point reads them.
struct ConvDiskSetting {
    std::string dir;      ///< --conversation-cache-disk-dir; empty: no disk write
    long long mib = 0;    ///< --conversation-cache-disk-mib; 0: no budget, so no disk write
};
inline ConvDiskSetting& conv_disk_setting() {
    static ConvDiskSetting s;
    return s;
}
inline std::string default_max_context(const Args& a) { return std::to_string(a.o.max_context); }
inline std::string default_threads(const Args& a) { return std::to_string(a.o.threads); }
inline std::string default_batch(const Args& a) { return std::to_string(a.o.batch); }
inline std::string default_concurrency(const Args& a) { return std::to_string(a.o.batch + 1); }
inline std::string default_kv_slab_mib(const Args& a) { return std::to_string(a.o.kv_slab_mib); }
inline std::string default_kv_host_mib(const Args& a) { return std::to_string(a.o.kv_host_mib); }
// load.cpp:878 computes an unset window as 4 (explicit 8 measured corrupt on the RTS prompt);
// --defaults prints the effective preset value the lab lays over its row, never the raw 0 sentinel.
inline std::string default_window(const Args& a) { return std::to_string(a.o.window == 0 ? 4 : a.o.window); }
inline std::string default_tail_skip(const Args& a) { return std::to_string(a.o.tail_skip); }
inline std::string default_expert_swaps(const Args& a) { return std::to_string(a.o.expert_swaps); }
// Preset-core rows (2026-12-11 compat precheck): every field a lab preset
// sets has a row here, read from the same Options/Args field the parser fills.
inline std::string default_kv(const Args& a) { return kv_format_help(a.o.kv_format); }
inline std::string default_kv_whole(const Args& a) { return a.o.kv_grow ? "off" : "on"; }
inline std::string default_kv_rotate(const Args& a) { return a.o.kv_rotate ? "on" : "off"; }
inline std::string default_prompt_batch(const Args& a) { return std::to_string(a.o.prompt_batch); }
inline std::string default_mtp(const Args& a) { return a.mtp_on ? "on" : "off"; }
inline std::string default_mtp_guesses(const Args& a) { return std::to_string(a.mtp_guesses); }
inline std::string default_ngram(const Args& a) { return a.ngram_on ? "on" : "off"; }
inline std::string default_ngram_guesses(const Args& a) { return std::to_string(a.ngram_guesses); }
inline std::string default_ngram_match(const Args& a) { return std::to_string(a.ngram_match); }
inline std::string default_ram_experts(const Args& a) { return std::to_string(a.o.ram_experts_mib); }
inline std::string default_vram_reserve(const Args& a) { return std::to_string(a.o.vram_reserve_mib); }
inline std::string default_phase_prefill(const Args& a) { return std::to_string(a.o.phase_prefill_mib); }
inline std::string default_phase_decode(const Args& a) { return std::to_string(a.o.phase_decode_mib); }
inline std::string default_stage_mib(const Args& a) { return std::to_string(a.o.expert_stage_mib); }
inline std::string default_draft(const Args& a) { return a.o.draft ? "on" : "off"; }

// The Qwen4 knobs are the unit's own defaults, not argv fields: read the same constants the loader seeds.
inline std::string default_ple_cache_mb(const Args&) {
    return std::to_string(qwen4::kPleDefaultCacheBytes >> 20);
}
inline std::string default_qsa_top(const Args&) { return std::to_string(qwen4::kQsaTopBlocks); }
inline std::string default_idx_kv(const Args&) {
    switch (qwen4::kQsaCacheDefault) {
        case qwen4::QsaCacheFmt::kQ8_0: return "q8_0";
        case qwen4::QsaCacheFmt::kF16: return "f16";
        case qwen4::QsaCacheFmt::kQ4_0: return "q4_0";
    }
    return "q4_0";
}

// The boolean arms and numbers whose default is decided inside the file that reads them.  Naming each one here, beside
// the row that prints it, keeps --defaults and the test reading one value instead of a copy; the comment names the
// file and rule the constant stands for.  None of these is read from the environment: --defaults prints what this
// build does with the variable unset, never what one shell set.
inline constexpr bool kEnvSelAsyncDefault = true;      // model/attend.cpp: on unless HYPER_QWEN4_SEL_ASYNC=0/off/no
// runtime/engine/load.cpp: the arm is OFF by default since 2026-12-11 (owner rig A/B: brain on rotted
// output progressively across requests; brain off coherent). Only the exact word "1" (HYPER_BRAIN=1)
// arms it. The member still starts false (runtime/engine.hpp, `bool brain_on_ = false`); load() sets
// it true where the pool and lookahead exist and the arm is on.
inline constexpr bool kEnvBrainDefault = false;
// experts/brain/brain_stats.hpp: parse_stats_armed() takes only 1/on/yes, so this build prints nothing.
inline constexpr bool kEnvBrainStatsDefault = false;
// runtime/engine/load.cpp: HYPER_QWEN4_BRAIN_READERS=1 prices budget() at pool_threads_.size(), the pool's real
// reader count; =0 or unset keeps the conductor's one-reader default, so budget() is unchanged.
inline constexpr bool kEnvBrainReadersDefault = false;
// experts/brain/conductor.hpp: HYPER_QWEN4_BRAIN_EVICT_ROOM=1 asks plan_preloads() for the tick's cap minus the
// evict block's allowance (one slot a planned layer), so eviction is reachable; =0 or unset asks for the whole
// cap, today's arithmetic.
inline constexpr bool kEnvBrainEvictRoomDefault = false;
inline constexpr bool kEnvCacheDecayDefault = true;    // experts/brain/conductor.cpp: on unless CACHE_DECAY=0/off/no
inline constexpr bool kEnvPleSplitDefault = true;      // ple/reader/qwen4_ple_reader.cpp: on unless PLE_SPLIT=0/off/no
inline constexpr bool kEnvPleLatencyDefault = true;    // ple/reader/qwen4_ple_reader.cpp: on unless PLE_LATENCY=0/off/no
inline constexpr bool kEnvCacheFloorDefault = true;    // experts/cache_size.cpp: only HYPER_QWEN4_CACHE_FLOOR=0 turns it off
inline constexpr bool kEnvAdaptWindowDefault = true;   // engine/decode.cpp: only 0/off/no turns the gear off
// spec/cost_window.hpp: the cost-aware MTP verify window is ON by default (2026-12-10 speed pass);
// only 0/off/no disarms it. It chooses which rows are verified and nothing else (TODO.md N4).
inline constexpr bool kEnvSpecCostDefault = true;
// model/qwen4_layout.hpp (kv_snapshot_pack_armed) + model/attend_store.cpp: the lossless snapshot pack is
// OFF, and only the exact word "1" (HYPER_QWEN4_KV_SNAPSHOT_PACK=1) arms it.  Off is today's snapshot
// byte for byte; on drops the saved pooled-indexer padding (7,326 vs 7,920 B/tok at the defaults).
inline constexpr bool kEnvKvSnapshotPackDefault = false;
// drafter/qwen4_mtp.hpp: DFlash2 is OFF, and only the exact word "1" (HYPER_QWEN4_DFLASH2=1) arms it;
// slice 1 has no loader, tap capture or forward, so the session seam still runs block 40 (TODO.md R2).
inline constexpr bool kEnvDflash2Default = false;
// runtime/cli/session.hpp: DMTP is OFF, and only the exact word "1" (HYPER_QWEN4_DMTP=1) arms it;
// slice 1 has no loader, tap capture or forward, so the session seam still runs block 40 (TODO.md
// R3; qwen4-upstream/dmtp-vs-ours.md).
inline constexpr bool kEnvDmtpDefault = false;
// runtime/cli/session.hpp: the subset-prob gate is OFF, and only the exact word "1"
// (HYPER_QWEN4_SUBSET_PROB_GATE=1) arms it; gated (with the head subset on) a session draft
// prob reaches no pricing consumer, and unset keeps today's inflated-prob calls byte for byte.
inline constexpr bool kEnvSubsetProbGateDefault = false;
// runtime/cli/session.cpp: the conversation disk tier is OFF, and only the exact word "1"
// (HYPER_QWEN4_CONV_DISK=1) arms it; unset, empty and every other word keep today's RAM-only
// admission path, with not one ParkStore call.  Slice 2 writes QPS2 (rows + checkpoint meta +
// digest) on admission grant and resumes at at==0 via the disk_restore hook (identity-first,
// QPS1 refused by name, any refusal = re-read); every write is capped by
// --conversation-cache-disk-mib.
inline constexpr bool kEnvConvDiskDefault = false;
// runtime/engine.cpp (lin_raw, the dense projection door): the lin path instrument is OFF, and only the exact
// word "1" (HYPER_QWEN4_LIN_PATH=1) arms it.  It prints one line a decision - the weight's type and shape, the
// call's tokens and the path this build resolves for it - for the first 64 decisions of a process, then one
// suppress line; no arithmetic, allocation or launch moves.  The reader lives beside lin_raw, so this constant
// is the compiled default it reads with the variable unset, and the row below prints it.
inline constexpr bool kEnvLinPathDefault = false;
// runtime/engine/experts/rows.cpp (moe_rows, the expert down dispatch): the rows path instrument is OFF, and only
// the exact word "1" (HYPER_QWEN4_ROWS_PATH=1) arms it.  It prints one line a down dispatch - the site (a cached
// class run or a staged round), the launch's matrices, the rows its activation covers, its widest expert and the
// path taken (mmq today) - for the first 64 dispatches of a process, then one suppress line; no arithmetic,
// allocation or launch moves.  The reader lives beside moe_rows, so this constant is the compiled default it
// reads with the variable unset, and the row below prints it.
inline constexpr bool kEnvRowsPathDefault = false;
// runtime/engine/experts/rows.cpp (moe_rows, F3 S1): the GPU histogram shadow is OFF, and only the exact word
// "1" (HYPER_QWEN4_GPU_GROUP=1) arms it.  Armed, moe_route_hist() counts the card-resident picks beside the
// host's count_routed_ids() and the two are compared (mismatch counter + one stderr line); the host counts stay
// the grouping's counts, so no launch moves.  Slice S1 of qwen4-upstream/gpu-grouping-f3-design.md.
inline constexpr bool kEnvGpuGroupDefault = false;
// kernels/native/native_mmvq.cu (the F2 rows-down wrapper, native_mmvq_rows_down): the rows-down down GEMM over a
// prompt class's grouped rows - one expert a grid.y slice, each expert's EXACT row count instead of the class's
// padded tile width (r.most) - is OFF, and only the exact word "1" (HYPER_QWEN4_ROWS_DOWN=1) arms it.  DEAD
// until the rows.cpp switch (F3-S4 + the HYPER_QWEN4_ROWS_PATH measurement): no caller in rows.cpp today, and the
// fallback is today's two mmq_->mul statements, byte for byte.  The reader lives beside the kernel, so this
// constant is the compiled default it reads with the variable unset, and the row below prints it.
inline constexpr bool kEnvRowsDownDefault = false;
// runtime/engine/experts/moe.cpp (q81_epilogue_arm) and kernels/misc/kernels.cu (experts_act_q8_1): the routed MoE act
// and its Q8_1 image in one launch - the fused kernel writes the Q8_1 image directly and h_ is not written - is OFF,
// and only the exact word "1" (HYPER_QWEN4_Q81_EPILOGUE=1) arms it.  A GELU layer and a width that is not a multiple
// of 32 keep today's act + quantize pair byte for byte, as does an unset variable.  The reader lives beside moe.cpp,
// so this constant is the compiled default it reads with the variable unset, and the row below prints it.
inline constexpr bool kEnvQ81EpilogueDefault = false;
// runtime/engine/capture_probe.hpp: the C-1 capture legality probe is OFF, and only the exact word "1"
// (HYPER_QWEN4_CAPTURE_PROBE=1) arms it; unset is the compiled default, off, and any other word leaves it off.
// A probe build is for evidence, so the arm stays off until its own runs are recorded; the reader lives
// beside the probe, so this constant is the compiled default it reads with the variable unset.
inline constexpr bool kEnvCaptureProbeDefault = false;
// runtime/engine/load.cpp: the bundled expert profile auto-load is ON by default; only the exact word
// "0" (HYPER_QWEN4_AUTO_EXPERT_PROFILE=0) keeps the cold start, unset or any other word loads it.
inline constexpr bool kEnvAutoExpertProfileDefault = true;
// runtime/engine/load.cpp: the KV-to-host trade arms unless the word is exactly "0"
// (HYPER_AUTOTUNE_EXPERTS=0), so this build's answer is on.
inline constexpr bool kEnvAutotuneExpertsDefault = true;
// runtime/engine/load.cpp: the transfer scheduler arms only on the exact word "1"
// (HYPER_SCHEDULE=1); unset, empty and every other word leave it off.
inline constexpr bool kEnvScheduleDefault = false;
inline constexpr bool kEnvPhaseWarmDefault = true;     // engine/prompt.cpp: only HYPER_QWEN4_PHASE_WARM=0 restores the swap
inline constexpr bool kEnvPrefillRoomDefault = true;   // experts/vram_hysteresis.hpp: only HYPER_QWEN4_PREFILL_ROOM=0 caps the read at the floor
inline constexpr bool kEnvRingGuardDefault = true;     // model/attend_store.cpp: only HYPER_QWEN4_RING_GUARD=0 appends an unkept row
inline constexpr bool kEnvPrefillStageDefault = true;  // engine/stage.cpp: only HYPER_QWEN4_PREFILL_STAGE=0 asks layer by layer
inline constexpr bool kEnvStageRingDefault = false;    // engine/stage.cpp: only HYPER_QWEN4_STAGE_RING=1 stages through the pinned ring
inline constexpr bool kEnvChunkAutoDefault = qwen4::kChunkAutoDefault;  // experts/chunk_auto.hpp: only =1 enables it
inline constexpr int kEnvDraftMaxDefault = 3;          // engine/decode.cpp: unset, empty or not 1..8 keeps 3
inline constexpr bool kEnvPleMmapDefault = qwen4::kPleMmapDefault;  // ple/qwen4_ple.hpp: mapping is the default
// ple/reader/qwen4_ple_reader.cpp: HYPER_PLE_RAM=1 is an opt-in OS file-cache preload of the mapped table;
// off/unset streams pages on demand and never makes a private or VRAM resident copy.
inline constexpr bool kEnvPleRamDefault = false;
// ple/qwen4_ple.hpp: ON by default (kPleEarlyIssueDefault); only the exact word "0" leaves the issue at layer 0's
// head, and the reader is model/qwen4.cpp's own rule.
inline constexpr bool kEnvPleEarlyIssueDefault = qwen4::kPleEarlyIssueDefault;
// ple/reader/qwen4_ple_reader.cpp (open_impl): off (0) unless HYPER_QWEN4_PLE_CACHE_ROWS=N with N > 0;
// unset keeps the passed budget (608 MiB default, or --ple-cache-mb / HYPER_QWEN4_PLE_CACHE_MB).
inline constexpr long long kEnvPleCacheRowsDefault = 0;
inline constexpr bool kEnvPleDefault = true;           // model/loader.cpp: only HYPER_QWEN4_PLE=0 disables it
inline constexpr int kEnvQsaModeDefault = 1;           // model/loader.cpp: unset is mode 1, sparse above 2048
// runtime/cache_plan.hpp: a bind is a pointer swap unless HYPER_QWEN4_FAST_BIND=0 (owner order 2026-12-10).
inline constexpr bool kEnvFastBindDefault = true;
// qwen4.hpp: the one-call head runs unless HYPER_QWEN4_BATCH_HEADS=0 (owner order 2026-12-10).
inline constexpr bool kEnvBatchHeadsDefault = true;
// runtime/cli/serve.cpp: the multi-segment batch window is OFF, and only a word other than 0/off/no arms
// it (HYPER_QWEN4_MULTI_SEG_BATCH=1); slice 1 carries the arm and its dispatch, so an armed step logs the
// blocker once and runs today's per-row launches (TODO.md R1).
inline constexpr bool kEnvMultiSegBatchDefault = false;
// experts/policy/layer_bands.hpp: off unless HYPER_QWEN4_LAYER_BANDS=1.  The row reads the module's constant.
inline constexpr bool kEnvLayerBandsDefault = hyper::core::kLayerBandsDefault;

// hyper_connections/qwen4_hc.cu: the readers use env_on() (unset arms, "0" disarms), so both arms are ON
// by default; they act inside the fused read only (HYPER_QWEN4_HC_FUSED, itself on by default).
inline constexpr bool kEnvHcTwoLaunchDefault = true;
inline constexpr bool kEnvHcRpw1Default = true;
// hyper_connections/qwen4_hc.cu: hc_merge_inject_enabled() takes the one-launch merge+inject by default
// (2026-12-10 speed pass); only the exact word "0" (HYPER_QWEN4_HC_MERGE_INJECT=0) disarms it.
inline constexpr bool kEnvHcMergeInjectDefault = true;
// kernels/verify/verify_kernels.cu: on unless HYPER_MULTI_BLOCK_ARGMAX=0; the multi-block greedy pick, used where
// the lane's argmax_rows tier is on.
inline constexpr bool kEnvMultiBlockArgmaxDefault = true;
// kernels/verify/verify_kernels.hpp: gdn_ab_unroll_on() is ON by default (2026-12-10 speed pass);
// only the exact word "0" (HYPER_QWEN4_GDN_AB_UNROLL=0) disarms it. The adapted SMALL_UNR bit1
// unroll (jj<8 @2048) keeps arithmetic identical to the runtime loop.
inline constexpr bool kEnvGdnAbUnrollDefault = true;

// The route, tier and decode arms that used to keep a private copy of their default in the file that reads them.
// Each lives here once, and the reader and --defaults both read this value; the comment names the file and what
// =0 (or, for an arm off by default, =1) restores.  An arm whose reader header is compiled on its own (cpu_down,
// netload_exec, attn_fast) keeps its constant there, beside the reader, as cpu_spin does; the rows below read it.
inline constexpr bool kEnvDeviceRouteDefault = true;   // runtime/engine/experts/moe.cpp: =0 restores the host route and its fence
inline constexpr bool kEnvMixedRouteDefault = true;    // runtime/engine/experts/moe.cpp: =0 restores the host route and its fence
inline constexpr bool kEnvMissPromoteDefault = true;   // runtime/engine/experts/moe.cpp: =0 asks for a miss only at the next eval's follow()
inline constexpr bool kEnvTierPlanDefault = false;     // experts/brain/tier_plan.hpp: plan_tiers() has no caller yet; =1 arms it once wired
inline constexpr bool kEnvHostPathDefault = true;      // runtime/cli/session.cpp: =0 restores the heap of the k best
inline constexpr bool kEnvStepDrainDefault = true;     // runtime/engine/decode.cpp: =0 restores the three full stream drains

// A boolean arm prints "on" or "off".  The two number forms keep --defaults a stable, parseable text: a float as its
// shortest decimal and the gear period at one place.
inline std::string default_on_off(bool on) { return on ? "on" : "off"; }
inline std::string default_shortest(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}
inline std::string default_one_place(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", v);
    return b;
}
// The boolean reader above, taken by reference: a constant that a reader only declares is odr-used here, so the one
// inline definition above is emitted for that reader to link against.
inline std::string default_arm(const bool& on) { return on ? "on" : "off"; }

// The pinned host complement of the VRAM expert cache: off unless HYPER_QWEN4_EXPERT_COMPLEMENT=1.  The row reads
// the module's own compiled constant, so a change there moves the printed default with it.
inline std::string default_expert_complement(const Args&) {
    return default_on_off(hyper::qwen4::host::kExpertComplementDefault);
}

inline std::string default_slots_warp(const Args&) {
    // native_mmvq.cu: native_mmvq_slots_wide() is OFF by default since 2026-12-11 (output
    // corruption in a same-binary A/B); =1 is the explicit opt-in.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_SLOTS_WARP");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return default_on_off(on);
}

inline std::string default_expert_fetch(const Args&) {
    // experts/policy/value.cpp: fetch_armed() over HYPER_QWEN4_EXPERT_FETCH, on by default.
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_EXPERT_FETCH");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return default_on_off(on);
}

inline std::string default_moe_persistent(const Args&) {
    // kernels/moe/moe_persistent.hpp: moe_persistent_armed() over HYPER_QWEN4_MOE_PERSISTENT; OFF by default since 2026-12-11 (output corruption A/B), =1/on/yes/true opts in.
    return default_on_off(hyper::qwen4::moe_persistent_on());
}

inline std::string default_gr_fast(const Args&) {
    // kernels/misc/gr_fast.hpp: gr_fast_on() over HYPER_QWEN4_GR_FAST, on by default (2026-12-10 speed pass), only the exact word "0" disarms it.
    return default_on_off(hyper::qwen4::gr_fast_on());
}

inline std::string default_prompt_event_sync(const Args&) {
    // runtime/prompt_event_sync.hpp: prompt_event_sync_on() over HYPER_QWEN4_PROMPT_EVENT_SYNC, ON by default;
    // only the exact word "0" disarms it.
    return default_on_off(hyper::qwen4::prompt_event_sync_on());
}

inline std::string default_decode_event_sync(const Args&) {
    // runtime/prompt_event_sync.hpp: decode_event_sync_on() over HYPER_QWEN4_DECODE_EVENT_SYNC, ON by default;
    // only the exact word "0" disarms it.
    return default_on_off(hyper::qwen4::decode_event_sync_on());
}

inline std::string default_gemv_group(const Args&) {
    // moe.cpp: gemv_group static defaults to 32 (= kSlots when wide, capped to 8 otherwise); =1 is the control.
    const int n = 32;
    return std::to_string(n);
}

// The environment arms.  Where the file that reads the arm has a parse helper, the reader calls it with a null value
// so the printed default is that helper's own answer, not a second copy of the rule; where the rule is inline in a
// .cpp, the named constant above is the one place it lives for this table and the test.
inline std::string default_doorbell(const Args&) {
    return default_on_off(hyper::doorbell::parse_armed(nullptr));
}
inline std::string default_router_fused(const Args&) {
    return default_on_off(hyper::router_fused::parse_armed(nullptr));
}
inline std::string default_fused_pick(const Args&) {
    // The rule is inline in session.hpp's generate loop (HYPER_QWEN4_FUSED_PICK=0 disarms); mirror it here.
    const char* v = std::getenv("HYPER_QWEN4_FUSED_PICK");
    return default_on_off(!(v != nullptr && v[0] == '0'));
}
inline std::string default_pick_split(const Args&) {
    // kernels/misc/kernels.cu: pick_split_parse() reads HYPER_QWEN4_PICK_SPLIT; ask that helper with it unset,
    // so the printed default is the dispatch's own answer, not a second copy of the rule.
    return default_on_off(hyper::pick_split_parse(nullptr));
}
inline std::string default_basinkv_gather(const Args&) {
    // cache/kv_host/gather.cu: basinkv_gather_parse() reads HYPER_QWEN4_BASINKV_GATHER and only the
    // word "1" arms it; ask that helper with the variable unset, so the printed default is the
    // dispatch's own answer and not a second copy of the rule.
    return default_on_off(hyper::kv_host::basinkv_gather_parse(nullptr));
}
inline std::string default_sel_async(const Args&) { return default_on_off(kEnvSelAsyncDefault); }
inline std::string default_cpu_post(const Args&) {
    return default_on_off(hyper::cpu_post::parse_armed(nullptr));
}
inline std::string default_cpu_pipe(const Args&) {
    return default_on_off(hyper::cpu_pipe::parse_armed(nullptr));
}
inline std::string default_cpu_spin(const Args&) {
    // The pool's own compiled default, the one constant it reads (experts/cpu_experts.hpp).
    return default_on_off(hyper::cpu_spin::armed_with(nullptr, hyper::cpu_spin::kEnvCpuSpinDefault));
}
inline std::string default_cache_decay(const Args&) { return default_on_off(kEnvCacheDecayDefault); }
inline std::string default_brain(const Args&) {
    static_assert(!kEnvBrainDefault, "the brain is off by default since 2026-12-11 (progressive rot A/B)");
    return default_arm(kEnvBrainDefault);
}
inline std::string default_brain_stats(const Args&) {
    // experts/brain/brain_stats.hpp owns the arm's rule; ask it with the variable unset, so the printed default
    // is the reader's own answer and not a second copy of the rule.
    static_assert(!kEnvBrainStatsDefault, "the brain stats arm is off by default");
    return default_on_off(hyper::expert_brain::parse_stats_armed(nullptr));
}
inline std::string default_brain_readers(const Args&) { return default_arm(kEnvBrainReadersDefault); }
inline std::string default_brain_evict_room(const Args&) {
    // experts/brain/conductor.hpp owns the arm's rule; ask it with the variable unset, so the printed default
    // is the reader's own answer and not a second copy of the rule.
    static_assert(!kEnvBrainEvictRoomDefault, "the evict-room arm is off by default");
    return default_on_off(hyper::expert_brain::parse_evict_room_armed(nullptr));
}
inline std::string default_head_subset(const Args&) {
    return default_on_off(hyper::qwen4::head_subset_on(nullptr));
}
inline std::string default_ple_split(const Args&) { return default_on_off(kEnvPleSplitDefault); }
inline std::string default_ple_latency(const Args&) { return default_on_off(kEnvPleLatencyDefault); }
inline std::string default_ple_ram(const Args&) { return default_on_off(kEnvPleRamDefault); }
inline std::string default_ple_early_issue(const Args&) { return default_on_off(kEnvPleEarlyIssueDefault); }
inline std::string default_ple_cache_rows(const Args&) { return std::to_string(kEnvPleCacheRowsDefault); }
inline std::string default_fast_bind(const Args&) { return default_on_off(kEnvFastBindDefault); }
inline std::string default_batch_heads(const Args&) { return default_on_off(kEnvBatchHeadsDefault); }
inline std::string default_multi_seg_batch(const Args&) {
    // runtime/cli/serve.cpp owns the arm's rule; this constant is the one place the compiled default
    // lives, and the reader falls back to it with the variable unset, so the row cannot drift.
    static_assert(!kEnvMultiSegBatchDefault, "the multi-segment batch window is off by default");
    return default_on_off(kEnvMultiSegBatchDefault);
}
inline std::string default_conv_disk(const Args&) {
    // runtime/cli/session.cpp: conv_disk_armed() takes only the exact word "1", so this build is off.
    static_assert(!kEnvConvDiskDefault, "the conversation disk tier is off by default");
    return default_on_off(kEnvConvDiskDefault);
}
inline std::string default_conv_disk_dir(const Args&) {
    // --conversation-cache-disk-dir: there is no compiled directory; empty means no disk write.
    return std::string();
}
inline std::string default_conv_disk_mib(const Args&) {
    // --conversation-cache-disk-mib: 0 is no budget, so no disk write.
    return std::string("0");
}
inline std::string default_keepwarm(const Args&) {
    return default_on_off(hyper::keepwarm::flag_from_env(nullptr) == hyper::keepwarm::Flag::kOn);
}
inline std::string default_cache_floor(const Args&) { return default_on_off(kEnvCacheFloorDefault); }
// kernels/native/native_mmvq.cu: the split-K arm, off unless HYPER_QWEN4_SPLITK=2|4|8.  It is wired in the dense
// matvec and in the decode expert gate/up/down; the arm at 2 measured 7.4% slower on 2026-12-10 (TODO.md), so it
// stays off and its value prints the arm the binary would run with.
inline std::string default_splitk(const Args&) {
    const int n = hyper::kernels::native_mmvq_splitk();
    return n > 1 ? std::to_string(n) : "off";
}
inline std::string default_layer_bands(const Args&) { return default_on_off(kEnvLayerBandsDefault); }
inline std::string default_adapt_window(const Args&) { return default_on_off(kEnvAdaptWindowDefault); }
inline std::string default_spec_cost(const Args&) {
    // spec/cost_window.hpp: spec_cost_armed() is the one place the arm's rule lives; a null value is unset.
    static_assert(kEnvSpecCostDefault, "the cost-aware window is on by default");
    return default_on_off(hyper::spec::spec_cost_armed(nullptr));
}
inline std::string default_kv_snapshot_pack(const Args&) {
    // model/qwen4_layout.hpp: kv_snapshot_pack_armed() is the one place the arm's rule lives; a null
    // value is unset, so the printed default is the helper's own answer, not a copy.
    static_assert(!kEnvKvSnapshotPackDefault, "the KV snapshot pack is off by default");
    return default_on_off(qwen4::kv_snapshot_pack_armed(nullptr));
}
inline std::string default_dflash2(const Args&) {
    // drafter/qwen4_mtp.hpp: dflash2_armed() is the one place the arm's rule lives; a null value is unset.
    static_assert(!kEnvDflash2Default, "DFlash2 is off by default");
    return default_on_off(hyper::qwen4::dflash2_armed(nullptr));
}
inline std::string default_dflash2_model(const Args& a) {
    // --dflash2-model: no compiled path; empty (this build's no-flag value) is the default, and with
    // HYPER_QWEN4_DFLASH2_MODEL also unset the armed load opens nothing.  Read from the parser's own
    // field beside draft_model, so the printed default cannot drift from the flag's default.
    return a.o.dflash2_model;
}
inline std::string default_dmtp(const Args&) {
    // runtime/cli/session.hpp: dmtp_armed() is the one place the arm's word rule lives, and it is exact
    // "1" only; the reader lives beside the seam it dispatches, so the compiled constant is printed here.
    static_assert(!kEnvDmtpDefault, "DMTP is off by default");
    return default_on_off(kEnvDmtpDefault);
}
inline std::string default_subset_prob_gate(const Args&) {
    // runtime/cli/session.hpp: subset_prob_gate_armed() is the one place the arm's word rule lives, and
    // it is exact "1" only; the gate lives beside the seam it gates, so the compiled constant is printed.
    static_assert(!kEnvSubsetProbGateDefault, "the subset prob gate is off by default");
    return default_on_off(kEnvSubsetProbGateDefault);
}
inline std::string default_lin_path(const Args&) {
    // runtime/engine.cpp: lin_path_env() is the one place the arm's word rule lives, and it is exact "1" only;
    // the reader lives beside lin_raw, so the compiled constant is printed here.
    static_assert(!kEnvLinPathDefault, "the lin path instrument is off by default");
    return default_on_off(kEnvLinPathDefault);
}
inline std::string default_rows_path(const Args&) {
    // runtime/engine/experts/rows.cpp: rows_path_env() is the one place the arm's word rule lives, and it is exact
    // "1" only; the reader lives beside moe_rows, so the compiled constant is printed here.
    static_assert(!kEnvRowsPathDefault, "the rows path instrument is off by default");
    return default_on_off(kEnvRowsPathDefault);
}
inline std::string default_gpu_group(const Args&) {
    // runtime/engine/experts/rows.cpp: gpu_group_env() is the one place the arm's word rule lives, and it is exact
    // "1" only; the reader lives beside moe_rows, so the compiled constant is printed here.
    static_assert(!kEnvGpuGroupDefault, "the gpu group hist shadow is off by default");
    return default_on_off(kEnvGpuGroupDefault);
}
inline std::string default_rows_down(const Args&) {
    // kernels/native/native_mmvq.cu: native_mmvq_rows_down_armed() is the one place the arm's word rule lives, and
    // it is exact "1" only; the reader lives beside the kernel, so the compiled constant is printed here.
    static_assert(!kEnvRowsDownDefault, "the rows-down kernel is off by default");
    return default_on_off(kEnvRowsDownDefault);
}
inline std::string default_q81_epilogue(const Args&) {
    // runtime/engine/experts/moe.cpp: q81_epilogue_arm() is the one place the arm's word rule lives, and it is exact
    // "1" only; the reader lives beside the fused dispatch, so the compiled constant is printed here.
    static_assert(!kEnvQ81EpilogueDefault, "the q8_1 epilogue arm is off by default");
    return default_on_off(kEnvQ81EpilogueDefault);
}
inline std::string default_capture_probe(const Args&) {
    // runtime/engine/capture_probe.hpp: parse_armed() is the one place the arm's word rule lives, and it is exact
    // "1" only; the reader lives beside the probe, so the compiled constant is printed here.
    static_assert(!kEnvCaptureProbeDefault, "the capture probe is off by default");
    return default_on_off(kEnvCaptureProbeDefault);
}
inline std::string default_auto_expert_profile(const Args&) {
    // runtime/engine/load.cpp: auto-load is on unless the word is exactly "0", so this build's answer is on.
    static_assert(kEnvAutoExpertProfileDefault, "the auto expert profile arm is on by default");
    return default_on_off(kEnvAutoExpertProfileDefault);
}
inline std::string default_autotune_experts(const Args&) {
    // runtime/engine/load.cpp: the trade is on unless the word is exactly "0"
    // (HYPER_AUTOTUNE_EXPERTS=0), so this build's answer is on.
    static_assert(kEnvAutotuneExpertsDefault, "the autotune expert sizing trade is on by default");
    return default_on_off(kEnvAutotuneExpertsDefault);
}
inline std::string default_schedule(const Args&) {
    // runtime/engine/load.cpp: schedule_on_ takes only the exact word "1", so this build's answer is off.
    static_assert(!kEnvScheduleDefault, "the transfer scheduler is off by default");
    return default_on_off(kEnvScheduleDefault);
}
inline std::string default_phase_warm(const Args&) { return default_on_off(kEnvPhaseWarmDefault); }
inline std::string default_prefill_room(const Args&) { return default_on_off(kEnvPrefillRoomDefault); }
inline std::string default_ring_guard(const Args&) { return default_on_off(kEnvRingGuardDefault); }
inline std::string default_kv_async(const Args&) { return default_on_off(kv_host::AppendRing::parse_armed(nullptr)); }
inline std::string default_prefill_stage(const Args&) { return default_on_off(kEnvPrefillStageDefault); }
inline std::string default_prefill_cpu_share(const Args&) {
    // runtime/engine/experts/prefill_cpu_share.hpp: unset is 32 (the worker ceiling); =0 is the
    // control arm and keeps the auto count the one pool sizes to.
    return std::to_string(hyper::prefill_cpu_share::parse(nullptr));
}
inline std::string default_prefill_share_nt(const Args&) {
    // runtime/engine/experts/prefill_share_width.hpp: the per-expert token width, off (0) by
    // default; today's share takes every routed expert the card lacks whatever the chunk routed to it.
    return std::to_string(hyper::prefill_share_width::parse(nullptr));
}
inline std::string default_prefill_chunk(const Args&) {
    // runtime/engine/experts/prefill_chunk.hpp: HYPER_QWEN4_PREFILL_CHUNK unset or "0" keeps today's
    // 1024-row chunk (qwen4::kChunkDefault); ask the arm's own parser with the variable unset, so the
    // printed default is the parser's answer, not a copy.
    return std::to_string(hyper::prefill_chunk::parse(nullptr).rows);
}
inline std::string default_stage_ring(const Args&) { return default_on_off(kEnvStageRingDefault); }
inline std::string default_device_route(const Args&) { return default_arm(kEnvDeviceRouteDefault); }
inline std::string default_mixed_route(const Args&) { return default_arm(kEnvMixedRouteDefault); }
inline std::string default_tier_plan(const Args&) { return default_arm(kEnvTierPlanDefault); }
inline std::string default_netload_exec(const Args&) { return default_arm(hyper::net_load::kEnvNetloadExecDefault); }
inline std::string default_graph_split(const Args&) {
    // runtime/engine/graph_split.hpp owns both the arm's rule and the boundary; ask it with the variable
    // unset, so the printed default is that header's own answer and not a second copy of the rule.
    return default_on_off(hyper::qwen4::graph_split::parse_armed(nullptr));
}
inline std::string default_verify_device_hits(const Args&) {
    // runtime/engine/experts/device_hits.hpp owns the arm's rule and the boundary; ask it with the variable
    // unset, so the printed default is that header's own answer and not a second copy of the rule.
    return default_on_off(hyper::qwen4::device_hits::parse_armed(nullptr));
}
inline std::string default_cpu_down(const Args&) { return default_arm(hyper::cpu_down::kEnvCpuDownDefault); }
inline std::string default_cpu_q4k8(const Args&) { return default_arm(hyper::cpu_q4k8::kEnvCpuQ4k8Default); }
inline std::string default_cpu_q5k(const Args&) { return default_arm(hyper::cpu_q5k::kEnvCpuQ5kDefault); }
inline std::string default_cpu_silu(const Args&) { return default_arm(hyper::cpu_silu::kEnvCpuSiluVecDefault); }
inline std::string default_cpu_quant_vec(const Args&) { return default_arm(hyper::cpu_quant::kEnvCpuQuantVecDefault); }
inline std::string default_host_path(const Args&) { return default_arm(kEnvHostPathDefault); }
inline std::string default_attn_fast(const Args&) { return default_arm(hyper::qwen4::kEnvAttnFastDefault); }
inline std::string default_qsa_multi(const Args&) {
    // attention/qwen4_qsa.hpp: the long decode arm (HYPER_QWEN4_QSA_MULTI) is off, and a build without the
    // multi-CTA pair cannot arm it at all (kQsaMultiKernels).  The row reads the compiled constants, never a
    // shell's variable, so --defaults prints this build's own answer.
    return default_on_off(qwen4::kQsaMultiKernels && qwen4::kQsaMultiArmDefault);
}
inline std::string default_step_drain(const Args&) { return default_arm(kEnvStepDrainDefault); }
inline std::string default_miss_promote(const Args&) { return default_arm(kEnvMissPromoteDefault); }
inline std::string default_hc_two_launch(const Args&) { return default_on_off(kEnvHcTwoLaunchDefault); }
inline std::string default_hc_rpw1(const Args&) { return default_on_off(kEnvHcRpw1Default); }
inline std::string default_hc_merge_inject(const Args&) { return default_on_off(kEnvHcMergeInjectDefault); }
inline std::string default_multi_block_argmax(const Args&) { return default_on_off(kEnvMultiBlockArgmaxDefault); }
inline std::string default_gdn_step_split(const Args&) { return default_on_off(hyper::qwen4::gdn_step_split_arm_on(nullptr)); }
inline std::string default_gdn_ab_unroll(const Args&) {
    // kernels/verify/verify_kernels.hpp: gdn_ab_unroll_on() is the one place the arm's rule lives
    // (on by default, only "0" disarms, read once there); this build's answer is on.
    static_assert(kEnvGdnAbUnrollDefault, "the GDN a/b unroll is on by default");
    return default_on_off(hyper::kernels::gdn_ab_unroll_on());
}
inline std::string default_expert_predict(const Args&) {
    return default_arm(hyper::expert_brain::kEnvExpertPredictDefault);
}

// The value settings an arm changes.  Each reads the same field or constant the engine runs with, so a changed
// default moves the printed row with it.
inline std::string default_draft_max(const Args&) { return std::to_string(kEnvDraftMaxDefault); }
inline std::string default_chunk_auto(const Args&) { return default_on_off(kEnvChunkAutoDefault); }

/// b75c4e75b2, reduced to this engine's knob: the sm_86 draft-confidence default applies only on the Ampere consumer
/// lane, and only when kMtpSm86DraftConfDefault is compiled on.  Pure on purpose, so a host test can ask any lane
/// without a card; main.cpp and the row below both call it, so the parser and --defaults cannot drift.
inline float mtp_min_p_default_for_lane(int cc) {
    if constexpr (qwen4::kMtpSm86DraftConfDefault) {
        if (hyper::core::lane_is_ampere_consumer(cc)) return qwen4::kMtpDraftConfSm86;
    }
    return qwen4::kMtpDraftMinP;
}
inline std::string default_mtp_min_p(const Args& a) {
    if constexpr (qwen4::kMtpSm86DraftConfDefault) {
        return default_shortest((double) mtp_min_p_default_for_lane(
            hyper::core::device_cc(hyper::core::primary_device())));
    }
    return default_shortest((double) a.o.mtp_min_p);
}
inline std::string default_mtp_top_p(const Args& a) { return default_shortest((double) a.o.mtp_top_p); }
inline std::string default_mtp_temperature(const Args& a) { return default_shortest((double) a.o.mtp_temperature); }
inline std::string default_mtp_max_depth(const Args& a) { return std::to_string(a.o.mtp_max_depth); }
inline std::string default_cache_floor_slots(const Args&) {
    return std::to_string(qwen4::kExpertCacheFloorSlots);
}
inline std::string default_gear_period_s(const Args&) { return default_one_place(spec::kGearPeriodS); }

// The one table, in the order --defaults prints it.  It is the only place these rows live: a new default
// is added here once and the lab reads it from the binary rather than from a copy of its own.
inline const DefaultRow* launcher_defaults(int& count) {
    static const DefaultRow kRows[] = {
        {"version", default_version, "the engine version this binary was built from"},
        {"lane", default_lane, "the CUDA lane this binary was built for"},
        {"max-context", default_max_context, "tokens the attention caches hold"},
        {"threads", default_threads, "CPU threads for experts outside VRAM (0: one a physical core, computed)"},
        {"batch", default_batch, "extra sequences written beside the first (0: one at a time)"},
        {"concurrency", default_concurrency, "answers served at once, batch + 1"},
        {"kv-slab-mib", default_kv_slab_mib, "VRAM KV slab a runner gets with the host tier on (0: built-in 256, computed)"},
        {"kv-host-mib", default_kv_host_mib, "host KV tier, q4_0 KV in RAM with a hot VRAM slab (0: off, the default; 1: the tier's own size)"},
        {"window", default_window, "tokens through the model in one pass with guesses (unset: 4, computed in load.cpp; explicit 8 measured corrupt)"},
        {"tail-skip", default_tail_skip, "routed picks dropped from the tail per token (default 0 = exact; 2 measured rotting output on the real prompt)"},
        {"expert-swaps", default_expert_swaps, "swap-table preallocation floor only (default -1 = derived; the table grows uncapped past any floor)"},
        {"kv", default_kv, "K and V cache format (default q4_0)"},
        {"kv-whole", default_kv_whole, "whole-cache KV allocation instead of growable (default off = growable)"},
        {"kv-rotate", default_kv_rotate, "rotating KV ring (default off)"},
        {"prompt-batch", default_prompt_batch, "prompt tokens one eval takes (default 1024)"},
        {"mtp", default_mtp, "MTP drafter on (default on)"},
        {"mtp-guesses", default_mtp_guesses, "draft guesses a pass verifies (default 3)"},
        {"ngram", default_ngram, "n-gram draft lookup on (default on)"},
        {"ngram-guesses", default_ngram_guesses, "n-gram guesses a pass may take (default 7)"},
        {"ngram-match", default_ngram_match, "n-gram match length that arms a guess (default 3)"},
        {"ram-experts-mib", default_ram_experts, "RAM expert pool budget in MiB (-2: engine-sized adaptive)"},
        {"vram-reserve-mib", default_vram_reserve, "VRAM left free after the expert cache fills (-1: by card size)"},
        {"phase-prefill-mib", default_phase_prefill, "phase-swap prefill reserve in MiB (-1: engine default)"},
        {"phase-decode-mib", default_phase_decode, "phase-swap decode reserve in MiB (-1: engine default)"},
        {"expert-stage-mib", default_stage_mib, "adaptive-policy expert stage budget in MiB (0: never)"},
        {"draft", default_draft, "the file's block or a draft head guesses ahead"},
        {"ple-cache-mb", default_ple_cache_mb, "Qwen4: PLE row cache budget in MiB"},
        {"qsa-top", default_qsa_top, "Qwen4: QSA mask top complete blocks"},
        {"idx-kv", default_idx_kv, "Qwen4: QSA indexer cache storage"},
        // The new speed settings, read from the field or constant the engine runs with.
        {"draft-max", default_draft_max, "Qwen4: widest adaptive draft gear, the HYPER_QWEN4_DRAFT_MAX default"},
        {"chunk-auto", default_chunk_auto, "Qwen4: HYPER_QWEN4_CHUNK_AUTO=1 sizes the prompt chunk from free VRAM; =0 keeps 1024 (default off)"},
        {"mtp-min-p", default_mtp_min_p, "Qwen4: draft min-p floor, a guess under it is dropped"},
        {"mtp-top-p", default_mtp_top_p, "Qwen4: nucleus the draft's confidence is taken over"},
        {"mtp-temperature", default_mtp_temperature, "Qwen4: draft logits' temperature, under 1 sharpens"},
        {"mtp-max-depth", default_mtp_max_depth, "Qwen4: adaptive draft gear ceiling, 1 to 8 (default 3)"},
        {"cache-floor-slots", default_cache_floor_slots, "Qwen4: expert cache slots a shrink may not go below"},
        {"splitk", default_splitk, "environment arm: HYPER_QWEN4_SPLITK=2|4|8 splits a decode expert row's dot across that many blocks; =1 or unset keeps one kernel (default off, measured slower)"},
        {"gear-period-s", default_gear_period_s, "Qwen4: seconds between two adaptive draft gear changes"},
        // The environment arms last, each printing its compiled default with the variable unset.
        {"doorbell", default_doorbell, "environment arm: HYPER_QWEN4_DOORBELL=0 keeps the copy2 + ev_ path (default on)"},
        {"router-fused", default_router_fused, "environment arm: HYPER_QWEN4_ROUTER_FUSED=1 runs the matvec, softmax and top-k in one launch; =0 keeps three launches (default on)"},
        {"fused-pick", default_fused_pick, "environment arm: HYPER_QWEN4_FUSED_PICK=0 keeps the host sampler over copied logits; on picks each window row on the card (default on)"},
        {"pick-split", default_pick_split, "environment arm: HYPER_QWEN4_PICK_SPLIT=0 keeps the one-block pick; unset splits each row's max/tie scan across that row's blocks and merges their partials (ids identical, ties included) (default on)"},
        {"sel-async", default_sel_async, "environment arm: HYPER_QWEN4_SEL_ASYNC=0 blocks on the QSA selection (default on)"},
        {"qsa-multi", default_qsa_multi, "environment arm: HYPER_QWEN4_QSA_MULTI=1 takes the long-context decode select and block score over several CTAs a query (the long-select arm); this build carries both pipelines, the scratch and the arm, and an eager decode of 1..8 rows of one sequence hands over its positions, so the pair can run; a short field, a KV selection window or a call with no device position keeps today's kernels (default off)"},
        {"cpu-post", default_cpu_post, "environment arm: HYPER_QWEN4_CPU_POST=0 posts CPU experts late (default on)"},
        {"cpu-pipe", default_cpu_pipe, "environment arm: HYPER_QWEN4_CPU_PIPE=0 keeps one host sum buffer (default on)"},
        {"cpu-spin", default_cpu_spin, "environment arm: HYPER_QWEN4_CPU_SPIN=0 keeps the full-quantum spin and the unpinned caller (default on)"},
        {"brain", default_brain, "environment arm: HYPER_BRAIN=1 arms the conductor's preload/evict decisions (default off since 2026-12-11: owner-rig A/B showed progressive output rot across requests with the brain on, coherent with it off; the VRAM-fill claim path is the suspect and stays opt-in until proven. Older recorded harm: hit 83-87% to 53-56%, decode 38.8 -> 26.2 t/s, b25 A/B)"},
        {"brain-stats", default_brain_stats, "environment arm: HYPER_QWEN4_BRAIN_STATS=1 prints one line a request with the conductor's ticks, routed uses and their VRAM hits, preloads/evicts asked, decay actions and the budget inputs; it never plans, so the answer is unchanged and only the arm bears on HYPER_BRAIN's A/B (default off)"},
        {"brain-readers", default_brain_readers, "environment arm: HYPER_QWEN4_BRAIN_READERS=1 prices the conductor's copy budget at the pool's own reader count (pool_threads_, eight today) instead of one; =0 or unset keeps the one-reader budget (default off)"},
        {"brain-evict-room", default_brain_evict_room, "environment arm: HYPER_QWEN4_BRAIN_EVICT_ROOM=1 reserves the evict block's room inside the tick's cap (plan_preloads gets cap minus one slot a planned layer), so a tick whose view fills the cap still emits its evictions; =0 or unset asks the planner for the whole cap (default off)"},
        {"cache-decay", default_cache_decay, "environment arm: HYPER_QWEN4_CACHE_DECAY=0 leaves the use score flat (default on)"},
        {"head-subset", default_head_subset, "environment arm: HYPER_QWEN4_HEAD_SUBSET=0 scores the full head (default on)"},
        {"subset-prob-gate", default_subset_prob_gate, "environment arm: HYPER_QWEN4_SUBSET_PROB_GATE=1 stops a head-subset draft prob reaching session pricing (cost chain and spec-cost prob learning skipped, takes() neutral 1.0 for p>0, min-p 0 untouched); unset or subset-off keeps today's calls, and the prob never reaches a sampler (default off)"},
        {"ple-split", default_ple_split, "environment arm: HYPER_QWEN4_PLE_SPLIT=0 gathers in one call (default on)"},
        {"ple-latency", default_ple_latency, "environment arm: HYPER_QWEN4_PLE_LATENCY=0 skips the row warm (default on)"},
        {"ple-early-issue", default_ple_early_issue, "environment arm: HYPER_QWEN4_PLE_EARLY_ISSUE=0 keeps the issue at layer 0's head; unset issues a call's PLE rows at the top of the forward, before the embed and layer 0 (default on)"},
        {"ple-cache-rows", default_ple_cache_rows, "environment arm: HYPER_QWEN4_PLE_CACHE_ROWS=N caps the PLE row cache at N rows, converted at the table's stride and clamped to the 608 MiB default budget; =0 or unset keeps --ple-cache-mb / HYPER_QWEN4_PLE_CACHE_MB (default 0, off)"},
        {"ple-ram", default_ple_ram, "environment arm: HYPER_PLE_RAM=1 warms the mapped PLE table into the OS file cache at open; pages stay evictable and are never a private/VRAM copy (default off)"},
        {"fast-bind", default_fast_bind, "environment arm: HYPER_QWEN4_FAST_BIND=1 makes a sequence bind a pointer swap instead of re-deriving the cache shape; =0 re-derives (default on)"},
        {"batch-heads", default_batch_heads, "environment arm: HYPER_QWEN4_BATCH_HEADS=1 runs a step's rows through one head call a layer; =0 keeps per-row heads (default on, takes effect under HYPER_QWEN4_QSA=2)"},
        {"multi-seg-batch", default_multi_seg_batch, "environment arm: HYPER_QWEN4_MULTI_SEG_BATCH=1 asks for one capture/launch over every active --batch slot's window, each slot its own segment; slice 1 carries the arm and its dispatch - no segment-aware kernel yet, so an armed step names its blocker and runs today's per-row launches (default off)"},
        {"keepwarm", default_keepwarm, "environment arm: HYPER_QWEN4_KEEPWARM=0 stops the idle VRAM touch (default on)"},
        {"cache-floor", default_cache_floor, "environment arm: HYPER_QWEN4_CACHE_FLOOR=0 drops the cache floor (default on)"},
        {"layer-bands", default_layer_bands, "environment arm: HYPER_QWEN4_LAYER_BANDS=1 gives each expert layer its own band of slot pool and defers evictions to the step boundary; =0 is first-come (default off)"},
        {"adapt-window", default_adapt_window, "environment arm: HYPER_QWEN4_ADAPT_WINDOW=0 fixes the draft window (default on)"},
        {"spec-cost", default_spec_cost, "environment arm: HYPER_QWEN4_SPEC_COST prices each verify width by its own measured round time (3 context buckets, robust outliers) and keeps drafting only while a wider window could still pay; =0/off/no keeps the acceptance-only gear (default on)"},
        {"kv-snapshot-pack", default_kv_snapshot_pack, "environment arm: HYPER_QWEN4_KV_SNAPSHOT_PACK=1 saves conversation rows at the resident-effective indexer density, dropping the pooled padding (7,326 vs 7,920 B/tok at the defaults), and loads expand it back bit for bit; =0 or unset keeps today's snapshot byte for byte (default off)"},
        {"dflash2", default_dflash2, "environment arm: HYPER_QWEN4_DFLASH2=1 asks the session draft seam for DFlash2 drafting (upstream --spec 6 --draft-conf 0.35, sm_75+; block-input tap); slice 1 carries the arm only - no loader, tap capture or forward yet - so today's block40 MTP draft still runs (default off)"},
        {"dflash2-model", default_dflash2_model, "Qwen4: --dflash2-model FILE is the DFlash2 GGUF sidecar opened only when HYPER_QWEN4_DFLASH2=1; the flag wins over HYPER_QWEN4_DFLASH2_MODEL, and neither set (the default, empty) opens nothing"},
        {"dmtp", default_dmtp, "environment arm: HYPER_QWEN4_DMTP=1 asks the same session draft seam for the DMTP block drafter (the reference --dmtp / --drafter dmtp: T2..T7 behind the MTP's T1 in one 8-row block, multi-layer post-HC-mix taps, exact rejection); slice 1 carries the arm only - no loader, tap capture, block forward or rejection sampler yet - so today's block40 MTP draft still runs (default off)"},
        {"conversation-cache-disk", default_conv_disk, "environment arm: HYPER_QWEN4_CONV_DISK=1 also writes, on a RAM-cache admission grant, one QPS2 park file (rows + checkpoint meta + digest) under --conversation-cache-disk-dir, capped by --conversation-cache-disk-mib, and resumes at at==0 via the disk_restore hook (identity-first; QPS1 refused by name; any refusal = re-read); needs both a directory and a budget (default off)"},
        {"conversation-cache-disk-dir", default_conv_disk_dir, "--conversation-cache-disk-dir DIR: where the disk tier writes conv-<identity>-<tokens>.qps; empty (the default) turns the write off"},
        {"conversation-cache-disk-mib", default_conv_disk_mib, "--conversation-cache-disk-mib N: disk bytes this process may park under the arm; a write over the budget is refused, 0 (the default) writes nothing"},
        {"lin-path", default_lin_path, "environment arm: HYPER_QWEN4_LIN_PATH=1 prints one line a dense projection decision - the weight's type and n_out x n_in, the call's tokens, and the path this build resolves (mmq-tc, native_mmvq, native_mmvq-splitk, cublas, gemv-f32, gemv-bf16) - for the first 64 decisions of a process and then a suppress line; it changes no arithmetic, allocation or launch (default off)"},
        {"rows-path", default_rows_path, "environment arm: HYPER_QWEN4_ROWS_PATH=1 prints one line an expert down dispatch of a prompt's routed rows - the site (a cached class run or a staged round), the launch's matrices, the rows its activation covers, its widest expert, and the path taken (mmq today) - for the first 64 dispatches of a process and then a suppress line; it changes no arithmetic, allocation or launch (default off)"},
        {"gpu-group", default_gpu_group, "environment arm: HYPER_QWEN4_GPU_GROUP=1 runs the F3 S1 GPU histogram shadow - moe_route_hist() counts the card-resident routed picks beside the host's count_routed_ids() and the two are compared (a mismatch counter and one stderr line); observe only, the host counts still group and no launch moves (default off)"},
        {"rows-down", default_rows_down, "environment arm: HYPER_QWEN4_ROWS_DOWN=1 arms the F2 rows-down down GEMM over a prompt class's grouped rows - one expert a grid.y slice, each expert's EXACT row count instead of the class's padded tile width (r.most); DEAD until the rows.cpp switch (F3-S4 + the HYPER_QWEN4_ROWS_PATH measurement), no caller in rows.cpp today and the fallback is today's two mmq_->mul statements byte for byte (default off)"},
        {"q81-epilogue", default_q81_epilogue, "environment arm: HYPER_QWEN4_Q81_EPILOGUE=1 runs the routed MoE act and its Q8_1 image in one launch - the fused kernel writes the Q8_1 image directly and h_ is not written; a GELU layer and a width that is not a multiple of 32 keep today's act + quantize pair byte for byte, as does an unset variable (default off)"},
        {"capture-probe", default_capture_probe, "environment arm: HYPER_QWEN4_CAPTURE_PROBE=1 arms the C-1 capture legality probe - the seam's probe event is recorded after the whole pre launch on the same stream and outside any capture, so a set landed event with an unset probe is the stale pick the replay would read; unset, empty and every other word leave it off, and a clean probe is one of the default-on criteria (default off)"},
        {"phase-warm", default_phase_warm, "environment arm: HYPER_QWEN4_PHASE_WARM=0 swaps the cache out for every read (default on)"},
        {"prefill-room", default_prefill_room, "environment arm: HYPER_QWEN4_PREFILL_ROOM=0 caps a phase swap and the read's lend at the floor (default on)"},
        {"ring-guard", default_ring_guard, "environment arm: HYPER_QWEN4_RING_GUARD=0 appends a pending KV row without the kept-position and generation test (default on)"},
        {"kv-async", default_kv_async, "environment arm: HYPER_QWEN4_KV_ASYNC=0 blocks on the host KV append (default on)"},
        {"basinkv-gather", default_basinkv_gather, "environment arm: HYPER_QWEN4_BASINKV_GATHER=1 runs one fused host-to-slab gather a chunk (K1) instead of the per-block copies, then D2D ring fixups after it; ring-on OK behind the seq-match gate, needs a page-locked arena, else an armed call keeps today's copies; HYPER_QWEN4_KV_ASYNC=0 also works (fixup helper no-ops) (default off, A/B pending)"},
        {"prefill-stage", default_prefill_stage, "environment arm: HYPER_QWEN4_PREFILL_STAGE=0 plans each layer's experts as it runs (default on)"},
        {"prefill-cpu-share", default_prefill_cpu_share, "environment arm: HYPER_QWEN4_PREFILL_CPU_SHARE=32 is the CPU worker ceiling a prompt runs under, clamped to the machine and the one pool; =0 keeps today's auto count (default 32)"},
        {"prefill-share-nt", default_prefill_share_nt, "environment arm: HYPER_QWEN4_PREFILL_CPU_SHARE_NT=32 lets the CPU share take only the experts at most 32 of a chunk's tokens routed to (the width, cheapest first, chunks up to 6144); =0 or unset keeps today's unbounded share (default 0)"},
        {"prefill-chunk", default_prefill_chunk, "environment arm: HYPER_QWEN4_PREFILL_CHUNK=N reads prompts in N-token calls, N from 1024 to 4096 (2048 is the prefill S2 A/B point); =0 or unset keeps today's 1024, outside that range is refused by name (default 1024)"},
        {"stage-ring", default_stage_ring, "environment arm: HYPER_QWEN4_STAGE_RING=1 stages a prompt group through the pinned ring on a copy stream (default off)"},
        {"prompt-event-sync", default_prompt_event_sync, "environment arm: HYPER_QWEN4_PROMPT_EVENT_SYNC=0 drains the prompt path's staging stream and rows stream as whole-stream waits; unset waits them on an event ordered against st_ and asks one drain where two stood (default on)"},
        {"decode-event-sync", default_decode_event_sync, "environment arm: HYPER_QWEN4_DECODE_EVENT_SYNC=0 drains st_ whole-stream at keep/keep_step before follow() exactly as before; unset records the wait on an event and follow() takes it only before handing a slot to the follower, so its host scan overlaps the GPU tail (default on)"},
        {"device-route", default_device_route, "environment arm: HYPER_QWEN4_DEVICE_ROUTE=0 restores the host route and its fence (default on)"},
        {"mixed-route", default_mixed_route, "environment arm: HYPER_QWEN4_MIXED_ROUTE=0 restores the host route and its fence (default on)"},
        {"tier-plan", default_tier_plan, "environment arm: HYPER_QWEN4_TIER_PLAN=1 arms the unified tier planner (plan_tiers, not yet wired into the product path); unset keeps the separate tier subsystems (default off)"},
        {"netload-exec", default_netload_exec, "environment arm: HYPER_QWEN4_NETLOAD_EXEC=0 leaves the hands idle and the moves queued (default on)"},
        {"schedule", default_schedule, "environment arm: HYPER_SCHEDULE=1 arms the transfer scheduler read once at load (HYPER_SCHEDULE_BW, HYPER_SCHEDULE_LAYER_MS and HYPER_SCHEDULE_SAFETY tune it); unset, empty and every other word keep it off (default off)"},
        {"graph-split", default_graph_split, "environment arm: HYPER_QWEN4_GRAPH_SPLIT=1 splits a mixed layer's card capture in two around the host seam (pre ends at moe_sum(), post is moe_add()); every refusal and the unset arm keep today's single launch (default off)"},
        {"verify-device-hits", default_verify_device_hits, "environment arm: HYPER_QWEN4_VERIFY_DEVICE_HITS=1 asks for a resident expert group's hit plan to be built on the card (device_plan_/device_hits_, 64-byte skip word); the grouped-slot launches still read the host's array, so the plan stays on the host (default off)"},
        {"cpu-down", default_cpu_down, "environment arm: HYPER_QWEN4_CPU_DOWN=0 keeps ggml-cpu's vec_dot for the down projection (default off)"},
        {"cpu-q4k8", default_cpu_q4k8, "environment arm: HYPER_QWEN4_CPU_Q4K8=1 runs the 8-row Q4_K host expert kernel at the gate/up dot (default off)"},
        {"cpu-q5k", default_cpu_q5k, "environment arm: HYPER_QWEN4_CPU_Q5K_AVX2=0 keeps ggml vec_dot at the down dot; unset runs the 8-row Q5_K kernel (default on, the file's down is Q5_K)"},
        {"cpu-silu-vec", default_cpu_silu, "environment arm: HYPER_QWEN4_CPU_SILU_VEC=1 (exact word only) runs the AVX2 vector silu in the CPU experts' gate/up epilogue on a CPU with AVX2+FMA - polynomial exp, reciprocal division; the scalar std::exp epilogue is kept byte for byte otherwise, and the kernel's error bound is measured by qwen4_cpu_silu_test (default off, owner tolerance call pending)"},
        {"cpu-quant-vec", default_cpu_quant_vec, "environment arm: HYPER_QWEN4_CPU_QUANT_VEC=1 (exact word only) runs the AVX2 vector Q8_K quantizer for the CPU experts' activation rows (gate/up and h, both expert paths) on a CPU with AVX2+FMA; ggml's from_float is kept byte for byte otherwise, and the code diff against it is measured by qwen4_cpu_quant_test (bit-identical on the swept rows, default off, owner tolerance call pending)"},
        {"host-path", default_host_path, "environment arm: HYPER_QWEN4_HOST_PATH=0 restores the heap of the k best (default on)"},
        {"attn-fast", default_attn_fast, "environment arm: HYPER_QWEN4_ATTN_FAST=0 keeps the two-CTA merge and the scratch round trip (default on)"},
        {"step-drain", default_step_drain, "environment arm: HYPER_QWEN4_STEP_DRAIN=0 restores the three full stream drains (default on)"},
        {"miss-promote", default_miss_promote, "environment arm: HYPER_QWEN4_MISS_PROMOTE=0 asks for a miss only at the next eval's follow() (default on)"},
        {"expert-predict", default_expert_predict, "environment arm: HYPER_QWEN4_EXPERT_PREDICT=0 predicts nothing and prefetches at the next eval (default on)"},
        {"expert-complement", default_expert_complement, "environment arm: HYPER_QWEN4_EXPERT_COMPLEMENT=1 keeps every non-resident expert in one pinned host arena; =0 reads from the file mapping (default off: no caller in product path, pins 6 GiB dead weight)"},
        {"hc-two-launch", default_hc_two_launch, "environment arm: HYPER_QWEN4_HC_TWO_LAUNCH moves the grouped RMSNorm inside the down launch, inside the fused read; =0 keeps the three-launch read (default on)"},
        {"hc-rpw1", default_hc_rpw1, "environment arm: HYPER_QWEN4_HC_RPW1 makes a down block serve four rows instead of eight in a decode window; =0 keeps eight (default on)"},
        {"hc-merge-inject", default_hc_merge_inject, "environment arm: HYPER_QWEN4_HC_MERGE_INJECT writes the hyper-connection branch with b = 2*sigmoid(raw/4) formed from the read's raw gate rows, one launch with the next norm and its image; =0 keeps the stored b and hc_combine_norm_q8 (default on)"},
        {"gr-fast", default_gr_fast, "environment arm: HYPER_QWEN4_GR_FAST runs the MoE routed sum and the hyper-connection tail write a float4 a channel (GR_FAST); =0 keeps today's scalar kernels (default on)"},
        {"multi-block-argmax", default_multi_block_argmax, "environment arm: HYPER_MULTI_BLOCK_ARGMAX=0 keeps the one-block greedy pick on the argmax_rows lanes (default on)"},
        {"gdn-step-split", default_gdn_step_split, "environment arm: HYPER_QWEN4_GDN_STEP_SPLIT=1 runs the fused GDN step as a column-sliced phase 1 plus a separate head epilogue (rows 1..8, preallocated scratch); unset or any other value keeps today's one-launch step (default off)"},
{"gdn-ab-unroll", default_gdn_ab_unroll, "environment arm: HYPER_QWEN4_GDN_AB_UNROLL runs the adapted SMALL_UNR bit1 jj<8 @2048 unroll in the GDN a/b loop, arithmetic unchanged; =0 keeps today's runtime loop (default on)"},
        {"slots-warp", default_slots_warp, "environment arm: HYPER_SLOTS_WARP=1 runs the ROWS=2 wide occupancy slots kernel; unset keeps ROWS=1 (default off since 2026-12-11: wide path degraded output in a same-binary A/B)"},
        {"moe-persistent", default_moe_persistent, "environment arm: HYPER_QWEN4_MOE_PERSISTENT=1 runs a decode expert group in one persistent launch; unset keeps the slots sequence (default off since 2026-12-11: persistent launch degraded output in a same-binary A/B)"},
        {"expert-fetch", default_expert_fetch, "environment arm: HYPER_QWEN4_EXPERT_FETCH admits CPU-served experts to VRAM on the ordinary rules; =0 refuses cheap-to-serve experts (default on)"},
        {"auto-expert-profile", default_auto_expert_profile, "environment arm: HYPER_QWEN4_AUTO_EXPERT_PROFILE=0 keeps the cold start; unset or any other word auto-loads the bundled profiles/qwen4exp-40x256.prof (executable directory first, then the working directory) into the expert cache order when no --expert-profile is given and the shape is 40 or 41 layers with 256 experts (default on)"},
        {"autotune-experts", default_autotune_experts, "environment arm: HYPER_AUTOTUNE_EXPERTS=0 keeps the fixed expert sizing; unset lets the load move the whole context's KV to the host when the live sizing policy says the context cannot fit beside the dense floor (default on)"},
        {"gemv-group", default_gemv_group, "environment arm: HYPER_QWEN4_GEMV_GROUP=1 keeps per=1; =32 groups a whole verify window's cached experts per GEMV launch (default 32=kSlots when wide, 8 otherwise)"},
    };
    count = (int) (sizeof(kRows) / sizeof(kRows[0]));
    return kRows;
}

// --defaults: one row a line as name=value plus its meaning, then the caller exits 0.  The values come from
// one Args built with no argv, so they are exactly what a run with no flags uses.
inline void print_defaults() {
    int count = 0;
    const DefaultRow* rows = launcher_defaults(count);
    const Args no_flags{};
    for (int i = 0; i < count; ++i) {
        const std::string token = std::string(rows[i].name) + "=" + rows[i].value(no_flags);
        std::printf("%-26s # %s\n", token.c_str(), rows[i].meaning);
    }
}

}  // namespace hyper::cli
