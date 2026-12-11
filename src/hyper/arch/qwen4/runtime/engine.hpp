// src/hyper/arch/qwen4/runtime/engine.hpp - the engine that runs a model from its GGUF.
//
// The engine reads the GGUF in place, in one file or in the numbered files of a split one.  Everything but the
// routed experts goes to VRAM; as many routed experts as fit go there too, and the rest are computed on the CPU
// from the mapped file while the GPU does its share.
//
// Engine is what the Qwen4 architecture shares.  Qwen4 is the class derived from it (qwen4.hpp) that reads the
// model's shape, loads a layer's weights and composes a layer from the kernels;
// Engine::open() picks it by the file's general.architecture.
//
// On several cards (Options::layer_split) each card has an engine of its own for a run of the layers, with their
// weights, caches, state and expert cache, and the last one has the output and the draft block.  The first one is
// the one the caller holds: it runs its layers, hands the rows of the residual on to the next one through host
// memory, and the next one goes on from them.
#pragma once

#include "experts/cpu_experts.hpp"
#include "experts/brain/conductor.hpp"
#include "experts/expert_hint.hpp"
#include "artifact/gguf_reader.hpp"
#include "experts/expert_policy.hpp"
#include "runtime/expert_prefetch.hpp"
#include "experts/stage_ring.hpp"
#include "runtime/doorbell.hpp"
#include "kernels/mmq/mmq.hpp"
#include "kernels/misc/kernels.hpp"
#include "runtime/net_load/classes.hpp"
#include "runtime/net_load/schedule.hpp"
#include "runtime/net_load/schedule_glue.hpp"
#include "experts/policy/layer_bands.hpp"
#include "spec/cost_window.hpp"
#include "cache/kv_host/kv_tier.hpp"
#include "cache/host/expert_complement.hpp"
#include "runtime/net_load/executor.hpp"
#include "runtime/net_load/hit_rate.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// TensorInfo and MetaValue come from this engine's own artifact/gguf_reader.hpp; a
// forward declaration here would shadow them with an incomplete local type.
namespace hyper {

class Shards;
struct BrainCopyPort;   // pool.cpp: the net-load executor's copy path into this engine's own claim/evict

/// One warm's byte count, printed a tenth at a time so the lab's load screen
/// can show the engine's own progress instead of a guessed bar.
struct WarmProgress {
    std::atomic<size_t> done{0};
    size_t total = 0;
    std::atomic<int> shown{-1};
    void add(size_t n);
};

/// The attention caches' storing format, selected by --kv, which defaults to q4_0.  q8_0 is ggml's blocks (one
/// fp16 scale a 32-value block of int8 codes) and reads them back element by element; int8 is the same rule with
/// the codes and the deltas in two arrays, which a reader can take four codes to a load, and int8k keeps only the
/// keys' side quantized.  q8_0 is the always-available opt-in; int8 and int8k are a reader this engine does
/// not run - the two readers are not the same arithmetic, so a model has one or the other rather than a choice
/// between them.  q4_0 is the default.
enum class KvFmt { kAuto = -1, kFp16 = 0, kQ8_0 = 1, kInt8 = 2, kInt8K = 3, kQ4_0 = 4 };

/// The family names --kv's help prints for `fmt`, from the family table.
std::string kv_format_help(KvFmt fmt);
/// The family names --cache-bias's help prints, from the family table.
std::string cache_bias_help();

struct Options {
    std::string model;
    std::string mmproj;           ///< --mmproj: the model's picture projector, loaded into this process when the
                                  ///< architecture reads pictures.  Empty: text only, exactly as before.
    int max_context = 8192;
    int threads = 0;              ///< 0: the CPUs this process may use
    int vram_reserve_mib = -1;    ///< left free after the expert cache is filled; below 0: by the card's size
    int phase_prefill_mib = -1;   ///< --phase-swap P,D: a prompt read of 2048 tokens or more gives the expert cache
                                  ///< back to the card until end_read(), leaving P MiB free for the staging buffer and
                                  ///< the rows' growth; below 0: the cache is left as it is
    int phase_decode_mib = -1;    ///< --phase-swap P,D: end_read() fills the cache again for the answer, leaving D MiB
                                  ///< free; below 0: nothing is filled back
    bool vram_pool = false;       ///< one pool of VRAM claimed at load, kept for the whole run: the expert cache and the
                                  ///< attention caches trade pieces of it and nothing is given back to the card; the
                                  ///< reserve above is then the margin left outside it (needs VMM)
    std::string profile;          ///< expert use counts; orders the expert cache, and save_profile() adds to it
    bool gpu_experts = true;
    bool dump = false;            ///< print a checksum of every stage, for comparing against llama.cpp
    // A prompt batch.  More tokens a call and a larger staging buffer read a prompt faster, and both take VRAM
    // that the expert cache, and so decoding, does without.
    int prompt_batch = 1024;      ///< prompt tokens one eval() takes; the scratch is about 1.4 MiB of VRAM a token
    int stage_mib = 0;            ///< the buffer the experts that are not cached pass through, never more than a
                                  ///< layer's experts take; 0: 128 where a read can widen it (stage_read_mib) on
                                  ///< CUDA, else 2048, about what a layer of Q2_K experts leaves out of the cache
    int stage_read_mib = -1;      ///< a read of several calls: the staging buffer grows to this, at most what a
                                  ///< layer's experts take, with VRAM the expert cache lends it until the read is
                                  ///< done (end_read()), so that each layer's experts are copied once a read, not
                                  ///< once a call; 0 (or no more than stage_mib): never; below 0: 2048 with the
                                  ///< 128 MiB default of stage_mib, else never
    int stage_ahead = 1024;       ///< from this many tokens, a call routes to most of a layer's experts, and the
                                  ///< ones that are not cached start their copy before the layer has routed; in a
                                  ///< read of several calls and this many tokens every call does; 0: never.  Under
                                  ///< it a call copies only the experts it routes to, which with 8 GB of VRAM was
                                  ///< the faster of the two up to about 1,000 tokens
    float cpu_share = -1;         ///< of the experts outside VRAM that such a call routes to, the share the CPU
                                  ///< computes while the others are copied: the ones the fewest tokens chose;
                                  ///< below 0: as the two took the time between them; 0: none
    int expert_swaps = -1;        ///< --expert-swaps: minimum swap-table entries preallocated in start_swaps()
                                  ///< (-1/unset: the derived floor, kSwapPins entries; 0: the seed entry only).
                                  ///< Bookkeeping only: the table grows on demand past this floor and no ask
                                  ///< ever refuses for entry shortage; 0 no longer freezes the cache
    int expert_policy = 0;        ///< --expert-policy classic: the fixed admission margin the record build ran;
                                  ///< 1 (adaptive): the residency margin follows the session's own
                                  ///< reuse rhythm and tiers (experts/expert_policy.hpp)
    int expert_stage_mib = 0;     ///< --expert-stage-mib: the VRAM an adaptive policy may spend on predicted
                                  ///< experts, in MiB; 0: no staging
    int expert_admit = 0;         ///< --expert-admit: 0 v1 (one CPU miss against one copy: a copy that costs more
                                  ///< than a serve vetoes every promotion); 1 v2 (expected value: a copy is paid back
                                  ///< by the uses its own measured rhythm predicts, so the resident set keeps moving).
                                  ///< Capacity-independent: with every expert resident no swap is asked for.
    // The adaptive cache's geometry, each a knob on --expert-*.  Zero keeps the policy's own default, so a run
    // that sets none of them is the run this engine always made.
    float expert_half_min = 0;    ///< --expert-half-min: the shortest half-life, in written tokens (default 128)
    float expert_half_max = 0;    ///< --expert-half-max: the longest half-life, in written tokens (default 4096)
    float expert_half_step = 0;   ///< --expert-half-step: the most one step may move the half-life, a share (0.25)
    int64_t expert_adapt_every = 0; ///< --expert-adapt-every: written tokens between two inner adaptation steps
    float expert_admit_margin = 0;  ///< --expert-admit-margin: a fixed v2 admission margin (0: from the hit rate)
    float expert_margin = 0;        ///< --expert-margin: the v1 eviction margin (0: 1.25)
    float expert_hit_target = 0;    ///< --expert-hit-target: the hit rate the cache steers toward, 0..100 (0: off)
    int expert_stage_min_share = 0; ///< --expert-stage-min-share: percent of the stage budget always usable (0: 25)
    int expert_cache = 1;         ///< HYPER_EXPERT_CACHE: 1 (v1, default) today's cache; 2 (v2) the
                                  ///< second-generation counters and code paths.  v2 changes no placement yet.
    int64_t ram_experts_mib = -2; ///< the memory this process holds for the experts outside VRAM, answer or not:
                                  ///< the ones used most lately are read into it from the files; the others are left
                                  ///< to the file cache, which gives them to whatever needs the memory, and come back
                                  ///< from it or the disk when a token routes to them.  Negative: the adaptive hold,
                                  ///< only rated (used or likely) experts, hottest first, up to the RAM above the
                                  ///< 1 GiB floor; an outsider with no rating stays in the mapping.  A value >= 0
                                  ///< is an explicit pool budget.
    bool lock_experts = false;    ///< the experts outside VRAM locked into RAM, so the system cannot drop them from
                                  ///< the file cache when another program wants the memory (Linux: up to ulimit -l)
    bool stay_near = true;       ///< with several NUMA nodes, keep the CPU threads on the one that holds the experts
    bool graphs = true;           ///< a token's fixed launches are recorded once, a CUDA graph a layer, and replayed
    bool kv_grow = true;          ///< the attention caches get VRAM as the sequence grows, where the card can map it
                                  ///< so; false: for the whole context at load, as the expert cache gets the rest
    int kv_host_mib = 0;          ///< HYPER_KV_HOST / HYPER_KV_HOST_MIB: 0 is off; the q4_0 KV lives in pinned host
                                  ///< RAM and VRAM holds only the hot slab; implies kv_grow false.  Off by default:
                                  ///< measured on at 262144 context, prefill decayed 511 -> 113 t/s and decode
                                  ///< 22.0 -> 4.6 t/s as the prompt grew (2026-12-10 remediation).
    int kv_slab_mib = 0;          ///< --kv-slab-mib: the VRAM KV slab per runner when the host tier is on; 0 keeps
                                  ///< the built-in 256; it sizes the slab and never turns the tier on
    bool kv_given = false;        ///< --kv was passed: false means the family's own default, not a choice
    KvFmt kv_format = KvFmt::kQ4_0;   ///< the K and V caches' format; q4_0 by default (--kv selects fp16 or q8_0)
    bool kv_rotate = false;       ///< --kv-rotate: every KV head's values (K, V and the query) are transformed by the
                                  ///< orthonormal Hadamard matrix before they are stored, and the attention output back.
                                  ///< The scores are unchanged; a head's outlier channels spread over every dimension, so
                                  ///< the per-block scale of q4_0 and q8_0 fits the values better.  Off by default.
    int window = 0;               ///< the most tokens window() takes: the known one and guesses after it; 1: none;
                                  ///< 0: 8, or 4 where every guess keeps a copy of the recurrent state
    bool draft = true;            ///< run the block that guesses ahead, when there is one and window is above 1
    int draft_vocab = -1;         ///< the guesses come from the vocabulary's first this many tokens; 0: all of it;
                                  ///< -1: as many as the architecture's vocabulary has in order of use (guess_vocab())
    std::string draft_model;      ///< a file of the same model to take that block from, when the model's has none;
                                  ///< for an architecture that guesses with a model of its own, that model's file
    std::string dflash2_model;    ///< --dflash2-model: a separate DFlash2 GGUF sidecar file; opened only when
                                  ///< HYPER_QWEN4_DFLASH2=1 arms it, and the flag wins over the env var (below)
    int tail_skip = 0;   // tuned 2026-12-11: default 2 measured rotting output on the real prompt; 0 = exact
                                  ///< a routed expert outside VRAM that every token of a call ranks this far down or
                                  ///< further (the router's first choice is 0) is left out (--tail-skip,
                                  ///< HYPER_ROUTE_TAIL_SKIP); 0: none is. Default 2 (2026-12-10 speed pass):
                                  ///< places 0 and 1 always run (the accuracy floor); --tail-skip 0 is the control.
    bool tail_skip_auto = false;  ///< --tail-skip auto: drop only in a decode call, only place 2 and later, and only
                                  ///< under a small weight share (runtime/tail_policy.hpp); 0 does the same
    float skip_weight = 0;        ///< in place of tail_skip: a routed expert outside VRAM whose router weight is under
                                  ///< this share of its token's experts' weight, for every token of the call, is left
                                  ///< out (--skip-weight); 0: tail_skip decides
    float cache_bias = 0;         ///< a token's few-at-a-time routing adds this to the score of each expert in VRAM
                                  ///< before it picks its experts; their weights stay the softmax of the scores the
                                  ///< router gave (--cache-bias, not on for Qwen4); 0: the router's own picks
    std::string layer_split;      ///< the layers across the CUDA devices this process sees, in their order: "auto"
                                  ///< (by each card's free VRAM) or the first layer of each later card ("20,30");
                                  ///< empty, or one device: the current card alone
    int batch = 0;                ///< sequences beside the first, each with a state and caches of its own (bind(),
                                  ///< step()); 0: one sequence
    bool batch_mtp = false;       ///< step() takes a guess beside each sequence's token (steps_guesses())
    // The MTP drafter's own sampling, never the target's.  A draft is a guess, not a token: it is verified by the
    // full head before anything is written, so it may be filtered harder than the answer's sampler, and it must not
    // inherit the user's temperature/top-p/min-p either way.  The defaults are the recommended ones; the target's
    // Sampling is untouched by all four.
    float mtp_min_p = 0.05f;      ///< --mtp-min-p: a draft whose top token holds less of the draft distribution than
                                  ///< this is dropped, because a guess that unsure is rarely accepted and costs a row
    float mtp_top_p = 0.95f;      ///< --mtp-top-p: the nucleus mass the draft's reported confidence is taken over
    float mtp_temperature = 0.7f; ///< --mtp-temperature: the draft logits' temperature, under 1 to sharpen a guess
    int mtp_max_depth = 3;        ///< --mtp-max-depth: the ceiling of the adaptive draft gear, 1..8 (default 3, the proven gear)
};

/// A thing a model's file may call by other names than the engine does: converters differ.
struct Names {
    const char* name;
    const char* other[2];
};

/// A tensor in VRAM in its GGUF form.  n_in is the contiguous axis.
struct Dev {
    void* p = nullptr;
    uint32_t type = 0;
    int n_in = 0, n_out = 0;
    float scale = 1.0f;   ///< on the product: an NVFP4 matrix's global scale (Engine::global_scale())
};

/// What a layer has in every architecture.  Its attention's weights, and a dense FFN's, are the architecture's.
struct Layer {
    bool moe = false;
    bool mmq = false;     ///< the card has MMQ tiles for its routed experts' types (Engine::batched())
    bool fixed = false;   ///< one token's launches can be recorded and replayed for the next ones (eval()): they
                          ///< are the same for every token, or read the position on the card (Engine::at_)
    Dev attn_norm, ffn_norm;   ///< the norms ahead of the attention and of the FFN
    // MoE
    Dev gate_inp, sh_gate, sh_up, sh_down;
    const uint8_t* exp_gate = nullptr;  ///< n_expert experts back to back, in the mapped file
    const uint8_t* exp_up = nullptr;
    const uint8_t* exp_down = nullptr;
    uint32_t gu_type = 0, d_type = 0;
    size_t gu_bytes = 0, d_bytes = 0;  ///< one expert's gate (or up), and its down
    size_t gu_stride = 0;              ///< from an expert's gate to the next one's: twice gu_bytes in a file that
                                       ///< keeps an expert's gate and up in one tensor
    // up's own format (issue 103: IsValorum's NanoPlus files quantize gate and up differently); in every other file
    // these equal gu_type, gu_bytes and gu_stride, and nothing about the layer changes
    uint32_t u_type = 0;
    size_t u_bytes = 0, u_stride = 0;
    bool mixed() const { return u_type != gu_type; }
    size_t gu2() const { return gu_bytes + u_bytes; }   ///< an expert's gate and up: where its down starts in a slot
    size_t gu_step = 0;   ///< from a staged expert's gate|up to the next one's: gu2(), and in a mixed layer whole
                          ///< blocks of both types, since MMQ takes the stride in blocks (Mmq::mul)
    // NVFP4 experts converted from NVIDIA's checkpoints: each expert's global scale of gate, up and down (the
    // GGUF's ffn_*_exps.scale), on the card and here; none in any other file
    Dev s_gate, s_up, s_down;
    std::vector<float> h_s_gate, h_s_up, h_s_down;
    std::vector<uint8_t*> slot;        ///< per expert: gate | up | down in VRAM, or null
    size_t slot_bytes = 0;             ///< from a slot of the layer to the one behind it: whole blocks of both types
    std::vector<int32_t> ahead;        ///< experts a full prompt batch stages before it routes
    int trade = -1;                    ///< layers with the same number can take each other's slots: same size
    int8_t card = -1;                  ///< a few tokens' experts routed and found on the card (moe_card()): 1 yes,
                                       ///< 0 no (the architecture routes this layer on the host), -1 not tried
    // What a call of a few tokens hands the card, recorded (Engine::run()): by the call's tokens, and the head
    // also by Engine::head_key()
    std::vector<void*> heads;          ///< up to the router
    std::vector<void*> shared;         ///< the shared expert
    std::vector<void*> tail;           ///< after the experts
    std::vector<void*> card_moe;       ///< the routed experts, routed on the card (moe_card())
    /// The two halves of a mixed layer's capture (HYPER_QWEN4_GRAPH_SPLIT): pre ends at moe_sum(), post is
    /// moe_add(), and the host seam runs between their launches.  Keyed like card_moe by the recording's rows;
    /// empty and unused for an all-resident layer, which stays one card_moe graph.
    std::vector<void*> card_pre;
    std::vector<void*> card_post;
    /// the head of step()'s rows in one call (Engine::batch_heads()): by the rows, their sequences and head keys
    std::map<std::vector<int>, void*> rows_heads;
};

/// A routed expert is run from the VRAM cache or on the CPU when tokens come a few at a time, as an answer's do
/// (gpu_experts, cpu_experts), and in a prompt batch from the cache or the staging buffer (batch_*).
struct Stats {
    int64_t tokens = 0, gpu_experts = 0, cpu_experts = 0, batch_cached = 0, batch_staged = 0;
    int64_t swapped_experts = 0;   ///< experts that took a cached one's slot (follow())
    int64_t tail_experts = 0;      ///< a token's experts left out by Options::tail_skip
    int64_t router_fences = 0;     ///< blocking waits on the router's scores (moe()): 40 a call on the host route,
                                   ///< fewer by one per layer HYPER_QWEN4_CARD_ROUTE keeps on the card
    int64_t card_layers = 0;       ///< MoE layers this call routes on the card (card_moe()), so no fence is taken
    double cpu_ms = 0, route_wait_ms = 0;
    double moe_host_ms = 0, moe_launch_ms = 0;   ///< HYPER_MOE_TIME: a decode step's host time in moe() and in its
                                                 ///< launch lane (diagnostic; never filled unless the flag is set)
    int64_t moe_launches = 0;                    ///< and the launches that lane handed to the card
    /// HYPER_QWEN4_VERIFY_DEVICE_HITS=1 (C-2a): the resident_plan() probes launched, the ones whose mapped error
    /// word sent them back to the host, and the plan words that disagreed with the host reference.  Observe only:
    /// no answer reads a plan word, so these counters and one stderr line are the arm's whole effect.
    int64_t device_plan_launches = 0, device_plan_errors = 0, device_plan_parity_bad = 0;
};

/// The most likely token of n logits: the first of the largest.
int most_likely(const float* logits, int n);

/// A picture in a sequence: n rows that stand where n tokens would, each the vision encoder's output for a patch,
/// as wide as a token's embedding.  The patches come line after line, nx to a line.
struct Image {
    int64_t at = 0;   ///< the sequence's row its first one takes
    int n = 0, nx = 0;
    const float* rows = nullptr;
};

/// HYPER_QWEN4_ADAPT_WINDOW=0 restores the fixed pass window.  On by default, read by the same rule the --mtp
/// arm uses (present and 0/off/no turns it off; anything else, or nothing, leaves it on).  Read once, at
/// construction; decode.cpp defines it, so a run never re-reads the environment.
bool qwen4_adapt_window_arm();

/// HYPER_QWEN4_DRAFT_MAX=<1..8>: the widest pass the adaptive draft gear may climb to.  The default is 3 and the
/// floor is always 1; anything else, unset included, keeps the default.  Read once per engine, so a steady run
/// never re-reads the environment.  Clamped to 8 here as well as in the option: the verify window is at most
/// 8 rows, and the gear climbs one step a 2-second period only while acceptance stays high at a steady rate.
int qwen4_draft_max_arm();

/// HYPER_QWEN4_SPEC_COST arms the cost-aware MTP verify window (spec/cost_window.hpp, TODO.md N4): a width's
/// own measured round time and the drafts' measured acceptance choose which rows are verified, and the chain
/// stops as soon as one or two more drafts could not beat the best width seen.  On by default (2026-12-10 speed
/// pass); only 0/off/no disarm it, keeping today's acceptance-only gear byte for byte, while unset and empty stay
/// on.  Read once per engine, in decode.cpp.
bool qwen4_spec_cost_arm();

/// HYPER_QWEN4_HEAT_EVICT=1 (exact `1` only, DEFAULT OFF - reverted 2026-12-11: on = word salad on
/// the real RTS prompt in same-binary bisect (coherent only with heat+router off), despite the
/// short-prompt p50/CPU-share wins which were loop-text artefacts): victim choice in pool.cpp ranks
/// residents by their session use count (`heat_use_`) -
/// never-used first, then coldest - instead of rating alone.  Read once for the process; every caller
/// branch is the existing choice statement for statement when off, so it can be judged with or without
/// HYPER_QWEN4_ROUTER_CACHE.  Inline here because the increment sites (moe.cpp, rows.cpp) and the
/// victim sites (pool.cpp) are in different files over one Engine.
inline bool qwen4_heat_evict_arm() {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_HEAT_EVICT");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

/// The draft controller's one decision, pure so a host test drives it with a short history and no engine.
/// `proposed`/`accepted` are the last n passes' rows; a pass that proposed nothing is skipped here, as the
/// engine skips it - a pass of one row still counts, because that is what tells the controller to climb back
/// off the floor.  The rate is sum(accepted) / sum(proposed).  A rise needs 0.75 and a fall 0.55: the 0.20
/// band is hysteresis, wide enough that a steady workload at any rate between the two holds its depth, while a
/// pass that keeps three of four rows still earns the wider guess.  One step a pass keeps a change of workload
/// visible within a few passes instead of the five an EWMA lagged.  The result stays in [1, max_depth].
inline int qwen4_next_depth(int depth, int max_depth, const int* proposed, const int* accepted, int n) {
    const int hi = max_depth > 1 ? max_depth : 1;
    long long prop = 0, acc = 0;
    for (int i = 0; i < n; ++i) {
        if (proposed[i] <= 0) continue;   // a pass that guessed nothing says nothing about the rate
        prop += proposed[i];
        acc += accepted[i];
    }
    if (depth < 1) depth = 1;
    if (depth > hi) depth = hi;
    if (prop <= 0) return depth;          // no evidence in the window yet: hold
    const double rate = double(acc) / double(prop);
    if (rate >= 0.75) ++depth;            // most guessed rows paid: one more costs about the same
    else if (rate < 0.55) --depth;        // most guessed rows were thrown away: guess fewer
    return std::clamp(depth, 1, hi);
}

class Engine {
public:
    Engine();
    virtual ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    /// The engine of the architecture the model file names, loaded.  Throws std::runtime_error, as do eval and
    /// the other calls that touch the device.
    static std::unique_ptr<Engine> open(const Options& o);
    void load(const Options& o);

    int n_vocab() const { return n_vocab_; }
    /// The GGUF architecture this engine runs ("qwen4exp").
    const char* arch_name() const { return arch_log_ ? arch_log_ : ""; }
    /// The rows of the output a guess is picked from.  A guess that is never right costs a window's place and no
    /// token, so the rare tokens may be left out, where the vocabulary has the common ones first.
    int draft_rows() const {
        const int v = opt_.draft_vocab >= 0 ? opt_.draft_vocab : guess_vocab();
        return v > 0 ? std::min(v, n_vocab_) : n_vocab_;
    }
    int n_embd() const { return n_embd_; }
    int max_context() const { return opt_.max_context; }
    int threads() const { return workers_ ? workers_->threads() : 0; }
    /// The NUMA node the CPU threads were kept on, and the share of the experts' pages it holds; -1: no node chosen.
    int numa_node() const { return node_; }
    double numa_share() const { return node_share_; }
    int64_t pos() const { return pos_; }
    /// Called after a decode step's token is chosen and before the block guessers run, so a unit that reads a
    /// table a token from storage can queue that read now and hide it behind the guess.  Advisory: the unit may
    /// ignore it, and the read still happens at the layer if it does.  The default does nothing.
    virtual void prefetch_token(int32_t token) { (void) token; }
    /// Called after each draft guess, with that guess and the two tokens before it in its own guessed window
    /// (the chosen token for the first guess).  A unit that reads a table row per token can queue the guess's
    /// row too, so a window's rows are in flight while the later guesses run.  Advisory, same as
    /// prefetch_token(); wrong predecessors only waste a read, never change an answer.  The default does nothing.
    virtual void prefetch_guess(int32_t token, int32_t prev1, int32_t prev2) {
        (void) token;
        (void) prev1;
        (void) prev2;
    }
    /// Called with the verify window the caller has just built, before window() feeds it: t tokens from pos(),
    /// of which only the sampled token's row is known a step early.  A unit that reads a table row per token,
    /// and hashes each row with its own predecessors, can queue the whole window here so layer 1 does not fault
    /// it in one row at a time.  This also covers a lookup-proposed window, which never calls draft().  Advisory,
    /// same as prefetch_token(); a wrong window only reads pages the gather will not need.  The default does
    /// nothing.
    virtual void prefetch_window(const int32_t* tokens, int t) {
        (void) tokens;
        (void) t;
    }
    int64_t meta_u(const char* key, int64_t fallback) const;
    /// A raw metadata value of the model file, by its full key (no architecture prefix).  Null when absent.
    const MetaValue* meta(const char* key) const;
    /// The mapped bytes of each of the model's files, the one with the metadata first; {nullptr, 0} for a file
    /// without tensors.
    std::vector<std::pair<const uint8_t*, size_t>> model_views() const;
    /// --kv as load() settled it, as a number: a session file is bound to it.
    int kv_format() const { return (int) opt_.kv_format; }
    /// --kv-rotate as load() settled it: a session file is bound to it too, because a rotated K is not a plain K.
    bool kv_rotate() const { return opt_.kv_rotate; }
    /// What --kv asked for, in the two short forms an architecture's code reads: the int8 codes/delta cache
    /// (both sides, or the keys' side alone under int8k).
    bool int8() const { return opt_.kv_format == KvFmt::kInt8 || opt_.kv_format == KvFmt::kInt8K; }
    bool int8k() const { return opt_.kv_format == KvFmt::kInt8K; }

    /// Forget the sequence.
    void reset();
    /// HYPER_FREEZE_EXPERTS: lift the freeze for the caller's own cache change (the serve VRAM
    /// resize); refreeze_experts() puts it back, and the resized cache is what every request reads.
    void unfreeze_experts();
    void refreeze_experts();
    /// HYPER_SPEC_FIXED: a repeatable answer also needs the split frozen, so the host may ask for it after load.
    void ask_freeze_experts();
    /// The most tokens one eval() takes.
    int max_rows() const { return rows_; }
    /// Feed n tokens from position pos().  With want_logits, logits() then holds the scores of the token after the
    /// last one.
    void eval(const int32_t* tokens, int n, bool want_logits);
    const float* logits() const { return next_ ? next_->logits() : h_logits_; }
    /// Feed n tokens of a prompt, none of them a picture's row unless reads_picture_rows(), as eval() without
    /// logits would in calls of max_rows(): the same tokens a call.  With experts outside the cache it is faster
    /// than those calls, the more the more of them n is; under stage_ahead tokens it makes those calls.  The
    /// result is the calls' own bit for bit, but for a call of fewer than stage_ahead tokens beside others: its
    /// experts' sums are split as a larger call's, not as on its own.
    ///
    /// A mark is a place inside the read where the caller would have stopped between two calls: `at` of the
    /// read's tokens come before it.  The calls end there as they would have, and `state`, when it is not null,
    /// gets what save_state() gives at that place.  The marks rise, each above 0 and below n.
    struct Mark {
        int at;
        uint8_t* state;
    };
    int max_read() const { return read_rows_; }
    /// `turn`, when given, is asked each time the read's tokens are through one more layer (or, where the read
    /// is its calls one by one, through one more call), with how many of how many that is.  False gives the read
    /// up: read() returns false, and what the engine holds from pos() on is spoiled, its recurrent state and a
    /// window layer's rows among it.  The caller goes back to a state saved before (load_state()) or resets.
    bool read(const int32_t* tokens, int n, const Mark* marks = nullptr, int n_marks = 0,
              const std::function<bool(int, int)>* turn = nullptr);
    /// The prompt's reads are done: the expert cache takes back what Options::stage_read_mib lent the staging
    /// buffer.  window() and step() do it too, if the caller has not.
    void end_read() {
        moe_pipeline_drain();   // a posted CPU experts job never outlives a layer's moe_add(); join it if one does
        if (stage_lent_) narrow_stage();
        if (phase_shrunk_) end_prefill_phase();
        else grow_after_read();
    }
    /// A layer that is one long step (Qwen4's per-layer embedding pass) may say how far through it is: `part` of
    /// `of_part` of the layer read() is on.  The fraction is handed to the read's turn callback on a finer scale
    /// of the same call, so a subscriber that reads done/of sees the layer advance instead of a frozen count.
    /// Outside a read it does nothing.  False means the caller asked to stop (the layer still finishes).
    bool read_tick(int part, int of_part);

    /// Whether the architecture reads pictures.
    virtual bool sees() const { return false; }
    /// The pictures of the sequence, in its order, in place of the ones set before.  eval() reads a row that lies
    /// in one from the picture and not from its token, so their rows must stay where they are while tokens are
    /// read.  A sequence that is come back to must get the pictures it was read with.
    void images(const Image* im, int n);
    /// Of m rows from row `at`, how many the next eval() takes.  An architecture whose pictures' rows see each
    /// other takes a picture in a call of its own, which can be more than m.
    virtual int64_t whole(int64_t at, int64_t m) const { (void) at; return m; }
    /// Whether read() may take rows of a picture.  True only for an architecture that gets every
    /// row's rotary position from read_axes() (a map of the whole read) and gives a picture's rows
    /// the same causal attention as text.  Default false: read() refuses a picture's row, as before.
    virtual bool reads_picture_rows() const { return false; }
    /// Whether read() takes rows of a picture now: the architecture reads them (reads_picture_rows())
    /// and the rollback HYPER_READ_PICTURES=0 is not set.  The prompt's read path and read()'s gate
    /// both ask this one question, so the rollback falls back to eval() instead of throwing.
    bool takes_picture_rows() const;
    /// For a read of n rows from `pos`, build and upload every row's position once, for
    /// reads_picture_rows().  Called after cover() and before the first layer; a no-op otherwise.
    virtual void read_axes(int64_t pos, int n) { (void) pos, (void) n; }
    /// For a read of n tokens from `pos`, the ids before the first layer runs: a family whose table is streamed
    /// from the file while the prompt computes (Qwen4's PLE) starts those reads here, once for the whole span,
    /// so the first token does not wait on them and the later batches find their pages in flight.  Never a copy.
    virtual void read_ids(const int32_t* tokens, int n) { (void) tokens; (void) n; }
    /// The same ids, given to the call's own forward before the embed and layer 0 instead of at layer 0's
    /// head: a unit whose table is streamed from the file (Qwen4's PLE) starts that read while the previous
    /// call's card work drains and the embed uploads, under its own arm (on by default, =0 disarms).  Advisory like
    /// read_ids(): the layer's gather reaps what landed and reads the rest, so a wrong predecessor costs
    /// pages, never an answer.  `cover` says this call is a whole prompt read whose span the calls after it
    /// will walk in pieces, so a unit that records a span must record this one.  False means the call could
    /// not issue here (no ids yet, a batched call whose rows cross sequences, a span past the block's
    /// scratch) and the head's own issue runs as it always did.  The default does nothing, so no other unit
    /// moves.
    virtual bool ple_early_issue(const int32_t* tokens, int n, bool cover) {
        (void) tokens;
        (void) n;
        (void) cover;
        return false;
    }

    /// Guessed tokens.  window() feeds t tokens from pos(): the first is the one that is known, each of the others a
    /// guess at what follows the one before it.  logits_of(i) then holds the scores of the token after the i-th, so
    /// the guesses can be checked, and keep(n) makes the first n tokens part of the sequence and forgets the rest.
    /// What a kept token computed is what eval() would have computed for it.
    int max_window() const { return opt_.window; }
    /// Options::tail_skip as the load settled it, for the host's developer line.
    int tail_skip() const { return opt_.tail_skip; }
    void window(const int32_t* tokens, int t);
    /// window() with the pick fused on the card (2026-12-10): the logits never leave the device; the
    /// kernel picks each row against (temperature, top_p, min_p) with one host uniform a row, and only
    /// the ids and row maxima come back.  fused_pick(i)/fused_pick_max(i) are then the rows' answers;
    /// a non-finite maximum is the host sampler's nonfinite arm.  Eligible only with no next_ (a split
    /// card keeps the host path); the caller gates penalties/top-k/follow (session.hpp).
    void window_fused(const int32_t* tokens, int t, float temperature, float top_p, float min_p, int top_k,
                      const float* uniforms);
    bool fused_pick_ok() const { return !next_ && h_picks_ != nullptr; }
    int32_t fused_pick(int i) const { return h_picks_ != nullptr ? h_picks_[i] : -1; }
    float fused_pick_max(int i) const { return h_pick_max_ != nullptr ? h_pick_max_[i] : -std::numeric_limits<float>::infinity(); }
    const float* logits_of(int i) const { return next_ ? next_->logits_of(i) : h_wlogits_ + (size_t) i * n_vocab_; }
    void keep(int n);

    /// Some files carry a block that guesses ahead: one layer that takes a token and the model's output for the
    /// token before it, and gives what the model would likely say after the token.  drafts(): it is there and runs.
    /// draft(token, 0, &p) takes the token at pos(), picked and not fed yet, and returns the guess at the one after
    /// it; draft(guess, i, &p) for i = 1, 2, ... then guesses on from the i-th guess, with the block's own output
    /// in the model's place.  p is the probability the block gives what it returns.  pos() + i must be inside the
    /// context.  logits() is left alone.  An architecture may guess with a small model of its own instead of a
    /// block (draft_step()); the calls are the same.  A model trained to guess a block of tokens at once may guess
    /// them itself (block_mask(), under HYPER_BLOCK_GUESS=1): draft(token, 0, &p) makes a window's guesses in one
    /// call, and the calls after it return them, whatever guess they are given.  It does so only while the card holds
    /// every expert: the block runs the whole model, and with experts on the CPU it cost more than its right guesses
    /// saved.
    bool drafts() const { return next_ ? next_->drafts() : draft_ || (block_guess_ && all_cached()); }
    /// The guesses of a window come out of draft(token, 0, &p) together: asking for one more costs nothing.
    bool guesses_at_once() const { return next_ ? next_->guesses_at_once() : block_guess_; }
    /// How many tokens this pass may propose: the gear the 2-second clock last chose (note_pass_rows()).  `fixed` is
    /// today's answer and what HYPER_QWEN4_ADAPT_WINDOW=0 returns unchanged for every pass.  A request starts on the
    /// base gear of 1 and climbs to 2 on the clock, never above --mtp-max-depth or 3.
    int propose_window(int fixed);
    /// One pass proposed `proposed` rows and kept `accepted` of them.  It feeds the gear's window; the gear itself
    /// only moves on the 2-second decision clock, so a pass never changes the depth.  Called once a pass, never a
    /// token; it allocates nothing and reads the clock once.
    void note_pass_rows(int proposed, int accepted);
    /// HYPER_QWEN4_SPEC_COST (TODO.md N4, spec/cost_window.hpp), on by default; only 0/off/no disarm it.
    /// keep_draft() prices the draft
    /// just computed and says whether the chain goes on, and the window it settles on is the one verified;
    /// spec_cost_round() prices the round just run at the width it used, in the context bucket of `pos`;
    /// spec_cost_probs() teaches the acceptance-by-probability estimator from this round's drafts.  Off, the
    /// first is one bool read and the other two are never called; the acceptance-only gear path is unchanged.
    bool spec_cost() const { return spec_cost_; }
    bool keep_draft(spec::ChainState& st, int idx, float p, int cap) const {
        return cost_window_.keep_draft(st, idx, p, cap);
    }
    void spec_cost_round(int rows, double round_ms, long long pos) {
        cost_window_.set_context(pos);
        cost_window_.observe(rows, round_ms);
    }
    void spec_cost_probs(const float* p, int n, int accepted) { cost_window_.observe_probs(p, n, accepted); }
    /// The request's own line: the rows it proposed and accepted, their rate, and the window the next request
    /// starts from.  One line a request, nothing when the arm is off or no pass guessed.
    void adapt_request_end();
    /// Test only: the calls read()'s layer-major path gave the draft block's rows (draft_rows()) on the card that has
    /// the block, since load.  Two or more in one read are back-to-back refills of its pinned input rows.
    int64_t read_draft_calls_for_test() const { return next_ ? next_->read_draft_calls_for_test() : read_draft_calls_; }
    int32_t draft(int32_t token, int i, float* prob);
    /// Whether a call since the last time this was asked recorded launches for replaying, which takes far longer
    /// than the call does afterwards: its time says nothing of the calls to come.
    bool took_record() {
        const bool later = next_ && next_->took_record();
        return std::exchange(recorded_, false) || later;
    }

    // A sequence's state, to leave the sequence and come back to it.  The recurrent layers have a state that
    // every token changes.  Each token also leaves a row in the attention caches, which stays as it was written.
    // On several cards: the first card's part, then the next one's.
    size_t state_bytes() const { return card_state_bytes() + (next_ ? next_->state_bytes() : 0); }
    size_t row_bytes() const { return card_row_bytes() + (next_ ? next_->row_bytes() : 0); }
    /// The recurrent state at pos(), state_bytes() long.
    void save_state(uint8_t* dst);
    /// Back to position `pos` with the recurrent state it had there.  The rows before pos must be the sequence's.
    void load_state(const uint8_t* src, int64_t pos);
    /// The rows of positions [first, first + n), n * row_bytes() long: layer after layer, a layer's rows together.
    void save_rows(int64_t first, int64_t n, uint8_t* dst);
    /// Rows [first, first + n) out of what save_rows wrote for [from, from + count).
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);

    const Stats& stats() const;
    /// Between requests, and once after the load: of the experts the card has, the pages of the half used most
    /// lately leave this process's working set (after the load only under Options::ram_experts_mib), and so do the
    /// CPU's experts' under Options::ram_experts_mib and cuBLAS's pages; the pinned memory only a long prompt needs
    /// is given back.
    void trim();
    int cached_experts() const { return cached_ + (next_ ? next_->cached_experts() : 0); }
    /// The RAM held for the experts outside VRAM, in MiB, as load() settled Options::ram_experts_mib (-1: all of
    /// them), and those experts' GiB.
    int64_t ram_experts_mib() const { return opt_.ram_experts_mib; }
    double outside_gib() const { return double(outside_bytes_) / double(1ull << 30); }
    int total_experts() const { return n_moe_ * n_expert_ + (next_ ? next_->total_experts() : 0); }
    double cached_gib() const { return double(exp_at_) / double(1ull << 30) + (next_ ? next_->cached_gib() : 0); }
    /// The cache as load() filled it, which is as large as resize_cache() makes it again.
    int full_experts() const { return full_cached_ + (next_ ? next_->full_experts() : 0); }
    double full_gib() const { return double(full_bytes_) / double(1ull << 30) + (next_ ? next_->full_gib() : 0); }
    /// The VRAM the cache was last sized to leave free, and what is free now, in MiB: on several cards, the
    /// first card's reserve and the least that one of them has free.
    int reserve_mib() const { return reserve_mib_; }
    int64_t vram_free_mib() const;
    /// The census: one row a memory class the engine holds, refreshed at load and once an
    /// answer (census_classes(), called by trim()).  Serve reads it for the request-end
    /// net-load line; read-only, O(1), no copy.
    const hyper::net_load::Table& net_load_table() const { return net_load_; }
    /// HYPER_NETLOAD_DETAIL set at load: whether serve prints the detail block.
    bool net_load_detail() const { return net_detail_; }
    /// HYPER_QWEN4_ROUTER_CACHE=1 (exact `1` only, default OFF; pool.cpp's router_cache_ask): this process's
    /// router-cache counters, as (asks, hits, ram copies, nvme copies, ram bytes, nvme bytes, refused split,
    /// refused floor, refused busy).  False when the arm is off, so a caller's request line stays byte for byte
    /// today's; the lane split must be MEASURED (serve's per-request tail), never assumed.  The controller
    /// formula that moves kRouterCacheSplit from these numbers is PENDING sim.
    bool router_cache_counters(int64_t& asks, int64_t& hits, int64_t& ram, int64_t& nvme, int64_t& ram_bytes,
                               int64_t& nvme_bytes, int64_t& rsplit, int64_t& rfloor, int64_t& rbusy) const;
    /// The expert cache sized again, to leave `mib` of VRAM free (below 0: what load() left), and filled with the
    /// experts used most so far.  Without VMM it gets no larger than load() made it.  Between calls that feed
    /// tokens: the experts it gives up are computed on the CPU from then on, as any expert outside it.
    void resize_cache(int mib);
    /// Between requests: the cache gives up VRAM when little is free, and takes VRAM that came free (see the
    /// definition for how much stays free).  True when it changed.
    bool mind_vram();
    /// At a request's start, the engine at the furthest point of its `end` tokens it could come back to: the
    /// attention caches give back the rows past `end` that the request before did not reach either.  One long
    /// request leaves them grown, and the expert cache would stay that much smaller for every request after it.
    /// Returns the bytes given back, which mind_vram() hands to the expert cache.
    size_t trim_kv(int64_t end);
    void save_profile() const;
    /// The live cache, for the lab's Heat Map: one record a (layer, expert) with the hot and lifetime ratings and
    /// whether the expert is in VRAM now, written beside the profile while an answer is written.  Never throws; a
    /// card of a split writes nothing (the map is the single-card view).
    void write_live_heat() const;
    /// The heat map, format "hyper-expert-heat": read once at load, before the cache is filled, so its hot rows seed
    /// the policy the fill orders by; written at unload and on HYPER_HEATMAP_EVERY.  Never throws: a file that is not
    /// this model is ignored with one line, and a write that fails is one line, never a failed run.
    void load_heat_map(const std::string& path, uint64_t bytes, const std::string& arch, const std::string& sample);
    void write_heat_map() const;

    /// Options::batch + 1 sequences, each with its own position, recurrent state, attention rows and pictures.  One
    /// is bound at a time, and every call above but step() is the bound one's.  bind(s) leaves the bound one as it
    /// is and goes on with sequence s where it was left.  Not between window() and keep().
    int sequences() const { return (int) seqs_.size(); }
    int bound() const { return bound_; }
    void bind(int s);
    /// One token for each of n sequences, together: tokens[i] fed to sequence seqs[i] at its position, as eval()
    /// with logits would on its own.  logits_of(i) then holds the scores of what follows tokens[i].  The sequences
    /// differ; none of them has pictures past its position.  The bound sequence stays bound.  Every row carries the
    /// sequence it belongs to, and step() binds that sequence for the row's own work (input, head), so a step's rows
    /// may come from different sequences and each reads and writes its own buffers at its own position.
    void step(const int* seqs, const int32_t* tokens, int n);
    /// step() with guesses (Options::batch_mtp, after the reference --batch-mtp): where guesses[i] is a token,
    /// it goes into sequence seqs[i] after tokens[i], at the next position, as a window's second token.  The rows
    /// are each sequence's in turn, its token and then its guess, and logits_of(r) holds row r's scores.  Each
    /// sequence's model output rows are left for its draft block.  The positions stay where they were until
    /// keep_step().
    void step(const int* seqs, const int32_t* tokens, int n, const int32_t* guesses);
    /// After step() with guesses: sequence seqs[i] of that step keeps kept[i] of its rows (1, or 2 with its guess),
    /// as keep() keeps a window's, and its draft block's rows for them are written.
    void keep_step(const int* kept);
    /// draft(tokens[i], 0, &p) for each sequence seqs[i] at its position, in one pass of the draft block: the
    /// guesses for step() with guesses.  When probs is non-null it is caller-indexed like guesses (probs[i] for
    /// seqs[i], sized n by the caller, 0 for a skipped row); when null the probabilities are discarded.
    void draft_many(const int* seqs, const int32_t* tokens, int n, int32_t* guesses, float* probs = nullptr);
    /// Whether step() takes guesses: Options::batch_mtp, a draft block, one card, and an architecture whose
    /// step() rows can leave the recurrent state after a row (rows_snaps()).
    bool steps_guesses() const;
    /// Sequence `to` becomes what sequence `from` is: its position, state, rows and pictures, copied on the card.
    void copy_seq(int from, int to);

protected:
    // ---- what an architecture supplies ----
    /// The model's shape from its metadata: load_shape() for what every architecture has, then its own.
    virtual void load_geometry() = 0;
    /// A layer's weights, to VRAM (upload()) or as places in the mapped file (load_moe()).  load() runs the layers
    /// through twice: begin_pass() is called before each.
    virtual void load_layer(int il) = 0;
    virtual void begin_pass() {}
    /// Throws when the draft block is not one the architecture runs.
    virtual void check_draft_block() {}
    /// The weights of what guesses ahead, to VRAM.  The engine's own: the draft block's parts beside its layer.
    virtual void load_drafter();
    /// One guess (draft()): the token through what guesses ahead, its scores into logits_.  hn_'s first row is the
    /// model's output for the token before pos(); the second is this step's to leave and the next step's to read.
    /// The engine's own runs the draft block.
    virtual void draft_step(int32_t token, int i);
    /// The floats of every recurrent layer's state together.  They are state_'s first.
    virtual size_t recurrent_floats() const = 0;
    /// Whether the recurrent layers leave their state after any tokens of a call, and not only after its first
    /// ones.  A window then takes more tokens than it has places for their states (snap_tokens()).
    virtual bool snaps_spread() const { return false; }
    /// How many of the vocabulary's first tokens hold nearly every token an answer writes; 0: the order says
    /// nothing of that.
    virtual int guess_vocab() const { return 0; }
    /// The token a model trained to guess a block of tokens at once fills the block with after the known one
    /// (guess_block()); -1: the model is not.  Its layers then run a call of block_pass_ as that block.
    virtual int block_mask() const { return -1; }
    /// In a call of block_pass_: what is done to the n tokens' scores at layer il's router, together, before each
    /// token is routed (route()).
    virtual void route_block(int il, float* scores, int n) { (void) il, (void) scores, (void) n; }
    /// The layers' places in state_, and the attention's caches: a row a position.  Only for the layers this
    /// engine runs (runs()).
    virtual void alloc_caches() = 0;
    /// What row_bytes(), save_rows() and load_rows() are for the layers this engine runs.
    virtual size_t card_row_bytes() const = 0;
    /// The basis this run's indexer cache is written in (QSA: 0 unrotated, 1 rotated).  A saved conversation
    /// carries it in its header; a file in another basis is refused rather than read, because the two bases
    /// score the same bytes differently.  0: the engine has no indexer and no field to compare.
    /// Public: the conversation store reads it from outside the engine (cache/conversations.hpp), and it
    /// returns a constant - it exposes no state and changes no behaviour.
  public:
    virtual int indexer_basis() const { return 0; }
    /// The quantum a parked conversation's blob may begin and end on: a packing unit (Qwen4's pooled indexer
    /// block, ratio 4) is never split across two blobs, because the shares of a block that straddles a blob end
    /// have no resident pooled row to read when that blob is written.  Qwen4 returns its indexer ratio while the
    /// lossless KV snapshot pack is armed and 1 otherwise; every other architecture keeps 1, which rounds to
    /// today's park() body.  Public like indexer_basis() - the store reads it from outside - and a constant.
    virtual size_t snapshot_quantum() const { return 1; }
  protected:
    virtual void save_card_rows(int64_t first, int64_t n, uint8_t* dst) = 0;
    virtual void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) = 0;
    /// The scratch of the architecture's own kernels, a fbuf() each.  Called twice: the first time only counts.
    virtual void assign_scratch() = 0;
    /// The widest input lin() gets, beside the model's width and the FFNs'.
    virtual int widest() const = 0;
    /// The copies of a token's embedding a layer's input starts from.
    virtual int streams() const = 0;
    /// A layer from its input to its router's copy (a layer without routed experts: to its end).
    virtual void layer_head(Layer& L, int il, int n) = 0;
    /// The routed experts' sum (fo_) into the layer's output.
    virtual void layer_tail(Layer& L, int il, int n) = 0;
    /// The model's output for `rows` tokens from row `first` of the call, normed: what the output matrix takes.
    virtual void output_rows(int first, int rows, float* h) = 0;
    /// The output projection of n rows: the vocabulary head's product.  The default is lin(), so every call site
    /// reads exactly as before; an architecture whose head has a cheaper kernel for a few rows overrides it.  The
    /// default lives here, not in engine.cpp, so a family can add a hook without editing the shared source.
    virtual void output_lin(const Dev& w, const float* x, float* y, int n) { lin(w, x, y, n); }
    /// A token's experts and their weights from its scores at layer il's router.  `token` is the token the row is
    /// for, or -1 where it has none (a picture's row, the draft block).  tmp: 2 * n_expert_ floats of scratch.  A
    /// prompt batch's tokens are routed by several threads at once: it changes nothing of the engine's.
    virtual void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const = 0;
    /// A prompt batch's routing on the card: n tokens' experts and weights from their scores in rl_, n_used_ a token
    /// into ids and w (on the card), what route() gives them up to the last bits of a weight.  False: the host routes.
    virtual bool route_card(int il, int n, int32_t* ids, float* w) {
        (void) il, (void) n, (void) ids, (void) w;
        return false;
    }
    /// The shared expert, into fo_.  It runs on the GPU while the host routes.
    virtual void moe_shared(const Layer& L, int il, int n) = 0;
    /// The scores of a layer's router for n tokens, into rl_.  The engine's own: the router's matrix times the
    /// experts' input (xn_).
    virtual void router_scores(const Layer& L, int n);
    /// What `rows` rows of the routed experts' products become: gu holds n_ff gate values and then n_ff up values a
    /// row, and h gets n_ff values a row.  limit is the layer's limit on the up values.  The base's is GELU of the
    /// gate when gelu_, else SiLU within limit.
    virtual void experts_act(const float* gu, float* h, int n_ff, int rows, float limit,
                             const ExpertScales* es) const;
    /// What is done to `rows` rows of logits on the card before they are copied out.
    virtual void finish_logits(float* logits, int rows) { (void) logits, (void) rows; }
    /// What a token's embedding is multiplied by on its way in.
    virtual float embed_scale() const { return 1.f; }
    /// What a sequence has beside its recurrent state and its rows, in bytes: it is saved and brought back with
    /// the state (save_state(), load_state()).  load_extra() gets the position the state is for.
    virtual size_t extra_bytes() const { return 0; }
    virtual void load_extra(const uint8_t* src, int64_t pos) { (void) src, (void) pos; }
    /// Layer il's part of what save_state() writes, to its place in dst: the layer's recurrent state, and what
    /// extra_bytes() counts for it, as they are once the layer has run every token before `pos`.  The card is
    /// done with the layer when this is called.  save_state() is this for every layer; read() calls it for a
    /// layer when the layer gets to a checkpoint, which is before the layers after it do.
    virtual void save_layer(int il, int64_t pos, uint8_t* dst) = 0;
    /// Rows a token keeps of its own from one layer run to the next beside its rows of r_ (a looped core's residual
    /// streams).  Where there are any, read() takes a group of calls through each layer run, in the order next_layer()
    /// gives, with the group's rows and these on the card.  carry_at() points the architecture's buffers of them at a
    /// call's: carry_rows() blocks of rows_ rows each from `at`, or back at its own with null.  The default is none,
    /// and a family without them reads exactly as it did.
    virtual int carry_rows() const { return 0; }
    virtual void carry_at(float* at) { (void) at; }
    /// What save_layer() writes of layer il that its run under way changes: all of it where a layer runs once a token.
    virtual void save_run(int il, int64_t pos, uint8_t* dst) { save_layer(il, pos, dst); }
    /// A looped model's applications: the layer key whose staged experts a grouped read may keep resident between the
    /// applications of that layer.  -1 (the default): no key, so every application stages as it did.  With a key and
    /// stage_layers() > 1, read() keeps one staging slice a key until that layer's last application.
    virtual int stage_layer(int il) const { (void) il; return -1; }
    /// How many stage_layer() keys a read may keep staged at once (1: today's single buffer).
    virtual int stage_layers() const { return 1; }
    /// The draft block's attention for n tokens from position `pos`.  xn_ and xq_ hold its normed input; ao_ gets
    /// its output, and the tokens leave their rows in its caches.  block_rows() only leaves the rows.
    virtual void block_attend(int64_t pos, int n) { (void) pos, (void) n; }
    virtual void block_rows(int64_t pos, int n) { (void) pos, (void) n; }
    /// Which recording of a layer's head fits n tokens from pos().  Launches that are sized by the rows they read
    /// are recorded once for each size (room()), and the architecture numbers the sizes from 0.
    virtual int head_key(int il, int n) const { (void) il, (void) n; return 0; }
    /// Which recording of a layer's tail fits n tokens: a recording numbered as the head's is.
    virtual int tail_key(int il, int n) const { (void) il, (void) n; return 0; }
    /// layer_head() takes step()'s rows in one call: the products for every row at once, and each row's recurrent
    /// state and attention rows from its own sequence (rows_of_, seq_state(), seq_buf()), its position from at_.
    /// Otherwise step() runs the head a row at a time, with the row's sequence bound.
    virtual bool batch_heads() const { return false; }
    /// A window of two or more tokens may go through the layers in two halves (halves_), the host handing the card
    /// one half's launches while it computes the other half's experts.  False: the window's tokens go through
    /// together.  An arch whose per-row recurrent state is written by those launches, and whose halves' enqueue order
    /// therefore decides the state, says no: the whole path is both exact and, on this rig, not slower.
    virtual bool window_halves() const { return true; }
    /// read() may take a layer through every call's rows before the next layer does.  False: it takes each call
    /// through the layers in order, which a model whose layers run more than once needs.
    virtual bool reads_by_layer() const { return true; }
    /// The architecture's step() rows leave the recurrent state after a row at Row::snap (step() with guesses).
    virtual bool rows_snaps() const { return false; }
    /// step()'s rows: each row's sequence and position, row after row, published for the whole step so the MoE path
    /// reads a row's sequence even when the head is not batched; else null.  snap: for the first of a sequence's two
    /// rows, where every recurrent layer leaves the state after it (at its place in state_, as a window's snapshots),
    /// for keep_step() to go back to; else null.
    /// Public: the decode path's reused row buffers (decode.cpp, graphs.cpp) live outside the class so a call makes
    /// no heap allocation, and they must name this type.
public:
    struct Row {
        int seq;
        int64_t pos;
        float* snap = nullptr;
    };
    /// The pinned host complement's bytes for one non-resident (layer, expert), in a slot's layout (gate at 0,
    /// up at gu_bytes, down at gu2(), zero tail), or null when HYPER_QWEN4_EXPERT_COMPLEMENT is off, the pair is
    /// resident, absent or out of range.  The miss path's one door into the complement; it never reads a file.
    const void* complement_blob(int layer, int expert) const;
protected:
    const Row* rows_of_ = nullptr;
    int n_rows_of_ = 0;
    /// p, a place in the bound sequence's recurrent state, at the same place in sequence s's.
    float* seq_state(int s, const float* p) const;
    /// p, a place in one of the bound sequence's buffers (kv_alloc(), seq_alloc()), at the same place in s's.
    void* seq_buf(int s, const void* p) const;
    /// The rotary position of a row of text: its place in the sequence, unless pictures before it took fewer
    /// positions than rows.
    virtual int64_t turn(int64_t row) const { return row; }
    /// The layer the model runs after il: the base's is the next one.
    virtual int next_layer(int il) const { return il + 1; }
    /// How many layer runs a call makes: the base's is a run a layer.
    virtual int visits() const { return hi_ - lo_; }
    /// How many times one call runs physical layer il: one for the base, three for a run of a looped core.
    /// The routed counters are bumped once per visit, so a core layer's counts are already three times a single-run
    /// layer's.  cold_weight is used only for the uncounted floor (used_raw()), so a cold start gives the core about
    /// three times the slot share without weighting the counted traffic a second time.  A ratio, not a floor: no
    /// layer is forced into the cache or into RAM.
    int cold_weight(int il) const;
    /// Fills cold_w_ once the layer table is complete: cold_weight() reads it from then on.
    void fill_cold_weight();
    /// The rating of expert i of layer il (EXPERT-RATING.md): hot + kRatingUsed * used + kRatingPartner * partner.
    /// hot is the decayed routed count of the task window over every layer's total; used is the lifetime profile
    /// share over every layer's total; partner is the sum of the hot values of the experts most often routed beside
    /// it, bounded to 1.  hot and used are each in [0, 1], so R is at most 1 + 0.40 + 0.25 = 1.65.  The fill, the
    /// warm and the swap admission order by this: a cold start with hot zero is the profile order, and the task
    /// takes over as it runs.
    double expert_rating(int il, size_t i) const;
    /// hot(l,e), used(l,e) and B(l,e) of expert_rating(), for the load line and the ordering.
    double hot_share(int il, size_t i) const;
    double used_share(int il, size_t i) const;
    /// prior_[i] + use_[i], or cold_weight(il) when both are zero: the profile term, unnormalized, and the only
    /// place the layer's visits enter the rating.
    double used_raw(int il, size_t i) const;
    /// Recompute hot_all_ and used_all_ (expert_rating()'s all-layer normalizers).  O(experts), at an ordering and
    /// once per written follow(); never in the GPU stream.  full=false with a policy skips the O(experts) rebuild:
    /// expert_rating() then reads policy_->value() and only policy_->refresh() runs.  Speed: PENDING.
    void refresh_scores(bool full = true);
    /// Recompute partner_ and used_thresh_ from the hint, at an ordering and once per re-rank, never per token.
    void refresh_partners();
    /// The load line: how many resident slots came from hot and how many from used, and the weights.
    void report_rating() const;
    /// Fill net_load_ with one row a memory class, from the member the census maps.  O(classes):
    /// twenty add() calls, no allocation, no card, no clock.  A class with no owner keeps a 0 row.
    void census_classes();
    /// The PLE row cache's held bytes.  The 10.73 GiB table is a read-only mapping, never
    /// residency (AGENTS.md section 3): only cache_bytes() may be counted, and it is Nvme/evictable.
    /// The base engine has no table, so 0; Qwen4 overrides it (Hunk 4).
    virtual size_t net_ple_cache_bytes() const { return 0; }
    /// A 64-bit FNV-1a of what save_profile() would write, so an unchanged session writes nothing.
    uint64_t profile_sum() const;
    /// The buffers that hold a row a token, and pos(), moved `by` rows on (back, when negative): a call for one
    /// token then works in the place of another row of a window (run()).  An architecture adds its own buffers
    /// that a layer's head leaves for the layer's tail.
    virtual void shift_rows(ptrdiff_t by);
    /// The tokens of a window of t that leave the recurrent state as it is after them, a bit a token.
    unsigned snap_tokens(int t) const;
    /// The other names of a tensor or a metadata key in the files of this architecture, or null.
    virtual const Names* tensor_alias(const char* name) const { (void) name; return nullptr; }
    virtual const Names* meta_alias(const char* key) const { (void) key; return nullptr; }

    // ---- what it builds on ----
    /// Whether layer il is this engine's: one of [lo_, hi_), or the draft block on the card that ends the model.
    bool runs(int il) const { return il >= lo_ && (il < hi_ || hi_ == n_layer_); }
    size_t card_state_bytes() const { return state_n_ * sizeof(float) + extra_bytes(); }
    /// Every expert the cache can hold is in its cache.  The cache's promise is about the experts that have a
    /// slot path, not every routed expert: fill_expert_cache() skips a layer whose three types native_mmvq cannot
    /// read, and those experts always run on the host.  Dividing cached_ by n_moe_ * n_expert_ let one such layer
    /// keep this false forever and switch off every all-resident gate (TODO W14); cache_experts_ is the matching
    /// denominator, set by fill_expert_cache() when it sizes the arena.  -1 means no cache was filled (GPU experts
    /// off, or the card had no room), so nothing is resident.
    bool all_cached() const {
        if (n_moe_ == 0) return true;   // a dense engine has no routed expert to miss
        return cache_experts_ >= 0 && cached_ == cache_experts_;
    }
    /// The rows a call of n tokens leaves in r_, to h (pinned) for the next card's engine, which goes on from them.
    void hand_on(int64_t pos, int n, float* h);
    float* pass_rows(int n);
    /// kGuessMat: quantized again to guess_type_ (Q4_0, Q5_0 or IQ4_NL), for a matrix only guesses are made with: a
    /// guess is checked, so a less exact one costs a wrong guess now and then and no token.
    enum Want { kF32, kFloatMat, kAnyMat, kGuessMat };
    uint32_t guess_type_ = 2;   ///< kGuessMat's type, GGML_TYPE_Q4_0
    Dev upload(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
               float (*fix)(float) = nullptr);
    Dev upload_as(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                  float (*fix)(float));
    float global_scale(const TensorInfo& t) const;
    const TensorInfo* tensor(int il, const char* name) const;
    const Shards& home(const TensorInfo& t) const;
    const MetaValue* meta_in(const Shards& g, const char* key) const;
    /// A number of the model's shape, which its file must have.
    int shape_i(const char* key) const;
    float shape_f(const char* key) const;
    void load_shape();
    /// The tensor the final output norm is read from and its width.  The default is "output_norm.weight" at the
    /// model's own width; an arch whose output goes through a wider stream mix (Qwen4's four hyper-connection
    /// streams) names its own.
    virtual const char* output_norm_name() const { return "output_norm.weight"; }
    virtual int output_norm_width() const { return n_embd_; }
    void load_moe(int il, bool shared = true);
    void alloc();
    void shared_scratch();
    float* draft_input(const int32_t* tokens, int64_t row, const float* h, int n);
    /// The rows the draft block keeps for tokens [first, n) of a call that has run.  Virtual because a family whose
    /// block conditions on a wider residual (Qwen4's four streams) builds its own input.
    virtual void draft_rows(const int32_t* tokens, int first, int n);
    void guess_block(int32_t token);
    const Image* image_at(int64_t row) const;
    bool input(int32_t token, int64_t row, float* dst) const;
    void lin(const Dev& w, const float* x, float* y, int n, const void* xq = nullptr, int rows_per_x = 0);
    void lin_raw(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x);
    /// The layer's ExpertScales for rows of the experts ids[r] (on the card), or none.
    ExpertScales expert_scales(const Layer& L, const int32_t* ids = nullptr) const;
    void fill_expert_cache();
    /// HYPER_EXPERT_LAYER_COMPLETE: layer il has a slot path and all n_expert_ of its experts are resident.  The
    /// card router fires only when every expert of a layer is on the card, so residency.cpp's shrink/grow trade
    /// reads this to leave a whole layer alone and fill.cpp admits a layer whole or not at all.
    bool layer_is_whole(int il) const;
    /// --expert-policy adaptive: build the policy's table once, from the profile and the rating's terms.
    void init_policy();
    /// Reads the experts outside VRAM into the mapped file's pages, most used
    /// first, up to what RAM can hold; the least used stay on disk. No copy:
    /// the bytes are the file's own pages. `sync` runs it on this thread.
    void start_warm(bool sync);
    /// Holds the experts outside VRAM in RAM for the whole run, most used first.
    /// Their pages are the mapped file's own pages: one copy, no pool. This is
    /// what keeps a prompt's expert reads at memory speed instead of a page
    /// fault each; 512 MiB stays free after the load.
    void hold_experts();
    void ensure_stage();
    void start_swaps();
    void plan_ahead(Layer& L, int il);
    void run(const int32_t* tokens, int n);
    bool pick_way(int t);
    void took_way(int t, double ms);
    void layer(int il, int n);
    void save_last(uint8_t* dst);
    void moe_router(const Layer& L, int n);
    /// HYPER_QWEN4_ROUTER_FUSED=1: whether this call's routing takes the one-launch form.  moe_router() launches it
    /// and moe() reads its picks from the doorbell block, so both ask this one question and cannot disagree.
    bool router_fused_for(const Layer& L, int n) const;
    bool moe(Layer& L, int il, int n, const std::function<void()>* first = nullptr);
    bool card_moe(int n);
    /// Where moe_card()'s capture can be cut (HYPER_QWEN4_GRAPH_SPLIT, graph_split.hpp).  kNone falls through to
    /// moe(); kWhole is the all-resident card lane, whose pre is the whole body; kMixed splits the mixed lane at
    /// the host seam, pre ending at moe_sum() and post starting at moe_add().
    enum class CardCut { kNone, kWhole, kMixed };
    /// Today's single-launch moe_card(), statement for statement: every refusal and the arm off call this.
    bool moe_card_eager(Layer& L, int il, int n);
    /// C-2a (device_hits.hpp): one resident_plan() launch after the route kernel, into this layer's group of the
    /// mapped ring, then the mapped error word is checked and the plan is compared to the host rule.  Observe
    /// only: nothing the answer reads changes, and an unarmed build never reaches the kernel.  Eager only: the
    /// ring counter is a kernel argument by value, so a captured replay would bake one value (design B3).
    void device_hits_produce(Layer& L, int il, int n);
    /// The host half of the cut: class gate, slot row upload, pinned buffer growth, residency row.  Never
    /// captured.  kNone means the layer keeps moe() and its fence.
    CardCut moe_card_plan(Layer& L, int il, int n);
    /// C-1 capture legality probe (qwen4-upstream/c1-capture-legality-probe.md section 2b,
    /// runtime/engine/capture_probe.hpp): a throwaway capture of route_card() + the mixed copy and its own event,
    /// launched and queried outside any capture, compared bit for bit with one eager route + copy.  One comparison
    /// a process, before any pre graph is recorded.  False: the caller keeps its path.  On a finding it poisons the
    /// lane and returns moe_card_eager()'s answer for this call.
    bool moe_card_probe(Layer& L, int il, int n);
    /// The captured body up to moe_sum(): route_card(), the mixed D2H copy and event, gate/up, act, q8_1, down,
    /// sum.  Never reads recording_ (the class was decided by plan()).
    void moe_card_pre(Layer& L, int il, int n, CardCut cut);
    /// The host seam between the two launches: the landed event's poll, the prefetch block, miss compaction and
    /// the tail rule, the CPU experts (h_cpu_ cleared first).  Returns the misses it ran.
    int moe_card_seam(Layer& L, int il, int n);
    /// The second captured body: moe_add() only, launched when the seam found a miss.
    void moe_card_post(int n);
    bool moe_card(Layer& L, int il, int n);
    const float* biased(const Layer& L, const float* scores);
    /// Whether an n-row call takes layer L's routed experts through the grouped MMQ path (moe_rows()) rather
    /// than a few rows at a time (moe()).  Two admission terms: n >= kStageRows (32, the prompt path), or a
    /// batched decode step of n >= 4 rows that cross sequences (the multi-seq term via rows_cross()).  A single
    /// row crosses nothing and is never admitted, and a prompt or window call stays on the n >= kStageRows term.
    bool batched(const Layer& L, int n) const;
    /// The routed experts' rows a call routed on the card has room for (d_): a window of a model that guesses its
    /// own block, or kSumRows.  The others keep kSumRows, whose windows past it are routed on the host as before.
    int card_rows() const;
    void moe_add(int n);
    /// Joins a posted CPU experts job if one is outstanding.  All callers drain through moe_add(); this is the
    /// belt for a read or a call that ends between a post and its add.
    void moe_pipeline_drain();
    template <class F>
    void* record(F&& work);
    /// HYPER_QWEN4_HEAD_CAPTURE=1 (exact 1, off by default; graphs.cpp capture_head): window()'s one-row output
    /// head (final mixer + vocab product + finish_logits) as a recorded graph ending at wlogits_.  True when the
    /// graph was captured or launched; false runs today's eager head in window() unchanged.  The logits D2H and
    /// its sync stay outside the capture (window()).
    bool capture_head(float* h, int rows);
    void moe_rows(Layer& L, int il, int n);
public:
    /// HYPER_QWEN4_MOE_FUSED's prompt counter: the cached class runs the fused pair could not take since the last
    /// read, taken and cleared here so one request prints it once.  Zero when the arm is off.  Public because the
    /// serve log prints it from outside the class (runtime/cli/serve.cpp).
    long long moe_fused_take();
protected:
    /// `dst`/`own`: the read's lookahead copies into an explicit staging slice and leaves the single-buffer
    /// bookkeeping alone (own = false); every other caller keeps the buffer stage_base() names.
    void stage(const Layer& L, const int32_t* experts, int m, void* stream, bool alone = false,
               uint8_t* dst = nullptr, bool own = true);
    /// Waits for the thread the ahead staging runs on, so its fill, its copies and its bookkeeping are done.
    void stage_join();
    /// The prompt read's lookahead: while a layer runs, the next layer's uncached experts are copied into the
    /// slice that layer will use.  stage_read_start() queues the first layer, stage_read_next() joins the copy
    /// the layer about to run was given and queues the one after it.  Both are no-ops unless the read found a
    /// second slice, so a card with one slice keeps the single-buffer path exactly as it was.
    void stage_read_start(int il, int n);
    void stage_read_next(int il, int next_il, int n);
    void stage_read_queue(int il, int slot, int n);
    void stage_read_join();
    /// The base of staging slice `slot`: 0 is the widened buffer, 1.. the read's extra slices (stage_more_).
    uint8_t* stage_slot_base(int slot) const;
    /// The upload-done and last-read events of the read's slices; created when the slices are, freed after them.
    void stage_events_make(int slots);
    void stage_events_free();
    /// HYPER_QWEN4_STAGE_RING=1: the prompt's expert copies through a pinned ring on a copy stream.  The seam
    /// (defined in stage.cpp) is called once per prompt group, in order: group 0 starts the ring and issues the
    /// prologue, every call waits the compute stream on its group's slot (never the host) and issues the copy
    /// for group + kStageRingLookahead from `copies`.  Returns the device base holding `group`, or nullptr when
    /// the arm is off or the ring cannot stage it (the caller keeps the old path).
    uint8_t* stage_ring_group(int group, int groups, const StageRingCopy* copies);
    bool stage_ring_ensure();
    void stage_ring_free();
    void mind_memory();
    void follow(int written);
    void follow_loop();
    /// HYPER_QWEN4_ROUTER_CACHE=1 lanes (experts.cpp): follow_loop_lanes() is the follower thread in that mode -
    /// it dispatches each non-prefetch copy's host read to the lane its source class names, then uploads the
    /// dispatched copies in dispatch order; lane_loop(lane) does one lane's reads into its own pinned buffer.
    /// Arm off: neither runs, no lane thread or buffer exists, and follow_loop() is today's path unchanged.
    void follow_loop_lanes();
    void lane_loop(int lane);
    /// HYPER_QWEN4_CPU_PREWARM=1 (experts.cpp): cpu_prewarm_enqueue() queues one (layer, expert) page
    /// touch from router_cache_ask (pool.cpp, before its kAsked store); cpu_prewarm_loop() faults the
    /// expert's mapped gate/up/down spans read-only on dedicated thread(s), never on a compute pool.
    /// Arm off: no thread, no queue, no state; the follower and lanes are today's path unchanged.
    void cpu_prewarm_loop();
    void cpu_prewarm_enqueue(int il, int e);
    // R04: the predicted-copy pipeline.  claim_swap() is the one arrival path, called by follow() and by moe()'s
    // point of use; in_flight_swap() finds a copy for (layer, expert); wait_and_claim() waits on that copy's event
    // only where the expert is read and releases its pool entry once; prefetch_collect_stall() reads the trace's
    // measured wait from CUDA event pairs at the request boundary.
    struct Swap;
    void claim_swap(Swap& s);
    Swap* in_flight_swap(int il, int e);
    // Uncapped swap-table acquisition: takes a kFree entry (CAS to kReserved; the caller fills the
    // fields, then publishes kAsked - the follower acts only on kAsked) or appends a new entry when
    // none is free.  Entries are cheap host structs, so this cannot fail for count reasons and never
    // returns nullptr for one; growth is under swap_m_ and each entry is its own heap object, so a
    // Swap* held by the follower or a lane stays valid across growth.  claim_swap() returns the
    // entry to the free list (kFree).  swap_acquire_locked() assumes swap_m_ held; swap_acquire()
    // takes it.  swap_grow_to_locked() preallocates to a floor (start_swaps only).
    Swap* swap_acquire_locked();
    Swap* swap_acquire();
    void swap_grow_to_locked(int n);
    void wait_and_claim(Swap& s);
    void prefetch_collect_stall();
    /// The half-life follows the workload, once a request (trim()): the answer's hit rate over the last requests, a
    /// long answer, and a new prompt each push it within 128..2048 written tokens.  Prints when it changes.
    void adapt_half();
    /// A completed read's routed experts (read_use_) folded into recent_ once, then follow(0) for the arrivals.
    void fold_read(int64_t n);
    /// The card's routing copied back by moe_card(), folded into the policy once (HYPER_CARD_ROUTING).
    void fold_card_ids();
    void embed(int32_t token, float* dst) const;
    void dbg(const char* name, int il, const float* dev, int n);
    float* fbuf(size_t n);
    int room(int n) const;
    int room_key(int n) const;
    void* dmalloc(size_t bytes, const char* what);
    void* hmalloc(size_t bytes, const char* what);
    void hfree(void* p);
    std::vector<uint8_t> ram_keep(const std::vector<float>* lately = nullptr) const;
    bool read_file(uint8_t* dst, const uint8_t* src, size_t n) const;
    /// A write into VRAM, on st_.  Every one of them goes through these two or is an async call on a stream of
    /// its own: see the note on h2d() in engine.cpp.
    void h2d(void* dst, const void* src, size_t bytes);
    void zero_vram(void* dst, size_t bytes);
    /// An attention cache for alloc_caches(): `bytes` for every `per` rows, with addresses for the whole context
    /// and VRAM for the rows the sequence has reached (cover()).
    void* kv_alloc(size_t bytes, int per);
    /// A buffer of the sequence's own that does not grow with it, such as a window layer's ring of rows.
    void* seq_alloc(size_t bytes, const char* what);
    /// VRAM in every attention cache for the rows below `end`, before a call writes them.
    void cover(int64_t end);

    // VRAM mapped onto addresses reserved for the most it can be, a piece at a time (CUDA's virtual memory
    // management): it grows and shrinks at its end and keeps its address, which recorded launches hold.
    struct Mapped {
        unsigned long long base = 0;   ///< a CUdeviceptr
        size_t reserved = 0, mapped = 0;
        std::vector<std::pair<unsigned long long, size_t>> pieces;   ///< allocation handles and their bytes, in order
    };
    struct Kv : Mapped {
        size_t bytes = 0;   ///< for every `per` rows
        int per = 1;
    };
    kv_host::KvTier kv_host_;
    void* kv_stage_ = nullptr;
    size_t kv_stage_bytes_ = 0;
    /// The host KV tier's fit, measured once before alloc() pins its arenas and before the load warms the
    /// experts into the file cache.  The concurrency ladder reads this figure, so the two checks cannot
    /// disagree (a second measurement after the warm counts reclaimable file pages as unavailable).
    size_t kv_host_free_ram_ = 0;
    bool kv_host_free_ram_measured_ = false;
    void vmm_reserve(Mapped& m, size_t bytes);
    void vmm_map(Mapped& m, size_t bytes, size_t piece, const char* what);
    void vmm_unmap(Mapped& m, size_t bytes);
    void vmm_settle();
    void vmm_free(Mapped& m);
    /// The pool (Options::vram_pool): handles of pg_ bytes, claimed once, that the maps take from and the unmaps give to.
    void vpool_claim(size_t bytes);
    bool vpool_claim_to_budget(size_t margin, size_t limit, size_t& claimed);
    size_t vpool_bytes() const { return vpool_.size() * pg_; }
    size_t kv_step_bytes() const;
    void shrink_cache(size_t bytes);
    int grow_cache(size_t bytes, bool later = false);
    /// The prefill phase (--phase-swap): read() gives the expert cache back for a long prompt, end_read() fills it
    /// again for the answer.  The two are a swap, not a loss: the experts leave in their least used order and come
    /// back in their most used one, from the copy the engine holds in RAM.
    void begin_prefill_phase(int n);
    void end_prefill_phase();
    /// The answer's half of the swap when no swap is asked for: the read's buffers are gone, so the expert cache
    /// takes the VRAM back, down to the reserve.  Without it a 6.9 GB read left 6.0 GB for the answer and 2 GB idle.
    void grow_after_read();
    void fill_now();
    /// Before a layer's attention runs, copy that layer's uncached experts into the staging buffer on `up_`, so the
    /// fill and the H2D overlap the attention instead of the layer's own MoE.  The buffer is free at the top of a
    /// layer (the layer before recorded ev_free_ when its last round was read), so no second buffer is needed.
    /// Only when the previous call left the very same set there is nothing to do.  Applies to every family that
    /// stages experts; it changes no bytes, only when they travel.
    void prefetch_moe_layer(int il, int n);
    /// read()'s turn callback while a layer runs, and which turn it is: lent to read_tick() for a long layer.
    const std::function<bool(int, int)>* read_turn_ = nullptr;
    int read_turn_k_ = 0, read_turn_of_ = 0;
    void widen_stage();
    void narrow_stage();
    void resize_card_cache(int mib);   ///< resize_cache() and mind_vram() for this engine's card
    bool mind_card_vram();
    size_t trim_card_kv(int64_t end);
    int64_t kv_rows_for(int64_t end) const;   ///< the rows cover() maps for `end`
    void held_is_budget();
    void settle_swaps();
    Options opt_;
    std::unique_ptr<Shards> gg_;
    std::unique_ptr<Shards> dg_;      ///< Options::draft_model, while the draft block is read from it
    std::unique_ptr<Shards> df2_;     ///< DFlash2 GGUF sidecar (slice 2 plan only, no upload); null unless
                                      ///< HYPER_QWEN4_DFLASH2=1 and --dflash2-model / its env var names one
    const Shards* block_ = nullptr;   ///< the file the draft block is in: gg_ or dg_
    std::shared_ptr<Workers> workers_;   ///< on several cards, one for all of them: they take turns
    // kFamilies moe_pipeline: moe() posts a layer's CPU experts and moe_add() joins them.  The job outlives moe(),
    // so it owns everything it reads but the two engine buffers (h_x_ and the layer's out row in h_cpu_), which
    // moe_add() consumes before anything can move them.  One at a time: every moe() that returns true is followed
    // by moe_add() on the same thread.
    Workers::Job pipe_job_ = 0;
    float* pipe_out_ = nullptr;                        ///< the h_cpu_ row the posted job writes
    std::chrono::steady_clock::time_point pipe_t0_{};   ///< when the posted CPU work started, for stats_.cpu_ms
    int node_ = -1;
    // A layer split (open()).  The layers of the model are [lo_, hi_) here, and the engine of the next card has
    // the ones after.  A later card's engine reads its first layer's input from pass_, which the one before wrote:
    // a row of the residual a position, from pass_at_.
    int lo_ = 0, hi_ = 0;
    int end_ = -1;                        ///< what open() asked for hi_; -1: the model's end
    bool split_ = false;                  ///< one of several engines: a call sets its card first
    std::unique_ptr<Engine> next_;
    int64_t read_draft_calls_ = 0;               ///< read_draft_calls_for_test()
    const float* pass_ = nullptr;
    int64_t pass_at_ = 0;
    float* h_pass_ = nullptr;             ///< pinned; h_pass_rows_ tokens' rows
    int h_pass_rows_ = 0;
    mutable Stats all_stats_;             ///< stats() of every card's engine together
    double node_share_ = 0;
    std::atomic<bool> map_quit_{false};
    /// The RAM warm that overlaps the card's fill: the experts that do not go
    /// to VRAM are read once while the cache is uploaded. fill_expert_cache()
    /// starts it once it knows which experts stay out; load() joins it.
    std::thread warm_thread_;
    WarmProgress warm_;
    std::vector<std::pair<const uint8_t*, size_t>> warm_spans_;
    std::chrono::steady_clock::time_point warm_started_{};
    bool warm_on_load_ = false;           ///< fill_expert_cache() warms only during load(), never on a resize
    /// Options::lock_experts: the experts whose pages are locked (layer * n_expert + expert), first by mapper_, then
    /// by relock() between requests once mapper_ is done (locks_ready_)
    std::vector<uint8_t> locked_;
    std::atomic<bool> locks_ready_{false};
    /// The default hold (hold_experts()) took the outside experts: relock() then keeps locked_ in
    /// step with the cache, as it does for Options::lock_experts.
    bool hold_ = false;
    void lock_outside(const std::vector<std::pair<int, int>>& outside, const char* why = nullptr);
    void relock();
    void* st_ = nullptr;   ///< the stream everything but the staging ahead runs on
    bool freeze_experts_ = false;            ///< HYPER_FREEZE_EXPERTS: the experts' split is frozen
                                             ///< for the engine's whole run (see Engine::load())
    bool draft_sync_guard_ = false;          ///< armed at load (default on, =0 control): a guess may skip cover()'s drain
                                             ///< when cover() moved no cache memory (runtime/draft_sync.hpp)
    bool freeze_experts_asked_ = false;      ///< the env was set: refreeze_experts() puts it back after the
                                             ///< serve VRAM resize lifted it (unfreeze_experts())
    bool layer_complete_ = false;            ///< HYPER_EXPERT_LAYER_COMPLETE=1: the cache admits whole layers only,
                                             ///< highest total use first, so each complete layer's router runs on
                                             ///< the card (fill_expert_cache() sets it; off is the per-expert fill)
    std::vector<uint8_t> layer_whole_;       ///< per layer, 1 when every one of its experts is resident (the arm)
    void* blas_ = nullptr; ///< cuBLAS on st_
    void* blas_ws_ = nullptr;   ///< TRIM_STACK: the explicit 4 MiB cuBLAS workspace (freed before blas_destroy)
    bool trim_stack_ = false;   ///< HYPER_QWEN4_TRIM_STACK (default on, =0 rollback): workspace + pass-graph cap
    std::map<std::vector<int>, uint64_t> pass_used_;  ///< TRIM_STACK: last-launch clock per whole-pass graph
    uint64_t pass_clock_ = 0;
    size_t pass_graph_cap_ = 16;   ///< TRIM_STACK: whole-pass graphs kept (94c421f4cb); 0 = unbounded
    void evict_pass_graphs(size_t max_keep);  ///< graphs.cpp: destroys LRU passes past the cap, on an idle stream
    void* ev_ = nullptr;   ///< marks the router's copy to the host: ev_row_'s first, or a window's row's own
    void* ev_row_[8] = {}; ///< one for each token a window can have
    // HYPER_QWEN4_DOORBELL=1: the router publishes its scores and the experts' input into mapped pinned memory and
    // moe()'s fence reads them by polling the ready word instead of synchronising ev_.  Off, the copy2 + ev_ path
    // runs unchanged.  See runtime/doorbell.hpp for the two references this takes its structure from.
    doorbell::State doorbell_;
    doorbell::Block doorbell_block_;
    uint32_t doorbell_pending_ = 0;  ///< the published step moe()'s fence must read; 0: none published
    uint32_t fused_step_ = 0;        ///< the step the one-launch router published (HYPER_QWEN4_ROUTER_FUSED); it
                                     ///< says the block's picks, not a stale earlier publication, are this call's
    std::vector<void*> dev_allocs_, host_allocs_;
    std::vector<void*> graphs_;   ///< every recorded graph, to destroy
    /// HYPER_QWEN4_GRAPH_SPLIT: a mixed-lane buffer grew after it was captured, so a recorded pre graph may hold a
    /// pointer that moved.  Sticky: every later call takes moe_card_eager() instead of a stale graph.
    bool card_split_poisoned_ = false;
    /// HYPER_QWEN4_CAPTURE_PROBE's throwaway capture (graphs.cpp: Engine::moe_card_probe): its two pinned pairs, its
    /// own event, and the one-comparison-a-process flag.  Allocated for the one call and freed at its end; declared
    /// here so the probe's state sits beside the poison word it may raise.
    void* probe_ids_ = nullptr;      ///< pinned: the throwaway graph's copied picks
    void* probe_w_ = nullptr;        ///< pinned: their weights
    void* probe_ref_ids_ = nullptr;  ///< pinned: one eager route's picks, the reference
    void* probe_ref_w_ = nullptr;    ///< pinned: their weights
    void* probe_ev_ = nullptr;       ///< recorded inside the throwaway graph, queried outside it
    bool probe_done_ = false;        ///< the comparison has run (or been declined) for this process
    std::map<std::vector<int>, void*> passes_;   ///< a call's layers recorded as one (run()): by its tokens and
                                                 ///< every layer's head_key()
    void* tail_ = nullptr;        ///< one token's launches from the last layer to the logits, recorded
    /// HYPER_QWEN4_HEAD_CAPTURE's one-row head graph (graphs.cpp capture_head): mixer + vocab product to
    /// wlogits_, owned by graphs_ like every record() exec.  head_h_/head_r_ are the buffers it was baked for;
    /// head_poisoned_ stops the lane for the process after one failed capture, head_told_ prints one refusal line.
    void* head_ = nullptr;
    float* head_h_ = nullptr;     ///< the h row the head graph was baked for
    float* head_r_ = nullptr;     ///< r_ at the capture: the mixer reads it, so a moved r_ refuses the replay
    bool head_poisoned_ = false;  ///< a failed head capture: the eager head runs for the rest of the process
    bool head_told_ = false;      ///< the one head-capture refusal line a process prints
    /// The graph census and the stale-band sweep (runtime/engine/graphs.cpp, HYPER_QWEN4_GRAPH_LOG and
    /// HYPER_QWEN4_GRAPH_PRUNE, both off by default).  note_graphs() runs on an idle stream at the top of run()
    /// and step(); it is the only caller of the two below.
    void note_graphs(int live_band, bool report);
    int prune_graphs(int live_band);           ///< destroys the bands below the keep window, nulls their slots
    std::string graph_summary(int freed) const;   ///< the one line, by kind and by room() band
    /// True when a layer's head slots are numbered by the room() band (an attention layer: head_key() ==
    /// room_key()); false for a gated delta net, whose key stays 0 in every band.
    bool head_sized_by_room(int il) const;
    int graph_reported_class_ = -1;   ///< the band the census last printed for, so it prints once a band
    int graph_freed_ = 0;             ///< graphs the sweep has destroyed since the load
    // A recorded launch cannot be given the position as an argument: it reads it here when it runs.  eval() writes
    // the token's place in the sequence and its rotary position before it replays the layers.
    long long* at_ = nullptr;     ///< on the card: {pos(), turn(pos())}, and the same for a window's later tokens
    long long* h_at_ = nullptr;   ///< pinned
    // S4a (qwen4-upstream/verify-s4-device-tables-design.md section 2): the device
    // row table step() fills from the host Row state before any capture.  Layout is the design's first
    // form, "4xuint64 = 32B/row": word1 is pos, word0 carries seq_id in its low 32 (the high 32 is
    // reserved for S4b's seq_ptr_delta), words 2-3 are reserved (S4c's snap_offset and packed
    // snap_bit/seq_id/flags).  S4a fills pos+seq_id only; S4b's gated consumer in graphs.cpp reads
    // seq/pos from it (snap stays on the host Row, words 2-3 reserved for S4c).  Allocated once, sized rows_
    // rows, never grown or freed until unload, so the base a future capture bakes stays stable.
    struct RowTabRow {
        uint64_t seq = 0;     ///< word0: seq_id, low 32 bits
        uint64_t pos = 0;     ///< word1: at[] position
        uint64_t snap = 0;    ///< word2: S4c snap_offset (the step_snap_ slot), -1 none
        uint64_t packed = 0;  ///< word3: S4c snap_bit (bit 0) | seq_id << 1
    };
    static_assert(sizeof(RowTabRow) == 32, "S4a row table is 4xuint64 = 32B/row (design section 2)");
    RowTabRow* d_rowtab_ = nullptr;  ///< device row table: dmalloc()'d once at the first armed step()
    RowTabRow* h_rowtab_ = nullptr;  ///< its pinned staging buffer, hmalloc()'d with it
    int rowtab_rows_ = 0;            ///< rows the table was allocated for (rows_ at that first step)
    // S4d slice D4 (design section 3, option A): the cap of the per-sequence base array.  The widest plan this
    // engine builds is five CacheRequests an attention block (four KV buffers - each format's own four, and the
    // host slab's four planes - plus the indexer pool) over eleven full-attention blocks, plus the PLE pair:
    // 11 x 5 + 2 = 57.  The eleven are runtime/multi/seq_state.hpp's kSeqStateAttnLayers; f16 asks three a block,
    // so it sits under the cap.  A shape that asks for more disarms the table by name (kv.cpp), never overflows.
    static constexpr int kSeqTabBaseCap = 57;
    static_assert(kSeqTabBaseCap == 11 * 5 + 2,
                  "S4d base array: 11 attention blocks x 5 CacheRequests + 2 PLE = 57 (kSeqStateAttnLayers, "
                  "runtime/multi/seq_state.hpp)");
    // S4b (design section 2 (a)): per-sequence {state_base_ptr, kv_base_ptr, idx_base_ptr}, published by
    // seqtab_publish() (kv.cpp) at bind()/hold() when a sequence's state/bufs change, version++ a publish.  idx
    // stays 0: no single named indexer-base field exists in Seq/bufs_ (blocker, S4c+), never guessed.  S4d adds
    // buf: every base the plan handed the sequence, in plan order, so a consumer names a request index instead
    // of guessing an offset between separate allocations.  Immortal like the row table: dmalloc()'d once.
    struct SeqTabRow {
        uint64_t state = 0;  ///< state_base_ptr
        uint64_t kv = 0;     ///< kv_base_ptr (first Kv buffer's base)
        uint64_t idx = 0;    ///< idx_base_ptr: reserved 0 (see above)
        uint64_t buf[kSeqTabBaseCap] = {};  ///< S4d: seqs_[s].bufs[i].p for every i, in plan order
    };
    static_assert(sizeof(SeqTabRow) == 24 + kSeqTabBaseCap * 8,
                  "S4b/S4d seq table is 3xuint64 + 57xuint64 = 480B/seq");
    SeqTabRow* d_seqtab_ = nullptr;  ///< device seq table: dmalloc()'d once at the first armed publish
    SeqTabRow* h_seqtab_ = nullptr;  ///< its pinned staging buffer, hmalloc()'d with it
    int seqtab_seqs_ = 0;            ///< sequences the table was allocated for (seqs_.size() then)
    int seqtab_bases_ = 0;           ///< S4d: the shape's base count, recorded at the first publish (a bind
                                     ///< replays one plan, so every later sequence must match it, or disarm)
    uint64_t seqtab_gen_ = 0;        ///< publish generation: version++ in seqtab_publish() (design section 3)
    /// S4d: a plan wider than kSeqTabBaseCap, or one a sequence's bufs_ does not match, disarms the table for the
    /// process by name (kv.cpp): no base array is published and every consumer keeps today's host argument.
    bool seqtab_disarmed_ = false;
    bool recording_ = false;      ///< a layer's launches are being recorded: positions are read from at_
    bool recorded_ = false;       ///< took_record()
    /// A capture is open on st_ (graphs.cpp record() sets it around Begin/EndCapture, cleared only after
    /// EndCapture returns): the cross-thread visible twin of recording_, whose plain bool only the capturing
    /// thread reliably sees.  The swap follower records the slot-overwrite guard event on st_ only under
    /// capture_m_ while this flag reads false (experts.cpp record_swap_guard): the flag alone is a TOCTOU -
    /// a follower can load false, the engine thread then set it and begin the capture, and the follower's
    /// record lands mid-capture.  capture_m_ closes that window: record() holds it only across the
    /// set+BeginCapture instant and across each clear after EndCapture returns, never across capture work,
    /// and the follower holds it across its check+record, so check-and-record is atomic against begin.  It
    /// is a leaf lock: never held while taking swap_m_ or any other lock.  Under ThreadLocal capture a
    /// stream-status query from another thread can report None mid-capture, so the query is not proof.
    std::mutex capture_m_;
    std::atomic<bool> capture_open_{false};

    // geometry
    int n_embd_ = 0, n_layer_ = 0, n_vocab_ = 0;
    int n_ff_ = 0;            ///< a dense FFN's width, in the architectures that have one
    int n_expert_ = 0, n_used_ = 0, n_ff_exp_ = 0, n_ff_shexp_ = 0, n_moe_ = 0;
    int rows_ = 1;            ///< tokens the scratch is sized for
    int read_rows_ = 1;       ///< the most tokens read() takes
    // read()'s calls between two layers: r_ holds two calls' rows, and with more calls than that the others'
    // wait in host memory, copied out and in beside the card's work on the call between
    struct Call {
        int at, m, mark;      ///< its first token, how many, and the mark it ends at or -1
    };
    std::vector<Call> calls_;
    float* h_res_ = nullptr;  ///< h_res_rows_ tokens' rows, pinned: as many as the longest read so far that needed it
    int h_res_rows_ = 0;
    void* rs_ = nullptr;      ///< the stream of those copies
    void* ev_in_[2] = {};     ///< marks a call's rows in each half of r_
    void* ev_out_[2] = {};    ///< marks the card done with a call in each half
    float rms_eps_ = 0;
    const char* family_log_ = "";  ///< the resolved family's canonical arch name, for the stage log
    const char* arch_log_ = "";    ///< the GGUF arch string (the file's own general.architecture)
    int family_reserve_mib_ = 0;   ///< that family's least free VRAM beside the expert cache (kFamilies)
    int family_swap_prefill_mib_ = 0;  ///< that family's --phase-swap P when none is named
    int family_swap_decode_mib_ = 0;   ///< that family's --phase-swap D when none is named
    bool moe_pipeline_ = false;        ///< kFamilies: moe() posts the CPU experts, moe_add() joins them
    bool gelu_ = false;       ///< the routed experts' activation: GELU of the gate, else SiLU within the layer's limits
    int visit_ = 0;           ///< which of a call's visits the engine is on: the loops set it before each run
    float expert_situ_b_ = 0.f, expert_situ_lb_ = 0.f;   ///< SiTU's betas, on the gate and on the up values, when set
    std::vector<float> clamp_exp_, clamp_shexp_;   ///< a layer's SwiGLU limits: the routed experts', the shared one's
    /// a prompt batch's products go through guard_half_sums(): the model's activations can sum past a half's range
    /// in a block.  Off for the models whose sums stay in range: it cost a recorded model 4% of a 30K prompt's read on a 5090.
    bool half_sum_guard_ = false;

    std::vector<Layer> layers_;   ///< the model's, and after them the draft block
    Dev out_norm_, output_;
    bool draft_ = false;
    bool block_layer_ = false;    ///< what guesses ahead is a block after the model's layers (layers_' last)
    bool block_guess_ = false;    ///< the model guesses a window's tokens itself, in a block (block_mask())
    bool block_pass_ = false;     ///< the call under way is that block: its tokens see each other, no state changes
    Likeliest* h_block_ = nullptr;   ///< the block's guesses and their probabilities, pinned
    int block_n_ = 0;                ///< how many it holds
    Dev d_proj_, d_enorm_, d_hnorm_, d_head_;   ///< the draft block's input projection and norms, and its output norm
    const uint8_t* tok_embd_ = nullptr;   ///< the token table in the mapped file, tok_row_ bytes a token
    size_t tok_row_ = 0;
    uint32_t tok_type_ = 0;

    uint8_t* dense_ = nullptr;   ///< the dense weights' arena
    size_t dense_bytes_ = 0, dense_at_ = 0;
    uint8_t* exp_ = nullptr;     ///< the routed experts' arena
    size_t exp_at_ = 0;
    Mapped arena_;               ///< its VRAM, when the card maps VRAM a piece at a time
    bool vmm_ = false;           ///< it does; without that every cache is as large as it can get from the start
    bool pool_on_ = false;       ///< Options::vram_pool, with VMM
    bool pool_claimed_ = false;  ///< fill_expert_cache() has claimed the pool
    size_t pg_ = 0;              ///< the pool's handle size
    std::vector<unsigned long long> vpool_;   ///< the pool's handles that are not mapped
    int device_ = 0;
    size_t grain_ = 0;           ///< what the card maps VRAM in
    std::vector<Kv> kv_;         ///< the attention caches that grow with the sequence
    int64_t kv_rows_ = 0;        ///< the rows they have VRAM for
    int64_t kv_reach_ = 0;       ///< the furthest row cover() was asked for since the last trim_kv()
    bool cover_moved_ = false;   ///< the last cover() mapped or shrank something (draft()'s drain guard reads it on
                                 ///< the caller's thread; every cover() is on the sequence's own thread)
    // The sequences (bind()).  The bound one's are the members above and below (pos_, kv_, state_ ...); the
    // others wait in seqs_, with what alloc_caches() gave them and the launches recorded with their buffers.
    struct Buf {
        void* p = nullptr;
        size_t bytes = 0;   ///< a kv_alloc() buffer's for every `per` rows; a seq_alloc() one's, all of it
        int per = 0;        ///< 0: seq_alloc()'s
    };
    struct Seq {
        int64_t pos = 0, kv_rows = 0, kv_reach = 0, ahead_pos = -1;
        int32_t ahead_tok = 0;
        float* state = nullptr;
        std::vector<Kv> kv;
        std::vector<Buf> bufs;
        std::vector<Image> images;
        std::vector<std::vector<void*>> heads;   ///< Layer::heads, by layer
        std::map<std::vector<int>, void*> passes;
        void* tail = nullptr;
        // A sequence's own fp16 twin of its int8 caches (the --kv int8 option), and the halves of it that have
        // VRAM behind them.  The twin is a sequence's: a batch gives every row its own sequence, and the twin is
        // where that sequence's prompt batch reads, so the twin belongs with the sequence's other members.
        Mapped twin_k, twin_v;
        size_t twin_mapped = 0;
    };
    std::vector<Seq> seqs_;      ///< the bound one's place holds nothing while it is bound
    int bound_ = 0;
    std::vector<Buf> bufs_;      ///< the bound sequence's: what kv_alloc() and seq_alloc() gave it, in that order
    size_t again_ = SIZE_MAX;    ///< while alloc_caches() points at the bound sequence's buffers again: the next one
    // The bound sequence's fp16 twin of its int8 caches (the --kv int8 option): the addresses for the whole and
    // the VRAM behind them.  A sequence's own, since a batch gives every row its own sequence.
    Mapped twin_k_, twin_v_;
    size_t twin_mapped_ = 0;
    void park_bound();
    void take_bound(int s);
    void hold(int s);   ///< bind() on this card alone
    void seqtab_publish(int s);  ///< S4b: publish seq s's state/KV bases to the seq table (kv.cpp)
    size_t other_rows() const;
    size_t budget_ = 0;          ///< their VRAM and the expert cache's together, as the cache was filled
    int asked_reserve_mib_ = -1; ///< Options::vram_reserve_mib as load() got it
    int reserve_mib_ = 0;        ///< what the cache was sized to leave free
    bool ram_tight_ = false;     ///< the machine's RAM is within 5 GiB of the model's files (fill_expert_cache())
    int minds_ = 0;              ///< mind_vram()'s calls
    int squeeze_streak_ = 0;     ///< consecutive low-free sightings before the shrink runs (vram_hysteresis.hpp)
    size_t live_at_ = 0;         ///< written tokens since write_live_heat() last wrote the map's feed
    int full_cached_ = 0;        ///< the cache as load() filled it: its experts and their bytes
    size_t full_bytes_ = 0;
    /// The census: one row a memory class the engine holds, filled at load and once an answer.
    hyper::net_load::Table net_load_;
    /// HYPER_NETLOAD_DETAIL set at load: the answer-end report prints the detail block too.
    bool net_detail_ = false;
    // The plan fill_expert_cache() gets from net_load::plan_memory(): the RAM expert pool load() builds when the
    // operator named no --ram-experts-mib (-1: none, the mapping path), and the lookahead depth it turns on.
    int64_t policy_ram_pool_mib_ = -1;
    int policy_prefetch_depth_ = 0;
    float* scratch_ = nullptr;
    size_t scratch_at_ = 0;
    float* state_ = nullptr;     ///< every recurrent layer's state; with a draft block, hn_'s first row
    size_t state_n_ = 0, rec_n_ = 0;   ///< all of it, and the recurrent layers' part
    // The draft block reads the model's output for the token before each of its tokens.  Row 0 is the output of
    // the last token of the sequence, and the outputs of the tokens of the call under way follow it.
    float* hn_ = nullptr;
    Likeliest* h_guess_ = nullptr;   ///< a guess and its probability, pinned
    int32_t win_tok_[8] = {};           ///< the window's tokens, for keep()
    int64_t ahead_pos_ = -1;            ///< draft() has left the block's row of this position as its token leaves it,
    int32_t ahead_tok_ = 0;             ///< which is this one
    float* snap_ = nullptr;      ///< window(): the recurrent state after tokens of it (snap_tokens()), rec_n_ apart
    int snap_places_ = 0;        ///< how many states it holds
    float* snap_at_ = nullptr;   ///< where the call under way leaves the first of its states
    unsigned snap_bits_ = 0;     ///< the tokens of the call under way that leave their state, a bit a token
    bool windowed_ = false;      ///< the call under way is a window's
    // step() with guesses: a place for every sequence's state after its first row, and what keep_step() settles
    float* step_snap_ = nullptr;
    float* step_h_ = nullptr;           ///< draft_many() and keep_step(): the rows' model outputs, gathered
    Likeliest* h_guesses_ = nullptr;    ///< draft_many()'s guesses, pinned
    void draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out);
    std::vector<int> step_seqs_, step_rows_;   ///< the sequences of the step, and how many rows each had
    std::vector<int32_t> step_tok_;            ///< each sequence's token and guess, two places a sequence
    int win_ = 0;                ///< the tokens of the window that keep() has not settled yet
    // The adaptive draft gear (HYPER_QWEN4_ADAPT_WINDOW, on by default).  A gearbox on a 2-second decision
    // clock (spec::draft_gear_tick): 1 -> 2 when the window's kept share says guessing pays, every step above 2
    // only when that share is high and the measured decode rate did not fall, and one step down otherwise.  The
    // ceiling is 8 rows (the verify window); the gear and its clock start neutral at every request, at gear 1.
    bool adapt_window_ = qwen4_adapt_window_arm();   ///< the arm, read once
    int adapt_max_ = qwen4_draft_max_arm();           ///< HYPER_QWEN4_DRAFT_MAX: 1..8, default 3
    int adapt_w_ = 0;                 ///< the gear this pass may propose, 1..ceil; 0 until the first proposal
    double adapt_t0_ = 0.0;           ///< steady-clock seconds when the window opened; 0: no window yet
    int64_t adapt_win_prop_ = 0;      ///< rows the current 2-second window proposed
    int64_t adapt_win_acc_ = 0;       ///< and the rows it kept
    double adapt_prev_rate_ = 0.0;    ///< the last window's decode rate, for "did not fall"; 0: none yet
    int64_t adapt_prop_ = 0, adapt_acc_ = 0;   ///< this request's rows proposed and kept, for its own line
    int64_t adapt_passes_ = 0;        ///< this request's passes that proposed a guess
    // The cost-aware MTP verify window (HYPER_QWEN4_SPEC_COST, on by default; only 0/off/no disarm it; TODO.md N4).  Off, nothing below
    // is ever written and the gear above decides every pass exactly as it always has: the arm costs one bool.
    // Kept across requests on purpose: a width's round time and a probability's acceptance are the machine's and
    // the text's, not one answer's (kept the same way).
    bool spec_cost_ = qwen4_spec_cost_arm();   ///< the arm, read once
    spec::CostWindow cost_window_;             ///< per-width round cost by context bucket, and a(p)
    // A window with experts on the CPU goes through the layers whole, or in two halves one behind the other
    // (run()).  Which takes less time depends on the card, on the CPU and on how many of the experts the cache
    // has, so each way's time is kept for each window size (pick_way(), took_way()).
    struct Way {
        double ms = 0;           ///< what a window took this way, the later ones counting for more
        int n = 0;               ///< how many were timed
    };
    Way way_[2][9];              ///< [in halves][the window's tokens]
    int way_calls_[9] = {};      ///< windows of each size since the way behind had one
    int way_backoff_[9] = {};    ///< the way behind waits kWayAgain << this many windows of the size
    bool halves_ = false;        ///< the way of the window under way
    float *wlogits_ = nullptr, *h_wlogits_ = nullptr;   ///< a window's logits, token after token: VRAM and pinned
    int32_t *h_picks_ = nullptr, *d_picks_ = nullptr;   ///< the fused pick's ids: pinned host and VRAM
    float *h_pick_max_ = nullptr, *d_pick_max_ = nullptr;   ///< the fused pick's row maxima (nonfinite arm)
    float* h_uniforms_ = nullptr;   ///< pinned host uniforms the fused pick kernel reads, a row each
    bool fused_arm_ = false;        ///< window_fused() armed this window; consumed at window() entry
    float fused_temp_ = 1.f, fused_top_p_ = 1.f, fused_min_p_ = 0.f;
    int fused_top_k_ = 0;
    const float* fused_uniforms_ = nullptr;
    int cached_ = 0;
    int cache_experts_ = -1;   ///< experts that have a slot path; -1: no cache was filled (fill_expert_cache())

    // device scratch: a layer's input streams, one stream, the normed input, the attention's and the FFN's output
    float *r_ = nullptr, *cur_ = nullptr, *xn_ = nullptr, *ao_ = nullptr, *fo_ = nullptr;
    float* wf_ = nullptr;      ///< the largest BF16 matrix as floats: lin() multiplies a prompt batch by cuBLAS
    size_t bf16_max_ = 0;      ///< that matrix's values
    float* splitk_ = nullptr;  ///< HYPER_QWEN4_SPLITK's partials (8 a row); null when the arm is off
    size_t splitk_floats_ = 0; ///< its floats
    float *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *d_ = nullptr, *rl_ = nullptr,
          *logits_ = nullptr;
    void *xq_ = nullptr, *q8_ = nullptr;

    // pinned host buffers
    float *h_r_ = nullptr, *h_r2_ = nullptr, *h_rl_ = nullptr, *h_x_ = nullptr, *h_cpu_ = nullptr, *h_logits_ = nullptr;  ///< h_r2_: the grouped read's second pinned embed buffer, so a call's fill overlaps the call before's copy
    /// The card's copy of h_cpu_: moe_add() copies a call's CPU-experts sum up and adds it on the card.  Reading
    /// h_cpu_ itself from a kernel is a zero-copy read over PCIe, measured at 1.9 ms a layer (33 layers a token)
    /// on the reference rig; an async copy from pinned memory costs about 10 us.
    float* d_cpu_ = nullptr;

    // A prompt batch's MoE (moe_rows).  A row is a token and one of the experts it routes to.
    std::unique_ptr<Mmq> mmq_;   ///< null when the card has no MMQ tile for the experts' types
    float *gu_ = nullptr, *hx_ = nullptr, *dx_ = nullptr;   ///< the rows' gate|up, hidden and down values
    float* hf_ = nullptr;   ///< the power of two a row was divided by for its half sums (guard_half_sums())
    void *mq_ = nullptr, *mq2_ = nullptr;                   ///< the rows quantized for the two products
    /// HYPER_QWEN4_MOE_FUSED's prompt image: the pair's Q8_1 (36 bytes a 32-value block), a row an entry's place.
    void* mf_hq_ = nullptr;
    void* mqu_ = nullptr;   ///< the rows quantized for up's product, in a layer whose up is not gate's type
    void* mqx_ = nullptr;                                   ///< lin()'s tokens quantized for a product
    int32_t *tab_ = nullptr, *h_tab_ = nullptr;   ///< a layer's row tables, in VRAM and pinned
    int32_t* iota_ = nullptr;                     ///< 0, 1, 2, ...
    int32_t *d_ex_ = nullptr, *h_ex_ = nullptr;   ///< a prompt batch's rows' experts (ExpertScales), in VRAM and pinned
    int32_t* d_first_ = nullptr;                  ///< the card's row table: each expert's first row (moe_rows_table())
    int32_t* h_first_ = nullptr;                  ///< pinned: that table, so its copy does not stage through the driver
    int32_t* d_ids_ = nullptr;                    ///< a batch's experts and weights when it routes on the card
    float* d_wts_ = nullptr;
    int32_t* h_ids_ = nullptr;                    ///< pinned: the experts, back from the card
    void** d_slots_ = nullptr;                    ///< every layer's L.slot on the card, n_expert_ a layer (moe_card())
    std::vector<void*> h_slots_;                  ///< what d_slots_ holds
    /// HYPER_QWEN4_VERIFY_DEVICE_HITS=1 (off by default, runtime/engine/experts/device_hits.hpp): the 64-byte
    /// skip word a device-side resident hit plan raises a group.  Allocated at load only while the arm is on.
    /// C-2a's producer raises it; the C-2 consumer waits on it (wait_flag_ge_or, in moe_card_eager) and then
    /// launches native_mmvq_slots_planned for gate/up only (down stays on native_mmvq_ids); the host plan in
    /// moe() stays until C-2c; an unarmed build never allocates it.
    uint32_t* d_skip_ = nullptr;
    /// C-2a: the mapped plan ring the producer writes (device_hits::kPlanRingInts int32), one pinned mapped
    /// region a load, armed only.  h_plan_ring_ is the host view the parity check reads; d_plan_ring_ is the
    /// kernel's output.  The error word is the last int32 of the same region, mapped, so the host sees a
    /// refused plan without a D2H copy.  0 bytes and null when the arm is off.
    int32_t* h_plan_ring_ = nullptr;
    int32_t* d_plan_ring_ = nullptr;
    uint32_t* h_plan_err_ = nullptr;   ///< the mapped error word resident_plan() raises (1: no plan)
    uint32_t* d_plan_err_ = nullptr;   ///< its device view
    uint32_t plan_ring_ring_ = 0;      ///< the counter the producer passes; 0 is the zeroed ring, so it starts at 1
    int32_t* d_res_idx_ = nullptr;     ///< C-2a: the layer's residency word (-1 a miss), armed only
    uint8_t* stage_ = nullptr;                    ///< experts that are not cached, on their way through VRAM
    uint8_t* h_stage_[2] = {};                    ///< pinned; filled in turn
    void* ev_stage_[2] = {};                      ///< marks the upload out of each
    // HYPER_QWEN4_STAGE_RING=1: STAGE pinned slots and a copy stream of its own, so the prompt's expert
    // copies are waited for on the card (stage_ring.hpp).  Allocated on the first seam call, freed by
    // stage_ring_free(); the pinned and device buffers stay in host_allocs_/dev_allocs_ for the engine's end.
    StageRing stage_ring_;
    void* stage_ring_dev_ = nullptr;              ///< the ring's stream, events and device bases (stage.cpp)
    std::vector<uint8_t*> stage_ring_pins_;       ///< per slot: the pinned buffer the DMA reads
    size_t stage_ring_slot_bytes_ = 0;            ///< one slot's capacity, the stage buffer's own bytes
    void* up_ = nullptr;                          ///< the stream of the uploads that start before the routing
    void* ev_ahead_ = nullptr;                    ///< marks the last of them
    void* ev_free_ = nullptr;                     ///< marks a layer's last read of the staging buffer
    void* ev_swap_guard_ = nullptr;               ///< unconditional (start_swaps): follower records it on st_ and waits it on the copy stream before overwriting a slot (every ask site, arm-independent)
    void* ev_hr_ = nullptr;                       ///< marks the card's last read of h_r_ by draft_input()
    // HYPER_QWEN4_PROMPT_EVENT_SYNC=1 (runtime/prompt_event_sync.hpp): the prompt path's reuse guards that a
    // card-side wait can prove.  Created on first use and only while the arm is set (never a call), dropped by
    // engine.cpp's destroy list.
    void* ev_prompt_ = nullptr;                   ///< the staging or rows stream's last copy, waited on st_
    int staged_il_ = -1;                          ///< the layer whose experts the buffer holds for its next call, or -1
    std::vector<int32_t> staged_;                 ///< those experts, in the buffer's order: one round of the layer's
    /// A grouped read's staging slices for a looped model's repeated layers: slice 0 is the buffer itself, one more
    /// slice a stage_layer() key, with the application il and the expert list each holds.
    int stage_set_ = -1;                          ///< the slice the application under way uses (-1: none)
    uint8_t* stage_at_ = nullptr;                 ///< its base, else stage_ (stage_base())
    std::vector<uint8_t*> stage_more_;            ///< the extra slices, a read's, freed at its end
    std::vector<int> stage_set_il_;               ///< per slice: the il whose list it holds, -1 for none
    std::vector<std::vector<int32_t>> stage_set_ahead_;
    int stage_kept_ = 0, stage_recopy_ = 0;       ///< HYPER_STAGE_INFO: a read's retained and re-copied rounds
    int stage_copies_ = 0;                        ///< HYPER_STAGE_INFO: a read's rounds copied into a slice
    size_t stage_moved_ = 0;                      ///< HYPER_STAGE_INFO: bytes of expert weights the read copied
    std::vector<uint8_t> stage_seen_;             ///< HYPER_STAGE_INFO: per layer, staged at least once this read
    int stage_calls_ = 0, stage_groups_ = 0;      ///< HYPER_STAGE_INFO: the last read's calls and groups
    uint8_t* stage_base() const { return stage_at_ ? stage_at_ : stage_; }
    double ahead_ms_ = 0, route_ms_ = 0;          ///< what that layer's copy ahead took, and the card to its routing
    bool shared_ahead_ = false;                   ///< read() runs several calls: each copies ahead, whatever its size
    size_t stage_bytes_ = 0, chunk_bytes_ = 0;
    bool stage_ab_ = true;                        ///< HYPER_STAGE_AB: the staging path's control arm, read in load()
    Mapped stage_map_;                            ///< stage_'s VRAM when it can grow for a read (stage_read_mib)
    size_t stage_narrow_ = 0, stage_wide_ = 0;    ///< stage_bytes_ outside a read and inside one
    bool stage_lent_ = false;                     ///< the expert cache has lent the buffer VRAM (widen_stage())
    bool phase_shrunk_ = false;                   ///< a prompt read's shrink_cache() (--phase-swap) is out
    size_t stage_cut_ = 0;                        ///< what the cache gave up for it, which it takes back
    int stage_turn_ = 0;
    // The prompt read's lookahead.  `read_lookahead_` is true only when the read found a second free slice, so
    // the copy is pipelined; with one slice every hook below is inert and the read stages as it always did.
    bool read_lookahead_ = false;
    std::thread read_stage_th_;                   ///< the copy of the layer the read is about to run
    int read_stage_il_ = -1;                      ///< that layer, and the slice it is copied into
    int read_stage_slot_ = -1;
    std::vector<void*> ev_slot_;                  ///< per slice: its upload out of the pinned buffers is done
    std::vector<void*> ev_slot_free_;             ///< per slice: its last staged round has been read
    // stage() fills one pair of pinned buffers; the read's copy and a re-staged round may run at once, so the
    // fill is serialized here.  It is held only on this engine's thread(s), never across a join.
    std::mutex stage_io_m_;
    // HYPER_SPLIT_MOE=1: of the experts outside VRAM that a decode call routes to, this share is copied to VRAM
    // and computed there beside the CPU's.  Off: the call is what it was (moe()).
    bool split_moe_ = false;          // set in load() from the env, read once
    float split_share_ = 0.5f;        // of host[]'s experts, the card's; rounded down, at least 1 when n_host > 1
    uint8_t* split_stage_ = nullptr;  // VRAM: the lane's experts, gate | up | down, as a pool slot
    size_t split_bytes_ = 0;          // its size
    uint8_t* h_split_ = nullptr;      // pinned host: the same bytes on their way to it
    void* ev_split_ = nullptr;        // marks the lane's upload
    float* g_split_ = nullptr;        // the lane's gate|up values, kSplitRows * 2 * n_ff_exp_ floats, then the lane's
                                      // activated values, one n_ff_exp_ row each, kSplitRows * n_ff_exp_ more
    float* d_split_ = nullptr;        // the lane's down values, kSplitRows * n_embd_ floats
    void* q8_split_ = nullptr;        // the lane's quantized activation, kSplitRows * native_q8_1_bytes(n_ff_exp_)
    std::vector<int32_t> ids_, count_, first_, group_, round_, round_row_;
    std::vector<int> staged_tiles_;   ///< HYPER_STAGED_TILE_KINDS: the rows that end a size class of staged experts
    std::vector<float> route_tmp_;   ///< route()'s scratch, a share for each host thread
    std::vector<float> bias_rl_;     ///< one token's scores with Options::cache_bias added (moe())
    struct Run {
        int c, j, m, most;   ///< the rows' class, its first cached expert and how many, the most rows one has
    };
    std::vector<Run> runs_;        ///< a layer's launches over cached experts whose slots lie one behind the other
    std::vector<int32_t> chan_;    ///< a layer's cached experts in the order of their slots
    std::vector<uint8_t> sent_;
    // A call that copies only the experts it routes to leaves some of those outside VRAM to the CPU (moe_rows()).
    std::vector<uint8_t> on_cpu_;  ///< per expert of the layer: the CPU's
    std::vector<int32_t> spare_;   ///< the layer's routed experts outside VRAM, the fewest tokens' first
    std::vector<CpuExpert> host_;  ///< their uses, by token
    double share_[5] = {0.25, 0.25, 0.25, 0.25, 0.25};   ///< the CPU's share of spare_, by the call's tokens:
                                                         ///< under 64, from 64, 128, 256 and 512
    std::unique_ptr<Workers> stagers_;   ///< fill the staging buffers meanwhile

    // The cache follows what is written (follow()).  It is filled for the average answer; while one is written,
    // the experts it keeps routing to and the cache lacks are copied over the cached ones it uses least, by a
    // thread and a stream of their own.
    struct Swap;
    struct Pick {
        int il = -1, e = 0;
        float recent = 0;
        int64_t prior = 0;
        double rating = 0;   ///< expert_rating(), the admission order
        float dens = 0;      ///< the policy's value per byte of VRAM, 0 when no policy: its own victim order
    };
    // The experts on their way.  Uncapped bookkeeping (owner law 2026-12-11): one heap entry each,
    // appended by swap_acquire_locked() when no kFree entry exists and never removed or moved, so
    // pointers the follower and lanes hold survive growth; claim_swap() returns an entry to the
    // free list.  --expert-swaps sizes only the preallocation floor in start_swaps(), never this.
    std::vector<std::unique_ptr<Swap>> swap_;
    std::atomic<int> n_swap_ = 0;   ///< entries allocated (== swap_.size()); grows under swap_m_
    int n_trade_ = 0;
    size_t slot_max_ = 0;            ///< the largest expert of the cache
    size_t swap_pin_bytes_ = 0;      ///< bytes the follower pins allocated in start_swaps() actually hold; a
                                     ///< second load growing slot_max_ past this reallocs them after draining
    void* swap_st_ = nullptr;        ///< the stream of their uploads
    std::thread follower_;
    static constexpr int kFollowerLanes = 2;   ///< 0 = RAM lane, 1 = NVMe lane
    // The arm-off follower's pinned buffers (follow_loop()), sized by derivation, never a bare count:
    // one pin per host-read lane (RAM, NVMe) per in-flight copy the prefetch pool already allows
    // (kPrefetchMaxEntries), so the follower's host read never waits on a buffer still draining its
    // previous upload while a lane could be filling the next - in-flight depth is producers x pool
    // depth, the same bound the prefetch pins carry.  Bytes are kSwapPins * slot_max_, allocated once
    // in start_swaps() and freed by the destructor's host_allocs_ sweep.
    static constexpr int kSwapPins = kFollowerLanes * hyper::core::kPrefetchMaxEntries;
    uint8_t* swap_pin_[kSwapPins] = {};   ///< the follower's pinned buffers (follow_loop())
    void* swap_pin_ev_[kSwapPins] = {};   ///< each one's last upload
    // HYPER_QWEN4_ROUTER_CACHE=1 only (experts.cpp, read in start_swaps()): two host-read lanes feeding the
    // follower's uploads, so a RAM copy's read starts while an NVMe copy's read is still running instead of
    // behind it on the one follower thread.  Lane 0 = RAM copies (Swap::from >= 0), lane 1 = NVMe copies
    // (from < 0: mapping or read_file()); the class is the from/mapped choice the ask already made, never a
    // new ratio.  Allocated once in start_swaps() beside swap_pin_ (pinned, slot_max_ bytes, one buffer a
    // lane) and only when the arm is on; the threads are started there too and joined by the follower itself
    // as it exits, so no lane outlives the pool (the destructor joins follower_ first, engine.cpp).  Copies
    // the prefetch pool serves (ahead, HYPER_EXPERT_PREFETCH) never enter a lane: the follower reads those
    // itself exactly as today.
    bool lanes_on_ = false;                    ///< the router-cache arm, read once in start_swaps()
    std::thread lane_thr_[kFollowerLanes];
    uint8_t* lane_pin_[kFollowerLanes] = {};   ///< per lane: the pinned buffer its reads fill
    void* lane_ev_[kFollowerLanes] = {};       ///< per lane: its last upload has left the buffer
    Swap* lane_job_[kFollowerLanes] = {};      ///< under swap_m_: the copy this lane reads / has read; null = free
    int lane_state_[kFollowerLanes] = {};      ///< under swap_m_: 0 free, 1 dispatched (reading), 2 read done (awaiting its upload turn)
    bool lane_stop_ = false;                   ///< under swap_m_: set by the follower as it joins the lanes
    std::condition_variable lane_cv_[kFollowerLanes];   ///< one a lane: dispatch and buffer release wake only that lane
    // HYPER_QWEN4_CPU_PREWARM=1 only (experts.cpp, started in start_swaps() beside the lanes, joined in
    // the destructor before the follower stop): dedicated read-only touch thread(s) so a mapped NVMe
    // copy's page faults are paid in parallel with the follower's copy, not inside its memcpy.  The
    // queue is bounded by kCpuPrewarmQueueCap and refuses NEW jobs when full (oldest first: the oldest
    // ask is needed soonest); prewarm_state_ is 1 while a job is queued or running, beside coming_
    // (the in-flight copy flag the ask already holds).  All counter writes are under prewarm_m_.
    static constexpr int kCpuPrewarmQueueCap = 64;    ///< queued touches; full refuses the new job by name
    static constexpr int kCpuPrewarmMaxThreads = 4;   ///< env ceiling; the spare clamp in start_swaps() binds first
    bool prewarm_on_ = false;                         ///< the arm, read once in start_swaps()
    int prewarm_threads_ = 0;                         ///< effective threads started (default 1)
    std::vector<std::thread> prewarm_thr_;            ///< torn down in the destructor (engine.cpp), never detached
    std::mutex prewarm_m_;
    std::condition_variable prewarm_cv_;
    std::deque<int64_t> prewarm_q_;                   ///< (layer * n_expert + expert), FIFO ask order, under prewarm_m_
    std::vector<uint8_t> prewarm_state_;              ///< per (layer, expert): 1 = queued or running, under prewarm_m_
    bool prewarm_quit_ = false;                       ///< under prewarm_m_: set by the destructor before the join
    int64_t prewarm_enqueued_ = 0, prewarm_done_ = 0;
    int64_t prewarm_refused_full_ = 0, prewarm_dedup_skipped_ = 0;  ///< the two named enqueue refusals, counted
    // R04: HYPER_EXPERT_PREFETCH=1, inside v2 only.  A fixed pool of pinned buffers, one copy stream and one event
    // each, so several predicted experts are in flight at once and the main stream waits on one only where the
    // expert is read.  prefetch_book_ is the host-testable in-flight set and its release rules
    // (runtime/expert_prefetch.hpp).  Off by default: the rotating pins above (kSwapPins) are the path.
    bool prefetch_on_ = false;
    int prefetch_slots_ = 0;         ///< pool entries allocated in start_swaps()
    uint8_t* prefetch_pin_[hyper::core::kPrefetchMaxEntries] = {};
    void* prefetch_st_[hyper::core::kPrefetchMaxEntries] = {};   ///< each entry's own copy stream
    void* prefetch_ev_[hyper::core::kPrefetchMaxEntries] = {};   ///< its last copy has left the pinned buffer
    static constexpr int kPrefetchTimePairs = 2 * hyper::core::kPrefetchMaxEntries;
    void* prefetch_w0_[kPrefetchTimePairs] = {};   ///< trace only: recorded before a wait on the main stream
    void* prefetch_w1_[kPrefetchTimePairs] = {};   ///< trace only: recorded after it
    bool prefetch_w_used_[kPrefetchTimePairs] = {};
    int prefetch_w_next_ = 0;
    bool prefetch_trace_ = false;    ///< HYPER_EXPERT_TRACE=1: measure the wait; off adds no event
    hyper::core::PrefetchBook prefetch_book_;
    // HYPER_SCHEDULE=1: the net-load transfer scheduler (runtime/net_load/schedule).  It orders the copies a
    // window offers and drops a guess that cannot arrive before its layer; it holds no residency and no CUDA
    // state, so swap_ and prefetch_book_ stay the single truth for what is in flight.  Off by default: the
    // bool is false, every site below takes the old path, and no Transfer is ever built.
    bool schedule_on_ = false;
    hyper::net_load::Scheduler sched_{hyper::net_load::Scheduler::kDefaultBytesPerMs};
    double sched_layer_ms_ = hyper::net_load::Scheduler::kEstimatedLayerMs;  ///< HYPER_SCHEDULE_LAYER_MS overrides at load; the profile feed EMA-updates it when armed; ESTIMATE until measured (schedule.hpp)
    int sched_layer_ = 0;                ///< the MoE layer a preload is issued for; the deadline's origin
    std::chrono::steady_clock::time_point sched_t0_{};   ///< set when the arm is read; no clock read while it is off
    // Run totals folded out of each planning window (schedule::Stats is per window).  late is a count, not a
    // sum of milliseconds: schedule::Stats counts the copies that missed, and this patch reports what it has.
    long long sched_issued_ = 0, sched_dropped_ = 0, sched_late_ = 0;
    double sched_exposed_ms_ = 0.0, sched_idle_ms_ = 0.0;
    double sched_now_ms() const;   ///< the planner's clock: milliseconds since the arm was read
    int sched_add(int id, hyper::net_load::TransferClass cls, unsigned long long bytes, double deadline, double now);
    void sched_close();            ///< fold this window's Stats into the run totals
    void sched_plan_swaps();       ///< one window over the swaps follow() just asked for
    struct Refill {
        int il, e;
        uint8_t* slot;
    };
    std::vector<Refill> refill_;   ///< empty slots of the cache the follower is to fill (grow_cache(later))
    /// the dense tensors' bytes in the mapped files, which leave the working set once they are on the card (load())
    std::vector<std::pair<const uint8_t*, size_t>> uploaded_;
    /// with Options::ram_experts_mib: the CPU's experts read through the mapping, whose pages stay in the working set
    /// (ram_keep(), at the load and after a long prompt); the others come from pool_
    std::vector<uint8_t> kept_;
    size_t outside_bytes_ = 0;   ///< the routed experts the card does not have, after load()
    void rekeep();
    /// HYPER_WIN_CHECK: print a hash of the recurrent state (and the rows) after a call, so a window's kept
    /// rows and a single token's can be compared by position.  Off unless the variable is set; a diagnostic.
    void win_check(const char* where);
    struct FileView {
        const uint8_t* base;
        size_t bytes;
        std::string path;
    };
    std::vector<FileView> views_;   ///< the mapped files, for read_file()
    // With Options::ram_experts_mib, the experts outside kept_ that an answer gives the CPU: read from the files into
    // slots of this memory (gate | up | down, as a card's slot).  Through the mapping they stayed in the working set
    // until trim(), and a long answer brought nearly all back.  kept_ and the slots fill the budget from the load
    // on, so the working set stays where the load left it.
    std::unique_ptr<uint8_t[]> pool_;
    // The slots come in a size for each size of expert, side by side, each size with its share of the budget and a
    // clock of its own.  Every slot the size of the largest one, a 6 GiB budget held 3263 experts where
    // their own sizes held 4625: of the 41 layers one has experts of 1.88 MiB and 37 of 1.30.
    struct PoolSize {
        size_t bytes;   ///< a slot's, in whole cache lines
        size_t at;      ///< where the first one starts in pool_
        size_t first;   ///< its number
        size_t n;
        size_t hand;    ///< pool_victim()'s, within these
        size_t nprot;   ///< of these, held (pool_prot_)
        size_t prot_max;
    };
    std::vector<PoolSize> pool_sizes_;
    std::vector<uint8_t> pool_size_of_;   ///< per layer: its experts' place in pool_sizes_
    size_t pool_bytes_ = 0;               ///< of Options::ram_experts_mib, what the slots take; kept_ has the rest
    uint8_t* pool_at(size_t v) const;
    size_t pool_slot_of(int il, const uint8_t* p) const;
    std::vector<uint8_t> pool_pin_;     ///< per slot: an upload to the card copies it (follow_loop())
    const uint8_t* pool_has(int il, int e) const;
    std::vector<int32_t> pool_of_;      ///< per (layer, expert): its slot, or -1
    /// The ahead staging's fill runs on this thread, so the launch thread does not stand behind it: it goes on to the
    /// cached experts (most of a prompt's rows) and joins here only when the staged rounds are needed.
    std::thread stage_th_;
    std::vector<int32_t> stage_ids_;    ///< the experts that thread is staging
    std::vector<int64_t> pool_who_;     ///< per slot: layer * n_expert + expert, or -1
    std::vector<uint64_t> pool_tick_;   ///< per slot: the call that used it last
    std::vector<uint8_t> pool_ref_;     ///< per slot: used since pool_victim()'s hand came by
    // An expert read into a slot (missed, or read ahead) is on trial until a later call uses it, which holds it
    // (pool_prot_).  The clock takes the trial slots it comes to, and passes the held ones that were used since
    // it last came by; one that was not goes back on trial while more than prot_max of its size are held.  With every
    // slot alike, the reads ahead that went unused (a third of them) pushed out experts later tokens used.  One clock
    // whose reads ahead come in unmarked missed half as often with all the budget in slots, but the file cache kept a
    // second copy of what the slots held and pushed out what they did not: the laptop read 7.5 GiB from its disk in
    // an answer's 35 seconds, where kept_'s pages through the mapping are the file cache's own.
    std::vector<uint8_t> pool_prot_;
    size_t pool_victim(int il);
    // Per-layer admission bands (HYPER_QWEN4_LAYER_BANDS=1, arm off by default).  Each expert-carrying layer may
    // only place experts in its own band of the slot pool, and inside a step no slot's owner changes: an
    // admission that needs an eviction is deferred to the step boundary.  Arm off, band_map_ is empty and
    // band_gate_ unarmed, and every path below is the first-come pool unchanged.
    hyper::core::LayerBands band_map_;
    hyper::core::StepGate band_gate_{false};
    /// Partition each size class's slots over the layers that use it, by band_of() on that class's runtime count.
    void band_setup();
    /// The step boundary: hands back what the step before deferred, for run()/step() to execute with eviction
    /// allowed before this step's routing.  This is the only point an owner may change inside the arm.
    std::vector<hyper::core::Key> band_begin_step();
    /// Layer il's band size and its free slots, for StepGate::decide().
    void band_room(int il, int& band_slots, int& band_free) const;
    size_t pool_victim_band(int il, bool allow_evict);
    /// pool_fill()'s banded form: the profile's order (prior_) else the heat map's, placed inside the bands.
    void pool_fill_band();
    uint64_t pool_now_ = 0;
    struct PoolRead {
        size_t e;
        int32_t s;
        bool ok;
    };
    std::vector<PoolRead> pool_reads_;   ///< pool_take()'s experts to read into their slots now
    void pool_take(const Layer& L, int il, CpuExpert* host, int n);
    void pool_read(const Layer& L, PoolRead& r);
    void pool_fill();
    int first_moe_layer() const;
    // The prompt's own uses of each expert since trim() (moe_rows()), and its rows: after a long one, the answer's
    // first call has the slots take the experts it used most (pool_reseed()).
    std::vector<float> prompt_use_;
    int64_t prompt_rows_ = 0;
    void pool_reseed();
    // Read ahead: moe_router() also scores the next MoE layer's router on this layer's input (on the card, copied to
    // h_ahead_ before ev_, a part of a window apiece, as ev_row_; a head recorded as a graph copies it too), and
    // moe() hands that layer's likeliest experts that the CPU would read from the files to pool_threads_ before
    // this layer's are computed.
    // A slot being read is pool_state_ 1 (2: the read failed); its layer's call waits for it.
    int prefetch_k_ = 0;   ///< the next MoE layer's guessed top k
    float* ahead_dev_ = nullptr;
    float* h_ahead_ = nullptr;
    // HYPER_BRAIN: the conductor that turns the lookahead into the pool's preload/evict set.  ON by default (owner
    // order 2026-12-10: a main feature); only HYPER_BRAIN=0 disarms it.  This member still starts false and
    // load() sets it true only when the pool slots and lookahead buffers exist, so a model without them keeps
    // conductor_ null and no line in moe(), moe_router() or pool_ahead() changes.
    bool brain_on_ = false;
    std::unique_ptr<hyper::expert_brain::Conductor> conductor_;
    /// Per (layer, expert), 1 when the engine holds it (card slot, kept_ or a pool slot).  Rewritten from those
    /// arrays at each decision point; it is a view of the engine's truth, never a second copy of it.
    std::vector<unsigned char> brain_resident_;
    std::vector<int> brain_cand_;     ///< one view's candidate ids: 16 rows * n_used
    std::vector<float> brain_score_;  ///< the same candidates' weights
    int brain_every_ = 256;           ///< written tokens between adapt() passes (the tier machine's own window)
    // Brain actuation counters (2026-12-10 audit: every brain->netload signal was log-invisible).
    // Accumulated in brain_prefetch() from the conductor's last_* per tick, printed once a request
    // on the HYPER_POLICY_STATS line. Plain ints: incremented on the moe thread only.
    long long brain_ticks_ = 0, brain_preloads_ = 0, brain_evicts_ = 0;
    int brain_depth_ = 0;
    /// HYPER_QWEN4_EXPERT_COMPLEMENT=1: the pinned host complement of the VRAM expert cache (cache/host/
    /// expert_complement.hpp), built once by fill_expert_cache() once the resident slots are final.  Off, build()
    /// is never called, the arena is empty and complement_blob() is null: today's path, byte for byte.
    hyper::qwen4::host::ExpertComplement complement_;
    bool complement_built_ = false;
    /// The net-load lane the brain drives (runtime/net_load/executor.hpp, hit_rate.hpp).  The conductor's ordered
    /// actions are the planner's move list; the executor applies what this call's budget pays for through
    /// BrainCopyPort (pool_claim / brain_evict) and never blocks the step; the hit-rate counter is fed the result.
    /// Opened on the first brain tick.  With the brain arm off none of this is touched: the members are empty and
    /// brain_prefetch() returns on its first line.
    hyper::net_load::Executor netload_exec_;
    hyper::net_load::HitRate netload_kpi_;
    std::vector<hyper::net_load::LiveRecord> netload_rec_;
    std::vector<hyper::net_load::Move> netload_moves_;
    void brain_netload(int il, int n, const int* ids, int per_row, const hyper::expert_brain::Action* acts,
                       int na, double copy_ms);
    friend struct BrainCopyPort;
    std::unique_ptr<std::atomic<uint8_t>[]> pool_state_;
    struct PoolJob {   ///< a piece of an expert's read into its slot, or with s = kTouch / kDrop pages of the mapping
        uint8_t* dst;
        const uint8_t* src;
        size_t n;
        int32_t s;
    };
    static constexpr int32_t kTouch = -1, kDrop = -2;
    std::deque<PoolJob> pool_jobs_;
    /// kTouch / kDrop jobs, taken when pool_jobs_ is empty: in the first answer after the load the cache traded
    /// 2,700 experts, and their page work ahead of the reads held the reads a call waited for up
    std::deque<PoolJob> pool_pages_;
    std::unique_ptr<std::atomic<int>[]> pool_pending_;      ///< per slot: its pieces not read yet
    std::unique_ptr<std::atomic<uint8_t>[]> pool_failed_;   ///< per slot: a piece of it failed
    void pool_queue(const Layer& L, size_t e, int32_t s, bool first);
    std::mutex pool_m_;
    std::atomic<int> pool_n_{0};   ///< the jobs in pool_jobs_ and pool_pages_, which pool_loop() spins on
    std::condition_variable pool_cv_;
    bool pool_quit_ = false;
    std::vector<std::thread> pool_threads_;
    // HYPER_SCHEDULE=1: the two preload channels ask the scheduler before they claim anything. pool_ahead() is
    // one window of predicted experts for layer j (Warm: a miss if late); prefetch_ahead() is one window of
    // file-page warms (Guess: free to drop). Neither changes what is resident on its own.
    void pool_ahead(int j, int n, size_t part, int k);
    /// One (layer, expert) through pool_ahead()'s own claim path.  A card slot, a kept RAM expert or a slot already
    /// claimed is Skipped; a size whose slots are all held is NoSlot; otherwise the expert is queued into a slot.
    /// The conductor's Preload actions enter here, so there is one loader for the stock top-k and the brain.
    enum class Claim { Claimed, Skipped, NoSlot };
    Claim pool_claim(int j, size_t e);
    /// HYPER_QWEN4_ROUTER_CACHE=1: one demand ask for (il, e) at pick time (pool.cpp), through the same swap
    /// economy the miss-promote ask uses - a free n_swap_ entry, the least-rated unprotected resident this call
    /// did not route (an expired router lease first), the follower's copy.  `used` is that call's routed set for
    /// the layer, or null.  True only when a copy was actually asked; every refusal is counted, never silent.
    bool router_cache_ask(int il, int e, const uint8_t* used);
    /// One claim inside the layer's band; allow_evict is true only while the boundary drains its deferrals.
    Claim pool_claim_band(int j, size_t e, bool allow_evict);
    // HYPER_BRAIN (on by owner order, =0 disarms): one conductor decision point, from the lookahead moe_router()
    // left in h_ahead_ and this layer's routing already on the host in h_rl_.  With the arm off, its first line returns.
    void brain_prefetch(int il, int n, size_t part);
    /// layers_[].slot, kept_ and pool_of_ for one layer, as the brain's resident map: 1 = the engine holds it.
    /// Rewritten from the engine's own arrays at every tick; never stored back.
    void brain_fill_resident(int layer);
    /// One Evict action, on the one tier this engine can shrink a single expert: a pool slot is released and the
    /// mapping's pages of that expert are dropped, as trim() drops them.  A card slot has no standalone evict
    /// (it changes hands only through the follower's trade), so it is left alone, not poked into a hole.
    void brain_evict(int layer, int expert);
    // HYPER_PREFETCH=1, with no RAM pool: prefetch_ahead() hands the next MoE layer's likeliest experts to a
    // thread that reads their bytes through the file cache, so the CPU's read of them finds the pages warm. One
    // job at a time, and a newer one replaces the one not started. Nothing goes into RAM but that thread's one
    // read buffer, which it drops; nothing is locked, and no expert keeps a copy anywhere.
    static bool prefetch_wanted();
    void prefetch_ahead(int j, int n, size_t part, int k);
    void prefetch_loop();
    std::thread pre_thread_;
    std::mutex pre_m_;
    std::condition_variable pre_cv_;
    bool pre_quit_ = false;    ///< the thread stops
    bool pre_have_ = false;    ///< pre_job_ holds spans the thread has not started
    bool pre_ready_ = false;   ///< the thread started, so a job may be handed to it
    std::vector<std::pair<const uint8_t*, size_t>> pre_job_;   ///< the spans it reads next
    std::vector<size_t> pre_job_warm_;   ///< a job's experts, as (layer * n_expert + expert): what the thread hands back
    std::vector<size_t> pre_done_;       ///< the jobs the thread has started, for the engine thread to mark
    std::vector<uint8_t> pre_warmed_;   ///< per (layer, expert): read ahead since the load
    void pool_loop();
    void pool_run(const PoolJob& job);
    bool pool_help();
    std::mutex swap_m_;
    std::condition_variable swap_cv_;
    bool swap_quit_ = false;
    std::string swap_error_;         ///< why the thread stopped; follow() throws it
    std::vector<float> recent_;      ///< per (layer, expert): its uses by written tokens, halved every swap_half_
    /// --expert-policy adaptive: the adaptive residency policy.  It mirrors recent_ and adds the reuse rhythm, the
    /// tiers, the cost of a copy and the thrash damper.  Null with the fixed margin, which is the default.
    std::unique_ptr<hyper::core::ExpertPolicy> policy_;   ///< the adaptive policy's own table, same shape as recent_
    // A window's or a step's guesses must not teach the policy: a rejected row is not a written token.  moe() captures
    // the routed experts while the guesses run, spec_hold_ keeps the clock still, and keep()/keep_step() feed exactly
    // the kept rows once.  spec_ids_ is [layer][row][place], -1 where no layer wrote it.
    bool spec_hold_ = false;         ///< suppress the policy's observation and clock advance
    bool spec_capture_ = false;      ///< record the routed experts instead of observing them
    bool spec_valid_ = false;        ///< a capture is waiting for keep()/keep_step()
    int spec_rows_ = 0;              ///< rows in the capture
    std::vector<int32_t> spec_ids_;  ///< [layer][row][place] -> expert, sized on first use
    // HYPER_EXPERT_FLOOR (removed by owner doctrine 2026-12-11): a sequence's last routed experts were
    // protected across its turns.  No slot is protected between turns now - floor_init() forces
    // expert_floor_ off and floor_note()/floor_remark() are no-ops (experts.cpp), so the members remain
    // only as the inert surface their callers still name.  The sole guard left is in-flight: a copy
    // landing on the slot, or the current token's compute until its event completes (ev_swap_guard_).
    bool expert_floor_ = false;                  ///< HYPER_EXPERT_FLOOR; inert, always false (doctrine above)
    bool floor_ready_ = false;                   ///< the env above has been read once
    std::vector<std::vector<int>> floor_seen_;   ///< one a sequence: its recent routed experts, oldest first
    void floor_init();                           ///< read HYPER_EXPERT_FLOOR once and size floor_seen_
    void floor_note(int seq, int x);             ///< remember one expert a sequence routed this pass
    void floor_remark(int seq);                  ///< re-mark a sequence's remembered set at the start of its pass
    int floor_bound() const { return n_used_ * n_moe_; }   ///< experts kept a sequence: one pass's working set
    // HYPER_CARD_ROUTING=1: every 128 card-routed calls, the routing is copied back and folded into the policy once,
    // at the next run()/step(), after its stream sync.
    bool card_route_learn_ = false;  ///< the env is on
    int card_seen_ = 0;              ///< card-routed calls since the load
    int32_t* h_card_ids_ = nullptr;  ///< pinned: every layer's routed experts, back from the card
    int card_pending_ = 0;           ///< rows waiting to be folded at the next run()/step()
    bool card_learn_now_ = false;    ///< this card-routed call's routing is copied back
    std::vector<float> best_il_;     ///< per layer, the policy's top value this re-rank (follow()'s tier gradient)
    double copy_ms_per_byte_ = 0;    ///< one timed host-to-device expert copy, ms per byte; 0: not measured
    double cost_cpu_ms_seen_ = 0;    ///< stats_.cpu_ms as the last request's cost sample left it
    int64_t cost_cpu_n_seen_ = 0;    ///< stats_.cpu_experts as the last request's cost sample left it
    // HYPER_MOE_TIME=1: the diagnostic line's pointers into the cumulative counters, once a request.
    double moe_host_seen_ = 0, moe_launch_seen_ = 0, moe_cpu_seen_ = 0, moe_route_seen_ = 0;
    int64_t moe_launch_n_seen_ = 0, moe_gpu_seen_ = 0, moe_cpu_n_seen_ = 0;
    int64_t moe_fence_n_seen_ = 0, moe_card_n_seen_ = 0;   ///< router fences and card-routed layers, per request
    // HYPER_EXPERT_CACHE=v2: counters taken at the copy site, because the values swapped_experts and the
    // staged totals held were taken at arrival or not at all.  The cache follower thread adds here; the
    // request boundary reads the deltas and feeds ExpertPolicy.  Only ever touched when cache_gen_ >= 2.
    int cache_gen_ = 1;              ///< 1 = v1 (today), 2 = v2 counters; read once from Options at load
    std::atomic<std::int64_t> trace_swaps_in_{0};    ///< expert copies that replaced a resident, at the copy site
    std::atomic<std::uint64_t> trace_copy_bytes_{0};  ///< bytes those copies moved from host memory
    std::int64_t trace_swaps_seen_ = 0;               ///< the atomic above as the last request left it
    std::uint64_t trace_bytes_seen_ = 0;              ///< and the bytes
    // The v2 statistical predictors, each switchable for an A/B: HYPER_EXPERT_CACHE_LAYER, _CONTEXT and _PARTNER,
    // each 0 to turn that one off.  All three are read once at load and only ever used when cache_gen_ >= 2.
    bool pred_layer_ = false;        ///< the cross-layer transition table feeds the prediction channel
    bool pred_context_ = false;      ///< the token-window memory feeds it
    bool pred_partner_ = false;      ///< refresh_partners() adds the follower terms on top of co-activation
    std::vector<uint8_t> coming_;    ///< per (layer, expert): on its way into the cache
    // HYPER_QWEN4_ROUTER_CACHE=1 (exact 1, default off; pool.cpp's router_cache_ask): the router-cache lease
    // marks, per (layer, expert) like coming_.  A mark is set at the ask, holds after the copy lands (claim_swap
    // does not touch it), and expires at router_until_ (answer_written_ tokens); an expired lease is the first
    // victim for the next demand or brain ask.  Sized at load beside coming_, so the arm off never allocates
    // past it and no ask-time resize races a halves reader.  The counters are the sim controller's hooks
    // (pool.cpp names the split/TTL constants; the controller formula is PENDING sim numbers).
    std::vector<uint8_t> router_mark_;     ///< per (layer, expert): 1 = slot leased by the router cache
    std::vector<int64_t> router_until_;    ///< per (layer, expert): written token at which the lease expires
    int64_t router_live_ = 0;              ///< leases outstanding (asks minus router-side releases; stale marks
                                           ///< are swept at the next ask for their layer, so it can only overcount)
    int64_t router_asks_ = 0, router_hits_ = 0;
    int64_t router_ram_copies_ = 0, router_nvme_copies_ = 0;  ///< dual-source split at the ask (pool.cpp
                                       ///< router_cache_ask): ram = a ready pool slot copied from, nvme =
                                       ///< the mapping/read_file lane; granted asks only, see the lane comment there
    int64_t router_ram_bytes_ = 0, router_nvme_bytes_ = 0;    ///< the same split in bytes (one slot's own
                                       ///< L.slot_bytes a granted ask): serve prints MiB a lane per request
    int64_t router_refused_split_ = 0, router_refused_floor_ = 0, router_refused_busy_ = 0;
    std::vector<uint16_t> age_;      ///< per (layer, expert) in VRAM: written tokens since it took its slot
    // HYPER_QWEN4_HEAT_EVICT=1 session heat (BRAIN): per (layer, expert) plain use count for THIS process,
    // zeroed at load beside use_ (load/alloc.cpp), incremented only on the engine thread at the use_/recent_
    // sites in moe.cpp and rows.cpp (the same serialisation use_ already relies on; no atomics).  Never seeded
    // from the profile or the persisted heat map (heat_prior_): the live counter always starts at zero and the
    // file only ORDERS the initial fill, so each session learns from zero.  `last_fire_` is the same array's
    // stamp: per (layer, expert), the written-token clock at that expert's last routed pick, and the coldest
    // rule's tie-break when two residents share a count (tools never rank an expert; pool.cpp's scans read the
    // two together).  At unload the session counts FOLD INTO the persisted heat file (write_heat_map(), the one
    // writer); nothing folds back into heat_use_, so a load never seeds it.
    std::vector<uint32_t> heat_use_;
    std::vector<int64_t> last_fire_;   ///< per (layer, expert): written-token stamp of its last routed pick (0 = never)
    int64_t heat_clock_ = 0;           ///< written tokens this session counted at the two heat sites: the stamp's clock
    bool heat_evict_preempt_told_ = false;  ///< pool.cpp router flood: the warm-victim preempt is logged once
    int swap_half_ = 128;            ///< the decay half-life in written tokens (kSwapHalf): adapted per request
    int64_t fade_at_ = 0;            ///< written tokens since follow()'s last fade-driven re-rank
    int64_t partner_at_ = 0;         ///< written tokens since follow()'s last deep partner refresh
    int64_t answer_written_ = 0;     ///< written tokens since trim(): a long answer raises the half-life
    float hit_avg_ = -1.f;           ///< the expert cache hit rate over the last requests, an exponential average
    float hit_target_ = 0.f;         ///< --expert-hit-target (0..1): the hit rate adapt_half() steers the cache toward,
                                     ///< 0: off, the half-life follows only the session's reuse rhythm
    int64_t hit_seen_gpu_ = 0, hit_seen_cpu_ = 0;   ///< stats() as the last request's hit rate left them
    bool workload_changed_ = false;  ///< a completed read folded its counts since trim(): adapt faster
    // A completed read's routed experts (fold_read()): one count per (layer, expert), added to recent_ once at the
    // read's end, never inside its layer loop.  layers_.size() * n_expert_ uint32: a few tens of KiB.
    std::vector<uint32_t> read_use_;
    bool read_active_ = false;       ///< read()'s layer-major path is counting into read_use_
    // The rating's terms (expert_rating()).  hot is recent_, used is prior_ + use_; the totals normalize over all
    // MoE layers together.  partner_ is refreshed from hint_ at a re-rank and at an ordering, never per token.
    ExpertHint hint_;                ///< partner memory, fed by observe() from the routing the engine computes
    double hot_all_ = 0.0, used_all_ = 0.0;   ///< the sums over all MoE layers; used_raw() floors at cold_weight
    std::vector<uint8_t> cold_w_;             ///< per physical layer: its visit count (cold_weight), filled at load
    std::vector<double> used_thresh_;              ///< per layer: the top-10% used_ threshold, the admission guard
    std::vector<double> partner_;                  ///< per (layer, expert): B(l,e), from hint_.partners()
    // The profile (format 2): how it loaded, for the one load line, and the checksum an unchanged session skips.
    int profile_state_ = 0;          ///< the load line's case: 0 no file, 1 used, 2 another build, 3 unreadable
    int64_t profile_saved_ = 0;      ///< version 2's wall-clock stamp, unix seconds
    uint64_t profile_hash_ = 0;      ///< profile_sum() at load: save_profile() skips an unchanged one
    // The heat map (format "hyper-expert-heat"): the tiered brain's decayed heat, keyed by the same identity the
    // profile carries.  On by default; HYPER_HEATMAP=0 is the control arm and changes no byte or number.
    bool heat_on_ = false;               ///< read once at load: unset or 1 on, 0 off, any other value a path
    std::string heat_path_;              ///< --expert-profile + ".heat", or HYPER_HEATMAP's path
    std::string model_sample_;           ///< the 12 MiB sample hash, taken once at load: the identity of both files
    size_t heat_every_ = 0;              ///< HYPER_HEATMAP_EVERY: written tokens between two in-run writes, 0: unload only
    size_t heat_at_ = 0;                 ///< written tokens counted at the live tick since the in-run write
    unsigned long long heat_runs_ = 0;   ///< the runs the file counted, so this launch writes runs + 1
    std::vector<float> heat_prior_;      ///< per (layer, expert): the file's decayed heat, 0 where none; load-only
    std::vector<Pick> in_, out_;     ///< per trade number: the experts to bring in, and the ones to give up
    std::vector<size_t> trade_at_;   ///< per trade number: how many of its pairs follow() has taken

    int64_t pos_ = 0;
    const int32_t* tok_ = nullptr;       ///< the tokens of the call under way, a row each as h_rl_ has them (route())
    std::vector<Image> images_;          ///< the sequence's pictures, by row
    uint64_t images_set_ = 0;            ///< counts images(): what was derived from an earlier list is stale
    std::vector<int64_t> use_, prior_;   ///< routed count per (layer, expert): this run, and the profile's
    Stats stats_;
    bool stream_stage_ = false;         ///< opt-in streaming CPU stores into the existing expert upload buffers
};

}  // namespace hyper
