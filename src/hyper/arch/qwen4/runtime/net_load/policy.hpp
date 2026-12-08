// runtime/net_load/policy.hpp - the AUTO memory policy.
//
// The engine decides every memory share from the hardware it measures, with no
// operator flag.  This header is that decision as pure arithmetic: what the card
// and the host report, what the model needs, and the sizes the engine should use.
// One rule: the system decides from the hardware how to distribute.
//
// No CUDA, no Engine, no file I/O, no globals, no allocation.  The inputs are the
// bytes the caller measured; the output is a Plan the caller applies.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_POLICY_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_POLICY_HPP_

namespace hyper::net_load {

/// What the hardware reports at the moment of the decision.  A zero means the
/// caller could not measure it; the policy treats zero as unknown, never as free.
struct Hardware {
    unsigned long long vram_total = 0;   // bytes, 0 = unknown
    unsigned long long vram_free  = 0;   // bytes at the moment of the decision
    unsigned long long ram_total  = 0;
    unsigned long long ram_avail  = 0;
};

/// What the model needs, in bytes, as the loader measured it.
struct ModelNeeds {
    unsigned long long dense_bytes = 0;      // trunk + head + shared expert, the floor
    unsigned long long expert_bytes = 0;     // every routed expert
    unsigned long long kv_bytes = 0;         // the whole context's KV at the chosen format
    unsigned long long ple_cache_bytes = 0;  // the PLE row cache (not the mapping)
};

/// The shares the engine should use.  Every field is a byte count or a count of
/// layers/rows; the caller applies them and refuses by name when reason says the
/// model does not fit.
struct Plan {
    int vram_reserve_mib = 0;    // left free for CUDA, the display, scratch growth
    unsigned long long vram_experts = 0;     // VRAM the expert cache may take
    unsigned long long ram_experts = 0;      // RAM pool for experts outside VRAM (0 = mapping path)
    unsigned long long kv_host = 0;          // host KV arena bytes (0 = KV stays in VRAM)
    int expert_prefetch_depth = 0;           // 0 = off, 1-4 layers ahead
    int prompt_batch = 1024, decode_batch = 128;
    bool heat_map = true;                    // on by default
    const char* reason = "";                 // one short line naming the binding constraint
};

/// The one entry point.  Decides every share from the hardware and the model.
Plan plan_memory(const Hardware& hw, const ModelNeeds& needs);

/// Free VRAM to leave for CUDA, the display and scratch growth.  Scales with the
/// card and clamps to [128, 1024] MiB, so a 6 GB card keeps a little and a 24 GB
/// card keeps a full GiB.
int reserve_mib(unsigned long long vram_total);

/// How many layers ahead to prefetch.  layer_us_est is the measured layer cost in
/// microseconds (200 us on the reference rig); each 100 us buys one layer of
/// lookahead, clamped to [2, 4], and 0 when there is nothing to prefetch.
int expert_prefetch_depth(unsigned long long expert_bytes, unsigned long long layer_us_est);

/// v bounded to [lo, hi].  A lo above hi returns lo rather than an inverted range,
/// so a caller can never read a value outside the pair it passed.
unsigned long long clamp_u64(unsigned long long v, unsigned long long lo, unsigned long long hi);

constexpr unsigned long long kMib = 1024ull * 1024ull;

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_POLICY_HPP_
