// src/hyper/arch/inkling2/runtime/dev_env.hpp - the startup storybook: who the machine is, which model, which config.
//
// One header, printed once after the model is loaded and before the first request, only when
// STRATA_DEV_LOG asks for it.  A user turns the log on, makes one run, and sends the file; these
// lines must say enough to reproduce or refuse that run without a second question.
//
// The formatter is pure: fill DevEnv (dev_env_gather() fills the live half) and dev_env_lines()
// prints it.  No clock, no CUDA, no model read happens in the formatter.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

/// What main.cpp already knows when the model is loaded.  The gather fills the rest (OS, CPU, card,
/// build, the set STRATA_* variables) and folds these in unchanged.
struct DevEnvInputs {
    std::string model_file;
    long long model_bytes = -1;
    std::string model_arch;
    std::string model_quant;      ///< empty: the file does not name one
    long long n_layer = -1;
    long long n_expert = -1;
    long long n_ctx_train = -1;
    long long shards = -1;

    int ctx = -1;
    std::string kv;
    int kv_rot = 0;
    std::string idx_kv;
    int mtp_depth = -1;
    int window = -1;
    int batch = -1;
    int tail_skip = -1;
    int engine_threads = -1;
    std::string expert_policy;
    long long expert_stage_mib = -1;
    long long expert_adapt_every = -1;
    double expert_hit_target = -1.0;
    long long expert_swaps = -1;
    long long conversation_cache_mib = -1;
    long long vram_reserve_mib = -1;

    long long expert_cache_experts = -1;
    double expert_cache_gib = -1.0;
    long long vram_free_mib = -1;  ///< after the load, as the engine settled it

    std::string sm;               ///< compiled_gpu_archs(); empty: the build did not record one
};

/// One DEV_ENV header, as facts.  A negative number or an empty string means "not read".
struct DevEnv {
    // OS.
    std::string os;
    std::string os_version;
    std::string os_build;
    std::string arch;
    // CPU.
    std::string cpu;
    long long cores = -1;
    long long threads = -1;
    long long ram_total_mib = -1;
    long long ram_avail_mib = -1;
    long long pagefile_mib = -1;
    // GPU and CUDA.
    std::string gpu;
    long long gpu_count = -1;
    std::string cc;
    long long vram_total_mib = -1;
    long long vram_free_mib = -1;   ///< after the model is loaded
    std::string driver;
    std::string cuda_runtime;
    std::string cublas;
    // Build.
    std::string build_date;
    std::string build_time;
    std::string compiler;
    std::string sm;
    // Model.
    std::string model_file;
    long long model_bytes = -1;
    std::string model_arch;
    std::string model_quant;
    long long n_layer = -1;
    long long n_expert = -1;
    long long n_ctx_train = -1;
    long long shards = -1;
    // Config.
    long long ctx = -1;
    std::string kv;
    long long kv_rot = -1;
    std::string idx_kv;
    long long mtp_depth = -1;
    long long window = -1;
    long long batch = -1;
    long long tail_skip = -1;
    long long engine_threads = -1;
    std::string expert_policy;
    long long expert_stage_mib = -1;
    long long expert_adapt_every = -1;
    double expert_hit_target = -1.0;
    long long expert_swaps = -1;
    long long conversation_cache_mib = -1;
    long long vram_reserve_mib = -1;
    // Runtime, after the load.
    long long expert_cache_experts = -1;
    double expert_cache_gib = -1.0;
    // Every STRATA_* variable that is set, sorted by name.
    std::vector<std::pair<std::string, std::string>> env;
    // DEV_NOTE lines, in the order the gather found them.
    std::vector<std::string> notes;
};

/// True only when the developer log is on (STRATA_DEV_LOG=1/on/true).  The header shares that gate.
bool dev_env_enabled();

/// The live half: OS, CPU, RAM, card, CUDA and cuBLAS versions, build stamps, and every STRATA_*
/// variable that is set.  The caller's inputs are copied in.  Safe on a machine without CUDA: the
/// card fields stay "unknown" and a note says so.
DevEnv dev_env_gather(const DevEnvInputs& in);

/// Every STRATA_* variable that is set, sorted by name, in one pass.  Pure with respect to the
/// arguments (it reads the process environment only), so a test can set one and see it.
std::vector<std::pair<std::string, std::string>> dev_env_strata_vars();

/// One "DEV_ENV key=value" line per fact, in a stable order, then the DEV_NOTE lines.  ASCII only,
/// no space inside a value (folded to '_'), never an empty key.
std::vector<std::string> dev_env_lines(const DevEnv& env);

/// The same lines joined with '\n', no trailing newline.  A printer adds one per line.
std::string dev_env_header(const DevEnv& env);

}  // namespace strata::poly
