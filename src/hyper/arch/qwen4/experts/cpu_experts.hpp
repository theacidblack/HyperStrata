// src/hyper/arch/qwen4/experts/cpu_experts.hpp - routed experts computed on the CPU from their GGUF bytes.
//
// The dot products and the activation quantizers are ggml-cpu's (ggml_get_type_traits_cpu), so an expert here
// computes what llama.cpp's CPU backend computes for the same tensor.  The workers are this file's own: the pool
// in hyper/kernels/cpu/pool.hpp is built around the other model's expert blob.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace hyper {

/// HYPER_QWEN4_CPU_PIPE: a posted CPU experts job writes into one of two pinned host sums, the slot alternating
/// a posted job.  moe_add() enqueues its cudaMemcpyAsync from the layer before's slot while the next layer's
/// workers are already filling the other one, so the copy never reads bytes a worker is writing.  On is the
/// compiled default; =0/off/no keeps the single h_cpu_ buffer and the same sums, byte for byte.
namespace cpu_pipe {

inline bool parse_armed(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return true;
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

/// Read once for the process: the layer loop reads this bool, never the environment.
inline bool enabled() noexcept {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_CPU_PIPE"));
    return on;
}

/// The slot the job after `previous` writes.  Two slots, alternating: the buffer just copied is not this one.
inline int next_slot(int previous) noexcept { return previous == 0 ? 1 : 0; }

/// The host sum a slot stands for.  Slot 0 is the engine's own h_cpu_; slot 1 is the pipe's second buffer,
/// made on first use.  Distinct buffers or nothing is gained, so a missing one keeps slot 0.
inline float* pick(int slot, float* first, float* second) noexcept { return slot != 0 && second ? second : first; }

}  // namespace cpu_pipe

/// The owner pins the engine himself, so every core the mask holds is the pool's budget: the pool runs one
/// worker a core in the mask and the engine reserves none of them for the CUDA driver's threads or the serve
/// host thread.  A six-core pin runs six workers; a one-core pin runs one.  The caller's own count is the only
/// other limit, and a mask that cannot be read leaves the count as asked.
namespace cpu_pool {

/// The pool a mask of `mask_cores` physical cores may fill, from the caller's `wanted` count.  Nothing is
/// given back: the mask is the ceiling, not a budget to spend on someone else.
inline int workers_for(int mask_cores, int wanted) noexcept {
    if (wanted <= 0) return 1;
    if (mask_cores > 0 && wanted > mask_cores) return mask_cores;
    return wanted;
}

}  // namespace cpu_pool

/// The gate/up tile counters a call owns, one a run, and the barrier it takes when it cannot own them.
///
/// A run's last gate/up tile quantizes that run's hq itself, so no barrier follows hq.  The counters must belong to
/// the call.  A thread_local counter is one per thread: the posting thread sized it and each worker indexed its own
/// empty vector, so the first fetch_add landed on null - the 0xC0000005 of 2026-12-09.  The tile count of a stage is
/// one at least, so a stage of no rows is one empty tile and never a `t / 0`.
namespace cpu_run_tile {

/// Ints a counter's store spans: one 64-byte cache line a counter.  Tiles of different runs finish together,
/// and their fetch_adds on adjacent ints ping-ponged one line between cores; a line a counter lets the runs
/// finish in parallel.  The counter itself is the first int of its line, and only ever that int is touched.
inline constexpr int kCounterStrideInts = 64 / (int) sizeof(int);

/// The ints a call with `n_run` runs owns.  An empty use list has no run and no counter.
inline std::size_t store_size(int n_run) noexcept {
    return n_run > 0 ? (std::size_t) n_run * (std::size_t) kCounterStrideInts : 0;
}

inline std::vector<int> make(int n_run) { return std::vector<int>(store_size(n_run), 0); }

/// The tiles a run's gate/up stage has.  Never zero: the shape is a count, and a count of zero is a division by it.
inline int tasks(int n_ff, int rows_per_task) noexcept {
    if (rows_per_task <= 0) return 1;
    return n_ff > 0 ? (n_ff + rows_per_task - 1) / rows_per_task : 1;
}

/// True when there is one counter a run, so a tile can be the run's last.  Any other shape takes the barrier after
/// the region: a counter that cannot be indexed is a crash, never a stage.
inline bool counted(std::size_t counters, int n_run) noexcept {
    return n_run > 0 && counters == store_size(n_run);
}

/// One tile of `run` finished; true for the tile that finished last, the one that may quantize the run's hq.  The
/// index is this call's, checked anyway so a mismatched shape is a plain false and not a fault.
inline bool finishes_last(int* counters, std::size_t counters_ints, int run, int gu_tasks) noexcept {
    if (counters == nullptr || run < 0 || gu_tasks <= 0) return false;
    const std::size_t at = (std::size_t) run * (std::size_t) kCounterStrideInts;
    if (at + (std::size_t) kCounterStrideInts > counters_ints) return false;
    return std::atomic_ref<int>(counters[at]).fetch_add(1, std::memory_order_acq_rel) + 1 == gu_tasks;
}

inline bool finishes_last(std::vector<int>& counters, int run, int gu_tasks) noexcept {
    return finishes_last(counters.data(), counters.size(), run, gu_tasks);
}

}  // namespace cpu_run_tile

/// HYPER_QWEN4_CPU_SPIN: on is the compiled default.  An idle worker spins on pause instructions for
/// kSpinsBeforeSleep, then yields its core, and only then blocks on the batch counter; the caller's pinned
/// thread adds its own arm, and the calling thread is pinned to a core of the mask.  =0/off/no restores the
/// spin and the placement of 2026-12-09 byte for byte.
namespace cpu_spin {

/// The compiled default, in one place: the pool reads it and --defaults prints it.
inline constexpr bool kEnvCpuSpinDefault = true;


inline bool parse_armed(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return true;   // unset or empty keeps the compiled default, on
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

/// The compiled default is the caller's, so the one constant above (kEnvCpuSpinDefault) decides it.
inline bool armed_with(const char* value, bool compiled_default) noexcept {
    if (value == nullptr || value[0] == '\0') return compiled_default;
    return parse_armed(value);
}

/// Read once for the process: the pool reads this bool, never the environment.
inline bool enabled(bool compiled_default) noexcept {
    static const bool on = armed_with(std::getenv("HYPER_QWEN4_CPU_SPIN"), compiled_default);
    return on;
}

/// What an idle worker does on its `idle`-th turn with nothing to do: relax its core, then yield it, then block.
enum class Idle { relax, yield, block };

inline Idle idle_step(int idle, int spins, int yields) noexcept {
    if (idle <= spins) return Idle::relax;
    if (idle <= spins + yields) return Idle::yield;
    return Idle::block;
}

}  // namespace cpu_spin


/// Runs fn(0..n-1) on the workers and the calling thread, and returns when all of them are done.  A call from
/// inside fn does its work on the thread it is on.
///
/// post()/join() are the non-blocking form: post_chain() publishes the first stage of a batch and returns while
/// the workers take the rest, join() waits for the whole sequence.  The one batch at a time rule holds across the
/// two: a posted job is not joined, no run() and no other post() may start.  Both calls belong to the thread that
/// posted; join() is where the caller waits, a short spin then a block (HYPER_QWEN4_CPU_SPIN off keeps the spin).
class Workers {
public:
    using Job = uint64_t;
    using Step = std::pair<int, std::function<void(int)>>;

    explicit Workers(int threads);
    ~Workers();
    Workers(const Workers&) = delete;
    Workers& operator=(const Workers&) = delete;

    void run(int n, const std::function<void(int)>& fn);
    /// One stage, non-blocking.  Same as post_chain({Step{n, fn}}).
    Job post(int n, std::function<void(int)> fn) { return post_chain({Step{n, std::move(fn)}}); }
    /// The stages one after another, each published only when the one before it has run every task, on this
    /// thread or on a worker.  0: no stage had a task.
    Job post_chain(std::vector<Step> steps);
    /// Waits for every stage of `job`.  0 is a no-op.
    void join(Job job);
    int threads() const { return (int) th_.size() + 1; }

private:
    struct Work;
    struct Batch {
        const std::function<void(int)>* fn;
        int n;
        std::atomic<int> next{0};
        alignas(64) std::atomic<int> left{0};  ///< own cache line: every task fetch_subs it while the fetch_adds on next run beside it
        Work* owner = nullptr;   ///< null: run()'s stack batch, nothing to advance
        size_t stage = 0;
    };
    struct Work {
        std::vector<std::function<void(int)>> fns;
        std::vector<std::unique_ptr<Batch>> stages;
        std::atomic<bool> done{false};
    };
    void loop();
    bool drain(Batch& b);
    /// The thread whose fetch_sub reached zero publishes the next stage itself, and drains it.
    void advance(Work& w, size_t stage);

    std::vector<std::thread> th_;
    bool spin_ = true;                           ///< HYPER_QWEN4_CPU_SPIN: the idle rule and the placement
    // every idle worker reads cur_ in a loop; users_ is written, so it has a cache line of its own
    alignas(64) std::atomic<Batch*> cur_{nullptr};
    alignas(64) std::atomic<int> users_{0};      ///< workers that may hold a Batch pointer
    std::atomic<int> sleepers_{0};
    std::mutex one_;                             ///< one batch at a time: on several cards, each card's thread posts
    std::atomic<uint32_t> posted_{0};            ///< counts the batches: what a sleeping worker waits on
    std::atomic<bool> quit_{false};
    std::unique_ptr<Work> job_;                  ///< the posted job between post_chain() and join()
    Job job_id_ = 0;
    Job next_job_ = 1;
};

/// One routed expert of a token: its three matrices in the GGUF, its router weight, and which of the call's tokens
/// it is for.
struct CpuExpert {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    float weight;
    int row = 0;
    float gate_scale = 1.f, up_scale = 1.f;   ///< NVFP4's global scales (ExpertScales), on the products
};

/// Checks that ggml-cpu has a dot product for both types.  Call once per layer format at load.
bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err);

/// True when the gate/up dot of a layer runs on hyper_kernels_cpu's iq256_rows (IQ4_XS, type 23, on AVX2
/// or newer) instead of ggml-cpu's vec_dot.  ggml's variant is chosen at compile time by
/// ggml_get_type_traits_cpu; iq256_rows is picked at run time from a CPUID probe, so one binary serves every
/// CPU it may meet.  False keeps ggml's vec_dot: a CPU without AVX2 (iq256_rows is an AVX2 translation unit)
/// or HYPER_NO_IQ256 set - no machine loses correctness.
bool cpu_expert_iq4xs_dot(int gu_type, int u_type, int n_embd) noexcept;

/// HYPER_QWEN4_CPU_DOWN: the down projection on the same iq256_rows, with the down row's geometry (n_ff the
/// reduction width, one Q8_K activation a use).  Off by default: IQ4_XS's float addition order differs from
/// ggml-cpu's vec_dot in the last bits (it is not one of iq256_gu_rows_exact_one's formats), so the compiled
/// default keeps today's bytes; a word other than the off words arms it.  False keeps ggml's vec_dot: a CPU
/// without AVX2, HYPER_NO_IQ256 set, a type that is not IQ4_XS, or a reduction that is not whole 256 blocks.
/// This one constant is the compiled default; runtime/cli/defaults.hpp prints it.
namespace cpu_down {

/// Off: the arm keeps ggml-cpu's vec_dot, byte for byte, until a shell asks for it.
inline constexpr bool kEnvCpuDownDefault = false;

inline bool parse_armed(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') return false;
    return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

/// Read once for the process: the down stage reads this bool, never the environment.
inline bool enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_CPU_DOWN");
        if (v == nullptr || v[0] == '\0') return kEnvCpuDownDefault;
        return parse_armed(v);
    }();
    return on;
}

}  // namespace cpu_down

bool cpu_expert_iq4xs_down(int d_type, int n_ff) noexcept;

// The C-linkage door to hyper_kernels_cpu.  An engine header included inside hyper_<arch> would otherwise
// declare an engine-local copy of the kernel (the wrapper's namespace alias), and the link would look for a
// symbol the shared library does not have.  A C-linkage name is the same symbol in every namespace.
extern "C" bool hyper_cpu_avx2_ok(void) noexcept;
extern "C" void hyper_iq256_rows_c(int ggml_type, const uint8_t* w, size_t row_bytes, int n,
                                   const void* const* act, int nt, float* const* out, int r0, int r1) noexcept;


/// For each of `rows` tokens, with n_embd values of x and of out each:
/// out = sum over the token's experts of weight * down(silu(min(gate x, limit)) * clamp(up x, -limit, limit)),
/// or with `gelu` of weight * down(gelu(gate x) * up x), in the tanh form of GELU the GPU experts compute.
/// With `situ_beta` above zero, SiTU in place of both and no clamp: the gate's and the up values' are each taken
/// within their beta, the gate's then through a sigmoid, and multiplied.
/// The n experts come token after token, a token's together.  An expert that several of the tokens use is read
/// once for all of them: reading it is most of the work.  A token's result is the one it has in a call of its own.
/// `meanwhile`, when given, is run once by one of the threads, beside the first products.  It must not throw.
/// u_type is up's type: gate's in every file but the few that quantize the two apart.
/// `late`, when given, marks the experts whose weights are still being read: their products come after the others',
/// and `wait(gate)` is called with the expert's gate pointer before that expert's are read.  The sums are as
/// without them.
void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile = nullptr, const uint8_t* late = nullptr,
                 const std::function<void(const uint8_t*)>* wait = nullptr, float situ_beta = 0.f,
                 float situ_lb = 0.f);

/// The same work, posted: it copies what it needs of `experts`, `late` and `wait` into a job that outlives this
/// call, posts its stages on `workers`, and returns.  `x` and `out` are read and written where they are, so they
/// must stay valid until cpu_experts_join().  `meanwhile` is not taken: the pipeline's caller runs its launches
/// before it posts, so that everything on the stream is enqueued in order.
Workers::Job cpu_experts_post(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type,
                              int d_type, int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                              const uint8_t* late, std::function<void(const uint8_t*)> wait, float situ_beta,
                              float situ_lb);

/// Waits for every stage cpu_experts_post() posted, then frees its job.  A no-op for 0.
void cpu_experts_join(Workers& workers, Workers::Job job);

/// HYPER_QWEN4_CPU_BENCH=<threads>: runs the CPU expert path alone over one synthetic Qwen4 expert layer at
/// that pool size (2048 wide, 512 intermediate, eight uses a call) and prints its GFLOP/s, then returns.  One
/// binary, one shape, so 2/4/6/8/12 threads are compared on the same code.  The command line arms it before
/// the engine opens and never while serving: a bench is not a second pool beside a live one.
void cpu_expert_bench(const char* threads);

/// How many posted-job objects cpu_experts_post() has allocated on this thread's behalf since the process started.
/// A joined job hands its buffers back, so this stays flat across a decode pass's layers; it grows only when a job
/// was posted before the one before it was joined.  Diagnostic only, for the pipeline test; the engine never reads it.
long long cpu_experts_post_allocations() noexcept;

}  // namespace hyper
