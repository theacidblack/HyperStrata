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


/// Runs fn(0..n-1) on the workers and the calling thread, and returns when all of them are done.  A call from
/// inside fn does its work on the thread it is on.
///
/// post()/join() are the non-blocking form: post_chain() publishes the first stage of a batch and returns while
/// the workers take the rest, join() waits for the whole sequence.  The one batch at a time rule holds across the
/// two: a posted job is not joined, no run() and no other post() may start.  Both calls belong to the thread that
/// posted; join() is where the busy-wait is kept.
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
        std::atomic<int> next{0}, left{0};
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

/// How many posted-job objects cpu_experts_post() has allocated on this thread's behalf since the process started.
/// A joined job hands its buffers back, so this stays flat across a decode pass's layers; it grows only when a job
/// was posted before the one before it was joined.  Diagnostic only, for the pipeline test; the engine never reads it.
long long cpu_experts_post_allocations() noexcept;

}  // namespace hyper
