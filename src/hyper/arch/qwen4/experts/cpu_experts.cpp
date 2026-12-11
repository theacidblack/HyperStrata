// src/hyper/arch/qwen4/experts/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"
#include "cpu_iq8.hpp"
#include "cpu_q5k.hpp"
#include "cpu_quant.hpp"
#include "cpu_silu.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <platform/cpu_relax.hpp>
#include <mutex>
#include <numeric>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

// after windows.h: its near/far macros must not reach the headers above
#include "runtime/cpu_pin_list.hpp"
#include "platform/thread_affinity.hpp"

namespace hyper {
namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsPerDownTask = 16;
constexpr int kSpinsBeforeSleep = 20000;   // about a millisecond of pause instructions
constexpr int kYieldsBeforeSleep = 64;     // then a yield a turn: the core goes to whoever is waiting on it

#ifdef HYPER_FAT_BUILD
// Fat build: ggml-cpu is a run-time loaded module (ggml-cpu-<isa>), and ggml's registry hands out
// that module's ggml_get_type_traits_cpu by name (the accessor is in the backend-DL whitelist
// through the configure-time patch in CMakeLists.txt).  The table is therefore the variant ggml
// picked for this CPU - the same bytes a native build links.  A module without the proc leaves the
// pointer null, and cpu_expert_types_ok's named refusal stands instead of a wrong answer.
extern "C" { typedef const ggml_type_traits_cpu* (*traits_fn)(ggml_type); }
traits_fn g_traits = nullptr;

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_backend_load_all();
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
        if (reg != nullptr)
            g_traits = (traits_fn) ggml_backend_reg_get_proc_address(reg, "ggml_get_type_traits_cpu");
    });
}

const ggml_type_traits_cpu* traits(int type) {
    init_once();
    return g_traits ? g_traits((ggml_type) type) : nullptr;
}
#else
const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}
#endif

thread_local bool in_task = false;   // this thread is running a task of a batch

// Pinning: the pool is sized and placed by physical cores, because two hyperthreads of one core are one execution
// unit.  These are the processors to place the spawned workers on, one a core in ascending order; a pool below the
// core count uses fewer cores, and no two workers are ever put on one core while a free one exists.
std::vector<int> core_first_processors() {
    const std::vector<int> available = hostcli::process_logical();
    std::vector<int> core_of;
    if (!hostcli::topology_core_of(available, core_of)) {   // assumed: one core a processor
        core_of.resize(available.size());
        for (size_t i = 0; i < available.size(); ++i) core_of[i] = (int) i;
    }
    std::vector<std::vector<int>> groups;
    if (!hostcli::core_groups_of(available, core_of, groups)) return {};
    std::vector<int> out;
    out.reserve(groups.size());
    for (const auto& g : groups)
        if (!g.empty()) out.push_back(g.front());
    return out;
}

// Keeps this thread on one logical processor, its core's first.  False when the system refuses: the worker then
// runs unpinned, which is slower but never a failed load.  The platform call lives in platform/thread_affinity.hpp.
bool pin_this_thread(int lp) { return hyper::platform::pin_current_thread(lp); }

}  // namespace

Workers::Workers(int threads) {
    // The owner pins the engine himself, so the pool is every physical core the mask holds: the caller's own
    // thread count caps it, the mask is the only ceiling, and the engine gives no core back to the CUDA driver's
    // threads or the serve host thread.  A six-core pin runs six workers; a one-core pin runs one.  The calling
    // thread is one of them, so it keeps the first core and the spawned threads take the rest.  An unreadable
    // mask leaves the asked count alone, and a worker with no core left to keep runs unpinned rather than stack
    // on a core another one already owns.
    spin_ = cpu_spin::enabled(cpu_spin::kEnvCpuSpinDefault);
    const std::vector<int> cores = core_first_processors();
    const int n = cpu_pool::workers_for((int) cores.size(), threads);
    // The caller drains tasks of its own, so it is pinned to its core too, on a narrow mask as on a wide one.
    if (!cores.empty() && !pin_this_thread(cores.front())) {
        static std::once_flag said_here;
        std::call_once(said_here, [] {
            std::fprintf(stderr, "hyper: CPU experts: the calling thread could not be pinned to its core, "
                                 "it runs unpinned\n");
        });
    }
    for (int i = 1; i < n; ++i) {
        const int lp = i < (int) cores.size() ? cores[(size_t) i] : -1;
        th_.emplace_back([this, lp] {
            if (lp >= 0 && !pin_this_thread(lp)) {
                static std::once_flag said;
                std::call_once(said, [] {
                    std::fprintf(stderr,
                                 "hyper: CPU experts: a worker could not be pinned to its core, it runs unpinned\n");
                });
            }
            loop();
        });
    }
}

Workers::~Workers() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    for (auto& t : th_) t.join();
}

// A worker with nothing to do only reads posted_: a write by each of them, every turn of the loop, kept run() from
// ever seeing users_ at zero for long.  When a batch has been posted since the worker last looked, it counts itself
// in users_ and reads cur_ again before it uses it, so run() can tell when nobody holds its Batch any more.
//
// A batch stays posted after its last task is taken, until run() takes it down, and run() cannot while it has no
// CPU.  That happens with more threads than the system runs: a laptop that parks cores under load makes that of
// any count.  So a worker that found no task in what is posted leaves it alone: it pauses, then sleeps, until
// posted_ moves.  Going round the finished batch instead, the workers kept run() off the CPU for the rest of
// their time slices, every batch.
void Workers::loop() {
    int idle = 0;
    uint32_t seen = posted_.load() - 1;   // the count at which this worker last found nothing to do
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (now != seen) {
            // cur_ is set before posted_ counts: the batch of `now` is there, or a later one, or it is done
            bool ran = false;
            if (cur_.load(std::memory_order_acquire)) {
                users_.fetch_add(1);
                Batch* b = cur_.load();
                if (b) ran = drain(*b);
                if (spin_) {
                    // the caller's join() may be blocked on this counter; tell it the last holder let go
                    if (users_.fetch_sub(1) == 1) users_.notify_all();
                } else {
                    users_.fetch_sub(1);
                }
            }
            if (ran) {
                idle = 0;
                continue;
            }
            seen = now;
        }
        if (spin_) {
            const cpu_spin::Idle step = cpu_spin::idle_step(++idle, kSpinsBeforeSleep, kYieldsBeforeSleep);
            if (step == cpu_spin::Idle::relax) {
                hyper::platform::cpu_relax();
                continue;
            }
            if (step == cpu_spin::Idle::yield) {
                std::this_thread::yield();   // free the core for the driver and the host at the end of the budget
                continue;
            }
        } else if (++idle < kSpinsBeforeSleep) {
            hyper::platform::cpu_relax();
            continue;
        }
        // run() counts posted_ up before it reads sleepers_, and wait() returns at once when posted_ has moved
        sleepers_.fetch_add(1);
        if (!quit_.load()) posted_.wait(seen);
        sleepers_.fetch_sub(1);
        idle = 0;
    }
}

// Whether it ran a task.  next is read before it is counted up, so it stops near n however often a worker comes
// back to a batch whose tasks are taken.
bool Workers::drain(Batch& b) {
    bool ran = false;
    while (b.next.load(std::memory_order_relaxed) < b.n) {
        const int i = b.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= b.n) break;
        in_task = true;
        (*b.fn)(i);
        in_task = false;
        if (b.left.fetch_sub(1, std::memory_order_release) == 1) {
            // the last task of this stage: this thread publishes the one after it and takes it up.  A run() batch
            // has no owner and simply ends here.
            if (b.owner) advance(*b.owner, b.stage);
            ran = true;
            break;
        }
        ran = true;
    }
    return ran;
}

// One stage after another, the next published by whoever ran the last task of the one before.  Every task of the
// previous stage has finished by then (left reached zero), so the buffers one stage writes are complete before the
// next reads them.  The last stage's finishing thread is what makes join() return.
void Workers::advance(Work& w, size_t stage) {
    if (stage + 1 < w.stages.size()) {
        Batch* b = w.stages[stage + 1].get();
        cur_.store(b);
        posted_.fetch_add(1);
        if (sleepers_.load() > 0) posted_.notify_all();
        drain(*b);
        return;
    }
    cur_.store(nullptr);
    w.done.store(true, std::memory_order_release);
    if (spin_) w.done.notify_all();   // the join() that gave up its quantum wakes here, not by polling
}

Workers::Job Workers::post_chain(std::vector<Step> steps) {
    for (auto it = steps.begin(); it != steps.end();)
        if (it->first <= 0) it = steps.erase(it);
        else ++it;
    if (steps.empty()) return 0;
    if (in_task) throw std::logic_error("Workers::post: called from inside a batch");
    auto w = std::make_unique<Work>();
    w->fns.reserve(steps.size());
    for (Step& s : steps) w->fns.push_back(std::move(s.second));
    w->stages.reserve(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        auto b = std::make_unique<Batch>();
        b->fn = &w->fns[i];
        b->n = steps[i].first;
        b->left.store(steps[i].first);
        b->owner = w.get();
        b->stage = i;
        w->stages.push_back(std::move(b));
    }
    // One batch at a time, as run() has it: the lock is held from here to join(), so a card's other thread and its
    // posts still take turns exactly as its runs did.  Nothing after the lock may throw but the tasks themselves.
    one_.lock();
    if (job_) {
        one_.unlock();
        throw std::logic_error("Workers::post: the job posted before it is not joined");
    }
    Work& job = *w;
    job_ = std::move(w);
    job_id_ = next_job_++;
    cur_.store(job.stages[0].get());
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    drain(*job.stages[0]);
    return job_id_;
}

void Workers::join(Job job) {
    if (job == 0) return;
    if (!job_ || job_id_ != job) {
        one_.unlock();
        throw std::logic_error("Workers::join: no such posted job");
    }
    Work& w = *job_;
    if (spin_) {
        // The spinning join was the other half of the narrow-mask contention: the caller held a core for the whole
        // quantum while the workers and the driver wanted it.  Same shape as an idle worker: spin, yield, block.
        for (int i = 0; i < kSpinsBeforeSleep && !w.done.load(std::memory_order_relaxed); ++i)
            hyper::platform::cpu_relax();
        for (int i = 0; i < kYieldsBeforeSleep && !w.done.load(std::memory_order_relaxed); ++i)
            std::this_thread::yield();
        while (!w.done.load(std::memory_order_acquire)) w.done.wait(false, std::memory_order_acquire);
        // a worker may still be on its way out of the last batch it helped: its Batch pointer may not be freed yet
        for (;;) {
            const int u = users_.load(std::memory_order_acquire);
            if (u == 0) break;
            users_.wait(u, std::memory_order_acquire);
        }
    } else {
        while (!w.done.load(std::memory_order_acquire)) hyper::platform::cpu_relax();
        // a worker may still be on its way out of the last batch it helped: its Batch pointer may not be freed yet
        while (users_.load() != 0) hyper::platform::cpu_relax();
    }
    job_.reset();
    job_id_ = 0;
    one_.unlock();
}

void Workers::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    // One task is nothing to share out.  And a task that shares out work of its own does it alone: there is one
    // batch at a time, and a worker that waited below for the others to let go of theirs would wait for itself.
    if (n == 1 || in_task) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const std::lock_guard<std::mutex> one(one_);
    Batch b;
    b.fn = &fn;
    b.n = n;
    b.left.store(n);
    cur_.store(&b);
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    drain(b);
    cur_.store(nullptr);   // every task is taken: a worker that comes now has nothing to find
    if (spin_) {
        // the waiting here is for the last tasks of a batch this thread has already helped with: spin, then yield
        // the core each turn instead of holding it for the quantum (see join())
        int waited = 0;
        while (b.left.load(std::memory_order_acquire) != 0) {
            if (++waited <= kSpinsBeforeSleep) hyper::platform::cpu_relax();
            else std::this_thread::yield();
        }
        waited = 0;
        while (users_.load() != 0) {
            if (++waited <= kSpinsBeforeSleep) hyper::platform::cpu_relax();
            else std::this_thread::yield();
        }
    } else {
        while (b.left.load(std::memory_order_acquire) != 0) hyper::platform::cpu_relax();
        while (users_.load() != 0) hyper::platform::cpu_relax();
    }
}

bool cpu_expert_iq4xs_dot(int gu_type, int u_type, int n_embd) noexcept {
    static const bool on = hyper_cpu_avx2_ok() && std::getenv("HYPER_NO_IQ256") == nullptr;
    return on && gu_type == 23 && u_type == 23 && n_embd % 256 == 0;
}

bool cpu_expert_iq4xs_down(int d_type, int n_ff) noexcept {
    // Read once, off: the kernel's float addition order differs from ggml-cpu's vec_dot in the last bits for
    // IQ4_XS, so the default keeps the bytes the engine produced before this arm (HYPER_QWEN4_CPU_DOWN=1 arms it).
    static const bool on =
        cpu_down::enabled() && hyper_cpu_avx2_ok() && std::getenv("HYPER_NO_IQ256") == nullptr;
    return on && d_type == 23 && n_ff % 256 == 0;
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    init_once();
    for (const int type : {gu_type, d_type}) {
        const ggml_type_traits_cpu* t = traits(type);
        const ggml_type_traits_cpu* a = t && t->vec_dot ? traits(t->vec_dot_type) : nullptr;
        if (a == nullptr || a->from_float == nullptr) {
            err = "ggml-cpu has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % ggml_blck_size((ggml_type) type) || n % ggml_blck_size(t->vec_dot_type)) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

/// One activation row to its vec_dot image.  Armed (HYPER_QWEN4_CPU_QUANT_VEC, exact "1", default off)
/// and the dot's type is Q8_K, the AVX2 quantizer in experts/cpu_quant.cpp writes the row (its codes
/// are measured bit-identical to ggml's by qwen4_cpu_quant_test); a false return, any other type, or
/// the unset arm keeps ggml's from_float, byte for byte.
void quantize_activation(bool vec, ggml_from_float_t from, int vec_type, const float* x, uint8_t* y, int n) {
    if (vec && vec_type == GGML_TYPE_Q8_K && cpu_quant::quantize_q8k_avx2(x, y, n)) return;
    from(x, y, n);
}

void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const uint8_t* late,
                 const std::function<void(const uint8_t*)>* wait, float situ_beta, float situ_lb) {
    init_once();
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* tu = traits(u_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    const size_t gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    const size_t u_row = ggml_row_size((ggml_type) u_type, n_embd);
    const size_t d_row = ggml_row_size((ggml_type) d_type, n_ff);
    const size_t a_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
    const size_t au_bytes = ggml_row_size(tu->vec_dot_type, n_embd);
    const size_t h_bytes = ggml_row_size(td->vec_dot_type, n_ff);
    const bool own_act = tu->vec_dot_type != tg->vec_dot_type;   // up's dot product takes another quantization
    // The vector silu epilogue (HYPER_QWEN4_CPU_SILU_VEC, exact "1", default off): armed, the gate/up
    // region buffers the clamped gate/up rows (hg/hu below) and one pass after it forms h eight floats
    // at a time; off, or a build/CPU without AVX2+FMA, every site below is the scalar std::exp
    // expression, byte for byte.  GELU and SiTU keep their own expressions either way.
    const bool vec_silu = cpu_silu::enabled() && cpu_silu::supported() && !gelu && situ_beta <= 0;
    // The vector Q8_K quantizer (HYPER_QWEN4_CPU_QUANT_VEC, exact "1", default off): armed, every
    // activation row below whose dot type is Q8_K goes through experts/cpu_quant.cpp; off, a build/CPU
    // without AVX2+FMA, or a non-Q8_K dot type keeps ggml's from_float, byte for byte.
    const bool vec_quant = cpu_quant::enabled() && cpu_quant::supported();

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, act_u, hq;
    static thread_local std::vector<float> h;
    static thread_local std::vector<float> hg, hu;   // the clamped gate/up rows the vector silu pass reads
    static thread_local std::vector<int> by, run;
    act.resize((size_t) rows * a_bytes);
    if (own_act) act_u.resize((size_t) rows * au_bytes);
    hq.resize((size_t) n * h_bytes);
    h.resize((size_t) n * n_ff);
    if (vec_silu) {
        hg.resize((size_t) n * n_ff);
        hu.resize((size_t) n * n_ff);
    }
    // ggml's quantizers for the activations are scalar: microseconds a row, which on one thread kept the others
    // waiting, here and before the down products.  Gate's and up's quantizations are one region: they read the
    // same x rows and write different bytes, so nothing orders them against each other.
    uint8_t* actp = act.data();
    uint8_t* actup = actp;
    if (own_act) actup = act_u.data();
    const auto act_from = traits(tg->vec_dot_type)->from_float;
    const auto au_from = traits(tu->vec_dot_type)->from_float;
    workers.run(rows, [&](int t) {
        quantize_activation(vec_quant, act_from, tg->vec_dot_type, x + (size_t) t * n_embd,
                            actp + (size_t) t * a_bytes, n_embd);
        if (own_act)
            quantize_activation(vec_quant, au_from, tu->vec_dot_type, x + (size_t) t * n_embd,
                                actup + (size_t) t * au_bytes, n_embd);
    });
    const size_t au_step = own_act ? au_bytes : a_bytes;

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);
    // the runs in the order their products are taken: the late experts' last, so their reads go on meanwhile
    static thread_local std::vector<int> order;
    order.resize((size_t) n_run);
    std::iota(order.begin(), order.end(), 0);
    if (late)
        std::stable_partition(order.begin(), order.end(), [&](int u) { return !late[by[(size_t) run[(size_t) u]]]; });

    float* hp = h.data();
    float* hgp = vec_silu ? hg.data() : nullptr;   // the vector silu pass's inputs, null when unarmed
    float* hup = vec_silu ? hu.data() : nullptr;
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();
    const int gu_tasks = cpu_run_tile::tasks(n_ff, kRowsPerTask);
    const int first = meanwhile ? 1 : 0;   // task 0, so it is taken at once
    const bool native_gu = cpu_expert_iq4xs_dot(gu_type, u_type, n_embd);
    const bool native_down = cpu_expert_iq4xs_down(d_type, n_ff);
    // Q4_K gate/up on the 8-row kernel: one decode of a weight block for up to eight uses' activations.  Off by
    // default; with the arm off (or a build without the AVX2 unit) native_q4k8 is false and the code below is the
    // same vec_dot loop it was, byte for byte.
    const bool native_q4k8 = cpu_q4k8::enabled() && cpu_q4k8::supported(gu_type) && cpu_q4k8::supported(u_type);
    // Q5_K down on the 8-row kernel: eight weight rows at a time against one use's Q8_K activation.  Off by
    // default; with the arm off (or a build without the AVX2 unit) the down stage below is the same vec_dot
    // loop it was, byte for byte.
    const bool native_q5k = cpu_q5k::enabled() && cpu_q5k::supported(d_type) && (n_ff % 256) == 0;
    uint8_t* hqp = hq.data();
    const auto hq_from = traits(td->vec_dot_type)->from_float;
    // hq is quantized by the last tile of its expert's run, inside the gate/up region: the run's h rows are all
    // written by then, and a use's hq is a copy of its own h, not a sum over anyone else's, so where it runs
    // changes nothing about the bytes.  This takes one barrier a layer out of the path (four regions to three).
    // The counters are this call's own (cpu_run_tile, and the 0xC0000005 of 2026-12-09): a thread_local vector is
    // one per thread, and only this thread would have sized it.  They live on this stack for the shapes a decode
    // call has (32 runs covers a token's eight experts and then some); a bigger call takes the heap store, the
    // same ints either way, so the common call allocates nothing for its counters.
    alignas(64) int run_done_stack[32 * cpu_run_tile::kCounterStrideInts];
    std::vector<int> run_done_heap;
    int* run_done = run_done_stack;
    const std::size_t run_done_ints = cpu_run_tile::store_size(n_run);
    if (n_run > 32) {
        run_done_heap.assign(run_done_ints, 0);
        run_done = run_done_heap.data();
    } else {
        std::fill(run_done_stack, run_done_stack + run_done_ints, 0);
    }
    // Armed, h is formed by the silu pass after this region, so no tile may quantize on the counted
    // path: the barrier below quantizes after that pass, the same hq_from over the same h rows.
    const bool counted = !vec_silu && cpu_run_tile::counted(run_done_ints, n_run);
    workers.run(first + n_run * gu_tasks, [&, native_gu, native_q4k8](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        const int u = orderp[t / gu_tasks], i0 = runp[u], i1 = runp[u + 1];
        if (late && late[byp[i0]]) (*wait)(experts[byp[i0]].gate);
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * kRowsPerTask, r1 = std::min(n_ff, r0 + kRowsPerTask);
        if (native_q4k8) {
            // Q4_K gate/up on the 8-row kernel: one decode of a weight block for up to eight uses' activations,
            // then the same activation.  The Q8_K activation bytes are still the ones quantized above (ggml's,
            // or the armed vector quantizer's); only the dot moved, and each pair is the arithmetic vec_dot
            // would do for that pair.
            static thread_local std::vector<const void*> taps, tups;
            static thread_local std::vector<float> gv, uv;
            const int nt = i1 - i0;
            taps.resize((size_t) nt);
            tups.resize((size_t) nt);
            gv.resize((size_t) nt);
            uv.resize((size_t) nt);
            for (int q = 0; q < nt; ++q) {
                const int j = byp[i0 + q];
                taps[(size_t) q] = actp + (size_t) experts[j].row * a_bytes;
                tups[(size_t) q] = actup + (size_t) experts[j].row * au_step;
            }
            for (int r = r0; r < r1; ++r) {
                const uint8_t* gate = e.gate + (size_t) r * gu_row;
                const uint8_t* up = e.up + (size_t) r * u_row;
                for (int q0 = 0; q0 < nt; q0 += 8) {
                    const int m = std::min(8, nt - q0);
                    cpu_q4k8::dot_rows(gu_type, n_embd, m, gv.data() + q0, gate, taps.data() + q0);
                    cpu_q4k8::dot_rows(u_type, n_embd, m, uv.data() + q0, up, tups.data() + q0);
                }
                for (int q = 0; q < nt; ++q) {
                    const int j = byp[i0 + q];
                    float g = gv[(size_t) q], u = uv[(size_t) q];
                    g *= e.gate_scale;
                    u *= e.up_scale;
                    if (situ_beta > 0) {
                        g = situ_beta * std::tanh(g / situ_beta) * (1.f / (1.f + std::exp(-g)));
                        u = situ_lb * std::tanh(u / situ_lb);
                        hp[(size_t) j * n_ff + r] = g * u;
                        continue;
                    }
                    if (gelu) {
                        hp[(size_t) j * n_ff + r] =
                            0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
                        continue;
                    }
                    g = std::min(g, limit);
                    u = std::clamp(u, -limit, limit);
                    if (vec_silu) {
                        hgp[(size_t) j * n_ff + r] = g;
                        hup[(size_t) j * n_ff + r] = u;
                    } else
                        hp[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * u;
                }
            }
        } else if (native_gu) {
            // IQ4_XS gate/up on our runtime-dispatched iq256_rows: ggml-cpu's vec_dot is fixed at compile
            // time by the build host's instruction set, this kernel is chosen by a CPUID probe at run time.
            // The Q8_K activation bytes are still the ones quantized above (ggml's, or the armed vector
            // quantizer's); only the dot moved.
            static thread_local std::vector<const void*> taps, tups;
            static thread_local std::vector<float> gv, uv;
            static thread_local std::vector<float*> gops, uops;
            const int nt = i1 - i0;
            taps.resize((size_t) nt);
            tups.resize((size_t) nt);
            gv.resize((size_t) nt);
            uv.resize((size_t) nt);
            gops.resize((size_t) nt);
            uops.resize((size_t) nt);
            for (int q = 0; q < nt; ++q) {
                const int j = byp[i0 + q];
                taps[(size_t) q] = actp + (size_t) experts[j].row * a_bytes;
                tups[(size_t) q] = actup + (size_t) experts[j].row * au_step;
                gops[(size_t) q] = &gv[(size_t) q];
                uops[(size_t) q] = &uv[(size_t) q];
            }
            for (int r = r0; r < r1; ++r) {
                const uint8_t* gate = e.gate + (size_t) r * gu_row;
                const uint8_t* up = e.up + (size_t) r * u_row;
                hyper_iq256_rows_c(23, gate, gu_row, n_embd, taps.data(), nt, gops.data(), 0, 1);
                hyper_iq256_rows_c(23, up, u_row, n_embd, tups.data(), nt, uops.data(), 0, 1);
                for (int q = 0; q < nt; ++q) {
                    const int j = byp[i0 + q];
                    float g = gv[(size_t) q], u = uv[(size_t) q];
                    g *= e.gate_scale;
                    u *= e.up_scale;
                    if (situ_beta > 0) {
                        g = situ_beta * std::tanh(g / situ_beta) * (1.f / (1.f + std::exp(-g)));
                        u = situ_lb * std::tanh(u / situ_lb);
                        hp[(size_t) j * n_ff + r] = g * u;
                        continue;
                    }
                    if (gelu) {
                        hp[(size_t) j * n_ff + r] =
                            0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
                        continue;
                    }
                    g = std::min(g, limit);
                    u = std::clamp(u, -limit, limit);
                    if (vec_silu) {
                        hgp[(size_t) j * n_ff + r] = g;
                        hup[(size_t) j * n_ff + r] = u;
                    } else
                        hp[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * u;
                }
            }
        } else {
            for (int r = r0; r < r1; ++r) {
                const uint8_t* gate = e.gate + (size_t) r * gu_row;
                const uint8_t* up = e.up + (size_t) r * u_row;
                for (int i = i0; i < i1; ++i) {
                    const int j = byp[i];
                    const uint8_t* a = actp + (size_t) experts[j].row * a_bytes;
                    const uint8_t* au = actup + (size_t) experts[j].row * au_step;
                    float g = 0.f, u = 0.f;
                    tg->vec_dot(n_embd, &g, 0, gate, 0, a, 0, 1);
                    tu->vec_dot(n_embd, &u, 0, up, 0, au, 0, 1);
                    g *= e.gate_scale;
                    u *= e.up_scale;
                    if (situ_beta > 0) {   // SiTU: the gate within its beta, the up values within theirs, and no clamp
                        g = situ_beta * std::tanh(g / situ_beta) * (1.f / (1.f + std::exp(-g)));
                        u = situ_lb * std::tanh(u / situ_lb);
                        hp[(size_t) j * n_ff + r] = g * u;
                        continue;
                    }
                    if (gelu) {
                        hp[(size_t) j * n_ff + r] =
                            0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
                        continue;
                    }
                    g = std::min(g, limit);
                    u = std::clamp(u, -limit, limit);
                    if (vec_silu) {
                        hgp[(size_t) j * n_ff + r] = g;
                        hup[(size_t) j * n_ff + r] = u;
                    } else
                        hp[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * u;
                }
            }
        }
        // The run's last tile is the one that can read all of its h: every other tile of `u` has finished.
        if (counted && cpu_run_tile::finishes_last(run_done, run_done_ints, u, gu_tasks))
            for (int q = i0; q < i1; ++q) {
                const int j = byp[q];
                quantize_activation(vec_quant, hq_from, td->vec_dot_type, hp + (size_t) j * n_ff,
                                    hqp + (size_t) j * h_bytes, n_ff);
            }
    });

    // The vector silu pass (see vec_silu above): one use a task, a whole buffered row at a time, forming
    // h before the quantization barrier below reads it.  A false return keeps the scalar expression over
    // the buffered row, so an armed call can never write a row the scalar path would not have written
    // in form - only the exp/division rounding differs, which is the arm's measured bound.
    if (vec_silu) {
        workers.run(n, [&](int q) {
            const int j = byp[q];
            float* dst = hp + (size_t) j * n_ff;
            const float* gg = hgp + (size_t) j * n_ff;
            const float* uu = hup + (size_t) j * n_ff;
            if (cpu_silu::silu_mul_avx2(gg, uu, dst, n_ff)) return;
            for (int i = 0; i < n_ff; ++i) dst[i] = gg[i] / (1.f + std::exp(-gg[i])) * uu[i];
        });
    }

    // A call whose counters are not one a run keeps the barrier after the region: the same hq_from over the same h
    // rows, so the bytes are the region's, only one barrier later.  An empty use list has no run to quantize.
    if (!counted)
        workers.run(n, [&](int q) {
            const int j = byp[q];
            quantize_activation(vec_quant, hq_from, td->vec_dot_type, hp + (size_t) j * n_ff,
                                hqp + (size_t) j * h_bytes, n_ff);
        });

    const int d_tasks = (n_embd + kRowsPerDownTask - 1) / kRowsPerDownTask;
    workers.run(d_tasks, [&](int t) {
        static thread_local std::vector<float> one;   // an output value of every use
        one.resize((size_t) n);
        float* s = one.data();
        static thread_local std::vector<float> block;   // eight output values of every use, Q5_K down only
        if (native_q5k) block.resize((size_t) n * 8);
        static thread_local std::vector<const int8_t*> macts;   // one run's h rows, Q5_K multi-activation only
        static thread_local std::vector<float> mout;            // its [use][row] products before the scatter
        const int r0 = t * kRowsPerDownTask, r1 = std::min(n_embd, r0 + kRowsPerDownTask);
        for (int r = r0; r < r1; ++r) {
            if (native_q5k) {
                // Q5_K down, eight weight rows at a time against one use's activation: the kernel decodes the
                // tile and shares the activation sums.  A false return (a shape this build cannot take) puts
                // the rows back on ggml's vec_dot, row by row, the same bytes as without the arm.
                float* s8 = block.data();
                const int nr = std::min(8, r1 - r);
                for (int u = 0; u < n_run; ++u) {
                    const int i0 = runp[u], i1 = runp[u + 1];
                    const uint8_t* down = experts[byp[i0]].down + (size_t) r * d_row;
                    // Multi-activation down (audit bc38a312b finding 2): a run of more than one use shares the
                    // expert, so q5k_down_multi_avx2 decodes each weight row once for the whole run instead of
                    // once a use.  A one-use run keeps the loop below byte for byte; a false return (a build or
                    // CPU without the kernel, or a refused shape) falls through to that same loop.
                    if (i1 - i0 > 1) {
                        const int nt_run = i1 - i0;
                        macts.resize((size_t) nt_run);
                        mout.resize((size_t) nt_run * (size_t) nr);
                        for (int q = 0; q < nt_run; ++q)
                            macts[(size_t) q] =
                                (const int8_t*) (hqp + (size_t) byp[i0 + q] * h_bytes);
                        if (cpu_q5k::q5k_down_multi_avx2(down, macts.data(), n_ff, nr, nt_run, mout.data())) {
                            for (int q = 0; q < nt_run; ++q) {
                                float* dst = s8 + (size_t) byp[i0 + q] * 8;
                                for (int dr = 0; dr < nr; ++dr)
                                    dst[dr] = mout[(size_t) q * (size_t) nr + (size_t) dr];
                            }
                            continue;
                        }
                    }
                    for (int i = i0; i < i1; ++i) {
                        const int j = byp[i];
                        float* dst = s8 + (size_t) j * 8;
                        const uint8_t* hqj = hqp + (size_t) j * h_bytes;
                        if (cpu_q5k::q5k_rows_avx2(down, (const int8_t*) hqj, n_ff, nr, dst)) continue;
                        for (int dr = 0; dr < nr; ++dr)
                            td->vec_dot(n_ff, dst + dr, 0, down + (size_t) dr * d_row, 0, hqj, 0, 1);
                    }
                }
                for (int dr = 0; dr < nr; ++dr) {
                    int j = 0;
                    for (int row = 0; row < rows; ++row) {
                        float acc = 0.f;
                        for (; j < n && experts[j].row == row; ++j)
                            acc += experts[j].weight * s8[(size_t) j * 8 + dr];
                        out[(size_t) row * n_embd + r + dr] = acc;
                    }
                }
                r += nr - 1;
                continue;
            }
            for (int u = 0; u < n_run; ++u) {
                const int i0 = runp[u], i1 = runp[u + 1];
                const uint8_t* down = experts[byp[i0]].down + (size_t) r * d_row;
                if (native_down) {
                    // One row of the down matrix against every use of this expert: iq256_rows with the down
                    // geometry (n_ff reduction, Q8_K activations).  The bits are the kernel's, which differ from
                    // ggml's vec_dot below in the last places, hence the off default.
                    static thread_local std::vector<const void*> hptrs;
                    static thread_local std::vector<float*> sptrs;
                    const int nt = i1 - i0;
                    hptrs.resize((size_t) nt);
                    sptrs.resize((size_t) nt);
                    for (int q = 0; q < nt; ++q) {
                        const int j = byp[i0 + q];
                        hptrs[(size_t) q] = hqp + (size_t) j * h_bytes;
                        sptrs[(size_t) q] = s + j;
                    }
                    hyper_iq256_rows_c(23, down, d_row, n_ff, hptrs.data(), nt, sptrs.data(), 0, 1);
                    continue;
                }
                for (int i = i0; i < i1; ++i)
                    td->vec_dot(n_ff, s + byp[i], 0, down, 0, hqp + (size_t) byp[i] * h_bytes, 0, 1);
            }
            // a token's sum in the order its experts were given: the order it has in a call of its own
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float acc = 0.f;
                for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                out[(size_t) row * n_embd + r] = acc;
            }
        }
    });
}

namespace {

// What cpu_experts_post() must keep alive after its call returns: the copies and the working buffers every stage
// reads.  A stage holds a shared_ptr to it, so the last stage joins before it is freed.  Once that job is joined
// the object is free to be used again, and cpu_experts_post() does: its vectors keep their capacity, so a decode
// pass's forty layers a token do not allocate a fresh set of buffers for every layer.
struct PostedExperts {
    std::vector<uint8_t> act, act_u, hq;
    std::vector<float> h;
    std::vector<float> hg, hu;   // the clamped gate/up rows the vector silu pass reads
    std::vector<int> by, run, order;
    std::vector<CpuExpert> experts;
    std::vector<uint8_t> late;
    std::vector<int> run_done;   ///< per run: how many of its gate/up tiles have finished (the last quantizes hq)
    std::function<void(const uint8_t*)> wait;
};

std::atomic<long long> g_post_allocations{0};

}  // namespace

long long cpu_experts_post_allocations() noexcept {
    return g_post_allocations.load(std::memory_order_relaxed);
}

Workers::Job cpu_experts_post(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type,
                              int d_type, int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                              const uint8_t* late, std::function<void(const uint8_t*)> wait, float situ_beta,
                              float situ_lb) {
    init_once();
    // A posted job's buffers, kept for the next call on this thread.  The pool takes one job at a time and join()
    // drops the job's own reference to the buffers before it returns, so a job whose stages may still hold a
    // shared_ptr (use_count > 1) is left alone and a fresh one is made.  In the engine's flow every job is joined
    // before the next is posted, so the same object is filled layer after layer instead of allocated afresh.
    static thread_local std::shared_ptr<PostedExperts> spare;
    std::shared_ptr<PostedExperts> s;
    if (spare && spare.use_count() == 1) {
        s = std::move(spare);
    } else {
        s = std::make_shared<PostedExperts>();
        g_post_allocations.fetch_add(1, std::memory_order_relaxed);
    }
    s->experts.assign(experts, experts + n);
    // A reused object still holds the call before's late flags when this call passes none: clear them, or the
    // products of this call would wait for experts that are not its own.
    if (late) s->late.assign(late, late + n);
    else s->late.clear();
    s->wait = std::move(wait);
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* tu = traits(u_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    const size_t gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    const size_t u_row = ggml_row_size((ggml_type) u_type, n_embd);
    const size_t d_row = ggml_row_size((ggml_type) d_type, n_ff);
    const size_t a_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
    const size_t au_bytes = ggml_row_size(tu->vec_dot_type, n_embd);
    const size_t h_bytes = ggml_row_size(td->vec_dot_type, n_ff);
    const bool own_act = tu->vec_dot_type != tg->vec_dot_type;
    // see cpu_experts(): the vector silu arm buffers the clamped rows here and forms h in its own
    // stage; off keeps every site the scalar std::exp expression, byte for byte.
    const bool vec_silu = cpu_silu::enabled() && cpu_silu::supported() && !gelu && situ_beta <= 0;
    // The vector Q8_K quantizer, as in cpu_experts(): armed, every Q8_K activation row below goes
    // through experts/cpu_quant.cpp; off or unsupported keeps ggml's from_float, byte for byte.
    const bool vec_quant = cpu_quant::enabled() && cpu_quant::supported();
    const size_t au_step = own_act ? au_bytes : a_bytes;

    s->act.resize((size_t) rows * a_bytes);
    if (own_act) s->act_u.resize((size_t) rows * au_bytes);
    s->hq.resize((size_t) n * h_bytes);
    s->h.resize((size_t) n * n_ff);
    if (vec_silu) {
        s->hg.resize((size_t) n * n_ff);
        s->hu.resize((size_t) n * n_ff);
    }
    uint8_t* const actp = s->act.data();
    uint8_t* const actup = own_act ? s->act_u.data() : actp;
    float* const hp = s->h.data();
    uint8_t* const hqp = s->hq.data();
    float* const hgp = vec_silu ? s->hg.data() : nullptr;   // the vector silu stage's inputs
    float* const hup = vec_silu ? s->hu.data() : nullptr;

    s->by.resize((size_t) n);
    std::iota(s->by.begin(), s->by.end(), 0);
    std::stable_sort(s->by.begin(), s->by.end(), [&](int a, int b) { return s->experts[(size_t) a].gate < s->experts[(size_t) b].gate; });
    s->run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || s->experts[(size_t) s->by[(size_t) i]].gate != s->experts[(size_t) s->by[(size_t) i - 1]].gate)
            s->run.push_back(i);
    const int n_run = (int) s->run.size();
    s->run.push_back(n);
    s->order.resize((size_t) n_run);
    std::iota(s->order.begin(), s->order.end(), 0);
    if (late)
        std::stable_partition(s->order.begin(), s->order.end(),
                              [&](int u) { return !late[s->by[(size_t) s->run[(size_t) u]]]; });

    const int gu_tasks = cpu_run_tile::tasks(n_ff, kRowsPerTask);
    const int d_tasks = (n_embd + kRowsPerDownTask - 1) / kRowsPerDownTask;
    const uint8_t* const latep = s->late.empty() ? nullptr : s->late.data();
    const auto act_from = traits(tg->vec_dot_type)->from_float;
    const auto hq_from = traits(td->vec_dot_type)->from_float;
    const auto au_from = traits(tu->vec_dot_type)->from_float;
    const bool native_gu = cpu_expert_iq4xs_dot(gu_type, u_type, n_embd);
    const bool native_down = cpu_expert_iq4xs_down(d_type, n_ff);
    // see cpu_experts(): Q5_K down on the 8-row kernel, off by default, ggml's vec_dot otherwise.
    const bool native_q5k = cpu_q5k::enabled() && cpu_q5k::supported(d_type) && (n_ff % 256) == 0;

    std::vector<Workers::Step> steps;
    steps.reserve(4);
    // Gate's and up's quantizations share one region: same x rows, different bytes, nothing between them.
    steps.push_back({rows, [actp, actup, act_from, au_from, own_act, x, n_embd, a_bytes, au_bytes, tg, tu,
                             vec_quant](int t) {
                         quantize_activation(vec_quant, act_from, tg->vec_dot_type, x + (size_t) t * n_embd,
                                             actp + (size_t) t * a_bytes, n_embd);
                         if (own_act)
                             quantize_activation(vec_quant, au_from, tu->vec_dot_type,
                                                 x + (size_t) t * n_embd, actup + (size_t) t * au_bytes, n_embd);
                     }});
    // The counters are the job's own, so every stage's threads index the one store the post sized (cpu_run_tile).
    // assign into the reused job's store: a make() here allocated a fresh vector a post only to move it in.
    s->run_done.assign(cpu_run_tile::store_size(n_run), 0);
    // Armed, h is formed by the silu stage after the gate/up stage, so the counted in-stage
    // quantization is off exactly then and the barrier stage below quantizes after it.
    const bool counted = !vec_silu && cpu_run_tile::counted(s->run_done.size(), n_run);
    steps.push_back({n_run * gu_tasks, [s, counted, latep, tg, tu, actp, actup, au_step, a_bytes, n_ff, n_embd,
                                        gu_row, u_row, limit, gelu, situ_beta, situ_lb, gu_tasks, native_gu, hp,
                                        hqp, hq_from, h_bytes, vec_silu, hgp, hup, td, vec_quant](int t) {
                         const int u = s->order[(size_t) (t / gu_tasks)], i0 = s->run[(size_t) u],
                                   i1 = s->run[(size_t) u + 1];
                         if (latep && latep[s->by[(size_t) i0]]) s->wait(s->experts[(size_t) s->by[(size_t) i0]].gate);
                         const CpuExpert& e = s->experts[(size_t) s->by[(size_t) i0]];
                         const int r0 = (t % gu_tasks) * kRowsPerTask, r1 = std::min(n_ff, r0 + kRowsPerTask);
                         if (native_gu) {
                             // see cpu_experts(): IQ4_XS gate/up on the run-time dispatched iq256_rows
                             static thread_local std::vector<const void*> taps, tups;
                             static thread_local std::vector<float> gv, uv;
                             static thread_local std::vector<float*> gops, uops;
                             const int nt = i1 - i0;
                             taps.resize((size_t) nt);
                             tups.resize((size_t) nt);
                             gv.resize((size_t) nt);
                             uv.resize((size_t) nt);
                             gops.resize((size_t) nt);
                             uops.resize((size_t) nt);
                             for (int q = 0; q < nt; ++q) {
                                 const int j = s->by[(size_t) (i0 + q)];
                                 taps[(size_t) q] = actp + (size_t) s->experts[(size_t) j].row * a_bytes;
                                 tups[(size_t) q] = actup + (size_t) s->experts[(size_t) j].row * au_step;
                                 gops[(size_t) q] = &gv[(size_t) q];
                                 uops[(size_t) q] = &uv[(size_t) q];
                             }
                             for (int r = r0; r < r1; ++r) {
                                 const uint8_t* gate = e.gate + (size_t) r * gu_row;
                                 const uint8_t* up = e.up + (size_t) r * u_row;
                                 hyper_iq256_rows_c(23, gate, gu_row, n_embd, taps.data(), nt, gops.data(), 0, 1);
                                 hyper_iq256_rows_c(23, up, u_row, n_embd, tups.data(), nt, uops.data(), 0, 1);
                                 for (int q = 0; q < nt; ++q) {
                                     const int j = s->by[(size_t) (i0 + q)];
                                     float g = gv[(size_t) q], uu = uv[(size_t) q];
                                     g *= e.gate_scale;
                                     uu *= e.up_scale;
                                     if (situ_beta > 0) {
                                         g = situ_beta * std::tanh(g / situ_beta) * (1.f / (1.f + std::exp(-g)));
                                         uu = situ_lb * std::tanh(uu / situ_lb);
                                         s->h[(size_t) j * n_ff + r] = g * uu;
                                         continue;
                                     }
                                     if (gelu) {
                                         s->h[(size_t) j * n_ff + r] =
                                             0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) *
                                             uu;
                                         continue;
                                     }
                                     g = std::min(g, limit);
                                     uu = std::clamp(uu, -limit, limit);
                                     if (vec_silu) {
                                         hgp[(size_t) j * n_ff + r] = g;
                                         hup[(size_t) j * n_ff + r] = uu;
                                     } else
                                         s->h[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * uu;
                                 }
                             }
                         } else {
                         for (int r = r0; r < r1; ++r) {
                             const uint8_t* gate = e.gate + (size_t) r * gu_row;
                             const uint8_t* up = e.up + (size_t) r * u_row;
                             for (int i = i0; i < i1; ++i) {
                                 const int j = s->by[(size_t) i];
                                 const uint8_t* a = actp + (size_t) s->experts[(size_t) j].row * a_bytes;
                                 const uint8_t* au = actup + (size_t) s->experts[(size_t) j].row * au_step;
                                 float g = 0.f, uu = 0.f;
                                 tg->vec_dot(n_embd, &g, 0, gate, 0, a, 0, 1);
                                 tu->vec_dot(n_embd, &uu, 0, up, 0, au, 0, 1);
                                 g *= e.gate_scale;
                                 uu *= e.up_scale;
                                 if (situ_beta > 0) {
                                     g = situ_beta * std::tanh(g / situ_beta) * (1.f / (1.f + std::exp(-g)));
                                     uu = situ_lb * std::tanh(uu / situ_lb);
                                     s->h[(size_t) j * n_ff + r] = g * uu;
                                     continue;
                                 }
                                 if (gelu) {
                                     s->h[(size_t) j * n_ff + r] =
                                         0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) *
                                         uu;
                                     continue;
                                 }
                                 g = std::min(g, limit);
                                 uu = std::clamp(uu, -limit, limit);
                                 if (vec_silu) {
                                     hgp[(size_t) j * n_ff + r] = g;
                                     hup[(size_t) j * n_ff + r] = uu;
                                 } else
                                     s->h[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * uu;
                             }
                         }
                         }
                         // The run's last tile is the one that can read all of its h: the others have finished.
                         if (counted && cpu_run_tile::finishes_last(s->run_done, u, gu_tasks))
                             for (int q = i0; q < i1; ++q) {
                                 const int j = s->by[(size_t) q];
                                 quantize_activation(vec_quant, hq_from, td->vec_dot_type, hp + (size_t) j * n_ff,
                                                      hqp + (size_t) j * h_bytes, n_ff);
                             }
                     }});
    // The vector silu stage (see cpu_experts()): one use a task over the buffered clamped rows, forming
    // h before the quantization stage below.  counted is off exactly when armed, so the barrier stage
    // is the one that quantizes.  A false return keeps the scalar expression over the buffered row.
    if (vec_silu) {
        steps.push_back({n, [s, hgp, hup, hp, n_ff](int q) {
                             const int j = s->by[(size_t) q];
                             float* dst = hp + (size_t) j * n_ff;
                             const float* gg = hgp + (size_t) j * n_ff;
                             const float* uu = hup + (size_t) j * n_ff;
                             if (cpu_silu::silu_mul_avx2(gg, uu, dst, n_ff)) return;
                             for (int i = 0; i < n_ff; ++i) dst[i] = gg[i] / (1.f + std::exp(-gg[i])) * uu[i];
                         }});
    }
    // The barrier arm, reachable when the job's counters are not one a run: the same hq_from over the same h rows
    // one stage later.  An empty use list quantizes nothing because it has no use.
    if (!counted)
        steps.push_back({n, [s, hqp, hp, hq_from, h_bytes, n_ff, td, vec_quant](int q) {
                             const int j = s->by[(size_t) q];
                             quantize_activation(vec_quant, hq_from, td->vec_dot_type, hp + (size_t) j * n_ff,
                                                 hqp + (size_t) j * h_bytes, n_ff);
                         }});
    steps.push_back({d_tasks, [s, td, hqp, d_row, h_bytes, n_embd, n_ff, rows, n, n_run, out, native_down,
                               native_q5k](int t) {
                         static thread_local std::vector<float> one;
                         one.resize((size_t) n);
                         float* acc = one.data();
                         static thread_local std::vector<float> block;   // eight output values of every use, Q5_K down only
                         if (native_q5k) block.resize((size_t) n * 8);
                         static thread_local std::vector<const int8_t*> macts;   // one run's h rows, Q5_K multi only
                         static thread_local std::vector<float> mout;            // its [use][row] products, pre-scatter
                         const int r0 = t * kRowsPerDownTask, r1 = std::min(n_embd, r0 + kRowsPerDownTask);
                         for (int r = r0; r < r1; ++r) {
                             if (native_q5k) {
                                 // see cpu_experts(): Q5_K down, eight weight rows at a time, ggml's vec_dot
                                 // row by row when the kernel refuses the shape.
                                 float* s8 = block.data();
                                 const int nr = std::min(8, r1 - r);
                                 for (int u = 0; u < n_run; ++u) {
                                     const int i0 = s->run[(size_t) u], i1 = s->run[(size_t) u + 1];
                                     const uint8_t* down = s->experts[(size_t) s->by[(size_t) i0]].down +
                                                           (size_t) r * d_row;
                                     // see cpu_experts(): multi-activation down for a run of more than one use,
                                     // the one-use loop below byte for byte otherwise and on a false return.
                                     if (i1 - i0 > 1) {
                                         const int nt_run = i1 - i0;
                                         macts.resize((size_t) nt_run);
                                         mout.resize((size_t) nt_run * (size_t) nr);
                                         for (int q = 0; q < nt_run; ++q)
                                             macts[(size_t) q] = (const int8_t*) (hqp +
                                                 (size_t) s->by[(size_t) (i0 + q)] * h_bytes);
                                         if (cpu_q5k::q5k_down_multi_avx2(down, macts.data(), n_ff, nr, nt_run,
                                                                          mout.data())) {
                                             for (int q = 0; q < nt_run; ++q) {
                                                 float* dst = s8 + (size_t) s->by[(size_t) (i0 + q)] * 8;
                                                 for (int dr = 0; dr < nr; ++dr)
                                                     dst[dr] = mout[(size_t) q * (size_t) nr + (size_t) dr];
                                             }
                                             continue;
                                         }
                                     }
                                     for (int i = i0; i < i1; ++i) {
                                         const int j = s->by[(size_t) i];
                                         float* dst = s8 + (size_t) j * 8;
                                         const uint8_t* hqj = hqp + (size_t) j * h_bytes;
                                         if (cpu_q5k::q5k_rows_avx2(down, (const int8_t*) hqj, n_ff, nr, dst))
                                             continue;
                                         for (int dr = 0; dr < nr; ++dr)
                                             td->vec_dot(n_ff, dst + dr, 0, down + (size_t) dr * d_row, 0, hqj, 0,
                                                         1);
                                     }
                                 }
                                 for (int dr = 0; dr < nr; ++dr) {
                                     int j = 0;
                                     for (int row = 0; row < rows; ++row) {
                                         float sum = 0.f;
                                         for (; j < n && s->experts[(size_t) j].row == row; ++j)
                                             sum += s->experts[(size_t) j].weight * s8[(size_t) j * 8 + dr];
                                         out[(size_t) row * n_embd + r + dr] = sum;
                                     }
                                 }
                                 r += nr - 1;
                                 continue;
                             }
                             for (int u = 0; u < n_run; ++u) {
                                 const int i0 = s->run[(size_t) u], i1 = s->run[(size_t) u + 1];
                                 const uint8_t* down = s->experts[(size_t) s->by[(size_t) i0]].down +
                                                       (size_t) r * d_row;
                                 if (native_down) {
                                     // see cpu_experts(): iq256_rows on one down row with the n_ff geometry
                                     static thread_local std::vector<const void*> hptrs;
                                     static thread_local std::vector<float*> sptrs;
                                     const int nt = i1 - i0;
                                     hptrs.resize((size_t) nt);
                                     sptrs.resize((size_t) nt);
                                     for (int q = 0; q < nt; ++q) {
                                         const int j = s->by[(size_t) (i0 + q)];
                                         hptrs[(size_t) q] = hqp + (size_t) j * h_bytes;
                                         sptrs[(size_t) q] = acc + j;
                                     }
                                     hyper_iq256_rows_c(23, down, d_row, n_ff, hptrs.data(), nt, sptrs.data(), 0, 1);
                                     continue;
                                 }
                                 for (int i = i0; i < i1; ++i)
                                     td->vec_dot(n_ff, acc + s->by[(size_t) i], 0, down, 0,
                                                 hqp + (size_t) s->by[(size_t) i] * h_bytes, 0, 1);
                             }
                             int j = 0;
                             for (int row = 0; row < rows; ++row) {
                                 float sum = 0.f;
                                 for (; j < n && s->experts[(size_t) j].row == row; ++j) sum += s->experts[(size_t) j].weight * acc[j];
                                 out[(size_t) row * n_embd + r] = sum;
                             }
                         }
                     }});
    const Workers::Job job = workers.post_chain(std::move(steps));
    // Hand the buffers back for the next call on this thread.  While the job runs its stages hold references of
    // their own, so a post that finds spare still in use makes a fresh object instead of touching this one.
    spare = s;
    return job;
}

void cpu_experts_join(Workers& workers, Workers::Job job) { workers.join(job); }

// HYPER_QWEN4_CPU_BENCH=<threads>: the CPU expert path alone, one synthetic Qwen4 layer, so 2/4/6/8/12 threads
// are compared on one binary and one shape.  The bytes are zeros: the arithmetic, the reads and the barriers
// are the same work, and a bench that had to ship a model file would never be run.  The command line arms it
// before the engine opens, and refuses it while serving, so it can never be a second pool beside a live one.
void cpu_expert_bench(const char* threads) {
    init_once();
    int n_threads = threads ? std::atoi(threads) : 0;
    if (n_threads < 1) n_threads = 4;
    const int n_embd = 2048, n_ff = 512;   // Qwen4: hidden 2048, an expert's intermediate width 512
    const int uses = 8, rows = 1;          // one token's eight routed experts, as a decode step has them
    const int gu_type = 23, d_type = 23;   // IQ4_XS, the band the host measurement was taken on
    std::string err;
    if (!cpu_expert_types_ok(gu_type, gu_type, n_embd, n_ff, err)) {
        std::fprintf(stderr, "hyper: CPU experts bench: %s\n", err.c_str());
        return;
    }
    const size_t gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    const size_t d_row = ggml_row_size((ggml_type) d_type, n_ff);
    std::vector<uint8_t> gate((size_t) uses * n_ff * gu_row), up((size_t) uses * n_ff * gu_row),
        down((size_t) uses * n_embd * d_row);
    std::vector<CpuExpert> experts((size_t) uses);
    // Eight distinct experts, one use each: distinct pointers, so the runs do not collapse into one shared read.
    for (int j = 0; j < uses; ++j) {
        CpuExpert& e = experts[(size_t) j];
        e.gate = gate.data() + (size_t) j * n_ff * gu_row;
        e.up = up.data() + (size_t) j * n_ff * gu_row;
        e.down = down.data() + (size_t) j * n_embd * d_row;
        e.weight = 1.f / (float) uses;
        e.row = 0;
    }
    std::vector<float> x((size_t) rows * n_embd, 0.01f), out((size_t) rows * n_embd, 0.f);
    Workers workers(n_threads);
    const int calls = 200;
    for (int i = 0; i < 5; ++i)   // warm the pool's sleep and the page cache before the clock starts
        cpu_experts(workers, experts.data(), uses, rows, gu_type, gu_type, d_type, n_embd, n_ff, x.data(), 7.f, false,
                    out.data());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i)
        cpu_experts(workers, experts.data(), uses, rows, gu_type, gu_type, d_type, n_embd, n_ff, x.data(), 7.f, false,
                    out.data());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double flops = (double) calls * uses * 6.0 * n_embd * n_ff;   // gate, up and down, 2 FLOP a product
    std::printf("hyper: CPU experts bench: %d threads, %d x %d, %d uses a call, %d calls, %.3f ms a call: "
                "%.2f GFLOP/s\n",
                workers.threads(), n_embd, n_ff, uses, calls, ms / calls, flops / (ms / 1000.0) / 1e9);
}

}  // namespace hyper
