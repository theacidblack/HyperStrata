// src/hyper/arch/qwen4/experts/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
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

namespace hyper {
namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsPerDownTask = 16;
constexpr int kSpinsBeforeSleep = 20000;   // about a millisecond of pause instructions

const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}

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
// runs unpinned, which is slower but never a failed load.
bool pin_this_thread(int lp) {
#ifdef _WIN32
    return SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << lp) != 0;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(lp, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof set, &set) == 0;
#else
    (void) lp;
    return false;
#endif
}

}  // namespace

Workers::Workers(int threads) {
    // One worker a physical core, in the order the grouping gives.  The calling thread is one of the pool's
    // workers, so it keeps the first core and the spawned threads take the rest: a pool of N threads covers N
    // cores.  A worker past the core count runs unpinned rather than stack on a core another one already owns.
    const std::vector<int> cores = core_first_processors();
    for (int i = 1; i < threads; ++i) {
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
                users_.fetch_sub(1);
            }
            if (ran) {
                idle = 0;
                continue;
            }
            seen = now;
        }
        if (++idle < kSpinsBeforeSleep) {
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
    while (!w.done.load(std::memory_order_acquire)) hyper::platform::cpu_relax();
    // a worker may still be on its way out of the last batch it helped: its Batch pointer may not be freed yet
    while (users_.load() != 0) hyper::platform::cpu_relax();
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
    while (b.left.load(std::memory_order_acquire) != 0) hyper::platform::cpu_relax();
    while (users_.load() != 0) hyper::platform::cpu_relax();
}

bool cpu_expert_iq4xs_dot(int gu_type, int u_type, int n_embd) noexcept {
    static const bool on = hyper_cpu_avx2_ok() && std::getenv("HYPER_NO_IQ256") == nullptr;
    return on && gu_type == 23 && u_type == 23 && n_embd % 256 == 0;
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

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, act_u, hq;
    static thread_local std::vector<float> h;
    static thread_local std::vector<int> by, run;
    act.resize((size_t) rows * a_bytes);
    if (own_act) act_u.resize((size_t) rows * au_bytes);
    hq.resize((size_t) n * h_bytes);
    h.resize((size_t) n * n_ff);
    // ggml's quantizers for the activations are scalar: microseconds a row, which on one thread kept the others
    // waiting, here and before the down products
    uint8_t* actp = act.data();
    const auto act_from = traits(tg->vec_dot_type)->from_float;
    workers.run(rows, [&](int t) { act_from(x + (size_t) t * n_embd, actp + (size_t) t * a_bytes, n_embd); });
    uint8_t* actup = actp;
    if (own_act) {
        actup = act_u.data();
        const auto au_from = traits(tu->vec_dot_type)->from_float;
        workers.run(rows, [&](int t) { au_from(x + (size_t) t * n_embd, actup + (size_t) t * au_bytes, n_embd); });
    }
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
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();
    const int gu_tasks = (n_ff + kRowsPerTask - 1) / kRowsPerTask;
    const int first = meanwhile ? 1 : 0;   // task 0, so it is taken at once
    const bool native_gu = cpu_expert_iq4xs_dot(gu_type, u_type, n_embd);
    workers.run(first + n_run * gu_tasks, [&, native_gu](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        const int u = orderp[t / gu_tasks], i0 = runp[u], i1 = runp[u + 1];
        if (late && late[byp[i0]]) (*wait)(experts[byp[i0]].gate);
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * kRowsPerTask, r1 = std::min(n_ff, r0 + kRowsPerTask);
        if (native_gu) {
            // IQ4_XS gate/up on our runtime-dispatched iq256_rows: ggml-cpu's vec_dot is fixed at compile
            // time by the build host's instruction set, this kernel is chosen by a CPUID probe at run time.
            // The Q8_K activation bytes are still ggml's from_float above; only the dot moved.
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
                    hp[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * u;
                }
            }
            return;
        }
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
                hp[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * u;
            }
        }
    });
    uint8_t* hqp = hq.data();
    const auto hq_from = traits(td->vec_dot_type)->from_float;
    workers.run(n, [&](int j) { hq_from(hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff); });

    const int d_tasks = (n_embd + kRowsPerDownTask - 1) / kRowsPerDownTask;
    workers.run(d_tasks, [&](int t) {
        static thread_local std::vector<float> one;   // an output value of every use
        one.resize((size_t) n);
        float* s = one.data();
        const int r0 = t * kRowsPerDownTask, r1 = std::min(n_embd, r0 + kRowsPerDownTask);
        for (int r = r0; r < r1; ++r) {
            for (int u = 0; u < n_run; ++u) {
                const uint8_t* down = experts[byp[runp[u]]].down + (size_t) r * d_row;
                for (int i = runp[u]; i < runp[u + 1]; ++i)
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
    std::vector<int> by, run, order;
    std::vector<CpuExpert> experts;
    std::vector<uint8_t> late;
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
    const size_t au_step = own_act ? au_bytes : a_bytes;

    s->act.resize((size_t) rows * a_bytes);
    if (own_act) s->act_u.resize((size_t) rows * au_bytes);
    s->hq.resize((size_t) n * h_bytes);
    s->h.resize((size_t) n * n_ff);
    uint8_t* const actp = s->act.data();
    uint8_t* const actup = own_act ? s->act_u.data() : actp;
    float* const hp = s->h.data();
    uint8_t* const hqp = s->hq.data();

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

    const int gu_tasks = (n_ff + kRowsPerTask - 1) / kRowsPerTask;
    const int d_tasks = (n_embd + kRowsPerDownTask - 1) / kRowsPerDownTask;
    const uint8_t* const latep = s->late.empty() ? nullptr : s->late.data();
    const auto act_from = traits(tg->vec_dot_type)->from_float;
    const auto hq_from = traits(td->vec_dot_type)->from_float;
    const auto au_from = traits(tu->vec_dot_type)->from_float;
    const bool native_gu = cpu_expert_iq4xs_dot(gu_type, u_type, n_embd);

    std::vector<Workers::Step> steps;
    steps.reserve(own_act ? 5 : 4);
    steps.push_back({rows, [actp, act_from, x, n_embd, a_bytes](int t) {
                         act_from(x + (size_t) t * n_embd, actp + (size_t) t * a_bytes, n_embd);
                     }});
    if (own_act)
        steps.push_back({rows, [actup, au_from, x, n_embd, au_bytes](int t) {
                             au_from(x + (size_t) t * n_embd, actup + (size_t) t * au_bytes, n_embd);
                         }});
    steps.push_back({n_run * gu_tasks, [s, latep, tg, tu, actp, actup, au_step, a_bytes, n_ff, n_embd, gu_row, u_row,
                                        limit, gelu, situ_beta, situ_lb, gu_tasks, native_gu](int t) {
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
                                     s->h[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * uu;
                                 }
                             }
                             return;
                         }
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
                                 s->h[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * uu;
                             }
                         }
                     }});
    steps.push_back({n, [hp, hqp, hq_from, n_ff, h_bytes](int j) {
                         hq_from(hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff);
                     }});
    steps.push_back({d_tasks, [s, td, hqp, d_row, h_bytes, n_embd, n_ff, rows, n, n_run, out](int t) {
                         static thread_local std::vector<float> one;
                         one.resize((size_t) n);
                         float* acc = one.data();
                         const int r0 = t * kRowsPerDownTask, r1 = std::min(n_embd, r0 + kRowsPerDownTask);
                         for (int r = r0; r < r1; ++r) {
                             for (int u = 0; u < n_run; ++u) {
                                 const uint8_t* down = s->experts[(size_t) s->by[(size_t) s->run[(size_t) u]]].down +
                                                       (size_t) r * d_row;
                                 for (int i = s->run[(size_t) u]; i < s->run[(size_t) u + 1]; ++i)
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

}  // namespace hyper
