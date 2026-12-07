// tests/core/workers_pipeline_test.cpp - the non-blocking half of the CPU experts' pool.
//
// moe() can now post a layer's expert work and let the rest of the engine run before moe_add() joins it.  These
// checks pin what post() and join() promise: post() returns while the batch is still running, join() returns only
// after every task has run, and a chain of stages runs exactly one stage after another.  They drive a real
// Workers pool and synchronise through it, never by sleeping for a time.  A revert to a blocking-only pool cannot
// compile this file, and a post() that waited for its batch would fail the first check.
#include "experts/cpu_experts.hpp"
#include "ggml.h"

#include <strata/platform/cpu_relax.hpp>

#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using strata::poly::CpuExpert;
using strata::poly::Workers;

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_fail;
    std::fprintf(stderr, "FAIL %s\n", what);
}

}  // namespace

int main() {
    Workers pool(4);
    const int n = pool.threads();   // the workers and the thread that posts
    const std::thread::id caller = std::this_thread::get_id();

    // post() returns with the batch unfinished; join() waits for it.  The caller's own task spins until every task
    // has started, so by the time post() returns at least one worker is still waiting on `release`: done is short of
    // n without any guess about timing.
    {
        std::atomic<int> started{0}, done{0};
        std::atomic<bool> release{false};
        const Workers::Job job = pool.post(n, [&](int) {
            started.fetch_add(1);
            while (started.load() < n) strata::platform::cpu_relax();
            if (std::this_thread::get_id() == caller) {   // the poster's share must not wait on release
                done.fetch_add(1);
                return;
            }
            while (!release.load()) strata::platform::cpu_relax();
            done.fetch_add(1);
        });
        check(job != 0, "post returns a handle");
        check(started.load() == n, "post took every task of its batch");
        check(done.load() < n, "post returns before the batch has finished");
        release.store(true);
        pool.join(job);
        check(done.load() == n, "join waits for every task");
    }

    // A chain runs its stages in order: no task of a stage starts before every task of the one before it has run.
    {
        constexpr int kStages = 3;
        std::atomic<int> counts[kStages] = {};
        std::atomic<bool> out_of_order{false};
        std::vector<Workers::Step> steps;
        steps.reserve(kStages);
        for (int s = 0; s < kStages; ++s)
            steps.push_back({n, [&, s](int) {
                                 if (s > 0 && counts[s - 1].load() != n) out_of_order.store(true);
                                 counts[s].fetch_add(1);
                             }});
        const Workers::Job job = pool.post_chain(std::move(steps));
        check(job != 0, "post_chain returns a handle");
        pool.join(job);
        check(!out_of_order.load(), "a stage starts only after the one before it finished");
        for (int s = 0; s < kStages; ++s) check(counts[s].load() == n, "a stage ran every task");
    }

    // Successive jobs: the lock is given back by join(), and each job has a handle of its own.  A pool that leaked
    // the lock would stand still here.
    {
        std::atomic<int> a{0}, b{0};
        const Workers::Job first = pool.post(n, [&](int) { a.fetch_add(1); });
        pool.join(first);
        const Workers::Job second = pool.post(n, [&](int) { b.fetch_add(1); });
        pool.join(second);
        check(a.load() == n && b.load() == n, "two jobs one after another each ran every task");
        check(first != second, "each posted job has its own handle");
    }

    // run() is still the blocking form it was.
    {
        std::atomic<int> ran{0};
        pool.run(n, [&](int) { ran.fetch_add(1); });
        check(ran.load() == n, "run() returns only after every task");
    }

    // A handle of 0 is no job: join() returns at once and leaves the pool usable.
    pool.join(0);
    const Workers::Job tail = pool.post(n, [](int) {});
    check(tail != 0, "the pool still takes work after join(0)");
    pool.join(tail);

    // The posted experts reuse their buffers across joined calls, and a reused call with no `late` flags must not
    // wait on the call before's.  Every posted result is the one the blocking path gives for the same bytes, so the
    // two halves of the CPU experts stay the same function.
    {
        constexpr int kE = 8, kF = 8, kRows = 2;
        const int f32 = (int) GGML_TYPE_F32;
        std::string err;
        check(strata::poly::cpu_expert_types_ok(f32, f32, kE, kF, err), "cpu experts take f32 (no quantiser needed)");

        // Two synthetic experts' weights, as f32 rows the vec_dot reads directly.
        std::vector<float> wa((size_t) kE * kF), ua((size_t) kE * kF), da((size_t) kF * kE);
        std::vector<float> wb((size_t) kE * kF), ub((size_t) kE * kF), db((size_t) kF * kE);
        for (size_t i = 0; i < wa.size(); ++i) {
            wa[i] = 0.05f * std::cos(0.31f * (float) i);
            ua[i] = 0.04f * std::sin(0.17f * (float) i + 0.3f);
            wb[i] = 0.03f * std::cos(0.23f * (float) i + 1.1f);
            ub[i] = 0.06f * std::sin(0.13f * (float) i + 2.0f);
        }
        for (size_t i = 0; i < da.size(); ++i) {
            da[i] = 0.05f * std::sin(0.19f * (float) i + 0.7f);
            db[i] = 0.04f * std::cos(0.29f * (float) i + 1.7f);
        }
        std::vector<float> x((size_t) kRows * kE);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.6f * std::sin(0.41f * (float) (i + 3)) + 0.05f * (float) (i % 3);

        // The uses: row 0 takes A and B, row 1 takes A again (A is read once for both rows).
        const CpuExpert uses[3] = {
            {(const uint8_t*) wa.data(), (const uint8_t*) ua.data(), (const uint8_t*) da.data(), 0.5f, 0, 1.f, 1.f},
            {(const uint8_t*) wb.data(), (const uint8_t*) ub.data(), (const uint8_t*) db.data(), 0.3f, 0, 1.f, 1.f},
            {(const uint8_t*) wa.data(), (const uint8_t*) ua.data(), (const uint8_t*) da.data(), 0.6f, 1, 1.f, 1.f},
        };
        std::vector<float> want((size_t) kRows * kE, 0.f), got((size_t) kRows * kE, 0.f);
        strata::poly::cpu_experts(pool, uses, 3, kRows, f32, f32, f32, kE, kF, x.data(), 1e9f, false, want.data());
        check(want[0] != 0.f && want[kE] != 0.f, "the blocking CPU experts produced a non-zero answer");

        const long long before = strata::poly::cpu_experts_post_allocations();
        uint8_t late[3] = {1, 1, 1};   // cycle 0: every expert is "still being read", so wait() runs for each
        for (int cycle = 0; cycle < 3; ++cycle) {
            std::fill(got.begin(), got.end(), 7.f);   // posted overwrites, it does not accumulate
            // cycle 0 passes late flags and a wait that does nothing; the others pass no flags and no wait.  A
            // reused job that kept the call before's flags would call this call's empty wait() and throw.
            const uint8_t* late_ptr = cycle == 0 ? late : nullptr;
            std::function<void(const uint8_t*)> wait =
                cycle == 0 ? std::function<void(const uint8_t*)>([](const uint8_t*) {}) : std::function<void(const uint8_t*)>();
            const Workers::Job job = strata::poly::cpu_experts_post(
                pool, uses, 3, kRows, f32, f32, f32, kE, kF, x.data(), 1e9f, false, got.data(), late_ptr,
                std::move(wait), 0.f, 0.f);
            check(job != 0, "cpu_experts_post returns a handle");
            strata::poly::cpu_experts_join(pool, job);
            check(got == want, "a posted call gives the blocking path's answer, exact to the bit");
        }
        check(strata::poly::cpu_experts_post_allocations() - before == 1,
              "three joined posts reused one job's buffers instead of allocating per call");

        // The buffers are free for the next post after a join, and a post can be joined from any thread that
        // posted it: a second round on the same thread must not deadlock or read the last round's scratch.
        std::fill(got.begin(), got.end(), 0.f);
        const Workers::Job again = strata::poly::cpu_experts_post(
            pool, uses, 3, kRows, f32, f32, f32, kE, kF, x.data(), 1e9f, false, got.data(), nullptr,
            std::function<void(const uint8_t*)>{}, 0.f, 0.f);
        strata::poly::cpu_experts_join(pool, again);
        check(got == want, "a post after a previous join still reads its own inputs");
    }

    if (g_fail) {
        std::fprintf(stderr, "workers_pipeline_test: %d of %d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("workers_pipeline_test: %d checks\n", g_checks);
    return 0;
}