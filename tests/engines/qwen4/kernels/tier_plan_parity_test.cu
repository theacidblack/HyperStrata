// tests/engines/qwen4/kernels/tier_plan_parity_test.cu
//
// HYPER_QWEN4_TIER_PLAN_DEVICE: the plan the card builds, the tier-aware combine, and the residency delta.
// Four laws, each of which fails if the arm's mechanism is reverted:
//   1. plan: for a synthetic routing of 8 experts and 4 and 32 rows with mixed tiers, the device plan equals
//      a host reference entry for entry (expert, token, slot, tier, weight), and its route_entry, group and
//      group_start agree with the reference word for word.
//   2. combine, all-resident: with every entry VRAM and no shared row, the tier combine's bytes equal
//      add_scaled()'s, float for float, over the same entries in the same (route) order - the old path's own
//      kernel is the oracle, so this is equality, not a tolerance.
//   3. combine, mapped and peer: entries read from the mapped host copy and from a peer buffer equal a host
//      reference that adds in the same order with the same float adds, to 0 tolerance.
//   4. residency delta: three changed entries are a launch-argument update, 300 changed entries are a span
//      copy, and either way the device row ends equal to the shadow copy that was compared.
//
// Needs a card; skips 77 with a printed reason when there is none.  Register with:
//   hyper_add_suite_test(qwen4_tier_plan_parity_test tests/engines/qwen4/kernels/tier_plan_parity_test.cu
//                        src/hyper/arch/qwen4/kernels/misc/kernels.cu
//                        src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
// and the include directories the other qwen4 kernel tests carry.

#include "kernels/misc/kernels.hpp"
#include "runtime/engine/experts/tier_abi.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#include "check.hpp"

using hyper::test::check;
using hyper::qwen4::tier::CombineArgs;
using hyper::qwen4::tier::Delta;
using hyper::qwen4::tier::PlanArgs;

namespace {

uint32_t rng = 0x2545f491u;
uint32_t next_u32() {
    rng = rng * 1664525u + 1013904223u;
    return rng;
}
float next_unit() { return float(next_u32() >> 8) / float(1u << 24) - 0.5f; }   // [-0.5, 0.5)

// cudaMalloc through void*: C++ does not convert int32_t** to void**.
template <class T>
T* dmalloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        std::printf("skip: cudaMalloc of %zu bytes failed\n", bytes);
        std::exit(77);
    }
    return static_cast<T*>(p);
}

// The host reference for the plan, written the way the kernel writes it: counts, an ascending group list,
// a cursor per expert, then one pass in route order filling grouped entries.
struct Ref {
    std::vector<int32_t> ent_expert, ent_tok, ent_slot, ent_tier, route_entry, group, group_start;
    std::vector<float> ent_w;
    int count = 0;
};

Ref host_plan(const std::vector<int32_t>& ids, const std::vector<float>& wts, const std::vector<int32_t>& res,
              int rows, int n_used, int n_expert) {
    Ref r;
    std::vector<int> cnt((size_t) n_expert, 0), cur((size_t) n_expert, 0);
    const int n = rows * n_used;
    for (int i = 0; i < n; ++i) ++cnt[(size_t) ids[(size_t) i]];
    int at = 0;
    for (int e = 0; e < n_expert; ++e) {
        cur[(size_t) e] = at;
        if (cnt[(size_t) e] > 0) {
            r.group.push_back(e);
            r.group_start.push_back(at);
            at += cnt[(size_t) e];
        }
    }
    r.group_start.push_back(at);
    r.count = at;
    r.ent_expert.assign((size_t) at, -1);
    r.ent_tok.assign((size_t) at, -1);
    r.ent_slot.assign((size_t) at, -1);
    r.ent_tier.assign((size_t) at, -1);
    r.ent_w.assign((size_t) at, 0.0f);
    r.route_entry.assign((size_t) n, -1);
    for (int i = 0; i < n; ++i) {
        const int e = ids[(size_t) i];
        const int slot = cur[(size_t) e]++;
        r.ent_expert[(size_t) slot] = e;
        r.ent_tok[(size_t) slot] = i / n_used;
        r.ent_slot[(size_t) slot] = slot;
        r.ent_tier[(size_t) slot] = res[(size_t) e];
        r.ent_w[(size_t) slot] = wts[(size_t) i];
        r.route_entry[(size_t) i] = slot;
    }
    return r;
}

std::vector<int32_t> route_ids(int rows, int n_used, int n_expert) {
    std::vector<int32_t> ids((size_t) rows * n_used);
    for (int t = 0; t < rows; ++t) {
        int picks[16];
        for (int k = 0; k < n_used; ++k) {
            int e = 0;
            bool dup = true;
            while (dup) {
                e = (int) (next_u32() % (uint32_t) n_expert);
                dup = false;
                for (int j = 0; j < k; ++j) dup = dup || picks[j] == e;
            }
            picks[k] = e;
            ids[(size_t) (t * n_used + k)] = e;
        }
    }
    return ids;
}

void test_plan() {
    const int n_expert = 8;
    for (const int rows : {4, 32}) {
        const int n_used = 2;
        const std::vector<int32_t> ids = route_ids(rows, n_used, n_expert);
        std::vector<float> wts(ids.size());
        for (size_t i = 0; i < wts.size(); ++i) wts[i] = next_unit();
        std::vector<int32_t> res((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) res[(size_t) e] = e % 3;   // VRAM, peer, CPU
        const Ref ref = host_plan(ids, wts, res, rows, n_used, n_expert);

        const int n = rows * n_used;
        int32_t* d_ids = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
        int32_t* d_res = dmalloc<int32_t>((size_t) n_expert * sizeof(int32_t));
        int32_t* d_ce = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
        int32_t* d_ct = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
        int32_t* d_cs = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
        int32_t* d_ci = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
        int32_t* d_re = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
        int32_t* d_g = dmalloc<int32_t>((size_t) n_expert * sizeof(int32_t));
        int32_t* d_gs = dmalloc<int32_t>((size_t) (n_expert + 1) * sizeof(int32_t));
        int32_t* d_cnt = dmalloc<int32_t>(sizeof(int32_t));
        float* d_wts = dmalloc<float>((size_t) n * sizeof(float));
        float* d_ew = dmalloc<float>((size_t) n * sizeof(float));
        cudaMemcpy(d_ids, ids.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wts, wts.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, res.data(), (size_t) n_expert * sizeof(int32_t), cudaMemcpyHostToDevice);

        PlanArgs a;
        a.ids = d_ids;
        a.wts = d_wts;
        a.residency = d_res;
        a.ent_expert = d_ce;
        a.ent_tok = d_ct;
        a.ent_slot = d_cs;
        a.ent_tier = d_ci;
        a.ent_w = d_ew;
        a.route_entry = d_re;
        a.group = d_g;
        a.group_start = d_gs;
        a.count = d_cnt;
        a.rows = rows;
        a.n_used = n_used;
        a.n_expert = n_expert;
        check(hyper::qwen4::tier::tier_plan_build(a, nullptr), "plan: the build is accepted");
        cudaDeviceSynchronize();

        int count = -1;
        cudaMemcpy(&count, d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
        std::vector<int32_t> ce((size_t) n), ct((size_t) n), cs((size_t) n), ci((size_t) n), re((size_t) n),
            g((size_t) n_expert), gs((size_t) n_expert + 1);
        std::vector<float> ew((size_t) n);
        cudaMemcpy(ce.data(), d_ce, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(ct.data(), d_ct, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(cs.data(), d_cs, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(ci.data(), d_ci, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(re.data(), d_re, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(g.data(), d_g, (size_t) n_expert * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(gs.data(), d_gs, (size_t) (n_expert + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(ew.data(), d_ew, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost);

        check(count == ref.count, "plan: the entry count");
        for (int e = 0; e < count && e < (int) ref.ent_expert.size(); ++e) {
            check(ce[(size_t) e] == ref.ent_expert[(size_t) e], "plan: the entry's expert");
            check(ct[(size_t) e] == ref.ent_tok[(size_t) e], "plan: the entry's token");
            check(cs[(size_t) e] == ref.ent_slot[(size_t) e], "plan: the entry's slot");
            check(ci[(size_t) e] == ref.ent_tier[(size_t) e], "plan: the entry's tier");
            check(std::memcmp(&ew[(size_t) e], &ref.ent_w[(size_t) e], sizeof(float)) == 0,
                  "plan: the entry's weight, byte for byte");
        }
        for (int i = 0; i < n; ++i) check(re[(size_t) i] == ref.route_entry[(size_t) i], "plan: route order");
        for (int j = 0; j <= (int) ref.group.size(); ++j) {
            check(gs[(size_t) j] == ref.group_start[(size_t) j], "plan: the group starts");
            if (j < (int) ref.group.size()) check(g[(size_t) j] == ref.group[(size_t) j], "plan: the group ids");
        }

        cudaFree(d_ids); cudaFree(d_res); cudaFree(d_ce); cudaFree(d_ct); cudaFree(d_cs); cudaFree(d_ci);
        cudaFree(d_re); cudaFree(d_g); cudaFree(d_gs); cudaFree(d_cnt); cudaFree(d_wts); cudaFree(d_ew);
    }
}

// The plan for one combine case, with every entry's row materialised in `rows` for its tier.
struct Case {
    int rows = 0, n_used = 0, n_embd = 0, n_expert = 8;
    std::vector<int32_t> ids, tier, route_entry;
    std::vector<float> wts, row_vram, row_mapped, row_peer;
};

Case make_case(int rows, int n_used, int n_embd, int tier_of) {
    Case c;
    c.rows = rows;
    c.n_used = n_used;
    c.n_embd = n_embd;
    c.ids = route_ids(rows, n_used, c.n_expert);
    const int n = rows * n_used;
    c.wts.resize((size_t) n);
    for (int i = 0; i < n; ++i) c.wts[i] = next_unit();
    c.tier.assign((size_t) c.n_expert, (int32_t) tier_of);
    c.route_entry.resize((size_t) n);
    c.row_vram.resize((size_t) n * n_embd);
    c.row_mapped.resize((size_t) n * n_embd);
    c.row_peer.resize((size_t) n * n_embd);
    for (size_t i = 0; i < c.row_vram.size(); ++i) {
        c.row_vram[i] = next_unit();
        c.row_mapped[i] = next_unit();
        c.row_peer[i] = next_unit();
    }
    // The entries are the same whether they are grouped or not; route_entry is all the combine needs.
    for (int i = 0; i < n; ++i) c.route_entry[(size_t) i] = i;
    return c;
}

// The host's add, in the combine's order: per token, its picks in route order, `acc = acc + v * w`.
std::vector<float> host_combine(const Case& c, const std::vector<float>& acc_in) {
    std::vector<float> acc = acc_in;
    for (int t = 0; t < c.rows; ++t)
        for (int k = 0; k < c.n_used; ++k) {
            const int e = c.route_entry[(size_t) (t * c.n_used + k)];
            const std::vector<float>& src = c.tier[(size_t) c.ids[(size_t) e]] == 0 ? c.row_vram
                                          : c.tier[(size_t) c.ids[(size_t) e]] == 1 ? c.row_peer
                                                                                   : c.row_mapped;
            const float w = c.wts[(size_t) e];
            for (int i = 0; i < c.n_embd; ++i)
                acc[(size_t) (t * c.n_embd + i)] = acc[(size_t) (t * c.n_embd + i)] + src[(size_t) (e * c.n_embd + i)] * w;
        }
    return acc;
}

void test_combine_all_vram() {
    const int rows = 4, n_used = 8, n_embd = 256;   // 256 is 2 * the hand tile; 4 columns a thread
    const Case c = make_case(rows, n_used, n_embd, 0);
    const int n = rows * n_used;
    const size_t ne = (size_t) rows * n_embd;
    std::vector<float> zero(ne, 0.0f);

    // today's combine: add_scaled() over the same entries, in route order, 32 rows a launch
    float* d_vram = dmalloc<float>(c.row_vram.size() * sizeof(float));
    float* d_acc_old = dmalloc<float>(ne * sizeof(float));
    float* d_acc_new = dmalloc<float>(ne * sizeof(float));
    float* d_w = dmalloc<float>((size_t) n * sizeof(float));
    float* d_er = dmalloc<float>((size_t) n * sizeof(float));
    int32_t* d_re = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
    int32_t* d_slot = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
    int32_t* d_tier = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
    cudaMemcpy(d_vram, c.row_vram.data(), c.row_vram.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_acc_old, zero.data(), ne * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_acc_new, zero.data(), ne * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, c.wts.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_er, c.wts.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_re, c.route_entry.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);
    std::vector<int32_t> slots((size_t) n), tiers((size_t) n, 0);
    for (int i = 0; i < n; ++i) slots[(size_t) i] = i;
    cudaMemcpy(d_slot, slots.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tier, tiers.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);

    // the oracle: add_scaled over the route order
    for (int i0 = 0; i0 < n; i0 += 32) {
        hyper::ScaledRows sr{};
        int count = 0;
        for (int i = i0; i < std::min(n, i0 + 32); ++i) {
            sr.x[count] = d_vram + (size_t) i * n_embd;
            sr.acc[count] = d_acc_old + (size_t) (i / n_used) * n_embd;
            sr.w[count] = c.wts[(size_t) i];
            ++count;
        }
        hyper::add_scaled(sr, count, n_embd, nullptr);
    }

    CombineArgs a;
    a.vram = d_vram;
    a.ent_tok = nullptr;   // not read: route_entry gives the token
    a.ent_slot = d_slot;
    a.ent_tier = d_tier;
    a.ent_w = d_er;
    a.route_entry = d_re;
    a.count = nullptr;     // not read: the caller bounds the walk by rows * n_used
    a.acc = d_acc_new;
    a.rows = rows;
    a.n_used = n_used;
    a.n_embd = n_embd;
    hyper::qwen4::tier::tier_combine(a, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> old_acc(ne), new_acc(ne);
    cudaMemcpy(old_acc.data(), d_acc_old, ne * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(new_acc.data(), d_acc_new, ne * sizeof(float), cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < ne; ++i)
        if (std::memcmp(&old_acc[i], &new_acc[i], sizeof(float)) != 0) ++diff;
    check(diff == 0, "combine: all-resident is add_scaled's bits");
    if (diff != 0) std::printf("  combine: %d of %zu values differ from add_scaled\n", diff, ne);

    cudaFree(d_vram); cudaFree(d_acc_old); cudaFree(d_acc_new); cudaFree(d_w); cudaFree(d_er);
    cudaFree(d_re); cudaFree(d_slot); cudaFree(d_tier);
}

void test_combine_mapped() {
    const int rows = 4, n_used = 2, n_embd = 128;
    Case c = make_case(rows, n_used, n_embd, 0);
    // mixed: expert 0,1 vram; 2..5 peer; 6,7 cpu
    for (int e = 0; e < c.n_expert; ++e) c.tier[(size_t) e] = e < 2 ? 0 : e < 6 ? 1 : 2;
    const int n = rows * n_used;
    const size_t ne = (size_t) rows * n_embd;
    std::vector<float> zero(ne, 0.0f);
    const std::vector<float> want = host_combine(c, zero);

    float* d_vram = dmalloc<float>(c.row_vram.size() * sizeof(float));
    float* d_mapped = dmalloc<float>(c.row_mapped.size() * sizeof(float));
    float* d_peer = dmalloc<float>(c.row_peer.size() * sizeof(float));
    float* d_acc = dmalloc<float>(ne * sizeof(float));
    float* d_er = dmalloc<float>((size_t) n * sizeof(float));
    int32_t* d_re = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
    int32_t* d_slot = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
    int32_t* d_tier = dmalloc<int32_t>((size_t) n_expert * sizeof(int32_t));
    cudaMemcpy(d_vram, c.row_vram.data(), c.row_vram.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mapped, c.row_mapped.data(), c.row_mapped.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_peer, c.row_peer.data(), c.row_peer.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_acc, zero.data(), ne * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_er, c.wts.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_re, c.route_entry.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);
    std::vector<int32_t> slots((size_t) n);
    for (int i = 0; i < n; ++i) slots[(size_t) i] = i;
    cudaMemcpy(d_slot, slots.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tier, c.tier.data(), (size_t) c.n_expert * sizeof(int32_t), cudaMemcpyHostToDevice);

    CombineArgs a;
    a.vram = d_vram;
    a.mapped = d_mapped;
    a.peer = d_peer;
    a.ent_slot = d_slot;
    a.ent_tier = d_tier;
    a.ent_w = d_er;
    a.route_entry = d_re;
    a.acc = d_acc;
    a.rows = rows;
    a.n_used = n_used;
    a.n_embd = n_embd;
    hyper::qwen4::tier::tier_combine(a, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> got(ne);
    cudaMemcpy(got.data(), d_acc, ne * sizeof(float), cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < ne; ++i)
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) ++diff;
    check(diff == 0, "combine: mapped and peer rows match the host reference to 0");
    if (diff != 0) std::printf("  combine: %d of %zu values differ from the host reference\n", diff, ne);

    cudaFree(d_vram); cudaFree(d_mapped); cudaFree(d_peer); cudaFree(d_acc); cudaFree(d_er);
    cudaFree(d_re); cudaFree(d_slot); cudaFree(d_tier);
}

void test_delta() {
    const int n = 512;   // two layers' worth of a 256-expert table, so 300 changes is one step's tail
    std::vector<int32_t> shadow((size_t) n, 0), next((size_t) n, 0);
    for (int i = 0; i < n; ++i) shadow[(size_t) i] = (int32_t) (i % 3);
    next = shadow;
    int32_t* d_row = dmalloc<int32_t>((size_t) n * sizeof(int32_t));
    cudaMemcpy(d_row, shadow.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);

    // 3 changed entries: a launch-argument update
    next[7] = (shadow[7] + 1) % 3;
    next[100] = (shadow[100] + 2) % 3;
    next[511] = (shadow[511] + 1) % 3;
    Delta d = hyper::qwen4::tier::plan_delta(shadow.data(), next.data(), n);
    check(d.arg && d.n_arg == 3 && d.span_len == 0, "delta: three changes are launch arguments");
    check(d.arg_index[0] == 7 && d.arg_index[1] == 100 && d.arg_index[2] == 511, "delta: the arguments' indices");
    int32_t* d_i = dmalloc<int32_t>((size_t) d.n_arg * sizeof(int32_t));
    int32_t* d_v = dmalloc<int32_t>((size_t) d.n_arg * sizeof(int32_t));
    cudaMemcpy(d_i, d.arg_index, (size_t) d.n_arg * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, d.arg_value, (size_t) d.n_arg * sizeof(int32_t), cudaMemcpyHostToDevice);
    hyper::qwen4::tier::tier_residency_apply(d_i, d_v, d.n_arg, d_row, nullptr);
    cudaDeviceSynchronize();
    hyper::qwen4::tier::apply_delta(shadow.data(), next.data(), d);
    std::vector<int32_t> got((size_t) n);
    cudaMemcpy(got.data(), d_row, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost);
    check(std::memcmp(got.data(), shadow.data(), (size_t) n * sizeof(int32_t)) == 0,
          "delta: the argument update leaves the device row equal to the shadow");

    // 300 changed entries: a span copy, moved in pieces no larger than the piece size
    for (int i = 0; i < 300; ++i) next[(size_t) (100 + i)] = (int32_t) ((i + 1) % 3);
    d = hyper::qwen4::tier::plan_delta(shadow.data(), next.data(), n);
    check(!d.arg && d.span_len >= 300, "delta: 300 changes are a span copy");
    const size_t piece = hyper::qwen4::tier::kSpanPiece / sizeof(int32_t);
    for (size_t at = (size_t) d.span_at; at < (size_t) (d.span_at + d.span_len); at += piece) {
        const size_t len = std::min(piece, (size_t) (d.span_at + d.span_len) - at);
        cudaMemcpy(reinterpret_cast<int32_t*>(d_row) + at, next.data() + at, len * sizeof(int32_t),
                   cudaMemcpyHostToDevice);
    }
    cudaDeviceSynchronize();
    hyper::qwen4::tier::apply_delta(shadow.data(), next.data(), d);
    cudaMemcpy(got.data(), d_row, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost);
    check(std::memcmp(got.data(), shadow.data(), (size_t) n * sizeof(int32_t)) == 0,
          "delta: the span copy leaves the device row equal to the shadow");

    cudaFree(d_i); cudaFree(d_v); cudaFree(d_row);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    test_plan();
    test_combine_all_vram();
    test_combine_mapped();
    test_delta();
    return hyper::test::report("qwen4_tier_plan_parity_test");
}
