// tests/engines/qwen4/model/qwen4_row_table_test.cpp - a prompt batch's MoE row table must be one table.
//
// The engine builds a call's row table in two places: on the card (moe_rows_table()) for a prompt call whose
// router already ran there, and on the host (Engine::moe_rows) for the shapes the card path cannot serve.  Both use
// experts/qwen4_row_table.hpp's rule.  This test holds the rule's expert-at-a-time scan against the host builder's
// place-at-a-time order, element for element and weight bit for bit, over routings that include an expert with no
// places, one expert taking every place, and a down scale.  The source half pins that the prompt path no longer
// posts the ids-and-weights copy or sends a host-built table back.  Host only, no card.
#include "experts/qwen4_row_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// One call's routing: rr = n * n_used places, the expert each place chose, that place's router weight, and the
// layer's down scale for each expert (1 where the format has none).
struct Routing {
    int n_expert = 0, n_used = 0, rr = 0;
    std::vector<int32_t> ids;
    std::vector<float> wts;
    std::vector<float> down;
};

// The engine's plan: an expert's first row is the sum of the counts of every lower expert, one call's places.  The
// card path uploads this table, and the host builder advances a copy of it.
std::vector<int32_t> first_rows(const Routing& r) {
    std::vector<int32_t> count((size_t) r.n_expert, 0), first((size_t) r.n_expert, 0);
    for (int i = 0; i < r.rr; ++i) ++count[(size_t) r.ids[(size_t) i]];
    int32_t at = 0;
    for (int e = 0; e < r.n_expert; ++e) {
        first[(size_t) e] = at;
        at += count[(size_t) e];
    }
    return first;
}

struct Table {
    std::vector<int32_t> tok, place, ex;
    std::vector<float> w;
    explicit Table(const Routing& r) : tok((size_t) r.rr, -1), place((size_t) r.rr, -1), ex((size_t) r.rr, -1),
                                       w((size_t) r.rr, 0.f) {}
};

// The formula as Engine::moe_rows wrote it before the rule moved to a header: the reference the rule must equal.
void plain_build(const Routing& r, const std::vector<int32_t>& first, Table& t) {
    std::vector<int32_t> cur = first;
    for (int i = 0; i < r.rr; ++i) {
        const size_t e = (size_t) r.ids[(size_t) i];
        t.w[(size_t) i] = r.wts[(size_t) i] * r.down[e];
        const int row = cur[e]++;
        t.tok[(size_t) row] = i / r.n_used;
        t.place[(size_t) row] = i;
        t.ex[(size_t) row] = (int32_t) e;
    }
}

// The host builder, a place at a time: this is Engine::moe_rows' fallback loop, with the row cursor in first[] and
// each row's four values from the shared rule.
void host_build(const Routing& r, const std::vector<int32_t>& first, Table& t) {
    std::vector<int32_t> cur = first;
    for (int i = 0; i < r.rr; ++i) {
        const size_t e = (size_t) r.ids[(size_t) i];
        const int row = cur[e]++;
        const hyper::qwen4::RowEntry re = hyper::qwen4::row_entry(r.ids.data(), r.wts.data(), i, r.n_used, r.down[e]);
        t.tok[(size_t) row] = re.tok;
        t.place[(size_t) row] = re.place;
        t.ex[(size_t) row] = re.e;
        t.w[(size_t) i] = re.w;
    }
}

// The card builder, an expert at a time, on the host: moe_rows_table() writes expert e's places at
// first[e] + rank, and the weights in place order.  It must produce host_build's table exactly.
void card_build(const Routing& r, const std::vector<int32_t>& first, Table& t) {
    for (int e = 0; e < r.n_expert; ++e) {
        const float sc = r.down[(size_t) e];
        int row = first[(size_t) e];
        for (int i = 0; i < r.rr; ++i) {
            if (r.ids[(size_t) i] != e) continue;
            const hyper::qwen4::RowEntry re = hyper::qwen4::row_entry(r.ids.data(), r.wts.data(), i, r.n_used, sc);
            t.tok[(size_t) row] = re.tok;
            t.place[(size_t) row] = re.place;
            t.ex[(size_t) row] = re.e;
            ++row;
        }
    }
    for (int i = 0; i < r.rr; ++i) {
        const int e = r.ids[(size_t) i];
        t.w[(size_t) i] = hyper::qwen4::row_entry(r.ids.data(), r.wts.data(), i, r.n_used, r.down[(size_t) e]).w;
    }
}

bool same_ints(const std::vector<int32_t>& a, const std::vector<int32_t>& b) { return a == b; }

// Weights are compared bit for bit: a row that lands in a different place would move a sum's order, and a route
// weight is not a value to be compared loosely.
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// A fixed LCG keeps the test deterministic without <random>'s engine differing between machines.
uint32_t next_u32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

Routing random_routing(uint32_t& seed, int n_expert, int n_used, int n, bool scaled) {
    Routing r;
    r.n_expert = n_expert;
    r.n_used = n_used;
    r.rr = n * n_used;
    r.ids.resize((size_t) r.rr);
    r.wts.resize((size_t) r.rr);
    r.down.assign((size_t) n_expert, 1.f);
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < n_used; ++k) {
            // distinct experts a token, so a token never picks one twice
            int32_t e;
            bool dup;
            do {
                e = (int32_t) (next_u32(seed) % (uint32_t) n_expert);
                dup = false;
                for (int j = 0; j < k; ++j) dup = dup || r.ids[(size_t) t * (size_t) n_used + (size_t) j] == e;
            } while (dup);
            r.ids[(size_t) t * (size_t) n_used + (size_t) k] = e;
            const uint32_t bits = next_u32(seed);
            const float w = (float) (bits >> 8) / 16777216.f;
            std::memcpy(&r.wts[(size_t) t * (size_t) n_used + (size_t) k], &w, sizeof(float));
        }
    }
    if (scaled)
        for (int e = 0; e < n_expert; ++e) {
            const uint32_t bits = next_u32(seed) & 0x7fffffffu;
            float v;
            std::memcpy(&v, &bits, sizeof(float));
            r.down[(size_t) e] = v;
        }
    return r;
}

// One routing: the shared rule's two builders and the plain formula must agree everywhere.
void agree(const Routing& r, const std::string& what) {
    const std::vector<int32_t> first = first_rows(r);
    Table plain(r), host(r), card(r);
    plain_build(r, first, plain);
    host_build(r, first, host);
    card_build(r, first, card);
    check(same_ints(plain.tok, host.tok) && same_ints(plain.place, host.place) && same_ints(plain.ex, host.ex) &&
              same_bits(plain.w, host.w),
          what + ": the host builder's rows equal the plain formula");
    check(same_ints(host.tok, card.tok), what + ": the rows' tokens agree");
    check(same_ints(host.place, card.place), what + ": the rows' places agree");
    check(same_ints(host.ex, card.ex), what + ": the rows' experts agree");
    check(same_bits(host.w, card.w), what + ": the place weights agree bit for bit");
    bool filled = true;
    for (int i = 0; i < r.rr; ++i) filled = filled && host.tok[(size_t) i] >= 0 && host.place[(size_t) i] >= 0;
    check(filled, what + ": every place got a row");
}

// The rows of one expert are consecutive from its first row, in increasing place order: the order the rule names and
// the order a down sum's scatter depends on.
void order_holds(const Routing& r) {
    const std::vector<int32_t> first = first_rows(r);
    Table t(r);
    card_build(r, first, t);
    bool ok = true;
    for (int e = 0; e < r.n_expert; ++e) {
        int32_t row = first[(size_t) e];
        for (int i = 0; i < r.rr; ++i) {
            if (r.ids[(size_t) i] != e) continue;
            ok = ok && t.ex[(size_t) row] == e && t.place[(size_t) row] == i && t.tok[(size_t) row] == i / r.n_used;
            ++row;
        }
    }
    check(ok, "order: an expert's rows are its places in increasing order from first[e]");
}

std::string read_source(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    std::printf("qwen4_row_table_test\n");

    constexpr int kNExpert = 256, kNUsed = 8, kN = 1024;   // one prompt call: 8,192 places

    uint32_t seed = 0x9e3779b9u;
    const Routing rnd = random_routing(seed, kNExpert, kNUsed, kN, false);
    agree(rnd, "a random routing, no down scale");
    order_holds(rnd);

    uint32_t seed_scaled = 0x5bd1e995u;
    const Routing scaled = random_routing(seed_scaled, kNExpert, kNUsed, kN, true);
    agree(scaled, "a random routing with a down scale");
    order_holds(scaled);

    // One expert takes every place: the widest a single expert's run gets.
    Routing one = random_routing(seed, kNExpert, kNUsed, kN, false);
    std::fill(one.ids.begin(), one.ids.end(), 0);
    agree(one, "one expert on every place");
    order_holds(one);

    // The first places choose experts 0..7 and then nothing routes past 8: the experts with no places keep their
    // first row and no row is written for them.
    Routing sparse = random_routing(seed, kNExpert, kNUsed, kN, false);
    for (int i = 0; i < sparse.rr; ++i) sparse.ids[(size_t) i] = (int32_t) (i % kNUsed);
    agree(sparse, "eight experts, the rest unused");
    order_holds(sparse);

    // A single token is the smallest n the card path never takes, but the rule must still hold for it.
    const Routing tiny = random_routing(seed, kNExpert, kNUsed, 1, false);
    agree(tiny, "one token");
    order_holds(tiny);

    // The weight is the router's times 1 exactly, so a layer without a down scale cannot round differently.
    bool exact_one = true;
    for (int k = 0; k < 64; ++k) {
        float v;
        const uint32_t bits = (next_u32(seed) & 0x7f7fffffu) | (k == 0 ? 0x7f800000u : 0);   // one infinity
        std::memcpy(&v, &bits, sizeof(float));
        const float p = v * 1.f;
        exact_one = exact_one && std::memcmp(&p, &v, sizeof(float)) == 0;
    }
    check(exact_one, "a down scale of 1 leaves a weight bit for bit");

    // -0.0f times 1 is -0.0f; a NaN stays a NaN; the rule does not normalise either.
    {
        float neg0 = -0.f, nan = std::nanf("");
        const float a = neg0 * 1.f, b = nan * 1.f;
        check(std::memcmp(&a, &neg0, sizeof(float)) == 0 && std::isnan(b),
              "a down scale of 1 keeps -0 and NaN as they were");
    }

    // Source half: the card path exists, declares and defines it, and the prompt path no longer posts the old copies.
    const std::filesystem::path here = __FILE__;
    const std::filesystem::path root = here.parent_path().parent_path().parent_path().parent_path().parent_path();   // .../tests/engines/qwen4/model -> dev
    const std::filesystem::path engine = root / "src" / "hyper" / "arch" / "qwen4";
    // The split (2026-12-09): moe_rows() moved to runtime/engine/experts/rows.cpp and the kernels to
    // kernels/misc/.
    const std::string engine_cpp = read_source(engine / "runtime" / "engine" / "experts" / "rows.cpp");
    const std::string kernels_cu = read_source(engine / "kernels" / "misc" / "kernels.cu");
    const std::string kernels_hpp = read_source(engine / "kernels" / "misc" / "kernels.hpp");

    check(kernels_hpp.find("void moe_rows_table(const int32_t* ids, const float* wts, int rr, int n_used, int n_expert,") !=
              std::string::npos,
          "source: kernels.hpp declares moe_rows_table()");
    check(kernels_cu.find("void moe_rows_table(") != std::string::npos,
          "source: kernels.cu defines moe_rows_table()");
    check(kernels_cu.find("#include \"experts/qwen4_row_table.hpp\"") != std::string::npos &&
              kernels_cu.find("hyper::qwen4::row_entry(") != std::string::npos,
          "source: the card builder uses the shared row rule");
    check(engine_cpp.find("moe_rows_table(d_ids_, d_wts_, rr, n_used_, n_expert_, d_first_,") != std::string::npos,
          "source: moe_rows() builds the table on the card from the device ids and weights");
    check(engine_cpp.find("const bool tab_card = on_card && n > 16 && !spare;") != std::string::npos,
          "source: the card path is a prompt read routed on the card, with no CPU share");
    // The old prompt-path round trip: ids and weights to the host and a host-built table back.
    check(engine_cpp.find("copy2(d_ids_, h_ids_, rr, d_wts_, w, rr, st_)") == std::string::npos,
          "source: the prompt path no longer copies the ids and weights down together");
    check(engine_cpp.find("copy2(d_ids_, h_ids_, rr, nullptr, nullptr, 0, st_)") != std::string::npos,
          "source: the prompt path keeps the ids alone, for the partner table and the counters");
    check(engine_cpp.find("cudaMemcpyAsync(tab_ + plan, h_tab_ + plan, plan_len * sizeof(int32_t)") != std::string::npos,
          "source: the card path sends only the plan (bounds and rel) back to the table");
    check(engine_cpp.find("cudaMemcpyAsync(d_ex_, h_ex_, (size_t) rg * sizeof(int32_t)") != std::string::npos,
          "source: the host-built expert list survives for the fallback path");
    check(engine_cpp.find("qwen4::row_entry(ids_.data(), w, i, n_used_, 1.f)") != std::string::npos,
          "source: the fallback host builder also calls the shared row rule");
    check(engine_cpp.find("stats_.batch_cached += rc;") != std::string::npos &&
              engine_cpp.find("stats_.batch_staged += rg - rc;") != std::string::npos,
          "source: the batch_cached/batch_staged counters keep their meaning");

    if (g_fail) {
        std::printf("qwen4_row_table_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_row_table_test: %d checks, all passed\n", g_checks);
    return 0;
}
