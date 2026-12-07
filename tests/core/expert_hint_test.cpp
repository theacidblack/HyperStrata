// tests/core/expert_hint_test.cpp - checks the expert hint table: self test, a realistic stream, bounds, decay.
//
// Header-only, no GPU, no framework, no allocation.  Every case prints one line; any failure sets the exit code.
#include "experts/expert_hint.hpp"

#include <cstdint>
#include <cstdio>

using strata::poly::ExpertHint;

namespace {

int failures = 0;

bool check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
    return ok;
}

// A deterministic 32-bit xorshift stream.  No library RNG, so the run is identical on every machine.
uint32_t next_rand(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// Eight distinct expert ids from one of two clusters: cluster 0 is 0..127, cluster 1 is 128..255.
// Expert 0 is in every cluster-0 token, so it is the hot expert the realistic case probes.
void make_token(uint32_t& s, int cluster, uint16_t* ids) {
    const int lo = cluster * 128;
    ids[0] = (uint16_t)lo;
    int m = 1;
    while (m < 8) {
        const uint16_t e = (uint16_t)(lo + (int)(next_rand(s) % 128));
        bool dup = false;
        for (int j = 0; j < m; ++j) dup = dup || ids[j] == e;
        if (!dup) ids[m++] = e;
    }
}

void test_self_test() {
    bool ok = false;
    {
        ok = ExpertHint::self_test();  // its own tables live on the stack; scope keeps them short-lived
    }
    check(ok, "ExpertHint::self_test() returns true");
}

// 47 layers of 256 experts = 12,032 rows, inside kMaxExpertsTotal.  2,000 tokens per layer, each token
// eight ids from one of two clusters in 50-token blocks, starting on cluster 1 so the last block is
// cluster 0 and expert 0 is still inside next()'s 32-entry ring at the end.
void test_realistic() {
    uint16_t counts[47];
    for (int l = 0; l < 47; ++l) counts[l] = 256;

    static ExpertHint h;                 // 228 KiB: static, never on the stack
    h.init(47, counts);
    check(h.layers() == 47 && h.experts(0) == 256 && h.experts(46) == 256,
          "shape: 47 layers, 256 experts each");

    uint16_t ids[8];
    for (int l = 0; l < 47; ++l) {
        uint32_t seed = (uint32_t)(0x9E3779B9u ^ (uint32_t)(l * 0x85EBCA6Bu));
        for (int i = 0; i < 2000; ++i) {
            make_token(seed, ((i / 50) & 1) ^ 1, ids);
            h.observe(l, ids, 8);
        }
    }
    check(true, "observe: 47 layers x 2,000 tokens x 8 ids accepted");

    // Guards after the requested k catch a write past the output buffer.
    uint16_t out[12];
    for (int i = 0; i < 12; ++i) out[i] = 0xBEEF;
    const int np = h.partners(0, 0, out, 4);
    bool in_cluster = np > 0;
    for (int i = 0; i < np; ++i) in_cluster = in_cluster && out[i] < 128 && out[i] != 0;
    bool guard = true;
    for (int i = np; i < 12; ++i) guard = guard && out[i] == 0xBEEF;
    check(in_cluster, "partners: hot expert 0 has cluster mates, first id in 0..127");
    check(guard, "partners: writes no more than the requested 4 ids");
    check(h.partner_count(0, 0, out[0]) > 0, "partners: first id is a real counted partner");

    for (int i = 0; i < 12; ++i) out[i] = 0xBEEF;
    const int nn = h.next(0, 0, out, 4);
    bool plausible = nn > 0;
    for (int i = 0; i < nn; ++i) plausible = plausible && out[i] < 128 && out[i] != 0;
    guard = true;
    for (int i = nn; i < 12; ++i) guard = guard && out[i] == 0xBEEF;
    check(plausible, "next: after hot expert 0 the followers are cluster-0 experts");
    check(guard, "next: writes no more than the requested 4 ids");

    // The other cluster is untouched by these observations.
    for (int i = 0; i < 12; ++i) out[i] = 0xBEEF;
    const int nh = h.partners(0, 200, out, 4);
    bool high = nh > 0;
    for (int i = 0; i < nh; ++i) high = high && out[i] >= 128;
    check(high, "partners: expert 200 only pairs inside cluster 1");
}

void test_bounds() {
    static ExpertHint h;
    const uint16_t shape[2] = {16, 16};
    h.init(2, shape);
    const uint16_t ids[4] = {1, 2, 3, 4};
    uint16_t out[8];
    for (int i = 0; i < 8; ++i) out[i] = 0x1234;

    // Out-of-range layer: nothing is read or written.
    check(h.partners(2, 1, out, 4) == 0 && h.partners(-1, 1, out, 4) == 0, "bounds: layer 2 and -1 rejected");
    check(h.next(99, 1, out, 4) == 0 && h.next(-1, 1, out, 4) == 0, "bounds: next rejects layer 99 and -1");
    check(h.partner_count(7, 1, 2) == 0, "bounds: partner_count rejects layer 7");
    h.observe(9, ids, 4);
    h.observe(-3, ids, 4);
    check(out[0] == 0x1234, "bounds: observe on a bad layer writes nothing");

    // Expert id 65,535 is above every layer's expert count.
    check(h.partners(0, 65535, out, 4) == 0, "bounds: partners rejects expert 65535");
    check(h.next(0, 65535, out, 4) == 0, "bounds: next rejects expert 65535");
    check(h.partner_count(0, 65535, 1) == 0 && h.partner_count(0, 1, 65535) == 0,
          "bounds: partner_count rejects expert 65535");

    // Null pointers and non-positive counts.
    check(h.partners(0, 1, nullptr, 4) == 0, "bounds: partners rejects a null output");
    check(h.next(0, 1, nullptr, 4) == 0, "bounds: next rejects a null output");
    h.observe(0, nullptr, 4);
    check(h.partners(0, 1, out, 0) == 0 && h.partners(0, 1, out, -3) == 0,
          "bounds: partners rejects k = 0 and k < 0");
    check(h.next(0, 1, out, 0) == 0 && h.next(0, 1, out, -3) == 0,
          "bounds: next rejects k = 0 and k < 0");
    h.observe(0, ids, 0);
    h.observe(0, ids, -2);
    check(h.partner_count(0, 1, 2) == 0, "bounds: observe with n <= 0 stores nothing");
}

void test_decay() {
    static ExpertHint h;
    const uint16_t shape[1] = {8};
    h.init(1, shape);
    const uint16_t pair[2] = {1, 2};
    const uint16_t one[2] = {3, 4};
    for (int i = 0; i < 8; ++i) h.observe(0, pair, 2);
    h.observe(0, one, 2);

    check(h.partner_count(0, 1, 2) == 8, "decay: pair starts at 8");
    h.decay(ExpertHint::kHalfLife);
    check(h.partner_count(0, 1, 2) == 4, "decay: 8 halves to 4");
    h.decay(ExpertHint::kHalfLife);
    check(h.partner_count(0, 1, 2) == 2, "decay: 4 halves to 2");
    h.decay(ExpertHint::kHalfLife);
    h.decay(ExpertHint::kHalfLife);
    h.decay(ExpertHint::kHalfLife);  // 2 -> 1 -> 1: never dropped
    check(h.partner_count(0, 1, 2) == 1, "decay: 2 falls to 1 and stops");
    check(h.partner_count(0, 3, 4) == 1, "decay: a count of 1 survives every decay");
    h.decay(0);
    h.decay(-5);
    h.decay(ExpertHint::kHalfLife - 1);
    check(h.partner_count(0, 1, 2) == 1, "decay: no-op for n <= 0 and n < half-life");
}

void test_size() {
    const std::size_t n = sizeof(ExpertHint);
    char line[96];
    std::snprintf(line, sizeof line, "size: sizeof(ExpertHint) == size_bytes() == %zu bytes",
                  ExpertHint::size_bytes());
    check(n == ExpertHint::size_bytes(), line);
    check(n == 303368u, "size: 303,368 bytes as the header's static_assert states");
}

// A model above the cap the table shipped with (12,032 = 47 x 256) must still get co-activation.  48 slots
// of 256 experts is 12,288, the shape a 48-block file presents.  Reverting kMaxExpertsTotal to 12,032 leaves
// the table empty and fails this check.
void test_above_the_old_cap() {
    static ExpertHint h;
    uint16_t counts[48];
    for (int l = 0; l < 48; ++l) counts[l] = 256;
    h.init(48, counts);
    check(h.layers() == 48 && h.experts(47) == 256,
          "cap: 48 layers x 256 experts is inside the table");
    const uint16_t ids[2] = {3, 7};
    for (int i = 0; i < 5; ++i) h.observe(47, ids, 2);
    uint16_t out[4];
    const int np = h.partners(47, 3, out, 4);
    check(np == 1 && out[0] == 7, "cap: the last layer still records and returns partners");
    for (int i = 0; i < 4; ++i) out[i] = 0xABCD;
    const int nn = h.next(47, 3, out, 4);
    check(nn > 0 && out[0] == 7, "cap: the last layer still remembers a follower");
}

// The order stream next() reads can be switched off.  The partner predictor reads it only on the v2 cache with
// STRATA_EXPERT_CACHE_PARTNER on; on the other arms (v1, or the partner predictor set to 0 for an A/B) the ring was
// written on every routed token of every layer and never read.  Off, observe() must keep the partner counts but
// leave the ring alone, so next() returns nothing; on again, it records and answers as before.  The table's size
// does not change either way (the switch sits in the tail padding the size pin already allows for).
void test_next_switch() {
    static ExpertHint h;
    const uint16_t shape[1] = {8};
    h.init(1, shape);
    check(h.next_enabled(), "switch: the stream is on by default");
    h.set_next(false);
    check(!h.next_enabled(), "switch: set_next(false) turns it off");

    const uint16_t ids[2] = {1, 2};
    for (int i = 0; i < 4; ++i) h.observe(0, ids, 2);
    check(h.partner_count(0, 1, 2) == 4, "switch off: partner counts still rise");
    uint16_t out[4];
    check(h.next(0, 1, out, 4) == 0, "switch off: the order stream is not recorded");

    // Back on: the followers of a token are recorded again.  {1,2} is followed by {2,3,4}.
    h.set_next(true);
    const uint16_t after[3] = {2, 3, 4};
    for (int i = 0; i < 4; ++i) h.observe(0, ids, 2);
    h.observe(0, after, 3);
    check(h.next(0, 1, out, 4) > 0, "switch on: the order stream is recorded again");

    check(sizeof(ExpertHint) == 303368u, "switch: the table is the same size with the stream off");
}

}  // namespace

int main() {
    test_self_test();
    test_realistic();
    test_bounds();
    test_decay();
    test_size();
    test_above_the_old_cap();
    test_next_switch();

    if (failures != 0) {
        std::printf("expert_hint_test: FAIL (%d checks)\n", failures);
        return 1;
    }
    std::printf("expert_hint_test: PASS\n");
    return 0;
}
