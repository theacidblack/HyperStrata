// tests/core/activation_test.cpp - the activation matrices the brain matches requests with.
//
// The matrices are pure arithmetic: no clock, no random, no CUDA, no model.  This test pins the laws the
// engine wiring will rely on:
//
//   1. build_signature yields a unit-length vector; identical vectors have cosine 1, orthogonal 0;
//   2. a request close enough to a stored one replaces it instead of growing the matrix;
//   3. a full matrix evicts the least useful slot, keeping the best outcome;
//   4. the iteration matrix fires on a repeated signature and not on distinct ones;
//   5. a request match returns the stored outcome, or null under the threshold;
//   6. the same stream of calls gives the same matrix twice (determinism).
#include "experts/brain/activation.hpp"

#include "../lib/check.hpp"

namespace {

using hyper::test::check;
using hyper::test::check_near;
using hyper::expert_brain::build_signature;
using hyper::expert_brain::IterationMatrix;
using hyper::expert_brain::Matrix;
using hyper::expert_brain::Outcome;
using hyper::expert_brain::RequestMatrix;
using hyper::expert_brain::RoutedHit;
using hyper::expert_brain::Signature;

// A unit basis vector: two of these are orthogonal, and one against itself is 1.
Signature basis(int i) {
    Signature s;
    s.v[i % Signature::kDims] = 1.f;
    return s;
}

// Close to basis(0) but not identical: cosine about 0.99, above the 0.97 replace threshold.
Signature near_zero() {
    Signature s;
    s.v[0] = 0.99f;
    s.v[1] = 0.14f;
    s.normalize();
    return s;
}

// 1. Unit length and the two exact cosines.
void test_signature_geometry() {
    const RoutedHit hits[] = {
        {0, 7, 0.9f}, {0, 12, 0.5f}, {3, 200, 0.7f}, {40, 1, 0.6f},
    };
    const Signature s = build_signature(hits, 4);
    check_near((double) s.norm(), 1.0, 1e-5, "built signature is unit length");

    check_near((double) s.cosine(s), 1.0, 1e-6, "identical signature cosine is 1");
    check_near((double) basis(0).cosine(basis(1)), 0.0, 1e-6, "orthogonal signature cosine is 0");
    check_near((double) Signature().cosine(s), 0.0, 1e-6, "zero vector matches nothing");
}

// 2. A close request replaces its nearest slot; a distinct one inserts.
void test_replace_at_threshold() {
    Matrix m(4);
    Outcome a;
    a.hit_rate = 0.80f;
    a.decode_tps = 50.f;
    m.add(basis(0), a);
    check_near(1.0, (double) m.size(), 0.0, "one slot after first add");

    Outcome b;
    b.hit_rate = 0.90f;
    b.decode_tps = 55.f;
    m.add(near_zero(), b);
    check_near(1.0, (double) m.size(), 0.0, "close add replaces, not inserts");
    const Outcome* got = m.match(basis(0));
    check(got != nullptr && got->hit_rate == 0.90f, "replaced outcome is the newer one");

    m.add(basis(1), a);
    check_near(2.0, (double) m.size(), 0.0, "distinct add inserts a new slot");
}

// 3. Full matrix evicts the least useful slot and keeps the best outcome.
void test_eviction_keeps_best() {
    Matrix m(3);
    Outcome low;
    low.hit_rate = 0.40f;
    Outcome mid;
    mid.hit_rate = 0.60f;
    Outcome high;
    high.hit_rate = 0.95f;
    m.add(basis(0), low);
    m.add(basis(1), mid);
    m.add(basis(2), high);
    check_near(3.0, (double) m.size(), 0.0, "matrix is full");

    Outcome fresh;
    fresh.hit_rate = 0.70f;
    m.add(basis(3), fresh);
    check_near(3.0, (double) m.size(), 0.0, "still three slots after eviction");

    const Outcome* best = m.match(basis(2));
    check(best != nullptr && best->hit_rate == 0.95f, "best outcome survived eviction");
    const Outcome* gone = m.match(basis(0));
    check(gone == nullptr, "least useful outcome was evicted");
}

// 4. Iteration loop detection.
void test_iteration_loop() {
    IterationMatrix it(8);
    it.push(basis(0));
    it.push(basis(0));
    check(it.is_loop(), "a repeated signature is a loop");
    check_near(1.0, (double) it.repeat_score(), 1e-6, "repeat score of an exact repeat is 1");

    IterationMatrix distinct(8);
    distinct.push(basis(0));
    distinct.push(basis(1));
    distinct.push(basis(2));
    check(!distinct.is_loop(), "distinct signatures are not a loop");

    IterationMatrix pattern(8);
    pattern.push(basis(0));
    pattern.push(basis(1));
    pattern.push(basis(0));
    pattern.push(basis(1));
    check(pattern.is_loop(), "an alternating repeat is a loop");
}

// 5. Request match returns the stored outcome or null.
void test_request_expect() {
    RequestMatrix rm;
    Outcome o;
    o.hit_rate = 0.75f;
    o.decode_tps = 48.f;
    rm.remember(basis(0), o);

    const Outcome* hit = rm.expect(near_zero());
    check(hit != nullptr && hit->hit_rate == 0.75f && hit->decode_tps == 48.f,
          "expect returns the stored outcome");
    check(rm.expect(basis(1)) == nullptr, "expect is null under the threshold");
}

// 6. Determinism: the same stream twice gives the same matrix.
void test_determinism() {
    Outcome outs[5];
    for (int i = 0; i < 5; ++i) {
        outs[i].hit_rate = 0.5f + 0.1f * (float) i;
        outs[i].decode_tps = 40.f + 5.f * (float) i;
    }
    Signature stream[5] = {basis(0), near_zero(), basis(1), basis(2), basis(0)};

    Matrix a(4);
    Matrix b(4);
    for (int i = 0; i < 5; ++i) {
        a.add(stream[i], outs[i]);
        b.add(stream[i], outs[i]);
    }
    check_near((double) a.size(), (double) b.size(), 0.0, "same size on both runs");
    for (int i = 0; i < 5; ++i) {
        const Outcome* oa = a.match(stream[i]);
        const Outcome* ob = b.match(stream[i]);
        check((oa == nullptr) == (ob == nullptr), "same match presence on both runs");
        if (oa != nullptr && ob != nullptr) {
            check(oa->hit_rate == ob->hit_rate && oa->decode_tps == ob->decode_tps,
                  "same outcome on both runs");
        }
    }
}

}  // namespace

int main() {
    test_signature_geometry();
    test_replace_at_threshold();
    test_eviction_keeps_best();
    test_iteration_loop();
    test_request_expect();
    test_determinism();
    return hyper::test::report("activation_test");
}
