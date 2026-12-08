// tests/core/net_load_schedule_test.cpp - the net-load transfer scheduler's laws.
//
// The scheduler decides, once a planning window, which copies are issued, in what
// order, and when each starts and finishes on a modelled single copy lane.  Nine
// laws are pure host arithmetic and need no card and no model:
//
//   1. class order: every Mandatory starts before every Warm, every Warm before
//      every Guess, regardless of deadline;
//   2. within a class, earliest deadline first;
//   3. a guess that cannot meet its deadline, inside the safety reserve, is dropped
//      and counted, and issued + dropped == size();
//   4. a warm that finishes late is still issued and counted late;
//   5. a mandatory never drops, and its overrun is added to exposed_ms;
//   6. one lane: a transfer never starts before the previous one finished;
//   7. plan() returns the window-clear time, the last done_ms;
//   8. the same input plans bit for bit the same;
//   9. doubling the bandwidth halves a fixed-size mandatory copy's duration.
#include "runtime/net_load/schedule.hpp"

#include "../lib/check.hpp"

#include <cmath>
#include <cstdio>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_near;
using hyper::net_load::TransferClass;
using hyper::net_load::Scheduler;
using hyper::net_load::Transfer;

Transfer make(int id, TransferClass cls, unsigned long long size, double deadline) {
    Transfer t;
    t.id = id;
    t.cls = cls;
    t.size = size;
    t.deadline_ms = deadline;
    t.ready_ms = 0.0;
    return t;
}

}  // namespace

int main() {
    std::printf("net_load_schedule_test\n");

    const double kBandwidth = 1000.0;  // bytes a millisecond

    // 1. Three mandatory and two guesses: every mandatory starts before any guess.
    {
        Scheduler s(kBandwidth);
        const int m0 = s.add(make(0, TransferClass::Mandatory, 1000, 100.0));
        const int g0 = s.add(make(1, TransferClass::Guess, 1000, 5.0));   // earlier deadline
        const int m1 = s.add(make(2, TransferClass::Mandatory, 1000, 200.0));
        const int g1 = s.add(make(3, TransferClass::Guess, 1000, 6.0));
        const int m2 = s.add(make(4, TransferClass::Mandatory, 1000, 300.0));
        check_eq(s.size(), 5, "five transfers added");
        s.plan(0.0);
        check(s.at(m0).issued && s.at(m1).issued && s.at(m2).issued, "every mandatory is issued");
        check(s.at(g0).issued && s.at(g1).issued, "a guess that fits is issued");
        check(s.at(m0).start_ms < s.at(g0).start_ms, "mandatory 0 starts before guess 0");
        check(s.at(m1).start_ms < s.at(g0).start_ms, "mandatory 1 starts before guess 0");
        check(s.at(m2).start_ms < s.at(g0).start_ms, "mandatory 2 starts before guess 0");
        check(s.at(m2).done_ms <= s.at(g0).start_ms, "all mandatory finish before a guess starts");
        check(s.at(g0).start_ms <= s.at(g1).start_ms, "guess 0 runs before guess 1 (earlier deadline)");
    }

    // 2. Within mandatory, earliest deadline first.
    {
        Scheduler s(kBandwidth);
        const int late = s.add(make(0, TransferClass::Mandatory, 1000, 50.0));
        const int early = s.add(make(1, TransferClass::Mandatory, 1000, 10.0));
        s.plan(0.0);
        check(s.at(early).start_ms < s.at(late).start_ms, "the nearer deadline starts first");
        check_near(s.at(early).start_ms, 0.0, 1e-12, "the first mandatory starts at now");

        // And a warm after two mandatory, before any guess.
        Scheduler w(kBandwidth);
        const int wm = w.add(make(0, TransferClass::Mandatory, 1000, 100.0));
        const int ww = w.add(make(1, TransferClass::Warm, 1000, 0.5));  // far earlier deadline
        const int wg = w.add(make(2, TransferClass::Guess, 100, 0.25));
        w.plan(0.0);
        check(w.at(wm).start_ms < w.at(ww).start_ms, "mandatory runs before an earlier warm");
        check(w.at(ww).start_ms < w.at(wg).start_ms, "warm runs before an earlier guess");
    }

    // 3. A guess that cannot make its deadline is dropped and counted.
    {
        Scheduler s(kBandwidth);  // 1 byte a microsecond
        // 9000 bytes: 9 ms of copy, deadline 5 ms.  Safe reserve only makes it worse.
        const int doomed = s.add(make(0, TransferClass::Guess, 9000, 5.0));
        const int fit = s.add(make(1, TransferClass::Guess, 1000, 50.0));
        const int keep = s.add(make(2, TransferClass::Mandatory, 1000, 100.0));
        s.plan(0.0);
        check(!s.at(doomed).issued && s.at(doomed).dropped, "an impossible guess is dropped, not issued");
        check(s.at(fit).issued && !s.at(fit).dropped, "a guess that fits is issued");
        check(s.at(keep).issued, "a mandatory is never dropped");
        check_eq(s.stats().dropped, 1, "the dropped guess is counted");
        check_eq(s.stats().issued + s.stats().dropped, s.size(), "issued + dropped == size");
    }

    // 4. A warm that finishes late is issued and counted late.
    {
        Scheduler s(kBandwidth);
        // 5000 bytes -> 5 ms, deadline 2 ms, so it finishes at 5 and is 3 ms late.
        const int w = s.add(make(0, TransferClass::Warm, 5000, 2.0));
        s.plan(0.0);
        check(s.at(w).issued, "a late warm is still issued");
        check(!s.at(w).dropped, "a late warm is not dropped");
        check_eq(s.stats().late, 1, "the late warm is counted late");
        check_near(s.at(w).done_ms, 5.0, 1e-12, "the warm finishes at 5 ms");
        check_near(s.at(w).done_ms - s.at(w).deadline_ms, 3.0, 1e-12, "it is 3 ms past its deadline");
    }

    // 5. A mandatory overrun adds the right exposed_ms.
    {
        Scheduler s(kBandwidth);
        // 2000 bytes at 1000 B/ms is 2 ms; deadline 1 ms at now 0 -> done 2.0,
        // exposed 1.0.
        const int m = s.add(make(0, TransferClass::Mandatory, 2000, 1.0));
        s.plan(0.0);
        check_near(s.at(m).done_ms, 2.0, 1e-12, "the mandatory finishes at 2 ms");
        check_near(s.stats().exposed_ms, 1.0, 1e-12, "the overrun is the exposed ms");
        check_eq(s.stats().late, 0, "a mandatory overrun is not counted late");
    }

    // 6. No overlap: sorted by start, each transfer begins at or past the previous
    // one's done.
    {
        Scheduler s(kBandwidth);
        s.add(make(0, TransferClass::Guess, 500, 1000.0));
        s.add(make(1, TransferClass::Mandatory, 1500, 100.0));
        s.add(make(2, TransferClass::Warm, 800, 500.0));
        s.add(make(3, TransferClass::Mandatory, 200, 300.0));
        s.add(make(4, TransferClass::Guess, 300, 800.0));
        s.plan(0.0);

        int idx[5];
        int n = 0;
        for (int i = 0; i < s.size(); ++i) {
            if (s.at(i).issued) idx[n++] = i;
        }
        // Insertion order of issued copies is not lane order; sort by start_ms.
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (s.at(idx[j]).start_ms < s.at(idx[i]).start_ms) {
                    const int t = idx[i];
                    idx[i] = idx[j];
                    idx[j] = t;
                }
            }
        }
        bool serial = true;
        double running = -1.0;
        for (int i = 0; i < n; ++i) {
            const Transfer& t = s.at(idx[i]);
            if (!(t.start_ms < t.done_ms)) serial = false;
            if (running >= 0.0 && t.start_ms < running - 1e-12) serial = false;
            running = t.done_ms;
        }
        check(serial, "issued copies never overlap on the lane");
        check_eq(n, 5, "every copy in this window fits and is issued");
    }

    // 7. plan() returns the window-clear time, the last done_ms.
    {
        Scheduler s(kBandwidth);
        s.add(make(0, TransferClass::Mandatory, 1000, 100.0));
        s.add(make(1, TransferClass::Mandatory, 2000, 200.0));
        s.add(make(2, TransferClass::Guess, 4000, 400.0));
        const double cleared = s.plan(0.0);
        double last = 0.0;
        for (int i = 0; i < s.size(); ++i) {
            if (s.at(i).issued && s.at(i).done_ms > last) last = s.at(i).done_ms;
        }
        check_near(cleared, last, 1e-12, "plan returns the last done_ms");
        check_near(cleared, 7.0, 1e-12, "1 + 2 ms of mandatory, then a 4 ms guess");

        // An empty window is clear at now.
        Scheduler e(kBandwidth);
        check_near(e.plan(12.5), 12.5, 1e-12, "an empty plan is clear at now");
    }

    // 8. Determinism: the same input plans the same, field for field.
    {
        Scheduler a(kBandwidth);
        Scheduler b(kBandwidth);
        for (int i = 0; i < 24; ++i) {
            TransferClass c = static_cast<TransferClass>(i % 3);
            Transfer t = make(i, c, 200ull * static_cast<unsigned long long>(i + 1),
                              20.0 + static_cast<double>((i * 7) % 11));
            a.add(t);
            b.add(t);
        }
        const double ca = a.plan(0.0);
        const double cb = b.plan(0.0);
        const double ca2 = a.plan(0.0);
        check_near(ca, cb, 0.0, "two schedulers clear at the same time");
        check_near(ca, ca2, 0.0, "replanning clears at the same time");
        bool same = true;
        for (int i = 0; i < a.size(); ++i) {
            const Transfer& x = a.at(i);
            const Transfer& y = b.at(i);
            if (x.start_ms != y.start_ms || x.done_ms != y.done_ms) same = false;
            if (x.issued != y.issued || x.dropped != y.dropped) same = false;
        }
        check(same, "every planned field is identical");
        check(a.stats().issued == b.stats().issued, "the issued count matches");
        check(a.stats().dropped == b.stats().dropped, "the dropped count matches");
        check(a.stats().bytes == b.stats().bytes, "the byte total matches");

        // Ties break by insertion order: two identical mandatory copies keep order.
        Scheduler t(kBandwidth);
        const int first = t.add(make(10, TransferClass::Mandatory, 1000, 5.0));
        const int second = t.add(make(20, TransferClass::Mandatory, 1000, 5.0));
        t.plan(0.0);
        check(t.at(first).start_ms < t.at(second).start_ms, "a deadline tie keeps insertion order");
    }

    // 9. Doubling the bandwidth halves a fixed-size mandatory's duration.
    {
        Scheduler slow(1000.0);
        Scheduler fast(2000.0);
        const int sm = slow.add(make(0, TransferClass::Mandatory, 4000, 100.0));
        const int fm = fast.add(make(0, TransferClass::Mandatory, 4000, 100.0));
        slow.plan(0.0);
        fast.plan(0.0);
        check_near(slow.at(sm).done_ms, 4.0, 1e-12, "4 ms at 1000 B/ms");
        check_near(fast.at(fm).done_ms, 2.0, 1e-12, "2 ms at 2000 B/ms");
        check_near(slow.at(sm).done_ms, 2.0 * fast.at(fm).done_ms, 1e-12, "double the bandwidth, half the time");

        // set_bandwidth moves the same law at runtime.
        Scheduler s(1000.0);
        const int i = s.add(make(0, TransferClass::Mandatory, 4000, 100.0));
        s.plan(0.0);
        check_near(s.at(i).done_ms, 4.0, 1e-12, "the first plan uses 1000 B/ms");
        s.set_bandwidth(4000.0);
        s.plan(0.0);
        check_near(s.at(i).done_ms, 1.0, 1e-12, "the next plan uses 4000 B/ms");
    }

    // stats().bytes sums the issued transfers only, and reset() clears the window.
    {
        Scheduler s(kBandwidth);
        s.add(make(0, TransferClass::Mandatory, 500, 100.0));
        const int doomed = s.add(make(1, TransferClass::Guess, 9000, 5.0));
        s.add(make(2, TransferClass::Warm, 300, 100.0));
        s.plan(0.0);
        check_eq((long long) s.stats().bytes, 800, "bytes sums only the issued copies");
        check(s.at(doomed).dropped, "the doomed guess is the one dropped");
        s.reset();
        check_eq(s.size(), 0, "reset clears the transfers");
        check_eq(s.stats().issued, 0, "reset clears the counters");
    }

    return hyper::test::report("net_load_schedule_test");
}
