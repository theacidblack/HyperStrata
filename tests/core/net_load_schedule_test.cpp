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

    // 10. The transfer model: cost is monotone in bytes and scales with the lane.
    {
        hyper::net_load::Link link;
        link.h2d_bps = 2.0e9;   // 2 GB/s
        link.d2h_bps = 1.0e9;
        link.nvme_bps = 0.0;    // unmeasured: modelled as free
        const double one = hyper::net_load::cost_ms(1000000, hyper::net_load::Direction::H2d, link);
        const double two = hyper::net_load::cost_ms(2000000, hyper::net_load::Direction::H2d, link);
        check(two > one, "twice the bytes costs more");
        check_near(two, 2.0 * one, 1e-12, "twice the bytes costs twice the time");
        check_near(one, 0.5, 1e-12, "1 MB at 2 GB/s is 0.5 ms");
        const double back = hyper::net_load::cost_ms(1000000, hyper::net_load::Direction::D2h, link);
        check_near(back, 1.0, 1e-12, "the slower D2H lane costs more");
        check_near(hyper::net_load::cost_ms(1000000, hyper::net_load::Direction::Nvme, link), 0.0,
                   1e-12, "an unmeasured lane costs zero, not infinity");
    }

    // 11. Caps: experts 4 layers, KV 2, drafter 1; a copy beyond its cap is refused.
    {
        Scheduler s(1000.0);
        hyper::net_load::Link link;
        link.h2d_bps = 1.0e9;
        link.nvme_bps = 1.0e9;
        s.calibrate(link, 1.0);  // one layer is 1 ms, so a ms deadline is a layer of lead
        check_eq(Scheduler::cap(TransferClass::Mandatory), 4, "expert cap is 4 layers");
        check_eq(Scheduler::cap(TransferClass::Warm), 2, "KV cap is 2 layers");
        check_eq(Scheduler::cap(TransferClass::Guess), 1, "drafter cap is 1 layer");

        const hyper::net_load::AddResult m_ok =
            s.add_checked(make(0, TransferClass::Mandatory, 0, 4.0), 0.0);
        const hyper::net_load::AddResult m_cap =
            s.add_checked(make(1, TransferClass::Mandatory, 0, 5.0), 0.0);
        const hyper::net_load::AddResult w_ok =
            s.add_checked(make(2, TransferClass::Warm, 0, 2.0), 0.0);
        const hyper::net_load::AddResult w_cap =
            s.add_checked(make(3, TransferClass::Warm, 0, 3.0), 0.0);
        const hyper::net_load::AddResult g_ok =
            s.add_checked(make(4, TransferClass::Guess, 0, 1.0), 0.0);
        const hyper::net_load::AddResult g_cap =
            s.add_checked(make(5, TransferClass::Guess, 0, 2.0), 0.0);
        check(m_ok == hyper::net_load::AddResult::Issued, "a mandatory inside 4 layers is issued");
        check(w_ok == hyper::net_load::AddResult::Issued, "a warm inside 2 layers is issued");
        check(g_ok == hyper::net_load::AddResult::Issued, "a guess inside 1 layer is issued");
        check(m_cap == hyper::net_load::AddResult::DroppedCap, "an expert past 4 layers is capped");
        check(w_cap == hyper::net_load::AddResult::DroppedCap, "a KV past 2 layers is capped");
        check(g_cap == hyper::net_load::AddResult::DroppedCap, "a drafter past 1 layer is capped");
        check_eq(s.stats().dropped_cap, 3, "the three capped copies are counted");
        check_eq(s.size(), 3, "only the three inside their caps joined the window");
    }

    // 12. A transfer that cannot meet its deadline is not issued.
    {
        Scheduler s(1000.0);
        hyper::net_load::Link link;
        link.h2d_bps = 1000.0;  // 1000 bytes a second: 1 byte is 1 ms
        link.nvme_bps = 1000.0;
        s.calibrate(link, 10.0);
        const hyper::net_load::AddResult late =
            s.add_checked(make(0, TransferClass::Mandatory, 100, 5.0), 0.0);
        const hyper::net_load::AddResult fits =
            s.add_checked(make(1, TransferClass::Mandatory, 5, 5.0), 0.0);
        check(late == hyper::net_load::AddResult::DroppedLate, "100 ms of copy against a 5 ms deadline is late");
        check(fits == hyper::net_load::AddResult::Issued, "5 ms of copy against a 5 ms deadline is issued");
        check_eq(s.stats().dropped, 1, "the late copy is counted dropped");
        check_eq(s.size(), 1, "the late copy never joined the window");
    }

    // 13. Calibration changes the predicted distance.
    {
        Scheduler s(1000.0);  // constructor models 1e6 B/s
        const unsigned long long bytes = 1ull << 20;
        const double before_ms = s.predict_ms(bytes, hyper::net_load::Direction::H2d);
        const int before_layers = s.predict_layers(bytes, hyper::net_load::Direction::H2d);
        hyper::net_load::Link fast;
        fast.h2d_bps = 4.0e6;  // four times faster
        s.calibrate(fast, 0.5);
        const double after_ms = s.predict_ms(bytes, hyper::net_load::Direction::H2d);
        const int after_layers = s.predict_layers(bytes, hyper::net_load::Direction::H2d);
        check(after_ms < before_ms, "a faster measured lane predicts fewer ms");
        check_near(after_ms, before_ms / 4.0, 1e-12, "4x the bandwidth is a quarter of the time");
        check(after_layers < before_layers, "a faster lane predicts fewer layers of lead");
    }

    // 14. Back-pressure rises with the late ratio and falls to zero with none.
    {
        Scheduler s(1000.0);
        hyper::net_load::Link fast;
        fast.h2d_bps = 1.0e9;
        fast.nvme_bps = 1.0e9;
        s.calibrate(fast, 1.0);
        check_near(s.late_feedback(), 0.0, 1e-12, "no attempts is no pressure");

        s.add_checked(make(0, TransferClass::Mandatory, 0, 0.5), 0.0);   // issued
        s.add_checked(make(1, TransferClass::Mandatory, 1000000000ull, 0.5), 0.0);  // late
        check_near(s.late_feedback(), 0.5, 1e-12, "one of two late is 0.5 pressure");

        s.reset();
        check_near(s.late_feedback(), 0.0, 1e-12, "reset clears the pressure");

        s.add_checked(make(0, TransferClass::Mandatory, 1000000000ull, 0.5), 0.0);
        s.add_checked(make(1, TransferClass::Mandatory, 1000000000ull, 0.5), 0.0);
        check_near(s.late_feedback(), 1.0, 1e-12, "all late is full pressure");
    }

    // 15. EWMA: the prefetch distance does not retune before 256 tokens.
    {
        Scheduler s(1000.0);
        hyper::net_load::Link link;
        link.h2d_bps = 2.0e6;
        s.calibrate(link, 0.5);
        s.set_prefetch_bytes(1ull << 20);
        check(s.retune(0), "the first retune always derives");
        const double first = s.prefetch_layers();
        check(first > 0.0, "the first retune sets a distance");
        check(!s.retune(255), "255 tokens is inside the window");
        check_near(s.prefetch_layers(), first, 0.0, "no retune inside 256 tokens");
        // A faster lane would change the sample; it must not change anything yet.
        link.h2d_bps = 4.0e6;
        s.calibrate(link, 0.5);
        check(!s.retune(255), "still inside 256 tokens after calibration");
        check_near(s.prefetch_layers(), first, 0.0, "the EWMA is unchanged before the cadence");
        check(s.retune(256), "at least 256 tokens later re-derives");
        check(s.prefetch_layers() < first, "the faster sample pulls the EWMA down");
    }

    // 16. Transactional window: commit keeps, abort leaves stats unchanged.
    {
        Scheduler s(1000.0);
        hyper::net_load::Link fast;
        fast.h2d_bps = 1.0e9;
        s.calibrate(fast, 1.0);
        s.add_checked(make(0, TransferClass::Mandatory, 100, 3.0), 0.0);
        const int size_before = s.size();
        const int issued_before = s.stats().issued;
        const int dropped_before = s.stats().dropped;

        s.begin_window(0.0);
        s.add_checked(make(1, TransferClass::Guess, 1000000000ull, 10.0), 0.0);
        s.plan(0.0);
        s.abort();
        check_eq(s.size(), size_before, "abort restores the transfer count");
        check_eq(s.stats().issued, issued_before, "abort restores the issued count");
        check_eq(s.stats().dropped, dropped_before, "abort restores the dropped count");
        check(!s.window_open(), "abort closes the window");

        s.begin_window(0.0);
        s.add_checked(make(2, TransferClass::Mandatory, 100, 3.0), 0.0);
        s.commit();
        check_eq(s.size(), size_before + 1, "commit keeps the added transfer");
        check(!s.window_open(), "commit closes the window");
    }

    return hyper::test::report("net_load_schedule_test");
}
