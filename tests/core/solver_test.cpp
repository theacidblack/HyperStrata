// tests/core/solver_test.cpp - the placement solver: one answer per machine.
//
// What must hold: the 4/6/8/12/24 GB ladder puts the expert pool in RAM and the KV
// in host on the two smallest cards, KV partly in VRAM at 8 GB, and both KV and the
// experts resident at 24 GB; a floor that fits nowhere is reported unfit with the
// tier and the shortfall named; a per-step class is never parked on NVMe; the 1.25
// safety factor is the boundary of the traffic test; copy_ms_per_step is traffic
// over the lane rate; viable() is false when copies are 80 percent of a step; and
// two solves of one input agree, including after the Placement is copied.
//
// The step is derived, never a caller constant: a card with double the VRAM
// bandwidth predicts about double the compute-bound rate, a streaming card is
// slower than the same card with everything resident, a measured override wins,
// and a zero bandwidth is refused by name rather than yielding infinity.
// No card, no Engine, no model, no clock.  Every ladder number is PREDICTED
// arithmetic on the structs, not a measured speed.
#include "runtime/net_load/solver.hpp"

#include "../lib/check.hpp"

#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_has;
using hyper::test::check_near;
using hyper::net_load::ClassId;
using hyper::net_load::ClassNeed;
using hyper::net_load::Machine;
using hyper::net_load::ModelWork;
using hyper::net_load::Place;
using hyper::net_load::Placement;
using hyper::net_load::Tier;

constexpr unsigned long long kG = 1000000000ull;
constexpr double kMib = 1048576.0;
constexpr double kGib = 1073741824.0;

// The model's real read set, the numbers from MODEL.md: dense 1.9 GiB, 8 routed
// experts a layer of about 1.8 MiB each, 40 MoE layers, PLE about 44 KiB a token.
ModelWork qwen4_work() {
    ModelWork w;
    w.dense_bytes = 1.9 * kGib;
    w.expert_bytes_per_layer = 8.0 * 1.8 * kMib;
    w.moe_layers = 40;
    w.ple_bytes_per_token = 44.0 * 1024.0;
    w.active_bytes_per_token =
        w.dense_bytes + w.expert_bytes_per_layer * w.moe_layers + w.ple_bytes_per_token;
    return w;
}

// The reference rig's lanes, rounded: device bandwidth and PCIe, host RAM, disk.
// vram_bps is the card's own bandwidth; the caller passes the one it models.
Machine rig(double usable_vram_gb, double vram_bps) {
    Machine m;
    m.vram_bytes = static_cast<unsigned long long>(usable_vram_gb * 1e9);
    m.ram_bytes = 32ull * kG;
    m.nvme_bytes = 500ull * kG;
    m.vram_bps = vram_bps;
    m.pcie_bps = 12.0e9;
    m.ram_bps = 60.0e9;
    m.nvme_bps = 5.0e9;
    m.cores = 8;
    return m;
}

// A q4_0 131k need set for Qwen4-35B-A3B.  The expert floor is the resident arena
// the hot set needs; the KV floor is the 131072 x 3168-byte q4_0 cache.
int qwen4_needs(ClassNeed* needs) {
    ClassNeed dense;
    dense.id = ClassId::Dense;
    dense.total_bytes = 3ull * kG;
    dense.min_bytes = 3ull * kG;
    dense.reads_per_step = 1.0;
    dense.bytes_per_read = 3.0e9;
    dense.priority = 100;

    ClassNeed experts;
    experts.id = ClassId::RoutedExpert;
    experts.total_bytes = 16ull * kG;
    experts.min_bytes = 1800ull * 1000000ull;   // 1.8 GB hot arena
    experts.reads_per_step = 8.0;
    experts.bytes_per_read = 2.0e6;             // one expert a read
    experts.priority = 90;

    ClassNeed kv;
    kv.id = ClassId::KvMain;
    kv.total_bytes = 1500ull * 1000000ull;      // 1.5 GB arena
    kv.min_bytes = 415ull * 1000000ull;         // the 131k q4_0 cache
    kv.reads_per_step = 1.0;
    kv.bytes_per_read = 6.5e6;                  // the QSA selection a step
    kv.priority = 80;

    ClassNeed ple;
    ple.id = ClassId::PleCache;
    ple.total_bytes = 500ull * 1000000ull;
    ple.min_bytes = 50ull * 1000000ull;
    ple.reads_per_step = 16.0;
    ple.bytes_per_read = 72.0;
    ple.priority = 10;

    needs[0] = dense;
    needs[1] = experts;
    needs[2] = kv;
    needs[3] = ple;
    return 4;
}

int find(const Placement& p, ClassId id) {
    for (int i = 0; i < p.n; ++i) {
        if (p.places[i].id == id) return i;
    }
    return -1;
}

// A read set that derives a 20 ms compute step at 256 GB/s: 5.12 GB resident.  The
// old constant was 20 ms; the traffic-window tests below need that same window
// without passing a step in.
ModelWork work_20ms() {
    ModelWork w;
    w.dense_bytes = 20.0e-3 * 256.0e9;
    w.active_bytes_per_token = w.dense_bytes;
    return w;
}

}  // namespace

int main() {
    // 1. The ladder.  Usable VRAM after the reserve, for 4/6/8/12/24 GB cards, each
    // with a plausible bandwidth of its own.  The outcomes are the plan's, not a
    // run's.
    {
        const double vram[] = {3.2, 5.0, 6.8, 10.0, 21.0};
        const double bw[] = {112.0e9, 192.0e9, 256.0e9, 504.0e9, 1008.0e9};
        const int cards[] = {4, 6, 8, 12, 24};
        const ModelWork w = qwen4_work();
        for (int k = 0; k < 5; ++k) {
            ClassNeed needs[8];
            const int n = qwen4_needs(needs);
            Tier tiers[8] = {};
            const Machine m = rig(vram[k], bw[k]);
            const Placement p = solve(m, w, needs, n, tiers);

            check(p.n == n, "ladder: one place a class");
            check(p.complete, "ladder: every floor landed");
            check(p.n == n && p.places[0].id == ClassId::Dense, "ladder: class order kept");
            check(viable(p), "ladder: a step is not mostly copies");

            const int ex = find(p, ClassId::RoutedExpert);
            const int kv = find(p, ClassId::KvMain);
            check(ex >= 0 && kv >= 0, "ladder: both classes present");
            if (ex >= 0) {
                check(tiers[ex] == p.places[ex].tier, "ladder: out_tiers says the same");
                check(p.places[ex].fits, "ladder: experts fit somewhere");
            }
            if (kv >= 0) {
                check(tiers[kv] == p.places[kv].tier, "ladder: out_tiers says KV the same");
                check(p.places[kv].fits, "ladder: KV fits somewhere");
            }

            if (cards[k] <= 6) {
                check(ex >= 0 && p.places[ex].tier == Tier::Ram, "ladder: pool in RAM at 4-6 GB");
                check(kv >= 0 && p.places[kv].tier == Tier::Ram, "ladder: KV in host at 4-6 GB");
            }
            if (cards[k] == 8) {
                check(kv >= 0 && p.places[kv].vram_bytes > 0, "ladder: KV reaches VRAM at 8 GB");
                check(kv >= 0 && p.places[kv].vram_bytes < p.places[kv].bytes,
                      "ladder: KV is only partly in VRAM at 8 GB");
            }
            if (cards[k] == 24) {
                check(ex >= 0 && p.places[ex].tier == Tier::Vram, "ladder: experts resident at 24 GB");
                check(ex >= 0 && p.places[ex].vram_bytes == p.places[ex].bytes,
                      "ladder: the expert plan is all VRAM at 24 GB");
                check(kv >= 0 && p.places[kv].tier == Tier::Vram, "ladder: KV in VRAM at 24 GB");
                check(kv >= 0 && p.places[kv].vram_bytes == p.places[kv].bytes,
                      "ladder: the KV plan is all VRAM at 24 GB");
                check(p.copies_ms == 0.0, "ladder: a fully resident card copies nothing");
            }

            const std::string line = ladder_summary(p);
            check_has(line, "PREDICTED", "ladder: the summary is marked predicted");
            check_has(line, "compute ", "ladder: the summary names compute");
            check_has(line, "copies ", "ladder: the summary names copies");
            check_has(line, "t/s", "ladder: the summary names a rate");
        }
    }

    // 2. A floor that fits nowhere keeps its floor in the slowest tier, is unfit,
    // and names the tier and the shortfall in bytes.  The class is not read every
    // step (0.5 reads), so NVMe is a legal fallback for it.
    {
        Machine m;
        m.vram_bytes = kG;
        m.ram_bytes = kG;
        m.nvme_bytes = kG;
        m.vram_bps = 256.0e9;
        m.pcie_bps = 12.0e9;
        m.ram_bps = 60.0e9;
        m.nvme_bps = 5.0e9;

        ClassNeed c;
        c.id = ClassId::Vision;
        c.total_bytes = 2ull * kG;
        c.min_bytes = 2ull * kG;
        c.reads_per_step = 0.5;
        c.bytes_per_read = 1.0e6;

        const Placement p = solve(m, qwen4_work(), &c, 1, nullptr);
        check(p.n == 1, "short: one place");
        check(!p.places[0].fits, "short: the class is unfit");
        check(!p.complete, "short: the placement is incomplete");
        check(p.places[0].tier == Tier::Nvme, "short: it keeps its floor in the slowest tier");
        check(p.places[0].bytes == 2ull * kG, "short: the floor is kept");
        check_has(p.places[0].why, "nvme", "short: why names the tier");
        check_has(p.places[0].why, "short", "short: why names the shortfall");
        check(!viable(p), "short: an unfit class is not viable");
    }

    // 3. A class read every step never lands on NVMe when RAM can hold its floor.
    {
        Machine m;
        m.vram_bytes = 0;
        m.ram_bytes = 4ull * kG;
        m.nvme_bytes = 100ull * kG;
        m.vram_bps = 256.0e9;
        m.pcie_bps = 12.0e9;
        m.ram_bps = 60.0e9;
        m.nvme_bps = 5.0e9;

        ClassNeed c;
        c.id = ClassId::KvMain;
        c.total_bytes = 2ull * kG;
        c.min_bytes = 2ull * kG;
        c.reads_per_step = 4.0;
        c.bytes_per_read = 1.0e6;

        const Placement p = solve(m, qwen4_work(), &c, 1, nullptr);
        check(p.places[0].fits, "step: the per-step class lands");
        check(p.places[0].tier == Tier::Ram, "step: a per-step class is served from RAM");
        check(p.places[0].tier != Tier::Nvme, "step: a per-step class is never on NVMe");
    }

    // 4. The documented exception: only a floor no other tier can hold parks a
    // per-step class on NVMe, and then it is unfit by name.
    {
        Machine m;
        m.vram_bytes = 0;
        m.ram_bytes = kG;
        m.nvme_bytes = 100ull * kG;
        m.vram_bps = 256.0e9;
        m.pcie_bps = 12.0e9;
        m.ram_bps = 60.0e9;
        m.nvme_bps = 5.0e9;

        ClassNeed c;
        c.id = ClassId::KvMain;
        c.total_bytes = 2ull * kG;
        c.min_bytes = 2ull * kG;
        c.reads_per_step = 4.0;
        c.bytes_per_read = 1.0e6;

        const Placement p = solve(m, qwen4_work(), &c, 1, nullptr);
        check(!p.places[0].fits, "forced: the per-step floor does not fit");
        check(p.places[0].tier == Tier::Nvme, "forced: only the floor's fallback uses NVMe");
    }

    // 5. The 1.25 safety factor is the edge of the traffic test on a streamed tier
    // (VRAM is never copy-gated; it is the compute itself).  The window is the
    // model's derived compute step of 20 ms.
    {
        Machine m;
        m.vram_bytes = 0;   // nothing resident, so the class must ride a streamed lane
        m.ram_bytes = 10ull * kG;
        m.nvme_bytes = 100ull * kG;
        m.vram_bps = 256.0e9;
        m.pcie_bps = 12.0e9;
        m.ram_bps = 50.0e9;
        m.nvme_bps = 5.0e9;

        const ModelWork w = work_20ms();

        // Budget is 20 ms * 50 GB/s = 1.0e9 bytes; traffic 7.99e8 needs 9.9875e8
        // and fits, 8.01e8 needs 1.00125e9 and does not.
        ClassNeed fits;
        fits.id = ClassId::Dense;
        fits.total_bytes = kG;
        fits.min_bytes = kG;
        fits.reads_per_step = 799.0;
        fits.bytes_per_read = 1.0e6;

        const Placement a = solve(m, w, &fits, 1, nullptr);
        check(a.places[0].fits, "safety: inside the budget with 1.25 spare fits");

        ClassNeed over = fits;
        over.reads_per_step = 801.0;
        const Placement b = solve(m, w, &over, 1, nullptr);
        check(!b.places[0].fits, "safety: one read past the budget does not fit");
    }

    // 6. copy_ms_per_step is the bytes a step over the lane rate, exactly:
    // 8 reads x 2 MB = 16 MB on a 16 GB/s PCIe lane is 1.0 ms.
    {
        Machine m;
        m.vram_bytes = 0;
        m.ram_bytes = 10ull * kG;
        m.nvme_bytes = 0;
        m.vram_bps = 256.0e9;
        m.pcie_bps = 16.0e9;
        m.ram_bps = 100.0e9;
        m.nvme_bps = 0.0;

        ClassNeed c;
        c.id = ClassId::RoutedExpertRam;
        c.total_bytes = kG;
        c.min_bytes = kG;
        c.reads_per_step = 8.0;
        c.bytes_per_read = 2.0e6;

        const Placement p = solve(m, qwen4_work(), &c, 1, nullptr);
        check(p.places[0].fits, "copy: the class lands in RAM");
        check(p.places[0].tier == Tier::Ram, "copy: the class is in RAM");
        check_near(p.places[0].copy_ms_per_step, 1.0, 1e-9, "copy: 16 MB at 16 GB/s is 1 ms");
        check(viable(p), "copy: one millisecond of copy is viable");
    }

    // 7. viable() is false when the PCIe copies are 80 percent of a step, even
    // when every class fits.
    {
        Machine m;
        m.vram_bytes = 0;
        m.ram_bytes = 10ull * kG;
        m.nvme_bytes = 0;
        m.vram_bps = 256.0e9;
        m.pcie_bps = 1.0e9;      // a starved PCIe lane
        m.ram_bps = 100.0e9;     // host bandwidth is not the problem
        m.nvme_bps = 0.0;

        ClassNeed c;
        c.id = ClassId::KvMain;
        c.total_bytes = kG;
        c.min_bytes = kG;
        c.reads_per_step = 1.0;
        c.bytes_per_read = kG;   // one whole gigabyte a step

        const Placement p = solve(m, work_20ms(), &c, 1, nullptr);
        check(p.places[0].fits, "band: the class still fits RAM");
        check(p.complete, "band: the plan is complete");
        check(!viable(p), "band: 1000 ms of copies is not viable");

        Machine ok = m;
        ok.pcie_bps = 12.0e9;
        ClassNeed light = c;
        light.bytes_per_read = 6.5e6;
        const Placement q = solve(ok, work_20ms(), &light, 1, nullptr);
        check(viable(q), "band: a light copy is viable");
    }

    // 8. Determinism, and a copy of the Placement keeps its why text valid.
    {
        ClassNeed needs[8];
        const int n = qwen4_needs(needs);
        Tier t1[8] = {}, t2[8] = {};
        const Machine m = rig(6.8, 256.0e9);
        const ModelWork w = qwen4_work();
        const Placement a = solve(m, w, needs, n, t1);
        const Placement b = solve(m, w, needs, n, t2);

        check(a.n == b.n, "det: same count");
        check(a.complete == b.complete, "det: same completeness");
        bool same = true;
        for (int i = 0; i < a.n; ++i) {
            if (a.places[i].id != b.places[i].id) same = false;
            if (a.places[i].tier != b.places[i].tier) same = false;
            if (a.places[i].bytes != b.places[i].bytes) same = false;
            if (a.places[i].vram_bytes != b.places[i].vram_bytes) same = false;
            if (a.places[i].ram_bytes != b.places[i].ram_bytes) same = false;
            if (a.places[i].copy_ms_per_step != b.places[i].copy_ms_per_step) same = false;
            if (a.places[i].fits != b.places[i].fits) same = false;
        }
        check(same, "det: two solves of one input agree");
        check_near(a.step_ms, b.step_ms, 0.0, "det: the derived step agrees");
        check(ladder_summary(a) == ladder_summary(b), "det: the summaries agree");

        const Placement copy = a;
        for (int i = 0; i < copy.n; ++i) {
            check_has(std::string(copy.places[i].why), "fits", "det: a copied why is still readable");
        }
        check_near(copy.step_ms, a.step_ms, 0.0, "det: a copied step is kept");
    }

    // 9. An empty request is a valid empty plan.
    {
        const Machine m = rig(8.0, 256.0e9);
        const Placement p = solve(m, qwen4_work(), nullptr, 0, nullptr);
        check(p.n == 0, "empty: no places");
        check(p.complete, "empty: complete");
        check(viable(p), "empty: viable");
        check_has(ladder_summary(p), "PREDICTED", "empty: the summary is still marked predicted");
    }

    // 10. THE MODEL.  Double the VRAM bandwidth, about double the compute-bound rate.
    {
        const ModelWork w = qwen4_work();
        const Machine slow = rig(24.0, 504.0e9);
        const Machine fast = rig(24.0, 1008.0e9);
        // A single class that stays in VRAM: nothing streams, so the step is pure compute.
        ClassNeed c;
        c.id = ClassId::Dense;
        c.total_bytes = 1ull * kG;
        c.min_bytes = 1ull * kG;
        c.reads_per_step = 1.0;
        c.bytes_per_read = 1.0 * kG;

        const Placement ps = solve(slow, w, &c, 1, nullptr);
        const Placement pf = solve(fast, w, &c, 1, nullptr);
        check(ps.copies_ms == 0.0 && pf.copies_ms == 0.0, "double: nothing streams on 24 GB");
        check_near(ps.step_ms / pf.step_ms, 2.0, 0.02,
                   "double: double the bandwidth halves the step");
        const double cs = 1000.0 / ps.step_ms;
        const double cf = 1000.0 / pf.step_ms;
        check_near(cf / cs, 2.0, 0.02, "double: double the bandwidth nearly doubles the t/s");
    }

    // 11. A streaming card is slower than the same card with everything resident.
    // Same 8 GiB card: in one the read set fits in VRAM and copies nothing, in the
    // other the classes are forced onto the host and copy every step.
    {
        const ModelWork w = qwen4_work();
        ClassNeed needs[8];
        const int n = qwen4_needs(needs);

        // Resident: enough VRAM for the whole ladder, so copies_ms is zero.
        const Machine resident = rig(24.0, 256.0e9);
        const Placement pr = solve(resident, w, needs, n, nullptr);

        // Streaming: 0 VRAM, so the whole read set rides PCIe every step.
        Machine streaming = resident;
        streaming.vram_bytes = 0;
        const Placement ps = solve(streaming, w, needs, n, nullptr);

        check(pr.copies_ms == 0.0, "stream: the resident plan copies nothing");
        check(ps.copies_ms > 0.0, "stream: the streaming plan copies every step");
        const double resident_tps = 1000.0 / pr.step_ms;
        const double streaming_tps = 1000.0 / ps.step_ms;
        check(streaming_tps < resident_tps, "stream: the streaming card is slower");
    }

    // 12. A measured override wins over the derived model.
    {
        const ModelWork w = qwen4_work();
        Machine m = rig(24.0, 1008.0e9);
        ClassNeed c;
        c.id = ClassId::Dense;
        c.total_bytes = 1ull * kG;
        c.min_bytes = 1ull * kG;
        c.reads_per_step = 1.0;
        c.bytes_per_read = 1.0 * kG;

        const Placement derived = solve(m, w, &c, 1, nullptr);
        check(derived.step_ms > 0.0 && !derived.step_measured, "measured: derived by default");

        m.measured_step_ms = 12.5;
        const Placement measured = solve(m, w, &c, 1, nullptr);
        check(measured.step_measured, "measured: the override is flagged");
        check_near(measured.step_ms, 12.5, 1e-9, "measured: the measured step is used whole");
        check(measured.step_ms != derived.step_ms, "measured: it differs from the model");
        check_has(ladder_summary(measured), "measured", "measured: the summary says measured");
    }

    // 13. A zero bandwidth is refused by name, never infinity.
    {
        const ModelWork w = qwen4_work();
        Machine m = rig(24.0, 0.0);  // no bandwidth measured
        ClassNeed c;
        c.id = ClassId::Dense;
        c.total_bytes = 1ull * kG;
        c.min_bytes = 1ull * kG;
        c.reads_per_step = 1.0;
        c.bytes_per_read = 1.0 * kG;

        const Placement p = solve(m, w, &c, 1, nullptr);
        check(p.step_ms == 0.0, "zero: no step is invented");
        check(std::string(p.step_refusal) == "vram_bps", "zero: the refusal names the field");
        const std::string line = ladder_summary(p);
        check_has(line, "vram_bps", "zero: the summary names the zero field");
        check_has(line, "PREDICTED", "zero: the summary stays marked predicted");
    }

    // 14. A streaming class on a card with no measured copy lane is named, not read
    // as free.  (A RAM class still falls back to host bandwidth for its copy, so a
    // zero PCIe lane alone never refuses; the zero that refuses is a streamed class
    // whose only lane is PCIe with no host fallback.)
    {
        const ModelWork w = qwen4_work();
        Machine m;
        m.vram_bytes = 0;
        m.ram_bytes = 0;         // no honest home, and no PCIe to copy into VRAM
        m.nvme_bytes = 10ull * kG;
        m.vram_bps = 256.0e9;
        m.pcie_bps = 0.0;
        m.ram_bps = 0.0;
        m.nvme_bps = 0.0;

        ClassNeed c;
        c.id = ClassId::KvMain;
        c.total_bytes = kG;
        c.min_bytes = kG;
        c.reads_per_step = 1.0;
        c.bytes_per_read = 1.0e6;

        const Placement p = solve(m, w, &c, 1, nullptr);
        check(p.step_ms == 0.0, "zero pcie: no step is invented");
        check(!std::string(p.step_refusal).empty(), "zero pcie: the zero lane is named");
    }

    return hyper::test::failures == 0 ? 0 : 1;
}
