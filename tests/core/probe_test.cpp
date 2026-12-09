// tests/core/probe_test.cpp - the startup probe's arithmetic.
//
// The probe sizes the engine from the machine it runs on, so its rules are a
// promise: a rate is bytes over the delay the caller timed, the best of two runs
// wins, a failed lane is left at zero and named, an incomplete record prints no
// numbers, and a zero rate never yields an infinite step.  The PCIe lanes are
// injected, so this test runs without a card; the host LANES are measured for
// real and only their presence is asserted.
#include "runtime/net_load/probe.hpp"

#include "../lib/check.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_lacks;
using hyper::test::check_near;
using hyper::net_load::Measured;
using hyper::net_load::ProbeCache;
using hyper::net_load::ProbeInputs;
using hyper::net_load::TimedCopy;
using hyper::net_load::cached_measure;
using hyper::net_load::effective_step_ms;
using hyper::net_load::kPcieProbeBytes;
using hyper::net_load::measure;
using hyper::net_load::report_line;

TimedCopy fixed_delay(double seconds) {
    return [seconds](std::uint64_t, double& out) {
        out = seconds;
        return true;
    };
}

TimedCopy failing_copy() {
    return [](std::uint64_t, double&) { return false; };
}

ProbeInputs base_inputs() {
    ProbeInputs in;
    in.pcie_h2d = fixed_delay(0.5);
    in.pcie_d2h = fixed_delay(0.25);
    in.vram_total_bytes = 8ull << 30;
    in.vram_free_bytes = 1ull << 30;
    in.ram_total_bytes = 32ull << 30;
    in.cores = 16;
    return in;
}

// A rate is the injected byte count over the injected delay, not a table.
void test_rate_is_bytes_over_delay() {
    Measured m = measure(base_inputs());
    const double want_h2d = static_cast<double>(kPcieProbeBytes) / 0.5;
    const double want_d2h = static_cast<double>(kPcieProbeBytes) / 0.25;
    check_near(m.pcie_h2d_bps, want_h2d, want_h2d * 1e-9 + 1.0,
               "rate: H2D is bytes over delay");
    check_near(m.pcie_d2h_bps, want_d2h, want_d2h * 1e-9 + 1.0,
               "rate: D2H is bytes over delay");
    check_eq(static_cast<long long>(m.vram_bytes), static_cast<long long>(8ull << 30),
             "rate: vram bytes carried through");
    check_eq(static_cast<long long>(m.ram_bytes), static_cast<long long>(32ull << 30),
             "rate: ram bytes carried through");
    check_eq(m.cores, 16, "rate: cores carried through");
    check(m.ram_bps > 0.0, "rate: the host RAM lane measured");
    // No temp path: the NVMe lane is the one that fails here.
    check(!m.complete, "rate: a failed NVMe lane leaves the record incomplete");
    check_has(std::string(m.missing), "nvme_read_bps", "rate: the missing lane is named");
}

// A lambda that fails leaves the field at zero and marks the record.
void test_failure_marks_field() {
    ProbeInputs in = base_inputs();
    in.pcie_h2d = failing_copy();
    Measured m = measure(in);
    check(m.pcie_h2d_bps == 0.0, "fail: a failed H2D lane is zero");
    check(!m.complete, "fail: a failed lane marks the record incomplete");
    check_has(std::string(m.missing), "pcie_h2d_bps", "fail: the field name is kept");

    const std::string line = report_line(m);
    check_has(line, "pcie_h2d_bps", "fail: the incomplete line names the field");
    check_lacks(line, "GB/s", "fail: the incomplete line prints no rate");
}

// Two runs a lane; the faster one is the answer.
void test_best_of_two_wins() {
    int calls = 0;
    ProbeInputs in = base_inputs();
    in.pcie_h2d = [&calls](std::uint64_t, double& out) {
        out = (calls++ == 0) ? 1.0 : 0.25;  // first slow, second fast
        return true;
    };
    Measured m = measure(in);
    const double fastest = static_cast<double>(kPcieProbeBytes) / 0.25;
    check_near(m.pcie_h2d_bps, fastest, fastest * 1e-9 + 1.0,
               "best: the faster of two runs is kept");
}

// A measured step rises with a slower lane and stays finite at zero.
void test_effective_step() {
    Measured slow;
    slow.pcie_h2d_bps = 1e9;
    Measured fast;
    fast.pcie_h2d_bps = 2e9;
    check(effective_step_ms(fast, 10.0) < effective_step_ms(slow, 10.0),
          "step: a higher rate predicts a smaller step");

    Measured zero;
    const double step = effective_step_ms(zero, 5.0);
    check(std::isfinite(step), "step: a zero rate never predicts infinity");
    check_near(step, 5.0, 1e-9, "step: with no lane the base is unchanged");
}

// The complete line names every field.
void test_report_names_every_field() {
    Measured m;
    m.pcie_h2d_bps = 12e9;
    m.pcie_d2h_bps = 11e9;
    m.ram_bps = 25e9;
    m.nvme_read_bps = 3e9;
    m.cores = 16;
    m.complete = true;
    const std::string line = report_line(m);
    check_has(line, "hyper: net-load probe:", "report: the fixed prefix");
    check_has(line, "pcie", "report: names pcie");
    check_has(line, "GB/s up", "report: names the up direction");
    check_has(line, "GB/s down", "report: names the down direction");
    check_has(line, "ram", "report: names ram");
    check_has(line, "nvme", "report: names nvme");
    check_has(line, "cores 16", "report: names the core count");
    check_has(line, "12.0 GB/s up", "report: prints the measured H2D rate");
    check_has(line, "11.0 GB/s down", "report: prints the measured D2H rate");
    check_has(line, "25.0 GB/s", "report: prints the measured RAM rate");
    check_has(line, "3.0 GB/s", "report: prints the measured NVMe rate");
}

// The cached record measures once and returns the first answer.
void test_cache_measures_once() {
    int calls = 0;
    ProbeInputs in = base_inputs();
    in.pcie_h2d = [&calls](std::uint64_t, double& out) {
        out = 0.5;
        ++calls;
        return true;
    };
    ProbeCache cache;
    const Measured& first = cached_measure(cache, in);
    const Measured& second = cached_measure(cache, in);
    check(&first == &second, "cache: the second call returns the same record");
    check_eq(calls, 2, "cache: the probe ran its two runs once");
    check(first.pcie_h2d_bps > 0.0, "cache: the cached rate is kept");
}

}  // namespace

int main() {
    test_rate_is_bytes_over_delay();
    test_failure_marks_field();
    test_best_of_two_wins();
    test_effective_step();
    test_report_names_every_field();
    test_cache_measures_once();
    return hyper::test::report("probe_test");
}
