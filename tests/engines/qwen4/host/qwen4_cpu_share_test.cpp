// tests/engines/qwen4/host/qwen4_cpu_share_test.cpp - the CPU's share of a call's non-resident routed experts,
// as a partition of the host's work (moe_rows()), and the affinity seam the pool pins its threads through.
//
// The CPU takes n_cpu = lround(share * n_spare) of the experts the card cannot hold, one bucket of share a call
// size (under 64 tokens, then 64, 128, 256, 512+), and in auto mode tunes that share once a call toward the split
// that would have had both sides finish together.  This pins the formula over n_spare 1..64 at four shares, that
// the count is monotone in both the spare count and the share, that an update moves toward the faster side and
// stays in 0.05..0.95, and that a bucket whose call measured neither wall keeps its share.  The source half
// fails when the arm is reverted, and the affinity half pins that the pool uses platform/thread_affinity.hpp.
//
// Host only: no card, no model, no thread is started, no sleep.
#include "runtime/engine/experts/cpu_share.hpp"
#include "platform/thread_affinity.hpp"

#include "../../../lib/check.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_near;
using hyper::test::check_has;
using hyper::cpu_share::bucket_of;
using hyper::cpu_share::partition;
using hyper::cpu_share::update;

std::string read_source(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::size_t count_of(const std::string& text, const std::string& part) {
    std::size_t n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++n;
    return n;
}

}  // namespace

int main() {
    // The partition at four shares over n_spare 1..64: lround(share*n_spare), never outside [0, n_spare].
    const double shares[] = {0.05, 0.25, 0.5, 0.95};
    for (const double s : shares) {
        for (int spare = 1; spare <= 64; ++spare) {
            const int want = (int) std::lround(s * (double) spare);
            const int got = partition(s, spare);
            check_eq(got, want, "partition: lround(share * n_spare)");
            check(got >= 0 && got <= spare, "partition: never outside [0, n_spare]");
        }
    }
    // A spare count of zero takes nothing; a share outside [0,1] is clamped before the round.
    check_eq(partition(0.25, 0), 0, "partition: no spare expert, none to the CPU");
    check_eq(partition(-1.0, 10), 0, "partition: a share below zero takes nothing");
    check_eq(partition(2.0, 10), 10, "partition: a share above one takes all of them");

    // Monotone in the spare count at a fixed share, and in the share at a fixed spare count.
    for (const double s : shares) {
        int prev = -1;
        bool rising = true;
        for (int spare = 1; spare <= 64; ++spare) {
            const int got = partition(s, spare);
            if (got < prev) rising = false;
            prev = got;
        }
        check(rising, "monotonic: more spare experts never hands the CPU fewer");
    }
    for (int spare = 1; spare <= 64; ++spare) {
        int prev = -1;
        bool rising = true;
        for (const double s : {0.05, 0.25, 0.5, 0.95}) {
            const int got = partition(s, spare);
            if (got < prev) rising = false;
            prev = got;
        }
        check(rising, "monotonic: a larger share never hands the CPU fewer");
    }

    // The bucket a call size reads its share from: five buckets, under 64 / 64 / 128 / 256 / 512+.
    check_eq(bucket_of(1), 0, "bucket: a single token is the under-64 bucket");
    check_eq(bucket_of(63), 0, "bucket: 63 tokens is still the under-64 bucket");
    check_eq(bucket_of(64), 1, "bucket: 64 tokens starts the second bucket");
    check_eq(bucket_of(127), 1, "bucket: 127 tokens is the 64 bucket");
    check_eq(bucket_of(128), 2, "bucket: 128 tokens starts the third bucket");
    check_eq(bucket_of(256), 3, "bucket: 256 tokens starts the fourth bucket");
    check_eq(bucket_of(512), 4, "bucket: 512 tokens starts the fifth bucket");
    check_eq(bucket_of(100000), 4, "bucket: a large call stays in the fifth bucket");
    check_eq(bucket_of(0), 0, "bucket: an empty call reads the first bucket");

    // The update moves toward the faster side: a fast card lowers the CPU's share, a fast host raises it.
    const double gpu_fast = update(0.5, 1, 4, 100.0, 1.0);
    check(gpu_fast < 0.5, "update: a faster card moves the share down (toward the card)");
    check(gpu_fast >= 0.05, "update: a faster card stays above the floor");
    const double cpu_fast = update(0.5, 3, 4, 1.0, 100.0);
    check(cpu_fast > 0.5, "update: a faster host moves the share up (toward the CPU)");
    check(cpu_fast <= 0.95, "update: a faster host stays below the ceiling");

    // Every update stays inside 0.05..0.95, even from a share already at an edge.
    check_near(update(0.95, 1, 100, 1.0, 1e9), 0.95, 1e-12, "update: a fast host clamps at the 0.95 ceiling");
    check_near(update(0.05, 1, 100, 1e9, 1.0), 0.05, 1e-12, "update: a fast card clamps at the 0.05 floor");

    // A bucket whose call measured neither wall keeps its share: no guess is made.
    check_near(update(0.37, 1, 4, 0.0, 0.0), 0.37, 1e-12, "update: no walls at all keeps the share");
    check_near(update(0.37, 1, 4, 10.0, 0.0), 0.37, 1e-12, "update: a missing card wall keeps the share");
    check_near(update(0.37, 1, 4, 0.0, 10.0), 0.37, 1e-12, "update: a missing host wall keeps the share");
    // Nothing to trade: no host part, or every spare expert already the CPU's.
    check_near(update(0.37, 0, 4, 10.0, 10.0), 0.37, 1e-12, "update: no host part keeps the share");
    check_near(update(0.37, 4, 4, 10.0, 10.0), 0.37, 1e-12, "update: every spare on the host keeps the share");

    // The affinity seam: a bad index is refused, never a fault.
    check(!hyper::platform::pin_current_thread(-1), "affinity: a negative core index is refused");

    // The source wiring: the arm gates the partition and the pool pins through the seam.
    const std::filesystem::path here = __FILE__;
    std::filesystem::path dev = here.parent_path();
    while (!dev.empty() && !std::filesystem::exists(dev / "src" / "hyper" / "arch" / "qwen4")) dev = dev.parent_path();
    const std::filesystem::path engine = dev / "src" / "hyper" / "arch" / "qwen4";
    const std::string rows = read_source(engine / "runtime" / "engine" / "experts" / "rows.cpp");
    const std::string cpu = read_source(engine / "experts" / "cpu_experts.cpp");
    check(!rows.empty() && !cpu.empty(), "source: the split and the pool exist");

    check_has(rows, "inline constexpr bool kCpuSharePartition = true;",
              "source: the share partition ships as one file-scope arm");
    check_has(rows, "cpu_share::partition(s, n_spare)", "source: the split uses the pure partition rule");
    check_has(rows, "cpu_share::update(share_[size], n_cpu, n_spare, cpu, gpu)",
              "source: the auto-mode tune uses the pure update rule");
    check_eq((long long) count_of(rows, "share_[size] = std::clamp"), 0,
             "source: the inline share formula is gone from the split");
    check_has(rows, "kCpuSharePartition && opt_.cpu_share < 0", "source: the tune is behind the arm and auto mode");

    check_has(cpu, "platform::pin_current_thread(lp)", "source: the pool pins through the affinity seam");
    check_eq((long long) count_of(cpu, "SetThreadAffinityMask(GetCurrentThread()"), 0,
             "source: the pool no longer spells the Windows call inline");

    return hyper::test::report("qwen4_cpu_share_test");
}
