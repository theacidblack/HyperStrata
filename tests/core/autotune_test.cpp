// tests/core/autotune_test.cpp - the binding that lets the engine size itself.
//
// One law: given a measured machine and the model's needs, autotune() returns a
// complete Tuning with no sentinel, a hand value wins over a derived one, a refused
// plan carries nothing usable, and the calibration cache round-trips every field
// but never applies a stale or foreign file.  The machines are synthetic: no card,
// no model, no clock.
#include "runtime/net_load/autotune.hpp"

#include "../lib/check.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_near;
using namespace hyper::net_load;

constexpr std::uint64_t kMib = 1ull << 20;
constexpr std::uint64_t kGib = 1ull << 30;

Measured rig(std::uint64_t vram_bytes) {
    Measured m;
    m.pcie_h2d_bps = 12.0 * static_cast<double>(kGib);
    m.pcie_d2h_bps = 10.0 * static_cast<double>(kGib);
    m.ram_bps = 24.0 * static_cast<double>(kGib);
    m.nvme_read_bps = 3.0 * static_cast<double>(kGib);
    m.vram_bytes = vram_bytes;
    m.ram_bytes = 32ull * kGib;
    m.nvme_free_bytes = 512ull * kGib;
    m.cores = 16;
    m.complete = true;
    return m;
}

ModelWork work() {
    // device_bps 200 GiB/s and a 4 GiB read set derive a 20 ms compute step
    // (20 ms * 200 GiB/s = 4 GiB), the same window these cases were written for,
    // without passing a step constant.
    ModelWork w;
    w.device_bps = 200.0 * static_cast<double>(kGib);
    w.dense_bytes = 20.0e-3 * w.device_bps;
    w.active_bytes_per_token = w.dense_bytes;
    w.expert_bytes = 16ull * kGib;
    w.configured_prefetch = 4;
    w.configured_draft = 4;
    w.prompt_batch = 1024;
    w.decode_batch = 128;
    return w;
}

// Dense 2 GiB must be whole, the KV 4 GiB must be whole, 16 GiB of experts whose
// floor is 1 GiB, the indexer is streamed by design, the drafter KV is whole.
void model_needs(ClassNeed* needs, int& n) {
    needs[0] = ClassNeed{ClassId::Dense, 2 * kGib, 2 * kGib, 1.0, 2.0 * kGib, 0.0, 100};
    needs[1] = ClassNeed{ClassId::KvMain, 4 * kGib, 4 * kGib, 1.0, 6.5e6, 0.0, 90};
    needs[2] = ClassNeed{ClassId::KvIndexerRaw, 512 * kMib, 256 * kMib, 1.0, 4.0e6, 0.0, 60};
    needs[3] = ClassNeed{ClassId::KvIndexerPooled, 128 * kMib, 64 * kMib, 1.0, 1.0e6, 0.0, 60};
    needs[4] = ClassNeed{ClassId::KvDraft, 256 * kMib, 256 * kMib, 1.0, 0.5e6, 0.0, 55};
    needs[5] = ClassNeed{ClassId::RoutedExpert, 16 * kGib, 1 * kGib, 8.0, 1.8e6, 0.0, 10};
    n = 6;
}

Tuning tune(std::uint64_t vram_bytes, const TuningLimits& limits = TuningLimits{}) {
    ClassNeed needs[8];
    int n = 0;
    model_needs(needs, n);
    return autotune(rig(vram_bytes), work(), needs, n, limits);
}

std::size_t count_lines(const std::string& s) {
    if (s.empty()) return 0;
    std::size_t lines = 1;
    for (char c : s) {
        if (c == '\n') ++lines;
    }
    return lines;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    std::ostringstream os;
    os << in.rdbuf();
    return os.str();
}

bool write_file(const std::string& path, const std::string& text) {
    std::ofstream out(path, std::ios::trunc | std::ios::binary);
    out << text;
    return out.good();
}

void test_four_gib_is_ram_heavy_and_degraded() {
    const Tuning t = tune(4 * kGib);
    check(t.fit == Fit::Degraded, "4 GiB: a KV that cannot stay resident is degraded");
    check(t.ram_experts_mib > 10000, "4 GiB: the expert pool is RAM-heavy");
    check(t.kv_host, "4 GiB: the KV lives on the host");
    check_eq(static_cast<long long>(t.kv_host_mib), 4096, "4 GiB: the host KV carries the context");
    check_eq(t.prefetch_depth, 1, "4 GiB: a degraded fit prefetches one deep");
    check_eq(t.decode_batch, 64, "4 GiB: a degraded fit shrinks the decode batch");
}

void test_eight_gib_is_mixed() {
    const Tuning t = tune(8 * kGib);
    check(t.fit != Fit::Refused, "8 GiB: the model fits");
    check(!t.kv_host, "8 GiB: the KV stays in VRAM");
    check(t.ram_experts_mib > 0, "8 GiB: some experts live in RAM");
    // The 16 GiB expert set cannot be resident on an 8 GiB card, so some is in RAM.
    check(t.ram_experts_mib < 16 * 1024, "8 GiB: not every expert is off the card");
    check_eq(t.kv_host_mib, 0, "8 GiB: no host KV budget");
    check(t.prefetch_depth >= 1, "8 GiB: there is something to prefetch");
}

void test_twentyfour_gib_is_all_resident() {
    const Tuning t = tune(24 * kGib);
    check(t.fit == Fit::Roomy, "24 GiB: everything is in its preferred tier");
    check_eq(static_cast<long long>(t.ram_experts_mib), 0, "24 GiB: no RAM expert pool");
    check_eq(t.prefetch_depth, 0, "24 GiB: nothing to prefetch");
    check(!t.kv_host, "24 GiB: the KV is resident");
    check(!t.idx_tier, "24 GiB: the indexer needs no tier");
    check_eq(t.idx_tier_ram_mib, 0, "24 GiB: no indexer RAM budget");
    check_eq(t.idx_tier_nvme_mib, 0, "24 GiB: no indexer disk budget");
    check_eq(t.prompt_batch, 2048, "24 GiB: a resident expert set buys the roomy batch");
    check_eq(t.decode_batch, 128, "24 GiB: the full decode batch");
    check_eq(t.draft_depth, 4, "24 GiB: the drafter runs at its configured depth");
}

void test_refused_carries_nothing() {
    // A 64 GiB floor that cannot land whole in VRAM, at the RAM rate, or on disk
    // (it is read every step) is a refusal, not a guess.
    ClassNeed needs[2];
    needs[0] = ClassNeed{ClassId::Dense, 64 * kGib, 64 * kGib, 1.0, 64.0 * kGib, 0.0, 100};
    needs[1] = ClassNeed{ClassId::RoutedExpert, 16 * kGib, 1 * kGib, 8.0, 1.8e6, 0.0, 10};
    const Tuning t = autotune(rig(8 * kGib), work(), needs, 2, TuningLimits{});
    check(t.fit == Fit::Refused, "refused: an unplaceable floor refuses");
    check_eq(static_cast<long long>(t.ram_experts_mib), 0, "refused: no RAM pool");
    check_eq(t.prefetch_depth, 0, "refused: no prefetch");
    check(!t.kv_host, "refused: no host KV");
    check_eq(t.kv_host_mib, 0, "refused: no host KV budget");
    check(!t.idx_tier, "refused: no indexer tier");
    check_eq(t.idx_tier_ram_mib, 0, "refused: no indexer RAM");
    check_eq(t.idx_tier_nvme_mib, 0, "refused: no indexer disk");
    check_eq(t.draft_depth, 0, "refused: no drafter");
    check_eq(t.prompt_batch, 0, "refused: no prompt batch");
    check_eq(t.decode_batch, 0, "refused: no decode batch");
}

void test_explicit_value_wins() {
    TuningLimits limits;
    limits.ram_experts_mib = 12345;
    limits.prefetch_depth = 3;
    limits.kv_host = 1;
    limits.kv_host_mib = 777;
    limits.decode_batch = 32;
    limits.draft_depth = 6;
    const Tuning t = tune(24 * kGib, limits);
    check_eq(static_cast<long long>(t.ram_experts_mib), 12345, "limits: the RAM pool is by hand");
    check_eq(t.prefetch_depth, 3, "limits: the prefetch depth is by hand");
    check(t.kv_host, "limits: the host KV switch is by hand");
    check_eq(t.kv_host_mib, 777, "limits: the host KV size is by hand");
    check_eq(t.decode_batch, 32, "limits: the decode batch is by hand");
    check_eq(t.draft_depth, 6, "limits: the drafter depth is by hand");
    // A field not named by hand is still derived.
    check_eq(t.prompt_batch, 2048, "limits: an unnamed field stays derived");
    check(t.fit == Fit::Roomy, "limits: the fit is not overridden");

    // An explicit off clears its dependent sizes unless they were named too.
    TuningLimits off;
    off.idx_tier = 0;
    const Tuning t2 = tune(4 * kGib, off);
    check(!t2.idx_tier, "limits: an explicit off wins");
    check_eq(t2.idx_tier_ram_mib, 0, "limits: an off tier clears its RAM");
    check_eq(t2.idx_tier_nvme_mib, 0, "limits: an off tier clears its disk");
}

void test_cache_round_trip() {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "hyper_autotune_test_cache.txt";
    std::filesystem::remove(path);

    CacheKey key;
    key.device = "NVIDIA GeForce RTX 3070 Laptop GPU";
    key.vram_mib = 8192;
    key.driver = "572.16";
    key.model_hash = 0x1234567890abcdefull;

    const Tuning saved = tune(8 * kGib);
    check(save_cache(path.string(), key, saved), "cache: save succeeds");

    Tuning restored;
    std::string note;
    check(load_cache(path.string(), key, restored, &note), "cache: load succeeds");
    check(note.empty(), "cache: a hit says nothing");
    check_eq(static_cast<long long>(restored.ram_experts_mib),
             static_cast<long long>(saved.ram_experts_mib), "cache: ram pool restored");
    check_eq(restored.prefetch_depth, saved.prefetch_depth, "cache: prefetch restored");
    check_eq(restored.kv_host ? 1 : 0, saved.kv_host ? 1 : 0, "cache: kv_host restored");
    check_eq(restored.kv_host_mib, saved.kv_host_mib, "cache: kv_host_mib restored");
    check_eq(restored.idx_tier ? 1 : 0, saved.idx_tier ? 1 : 0, "cache: idx_tier restored");
    check_eq(restored.idx_tier_ram_mib, saved.idx_tier_ram_mib, "cache: idx ram restored");
    check_eq(restored.idx_tier_nvme_mib, saved.idx_tier_nvme_mib, "cache: idx nvme restored");
    check_eq(restored.draft_depth, saved.draft_depth, "cache: draft depth restored");
    check_eq(restored.prompt_batch, saved.prompt_batch, "cache: prompt batch restored");
    check_eq(restored.decode_batch, saved.decode_batch, "cache: decode batch restored");
    check_eq(static_cast<long long>(restored.fit), static_cast<long long>(saved.fit),
             "cache: fit restored");

    std::filesystem::remove(path);
}

void test_cache_version_and_key_mismatch() {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "hyper_autotune_test_cache2.txt";

    CacheKey key;
    key.device = "card-a";
    key.vram_mib = 4096;
    key.driver = "1.0";
    key.model_hash = 7;
    const Tuning saved = tune(4 * kGib);
    check(save_cache(path.string(), key, saved), "cache: save for mismatch test");

    // A version bump ignores the old file with one line and leaves the target alone.
    std::string text = read_file(path.string());
    const std::string from = "version=" + std::to_string(kAutotuneCacheVersion);
    const std::string to = "version=" + std::to_string(kAutotuneCacheVersion + 1);
    const std::size_t at = text.find(from);
    check(at != std::string::npos, "cache: the version line is present");
    text.replace(at, from.size(), to);
    check(write_file(path.string(), text), "cache: rewrite the version");

    Tuning out;
    out.ram_experts_mib = 4242;
    out.fit = Fit::Degraded;
    std::string note;
    check(!load_cache(path.string(), key, out, &note), "cache: a version bump is ignored");
    check_eq(static_cast<long long>(out.ram_experts_mib), 4242, "cache: ignored leaves target");
    check_eq(static_cast<long long>(out.fit), static_cast<long long>(Fit::Degraded),
             "cache: ignored leaves the fit");
    check(count_lines(note) == 1, "cache: the version note is one line");
    check_has(note, "version", "cache: the note names the version");

    // Restore a good file, then load it under a different key.
    check(save_cache(path.string(), key, saved), "cache: rebuild the good file");
    CacheKey other = key;
    other.device = "card-b";
    note.clear();
    check(!load_cache(path.string(), other, out, &note), "cache: a key mismatch is ignored");
    check_eq(static_cast<long long>(out.ram_experts_mib), 4242, "cache: key mismatch leaves target");
    check(count_lines(note) == 1, "cache: the key note is one line");
    check_has(note, "key", "cache: the note names the key");

    std::filesystem::remove(path);
}

void test_explain_names_every_number() {
    const Tuning t = tune(24 * kGib);
    FitReport fit;
    fit.fit = Fit::Roomy;
    fit.decode_ceiling_tps = 49.9;
    fit.copies_per_step_ms = 0.04;
    fit.shortfall_bytes = 0;
    fit.worst = ClassId::Dense;
    const std::string text = explain(t, fit);
    check_eq(static_cast<long long>(count_lines(text)), 6, "explain: one line per decision");
    check_has(text, "auto: ", "explain: lines are greppable");
    check_has(text, "ceiling=49.9", "explain: the fit line names the ceiling");
    check_has(text, "copies=0.04", "explain: the fit line names the copies");
    check_has(text, "ram=0MiB", "explain: the expert line names the pool");
    check_has(text, "prefetch=0", "explain: the expert line names the prefetch");
    check_has(text, "host=0", "explain: the KV line names the switch");
    check_has(text, "tier=0", "explain: the index line names the switch");
    check_has(text, "depth=4", "explain: the drafter line names the depth");
    check_has(text, "prompt=2048", "explain: the batch line names the prefill");
    check_has(text, "decode=128", "explain: the batch line names the decode");
}

void test_determinism() {
    const Tuning a = tune(8 * kGib);
    const Tuning b = tune(8 * kGib);
    check_eq(static_cast<long long>(a.ram_experts_mib),
             static_cast<long long>(b.ram_experts_mib), "determinism: pool repeats");
    check_eq(a.prefetch_depth, b.prefetch_depth, "determinism: prefetch repeats");
    check_eq(a.prompt_batch, b.prompt_batch, "determinism: prompt batch repeats");
    check_eq(static_cast<long long>(a.fit), static_cast<long long>(b.fit),
             "determinism: fit repeats");
}

}  // namespace

int main() {
    test_four_gib_is_ram_heavy_and_degraded();
    test_eight_gib_is_mixed();
    test_twentyfour_gib_is_all_resident();
    test_refused_carries_nothing();
    test_explicit_value_wins();
    test_cache_round_trip();
    test_cache_version_and_key_mismatch();
    test_explain_names_every_number();
    test_determinism();
    return hyper::test::report("autotune_test");
}
