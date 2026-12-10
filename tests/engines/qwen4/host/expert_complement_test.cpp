// tests/engines/qwen4/host/expert_complement_test.cpp - the pinned host complement of the VRAM expert cache.
//
// The arm keeps every expert VRAM does not hold in one contiguous pinned arena, indexed flat by (layer, expert).
// These checks pin the laws that matter when it is armed:
//   - the index answers blob()/bytes() for each non-resident pair exactly once, and no resident pair appears;
//   - a miss returns the same bytes the source would have returned for that pair (byte-compared);
//   - the complement is total - resident for several sizes, and an arena past the cap falls back with a reason;
//   - a pin that does not hold the whole arena falls back, never a silent zero;
//   - a hint copies nothing and a refused hint is not an error;
//   - the compiled constant is off and --defaults carries it.
//
// Host only: a synthetic source and injected pin/hint, so no card, no model and no lock privilege.
#include "cache/host/expert_complement.hpp"

#include "runtime/cli/defaults.hpp"

#include "../../../lib/check.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

using hyper::qwen4::host::ComplementParams;
using hyper::qwen4::host::ComplementSource;
using hyper::qwen4::host::ExpertComplement;
using hyper::qwen4::host::LayerSpan;
using hyper::qwen4::host::PinResult;
using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_text;

// A synthetic model file: the bytes of (layer, expert) at offset i are a fixed function of the three, so the test
// can recompute exactly what the file would have returned.
struct FakeSource : ComplementSource {
    mutable long reads = 0;
    int fail_layer = -1;
    int fail_expert = -1;

    static std::uint8_t value(int layer, int expert, std::size_t i) {
        return static_cast<std::uint8_t>((static_cast<unsigned>(layer) * 131u +
                                          static_cast<unsigned>(expert) * 17u +
                                          static_cast<unsigned>(i) * 7u + 3u) &
                                         0xFFu);
    }

    bool read(int layer, int expert, void* dst, std::size_t bytes, std::string& err) const override {
        ++reads;
        if (layer == fail_layer && expert == fail_expert) {
            err = "short read";
            return false;
        }
        auto* p = static_cast<std::uint8_t*>(dst);
        for (std::size_t i = 0; i < bytes; ++i) p[i] = value(layer, expert, i);
        return true;
    }
};

struct PinState {
    bool ok = true;
    bool partial = false;
    std::string note = "locked";
};
PinState g_pin;

PinResult fake_pin(void*, std::uint64_t bytes) {
    PinResult r;
    r.ok = g_pin.ok;
    r.locked_bytes = g_pin.partial ? bytes / 2 : bytes;
    r.note = g_pin.note;
    return r;
}

long g_hint_calls = 0;
void fake_hint(const void*, std::size_t) { ++g_hint_calls; }

std::vector<LayerSpan> make_spans(int layers) {
    std::vector<LayerSpan> span(static_cast<std::size_t>(layers));
    for (int il = 0; il < layers; ++il) {
        const std::uint32_t slot = static_cast<std::uint32_t>(1024u * static_cast<unsigned>(il + 1));
        span[static_cast<std::size_t>(il)].slot_bytes = slot;
        span[static_cast<std::size_t>(il)].gu_bytes = slot / 2;
        span[static_cast<std::size_t>(il)].u_bytes = slot / 4;
        span[static_cast<std::size_t>(il)].d_bytes = slot / 4;
    }
    return span;
}

// Build one complement over the given resident map.  A fresh instance every call; the pin and hint are fakes.
bool build_one(ExpertComplement& comp, FakeSource& src, int layers, int experts, const std::vector<LayerSpan>& span,
               const std::vector<unsigned char>& resident, std::uint64_t cap = std::uint64_t(1) << 40,
               std::uint64_t ram_available = 0) {
    ComplementParams p;
    p.layers = layers;
    p.experts = experts;
    p.span = span.data();
    p.resident = resident.data();
    p.cap_bytes = cap;
    p.ram_available = ram_available;
    p.pin = fake_pin;
    p.hint = fake_hint;
    p.log = false;
    return comp.build(p, src);
}

}  // namespace

int main() {
    // ---- the arm: compiled off, and --defaults carries it ------------------------------------------------
    check(!hyper::qwen4::host::kExpertComplementDefault, "the compiled default is off");
    check(!hyper::qwen4::host::expert_complement_armed(nullptr), "unset is off");
    check(!hyper::qwen4::host::expert_complement_armed(""), "empty is off");
    check(!hyper::qwen4::host::expert_complement_armed("0"), "0 is off");
    check(hyper::qwen4::host::expert_complement_armed("1"), "1 arms the complement");
    check(hyper::qwen4::host::expert_complement_armed("on"), "on arms the complement");

    {
        const hyper::cli::Args no_flags{};
        int count = 0;
        const hyper::cli::DefaultRow* rows = hyper::cli::launcher_defaults(count);
        std::map<std::string, std::string> table;
        for (int i = 0; i < count; ++i) table[rows[i].name] = rows[i].value(no_flags);
        const auto it = table.find("expert-complement");
        check(it != table.end(), "--defaults carries the expert-complement row");
        if (it != table.end()) check_text(it->second, "off", "the expert-complement row is off by default");
    }

    // ---- the index: every non-resident pair exactly once, no resident pair, bytes match the file --------
    {
        const int layers = 3, experts = 5;
        const std::vector<LayerSpan> span = make_spans(layers);
        std::vector<unsigned char> resident(static_cast<std::size_t>(layers) * experts, 0);
        const int resident_pairs[4][2] = {{0, 2}, {1, 0}, {2, 0}, {2, 4}};
        std::uint64_t resident_bytes = 0;
        for (const auto& r : resident_pairs) {
            resident[static_cast<std::size_t>(r[0]) * experts + r[1]] = 1;
            resident_bytes += span[static_cast<std::size_t>(r[0])].slot_bytes;
        }
        const std::uint64_t total = (1024ull + 2048ull + 3072ull) * experts;

        FakeSource src;
        ExpertComplement comp;
        check(build_one(comp, src, layers, experts, span, resident), "the complement arms over a synthetic source");
        check(comp.active(), "the arm is active");
        check_eq((long long) comp.report().total_bytes, (long long) total, "total is every MoE cell's slot");
        check_eq((long long) comp.report().resident_bytes, (long long) resident_bytes, "resident is the cache fill");
        check_eq((long long) comp.report().complement_bytes, (long long) (total - resident_bytes),
                 "complement is total - resident");

        int non_resident = 0;
        for (int il = 0; il < layers; ++il) {
            const std::uint32_t slot = span[static_cast<std::size_t>(il)].slot_bytes;
            for (int e = 0; e < experts; ++e) {
                const bool res = resident[static_cast<std::size_t>(il) * experts + e] != 0;
                const void* b = comp.blob(il, e);
                const std::size_t n = comp.bytes(il, e);
                if (res) {
                    check(b == nullptr, "a resident pair has no blob");
                    check_eq((long long) n, 0, "a resident pair has zero bytes");
                    continue;
                }
                ++non_resident;
                check(b != nullptr, "a non-resident pair has a blob");
                check_eq((long long) n, (long long) slot, "a non-resident pair has the slot's bytes");
                if (b == nullptr || n != slot) continue;
                const auto* p = static_cast<const std::uint8_t*>(b);
                bool same = true;
                for (std::size_t i = 0; i < n && same; ++i)
                    same = p[i] == FakeSource::value(il, e, i);
                check(same, "the blob is the same bytes the file would have returned");
            }
        }
        check_eq(non_resident, comp.report().complement_experts, "the index holds every non-resident pair once");
        check_eq((long long) comp.file_reads(), (long long) non_resident, "the fill read each pair exactly once");
        check_eq((long long) comp.copies(), 0, "no bytes were copied through the accessors");
        check_has(comp.report_line(), "pinned", "the one line reports the pinned bytes");
        check_has(comp.report_line(), "locked", "the one line reports the pin request's result");
        check(comp.blob(-1, 0) == nullptr && comp.blob(0, -1) == nullptr && comp.blob(layers, 0) == nullptr &&
                  comp.blob(0, experts) == nullptr,
              "an out-of-range pair has no blob");
    }

    // ---- the complement size across several resident budgets --------------------------------------------
    {
        const int layers = 4, experts = 6;
        const std::vector<LayerSpan> span = make_spans(layers);
        std::uint64_t total = 0;
        for (const LayerSpan& s : span) total += static_cast<std::uint64_t>(s.slot_bytes) * experts;

        const int sizes[3] = {0, 7, layers * experts};
        for (const int size : sizes) {
            std::vector<unsigned char> resident(static_cast<std::size_t>(layers) * experts, 0);
            std::uint64_t resident_bytes = 0;
            int marked = 0;
            for (int il = 0; il < layers && marked < size; ++il)
                for (int e = 0; e < experts && marked < size; ++e) {
                    resident[static_cast<std::size_t>(il) * experts + e] = 1;
                    resident_bytes += span[static_cast<std::size_t>(il)].slot_bytes;
                    ++marked;
                }
            FakeSource src;
            ExpertComplement comp;
            check(build_one(comp, src, layers, experts, span, resident), "a resident budget still arms");
            check_eq((long long) comp.report().complement_bytes, (long long) (total - resident_bytes),
                     "complement size is total - resident for this budget");
            check_eq((long long) comp.report().resident_experts, marked, "the resident count matches the map");
            if (marked == layers * experts) {
                check_eq((long long) comp.report().complement_bytes, 0, "a fully resident cache has a zero complement");
                check_eq((long long) comp.report().pinned_bytes, 0, "nothing is pinned when nothing is outside");
                check(comp.blob(0, 0) == nullptr, "no pair is in a zero complement");
            }
        }
    }

    // ---- the cap: an arena past it falls back with the reason, never a silent zero ----------------------
    {
        const int layers = 2, experts = 4;
        const std::vector<LayerSpan> span = make_spans(layers);
        std::vector<unsigned char> resident(static_cast<std::size_t>(layers) * experts, 0);
        std::uint64_t total = 0;
        for (const LayerSpan& s : span) total += static_cast<std::uint64_t>(s.slot_bytes) * experts;

        FakeSource src;
        ExpertComplement comp;
        check(!build_one(comp, src, layers, experts, span, resident, total - 1),
              "an arena past the named cap is refused");
        check(!comp.active(), "a capped complement is not active");
        check(!comp.report().why.empty(), "a capped complement names why it fell back");
        check_has(comp.report().why, "cap", "the fallback reason names the cap");
        check_has(comp.report_line(), "off", "the fallback line says the arm is off");
        check_has(comp.report_line(), "cap", "the fallback line names the cap");
        check_eq((long long) comp.report().complement_bytes, (long long) total,
                 "the account still reports the complement it would have held");
        check_eq((long long) comp.report().pinned_bytes, 0, "a capped complement pinned nothing");
        check(comp.blob(0, 0) == nullptr && comp.bytes(0, 0) == 0, "a capped complement answers no blob");
        check_eq((long long) comp.file_reads(), 0, "a capped complement read no expert");

        // The free-RAM term is the binding cap when it is tighter than the constant.
        ExpertComplement ram;
        check(!build_one(ram, src, layers, experts, span, resident, std::uint64_t(1) << 40, /*ram=*/1ull << 30),
              "an arena past the free RAM is refused");
        check_has(ram.report().why, "binding cap", "the fallback names free RAM as the binding cap");
    }

    // ---- a pin that does not hold the whole arena falls back --------------------------------------------
    {
        const int layers = 2, experts = 3;
        const std::vector<LayerSpan> span = make_spans(layers);
        std::vector<unsigned char> resident(static_cast<std::size_t>(layers) * experts, 0);

        FakeSource src;
        g_pin = PinState{};
        g_pin.ok = false;
        g_pin.note = "VirtualLock refused (error 1453)";
        ExpertComplement failed;
        check(!build_one(failed, src, layers, experts, span, resident), "a refused pin falls back");
        check(!failed.active(), "a refused pin leaves the arm off");
        check_has(failed.report().why, "1453", "the fallback names the pin's error");
        check(failed.blob(0, 0) == nullptr && failed.bytes(0, 0) == 0, "a refused pin answers no blob");

        g_pin = PinState{};
        g_pin.partial = true;
        ExpertComplement half;
        check(!build_one(half, src, layers, experts, span, resident), "a partial pin is a failed pin");
        check(!half.active(), "a partial pin leaves the arm off");

        g_pin = PinState{};
    }

    // ---- a short read falls back ------------------------------------------------------------------------
    {
        const int layers = 2, experts = 3;
        const std::vector<LayerSpan> span = make_spans(layers);
        std::vector<unsigned char> resident(static_cast<std::size_t>(layers) * experts, 0);
        FakeSource src;
        src.fail_layer = 1;
        src.fail_expert = 2;
        ExpertComplement comp;
        check(!build_one(comp, src, layers, experts, span, resident), "a short read falls back");
        check_has(comp.report().why, "short read", "the fallback names the short read");
        check(comp.blob(0, 0) == nullptr, "a failed fill answers no blob");
    }

    // ---- a hint copies nothing, and a refused hint is not an error --------------------------------------
    {
        const int layers = 2, experts = 4;
        const std::vector<LayerSpan> span = make_spans(layers);
        std::vector<unsigned char> resident(static_cast<std::size_t>(layers) * experts, 0);
        resident[0 * experts + 1] = 1;   // one resident pair: its hint must be refused

        FakeSource src;
        g_pin = PinState{};
        g_hint_calls = 0;
        ExpertComplement comp;
        check(build_one(comp, src, layers, experts, span, resident), "the complement arms for the hint checks");
        const int pairs[] = {0, 0, 0, 1, 1, 2, 9, 9};   // two valid misses, one resident, one out of range
        const int delivered = comp.hint_many(pairs, 4);
        check_eq(delivered, 2, "only the two non-resident pairs are hinted");
        check_eq(g_hint_calls, 2, "the OS hint was issued once per delivered hint");
        check_eq((long long) comp.copies(), 0, "a hint copies nothing");
        check_eq((long long) comp.hints(), 2, "delivered hints are counted");
        check(!comp.hint(0, 1), "a resident pair's hint is refused");
        check(!comp.hint(-1, 0), "an out-of-range hint is refused");
        check_eq((long long) comp.copies(), 0, "a refused hint copied nothing and was not an error");

        ExpertComplement off;
        check(!off.hint(0, 0), "an inactive complement refuses a hint silently");
    }

    return hyper::test::report("expert_complement_test");
}
