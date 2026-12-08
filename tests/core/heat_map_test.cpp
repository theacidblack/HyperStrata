// tests/core/heat_map_test.cpp - the tiered brain's heat map: its text form, its refusals and its cleaning.
//
// The map is the one file a later launch trusts to order the tiers, so the law here is narrow and total: what
// encode() writes decode() reads back field for field; a file that is not this schema, a record with the wrong
// field count, a negative id or more rows than the format allows is refused, never guessed; and the cleaning
// pass drops what can never be a score and keeps one row per expert.
//
// No card, no model, no file: encode and decode hand a string back and forth.
#include "experts/brain/heat_map.hpp"

#include "../lib/check.hpp"

#include <cstdint>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {
using hyper::expert_brain::Entry;
using hyper::expert_brain::Map;
using hyper::test::check;
using hyper::test::check_eq;
using hyper::test::check_has;
using hyper::test::check_text;

// A three-row map with every identity field set, the shape both round-trip cases start from.
Map sample_map() {
    Map m;
    m.model_bytes = 20'845'678'901ull;
    m.n_layer = 40;
    m.n_expert = 256;
    m.n_routed = 8;
    m.model_sample = "a1b2c3d4e5f6";
    m.model_arch = "qwen4exp";
    m.runs = 7;
    m.updated = 1'766'000'000ull;
    m.entries.push_back(Entry{0, 7, 1.5f, 1234ull, 11u, 2u});
    m.entries.push_back(Entry{3, 2, 0.25f, 999'999ull, 3u, 4u});
    m.entries.push_back(Entry{40, 255, 0.0f, 0ull, 0u, 0u});
    return m;
}

void test_round_trip() {
    const Map in = sample_map();
    std::string text;
    check(hyper::expert_brain::encode(in, text), "encode succeeds for a valid map");

    Map out;
    check(hyper::expert_brain::decode(text, out), "decode succeeds for encoded text");
    check_eq(static_cast<long long>(out.model_bytes), static_cast<long long>(in.model_bytes), "model_bytes");
    check_eq(out.n_layer, in.n_layer, "n_layer");
    check_eq(out.n_expert, in.n_expert, "n_expert");
    check_eq(out.n_routed, in.n_routed, "n_routed");
    check_text(out.model_sample, in.model_sample, "model_sample");
    check_text(out.model_arch, in.model_arch, "model_arch");
    check_eq(static_cast<long long>(out.runs), static_cast<long long>(in.runs), "runs");
    check_eq(static_cast<long long>(out.updated), static_cast<long long>(in.updated), "updated");
    check_eq(static_cast<long long>(out.entries.size()), static_cast<long long>(in.entries.size()),
             "entry count");
    for (std::size_t i = 0; i < in.entries.size() && i < out.entries.size(); ++i) {
        const Entry& a = in.entries[i];
        const Entry& b = out.entries[i];
        check_eq(b.layer, a.layer, "entry layer");
        check_eq(b.expert, a.expert, "entry expert");
        check(std::fabs(static_cast<double>(a.heat) - static_cast<double>(b.heat)) <= 1e-6,
              "entry heat within six decimals");
        check_eq(static_cast<long long>(b.last_seen), static_cast<long long>(a.last_seen),
                 "entry last_seen");
        check_eq(static_cast<long long>(b.visits), static_cast<long long>(a.visits), "entry visits");
        check_eq(b.tier, a.tier, "entry tier");
    }
}

void test_text_shape() {
    Map m = sample_map();
    std::string text;
    check(hyper::expert_brain::encode(m, text), "encode for the shape case");

    const std::size_t nl = text.find('\n');
    check_text(text.substr(0, nl), "hyper-expert-heat 1", "first line is the schema header");
    check_has(text, "layer expert heat last_seen visits tier", "column header is present");

    // one row of 0.5 must print exactly six decimals, so a reader can diff two files
    Map h;
    h.model_arch = "qwen4exp";
    h.model_sample = "x";
    h.entries.push_back(Entry{0, 0, 0.5f, 1ull, 1u, 1u});
    std::string t;
    check(hyper::expert_brain::encode(h, t), "encode for the six-decimal case");
    check_has(t, "0.500000", "heat prints with exactly six decimals");
}

void test_decode_refusals() {
    Map base = sample_map();
    std::string good;
    check(hyper::expert_brain::encode(base, good), "encode a good map to perturb");

    Map out;
    {
        std::string bad = good;
        bad.replace(0, std::string("hyper-expert-heat 1").size(), "hyper-expert-heat 2");
        check(!hyper::expert_brain::decode(bad, out), "wrong schema number is refused");
    }
    {
        std::string bad = good + "0 1 2 3 4\n";  // five fields
        check(!hyper::expert_brain::decode(bad, out), "a five-field record is refused");
    }
    {
        std::string bad = good + "-1 1 2.000000 3 4 0\n";  // negative layer
        check(!hyper::expert_brain::decode(bad, out), "a record with layer -1 is refused");
    }
    {
        std::string big =
            "hyper-expert-heat 1\n"
            "model-bytes 1\nmodel-arch qwen4exp\nmodel-layer 1\nmodel-expert 1\nmodel-routed 1\n"
            "model-sample x\nruns 0\nupdated 0\n"
            "layer expert heat last_seen visits tier\n";
        for (int i = 0; i <= Map::kMaxEntries; ++i)
            big += "0 0 1.000000 0 0 0\n";  // kMaxEntries + 1 records
        check(!hyper::expert_brain::decode(big, out), "a file with 10241 records is refused");
    }
}

void test_same_model() {
    const Map m = sample_map();
    const unsigned long long bytes = m.model_bytes;
    const std::string arch = m.model_arch;
    const std::string sample = m.model_sample;

    check(hyper::expert_brain::same_model(m, bytes, arch, sample), "same model when all three match");
    check(!hyper::expert_brain::same_model(m, bytes + 1, arch, sample), "other bytes are another model");
    check(!hyper::expert_brain::same_model(m, bytes, "qwen35moe", sample), "other arch is another model");
    check(!hyper::expert_brain::same_model(m, bytes, arch, "ffffff"), "other sample is another model");
}

void test_trim() {
    Map m;
    m.model_arch = "qwen4exp";
    m.model_sample = "x";
    m.entries.push_back(Entry{2, 5, 1.0f, 0ull, 1u, 0u});
    m.entries.push_back(Entry{0, 9, 3.0f, 0ull, 1u, 0u});
    m.entries.push_back(Entry{1, 1, 2.0f, 0ull, 1u, 0u});

    const int dropped = hyper::expert_brain::trim(m, 2);
    check_eq(dropped, 1, "trim drops one row past a cap of two");
    check_eq(static_cast<long long>(m.entries.size()), 2, "trim leaves the cap's count");
    // the two survivors are heat 3 (layer 0) and heat 2 (layer 1), ordered by (layer, expert)
    check_eq(m.entries[0].layer, 0, "first survivor is the lowest layer");
    check_eq(m.entries[0].expert, 9, "first survivor id");
    check_eq(m.entries[1].layer, 1, "second survivor is the next layer");
    check_eq(m.entries[1].expert, 1, "second survivor id");
}

void test_sanitize() {
    Map m;
    m.entries.push_back(Entry{0, 0, std::numeric_limits<float>::quiet_NaN(), 0ull, 1u, 1u});
    m.entries.push_back(Entry{0, 1, -2.0f, 0ull, 1u, 1u});
    m.entries.push_back(Entry{1, 1, 1.0f, 0ull, 1u, 1u});
    m.entries.push_back(Entry{1, 1, 4.0f, 0ull, 2u, 1u});  // duplicate, higher heat
    m.entries.push_back(Entry{2, 2, 0.5f, 0ull, 1u, 1u});

    const int dropped = hyper::expert_brain::sanitize(m);
    check_eq(dropped, 3, "sanitize drops NaN, negative and the duplicate");
    check_eq(static_cast<long long>(m.entries.size()), 2, "sanitize leaves two unique rows");
    bool found_dup = false;
    for (const Entry& e : m.entries) {
        if (e.layer == 1 && e.expert == 1) {
            found_dup = true;
            check(std::fabs(static_cast<double>(e.heat) - 4.0) <= 1e-6, "duplicate keeps the higher heat");
            check_eq(static_cast<long long>(e.visits), 2, "duplicate keeps the higher-heat row's visits");
        }
    }
    check(found_dup, "the duplicate row survives once");

    // visits clamp lives in the text parse: a value past unsigned's top lands on its top
    Map parsed;
    const std::string text =
        "hyper-expert-heat 1\n"
        "model-bytes 1\n"
        "model-arch qwen4exp\n"
        "model-layer 1\n"
        "model-expert 1\n"
        "model-routed 1\n"
        "model-sample x\n"
        "runs 0\n"
        "updated 0\n"
        "layer expert heat last_seen visits tier\n"
        "0 0 1.000000 5 5000000000 2\n";
    check(hyper::expert_brain::decode(text, parsed), "decode a record with an oversized visits count");
    check_eq(static_cast<long long>(parsed.entries.size()), 1, "the clamped record survives");
    if (!parsed.entries.empty())
        check_eq(static_cast<long long>(parsed.entries[0].visits),
                 static_cast<long long>(std::numeric_limits<unsigned int>::max()), "visits clamp to the top");
}

}  // namespace

int main() {
    test_round_trip();
    test_text_shape();
    test_decode_refusals();
    test_same_model();
    test_trim();
    test_sanitize();
    return hyper::test::report("heat_map");
}
