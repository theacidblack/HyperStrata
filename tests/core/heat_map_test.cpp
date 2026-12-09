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

#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {
using hyper::expert_brain::Entry;
using hyper::expert_brain::Key;
using hyper::expert_brain::Map;
using hyper::expert_brain::Verdict;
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

// A schema this build does not know is refused by name, not misparsed; an older file with no sample line stays
// readable, and the version field carries the number the text declared.
void test_schema_version() {
    Map base = sample_map();
    std::string good;
    check(hyper::expert_brain::encode(base, good), "encode a good map for the schema case");

    Map out;
    {
        std::string newer = good;
        newer.replace(0, std::string("hyper-expert-heat 1").size(), "hyper-expert-heat 2");
        check_eq(static_cast<long long>(hyper::expert_brain::decode_why(newer, out)),
                 static_cast<long long>(Verdict::NewerSchema), "a newer schema is named, not guessed");
        check(!hyper::expert_brain::decode(newer, out), "a newer schema is still a refusal to decode");
        const std::string line = hyper::expert_brain::verdict_line(Verdict::NewerSchema);
        check(line.find("schema") != std::string::npos, "the newer-schema line says schema");
    }
    {
        Map round;
        check(hyper::expert_brain::decode(good, round), "decode keeps the current schema readable");
        check_eq(round.version, Map::kSchema, "the decoded version is the current schema");
    }
    {
        Map newer = base;
        newer.version = Map::kSchema + 1;
        std::string text;
        check(!hyper::expert_brain::encode(newer, text), "encode refuses to stamp a newer schema");
    }

    // the pre-sample format: every identity key but model-sample, and no rows-seen line
    const std::string old_text =
        "hyper-expert-heat 1\n"
        "model-bytes 1\n"
        "model-arch qwen4exp\n"
        "model-layer 1\n"
        "model-expert 1\n"
        "model-routed 1\n"
        "runs 0\n"
        "updated 0\n"
        "layer expert heat last_seen visits tier\n"
        "0 0 2.000000 1 1 1\n";
    Map old;
    check_eq(static_cast<long long>(hyper::expert_brain::decode_why(old_text, old)),
             static_cast<long long>(Verdict::Ok), "a file with no model-sample line still decodes");
    check(hyper::expert_brain::same_model(old, 1ull, "qwen4exp", "a1b2c3d4e5f6"),
          "a missing sample is unknown, not another model");
    check_eq(old.rows_seen, 0ull, "a missing rows-seen line reads as zero");
}

void test_identity_mismatch() {
    Map base = sample_map();
    std::string text;
    check(hyper::expert_brain::encode(base, text), "encode for the identity case");

    Map out;
    const Verdict wrong_sample = hyper::expert_brain::load(text, base.model_bytes, base.model_arch,
                                                          "ffffffffffff", 0ull, out);
    check_eq(static_cast<long long>(wrong_sample), static_cast<long long>(Verdict::OtherModel),
             "a different sample hash is another model");
    check(out.entries.empty(), "a refused identity seeds nothing");
    check_eq(static_cast<long long>(hyper::expert_brain::load(text, base.model_bytes + 1, base.model_arch,
                                                             base.model_sample, 0ull, out)),
             static_cast<long long>(Verdict::OtherModel), "a different byte count is another model");

    Map seeded;
    check_eq(static_cast<long long>(hyper::expert_brain::load(text, base.model_bytes, base.model_arch,
                                                             base.model_sample, 0ull, seeded)),
             static_cast<long long>(Verdict::Ok), "the same identity loads");
    check_eq(static_cast<long long>(seeded.entries.size()),
             static_cast<long long>(base.entries.size()), "the matching file seeds the map");

    // a stale file decays on load, a fresh one does not
    Map decayed;
    check_eq(static_cast<long long>(hyper::expert_brain::load(text, base.model_bytes, base.model_arch,
                                                             base.model_sample, 1000ull, decayed)),
             static_cast<long long>(Verdict::Ok), "load accepts a rows-seen clock");
    if (!decayed.entries.empty())
        check(decayed.entries[0].heat < seeded.entries[0].heat, "a stale file loads colder than a fresh one");
}

// The writer leaves the target in one piece: a .tmp that is flushed and renamed over it, and nothing behind.
void test_atomic_write() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() /
                         ("hyper-heat-map-test-" +
                          std::to_string((unsigned long long) std::chrono::steady_clock::now()
                                             .time_since_epoch()
                                             .count()));
    std::error_code ec;
    fs::create_directories(dir, ec);
    const std::string path = (dir / "heat.txt").string();
    const std::string tmp = path + ".tmp";

    Map m = sample_map();
    check(hyper::expert_brain::save(path, m), "save writes the map");
    check(fs::exists(path), "the target exists after save");
    check(!fs::exists(tmp), "atomic write leaves no .tmp behind");

    std::string text;
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        char buf[4096];
        std::size_t got = 0;
        while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, got);
        std::fclose(f);
    }
    Map back;
    check(hyper::expert_brain::decode(text, back), "the saved file decodes");
    check_eq(static_cast<long long>(back.entries.size()), static_cast<long long>(m.entries.size()),
             "the saved file keeps every row");

    // a path under a directory that does not exist is a one-line failure, never a throw
    const std::string missing = (dir / "no-such-dir" / "heat.txt").string();
    check(!hyper::expert_brain::save(missing, m), "save into a missing directory fails");
    check(!fs::exists(missing + ".tmp"), "a failed save leaves no .tmp");

    fs::remove_all(dir, ec);
}

void test_decay() {
    Map m;
    m.entries.push_back(Entry{0, 0, 4.0f, 0ull, 1u, 1u});
    m.entries.push_back(Entry{0, 1, 2.0f, 0ull, 1u, 1u});

    Map same = m;
    hyper::expert_brain::decay(same, 0, 1000.0);
    check(same.entries[0].heat == m.entries[0].heat, "zero rows decay nothing");

    Map once = m;
    hyper::expert_brain::decay(once, 1000, 1000.0);
    check(std::fabs(static_cast<double>(once.entries[0].heat) - 4.0 * std::exp(-1.0)) <= 1e-5,
          "one half-life leaves e^-1 of the heat");
    Map twice = m;
    hyper::expert_brain::decay(twice, 2000, 1000.0);
    check(twice.entries[0].heat < once.entries[0].heat, "more rows decay further");
    check(twice.entries[1].heat < once.entries[1].heat, "every row decays, not just the hottest");

    Map gone = m;
    hyper::expert_brain::decay(gone, 1000000000ull, 1.0);
    check(gone.entries[0].heat == 0.f, "a decay under the float floor lands on zero");
}

void test_top_entries() {
    Map m;
    m.entries.push_back(Entry{2, 5, 1.0f, 0ull, 1u, 0u});
    m.entries.push_back(Entry{0, 9, 3.0f, 0ull, 1u, 0u});
    m.entries.push_back(Entry{1, 1, 2.0f, 0ull, 1u, 0u});

    const std::vector<Key> top2 = hyper::expert_brain::top_entries(m, 2);
    check_eq(static_cast<long long>(top2.size()), 2, "top_entries returns n rows");
    check_eq(top2[0].layer, 0, "the hottest row is first");
    check_eq(top2[0].expert, 9, "the hottest row's expert id");
    check_eq(top2[1].layer, 1, "the second row is the next hottest");
    check_eq(top2[1].expert, 1, "the second row's expert id");

    const std::vector<Key> all = hyper::expert_brain::top_entries(m, 10);
    check_eq(static_cast<long long>(all.size()), 3, "top_entries is capped by the map's size");
    check(hyper::expert_brain::top_entries(m, 0).empty(), "zero asks for nothing");

    // a tie on heat keeps the lower (layer, expert)
    Map tie;
    tie.entries.push_back(Entry{1, 0, 5.0f, 0ull, 1u, 0u});
    tie.entries.push_back(Entry{0, 1, 5.0f, 0ull, 1u, 0u});
    const std::vector<Key> tied = hyper::expert_brain::top_entries(tie, 1);
    check_eq(tied[0].layer, 0, "a heat tie keeps the lower layer");
    check_eq(tied[0].expert, 1, "a heat tie keeps the lower expert at that layer");
}

void test_overlap() {
    Map a;
    a.entries.push_back(Entry{0, 0, 5.0f, 0ull, 1u, 0u});
    a.entries.push_back(Entry{0, 1, 4.0f, 0ull, 1u, 0u});
    a.entries.push_back(Entry{1, 0, 3.0f, 0ull, 1u, 0u});

    Map b;
    b.entries.push_back(Entry{0, 0, 5.0f, 0ull, 1u, 0u});
    b.entries.push_back(Entry{0, 2, 4.0f, 0ull, 1u, 0u});

    check_eq(static_cast<long long>(a.top_256_overlap(b)), 1, "one shared pair in the small maps");
    check_eq(static_cast<long long>(a.top_256_overlap(a)), 3, "a map overlaps itself completely");

    // 400 rows a side: A is experts 0..399, B is 100..499, both heat descending, so each top 256 shares 156
    Map big_a, big_b;
    for (int e = 0; e < 400; ++e) big_a.entries.push_back(Entry{0, e, (float) (1000 - e), 0ull, 1u, 0u});
    for (int e = 100; e < 500; ++e) big_b.entries.push_back(Entry{0, e, (float) (1000 - e), 0ull, 1u, 0u});
    check_eq(static_cast<long long>(big_a.top_256_overlap(big_b)), 156,
             "only the shared part of two top-256 sets counts");
}

void test_merge() {
    Map dst;
    dst.entries.push_back(Entry{0, 0, 5.0f, 1ull, 1u, 1u});
    Map src;
    src.entries.push_back(Entry{0, 0, 5.0f, 9ull, 7u, 4u});   // equal heat, more visits: wins the tie
    src.entries.push_back(Entry{1, 1, 2.0f, 0ull, 2u, 2u});  // new pair

    const int added = hyper::expert_brain::merge(dst, src, 0, 1000.0);
    check_eq(added, 1, "merge counts only the new pairs");
    check_eq(static_cast<long long>(dst.entries.size()), 2, "merge keeps one row per pair");
    if (!dst.entries.empty()) {
        check_eq(dst.entries[0].tier, 4, "the row with more visits wins a heat tie");
        check_eq(static_cast<long long>(dst.entries[0].visits), 8, "visits add across a merge");
        check_eq(static_cast<long long>(dst.entries[0].last_seen), 9, "the later last_seen survives");
    }

    // a hotter row wins outright, whatever its visits
    Map hot;
    hot.entries.push_back(Entry{0, 0, 5.0f, 1ull, 1u, 1u});
    Map cold;
    cold.entries.push_back(Entry{0, 0, 1.0f, 9ull, 90u, 4u});
    hyper::expert_brain::merge(hot, cold, 0, 1000.0);
    check_eq(hot.entries[0].tier, 1, "the hotter row keeps its tier");
    check_eq(static_cast<long long>(hot.entries[0].visits), 91, "its visits still add");
}

}  // namespace

int main() {
    test_round_trip();
    test_text_shape();
    test_decode_refusals();
    test_same_model();
    test_trim();
    test_sanitize();
    test_schema_version();
    test_identity_mismatch();
    test_atomic_write();
    test_decay();
    test_top_entries();
    test_overlap();
    test_merge();
    return hyper::test::report("heat_map");
}
