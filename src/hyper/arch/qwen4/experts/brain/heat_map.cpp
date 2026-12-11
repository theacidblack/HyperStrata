// src/hyper/arch/qwen4/experts/brain/heat_map.cpp - encode, decode and clean the tiered brain's heat map.
//
// The format is text so a person can read one and a diff shows what moved between two launches.  Every line
// is parsed strictly: a field count, a character or a range the reader does not recognise is a refusal, never
// a guess, because a heat map read half-wrong would order the tiers from a belief nobody measured.  The
// encoder writes the same shape it accepts, and refuses to write a map the reader could not read back.
//
// Encoding and decoding never touch a file, the card or the model: the caller owns the bytes on disk, this
// module owns their meaning.  save() is the one exception, and it writes only through a temp file and a rename.
#include "heat_map.hpp"

#include "platform/utf8_path.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hyper::expert_brain {
namespace {

constexpr const char* kHeader = "hyper-expert-heat";
constexpr const char* kColumns = "layer expert heat last_seen visits tier";

bool is_space(char c) { return c == ' ' || c == '\t'; }

// A text field is written on one line, so it may hold any byte but a space, a tab or a line break.
bool text_ok(const std::string& s) {
    for (char c : s)
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\0') return false;
    return true;
}

bool all_digits(const std::string& s, std::size_t from, std::size_t to) {
    if (from >= to) return false;
    for (std::size_t i = from; i < to; ++i)
        if (s[i] < '0' || s[i] > '9') return false;
    return true;
}

// u64: ASCII digits only, no sign, no overflow past the field's own maximum.
bool parse_u64(const std::string& s, unsigned long long& v) {
    if (!all_digits(s, 0, s.size())) return false;
    unsigned long long acc = 0;
    for (char c : s) {
        const unsigned d = static_cast<unsigned>(c - '0');
        if (acc > (std::numeric_limits<unsigned long long>::max() - d) / 10) return false;
        acc = acc * 10 + d;
    }
    v = acc;
    return true;
}

// int: an optional '-', then digits, and the result must fit an int.  A negative layer or expert is refused
// by the caller; this only reads the number.
bool parse_int(const std::string& s, int& v) {
    std::size_t i = 0;
    bool neg = false;
    if (!s.empty() && s[0] == '-') {
        neg = true;
        i = 1;
    }
    if (!all_digits(s, i, s.size())) return false;
    long long acc = 0;
    for (; i < s.size(); ++i) {
        acc = acc * 10 + (s[i] - '0');
        if (acc > static_cast<long long>(std::numeric_limits<int>::max()) + 1) return false;
    }
    if (neg) acc = -acc;
    if (acc < std::numeric_limits<int>::min() || acc > std::numeric_limits<int>::max()) return false;
    v = static_cast<int>(acc);
    return true;
}

// heat: a plain non-negative decimal - digits, optionally one '.', digits - with no sign, no exponent and no
// locale: the reader and the writer agree on '.' whatever the host's locale says.  The value must land in a
// finite float.
bool parse_heat(const std::string& s, float& v) {
    if (s.empty() || s.size() > 64) return false;
    std::size_t dot = s.find('.');
    if (dot == std::string::npos) {
        if (!all_digits(s, 0, s.size())) return false;
    } else {
        if (!all_digits(s, 0, dot) || !all_digits(s, dot + 1, s.size())) return false;
    }
    double acc = 0.0;
    for (std::size_t i = 0; i < (dot == std::string::npos ? s.size() : dot); ++i) acc = acc * 10 + (s[i] - '0');
    if (dot != std::string::npos) {
        double scale = 0.1;
        for (std::size_t i = dot + 1; i < s.size(); ++i) {
            acc += (s[i] - '0') * scale;
            scale *= 0.1;
        }
    }
    const float f = static_cast<float>(acc);
    if (!std::isfinite(f)) return false;
    v = f;
    return true;
}

// Six decimals, with '.' whatever the host's locale prints for a decimal point.  %.6f rounds the float the
// way the reader's decimal parse expects, so a value survives encode -> decode unchanged to six places.  A
// negative zero prints as a plain zero, because the reader refuses a sign.
std::string format_heat(float heat) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", heat == 0.f ? 0.0 : static_cast<double>(heat));
    for (char* p = buf; *p; ++p)
        if (*p == ',') *p = '.';
    return buf;
}

bool entry_ok(const Entry& e) {
    return e.layer >= 0 && e.expert >= 0 && std::isfinite(e.heat) && e.heat >= 0.f && e.tier <= 4;
}

// Split a record line on single spaces.  A doubled space or a trailing space yields an empty token, which the
// caller refuses rather than reading as a field.
bool split_fields(const std::string& line, std::vector<std::string>& out) {
    out.clear();
    std::size_t start = 0;
    for (std::size_t i = 0; i <= line.size(); ++i) {
        if (i == line.size() || line[i] == ' ') {
            if (i == start) return false;
            out.push_back(line.substr(start, i - start));
            start = i + 1;
        }
    }
    return true;
}

bool parse_record(const std::string& line, Entry& e) {
    std::vector<std::string> f;
    if (!split_fields(line, f) || f.size() != 6) return false;
    int layer = 0, expert = 0, tier = 0;
    if (!parse_int(f[0], layer) || !parse_int(f[1], expert)) return false;
    if (layer < 0 || expert < 0) return false;
    float heat = 0.f;
    if (!parse_heat(f[2], heat)) return false;
    unsigned long long last = 0, visits = 0;
    if (!parse_u64(f[3], last) || !parse_u64(f[4], visits)) return false;
    if (!parse_int(f[5], tier)) return false;
    if (tier < 0 || tier > 4) return false;
    if (visits > std::numeric_limits<unsigned int>::max()) visits = std::numeric_limits<unsigned int>::max();
    e.layer = layer;
    e.expert = expert;
    e.heat = heat;
    e.last_seen = last;
    e.visits = static_cast<unsigned int>(visits);
    e.tier = static_cast<unsigned char>(tier);
    return true;
}

}  // namespace

bool encode(const Map& m, std::string& out) {
    if (m.version <= 0 || m.version > Map::kSchema) return false;  // never stamp a schema this build cannot read
    if (m.entries.size() > static_cast<std::size_t>(Map::kMaxEntries)) return false;
    if (m.n_layer < 0 || m.n_expert < 0 || m.n_routed < 0) return false;
    if (!text_ok(m.model_arch) || !text_ok(m.model_sample)) return false;
    for (const Entry& e : m.entries)
        if (!entry_ok(e)) return false;

    std::string s;
    s.reserve(256 + m.entries.size() * 48);
    s += kHeader;
    s += ' ';
    s += std::to_string(m.version);
    s += '\n';
    s += "model-bytes ";
    s += std::to_string(m.model_bytes);
    s += "\nmodel-arch ";
    s += m.model_arch;
    s += "\nmodel-layer ";
    s += std::to_string(m.n_layer);
    s += "\nmodel-expert ";
    s += std::to_string(m.n_expert);
    s += "\nmodel-routed ";
    s += std::to_string(m.n_routed);
    s += "\nmodel-sample ";
    s += m.model_sample;
    s += "\nruns ";
    s += std::to_string(m.runs);
    s += "\nupdated ";
    s += std::to_string(m.updated);
    s += "\nrows-seen ";
    s += std::to_string(m.rows_seen);
    s += '\n';
    s += kColumns;
    s += '\n';
    for (const Entry& e : m.entries) {
        s += std::to_string(e.layer);
        s += ' ';
        s += std::to_string(e.expert);
        s += ' ';
        s += format_heat(e.heat);
        s += ' ';
        s += std::to_string(e.last_seen);
        s += ' ';
        s += std::to_string(e.visits);
        s += ' ';
        s += std::to_string(static_cast<unsigned>(e.tier));
        s += '\n';
    }
    out.swap(s);
    return true;
}

Verdict decode_why(const std::string& text, Map& out) {
    Map m;
    bool seen_bytes = false, seen_arch = false, seen_layer = false, seen_expert = false;
    bool seen_routed = false, seen_sample = false, seen_runs = false, seen_updated = false;
    bool seen_rows = false;
    bool have_header = false, have_columns = false;
    int records = 0;

    std::size_t pos = 0;
    while (pos <= text.size()) {
        std::size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();

        bool blank = true;
        for (char c : line)
            if (!is_space(c)) blank = false;
        if (blank) {
            if (nl == text.size()) break;
            continue;
        }

        if (!have_header) {
            const std::string prefix = std::string(kHeader) + " ";
            if (line.compare(0, prefix.size(), prefix) != 0) return Verdict::Malformed;
            int version = 0;
            if (!parse_int(line.substr(prefix.size()), version) || version <= 0) return Verdict::Malformed;
            if (version > Map::kSchema) return Verdict::NewerSchema;
            if (version != Map::kSchema) return Verdict::Malformed;  // no older schema exists
            m.version = version;
            have_header = true;
            continue;
        }

        if (!have_columns) {
            if (line == kColumns) {
                have_columns = true;
                continue;
            }
            // a key line: "name value", one space, then a value that holds no space
            const std::size_t sp = line.find(' ');
            if (sp == std::string::npos) return Verdict::Malformed;
            const std::string key = line.substr(0, sp);
            const std::string val = line.substr(sp + 1);
            if (!val.empty() && val[0] == ' ') return Verdict::Malformed;
            bool* seen = nullptr;
            if (key == "model-bytes") {
                seen = &seen_bytes;
                if (!parse_u64(val, m.model_bytes)) return Verdict::Malformed;
            } else if (key == "model-arch") {
                seen = &seen_arch;
                if (!text_ok(val)) return Verdict::Malformed;
                m.model_arch = val;
            } else if (key == "model-layer") {
                seen = &seen_layer;
                if (!parse_int(val, m.n_layer) || m.n_layer < 0) return Verdict::Malformed;
            } else if (key == "model-expert") {
                seen = &seen_expert;
                if (!parse_int(val, m.n_expert) || m.n_expert < 0) return Verdict::Malformed;
            } else if (key == "model-routed") {
                seen = &seen_routed;
                if (!parse_int(val, m.n_routed) || m.n_routed < 0) return Verdict::Malformed;
            } else if (key == "model-sample") {
                seen = &seen_sample;
                if (!text_ok(val)) return Verdict::Malformed;
                m.model_sample = val;
            } else if (key == "runs") {
                seen = &seen_runs;
                if (!parse_u64(val, m.runs)) return Verdict::Malformed;
            } else if (key == "updated") {
                seen = &seen_updated;
                if (!parse_u64(val, m.updated)) return Verdict::Malformed;
            } else if (key == "rows-seen") {
                if (seen_rows) return Verdict::Malformed;
                seen_rows = true;
                if (!parse_u64(val, m.rows_seen)) return Verdict::Malformed;
                continue;  // optional: a file from before the key existed simply has none
            } else {
                return Verdict::Malformed;  // a key this schema does not name
            }
            if (*seen) return Verdict::Malformed;  // a duplicate key is a malformed file
            *seen = true;
            continue;
        }

        // records
        if (records >= Map::kMaxEntries) return Verdict::Malformed;  // refuse, never truncate
        Entry e;
        if (!parse_record(line, e)) return Verdict::Malformed;
        m.entries.push_back(e);
        ++records;
        if (nl == text.size()) break;
    }

    if (!have_header || !have_columns) return Verdict::Malformed;
    // model-sample is optional so a file written before the key existed still reads; the identity check then
    // treats a missing sample as "unknown", which same_model() accepts.
    if (!(seen_bytes && seen_arch && seen_layer && seen_expert && seen_routed && seen_runs && seen_updated))
        return Verdict::Malformed;

    sanitize(m);
    out = std::move(m);
    return Verdict::Ok;
}

bool decode(const std::string& text, Map& out) { return decode_why(text, out) == Verdict::Ok; }

const char* verdict_line(Verdict v) {
    switch (v) {
        case Verdict::Ok: return "heat map: accepted";
        case Verdict::Malformed: return "heat map: not a heat map, ignored";
        case Verdict::NewerSchema: return "heat map: newer schema than this build reads, ignored";
        case Verdict::OtherModel: return "heat map: another model, ignored";
        case Verdict::NoRows: return "heat map: read, no survivable row, ignored";
    }
    return "heat map: ignored";
}

Verdict load(const std::string& text, unsigned long long model_bytes, const std::string& arch,
             const std::string& sample, unsigned long long rows_now, Map& out) {
    Map m;
    const Verdict v = decode_why(text, m);
    if (v != Verdict::Ok) return v;
    if (!same_model(m, model_bytes, arch, sample)) return Verdict::OtherModel;
    // the file's heat was written rows_seen rows into that run; decay it by the rows since, so a stale file
    // starts the cache colder than a fresh one instead of seeding it with yesterday's ranking.
    if (rows_now > m.rows_seen) decay(m, rows_now - m.rows_seen);
    if (m.entries.empty()) return Verdict::NoRows;
    out = std::move(m);
    return Verdict::Ok;
}

bool same_model(const Map& m, unsigned long long model_bytes, const std::string& arch,
                const std::string& sample) {
    if (m.model_bytes != model_bytes || m.model_arch != arch) return false;
    // a file with no sample line predates the key; accept it rather than stranding an older map
    if (!m.model_sample.empty() && m.model_sample != sample) return false;
    return true;
}

int sanitize(Map& m) {
    const std::size_t before = m.entries.size();

    std::vector<Entry> kept;
    kept.reserve(m.entries.size());
    for (Entry e : m.entries) {
        if (!std::isfinite(e.heat) || e.heat < 0.f) continue;
        if (e.layer < 0 || e.expert < 0) continue;
        if (e.tier > 4) e.tier = 4;
        // one row per (layer, expert): the higher heat wins, a tie keeps the first seen
        auto it = std::find_if(kept.begin(), kept.end(), [&e](const Entry& k) {
            return k.layer == e.layer && k.expert == e.expert;
        });
        if (it == kept.end()) {
            kept.push_back(e);
        } else if (e.heat > it->heat) {
            *it = e;
        }
    }
    m.entries.swap(kept);
    return static_cast<int>(before - m.entries.size());
}

int trim(Map& m, int max_entries) {
    int cap = max_entries;
    if (cap < 0) cap = 0;
    if (cap > Map::kMaxEntries) cap = Map::kMaxEntries;
    const std::size_t before = m.entries.size();
    sanitize(m);

    if (m.entries.size() > static_cast<std::size_t>(cap)) {
        // the rows that survive are the highest heat; a tie keeps the lower (layer, expert), so the choice is
        // the same on every run and on every machine
        std::vector<std::size_t> order(m.entries.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&m](std::size_t a, std::size_t b) {
            const Entry& x = m.entries[a];
            const Entry& y = m.entries[b];
            if (x.heat != y.heat) return x.heat > y.heat;
            if (x.layer != y.layer) return x.layer < y.layer;
            return x.expert < y.expert;
        });
        std::vector<char> keep(m.entries.size(), 0);
        for (std::size_t i = 0; i < static_cast<std::size_t>(cap); ++i) keep[order[i]] = 1;
        std::vector<Entry> rows;
        rows.reserve(static_cast<std::size_t>(cap));
        for (std::size_t i = 0; i < m.entries.size(); ++i)
            if (keep[i]) rows.push_back(m.entries[i]);
        m.entries.swap(rows);
    }

    std::sort(m.entries.begin(), m.entries.end(), [](const Entry& a, const Entry& b) {
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    return static_cast<int>(before - m.entries.size());
}

int trim(Map& m) { return trim(m, Map::kMaxEntries); }

std::vector<Key> top_entries(const Map& m, std::size_t n) {
    std::vector<Key> keys;
    if (n == 0) return keys;
    std::vector<const Entry*> rows;
    rows.reserve(m.entries.size());
    for (const Entry& e : m.entries) rows.push_back(&e);
    std::stable_sort(rows.begin(), rows.end(), [](const Entry* a, const Entry* b) {
        if (a->heat != b->heat) return a->heat > b->heat;
        if (a->layer != b->layer) return a->layer < b->layer;
        return a->expert < b->expert;
    });
    const std::size_t take = n < rows.size() ? n : rows.size();
    keys.reserve(take);
    for (std::size_t i = 0; i < take; ++i) keys.push_back(Key{rows[i]->layer, rows[i]->expert});
    return keys;
}

std::size_t Map::top_256_overlap(const Map& other) const {
    std::vector<Key> a = top_entries(*this, kTopOverlap);
    std::vector<Key> b = top_entries(other, kTopOverlap);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    // both maps are one row per (layer, expert), so a plain intersection counts shared pairs once
    std::size_t shared = 0;
    std::size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            ++shared;
            ++i;
            ++j;
        } else if (a[i] < b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return shared;
}

void decay(Map& m, unsigned long long rows, double half_life_rows) {
    if (rows == 0 || !(half_life_rows > 0.0)) return;
    const double f = std::exp(-static_cast<double>(rows) / half_life_rows);
    if (!std::isfinite(f)) return;
    const double top = static_cast<double>(std::numeric_limits<float>::max());
    for (Entry& e : m.entries) {
        const double h = static_cast<double>(e.heat) * f;
        e.heat = h > top ? std::numeric_limits<float>::max() : static_cast<float>(h);
        if (!(e.heat > 0.f)) e.heat = 0.f;  // a decayed-to-zero row stays zero, never a denormal below it
    }
}

namespace {

// (layer, expert) packed into one key for the merge's index: both are non-negative ints.
unsigned long long merge_key(const Entry& e) {
    return (static_cast<unsigned long long>(static_cast<unsigned int>(e.layer)) << 32) |
           static_cast<unsigned int>(e.expert);
}

}  // namespace

int merge(Map& dst, const Map& src, unsigned long long rows, double half_life_rows) {
    decay(dst, rows, half_life_rows);
    Map s = src;
    decay(s, rows, half_life_rows);

    std::unordered_map<unsigned long long, std::size_t> at;
    at.reserve(dst.entries.size() * 2 + 8);
    for (std::size_t i = 0; i < dst.entries.size(); ++i) at[merge_key(dst.entries[i])] = i;

    const unsigned long long visits_top = std::numeric_limits<unsigned int>::max();
    int added = 0;
    for (const Entry& e : s.entries) {
        auto it = at.find(merge_key(e));
        if (it == at.end()) {
            at[merge_key(e)] = dst.entries.size();
            dst.entries.push_back(e);
            ++added;
            continue;
        }
        Entry& d = dst.entries[it->second];
        // the hotter heat wins; an equal heat goes to the row seen more often, so a stale high-heat row cannot
        // outrank one that earned the same heat across more visits
        const bool src_wins = e.heat > d.heat || (e.heat == d.heat && e.visits > d.visits);
        const unsigned long long visits = static_cast<unsigned long long>(d.visits) + e.visits;
        const unsigned long long last = d.last_seen > e.last_seen ? d.last_seen : e.last_seen;
        if (src_wins) d = e;  // keep the winning row's tier and last_seen
        d.visits = visits > visits_top ? static_cast<unsigned int>(visits_top) : static_cast<unsigned int>(visits);
        d.last_seen = last;
    }

    std::sort(dst.entries.begin(), dst.entries.end(), [](const Entry& a, const Entry& b) {
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    return added;
}

int fold_session(Map& m, const std::uint32_t* counts, std::size_t layers, std::size_t n_expert,
                 unsigned long long rows, unsigned long long clock, double heat_per_use,
                 double half_life_rows, bool count_visits) {
    if (counts == nullptr || n_expert == 0) return 0;
    if (layers > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        n_expert > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return 0;  // an Entry names its pair in an int; a wider map is not this format
    // The same half-life the reader and the merge use: a map folded late starts from what it would have been had
    // nobody used it since, then this session's counts add on top.
    decay(m, rows, half_life_rows);

    std::unordered_map<unsigned long long, std::size_t> at;
    at.reserve(m.entries.size() * 2 + 8);
    for (std::size_t i = 0; i < m.entries.size(); ++i) at[merge_key(m.entries[i])] = i;

    double per_use = heat_per_use;
    if (!(per_use > 0.0) || !std::isfinite(per_use)) per_use = 0.0;  // a refused rate adds no heat, only visits
    const double top = static_cast<double>(std::numeric_limits<float>::max());
    const unsigned long long visits_top = std::numeric_limits<unsigned int>::max();
    int added = 0;
    for (std::size_t il = 0; il < layers; ++il) {
        for (std::size_t e = 0; e < n_expert; ++e) {
            const std::uint32_t count = counts[il * n_expert + e];
            if (count == 0) continue;
            const unsigned long long key =
                (static_cast<unsigned long long>(static_cast<unsigned int>(il)) << 32) |
                static_cast<unsigned int>(e);
            auto it = at.find(key);
            if (it == at.end()) {
                Entry row;
                row.layer = static_cast<int>(il);
                row.expert = static_cast<int>(e);
                const double h = static_cast<double>(count) * per_use;
                row.heat = h > top ? std::numeric_limits<float>::max() : static_cast<float>(h);
                row.visits = count_visits
                                 ? static_cast<unsigned int>(std::min<unsigned long long>(count, visits_top))
                                 : 0u;
                row.last_seen = clock;
                row.tier = static_cast<unsigned char>(Tier::Out);
                at[key] = m.entries.size();
                m.entries.push_back(row);
                ++added;
                continue;
            }
            Entry& d = m.entries[it->second];
            const double h = static_cast<double>(d.heat) + static_cast<double>(count) * per_use;
            d.heat = h > top ? std::numeric_limits<float>::max() : static_cast<float>(h);
            if (!(d.heat > 0.f)) d.heat = 0.f;  // a refused rate on a zero row stays a plain zero
            if (count_visits) {
                const unsigned long long visits = static_cast<unsigned long long>(d.visits) + count;
                d.visits = static_cast<unsigned int>(visits > visits_top ? visits_top : visits);
            }
            if (clock > d.last_seen) d.last_seen = clock;
        }
    }
    std::sort(m.entries.begin(), m.entries.end(), [](const Entry& a, const Entry& b) {
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    return added;
}

bool save(const std::string& path, const Map& m) {
    std::string text;
    if (!encode(m, text)) {
        std::fprintf(stderr, "hyper: heat map: not written, the map did not encode (%s)\n", path.c_str());
        return false;
    }
    const std::string tmp = path + ".tmp";
    std::FILE* f = hyper::platform::fopen_utf8(tmp.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "hyper: heat map: cannot write %s\n", tmp.c_str());
        return false;
    }
    bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (ok) {
#if defined(_WIN32)
        std::wstring wt, wf;
        ok = hyper::platform::path_wide_utf8(tmp, wt) && hyper::platform::path_wide_utf8(path, wf) &&
             MoveFileExW(wt.c_str(), wf.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
        ok = std::rename(tmp.c_str(), path.c_str()) == 0;
#endif
    }
    if (!ok) {
        std::remove(tmp.c_str());
        std::fprintf(stderr, "hyper: heat map: not written, %s\n", path.c_str());
        return false;
    }
    return true;
}

}  // namespace hyper::expert_brain
