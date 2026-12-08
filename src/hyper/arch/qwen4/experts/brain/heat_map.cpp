// src/hyper/arch/qwen4/experts/brain/heat_map.cpp - encode, decode and clean the tiered brain's heat map.
//
// The format is text so a person can read one and a diff shows what moved between two launches.  Every line
// is parsed strictly: a field count, a character or a range the reader does not recognise is a refusal, never
// a guess, because a heat map read half-wrong would order the tiers from a belief nobody measured.  The
// encoder writes the same shape it accepts, and refuses to write a map the reader could not read back.
//
// Nothing here touches a file, the card or the model: the caller owns the bytes on disk, this module owns
// their meaning.
#include "heat_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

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
    if (m.entries.size() > static_cast<std::size_t>(Map::kMaxEntries)) return false;
    if (m.n_layer < 0 || m.n_expert < 0 || m.n_routed < 0) return false;
    if (!text_ok(m.model_arch) || !text_ok(m.model_sample)) return false;
    for (const Entry& e : m.entries)
        if (!entry_ok(e)) return false;

    std::string s;
    s.reserve(256 + m.entries.size() * 48);
    s += kHeader;
    s += ' ';
    s += std::to_string(Map::kSchema);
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

bool decode(const std::string& text, Map& out) {
    Map m;
    bool seen_bytes = false, seen_arch = false, seen_layer = false, seen_expert = false;
    bool seen_routed = false, seen_sample = false, seen_runs = false, seen_updated = false;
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
            const std::string want = std::string(kHeader) + " " + std::to_string(Map::kSchema);
            if (line != want) return false;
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
            if (sp == std::string::npos) return false;
            const std::string key = line.substr(0, sp);
            const std::string val = line.substr(sp + 1);
            if (!val.empty() && val[0] == ' ') return false;
            bool* seen = nullptr;
            if (key == "model-bytes") {
                seen = &seen_bytes;
                if (!parse_u64(val, m.model_bytes)) return false;
            } else if (key == "model-arch") {
                seen = &seen_arch;
                if (!text_ok(val)) return false;
                m.model_arch = val;
            } else if (key == "model-layer") {
                seen = &seen_layer;
                if (!parse_int(val, m.n_layer) || m.n_layer < 0) return false;
            } else if (key == "model-expert") {
                seen = &seen_expert;
                if (!parse_int(val, m.n_expert) || m.n_expert < 0) return false;
            } else if (key == "model-routed") {
                seen = &seen_routed;
                if (!parse_int(val, m.n_routed) || m.n_routed < 0) return false;
            } else if (key == "model-sample") {
                seen = &seen_sample;
                if (!text_ok(val)) return false;
                m.model_sample = val;
            } else if (key == "runs") {
                seen = &seen_runs;
                if (!parse_u64(val, m.runs)) return false;
            } else if (key == "updated") {
                seen = &seen_updated;
                if (!parse_u64(val, m.updated)) return false;
            } else {
                return false;  // a key this schema does not name
            }
            if (*seen) return false;  // a duplicate key is a malformed file
            *seen = true;
            continue;
        }

        // records
        if (records >= Map::kMaxEntries) return false;  // refuse, never truncate
        Entry e;
        if (!parse_record(line, e)) return false;
        m.entries.push_back(e);
        ++records;
        if (nl == text.size()) break;
    }

    if (!have_header || !have_columns) return false;
    if (!(seen_bytes && seen_arch && seen_layer && seen_expert && seen_routed && seen_sample && seen_runs &&
          seen_updated))
        return false;

    sanitize(m);
    out = std::move(m);
    return true;
}

bool same_model(const Map& m, unsigned long long model_bytes, const std::string& arch,
                const std::string& sample) {
    return m.model_bytes == model_bytes && m.model_arch == arch && m.model_sample == sample;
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

}  // namespace hyper::expert_brain
