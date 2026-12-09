// src/hyper/arch/qwen4/runtime/cpu_pin_list.hpp - the host parser's CPU pin list helper.
//
// A CPU pin names logical processors, never physical cores.  This file turns one flag value into
// an ascending, unique list of logical processor numbers.  It is pure: it takes the processors the
// process may use and returns the chosen ones, or one sentence that says why the text is refused.
// main.cpp owns the flag and the mask.  This file owns the meaning of the text.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace hyper::hostcli {

// One pin value as logical processor numbers.
// `available` holds the logical processors the process may use, ascending.
// A value has one of two forms:
//   a count N: the N highest numbered entries in `available`; a bare 0 is logical processor 0.
//   a list: numbers and ranges of numbers, as 4,6,8,10,12,14 or 4-15.
// Spaces are ignored around a number and around a range.
// The result is ascending and unique.  A repeated number is one processor.
// Returns false and fills `why` with one sentence when the text names no processor, a number that
// the process may not use, or a range whose end is below its start.
inline bool parse_cpu_pin(const std::string& spec, const std::vector<int>& available,
                          std::vector<int>& out, std::string* why) {
    out.clear();
    std::vector<int> pick;   // filled first; out is written only when the whole value parses
    const auto trim = [](const std::string& s) {
        size_t b = 0, e = s.size();
        while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t')) --e;
        return s.substr(b, e - b);
    };
    const auto number = [](const std::string& s, int& v) {
        if (s.empty() || s.size() > 9) return false;
        for (const char ch : s)
            if (ch < '0' || ch > '9') return false;
        v = std::atoi(s.c_str());
        return true;
    };
    const auto holds = [&](int v) {
        return std::binary_search(available.begin(), available.end(), v);
    };
    const std::string text = trim(spec);
    if (text.empty()) {
        if (why) *why = "the value is empty, logical processor numbers are needed";
        return false;
    }
    if (text.find(',') == std::string::npos && text.find('-') == std::string::npos) {
        int n = 0;
        if (!number(text, n)) {
            if (why) *why = "\"" + text + "\" is not a count or a list of logical processor numbers";
            return false;
        }
        if (n == 0) {
            if (!holds(0)) {
                if (why) *why = "logical processor 0 is not one the process may use";
                return false;
            }
            pick.push_back(0);
            out = std::move(pick);
            return true;
        }
        if (available.empty()) {
            if (why) *why = "the process may use no logical processor";
            return false;
        }
        if (n > (int) available.size()) n = (int) available.size();
        for (int i = (int) available.size() - n; i < (int) available.size(); ++i)
            pick.push_back(available[(size_t) i]);
        out = std::move(pick);
        return true;
    }
    size_t at = 0;
    while (at <= text.size()) {
        size_t comma = text.find(',', at);
        if (comma == std::string::npos) comma = text.size();
        const std::string tok = trim(text.substr(at, comma - at));
        at = comma + 1;
        if (tok.empty()) {
            if (why) *why = "an empty entry in \"" + text + "\" names no logical processor";
            return false;
        }
        const size_t dash = tok.find('-');
        int first = 0, last = 0;
        if (dash == std::string::npos) {
            if (!number(tok, first)) {
                if (why) *why = "\"" + tok + "\" is not a logical processor number";
                return false;
            }
            last = first;
        } else {
            const std::string a = trim(tok.substr(0, dash));
            const std::string b = trim(tok.substr(dash + 1));
            if (!number(a, first) || !number(b, last)) {
                if (why) *why = "\"" + tok + "\" is not a logical processor number or a range of them";
                return false;
            }
            if (last < first) {
                if (why) *why = "\"" + tok + "\" ends below where it starts";
                return false;
            }
        }
        for (int c = first; c <= last; ++c) {
            if (!holds(c)) {
                if (why)
                    *why = "logical processor " + std::to_string(c) +
                           " is not one the process may use";
                return false;
            }
            pick.push_back(c);
        }
        if (comma == text.size()) break;
    }
    std::sort(pick.begin(), pick.end());
    pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
    if (pick.empty()) {
        if (why) *why = "no logical processor chosen";
        return false;
    }
    out = std::move(pick);
    return true;
}

// Keep only the chosen processors that `available` allows.
// A pin may never widen the mask the process already has.  One chosen number outside `available`
// refuses the whole choice, and `chosen` is left empty.  Returns false and fills `why` on a refusal.
inline bool narrow_to_allowed(const std::vector<int>& available, std::vector<int>& chosen, std::string* why) {
    for (const int v : chosen) {
        if (!std::binary_search(available.begin(), available.end(), v)) {
            if (why) *why = "logical processor " + std::to_string(v) + " is not one the process may use";
            chosen.clear();
            return false;
        }
    }
    return true;
}

// The default pin when the operator gives no --cpu-threads: keep the first physical cores for the system and run
// on the rest.  `core_of[i]` is the physical core of `available[i]`, or the processor's own number when a platform
// cannot report cores (the caller then says the topology was assumed).  The chosen order is one logical processor
// for each kept core in ascending core order, then the siblings of those cores, so a count taken from the front of
// this list spreads over cores before it stacks two threads on one core's execution units.  Returns false and fills
// `why` only when the map does not cover the processors; a caller that passes a full map always gets a set.
inline bool default_cpu_pin(const std::vector<int>& available, const std::vector<int>& core_of,
                            std::vector<int>& out, int& reserved_cores, std::string* why) {
    out.clear();
    reserved_cores = 0;
    if (available.empty() || available.size() != core_of.size()) {
        if (why) *why = "the core map does not cover the processors the process may use";
        return false;
    }
    // One group a physical core, groups in ascending core order, each group's own processors ascending.
    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(available.size());
    for (size_t i = 0; i < available.size(); ++i) pairs.emplace_back(core_of[i], available[i]);
    std::sort(pairs.begin(), pairs.end());
    std::vector<int> ids;
    std::vector<std::vector<int>> groups;
    for (const auto& p : pairs) {
        if (ids.empty() || ids.back() != p.first) {
            ids.push_back(p.first);
            groups.emplace_back();
        }
        groups.back().push_back(p.second);
    }
    // The reserve rule: the two lowest cores are kept for the system.  If that leaves fewer than two usable
    // processors, keep one core; if even that leaves fewer than two, keep none.  A machine never loses every
    // processor it has to the system, and two threads are the point of running the engine at all.
    const auto kept_after = [&](int reserve) {
        size_t kept = available.size();
        for (int i = 0; i < reserve && i < (int) groups.size(); ++i) kept -= groups[(size_t) i].size();
        return kept;
    };
    int reserve = 2;
    if (kept_after(2) < 2) reserve = 1;
    if (kept_after(1) < 2) reserve = 0;
    reserved_cores = std::min<int>(reserve, (int) groups.size());
    // Rank 0 of every kept core first, then rank 1 (each core's SMT sibling), and so on.
    size_t deepest = 0;
    for (const auto& g : groups) deepest = std::max(deepest, g.size());
    for (size_t rank = 0; rank < deepest; ++rank)
        for (size_t c = (size_t) reserved_cores; c < groups.size(); ++c)
            if (rank < groups[c].size()) out.push_back(groups[c][rank]);
    if (out.empty()) {   // a guard, not a path: every core reserved would mean keeping every processor
        out = available;
        reserved_cores = 0;
    }
    if (why) {
        if (reserved_cores >= 2) *why = "the first two physical cores are kept for the system";
        else if (reserved_cores == 1) *why = "the first physical core is kept for the system, two would leave too few";
        else *why = "no core is kept for the system, one would leave too few";
    }
    return true;
}

}  // namespace hyper::hostcli