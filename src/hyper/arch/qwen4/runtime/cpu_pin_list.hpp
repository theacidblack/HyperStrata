// src/hyper/arch/qwen4/runtime/cpu_pin_list.hpp - the host parser's CPU pin list helper, the topology reader
// and the grouping by physical core.
//
// A CPU pin names logical processors, never physical cores.  This file turns one flag value into
// an ascending, unique list of logical processor numbers.  The parser is pure: it takes the processors the
// process may use and returns the chosen ones, or one sentence that says why the text is refused.
// main.cpp owns the flag and the mask.  This file owns the meaning of the text, the physical core of every
// processor the process may use, and the grouping by core the default pin and the worker count share.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#elif defined(__linux__)
#include <sched.h>
#endif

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

// The logical processors the process may use, ascending: the mask the launcher, the container or the default pin
// has left it with.  Empty when the platform cannot answer, which the callers treat as "assume one core a
// processor" or "count nothing".
inline std::vector<int> process_logical() {
    std::vector<int> available;
#ifdef _WIN32
    DWORD_PTR allowed = 0, system_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system_mask) || allowed == 0) return available;
    for (int lp = 0; lp < (int) (8 * sizeof(DWORD_PTR)); ++lp)
        if ((allowed >> lp) & 1) available.push_back(lp);
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return available;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &set)) available.push_back(c);
#endif
    return available;
}

// The physical core of every allowed logical processor, for the default pin.  One record a core on Windows and
// one sysfs file a processor on Linux; a core is named by its lowest processor, so "the first cores" means the
// lowest numbered ones whatever order the system lists them in.  False when the platform cannot be read or the
// records do not cover every allowed processor: the caller then assumes one core a processor and says so.
#ifdef _WIN32
inline bool topology_core_of(const std::vector<int>& available, std::vector<int>& core_of) {
    DWORD len = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len) || len == 0) return false;
    std::vector<size_t> bytes((len + sizeof(size_t) - 1) / sizeof(size_t));   // size_t gives the record alignment
    auto* base = reinterpret_cast<unsigned char*>(bytes.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(base), &len))
        return false;
    core_of.assign(available.size(), -1);
    for (size_t at = 0; at + sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) <= len;) {
        auto* rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(base + at);
        if (rec->Size == 0) return false;
        int lowest = -1;   // the core's own number: its first logical processor
        for (WORD g = 0; g < rec->Processor.GroupCount; ++g) {
            const GROUP_AFFINITY& ga = rec->Processor.GroupMask[g];
            if (ga.Group != 0) continue;   // the process's own group was checked before this pin
            for (int bit = 0; bit < (int) (8 * sizeof(KAFFINITY)); ++bit)
                if (((ga.Mask >> bit) & 1) && (lowest < 0 || bit < lowest)) lowest = bit;
        }
        if (lowest >= 0 && rec->Processor.GroupCount > 0) {
            const KAFFINITY cover = rec->Processor.GroupMask[0].Mask;
            for (size_t i = 0; i < available.size(); ++i)
                if (core_of[i] < 0 && ((cover >> available[i]) & 1)) core_of[i] = lowest;
        }
        at += rec->Size;
    }
    for (const int c : core_of)
        if (c < 0) return false;
    return true;
}
#elif defined(__linux__)
inline bool topology_core_of(const std::vector<int>& available, std::vector<int>& core_of) {
    core_of.assign(available.size(), -1);
    for (size_t i = 0; i < available.size(); ++i) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(available[i]) +
                                 "/topology/thread_siblings_list";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return false;
        char buf[128] = {0};
        const bool got = std::fgets(buf, sizeof buf, f) != nullptr;
        std::fclose(f);
        if (!got) return false;
        const std::string text(buf);
        int lowest = -1;
        size_t at = 0;
        while (at <= text.size()) {
            size_t comma = text.find(',', at);
            if (comma == std::string::npos) comma = text.size();
            const std::string tok = text.substr(at, comma - at);
            at = comma + 1;
            if (tok.empty()) break;
            const size_t dash = tok.find('-');
            const int first = std::atoi(tok.substr(0, dash).c_str());
            if (lowest < 0 || first < lowest) lowest = first;
            if (comma == text.size()) break;
        }
        if (lowest < 0) return false;
        core_of[i] = lowest;
    }
    return true;
}
#else
inline bool topology_core_of(const std::vector<int>&, std::vector<int>&) { return false; }
#endif

// The usable processors grouped by physical core: one inner list a core, cores in ascending core order, each
// core's processors ascending.  `core_of[i]` is the core of `available[i]`, from topology_core_of() or from the
// caller's assumed one-core-a-processor map.  False and `groups` empty when the map does not cover the processors.
inline bool core_groups_of(const std::vector<int>& available, const std::vector<int>& core_of,
                           std::vector<std::vector<int>>& groups) {
    groups.clear();
    if (available.empty() || available.size() != core_of.size()) return false;
    // One group a physical core, groups in ascending core order, each group's own processors ascending.
    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(available.size());
    for (size_t i = 0; i < available.size(); ++i) pairs.emplace_back(core_of[i], available[i]);
    std::sort(pairs.begin(), pairs.end());
    std::vector<int> ids;
    for (const auto& p : pairs) {
        if (ids.empty() || ids.back() != p.first) {
            ids.push_back(p.first);
            groups.emplace_back();
        }
        groups.back().push_back(p.second);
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
    // The same grouping the worker count is taken from, so the default pin and the pool agree on what a core is.
    std::vector<std::vector<int>> groups;
    if (!core_groups_of(available, core_of, groups)) {
        if (why) *why = "the core map does not cover the processors the process may use";
        return false;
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