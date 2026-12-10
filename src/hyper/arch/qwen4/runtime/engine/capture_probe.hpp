// runtime/engine/capture_probe.hpp - the C-1 capture legality probe's arm and its one invariant.
//
// Why this exists.  HYPER_QWEN4_GRAPH_SPLIT cuts a mixed layer into a pre graph, the host seam and a post graph
// (runtime/engine/graph_split.hpp).  A replay re-fires the pre graph's `landed` event record on one shared event,
// and the seam's poll asks whether the most recent record is done, not whether this launch's is.  If the poll is
// satisfied by another layer's record, the seam reads g_mixed.h_ids/h_w before the graph's D2H wrote them: a wrong
// answer with no error.  The design is RAW/ref/qwen4-upstream-2026-12-10/c1-capture-legality-probe.md section 2.
//
// What this file is.  The arm reader and the single invariant, CUDA-free and header-only so a host test can read it
// and the seam pays one cached bool (as graph_split.hpp is, and does).  HYPER_QWEN4_CAPTURE_PROBE=1 exactly arms it;
// unset is the compiled default, off, and any other word leaves it off.  The probe is an instrument: two same-binary
// runs owe the proof that the off arm costs nothing, and a clean probe is one of the default-on criteria (section 4).
#pragma once

#include <cstdlib>

namespace hyper::qwen4::capture_probe {

// Compiled default: off.  A probe build is for evidence; the arm stays off until its own runs are recorded.
inline constexpr bool kCaptureProbeDefault = false;

// Exact word: "1" arms it; unset takes the compiled default and every other word - "0", "true", "" - leaves it off.
inline bool parse_armed(const char* value) {
    if (value == nullptr) return kCaptureProbeDefault;
    return value[0] == '1' && value[1] == '\0';
}

// Read once: the first call parses, every later call reads the cached bool.
inline bool armed() {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_CAPTURE_PROBE"));
    return on;
}

// The invariant, over the two event queries the seam makes.  The probe event is recorded after the whole pre launch
// on the same stream and outside any capture, so it can only be set once this launch's graph has completed; `landed`
// is recorded inside the graph, so a set `landed` can be an earlier record's.  A set `landed` with an unset probe is
// the stale pick: the seam is about to read picks the graph's copy has not written.  A poll still spinning is never
// a failure - that is what the seam does anyway.
inline bool fresh(bool landed_set, bool probe_set) {
    return !landed_set || probe_set;
}

}  // namespace hyper::qwen4::capture_probe
