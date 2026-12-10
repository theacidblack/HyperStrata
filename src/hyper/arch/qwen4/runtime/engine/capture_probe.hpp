// runtime/engine/capture_probe.hpp - the C-1 capture legality probe's arm.
//
// Why this exists.  HYPER_QWEN4_GRAPH_SPLIT cuts a mixed layer into a pre graph, the host seam and a post graph
// (runtime/engine/graph_split.hpp).  A capture bakes host values and device pointers, so the one fact the cut rests
// on is that a captured route_card() + its mixed D2H copy and event record, launched, land the same picks one eager
// route + copy does, with the event set once the launch has returned.  The design is
// RAW/ref/qwen4-upstream-2026-12-10/c1-capture-legality-probe.md section 2.
//
// What this file is.  The arm reader only, CUDA-free and header-only so the site pays one cached bool and a host
// test can read it.  HYPER_QWEN4_CAPTURE_PROBE=1 exactly arms it; unset is the compiled default, off, and any other
// word leaves it off.  The comparison itself lives in graphs.cpp beside record() (Engine::moe_card_probe), on a
// throwaway graph: it records its own event and queries it outside the capture, so no real pre slot is touched.
// The probe is an instrument: two same-binary runs owe the proof that the off arm costs nothing, and a clean probe
// is one of the default-on criteria (section 5).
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

}  // namespace hyper::qwen4::capture_probe
