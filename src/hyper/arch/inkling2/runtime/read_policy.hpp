// src/hyper/arch/inkling2/runtime/read_policy.hpp - how a prompt read keeps its residual rows.
//
// A prompt read runs layer-major: every call's rows must stay alive until the next layer.  The card
// holds two calls' parts in r_, so a read of more than two calls with one residual stream (the
// usual family) copies every call out and back on every layer.  That is fine for one stream; it is
// 32.2 GB of PCIe for a 12k prompt with four residual streams, against about 8 GB for one.
//
// A family with carry rows already runs a group of calls through every layer, with the group's
// rows in one arena.  The same shape serves a family with more than one stream: one copy in, no copy out until
// the read ends.  This header holds the one rule so a host test can pin it.
#pragma once

namespace hyper {

/// True when the read runs groups of calls through every layer instead of the two-call ring.
/// - a family with carry rows always groups (it already did);
/// - a family with more than one stream groups when the prompt needs more calls than the ring holds;
/// - HYPER_PREFILL_HOST_RESIDUAL=<not 0> is the control arm that keeps the old host path.
inline bool prefill_uses_groups(int carry_rows, int streams, int n_calls, bool forced_host) {
    if (forced_host) return false;
    if (carry_rows > 0) return true;
    return streams > 1 && n_calls > 2;
}

}  // namespace hyper
