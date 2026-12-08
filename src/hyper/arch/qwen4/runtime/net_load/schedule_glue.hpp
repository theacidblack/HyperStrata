// runtime/net_load/schedule_glue.hpp - how this engine maps its copy channels onto the scheduler.
//
// Two facts, both pure arithmetic so a host test can pin them without an Engine: which TransferClass a channel's
// copies carry, and what a deadline is for a layer a distance ahead.  schedule.hpp owns the ordering and the
// drop rule; this file owns only the engine's reading of them.  No CUDA, no Engine, no allocation.
#pragma once

#include "runtime/net_load/schedule.hpp"

namespace hyper::net_load {

/// page_warm: bytes read only to make the file's pages hot (prefetch_ahead). predicted: a copy the heat or
/// the router guessed (pool_ahead, the prediction channel of follow). Neither: the token routed to it.
inline TransferClass class_of(bool page_warm, bool predicted) {
    if (page_warm) return TransferClass::Guess;    // free to drop: the CPU's own read takes the file
    if (predicted) return TransferClass::Warm;     // late turns a hit into a miss, never a stall
    return TransferClass::Mandatory;               // late stalls the token
}

/// now_ms plus one layer for each layer of distance; a copy for the current layer is due at now.
inline double deadline_of(double now_ms, int ahead, double layer_ms) {
    if (ahead < 0) ahead = 0;
    if (layer_ms < 0.0) layer_ms = 0.0;
    return now_ms + (double) ahead * layer_ms;
}

}  // namespace hyper::net_load
