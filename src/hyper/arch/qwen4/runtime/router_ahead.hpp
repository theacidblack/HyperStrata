// src/hyper/arch/qwen4/runtime/router_ahead.hpp - HYPER_QWEN4_ROUTER_AHEAD's host rule.
//
// The arm was to score layer L's router on the card during layer L-1 and route L from that
// copy, so the fence at the top of L would find its scores already on the host.  It cannot
// keep the model.  layer_head() builds the router's input, xn_, with hc_mix() from the
// residual AFTER L's own attention write-back (hc_combine_norm_q8()), and moe_router() runs
// on that input last.  The top of layer L-1 holds L-1's input, not L's, so scoring L there
// would route every layer from the layer below's residual: the ids, the weights and their
// order would all change, which is exactly what the arm may not do.
//
// Memory is not the limit.  One layer of scores and its input copy is
// n_expert_ * n + n_embd_ * n floats (72 KiB at a window of 8), and ev_row_'s ring already
// carries a copy an event apiece.  The dependency is the limit.  So the arm is refused at
// load by name, and the schedule below is empty by construction: it is the one place a
// future change that does expose L's input a layer early has to edit.
#pragma once

namespace hyper {
namespace qwen4 {

/// One step of a router lookahead: the layer the step runs and the layer whose router it
/// queues.  `next` is -1 when the step queues none, which is every step today.
struct RouterAheadStep {
    int layer;
    int next;
};

/// The router `step` may queue ahead, or -1.  Always -1: layer L's router input does not
/// exist until L's own attention has run (see the file header), so there is no layer the
/// lookahead can score without changing the routing.
inline RouterAheadStep router_ahead_step(int step) { return RouterAheadStep{step, -1}; }

/// Why the arm is refused, or nullptr once a step above becomes real.
inline const char* router_ahead_refusal() {
    return "layer L's router reads the MoE branch input, which layer L's own attention builds "
           "last, so no layer's router can be scored during the layer below without changing "
           "every routed id, weight and their order";
}

}  // namespace qwen4
}  // namespace hyper
