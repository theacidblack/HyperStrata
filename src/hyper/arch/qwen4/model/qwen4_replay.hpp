// src/hyper/arch/qwen4/model/qwen4_replay.hpp - which Qwen4 layers' launches can be recorded once and replayed for the tokens
// that follow (Engine::Layer::fixed).
//
// Header-only and GPU-free: qwen4.cpp's load_layer() sets the flag through this one rule, and
// tests/core/qwen4_replay_test.cpp holds the rule to its reasons without a model or a card.
//
// The rule is about what a layer reads:
//   * a gated delta net's launches are the same for every token, so they replay;
//   * an attention layer's launches read the position, and after the change they read it from the card
//     (Engine::at_), so they replay too - the rope, the KV store of every format, the dense decode attention
//     and the QSA indexer all take that pointer;
//   * block 1 stays eager while its per-layer embedding is on: those rows are gathered from the token ids of
//     the call, and a replay cannot see the ids.  With the PLE off (its own rollback arm) there is no gather,
//     so block 1 is an ordinary layer and replays;
//   * QSA modes 2 and 3 both reach dense(), and dense() copies from the page-locked IdxSelSpan
//     (assign_scratch) instead of a pageable vector, so the capture is legal.  Mode 2 (the mask forced at any
//     length) takes it below 4 positions; mode 3 (the A/B dense selection) takes it at every length and
//     nothing else.  The recorded path is offered for modes 0 (dense, no indexer), 1 (the shipped rule),
//     2 and 3.
#pragma once

namespace hyper::qwen4 {

/// Whether layer `il` may have its launches captured and replayed.  `gdn` is the layer's kind (a gated delta
/// net block, else full attention); `qsa_mode` is the run's indexer mode (0 off, 1 the rule, 2 forced, 3 the
/// dense-selection A/B); `ple` is whether block 1's per-layer-embedding gather runs.
///
/// Block 1 is the one layer held back by a token-id read, not by its kind: with the PLE on, its rows are
/// gathered from the call's token ids and a replay cannot see them.  With the PLE off (the HYPER_QWEN4_PLE=0
/// rollback arm) there is no gather, and block 1 is an ordinary attention or delta-net layer whose every
/// launch reads its position from the card, so it replays like any other.  The default keeps the shipped
/// behaviour; the caller passes `ple_on_` to let the rollback arm replay too.
///
/// Modes 2 and 3 both reach idx_run()'s dense() branch; it fills and copies the page-locked IdxSelSpan, and the
/// mask kernel that follows it is the one mode 2 already records, so both are capture-legal and both replay.
inline constexpr bool layer_replays(bool gdn, int il, int qsa_mode, bool ple = true) {
    if (il == 1 && ple) return false;
    if (gdn) return true;
    return qsa_mode == 0 || qsa_mode == 1 || qsa_mode == 2 || qsa_mode == 3;
}

}  // namespace hyper::qwen4
