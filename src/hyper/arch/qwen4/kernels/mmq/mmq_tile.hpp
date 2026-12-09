// src/hyper/arch/qwen4/kernels/mmq_tile.hpp
//
// The tile rule of llama.cpp's mul_mat_q_switch_J() (ggml/src/ggml-cuda/mmq.cuh at the pinned commit, lines
// 1477-1557), kept pure so it can be tested without a card.  mul_mat_q_switch_J() picks the J with the fewest
// tiles among the configs of the card, then switches on J and calls GGML_ABORT() when the chosen J has no
// `case` label.  A build made for one minor capability can run on a newer card of the same major, where the
// card's config table can name a tile this binary has no case for; that path is a process abort, not an error.
//
// This header answers the only question the caller may rely on: is there a J that both the card's config table
// admits and the switch has a case for?  0 means no, and the caller must take the native (non-MMQ) path.
#pragma once

#include <cstddef>
#include <cstdint>

namespace hyper {

/// One candidate as ggml reports it: J columns a tile, a kernel type (0 = none for this card), shared bytes.
struct MmqTileCandidate {
    int J = 0;
    int type = 0;
    std::size_t smem = 0;
};

/// The case labels of mul_mat_q_case()'s switch (mmq.cuh:1504-1552).  A J outside this set aborts.
inline bool mmq_tile_has_case(int J) {
    switch (J) {
        case 8: case 16: case 24: case 32: case 40: case 48: case 56: case 64:
        case 72: case 80: case 88: case 96: case 104: case 112: case 120: case 128:
            return true;
        default:
            return false;
    }
}

/// mul_mat_q_switch_J()'s choice, restricted to Js the switch can launch: the one with the fewest tiles
/// (ncols / config.J), ties to the smallest J as upstream.  0 = take the native path.
inline int mmq_pick_tile(const MmqTileCandidate* tiles, int count, int64_t ncols) {
    int best = 0;
    int64_t best_tiles = 0;
    for (int i = 0; i < count; ++i) {
        const MmqTileCandidate& t = tiles[i];
        if (t.type == 0 || t.J <= 0 || !mmq_tile_has_case(t.J)) continue;
        const int64_t ntiles = (ncols + t.J - 1) / t.J;
        if (best == 0 || ntiles < best_tiles) {
            best = t.J;
            best_tiles = ntiles;
        }
    }
    return best;
}

}  // namespace hyper
