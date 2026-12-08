// src/hyper/arch/qwen4/experts/qwen4_row_table.hpp - one rule for a prompt batch's MoE row table.
//
// WHY THIS FILE EXISTS.  A prompt read turns the router's picks into a table: for each routed expert, the rows
// of the places that chose it, and on each row its token, its place, its weight and its expert.  The expert
// GEMMs read the rows by expert (`d_tok`, `d_bounds`, `d_place`), and the down sum reads the weights by place
// (`d_w`).  Two builders make that table: the card, for a prompt call whose router already ran there
// (kernels::moe_rows_table), and the host, for a call the card path cannot serve (Engine::moe_rows).  If the two
// ordered a row or rounded a weight differently the answer would move in the last bits with no test naming it,
// so both call the functions below and nothing else decides a row's four values.
//
// THE ORDER IS THE HOST BUILDER'S, UNCHANGED.  An expert's rows are consecutive from `first[e]`, in increasing
// place order: place i is row first[ids[i]] plus the number of places before i that chose the same expert.  A
// weight is the router's, times the layer's down scale where the expert format has one (NVFP4).
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define QWEN4_ROW_HD __host__ __device__
#else
#define QWEN4_ROW_HD
#endif

namespace hyper {
namespace qwen4 {

/// One row of a prompt batch's MoE table, as the expert GEMMs and the down sum read it.
struct RowEntry {
    int32_t tok;    ///< the token the place belongs to: place / n_used
    int32_t place;  ///< the place among the call's n * n_used, the down sum's index
    float w;        ///< the router's weight, times `down` where the expert format has a down scale
    int32_t e;      ///< the routed expert
};

/// The four values of place `place`.  `down` is the layer's down scale for the expert, or 1.  A multiply by 1 is
/// exact for every finite value, so a layer without a scale gets the router's weight bit for bit.
QWEN4_ROW_HD inline RowEntry row_entry(const int32_t* ids, const float* wts, int32_t place, int n_used, float down) {
    RowEntry r;
    r.tok = place / n_used;
    r.place = place;
    r.w = wts[place] * down;
    r.e = ids[place];
    return r;
}

}  // namespace qwen4
}  // namespace hyper
