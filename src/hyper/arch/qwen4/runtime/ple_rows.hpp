// src/hyper/arch/qwen4/runtime/ple_rows.hpp - whose sequence a call's rows belong to.
//
// The per-layer embedding must hash each row against that row's own sequence: its predecessor tokens and its
// convolution history are the sequence's, not the call's.  step() publishes every row's sequence (engine.hpp,
// rows_of_) and this is the one test of whether a call's rows cross sequences.  Templated so a test can drive the
// same law with a two-field row and the engine's Row needs no conversion.
#pragma once

namespace hyper::qwen4 {

/// True when any two of the call's rows name different sequences.  A null list or one row never crosses: the
/// call is then one sequence's and takes the n-row path unchanged.
template <class RowT>
inline bool rows_cross(const RowT* rows, int n) {
    if (rows == nullptr || n < 2) return false;
    for (int r = 1; r < n; ++r)
        if (rows[r].seq != rows[0].seq) return true;
    return false;
}

}  // namespace hyper::qwen4
