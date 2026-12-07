// src/hyper/arch/flint/kernels/mmq.hpp
// of many tokens against matrices that stay in their GGUF type.  Built for the types the model's GGUFs keep
// their matrices in: the K-quants, the I-quants and the older Q4, Q5 and Q8.
//
// Every call enqueues on the given CUDA stream.  Pointers are device pointers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace hyper {

class Mmq {
public:
    /// No tile of the build's table passed the J_best test (mmq.cuh's mul_mat_q_switch_J) for this matrix on the
    /// card currently selected.  mul_mat_q_case ends in GGML_ABORT there; mul() throws this instead, so the caller
    /// takes its native_mmvq path (engine.cpp's lin_raw) or reports the matrix by name.
    struct NoTile : std::runtime_error {
        NoTile(int type, int64_t rows, int64_t cols)
            : std::runtime_error("mmq: no tile for a " + std::to_string(rows) + "x" + std::to_string(cols) +
                                 " matrix of ggml type " + std::to_string(type) + " on this card") {}
    };

    Mmq();
    ~Mmq();
    Mmq(const Mmq&) = delete;
    Mmq& operator=(const Mmq&) = delete;

    /// This build multiplies ggml_type, and the card has a tile for a matrix of [w_rows, w_cols] of it.
    static bool fits(int ggml_type, int64_t w_rows, int64_t w_cols);
    /// The J mul_mat_q_case's own loop would pick on a card of `cc` with `smpbo` bytes of shared memory, 0 when none
    /// fits.  Pure host arithmetic over ggml-cuda's tile tables: it is the same test as that loop (mmq.cuh), so 0
    /// here is exactly the GGML_ABORT there.  NVFP4's special paths are not covered (fits() is); see Mmq::mul.
    static int tile_J(int ggml_type, int64_t w_rows, int64_t w_cols, int cc, size_t smpbo);
    /// Bytes of `rows` rows of `cols` values as quantize() writes them.
    static size_t q8_bytes(int64_t rows, int64_t cols);
    /// quantize() keeps the rows' block sums in halves for a matrix of ggml_type (guard_half_sums()).
    static bool half_sums(int ggml_type);
    /// A row's product with a matrix of ggml_type is the same to the bit however the rows are split between
    /// launches.  Not on a card where llama.cpp splits a tile's sum between blocks by the launch's tile count
    /// (stream-k: NVIDIA from Volta, AMD CDNA): there another split adds the partial sums in another order.
    static bool split_exact(int ggml_type, int64_t w_rows);

    /// The rows of a product with a matrix of ggml_type: row i of xq is row ids[i] of x, or row i when ids is null.
    /// x has ld floats a row, 16-byte aligned.  The rows are interleaved in xq, so a product takes the xq of one
    /// call whole.
    static void quantize(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld,
                         int64_t rows, void* stream);

    /// One launch over n matrices of [w_rows, w_cols], `stride` bytes apart from w: matrix e times the rows
    /// [bounds[e], bounds[e + 1]) of xq, which quantize() wrote with total_rows rows.  Row i's product goes to row
    /// ids[i] of dst, ld_dst floats a row.  bounds (n + 1 values) and ids are on the device.  max_rows is the most
    /// rows one of the matrices has.  With one matrix, bounds and ids may both be null: it takes every row, and
    /// row i goes to row i.  Throws std::runtime_error.
    void mul(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
             const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
             int64_t ld_dst, void* stream);

private:
    void* ctx_ = nullptr;   ///< llama.cpp's launch context: a small scratch pool
};

}  // namespace hyper
