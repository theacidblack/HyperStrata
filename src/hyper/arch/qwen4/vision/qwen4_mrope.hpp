// src/hyper/arch/qwen4/vision/qwen4_mrope.hpp - a prompt row's position on the three rotary axes.
//
// llama.cpp's mtmd counts a picture's positions by its grid (mtmd_image_tokens_get_decoder_pos,
// MTMD_POS_TYPE_MROPE): the first row of the picture takes the position the picture starts at, and the rows
// after it add their line on the second axis and their column on the third without taking a position of their
// own.  Text after a picture goes on as many positions later as the picture has lines or columns, whichever is
// more.
//
// Header-only and free of CUDA and of the engine's types, so a host test pins the rule without a card.
#pragma once

#include <algorithm>
#include <cstdint>

namespace hyper::qwen4 {

/// One picture's place in a sequence: the sequence row of its first one, its rows, and the rows of one line.
struct MropeSpan {
    int64_t at = 0;
    int n = 0;
    int nx = 1;
};

/// The position of `row` on the three rotary axes, into thw: time first, then the line, then the column.
inline void mrope_axes(const MropeSpan* im, int n_im, int64_t row, int32_t thw[3]) {
    int64_t skipped = 0;   // the rows before this one that took no position of their own
    for (int i = 0; i < n_im; ++i) {
        const MropeSpan& p = im[i];
        if (row < p.at) break;
        if (row < p.at + p.n) {
            const int64_t pos = p.at - skipped, j = row - p.at;
            thw[0] = (int32_t) pos;
            thw[1] = (int32_t) (pos + j / p.nx);
            thw[2] = (int32_t) (pos + j % p.nx);
            return;
        }
        skipped += p.n - std::max(p.nx, p.n / p.nx);
    }
    thw[0] = thw[1] = thw[2] = (int32_t) (row - skipped);
}

/// The id the PLE n-gram hashes at a row.  A picture's row hashes as the image token the prompt stood it in for
/// (main's take_pictures() rewrites those ids below zero), so every interior row of one picture names the same
/// table rows and the picture's PLE read is one row set, not one a row.  Text is returned unchanged, and so is a
/// negative id that is not inside a picture.
inline int32_t ple_token_for(int32_t tok, bool in_picture, int32_t image_token) {
    if (tok >= 0 || !in_picture) return tok;
    return image_token;
}

}  // namespace hyper::qwen4
