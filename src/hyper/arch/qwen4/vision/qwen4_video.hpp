// src/hyper/arch/qwen4/vision/qwen4_video.hpp - sampled video frames on the picture timeline.
//
// Video is frames on the same timeline as image rows: a kept frame becomes rows exactly as a still
// picture does (Image {at, n, nx} in runtime/engine.hpp once wired: n rows of 2048 floats standing
// where n tokens would, nx to a line), and the frames of one clip land back to back with no gap and
// no overlap. This module only samples and places; it does not decode a clip, run the mmproj encoder,
// touch CUDA, or wire a caller. Pictures are permanent in every engine build, so a video frame reuses
// that permanent picture path rather than a side path.
//
// Sampling is even: indices are spread evenly over the clip's first..last frame, rounded to the
// nearest frame, so the first frame is always kept and the last frame is always kept. Asking for one
// frame keeps the last frame. Asking for more frames than the clip has keeps every frame. Nothing is
// dropped silently: when the kept rows do not fit the context left, the request is refused by name
// (and the plan stays empty) instead of quietly trimming frames to fit.
//
// A frame must be a full row grid: rows_a_frame == grid_x * grid_y, with grid_x the columns of one
// line (Image.nx) and grid_y the lines. A partial frame is never padded or truncated silently.
//
// Bytes (ARCH.md: state the cost; every allocation names its term). One row is 2048 floats = 8,192 B:
// host_bytes is the encoder rows held in host RAM, and vram_bytes is the same f32 rows reported as
// the VRAM staging term, named separately so the 8 GB budget is visible; the two are one cost seen
// in two places, never a sum. A 4-frame clip at 256 rows a frame is 1,024 rows = 8,388,608 B (8 MiB)
// in each term. These are row bytes only; the KV/indexer cost of the positions the rows occupy is
// the context term the caller already budgets.
//
// HYPER_QWEN4_VIDEO: "1" arms video sampling, everything else (unset included) is off, and no caller
// is wired yet, so today's picture path is unchanged whether or not the arm is set.
//
// Host only: no CUDA, no model, no card. A host test pins every law below.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hyper::qwen4 {

/// One row of a picture is one embedding wide: the model's hidden width (MODEL.md section 2).
inline constexpr int64_t kQwen4VideoRowFloats = 2048;
inline constexpr uint64_t kQwen4VideoRowBytes =
    (uint64_t) kQwen4VideoRowFloats * sizeof(float);  ///< 8,192 B a row

/// HYPER_QWEN4_VIDEO: "1" arms video, everything else (unset included) is off. Pure, so a test pins it.
inline bool qwen4_video_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
/// The arm as this process read it (read once).
bool qwen4_video_on();

/// One kept frame on the timeline: which frame of the clip it is, where its first row lands, and
/// how many rows it contributes (rows_a_frame, every frame the same).
struct VideoFrame {
    int64_t frame_index = 0;
    int64_t first_pos = 0;
    int64_t rows = 0;
};

/// The kept frames, in clip order. On a refusal `frames` is empty and `refusal` carries the named
/// reason; a refusal never carries a partial set of frames.
struct VideoFrames {
    std::vector<VideoFrame> frames;
    std::string refusal;  ///< empty iff accepted
    bool accepted() const { return refusal.empty() && !frames.empty(); }
};

/// The whole clip in one struct, for the budget: kept count, rows a frame, total rows, the first
/// position, the last frame's first position, the last row's position, one past the last row, and
/// the f32 row bytes in host RAM and as the VRAM staging term. On a refusal every number is zero
/// (the plan is empty) and `refusal` carries the named reason, exactly as the sampler reported it.
struct VideoPlan {
    int64_t frames_in = 0;
    int64_t frames_wanted = 0;
    int64_t kept_frames = 0;
    int64_t rows_per_frame = 0;
    int64_t total_rows = 0;
    int64_t first_pos = 0;        ///< position of the first kept frame's first row
    int64_t last_frame_pos = 0;   ///< position of the last kept frame's first row
    int64_t last_pos = 0;         ///< position of the last row overall
    int64_t end_pos = 0;          ///< one past the last row (first_pos + total_rows)
    uint64_t bytes_per_row = 0;   ///< 2048 floats = 8,192 B
    uint64_t host_bytes = 0;      ///< total_rows x bytes_per_row, in host RAM
    uint64_t vram_bytes = 0;      ///< the same f32 rows as the VRAM staging term (never summed with host)
    std::string refusal;          ///< empty iff accepted
    bool accepted() const { return refusal.empty() && kept_frames > 0; }
};

/// Sample `frames_want` frames evenly from a clip of `frames_in` (first and last always kept;
/// one wanted frame keeps the last; more wanted than present keeps all), each contributing
/// `rows_a_frame` rows starting at `first_pos`, frames back to back on the timeline.
/// Refused by name, with an empty result, when: frames_want < 1; frames_in < 1; the frame is not
/// a full row grid (rows_a_frame != grid_x * grid_y); or kept_frames x rows_a_frame exceeds
/// context_left. Refusals print nothing; the caller prints the one line.
VideoFrames qwen4_video_sample(int64_t frames_in, int64_t frames_want, int64_t first_pos,
                               int64_t rows_a_frame, int64_t context_left, int64_t grid_x, int64_t grid_y);

/// The same request as one budget struct (see VideoPlan). Derived from qwen4_video_sample, so the
/// plan's totals are the sampler's by construction. A refusal keeps the plan empty.
VideoPlan qwen4_video_plan(int64_t frames_in, int64_t frames_want, int64_t first_pos, int64_t rows_a_frame,
                           int64_t context_left, int64_t grid_x, int64_t grid_y);

}  // namespace hyper::qwen4
