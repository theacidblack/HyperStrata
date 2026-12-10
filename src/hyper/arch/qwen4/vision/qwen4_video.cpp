// src/hyper/arch/qwen4/vision/qwen4_video.cpp - see qwen4_video.hpp. Host only: no CUDA, no card.
#include "vision/qwen4_video.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <utility>

namespace hyper::qwen4 {
namespace {

// Every refusal names the arm, the model and the numbers it refuses, in the engine's one-line style.
std::string refuse_prefix() { return "hyper: qwen4exp: HYPER_QWEN4_VIDEO refuses "; }

}  // namespace

bool qwen4_video_on() {
    static const bool on = qwen4_video_armed(std::getenv("HYPER_QWEN4_VIDEO"));
    return on;
}

VideoFrames qwen4_video_sample(int64_t frames_in, int64_t frames_want, int64_t first_pos, int64_t rows_a_frame,
                               int64_t context_left, int64_t grid_x, int64_t grid_y) {
    VideoFrames out;
    const auto refuse = [&out](std::string why) {
        out.frames.clear();
        out.refusal = std::move(why);
        return out;
    };

    if (frames_want < 1) {
        return refuse(refuse_prefix() + "frames_want " + std::to_string(frames_want) +
                      ": want at least 1 frame to keep");
    }
    if (frames_in < 1) {
        return refuse(refuse_prefix() + "frames_in " + std::to_string(frames_in) +
                      ": a clip must have at least 1 frame");
    }
    // A full row grid: the product is checked before it is compared, so a grid no int64 row count
    // can match is refused by the same sentence, never wrapped into a false match.
    const bool grid_overflow =
        grid_x > 0 && grid_y > 0 && grid_x > std::numeric_limits<int64_t>::max() / grid_y;
    if (grid_x < 1 || grid_y < 1 || rows_a_frame < 1 || grid_overflow || rows_a_frame != grid_x * grid_y) {
        return refuse(refuse_prefix() + "a frame of " + std::to_string(rows_a_frame) + " rows on a " +
                      std::to_string(grid_x) + "x" + std::to_string(grid_y) +
                      " grid: a frame must be a full row grid (grid_x * grid_y rows); a partial frame "
                      "is never padded or truncated silently");
    }
    if (first_pos < 0) {
        return refuse(refuse_prefix() + "first_pos " + std::to_string(first_pos) +
                      ": a frame lands at or after position 0 on the timeline");
    }
    if (context_left < 0) {
        return refuse(refuse_prefix() + "context_left " + std::to_string(context_left) +
                      ": the rows left in the context must be at least 0");
    }

    const int64_t kept = std::min(frames_want, frames_in);
    if (rows_a_frame > 0 && kept > std::numeric_limits<int64_t>::max() / rows_a_frame) {
        return refuse(refuse_prefix() + std::to_string(kept) + " kept frames x " +
                      std::to_string(rows_a_frame) +
                      " rows a frame: the row count overflows int64; lower frames_want, never drop "
                      "frames silently");
    }
    const int64_t total_rows = kept * rows_a_frame;
    if (total_rows > context_left) {
        return refuse(refuse_prefix() + std::to_string(total_rows) + " rows for " + std::to_string(kept) +
                      " kept frames x " + std::to_string(rows_a_frame) +
                      " rows a frame: only " + std::to_string(context_left) +
                      " rows are left in the context; lower frames_want or rows_a_frame, never drop "
                      "frames silently");
    }
    if (first_pos > std::numeric_limits<int64_t>::max() - total_rows) {
        return refuse(refuse_prefix() + "first_pos " + std::to_string(first_pos) + " for " +
                      std::to_string(total_rows) +
                      " rows: the last row position overflows int64; start the clip earlier on the "
                      "timeline");
    }

    out.frames.reserve(static_cast<size_t>(kept));
    if (kept == 1) {
        // One wanted frame keeps the last frame: the last frame is always kept, even alone.
        out.frames.push_back({frames_in - 1, first_pos, rows_a_frame});
        return out;
    }
    // Even spacing, rounded to the nearest frame: index_i = floor((i * (frames_in - 1) +
    // (kept - 1) / 2) / (kept - 1)). Built incrementally (Bresenham) so no product overflows:
    // num = q * den + r, each step adds q plus at most one carry from the remainder.
    const int64_t den = kept - 1;
    const int64_t num = frames_in - 1;
    const int64_t q = num / den;
    const int64_t r = num % den;
    int64_t index = 0;
    uint64_t rem = static_cast<uint64_t>(den / 2);
    for (int64_t i = 0; i < kept; ++i) {
        if (i > 0) {
            index += q;
            const uint64_t sum = rem + static_cast<uint64_t>(r);
            if (sum >= static_cast<uint64_t>(den)) {
                index += 1;
                rem = sum - static_cast<uint64_t>(den);
            } else {
                rem = sum;
            }
        }
        out.frames.push_back({index, first_pos + i * rows_a_frame, rows_a_frame});
    }
    return out;
}

VideoPlan qwen4_video_plan(int64_t frames_in, int64_t frames_want, int64_t first_pos, int64_t rows_a_frame,
                           int64_t context_left, int64_t grid_x, int64_t grid_y) {
    VideoPlan plan;
    const VideoFrames sampled = qwen4_video_sample(frames_in, frames_want, first_pos, rows_a_frame,
                                                   context_left, grid_x, grid_y);
    if (!sampled.accepted()) {
        plan.refusal = sampled.refusal;  // the plan stays empty: every number above stays zero
        return plan;
    }
    int64_t total_rows = 0;
    for (const VideoFrame& f : sampled.frames) total_rows += f.rows;
    // total_rows was checked against int64 in the sampler; the byte product gets its own check here.
    if (static_cast<uint64_t>(total_rows) >
        std::numeric_limits<uint64_t>::max() / kQwen4VideoRowBytes) {
        plan.refusal = refuse_prefix() + std::to_string(total_rows) +
                       " rows: the 2048-float row bytes overflow uint64; lower frames_want, never drop "
                       "frames silently";
        return plan;
    }
    plan.frames_in = frames_in;
    plan.frames_wanted = frames_want;
    plan.kept_frames = static_cast<int64_t>(sampled.frames.size());
    plan.rows_per_frame = rows_a_frame;
    plan.total_rows = total_rows;
    plan.first_pos = sampled.frames.front().first_pos;
    plan.last_frame_pos = sampled.frames.back().first_pos;
    plan.last_pos = sampled.frames.back().first_pos + rows_a_frame - 1;
    plan.end_pos = plan.first_pos + total_rows;
    plan.bytes_per_row = kQwen4VideoRowBytes;
    plan.host_bytes = static_cast<uint64_t>(total_rows) * kQwen4VideoRowBytes;
    plan.vram_bytes = plan.host_bytes;
    return plan;
}

}  // namespace hyper::qwen4
