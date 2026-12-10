// tests/engines/qwen4/host/video_frames_test.cpp - video frames sampled onto the picture timeline.
//
// What this pins, in cache_slot_size_test's shape (one law per check, source pins at the end).
// vision/qwen4_video.hpp is the host placer a clip needs before the permanent picture path can take
// it: sample frames evenly (first and last always kept), land each frame's full row grid back to back
// on the same timeline as image rows, and refuse by name - never silently drop a frame - when the
// frames wanted, the grid, or the context left cannot hold the clip.
//
//   1. even sampling keeps the first and last frame, strictly rising, for 2..16 frames wanted over
//      30, 100 and 1000 input frames; more wanted than present keeps all; one wanted keeps the last;
//   2. rows and bytes at 2048 floats a row: 4 frames of 256 rows are 1,024 rows, 8,388,608 B in
//      host RAM and the same as the VRAM staging term;
//   3. the three named refusals, with their exact texts, and a refusal keeps sample and plan empty;
//   4. HYPER_QWEN4_VIDEO is off by default (unset, empty, "0", "yes" all off; only "1" arms);
//   5. ordering: positions rise back to back with no gap and no overlap, and the plan's total rows
//      equal the sum of the kept frames' rows.
//
// Host only: the sampler header and implementation, plus its own two sources read as text.
//
//   g++ -std=c++20 -I src/hyper/arch/qwen4 tests/engines/qwen4/host/video_frames_test.cpp \
//       src/hyper/arch/qwen4/vision/qwen4_video.cpp -o video_frames_test
//   ./video_frames_test
//
// NOT registered yet (the orchestrator adds these lines; this change does not edit build files):
//   BUILD.txt:        vision/qwen4_video.cpp
//   dev/CMakeLists.txt:
//     add_executable(qwen4_video_frames_test tests/engines/qwen4/host/video_frames_test.cpp src/hyper/arch/qwen4/vision/qwen4_video.cpp)
//     target_include_directories(qwen4_video_frames_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
//     add_test(NAME qwen4_video_frames_test COMMAND qwen4_video_frames_test)

#include "vision/qwen4_video.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

using namespace hyper::qwen4;

namespace {

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

bool read_file(const std::filesystem::path& file, std::string& out) {
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool has(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

size_t count_of(const std::string& text, const std::string& what) {
    size_t n = 0, at = 0;
    while ((at = text.find(what, at)) != std::string::npos) {
        ++n;
        at += what.size();
    }
    return n;
}

// A 16x16 frame is 256 rows, the grid every case below uses unless it is the grid refusal itself.
constexpr int64_t kGridX = 16, kGridY = 16, kRows = 256;

}  // namespace

int main() {
    // ---- 1. even sampling keeps first and last, 2..16 wanted over 30 / 100 / 1000 --------------------
    const int64_t first_pos = 1000;
    for (const int64_t frames_in : {30, 100, 1000}) {
        for (int64_t want = 2; want <= 16; ++want) {
            const VideoFrames s = qwen4_video_sample(frames_in, want, first_pos, kRows, 131072, kGridX, kGridY);
            const std::string tag = " of " + std::to_string(frames_in) + " in, " + std::to_string(want) + " wanted";
            check(s.accepted() && (int64_t) s.frames.size() == want,
                  "kept count is frames_want" + tag);
            check(!s.frames.empty() && s.frames.front().frame_index == 0,
                  "the first frame is always kept" + tag);
            check(!s.frames.empty() && s.frames.back().frame_index == frames_in - 1,
                  "the last frame is always kept" + tag);
            bool rising = true, placed = true;
            for (size_t i = 0; i < s.frames.size(); ++i) {
                if (s.frames[i].rows != kRows) placed = false;
                if (s.frames[i].first_pos != first_pos + (int64_t) i * kRows) placed = false;
                if (i > 0 && s.frames[i].frame_index <= s.frames[i - 1].frame_index) rising = false;
            }
            check(rising, "kept frame indices strictly rise" + tag);
            check(placed, "every frame contributes 256 rows back to back from first_pos" + tag);
        }
    }

    // More wanted than present keeps every frame; one wanted keeps the last frame only.
    const VideoFrames all = qwen4_video_sample(3, 16, first_pos, kRows, 131072, kGridX, kGridY);
    check(all.accepted() && all.frames.size() == 3 && all.frames[0].frame_index == 0 &&
              all.frames[1].frame_index == 1 && all.frames[2].frame_index == 2,
          "more frames wanted than present keeps every frame (0, 1, 2)");
    const VideoFrames one = qwen4_video_sample(100, 1, first_pos, kRows, 131072, kGridX, kGridY);
    check(one.accepted() && one.frames.size() == 1 && one.frames[0].frame_index == 99 &&
              one.frames[0].first_pos == first_pos,
          "one frame wanted keeps the last frame (99 of 100) at first_pos");

    // ---- 2. rows and bytes: 2048 floats a row, 4 frames of 256 rows -----------------------------------
    check(kQwen4VideoRowFloats == 2048 && kQwen4VideoRowBytes == 8192,
          "one picture row is 2048 floats = 8,192 B");
    const VideoPlan plan = qwen4_video_plan(100, 4, 512, kRows, 131072, kGridX, kGridY);
    check(plan.accepted(), "the 4-frame plan is accepted");
    check(plan.frames_in == 100 && plan.frames_wanted == 4 && plan.kept_frames == 4,
          "the plan names frames in, frames wanted and kept frames");
    check(plan.rows_per_frame == 256 && plan.total_rows == 1024,
          "4 frames of 256 rows are 1,024 rows");
    check(plan.first_pos == 512 && plan.last_frame_pos == 1280 && plan.last_pos == 1535 &&
              plan.end_pos == 1536,
          "the 4 frames land at 512, one past the last row is 1536");
    check(plan.bytes_per_row == 8192 && plan.host_bytes == 8388608 && plan.vram_bytes == 8388608,
          "1,024 rows x 8,192 B is 8,388,608 B in host RAM and the same as the VRAM staging term");

    const VideoFrames four = qwen4_video_sample(100, 4, 512, kRows, 131072, kGridX, kGridY);
    check(four.frames.size() == 4 && four.frames[0].first_pos == 512 && four.frames[1].first_pos == 768 &&
              four.frames[2].first_pos == 1024 && four.frames[3].first_pos == 1280,
          "the four frames land back to back at 512, 768, 1024, 1280");
    check(four.frames.size() == 4 && four.frames.front().frame_index == 0 &&
              four.frames.back().frame_index == 99,
          "four wanted of 100 keep frames 0..99's ends (first and last)");

    // ---- 3. the three refusals, exact texts, and an empty plan -----------------------------------------
    const std::string want_refusal =
        "hyper: qwen4exp: HYPER_QWEN4_VIDEO refuses frames_want 0: want at least 1 frame to keep";
    const VideoFrames no_want = qwen4_video_sample(30, 0, 512, kRows, 131072, kGridX, kGridY);
    const VideoPlan no_want_plan = qwen4_video_plan(30, 0, 512, kRows, 131072, kGridX, kGridY);
    check(no_want.refusal == want_refusal, "frames_want < 1 is refused with its exact text");
    check(no_want.frames.empty() && !no_want_plan.accepted() && no_want_plan.kept_frames == 0 &&
              no_want_plan.total_rows == 0 && no_want_plan.host_bytes == 0 && no_want_plan.vram_bytes == 0 &&
              no_want_plan.first_pos == 0 && no_want_plan.refusal == want_refusal,
          "the frames_want refusal keeps the sample and the plan empty");

    const std::string grid_refusal =
        "hyper: qwen4exp: HYPER_QWEN4_VIDEO refuses a frame of 255 rows on a 16x16 grid: a frame must "
        "be a full row grid (grid_x * grid_y rows); a partial frame is never padded or truncated silently";
    const VideoFrames partial = qwen4_video_sample(30, 4, 512, 255, 131072, kGridX, kGridY);
    const VideoPlan partial_plan = qwen4_video_plan(30, 4, 512, 255, 131072, kGridX, kGridY);
    check(partial.refusal == grid_refusal, "a frame that is not a full row grid is refused with its exact text");
    check(partial.frames.empty() && !partial_plan.accepted() && partial_plan.kept_frames == 0 &&
              partial_plan.total_rows == 0 && partial_plan.host_bytes == 0 && partial_plan.refusal == grid_refusal,
          "the grid refusal keeps the sample and the plan empty");

    const std::string context_refusal =
        "hyper: qwen4exp: HYPER_QWEN4_VIDEO refuses 1024 rows for 4 kept frames x 256 rows a frame: "
        "only 512 rows are left in the context; lower frames_want or rows_a_frame, never drop frames silently";
    const VideoFrames too_long = qwen4_video_sample(100, 4, 512, kRows, 512, kGridX, kGridY);
    const VideoPlan too_long_plan = qwen4_video_plan(100, 4, 512, kRows, 512, kGridX, kGridY);
    check(too_long.refusal == context_refusal,
          "more rows than the context has left is refused with its exact text");
    check(too_long.frames.empty() && !too_long_plan.accepted() && too_long_plan.kept_frames == 0 &&
              too_long_plan.total_rows == 0 && too_long_plan.host_bytes == 0 &&
              too_long_plan.first_pos == 0 && too_long_plan.refusal == context_refusal,
          "the context refusal keeps the sample and the plan empty (no frame silently dropped to fit)");

    // The input guard beside the three: an empty clip cannot keep its first and last frame.
    const std::string empty_clip =
        "hyper: qwen4exp: HYPER_QWEN4_VIDEO refuses frames_in 0: a clip must have at least 1 frame";
    check(qwen4_video_sample(0, 4, 512, kRows, 131072, kGridX, kGridY).refusal == empty_clip,
          "frames_in < 1 is refused with its exact text");

    // ---- 4. the arm: off by default, only "1" arms ------------------------------------------------------
    check(!qwen4_video_armed(nullptr), "HYPER_QWEN4_VIDEO unset is off (the default)");
    check(!qwen4_video_armed(""), "an empty HYPER_QWEN4_VIDEO is off");
    check(!qwen4_video_armed("0"), "HYPER_QWEN4_VIDEO=0 is off");
    check(!qwen4_video_armed("yes"), "HYPER_QWEN4_VIDEO=yes is off: only \"1\" arms it");
    check(qwen4_video_armed("1"), "HYPER_QWEN4_VIDEO=1 arms video sampling");

    // ---- 5. ordering: positions rise, no overlap, plan total is the kept sum -----------------------------
    const VideoFrames wide = qwen4_video_sample(1000, 16, 10000, kRows, 131072, kGridX, kGridY);
    const VideoPlan wide_plan = qwen4_video_plan(1000, 16, 10000, kRows, 131072, kGridX, kGridY);
    int64_t kept_sum = 0;
    bool ordered = wide.accepted();
    for (size_t i = 0; i < wide.frames.size(); ++i) {
        kept_sum += wide.frames[i].rows;
        if (i > 0) {
            const VideoFrame& prev = wide.frames[i - 1];
            const VideoFrame& cur = wide.frames[i];
            // Back to back and nothing else: cur starts exactly where prev ends, so the frames
            // neither overlap nor leave a gap on the timeline.
            if (cur.first_pos != prev.first_pos + prev.rows) ordered = false;
            if (cur.first_pos <= prev.first_pos) ordered = false;
        }
    }
    check(ordered, "positions rise back to back: no two frames overlap and none leaves a gap");
    check(wide_plan.total_rows == kept_sum && kept_sum == 16 * kRows,
          "the plan's total rows equal the sum of the kept frames' rows");
    check(wide_plan.first_pos == 10000 && wide_plan.end_pos == 10000 + kept_sum &&
              wide_plan.last_pos == wide_plan.end_pos - 1 &&
              wide_plan.last_frame_pos == wide.frames.back().first_pos,
          "the plan's first, last-frame and last positions agree with the sampled frames");

    // ---- the sources this placer mirrors ------------------------------------------------------------------
    std::filesystem::path dev = std::filesystem::absolute(std::filesystem::path(__FILE__)).parent_path();
    for (int up = 0; up < 4; ++up) dev = dev.parent_path();  // host -> qwen4 -> engines -> tests -> dev
    const std::filesystem::path vision = dev / "src/hyper/arch/qwen4/vision";

    std::string header, source;
    check(read_file(vision / "qwen4_video.hpp", header), "qwen4_video.hpp is readable");
    check(read_file(vision / "qwen4_video.cpp", source), "qwen4_video.cpp is readable");
    if (!header.empty()) {
        check(has(header, "HYPER_QWEN4_VIDEO"), "the header names the arm");
        check(has(header, "frames on the same timeline as image rows"),
              "the header states video is frames on the same timeline as image rows");
        check(has(header, "Sampling is even"), "the header states sampling is even");
        check(has(header, "the last frame is always kept"), "the header states the last frame is always kept");
        check(has(header, "Nothing is dropped silently"), "the header states nothing is dropped silently");
        check(!has(header, "#include <cuda") && !has(header, "cuda_runtime"),
              "the header is host only: no CUDA include");
    }
    if (!source.empty()) {
        check(count_of(source, "std::getenv(\"HYPER_QWEN4_VIDEO\")") == 1,
              "the arm is read once, in qwen4_video_on()");
        check(has(source, "static const bool on = qwen4_video_armed(std::getenv(\"HYPER_QWEN4_VIDEO\"))"),
              "source: the read-once arm is off unless the env is exactly \"1\"");
        check(has(source, "want at least 1 frame to keep"), "source: the frames_want refusal is in the sampler");
        check(has(source, "full row grid"), "source: the full-grid refusal is in the sampler");
        check(has(source, "rows are left in the context"), "source: the context refusal is in the sampler");
        check(!has(source, "#include <cuda") && !has(source, "cuda_runtime"),
              "the implementation is host only: no CUDA include");
    }

    std::printf("video_frames_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
