// src/hyper/arch/qwen4/model/qwen4_profile.cpp - the event half of the Qwen4 profile.
//
// Every scope is a pair of events on the call's stream.  The pair is created once and reused, so a profiled
// batch pays two records a scope and no allocation.  end_call() synchronises one event and reads the whole
// frame, then prints it.  With HYPER_QWEN4_PROFILE unset the whole file is two reads of a bool per scope.
//
// Nothing here is on the default path: on_ is false unless the variable is set, and wants(n) is false for a
// decode window in prompt mode.  Decode mode samples a bounded window of those calls and prints once, and the
// engine turns graph capture off while the window is armed, because an event inside a capture is illegal.
#include "qwen4_profile.hpp"

#include "runtime/runtime.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <cstring>

namespace hyper::qwen4 {
namespace {

std::int64_t now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

constexpr int kPoolChunk = 64;   // pairs created at once; a 40-layer prompt call uses about 350

}  // namespace

Profile::Profile() {
    const char* v = std::getenv("HYPER_QWEN4_PROFILE");
    on_ = profile_gate(v);
    all_ = on_ && v != nullptr && (std::strcmp(v, "all") == 0 || std::strcmp(v, "2") == 0);
    decode_ = on_ && v != nullptr && std::strcmp(v, "decode") == 0;
    if (decode_) {
        // The window is bounded so an answer of any length costs a fixed number of samples; a mistyped value
        // falls back to the default, never to an unbounded one.
        decode_steps_ = decode_step_limit(std::getenv("HYPER_QWEN4_PROFILE_STEPS"));
        for (auto& samples : decode_samples_) samples.reserve(static_cast<std::size_t>(decode_steps_));
        decode_busy_.reserve(static_cast<std::size_t>(decode_steps_));
        decode_wall_.reserve(static_cast<std::size_t>(decode_steps_));
        std::fprintf(stderr, "hyper: qwen4exp: decode profile armed (%d calls)\n", decode_steps_);
    } else if (on_) {
        std::fprintf(stderr, "hyper: qwen4exp: prefill profile armed (%s)\n",
                     all_ ? "every call" : "prompt calls only");
    }
}

Profile::~Profile() {
    // A run can stop before the window fills; its samples are still the measurement that was taken.  The
    // once flag keeps this from printing a second time after a full window.
    flush_decode();
}

Profile& Profile::get() {
    static Profile p;
    return p;
}

int Profile::take_pair(Stage s) {
    if (used_ >= static_cast<int>(pair_stage_.size())) {
        for (int i = 0; i < kPoolChunk; ++i) {
            cudaEvent_t a = nullptr, b = nullptr;
            if (cudaEventCreateWithFlags(&a, cudaEventDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&b, cudaEventDefault) != cudaSuccess) {
                cudaGetLastError();
                on_ = false;   // a host out of events stops the profile, not the run
                return -1;
            }
            pool_.push_back(reinterpret_cast<void*>(a));
            pool_.push_back(reinterpret_cast<void*>(b));
            pair_stage_.push_back(Stage::Count);
            pair_done_.push_back(0);
        }
    }
    const int p = used_++;
    pair_stage_[static_cast<size_t>(p)] = s;
    pair_done_[static_cast<size_t>(p)] = 0;
    return p;
}

void Profile::begin_call(int64_t rows, int64_t pos, void* stream) {
    if (open_) {
        span_pair_ = -1;   // a call that ended without its last layer: print it without a span
        resolve_and_report();
    }
    frame_.reset();
    frame_.rows = rows;
    frame_.calls = 1;
    frame_.pos = pos;
    open_ = true;
    stream_ = stream;
    wall0_ = now_ns();
    used_ = 0;
    head_pair_ = -1;
    span_pair_ = take_pair(Stage::Count);
    if (span_pair_ >= 0)
        cudaEventRecord(reinterpret_cast<cudaEvent_t>(pool_[static_cast<size_t>(2 * span_pair_)]), cs(stream));
}

void Profile::add_call_rows(int64_t rows) {
    if (!open_) return;
    frame_.rows += rows;
    ++frame_.calls;
}

void Profile::end_call(void* stream) {
    if (!open_ || span_pair_ < 0) return;
    if (cudaEventRecord(reinterpret_cast<cudaEvent_t>(pool_[static_cast<size_t>(2 * span_pair_ + 1)]),
                        cs(stream)) == cudaSuccess)
        pair_done_[static_cast<size_t>(span_pair_)] = 1;
    else
        cudaGetLastError();
    resolve_and_report();
}

void Profile::head_done(void* stream) {
    if (!open_) return;
    head_pair_ = take_pair(Stage::ExpertGap);
    if (head_pair_ < 0) return;
    cudaEventRecord(reinterpret_cast<cudaEvent_t>(pool_[static_cast<size_t>(2 * head_pair_)]), cs(stream));
}

void Profile::tail_begin(void* stream) {
    if (!open_ || head_pair_ < 0) return;
    if (cudaEventRecord(reinterpret_cast<cudaEvent_t>(pool_[static_cast<size_t>(2 * head_pair_ + 1)]),
                        cs(stream)) == cudaSuccess)
        pair_done_[static_cast<size_t>(head_pair_)] = 1;
    else
        cudaGetLastError();
    head_pair_ = -1;
}

void Profile::set_experts(int64_t cached_rows, int64_t staged_rows, int64_t staged_bytes, double route_wait_ms,
                          double cpu_ms) {
    if (!open_) return;
    frame_.cached_rows = cached_rows;
    frame_.staged_rows = staged_rows;
    frame_.staged_bytes = staged_bytes;
    frame_.route_wait_ms = route_wait_ms;
    frame_.expert_cpu_ms = cpu_ms;
}

void Profile::add_ple(int64_t bytes, int64_t pages, int64_t hits, int64_t misses) {
    if (!open_) return;
    frame_.ple_bytes += bytes;
    frame_.ple_pages += pages;
    frame_.ple_hits += hits;
    frame_.ple_misses += misses;
}

void Profile::add_ple_launches(int64_t launches) {
    if (!open_) return;
    frame_.ple_launches += launches;
}

void Profile::emit(const std::string& text) {
    std::fputs(text.c_str(), stderr);
    if (const char* out = std::getenv("HYPER_QWEN4_PROFILE_OUT"); out != nullptr && out[0] != '\0') {
        if (std::FILE* f = std::fopen(out, "ab"); f != nullptr) {
            std::fputs(text.c_str(), f);
            std::fclose(f);
        }
    }
}

// One decode call into the window.  A stage that this call did not measure adds no sample, so its median is made
// of the calls that did and its count says so.  The window prints at its bound, never a line a call.
void Profile::decode_close_frame() {
    for (int s = 0; s < kStageCount; ++s) {
        const StageTally& t = frame_.stages[s];
        if (t.dev_scopes == 0 && t.cpu_scopes == 0) continue;
        // Ple and PleGather are host walls by design; every other bucket is device time.  One number a stage
        // keeps the report readable and the same shape as the prompt report, which prints both.
        decode_samples_[s].push_back(t.dev_scopes > 0 ? t.dev_ms : t.cpu_ms);
    }
    decode_busy_.push_back(frame_.dev_busy_ms());
    decode_wall_.push_back(frame_.wall_ms);
    decode_rows_ = frame_.rows;
    ++decode_calls_;
    open_ = false;
    used_ = 0;
    head_pair_ = -1;
    span_pair_ = -1;
    if (decode_calls_ >= decode_steps_) flush_decode();
}

// The one print of a decode window.  top is the sum of the top-level buckets per call, taken from the frame's own
// dev_busy_ms(), and wall is the host wall per call: the two numbers a decode number is read against.
void Profile::flush_decode() {
    if (!decode_ || decode_done_ || decode_calls_ == 0) return;
    DecodeTally tally;
    tally.calls = decode_calls_;
    tally.steps = decode_steps_;
    tally.rows = decode_rows_;
    for (int s = 0; s < kStageCount; ++s) decode_summarize(decode_samples_[s], tally.stages[s]);
    std::vector<double> busy = decode_busy_;
    std::sort(busy.begin(), busy.end());
    tally.top_med_ms = decode_percentile(busy, 0.5);
    std::vector<double> wall = decode_wall_;
    std::sort(wall.begin(), wall.end());
    tally.wall_med_ms = decode_percentile(wall, 0.5);
    emit(format_decode_report(tally));
    decode_done_ = true;   // the window is spent: every scope is off from here, so the run pays a bool a call
    for (auto& samples : decode_samples_) samples.clear();
    decode_busy_.clear();
    decode_wall_.clear();
}

void Profile::resolve_and_report() {
    if (!open_) return;
    if (span_pair_ >= 0 && pair_done_[static_cast<size_t>(span_pair_)]) {
        // One sync reads the whole frame.  It is the only synchronisation the profile adds.
        cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(pool_[static_cast<size_t>(2 * span_pair_ + 1)]));
        float span = 0.f;
        if (cudaEventElapsedTime(&span,
                                 reinterpret_cast<cudaEvent_t>(pool_[static_cast<size_t>(2 * span_pair_)]),
                                 reinterpret_cast<cudaEvent_t>(pool_[static_cast<size_t>(2 * span_pair_ + 1)])) ==
            cudaSuccess)
            frame_.dev_span_ms = static_cast<double>(span);
    }
    for (int p = 1; p < used_; ++p) {
        if (!pair_done_[static_cast<size_t>(p)]) continue;
        const Stage s = pair_stage_[static_cast<size_t>(p)];
        if (s == Stage::Count) continue;
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, reinterpret_cast<cudaEvent_t>(pool_[static_cast<size_t>(2 * p)]),
                                 reinterpret_cast<cudaEvent_t>(pool_[static_cast<size_t>(2 * p + 1)])) ==
            cudaSuccess)
            frame_.stages[stage_index(s)].add_dev(static_cast<double>(ms));
    }
    frame_.wall_ms = static_cast<double>(now_ns() - wall0_) / 1e6;
    const double busy = frame_.dev_busy_ms();
    frame_.idle_ms = frame_.dev_span_ms > busy ? frame_.dev_span_ms - busy : 0.0;

    if (decode_) {
        // Decode mode prints one window, not a line a call: the frame goes into the samples and the window
        // prints itself once its bound is reached (or at exit, when a run stops short of it).
        decode_close_frame();
        return;
    }

    emit(format_report(frame_));
    open_ = false;
    used_ = 0;
    head_pair_ = -1;
    span_pair_ = -1;
}

Profile::Dev::Dev(Stage s, void* stream, int n) {
    Profile& p = Profile::get();
    if (!p.wants(n) || !p.in_call()) return;
    pair_ = p.take_pair(s);
    if (pair_ < 0) return;
    stream_ = stream;
    if (cudaEventRecord(reinterpret_cast<cudaEvent_t>(p.pool_[static_cast<size_t>(2 * pair_)]), cs(stream)) !=
        cudaSuccess)
        cudaGetLastError();
}

Profile::Dev::~Dev() {
    if (pair_ < 0) return;
    Profile& p = Profile::get();
    if (cudaEventRecord(reinterpret_cast<cudaEvent_t>(p.pool_[static_cast<size_t>(2 * pair_ + 1)]),
                        cs(stream_)) == cudaSuccess)
        p.pair_done_[static_cast<size_t>(pair_)] = 1;
    else
        cudaGetLastError();
}

Profile::Cpu::Cpu(Stage s, int n) {
    Profile& p = Profile::get();
    if (!p.wants(n) || !p.in_call()) return;
    stage_ = s;
    t0_ = now_ns();
    armed_ = true;
}

Profile::Cpu::~Cpu() {
    if (!armed_) return;
    Profile& p = Profile::get();
    if (!p.in_call()) return;
    p.frame_.stages[stage_index(stage_)].add_cpu(static_cast<double>(now_ns() - t0_) / 1e6);
}

}  // namespace hyper::qwen4
