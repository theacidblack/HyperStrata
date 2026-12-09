// runtime/net_load/traffic.cpp - see traffic.hpp.
//
// Every decision is one comparison against a number the caller passed.  The
// ledger keeps the step's committed bytes, one fixed array of in-flight copies
// and two EWMA rates; retire() closes the loop.  Nothing here reads a clock,
// starts a thread or allocates, so two runs of the same calls agree exactly.
#include "runtime/net_load/traffic.hpp"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace hyper::net_load {
namespace {

// A timing comparison this close is treated as equal; one copy frame is far
// larger than this, so it only absorbs floating-point round-off.
constexpr double kEpsMs = 1e-9;

// Direction as an index into the two rate slots.  H2d is 0, D2h is 1; NVMe and
// an out-of-range value are -1 and own no slot.
int dir_slot(Direction dir) {
    switch (dir) {
        case Direction::H2d: return 0;
        case Direction::D2h: return 1;
        default: return -1;
    }
}

}  // namespace

const char* dir_name(Direction dir) {
    switch (dir) {
        case Direction::H2d: return "H2D";
        case Direction::D2h: return "D2H";
        case Direction::Nvme: return "NVMe";
    }
    return "unknown";
}

double Budget::bytes_per_step(Direction dir) const {
    double bps = 0.0;
    switch (dir) {
        case Direction::H2d: bps = h2d_bps; break;
        case Direction::D2h: bps = d2h_bps; break;
        default: return 0.0;
    }
    if (!(bps > 0.0) || !(step_ms > 0.0)) return 0.0;
    return bps * step_ms / 1000.0;
}

bool Budget::set_step_ms(double ms) {
    if (!(ms > 0.0) || !std::isfinite(ms)) return false;
    step_ms = ms;
    return true;
}

Traffic::Traffic(const Budget& budget) : budget_(budget) {}

void Traffic::set_budget(const Budget& b) { budget_ = b; }

bool Traffic::set_step_ms(double ms) {
    if (!budget_.set_step_ms(ms)) {
        refuse("traffic: step length %.6g ms refused: must be positive", ms);
        return false;
    }
    refusal_[0] = '\0';
    return true;
}

double Traffic::bps(Direction dir) const {
    switch (dir) {
        case Direction::H2d: return budget_.h2d_bps;
        case Direction::D2h: return budget_.d2h_bps;
        default: return 0.0;
    }
}

void Traffic::begin_step(Direction dir, double now_ms) {
    step_open_ = true;
    step_dir_ = dir;
    step_start_ms_ = now_ms;
    committed_ = 0;
    refusal_[0] = '\0';
}

void Traffic::end_step() {
    step_open_ = false;
    committed_ = 0;
}

bool Traffic::can_issue(unsigned long long bytes, Direction dir, double now_ms) const {
    if (!step_open_) return false;
    if (dir != step_dir_) return false;
    const double limit = budget_.bytes_per_step(dir);
    if (static_cast<double>(committed_) + static_cast<double>(bytes) > limit) return false;
    const double lane = bps(dir);
    // An unknown lane has a zero budget, so the check above already refused it;
    // the guard keeps the division safe anyway.
    const double cost = lane > 0.0 ? static_cast<double>(bytes) / lane * 1000.0 : 0.0;
    return now_ms + cost <= step_start_ms_ + budget_.step_ms + kEpsMs;
}

int Traffic::find_tag(int tag) const {
    for (int i = 0; i < n_; ++i) {
        if (entries_[i].tag == tag) return i;
    }
    return -1;
}

void Traffic::issue(unsigned long long bytes, Direction dir, double arrive_by_ms, int tag) {
    if (dir_slot(dir) < 0) {
        refuse("traffic: refused %s copy of %llu bytes: not a VRAM lane", dir_name(dir), bytes);
        return;
    }
    if (!step_open_) {
        refuse("traffic: refused %s copy of %llu bytes: no step open", dir_name(dir), bytes);
        return;
    }
    if (dir != step_dir_) {
        refuse("traffic: refused %s copy of %llu bytes: step is %s", dir_name(dir), bytes,
               dir_name(step_dir_));
        return;
    }
    if (find_tag(tag) >= 0) {
        refuse("traffic: refused %s copy of %llu bytes: tag %d already inflight", dir_name(dir),
               bytes, tag);
        return;
    }
    if (n_ >= kMaxInflight) {
        refuse("traffic: refused %s copy of %llu bytes: inflight table full", dir_name(dir), bytes);
        return;
    }
    const double limit = budget_.bytes_per_step(dir);
    if (static_cast<double>(committed_) + static_cast<double>(bytes) > limit) {
        refuse("traffic: refused %s copy of %llu bytes: budget %.0f committed %llu", dir_name(dir),
               bytes, limit, committed_);
        return;
    }
    const double lane = bps(dir);
    const double cost = lane > 0.0 ? static_cast<double>(bytes) / lane * 1000.0 : 0.0;
    const double finish_ms = step_start_ms_ + cost;
    if (finish_ms > arrive_by_ms + kEpsMs) {
        refuse("traffic: refused %s copy of %llu bytes: lands at %.3f ms, needs %.3f ms",
               dir_name(dir), bytes, finish_ms, arrive_by_ms);
        return;
    }

    Entry& e = entries_[n_++];
    e.tag = tag;
    e.dir = dir;
    e.bytes = bytes;
    e.issue_ms = step_start_ms_;
    e.arrive_by_ms = arrive_by_ms;
    committed_ += bytes;
    refusal_[0] = '\0';
}

void Traffic::retire(int tag, double now_ms) {
    const int i = find_tag(tag);
    if (i < 0) {
        refuse("traffic: retire refused: no copy in flight with tag %d", tag);
        return;
    }
    const Entry& e = entries_[i];
    const double elapsed_ms = now_ms - e.issue_ms;
    if (elapsed_ms > 0.0) {
        const double achieved = static_cast<double>(e.bytes) / elapsed_ms * 1000.0;
        const int slot = dir_slot(e.dir);
        if (slot >= 0) {
            if (!have_rate_[slot]) {
                rate_[slot] = achieved;
                have_rate_[slot] = true;
            } else {
                rate_[slot] = (1.0 - kAlpha) * rate_[slot] + kAlpha * achieved;
            }
        }
    }
    const bool late = now_ms > e.arrive_by_ms + kEpsMs;
    if (late) ++stalls_;
    window_[window_pos_] = late;
    window_pos_ = (window_pos_ + 1) % kWindow;
    if (window_n_ < kWindow) ++window_n_;

    entries_[i] = entries_[n_ - 1];
    --n_;
    refusal_[0] = '\0';
}

double Traffic::inflight(Direction dir) const {
    double total = 0.0;
    for (int i = 0; i < n_; ++i) {
        if (entries_[i].dir == dir) total += static_cast<double>(entries_[i].bytes);
    }
    return total;
}

double Traffic::rate(Direction dir) const {
    const int slot = dir_slot(dir);
    return slot < 0 ? 0.0 : rate_[slot];
}

double Traffic::slack_ms(double now_ms) const {
    if (!step_open_) return 0.0;
    const double lane = bps(step_dir_);
    const double limit = budget_.bytes_per_step(step_dir_);
    if (!(lane > 0.0) || !(limit > 0.0)) return 0.0;
    double left_bytes = limit - static_cast<double>(committed_);
    if (left_bytes < 0.0) left_bytes = 0.0;
    const double budget_slack = left_bytes / lane * 1000.0;
    double step_left = step_start_ms_ + budget_.step_ms - now_ms;
    if (step_left < 0.0) step_left = 0.0;
    return budget_slack < step_left ? budget_slack : step_left;
}

double Traffic::throttle() const {
    if (window_n_ <= 0) return 0.0;
    int late = 0;
    for (int i = 0; i < window_n_; ++i) {
        if (window_[i]) ++late;
    }
    return static_cast<double>(late) / static_cast<double>(window_n_);
}

void Traffic::reset() {
    step_open_ = false;
    step_dir_ = Direction::H2d;
    step_start_ms_ = 0.0;
    committed_ = 0;
    n_ = 0;
    for (int i = 0; i < kMaxInflight; ++i) entries_[i] = Entry{};
    rate_[0] = rate_[1] = 0.0;
    have_rate_[0] = have_rate_[1] = false;
    stalls_ = 0;
    for (int i = 0; i < kWindow; ++i) window_[i] = false;
    window_pos_ = 0;
    window_n_ = 0;
    refusal_[0] = '\0';
}

std::string Traffic::explain() const {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "traffic step=%s budget=%.0fB committed=%lluB inflight_h2d=%.0fB "
                  "inflight_d2h=%.0fB rate_h2d=%.0fB/s rate_d2h=%.0fB/s stalls=%d throttle=%.3f",
                  step_open_ ? dir_name(step_dir_) : "none", budget_.bytes_per_step(step_dir_),
                  committed_, inflight(Direction::H2d), inflight(Direction::D2h),
                  rate(Direction::H2d), rate(Direction::D2h), stalls_, throttle());
    return std::string(buf);
}

void Traffic::refuse(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(refusal_, sizeof refusal_, fmt, args);
    va_end(args);
    std::fprintf(stderr, "%s\n", refusal_);
}

}  // namespace hyper::net_load
