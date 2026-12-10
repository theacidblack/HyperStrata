// runtime/net_load/hit_rate.cpp - see hit_rate.hpp.
#include "runtime/net_load/hit_rate.hpp"

#include <cstdio>

namespace hyper::net_load {

void HitRate::advance(long long tokens) {
    if (tokens <= 0) return;
    tokens_ += tokens;
    // A prompt chunk can be many windows in one call, so this is a loop and not an if: the window
    // number is the step clock, and it must not fall behind the token clock it is named for.
    while (tokens_ >= kWindow) {
        tokens_ -= kWindow;
        ++window_;
        hits_ = 0;
        uses_ = 0;
    }
}

double HitRate::hit_percent() const {
    if (uses_ == 0) return 100.0;
    return 100.0 * static_cast<double>(hits_) / static_cast<double>(uses_);
}

int HitRate::report(char* out, int cap) const {
    if (out == nullptr || cap <= 0) return 0;
    const int n = std::snprintf(out, static_cast<std::size_t>(cap),
                                "expert hit rate: %.1f%% (window %lld, %llu of %llu uses)", hit_percent(),
                                window_, hits_, uses_);
    if (n < 0 || n >= cap) {
        out[0] = '\0';   // truncation is not a report: the caller sees nothing rather than half a line
        return 0;
    }
    return n;
}

void HitRate::reset() {
    hits_ = 0;
    uses_ = 0;
    tokens_ = 0;
    window_ = 1;
}

}  // namespace hyper::net_load
