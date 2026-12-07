// src/hyper/arch/inkling2/runtime/dev_steps.cpp - the decode step histogram's one line.  Pure: no clock, no card.
#include "dev_steps.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

namespace strata::poly {

namespace {

/// Nearest-rank percentile on a sorted copy, as the panel reads it: p50 of an even count is the
/// lower middle step, never interpolated, because a step is a whole model pass.
double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const std::size_t n = sorted.size();
    const std::size_t rank = (std::size_t) std::ceil(p / 100.0 * (double) n);
    const std::size_t index = rank == 0 ? 0 : std::min(rank - 1, n - 1);
    return sorted[index];
}

}  // namespace

std::string DevSteps::line() const {
    if (ms.empty()) return {};
    std::vector<double> sorted = ms;
    std::sort(sorted.begin(), sorted.end());
    const double p50 = percentile(sorted, 50.0);
    const double p90 = percentile(sorted, 90.0);
    const double p99 = percentile(sorted, 99.0);
    const double top = sorted.back();
    std::size_t worst = 0;
    for (std::size_t i = 1; i < ms.size(); ++i)
        if (ms[i] > ms[worst]) worst = i;
    const double limit = 2.0 * p50;
    const std::size_t over = (std::size_t) std::count_if(ms.begin(), ms.end(), [limit](double v) {
        return v > limit;
    });
    char out[256];
    std::snprintf(out, sizeof out,
                  "DEV_STEPS n=%zu p50_ms=%.2f p90_ms=%.2f p99_ms=%.2f max_ms=%.2f worst_step=%zu over2x=%zu",
                  ms.size(), p50, p90, p99, top, worst, over);
    return out;
}

}  // namespace strata::poly
