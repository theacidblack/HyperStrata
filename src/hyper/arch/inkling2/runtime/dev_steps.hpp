// src/hyper/arch/inkling2/runtime/dev_steps.hpp - the decode step histogram (STRATA_DEV_LOG).
//
// A request's average decode rate hides the tail: one step that waited on the driver or the page
// cache raises the mean and names nothing.  This keeps one duration per decode step, then prints
// p50/p90/p99, the maximum, which step was the worst, and how many steps ran above twice the
// median.  A step is one pass through the decode loop (one verified window), not one token.
#pragma once

#include <string>
#include <vector>

namespace strata::poly {

struct DevSteps {
    std::vector<double> ms;

    void add(double value) { ms.push_back(value); }
    bool empty() const { return ms.empty(); }
    std::size_t size() const { return ms.size(); }
    void clear() { ms.clear(); }

    /// One line, `DEV_STEPS ` prefix, no space inside a value.  Empty when no step was recorded.
    std::string line() const;
};

}  // namespace strata::poly
