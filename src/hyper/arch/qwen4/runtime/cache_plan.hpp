// src/hyper/arch/qwen4/runtime/cache_plan.hpp - the cache's shape, derived once, and the bind that points at it.
//
// alloc_caches() used to do two jobs on every sequence bind: derive the shape of every layer's cache (the QSA
// layout arithmetic, the host tier's sizing, one printed line a block) and then point the unit's Block fields
// at that sequence's buffers.  A bind runs inside the per-layer, per-row loop of a batched call
// (runtime/engine/graphs.cpp, Engine::hold()), so the derivation was paid rows x layers times a step.
//
// CachePlan keeps the derivation: the requests in the exact order kv_alloc()/seq_alloc() are asked, the recurrent
// state's layout, and a count of how often the shape was derived.  A bind replays the requests against the
// sequence's own buffer list; it never re-derives the shape and prints nothing.
//
// Host only: no CUDA, no card, no model.  The derivation itself lives in model/qwen4.cpp, which knows the shape.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace hyper::qwen4 {

/// HYPER_QWEN4_FAST_BIND: 1 makes a sequence bind a pointer swap from the plan; unset or any other value keeps the
/// old path, which derives the shape and prints a line a block on every bind.  Read here so qwen4.cpp's reader and
/// --defaults print one rule, not two.
inline bool fast_bind_armed(const char* v) { return v == nullptr || !(v[0] == '0' && v[1] == '\0'); }

/// Which field of the unit's Block a request fills.  One value a pointer a layer keeps; the PLE pair lives on the
/// unit, not the block, because one block's per-layer embedding is the only reader.
enum class CacheSlot {
    kKQuants,
    kKQscales,
    kVQuants,
    kVQscales,
    kKCodes,
    kKScales,
    kVCodes,
    kVScales,
    kKeys,
    kVals,
    kIdxPool,
    kPleHist,
    kPleRing,
};

/// One buffer a sequence owns, in the order the unit asks for it.  `per` says which allocator answers: greater
/// than 0 is kv_alloc() (that many rows a bank), 0 is seq_alloc(), below 0 is the host KV tier's slab plane
/// `slab_plane` (a per-layer pointer, not a per-sequence allocation).
struct CacheRequest {
    int il = -1;
    CacheSlot slot = CacheSlot::kIdxPool;
    std::size_t bytes = 0;
    int per = 0;
    int slab_plane = -1;
    const char* what = "";
};

/// A gated delta net layer's recurrent state, as offsets in floats from the sequence's state buffer.
struct StateSpan {
    int il = -1;
    long long past = 0;   ///< B.past
    long long s = 0;      ///< B.s
};

/// The shape and the bind.  Copyable and cheap; the engine holds one for the life of the model.
class CachePlan {
public:
    /// Forget the shape, including the count: the next alloc_caches() derives again.  Called at the start of a
    /// derivation and by the unit's begin_pass(), so a second load of a model cannot reuse the first one's shape.
    void reset() {
        req_.clear();
        span_.clear();
        derives_ = 0;
    }

    /// The shape has been derived at least once.  False before the first bind.
    bool ready() const { return derives_ > 0; }

    /// How many times the shape was derived.  A bind that re-derives increments this; the bind arm must not.
    int derives() const { return derives_; }

    /// The derive path's one write, at its end.
    void derived() { ++derives_; }

    int add(int il, CacheSlot slot, std::size_t bytes, int per, int slab_plane, const char* what) {
        req_.push_back({il, slot, bytes, per, slab_plane, what != nullptr ? what : ""});
        return (int) req_.size() - 1;
    }

    void span(int il, long long past, long long s) { span_.push_back({il, past, s}); }

    const std::vector<CacheRequest>& requests() const { return req_; }
    const std::vector<StateSpan>& spans() const { return span_; }

    /// The pointer part, shared by the derive path and the bind: request i is pointed at granted[i], the sequence's
    /// own buffer for that request.  One function for both, so a bind cannot install an address the derive path
    /// would not have left there.
    std::vector<void*> install(const std::vector<void*>& granted) const {
        if (granted.size() < req_.size())
            throw std::logic_error("a sequence's buffers are fewer than the cache plan's requests");
        std::vector<void*> out(req_.size());
        for (std::size_t i = 0; i < req_.size(); ++i) out[i] = granted[i];
        return out;
    }

private:
    std::vector<CacheRequest> req_;
    std::vector<StateSpan> span_;
    int derives_ = 0;
};

}  // namespace hyper::qwen4
