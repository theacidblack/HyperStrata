// runtime/net_load/batch.hpp - the row counts a call runs, and the scratch they hold.
//
// A prompt call runs many rows through the trunk at once; a decode call runs one
// row a sequence and finishes a token.  Both sizes are fixed defaults here (1024
// and 128, the measured fast sizes in policy.cpp), not guesses a caller repeats.
// The scratch is the activation workspace those rows need: a planning model, not
// a measurement, so the balancer can reserve VRAM before the first call.
//
// The loan is how a decode step borrows that scratch and a read gives it back:
// loan() takes VRAM up to the budget less the floor, give_back() returns it, and
// a loan that would eat the floor is refused by name.  Pure arithmetic: no CUDA,
// no Engine, no model, no allocation.
#ifndef HYPER_QWEN4_RUNTIME_NET_LOAD_BATCH_HPP_
#define HYPER_QWEN4_RUNTIME_NET_LOAD_BATCH_HPP_

#include <string>

namespace hyper::net_load {

class Batch {
public:
    // The shipped defaults, the same numbers policy.cpp's Plan carries.
    static constexpr int kPromptBatch = 1024;
    static constexpr int kDecodeBatch = 128;

    // Scratch a row needs.  Derived from the 2048-wide hidden state at 4 bytes a
    // value: a decode row holds one hidden buffer, a prompt row holds the hidden
    // buffer and its accumulator.  Planning constants, adjusted only with a
    // measured number; they decide a reservation, never a result.
    static constexpr unsigned long long kHidden = 2048;
    static constexpr unsigned long long kAccumBytes = 4;
    static constexpr unsigned long long kPromptRowBytes = kHidden * kAccumBytes * 2ull;
    static constexpr unsigned long long kDecodeRowBytes = kHidden * kAccumBytes;

    Batch();
    Batch(unsigned long long budget_bytes, unsigned long long floor_bytes);

    int prompt_batch() const { return prompt_batch_; }
    int decode_batch() const { return decode_batch_; }

    /// Replace the sizes.  False and a named reason when a size is not positive
    /// or decode exceeds prompt (a decode step never runs more rows than a read).
    bool set_batches(int prompt, int decode);

    static unsigned long long prompt_scratch_bytes(int rows);
    static unsigned long long decode_scratch_bytes(int rows);

    /// Scratch the current sizes need: prompt and decode are not held at once,
    /// so the larger of the two is the reservation.
    unsigned long long scratch_bytes() const;

    /// The VRAM a loan may use before it would starve the floor.
    void set_budget(unsigned long long budget_bytes, unsigned long long floor_bytes);
    unsigned long long budget_bytes() const { return budget_; }
    unsigned long long floor_bytes() const { return floor_; }
    unsigned long long loaned_bytes() const { return loaned_; }
    unsigned long long free_bytes() const;

    /// Take scratch VRAM.  False and a named reason when the loan plus what is
    /// already out would leave less than the floor; nothing is taken then.
    bool loan(unsigned long long bytes);
    /// Return a loan; a return larger than what is out zeroes it and cannot
    /// wrap.  Returns what was actually returned.
    unsigned long long give_back(unsigned long long bytes);

    const char* reason() const { return reason_.c_str(); }

private:
    int prompt_batch_ = kPromptBatch;
    int decode_batch_ = kDecodeBatch;
    unsigned long long budget_ = 0;
    unsigned long long floor_ = 0;
    unsigned long long loaned_ = 0;
    std::string reason_ = "ok";
};

}  // namespace hyper::net_load

#endif  // HYPER_QWEN4_RUNTIME_NET_LOAD_BATCH_HPP_
