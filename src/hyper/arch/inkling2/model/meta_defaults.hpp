// src/hyper/arch/inkling2/model/meta_defaults.hpp - metadata keys that change the arithmetic are present, or the
// file is not this model; and the one documented default that is worth printing.
//
// W12 audit: a key that changes maths, routing, sampling or the stop condition must not fall back to a silent
// zero/false/empty.  require_meta() names the key and throws; the loader wraps every such read with it.
// note_default() prints a documented, data-backed default once per process (vocab_size from token_embd.width),
// so a load either refuses or says which value it assumed.  Header-only, no CUDA: the host test drives it.
#pragma once

#include <stdexcept>
#include <string>

namespace hyper::inkling2 {

namespace detail {
struct Notes {
    std::string id[8];
    int n = 0;
};
inline Notes& notes() {
    static Notes s;
    return s;
}
}  // namespace detail

/// Forget the once-only notes (the test calls this between cases).
inline void reset_notes() { detail::notes() = detail::Notes{}; }

/// Throw naming `<arch>.<key>` when a key that changes the model's arithmetic is absent.
inline void require_meta(bool present, const std::string& arch, const char* key) {
    if (!present) throw std::runtime_error("the GGUF has no " + arch + "." + key);
}

/// Refuse when no stop id is available: a run that cannot stop is a defect, not a run to --max-new.
inline void require_stop(bool any_stop) {
    if (!any_stop)
        throw std::runtime_error(
            "the GGUF has no stop token: none of tokenizer.ggml.eos_token_id, tokenizer.ggml.eot_token_id "
            "or tokenizer.ggml.eom_token_id is set, and --eos-ids was not given");
}

/// Print `line` the first time `id` is seen in this process; true when it printed.  At most 8 ids are kept.
inline bool note_default(const char* id, const std::string& line, void (*out)(const char*, void*), void* user) {
    detail::Notes& n = detail::notes();
    for (int i = 0; i < n.n; ++i)
        if (n.id[i] == id) return false;
    if (n.n < 8) n.id[n.n++] = id;
    if (out) out(line.c_str(), user);
    return true;
}

}  // namespace hyper::inkling2
