// tests/engines/inkling2/host/meta_required_test.cpp - W12: a metadata key that changes the arithmetic
// is present or the file is refused by name, and the one documented default prints once.
//
// No card, no model file: a minimal key map stands in for a GGUF header.  Each case removes one key and requires
// the loader's own helper (model/meta_defaults.hpp) to name it; the full map must pass.  The default case drives
// note_default() twice and counts the prints, so "once" is asserted, not assumed.
//
// Needs a CMake row in dev/CMakeLists.txt (target + add_test); it is not wired by this change because root
// CMakeLists.txt belongs to the orchestrator.
#include "model/meta_defaults.hpp"

#include <cstdio>
#include <set>
#include <string>

namespace {

int fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "hyper_ink_meta_required_test: %s\n", what);
        ++fails;
    }
}

void prints(const char*, void* user) { ++*static_cast<int*>(user); }

// The keys the loader refuses on, as a set so a case can erase one.
std::set<std::string> full_map() {
    return {"inkling2.expert_weights_scale", "inkling2.final_logit_softcapping",
            "inkling2.vocab_size_unpadded", "tokenizer.ggml.eos_token_id"};
}

// The loader's rule, in the order inkling2.cpp and main.cpp apply it.  Empty means every key was there.
std::string check(const std::set<std::string>& m, const std::string& arch = "inkling2") {
    try {
        hyper::inkling2::require_meta(m.count(arch + ".expert_weights_scale") != 0, arch, "expert_weights_scale");
        hyper::inkling2::require_meta(m.count(arch + ".final_logit_softcapping") != 0, arch, "final_logit_softcapping");
        hyper::inkling2::require_meta(m.count(arch + ".vocab_size_unpadded") != 0, arch, "vocab_size_unpadded");
        hyper::inkling2::require_stop(m.count("tokenizer.ggml.eos_token_id") != 0 ||
                                       m.count("tokenizer.ggml.eot_token_id") != 0 ||
                                       m.count("tokenizer.ggml.eom_token_id") != 0);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

}  // namespace

int main() {
    // 1. the full map passes
    expect(check(full_map()).empty(), "a complete map was refused");

    // 2. each key, removed, is named by the refusal
    for (const char* key : {"inkling2.expert_weights_scale", "inkling2.final_logit_softcapping",
                            "inkling2.vocab_size_unpadded"}) {
        std::set<std::string> m = full_map();
        m.erase(key);
        const std::string why = check(m);
        expect(!why.empty(), "a missing key was accepted");
        expect(why.find(key) != std::string::npos, "the refusal does not name the key");
    }

    // 3. no stop id at all is refused by name
    {
        std::set<std::string> m = full_map();
        m.erase("tokenizer.ggml.eos_token_id");
        const std::string why = check(m);
        expect(!why.empty(), "a file with no stop token was accepted");
        expect(why.find("stop token") != std::string::npos, "the stop refusal does not say what is missing");
    }

    // 4. a documented, data-backed default prints exactly once
    {
        hyper::inkling2::reset_notes();
        int n = 0;
        const bool first = hyper::inkling2::note_default("vocab_size", "vocab from the table\n", prints, &n);
        const bool second = hyper::inkling2::note_default("vocab_size", "vocab from the table\n", prints, &n);
        expect(first && !second, "the default note did not print once");
        expect(n == 1, "the default note printed a number of times other than one");
        hyper::inkling2::reset_notes();   // a second load of a second file notes it again
        hyper::inkling2::note_default("vocab_size", "vocab from the table\n", prints, &n);
        expect(n == 2, "the note did not return after a reset");
    }

    if (fails) {
        std::fprintf(stderr, "hyper_ink_meta_required_test: FAIL: %d\n", fails);
        return 1;
    }
    std::printf("hyper_ink_meta_required_test: PASS\n");
    return 0;
}
