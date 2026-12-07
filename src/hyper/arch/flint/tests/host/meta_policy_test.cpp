// src/hyper/arch/flint/tests/host/meta_policy_test.cpp
// The four GGUF metadata rules whose silent default is a wrong answer, each against a metadata map built here:
// context beyond the file's declaration, rope scaling the engine cannot apply, no stop ids, one stop id, and
// add_bos_token.  Host only: no file, no card, no CUDA.  Accepted cases print their one line on stderr, so the
// "printed once" behaviour is visible in the log.
//
// Exit 0 prints "meta_policy_test: PASS".
#include "../../runtime/meta_policy.hpp"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>

namespace {

using hyper::MetaType;
using hyper::MetaValue;
using hyper::MetaGet;

int g_fails = 0;

std::map<std::string, MetaValue>& g_meta() {
    static std::map<std::string, MetaValue> m;
    return m;
}

MetaGet lookup() {
    return [](const std::string& k) -> const MetaValue* {
        const auto it = g_meta().find(k);
        return it == g_meta().end() ? nullptr : &it->second;
    };
}

MetaValue num(uint64_t v) {
    MetaValue m;
    m.type = MetaType::U32;
    m.u = v;
    return m;
}

MetaValue text(const char* s) {
    MetaValue m;
    m.type = MetaType::STRING;
    m.s = s;
    return m;
}

void put(const char* k, MetaValue v) { g_meta()[k] = std::move(v); }

// Runs f and requires it to throw a message holding every needle.
template <class F>
void throws_naming(const char* what, F&& f, std::initializer_list<const char*> needles) {
    try {
        f();
    } catch (const std::exception& e) {
        const std::string w = e.what();
        for (const char* n : needles)
            if (w.find(n) == std::string::npos) {
                std::fprintf(stderr, "meta_policy_test: %s: message lacks '%s': %s\n", what, n, w.c_str());
                ++g_fails;
                return;
            }
        return;
    }
    std::fprintf(stderr, "meta_policy_test: %s: did not refuse\n", what);
    ++g_fails;
}

template <class F>
void accepts(const char* what, F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "meta_policy_test: %s: refused: %s\n", what, e.what());
        ++g_fails;
    }
}

}  // namespace

int main() {
    using namespace hyper::meta_policy;

    // 1. Context: the request exceeds the file's declaration and both numbers are named.
    g_meta().clear();
    put("flint.context_length", num(32768));
    throws_naming("context 32k at 131k", [&] { refuse_context_beyond(lookup(), "flint", 131072); },
                  {"32768", "131072"});

    // At or under the declaration passes; absent prints that the request is unchecked.
    put("flint.context_length", num(131072));
    accepts("context 128k at 128k", [&] { refuse_context_beyond(lookup(), "flint", 131072); });
    g_meta().clear();
    accepts("context absent", [&] { refuse_context_beyond(lookup(), "flint", 131072); });

    // 2. Rope scaling present and unsupported: refused, naming the key and its value.
    g_meta().clear();
    put("flint.rope.scaling.type", text("linear"));
    put("flint.rope.scaling.factor", num(4));
    throws_naming("rope linear x4", [&] { refuse_rope_scaling(lookup(), "flint"); },
                  {"rope.scaling.type", "linear", "rope.scaling.factor", "4"});
    g_meta().clear();
    put("flint.rope.scaling.original_context_length", num(32768));
    throws_naming("rope original context only", [&] { refuse_rope_scaling(lookup(), "flint"); },
                  {"rope.scaling.original_context_length"});
    g_meta().clear();
    put("flint.rope.scaling.type", text("none"));
    accepts("rope none", [&] { refuse_rope_scaling(lookup(), "flint"); });

    // 3. No stop ids at all: refused, naming all three keys.
    g_meta().clear();
    throws_naming("no stop ids", [&] { stop_ids_from(lookup()); },
                  {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"});

    // 4. One stop id: accepted, the key it came from is kept.
    g_meta().clear();
    put("tokenizer.ggml.eos_token_id", num(128001));
    {
        const StopIds s = stop_ids_from(lookup());
        if (s.ids.size() != 1 || s.ids[0] != 128001 || s.keys[0] != "tokenizer.ggml.eos_token_id") {
            std::fprintf(stderr, "meta_policy_test: one stop id: wrong set\n");
            ++g_fails;
        }
    }
    // Two keys naming the same id keep one id.
    put("tokenizer.ggml.eot_token_id", num(128001));
    {
        const StopIds s = stop_ids_from(lookup());
        if (s.ids.size() != 1) {
            std::fprintf(stderr, "meta_policy_test: duplicate stop id: %zu ids\n", s.ids.size());
            ++g_fails;
        }
    }

    // 5. add_bos_token: true is refused by name, false and absent pass.
    g_meta().clear();
    put("tokenizer.ggml.add_bos_token", num(1));
    throws_naming("add_bos true", [&] { read_add_bos(lookup()); }, {"tokenizer.ggml.add_bos_token", "true"});
    g_meta().clear();
    put("tokenizer.ggml.add_bos_token", num(0));
    if (read_add_bos(lookup()) != 0) {
        std::fprintf(stderr, "meta_policy_test: add_bos false: not 0\n");
        ++g_fails;
    }
    g_meta().clear();
    if (read_add_bos(lookup()) != -1) {
        std::fprintf(stderr, "meta_policy_test: add_bos absent: not -1\n");
        ++g_fails;
    }

    if (g_fails != 0) {
        std::fprintf(stderr, "meta_policy_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("meta_policy_test: PASS\n");
    return 0;
}
