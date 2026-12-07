// src/hyper/arch/flint/runtime/meta_policy.hpp
// The GGUF keys whose silent default is a wrong answer: the context bound, rope scaling, the stop set, and
// add_bos_token.  Each is either present and honoured, or the file is refused by name (or, where the semantics live
// in the tokenizer pack, the value is printed once so a mismatch is visible).
//
// Pure host functions over a key lookup, so tests/engines/flint/host/meta_policy_test.cpp builds the metadata map by hand and
// needs no file and no card.  The loader (model/flint.cpp) and the CLI (runtime/main.cpp) are the only callers.
#pragma once

#include "artifact/gguf_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hyper {

/// The GGUF metadata of the open model, by exact key; null when the key is absent.  Engine::meta_value() is the
/// production lookup.
using MetaGet = std::function<const MetaValue*(const std::string&)>;

namespace meta_policy {

inline std::string number_text(const MetaValue* v) {
    if (!v || !v->is_num()) return "?";
    if (v->type == MetaType::F32 || v->type == MetaType::F64) {
        char b[32];
        std::snprintf(b, sizeof b, "%g", v->f);
        return b;
    }
    return std::to_string((long long) v->u);
}

// rope scaling turns different positions into the same angle; this engine computes rope from rope.freq_base only.
// `rope.scaling.type = none`, or no scaling key at all, is the only state it can honour.  Anything else is refused
// with the keys and their values, rather than loaded unscaled (which would silently change every score past the
// file's trained context).
inline void refuse_rope_scaling(const MetaGet& get, const std::string& arch) {
    const std::string pre = arch + ".";
    const MetaValue* type = get(pre + "rope.scaling.type");
    const MetaValue* factor = get(pre + "rope.scaling.factor");
    const MetaValue* orig = get(pre + "rope.scaling.original_context_length");
    const bool type_none = !type || (type->type == MetaType::STRING && type->s == "none");
    if (type_none && !factor && !orig) return;
    std::string sets;
    const auto add = [&](const char* key, const std::string& v) {
        if (!sets.empty()) sets += ", ";
        sets += pre + key + "=" + v;
    };
    if (type) add("rope.scaling.type", type->type == MetaType::STRING ? type->s : std::string("(not a string)"));
    if (factor) add("rope.scaling.factor", number_text(factor));
    if (orig) add("rope.scaling.original_context_length", number_text(orig));
    throw std::runtime_error("the GGUF sets " + sets +
                             "; this engine reads rope.freq_base only and does not apply rope scaling, so it "
                             "refuses the file instead of running it unscaled");
}

// The request may not exceed what the file declares.  A file that declares no context_length is not comparable, so
// the request is printed as unchecked (never silently assumed to fit).  Requested <= declared passes.
inline void refuse_context_beyond(const MetaGet& get, const std::string& arch, long long requested) {
    const MetaValue* ctx = get(arch + ".context_length");
    if (!ctx) {
        std::fprintf(stderr, "hyper: the GGUF has no %s.context_length; --max-context %lld is unchecked\n",
                     arch.c_str(), requested);
        return;
    }
    const long long declared = (long long) ctx->num();
    if (declared <= 0)
        throw std::runtime_error("the GGUF declares " + arch + ".context_length " + std::to_string(declared) +
                                 "; this engine needs a positive context boundary from the file");
    if (requested <= declared) return;
    throw std::runtime_error("the model declares " + arch + ".context_length " + std::to_string(declared) +
                             " tokens, and --max-context asks for " + std::to_string(requested) +
                             "; this engine does not run past the file's context. Lower --max-context to " +
                             std::to_string(declared) + " or load a file that declares the longer context");
}

// The stop set, from the three ids a GGUF names.  None at all is a refusal, not a reply that never stops.  One or
// more are taken and printed once, naming the keys, so what ends a reply is visible at load.
struct StopIds {
    std::vector<int32_t> ids;
    std::vector<std::string> keys;   // parallel to ids
};

inline StopIds stop_ids_from(const MetaGet& get) {
    static const char* kKeys[] = {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                  "tokenizer.ggml.eom_token_id"};
    StopIds out;
    for (const char* key : kKeys) {
        const MetaValue* v = get(key);
        // is_num() admits F32/F64, whose payload read_value() fills in .f only (.u stays 0), so the value is read
        // through num(); the integer path is the same cast of the same bits as before.
        if (!v || !v->is_num()) continue;
        const double n = v->num();
        if (n < 0.0 || n > 2147483647.0) continue;   // out of int32 range (a negative id arrives as a huge .u)
        const int32_t id = (int32_t) n;
        bool seen = false;
        for (int32_t have : out.ids) seen = seen || have == id;
        if (seen) continue;
        out.ids.push_back(id);
        out.keys.emplace_back(key);
    }
    if (out.ids.empty())
        throw std::runtime_error("the GGUF names no stop token: tokenizer.ggml.eos_token_id, "
                                 "tokenizer.ggml.eot_token_id and tokenizer.ggml.eom_token_id are all absent or not "
                                 "numbers; pass --eos-ids or load a file that names them");
    std::string line = "hyper: stop ids:";
    for (size_t i = 0; i < out.ids.size(); ++i)
        line += " " + out.keys[i] + "=" + std::to_string(out.ids[i]);
    std::fprintf(stderr, "%s\n", line.c_str());
    return out;
}

// add_bos_token: the engine never adds a BOS (the tokenizer pack writes add_bos_token false unconditionally,
// tools/hyper_tokenizer.py), so true cannot be honoured and is refused by name.  false and absent are printed
// once; -1 = absent, 0 = false.
inline int read_add_bos(const MetaGet& get) {
    const MetaValue* v = get("tokenizer.ggml.add_bos_token");
    if (!v || !v->is_num()) {
        std::fprintf(stderr, "hyper: the GGUF has no tokenizer.ggml.add_bos_token; the tokenizer pack's false "
                             "stands, no BOS is added\n");
        return -1;
    }
    // num(), not .u: a F32/F64 value fills .f only, so .u reads 0 and true would pass as false.
    if (v->num() != 0.0)
        throw std::runtime_error("the GGUF sets tokenizer.ggml.add_bos_token true; this engine never adds a BOS "
                                 "(the tokenizer pack writes add_bos_token false), so it refuses rather than run "
                                 "a prompt without the model's BOS");
    std::fprintf(stderr, "hyper: tokenizer.ggml.add_bos_token false; no BOS is added\n");
    return 0;
}

}  // namespace meta_policy
}  // namespace hyper
