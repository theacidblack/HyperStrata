// src/hyper/arch/qwen4/model/qwen4_meta.hpp - the metadata keys a missing value must not silently replace.
//
// Header-only and GPU-free.  A key that decides arithmetic, positional encoding or the stop condition
// is either read from the file or the file is refused by name; a key with a safe declared default is
// assumed with one line that names the key and the value it assumed.  Never a silent zero.
#pragma once

#include "artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace hyper {

namespace qwen4_meta {

/// One key's resolution.  `refused` means the file is refused and `text` names the key; otherwise `text`
/// is the one-time line to print at load, and is empty when the key was simply present.
struct Decision {
    int64_t value = 0;
    bool refused = false;
    std::string text;
};

inline bool integral(const MetaValue* v, int64_t& out) {
    if (!v || !v->is_num()) return false;
    out = (int64_t) v->u;
    return true;
}

inline std::string num_text(const MetaValue* v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v->num());
    return buf;
}

/// `vocab_size` absent: the token table's own width is the same number, so the fallback stays and is named.
inline Decision vocab_size(const MetaValue* vocab, int64_t table_width) {
    int64_t n = 0;
    if (integral(vocab, n)) return {n, false, ""};
    return {table_width, false,
            "no qwen4exp.vocab_size; assuming " + std::to_string(table_width) + " tokens from token_embd.weight"};
}

/// `expert_shared_feed_forward_length` absent: an equal routed width is this model's shape, so it stays and is named.
inline Decision shared_feed_forward(const MetaValue* v, int64_t routed_width) {
    int64_t n = 0;
    if (integral(v, n)) return {n, false, ""};
    return {routed_width, false,
            "no qwen4exp.expert_shared_feed_forward_length; assuming " + std::to_string(routed_width) +
                " from expert_feed_forward_length"};
}

/// `nextn_predict_layers` absent: the file ships only its trunk blocks, so the MTP drafter is off.  A missing
/// optional head is not a reason to refuse a model.  A value that is not a number cannot be read at all.
inline Decision nextn_layers(const MetaValue* v) {
    if (!v) return {0, false, ""};
    int64_t n = 0;
    if (!integral(v, n))
        return {0, true, "qwen4exp.nextn_predict_layers is not a number; the file's nextn block cannot be read"};
    return {n, false, ""};
}

/// `split.count` absent: one file is what a file without the key is.  Assumed, printed once.
inline Decision split_count(const MetaValue* v) {
    int64_t n = 0;
    if (!v) return {1, false, "no split.count; assuming 1 (this file is the whole model)"};
    if (!integral(v, n) || n < 1)
        return {0, true, "split.count is not a positive number; the file's split cannot be read"};
    return {n, false, ""};
}

/// `rope.scaling.*`: this engine rotates with the file's rope.freq_base only.  A file that asks for a
/// scaled rotation is refused by name rather than loaded unscaled, which would degrade past its training
/// context with no message.  `none` with factor 1 and the declared context is not scaling.
inline std::string rope_refusal(const MetaValue* type, const MetaValue* factor, const MetaValue* original,
                                int64_t declared_context) {
    std::string why;
    auto add = [&](const std::string& s) {
        if (!why.empty()) why += "; ";
        why += s;
    };
    if (type && !(type->type == MetaType::STRING && type->s == "none"))
        add("rope.scaling.type is " + (type->type == MetaType::STRING ? "\"" + type->s + "\""
                                                                     : std::string("<not a string>")));
    if (factor && !(factor->is_num() && std::fabs(factor->num() - 1.0) < 1e-9))
        add("rope.scaling.factor is " + (factor->is_num() ? num_text(factor) : std::string("<not a number>")));
    if (original && !(original->is_num() && original->num() == (double) declared_context))
        add("rope.scaling.original_context_length is " +
            (original->is_num() ? std::to_string((int64_t) original->num()) : std::string("<not a number>")));
    if (why.empty()) return "";
    return why + "; this engine does not apply rope scaling and will not load the file unscaled";
}

/// The stop condition.  The file names its end ids; a file with none of the three keys cannot stop a
/// reply, so it is refused by name.  `note` names the keys the ids came from.
struct StopIds {
    std::vector<int32_t> ids;
    std::string note;
    std::string refusal;
};

inline StopIds stop_ids(const MetaValue* eos, const MetaValue* eot, const MetaValue* eom) {
    StopIds r;
    const std::pair<const char*, const MetaValue*> rows[3] = {
        {"tokenizer.ggml.eos_token_id", eos},
        {"tokenizer.ggml.eot_token_id", eot},
        {"tokenizer.ggml.eom_token_id", eom},
    };
    std::string keys;
    for (const auto& row : rows) {
        const MetaValue* v = row.second;
        if (!v) continue;
        std::vector<int32_t> got;
        if (v->is_num()) {
            got.push_back((int32_t) v->u);
        } else if (v->type == MetaType::ARRAY && v->count == v->items.size()) {
            for (const MetaValue& e : v->items) {
                if (!e.is_num()) {
                    r.refusal = std::string(row.first) + " holds a value that is not a token id";
                    return r;
                }
                got.push_back((int32_t) e.u);
            }
        } else {
            r.refusal = std::string(row.first) + " is not a list of token ids this reader can hold";
            return r;
        }
        for (int32_t id : got)
            if (std::find(r.ids.begin(), r.ids.end(), id) == r.ids.end()) r.ids.push_back(id);
        if (!keys.empty()) keys += ", ";
        keys += row.first;
    }
    if (r.ids.empty()) {
        r.refusal = "the GGUF has no tokenizer.ggml.eos_token_id, tokenizer.ggml.eot_token_id or "
                    "tokenizer.ggml.eom_token_id; a reply could never stop";
        return r;
    }
    r.note = "stop ids from " + keys;
    return r;
}

/// The run's context against the file's declared one.  A run may ask for less; asking for more is refused
/// by name with both numbers.
inline std::string context_refusal(int64_t declared, int64_t requested) {
    if (declared <= 0 || requested <= declared) return "";
    return "the run asks for " + std::to_string(requested) + " tokens of context and the file declares " +
           std::to_string(declared);
}

}  // namespace qwen4_meta

}  // namespace hyper
