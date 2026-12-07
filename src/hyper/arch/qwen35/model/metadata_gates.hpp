// src/hyper/arch/qwen35/model/metadata_gates.hpp - the metadata keys that change the run.
//
// A key that changes arithmetic, positional encoding or the stop condition is either present in the
// file or the file is refused by name.  A key that only bounds the run (the declared context) is
// compared with the request and the effective value is printed once.  These decisions are pure so a
// host test can pin them without a card; the engine calls them at load.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace hyper {

// The file's declared context length is a ceiling on --max-context.  A smaller request is accepted
// and the effective value is printed once; a larger one is refused, naming both numbers.
struct ContextGate {
    std::string refusal;   // non-empty: refuse the file
    std::string line;      // printed once at load
};

inline ContextGate gate_context(int64_t declared, int requested, const std::string& arch) {
    ContextGate g;
    if (declared > 0 && requested > declared) {
        g.refusal = "--max-context asks for " + std::to_string(requested) + " tokens; the GGUF declares " +
                    std::to_string(declared) + " (" + arch + ".context_length)";
        return g;
    }
    if (declared > 0)
        g.line = "context: " + std::to_string(requested) + " tokens, of the " + std::to_string(declared) +
                 " the file declares (" + arch + ".context_length)";
    else
        g.line = "context: " + std::to_string(requested) +
                 " tokens; the file declares no " + arch + ".context_length";
    return g;
}

// nextn_predict_layers absent means the file carries no block to guess ahead.  That is a load-time
// fact, not a quiet default: print it once, or refuse when a flag asked for the block.
struct DraftGate {
    std::string refusal;   // non-empty: the requested flags need the block
    std::string line;      // printed once at load
};

inline DraftGate gate_draft(int nextn_layers, bool block_found, bool requested, bool required,
                            const std::string& arch) {
    DraftGate g;
    if (block_found || !requested) return g;
    if (nextn_layers < 0) {
        if (required) {
            g.refusal = arch + ".nextn_predict_layers is absent, so the file carries no block to guess ahead; " +
                        std::string("--draft-model and --batch-mtp need one");
        } else {
            g.line = "the draft is off: " + arch + ".nextn_predict_layers is absent, so the file carries no block "
                     "to guess ahead and the MTP speedup is not run";
        }
        return g;
    }
    if (nextn_layers == 0) {
        if (required) {
            g.refusal = arch + ".nextn_predict_layers is 0, so the file declares no block to guess ahead; "
                        "--draft-model and --batch-mtp need one";
        } else {
            g.line = "the draft is off: " + arch + ".nextn_predict_layers is 0, so the file declares no block "
                     "to guess ahead and the MTP speedup is not run";
        }
        return g;
    }
    g.line = "the draft is off: " + arch + ".nextn_predict_layers is " + std::to_string(nextn_layers) +
             ", but the file has no usable nextn block tensor; --mtp off silences this";
    return g;
}

// A standalone draft/MTP head is a GGUF published on its own: nextn_predict_layers and/or nextn.*
// tensors, and no blk.0.* trunk.  Loaded with --model it can only fail on the first trunk tensor,
// which names the wrong thing; name the file for what it is instead.  Loaded with --draft-model it
// is the right file, and its own head tensors must all be present.
struct DraftFileGate {
    bool standalone = false;   // the file is a draft head, not a model
    std::string refusal;       // non-empty: refuse the file
    std::string line;          // printed once at load
};

// `has_tensor` answers for the file being tested, which is not always the model file: a
// --draft-model is a second file.  The head tensors are the three load_drafter() cannot run without;
// nextn.shared_head_norm.weight is optional (it falls back to the model's output norm).
inline DraftFileGate gate_draft_file(bool as_draft, int nextn_layers, bool has_nextn_tensor,
                                     bool has_trunk_tensor, const std::string& path,
                                     const std::function<bool(const std::string&)>& has_tensor) {
    DraftFileGate g;
    g.standalone = (has_nextn_tensor || nextn_layers > 0) && !has_trunk_tensor;
    if (!g.standalone) return g;
    if (!as_draft) {
        g.refusal = "this GGUF is a draft/MTP head, not a model: " + path +
                    " carries nextn.* tensors and no blk.0.* trunk, so load it with --draft-model <file> "
                    "beside the model it belongs to";
        return g;
    }
    for (const char* n : {"nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight"}) {
        if (has_tensor(n)) continue;
        g.refusal = "the draft head is incomplete: " + path + " has no tensor " + n;
        return g;
    }
    g.line = "draft head: " + path + " is a standalone draft/MTP head (nextn block, no trunk); it is read only "
             "through --draft-model";
    return g;
}

// rope.dimension_count absent would rotate the whole head silently.  The file is asked for the key;
// when it is missing the engine rotates the head width and says so once.
struct RopeGate {
    std::string line;      // printed once at load
};

inline RopeGate gate_rope(bool key_present, int head_dim, const std::string& arch) {
    RopeGate g;
    if (key_present) return g;
    g.line = arch + ".rope.dimension_count is absent; the rotary is applied to all " +
             std::to_string(head_dim) + " values of a head (assumed, not read from the file)";
    return g;
}

// A missing vocabulary names the token table, not the block or embedding counts.
inline std::string missing_token_table(const std::string& arch) {
    return "the GGUF has no token table: no " + arch + ".vocab_size and no 2-D token_embd.weight to take a "
           "width from";
}

// The stop list: the file's eos/eot/eom, unless --eos-ids named its own.  All absent is a refusal
// before generation; one present is printed once with the ids it used.
struct StopGate {
    std::vector<int64_t> ids;
    std::string refusal;   // non-empty: no stop token at all
    std::string line;      // printed once when the file supplied the ids
};

inline StopGate gate_stops(const int64_t* candidates, const char* const* keys, int n) {
    StopGate g;
    std::string named;
    for (int i = 0; i < n; ++i) {
        if (candidates[i] < 0) continue;
        bool seen = false;
        for (int64_t id : g.ids) seen = seen || id == candidates[i];
        if (seen) continue;
        g.ids.push_back(candidates[i]);
        if (!named.empty()) named += ", ";
        named += std::string(keys[i]) + "=" + std::to_string(candidates[i]);
    }
    if (g.ids.empty()) {
        std::string all;
        for (int i = 0; i < n; ++i) {
            if (i) all += ", ";
            all += keys[i];
        }
        g.refusal = "the GGUF has no stop token and --eos-ids was not given: " + all + " are all absent";
        return g;
    }
    g.line = "stop tokens from the file: " + named;
    return g;
}

}  // namespace hyper
