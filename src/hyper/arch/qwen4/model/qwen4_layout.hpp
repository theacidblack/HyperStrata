// src/hyper/arch/qwen4/model/qwen4_layout.hpp - the qwen4exp shape read from a GGUF's metadata, and a check on it.
//
// Header-only and GPU-free: src/hyper/qwen4.cpp reads a real file through it, and
// tests/core/qwen4_geometry_test.cpp builds a synthetic header and asserts the same values.  Every number
// here comes from RAW/plan/qwen4-2026-12-04/FACTS.md, read from the owner's file on 2026-12-04.  It is not
// the 2560-wide, 320M-row variant the tree's inherited kernels were written for; the
// numbers are this file's (2048 wide, 128-value PLE rows, 160,003,584 rows).
#pragma once

#include "artifact/gguf_reader.hpp"
#include "ple/qwen4_ple.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace hyper {

// The safe ceilings the relaxed keys are held to.  One owner each, so the shape reader, the engine's fixed
// stack arrays and the card router cannot drift (runtime.hpp's kMaxUsed is this kQwen4MaxUsed).
inline constexpr int kQwen4MaxExperts = 512;      // kernels.cu route_kernel: ROUTE_PER (16) * WARP (32)
inline constexpr int kQwen4MaxUsed = 32;          // runtime.hpp kMaxUsed; int ids[kMaxUsed] in engine.cpp
inline constexpr int kQwen4FfBlock = 32;          // finest native quant block: a whole row is a multiple of it
inline constexpr int kQwen4MaxContext = 1 << 24;  // sanity ceiling; the run is bounded by context_refusal()

/// Qwen4-35B-A3B's shape, as its GGUF declares it.  The values are the file's; nothing here is used as a
/// run setting (context_length is read, never applied).
struct Qwen4Shape {
    int block_count = 0;          ///< 41: 40 trunk blocks + block 40, the nextn/MTP block
    int context_length = 0;       ///< 1048576 in the file; a file property, not the run's context
    int n_embd = 0;               ///< 2048
    int n_head = 0;               ///< 16 attention query heads
    int n_kv = 0;                 ///< 2 attention key/value heads
    int head_dim = 0;             ///< 256 attention key and value width
    int value_dim = 0;            ///< 256, the same as head_dim
    int n_rot = 0;                ///< 64 rotary dimensions of the 256
    int rope_sections[4] = {};    ///< 11, 11, 10, 0
    float freq_base = 0.f;        ///< 1e7
    float rms_eps = 0.f;          ///< 1e-6
    int n_expert = 0;             ///< 256 routed experts
    int n_used = 0;               ///< 8 routed a token
    int n_ff = 0;                 ///< 512, an expert's intermediate width
    int n_ff_shexp = 0;           ///< 512, the shared expert's intermediate width
    int n_nextn = 0;              ///< 1 nextn/MTP block; 0 when the file ships only its trunk
    int ssm_conv = 0;             ///< 4, the gated delta net's convolution kernel
    int ssm_state = 0;            ///< 128, a GDN head's state width
    int ssm_groups = 0;           ///< 16 GDN query/key head groups
    int ssm_rank = 0;             ///< 32 GDN value heads (time_step_rank)
    int ssm_inner = 0;            ///< 4096, the GDN value width
    int attn_interval = 0;        ///< 4, full_attention_interval (a summary, not the split)
    std::vector<int> recurrent;   ///< attention.recurrent_layers: 1 is a GDN block, 0 a full-attention block
    std::vector<int> compress;    ///< attention.compress_ratios: 4 on the attention blocks, 0 elsewhere
    int hc = 0;                   ///< 4 hyper-connection streams
    int hc_lr = 0;                ///< 256, the hyper-connections' low rank
    int idx_heads = 0;            ///< 4 indexer query heads
    int idx_key = 0;              ///< 128 indexer key width
    int idx_top_k = 0;            ///< 2048 context tokens the indexer selects
    int ple_head_dim = 0;         ///< 128, embedding_length_per_layer_input
    int ple_type = 0;             ///< the PLE tensor's own GGML type id, read from its GGUF record
    int64_t ple_row_bytes = 0;    ///< one row's stride in bytes, from ple_type and the tensor's row width
    int ple_ngram = 0;            ///< 3
    int ple_heads_per_ngram = 0;  ///< 8
    int ple_conv = 0;             ///< 4
    int ple_eos = 0;              ///< 248044
    int ple_image = 0;            ///< 248056
    std::vector<int> ple_layers;             ///< ple.layers: exactly [1]
    std::vector<int64_t> ple_layer_multipliers;   ///< 3 values
    std::vector<int64_t> ple_head_offsets;        ///< 16 values, the n-gram table's head starts
    std::vector<int64_t> ple_head_vocab_sizes;    ///< 16 values, the rows each head owns
    int n_layer = 0;              ///< block_count - n_nextn = 40 trunk blocks, with or without the nextn block
    int n_recurrent = 0;          ///< 30 GDN blocks
    int n_attn = 0;               ///< 11 full-attention blocks, block 40 among them

    /// The rows of per_layer_token_embd.weight.  The 16 head ranges end before this; the check is <=, never
    /// == (the file has 498 unreachable padding rows after them).
    static constexpr int64_t kPleTableRows = 160003584;

    /// Whether block `i` is a gated delta net block rather than full attention.
    bool recurrent_at(int i) const {
        return i >= 0 && i < (int) recurrent.size() && recurrent[(size_t) i] != 0;
    }
    /// Whether block `i` is one of the 11 full-attention blocks, the MTP block included.
    bool attention_at(int i) const { return !recurrent_at(i); }
    /// Block `i`'s compression ratio, or 0 when the file does not describe it.  Block 40 is described by a
    /// 41-block file; a 40-block file's draft head may come from another file, and its own array stops at 39.
    int compress_at(int i) const {
        return i >= 0 && i < (int) compress.size() ? compress[(size_t) i] : 0;
    }
};

/// Why block 40 cannot be the MTP drafter, or an empty string when it can.  The block must be the file's one
/// nextn block, a full-attention block and not a gated delta net, with its own routed experts and the four
/// nextn tensors.  CPU-only, so the loader and the geometry test refuse the same shape for the same reason.
inline std::string qwen4_mtp_problem(const Qwen4Shape& s, bool recurrent, bool attn_tensors, bool moe,
                                    bool nextn_tensors) {
    if (s.n_nextn != 1)
        return "the file declares " + std::to_string(s.n_nextn) + " nextn blocks, this port needs exactly 1";
    if (s.n_layer != s.block_count - s.n_nextn)
        return "block " + std::to_string(s.n_layer) + " is not the nextn block of " +
               std::to_string(s.block_count) + " blocks";
    if (recurrent)
        return "block " + std::to_string(s.n_layer) + " is a gated delta net block, not the MTP block's full attention";
    if (!attn_tensors)
        return "block " + std::to_string(s.n_layer) + " has no full-attention tensors (attn_q/attn_k/attn_v/attn_output)";
    if (!moe) return "block " + std::to_string(s.n_layer) + " has no routed experts";
    if (!nextn_tensors)
        return "block " + std::to_string(s.n_layer) +
               " is missing one of its nextn tensors (eh_proj/enorm/hnorm/hc_head_up/down/norm)";
    return {};
}

/// The six tensors that make block 40 a usable MTP drafter, in the order the loader reads them.
inline constexpr const char* kNextnTensorNames[6] = {
    "nextn.eh_proj.weight",     "nextn.enorm.weight",       "nextn.hnorm.weight",
    "nextn.hc_head_up.weight",  "nextn.hc_head_down.weight", "nextn.hc_head_norm.weight"};

/// What a file's optional nextn/MTP block is.  A missing optional head is never a reason to refuse a model: a
/// file that ships only its trunk blocks loads, with the drafter off and one line saying why.  A file that ships
/// some of the block's tensors but not all of them is refused by name, naming the first missing tensor.  A run
/// that asked for a head by flag (`--draft-model`, `--draft on`) and finds none is refused by name, naming the
/// flag and the block.  Host-only so the loader and its test share one rule.
struct NextnPlan {
    bool trunk_only = false;  ///< no nextn tensors at all: load the trunk and leave the drafter off
    bool draft = false;       ///< all six tensors are present: block 40 is the drafter
    std::string note;         ///< trunk_only: the one line printed at load
    std::string refusal;      ///< non-empty: refuse the file, by name
};

/// `has(full)` answers whether a full tensor name is in the model or the draft file; `block` is the block's
/// prefix ("blk.40." for this model); `draft_required` is a flag that asked for the head and `flag` names it.
template <class Has>
NextnPlan plan_nextn(Has has, const std::string& block, bool draft_required, const char* flag) {
    constexpr int kCount = (int) (sizeof(kNextnTensorNames) / sizeof(kNextnTensorNames[0]));
    NextnPlan p;
    int present = 0;
    std::string missing;
    for (const char* name : kNextnTensorNames) {
        if (has(block + name)) {
            ++present;
        } else if (missing.empty()) {
            missing = block + name;
        }
    }
    if (present == 0) {
        // No block at all: the trunk alone loads.  Only a flag that asked for the head turns this into a refusal.
        if (draft_required) {
            p.refusal = std::string("qwen4exp: ") + (flag && *flag ? flag : "the draft flag") +
                        " needs the nextn/MTP block " + block + kNextnTensorNames[0] +
                        ", and this file carries none";
            return p;
        }
        p.trunk_only = true;
        p.note = "qwen4exp: the file carries no nextn block, so the MTP drafter is off; the trunk runs alone";
        return p;
    }
    if (present < kCount) {
        // Some of the block is there and some is not: name the tensor that is missing, not a trunk tensor.
        p.refusal = "qwen4exp: " + missing + " is missing; the nextn/MTP block is present but is not a usable drafter";
        return p;
    }
    p.draft = true;
    return p;
}

/// DFlash2 sidecar (slice 2a/2b, TODO.md R2): the 81-tensor GGUF pack (6 globals + 15x5 drafter
/// layers), plan only.  No tensor is read for compute and none is uploaded: the validated index is
/// stored and the file stays open in df2_; upload lands with the forward slice.  Names are the
/// Basalt `wanted()` set (dflash2_attach.py:57-68) as GGUF tensors: per-layer names carry the
/// `layers.<i>.` prefix and shapes are GGUF order [in, out].  The numeric target list is not pinned
/// here (the design section-1 owed check blocks slice 2c): targets arrive as a parameter, empty
/// means the count is derived from fc.weight and no layer number is hardcoded.
inline constexpr int kDflash2Globals = 6;
inline constexpr int kDflash2PerLayer = 15;
inline constexpr int kDflash2Layers = 5;   ///< 81 = 6 + 15x5, the quoted pack shape
inline constexpr int kDflash2Tensors = kDflash2Globals + kDflash2PerLayer * kDflash2Layers;
inline constexpr int kDflash2Hidden = 2048;
inline constexpr int kDflash2Heads = 16;
inline constexpr int kDflash2KvHeads = 2;
inline constexpr int kDflash2HeadDim = 128;
static_assert(kDflash2Tensors == 81, "the DFlash2 pack is 6 + 15x5 = 81 tensors");

/// The sidecar's tensor names in builder order: 6 globals, then 15 a drafter layer.
inline std::vector<std::string> dflash2_tensor_names(int layers) {
    std::vector<std::string> names = {"fc.weight", "hidden_norm.weight", "norm.weight",
                                      "candidate_selector.hidden_projection.weight",
                                      "candidate_selector.predecessor_codebook",
                                      "candidate_selector.successor_codebook"};
    static const char* kSuffix[kDflash2PerLayer] = {
        "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
        "self_attn.k_proj.weight", "self_attn.v_proj.weight",        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight", "self_attn.k_norm.weight",        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",      "mlp.down_proj.weight",           "attention_conv.base_kernel",
        "attention_conv.kernel_projection.weight", "mlp_conv.base_kernel",
        "mlp_conv.kernel_projection.weight"};
    for (int i = 0; i < layers; ++i)
        for (const char* s : kSuffix) names.push_back("layers." + std::to_string(i) + "." + s);
    return names;
}

/// Whether `path` names a GGUF sidecar.  Slice 2 reads GGUF only; DF2P `.pack` and raw safetensors
/// inputs are refused by name at the open site (conversion slice owed), never probed as GGUF.
inline bool dflash2_gguf_sidecar_name(const std::string& path) {
    const std::string suf = ".gguf";
    return path.size() > suf.size() && path.compare(path.size() - suf.size(), suf.size(), suf) == 0;
}

/// What the sidecar plan validated.  `types` is a tensor a name in builder order; recorded, not read.
struct Dflash2Plan {
    bool ok = false;
    int layers = 0;
    int targets = 0;                  ///< tap count: metadata if given, else derived from fc.weight
    std::vector<int> target_ids;      ///< as given (empty until the section-1 check names metadata keys)
    std::vector<std::string> names;   ///< the validated 81, builder order
    std::vector<uint32_t> types;      ///< GGUF type id a tensor, builder order
    std::string refusal;              ///< non-empty: refuse the sidecar, by tensor name
};

/// The slice-2 plan over a sidecar.  `find(name)` returns its TensorInfo or null; `present` lists
/// every name in the file, for the exact-set gate.  Refusals name the tensor and what was expected,
/// in the upload_as shape: "<name> is [shape] <type>, expected [...]".
/// Shapes pin only what the quoted geometry pins (hidden 2048, NH=16/NKV=2/HD=128): the drafter's
/// intermediate width is cross-checked between gate/up/down, never hardcoded, and the conv kernels,
/// codebooks and selector projection are rank-checked only until the section-1 config check records
/// their widths.  Types accept the set future kernels are quoted for (Q4_0 pack, Q8_0 rounding,
/// BF16/F32 host tensors); every other type is refused by name.
template <class Find>
Dflash2Plan plan_dflash2(Find find, const std::vector<std::string>& present, int hidden = kDflash2Hidden,
                         const std::vector<int>& targets = {}, int n_trunk = 40) {
    Dflash2Plan p;
    auto fail = [&p](std::string r) {
        p.refusal = std::move(r);
        return p;
    };
    const std::vector<std::string> want = dflash2_tensor_names(kDflash2Layers);
    for (const std::string& name : want)
        if (find(name) == nullptr)
            return fail("qwen4exp: dflash2 " + name + ": missing; the sidecar must carry the exact 81-tensor name set (6 + 15x5)");
    for (const std::string& name : present)
        if (std::find(want.begin(), want.end(), name) == want.end())
            return fail("qwen4exp: dflash2 " + name + ": unexpected; the sidecar must carry the exact 81-tensor name set (6 + 15x5)");
    if (present.size() != want.size())
        return fail("qwen4exp: dflash2 sidecar carries " + std::to_string(present.size()) + " tensors, expected 81 (6 + 15x5)");
    for (int t : targets)
        if (t < 0 || t >= n_trunk - 1)
            return fail("qwen4exp: dflash2 target layer " + std::to_string(t) +
                        " is out of range; a tap reads layer t+1, so 0 <= t < " +
                        std::to_string(n_trunk - 1) + " on this trunk");
    p.target_ids = targets;

    auto shape_str = [](const TensorInfo& t) {
        std::string s = "[";
        for (size_t d = 0; d < t.shape.size(); ++d) s += (d ? ", " : "") + std::to_string(t.shape[d]);
        return s + "] " + t.type_name();
    };
    // F32=0, Q4_0=2, Q8_0=8, BF16=30 (artifact/gguf_reader.hpp's ggml_type_name table).
    auto type_ok = [](uint32_t t) { return t == 0 || t == 2 || t == 8 || t == 30; };
    for (const std::string& name : want) {
        const TensorInfo* t = find(name);
        p.types.push_back(t->type);
        if (!type_ok(t->type))
            return fail("qwen4exp: dflash2 " + t->name + ": type " + t->type_name() + " (" +
                        std::to_string(t->type) + ") not supported in slice 2");
    }
    auto is2d = [](const TensorInfo* t) { return t->shape.size() == 2; };
    auto want2d = [&](const char* name, int64_t in, int64_t out) -> bool {
        const TensorInfo* t = find(name);
        if (t->shape.size() != 2 || (int64_t) t->shape[0] != in || (int64_t) t->shape[1] != out) {
            p.refusal = "qwen4exp: dflash2 " + t->name + " is " + shape_str(*t) + ", expected [" +
                        std::to_string(in) + ", " + std::to_string(out) + "]";
            return false;
        }
        return true;
    };
    auto want1d = [&](const char* name, int64_t n) -> bool {
        const TensorInfo* t = find(name);
        if (t->shape.size() != 1 || (int64_t) t->shape[0] != n) {
            p.refusal = "qwen4exp: dflash2 " + t->name + " is " + shape_str(*t) + ", expected [" +
                        std::to_string(n) + "]";
            return false;
        }
        return true;
    };
    // fc first: its input width is hidden a tap, so it derives (and cross-checks) the tap count.
    {
        const TensorInfo* fc = find("fc.weight");
        const uint64_t h = (uint64_t) hidden;
        if (!is2d(fc) || fc->shape[1] != h || fc->shape[0] == 0 || fc->shape[0] % h != 0)
            return fail("qwen4exp: dflash2 fc.weight is " + shape_str(*fc) + ", expected [" +
                        std::to_string(hidden) + "*targets, " + std::to_string(hidden) +
                        "] in GGUF order [in, out] (Basalt's [hidden, hidden*targets] transposed)");
        const int derived = (int) (fc->shape[0] / h);
        if (!targets.empty() && derived != (int) targets.size())
            return fail("qwen4exp: dflash2 fc.weight is " + shape_str(*fc) + ", which taps " +
                        std::to_string(derived) + " layers, but the sidecar metadata names " +
                        std::to_string(targets.size()) + " targets");
        p.targets = derived;
    }
    if (!want1d("hidden_norm.weight", hidden)) return p;
    if (!want1d("norm.weight", hidden)) return p;
    {   // Selector projection and codebooks: rank only; their widths are owed (design section 1).
        const TensorInfo* t = find("candidate_selector.hidden_projection.weight");
        if (!is2d(t))
            return fail("qwen4exp: dflash2 " + t->name + " is " + shape_str(*t) + ", expected a 2-D projection");
        for (const char* codebook : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}) {
            const TensorInfo* c = find(codebook);
            bool empty = c->shape.empty();
            for (uint64_t d : c->shape) empty = empty || d == 0;
            if (empty)
                return fail("qwen4exp: dflash2 " + c->name + " is " + shape_str(*c) +
                            ", expected non-empty codebook dims");
        }
    }
    for (int i = 0; i < kDflash2Layers; ++i) {
        const std::string pre = "layers." + std::to_string(i) + ".";
        if (!want1d((pre + "input_layernorm.weight").c_str(), hidden)) return p;
        if (!want1d((pre + "post_attention_layernorm.weight").c_str(), hidden)) return p;
        if (!want2d((pre + "self_attn.q_proj.weight").c_str(), hidden,
                    (int64_t) kDflash2Heads * kDflash2HeadDim)) return p;
        if (!want2d((pre + "self_attn.k_proj.weight").c_str(), hidden,
                    (int64_t) kDflash2KvHeads * kDflash2HeadDim)) return p;
        if (!want2d((pre + "self_attn.v_proj.weight").c_str(), hidden,
                    (int64_t) kDflash2KvHeads * kDflash2HeadDim)) return p;
        if (!want2d((pre + "self_attn.o_proj.weight").c_str(),
                    (int64_t) kDflash2Heads * kDflash2HeadDim, hidden)) return p;
        if (!want1d((pre + "self_attn.q_norm.weight").c_str(), kDflash2HeadDim)) return p;
        if (!want1d((pre + "self_attn.k_norm.weight").c_str(), kDflash2HeadDim)) return p;
        // MLP: gate/up agree on the intermediate width and down consumes it; the width is the file's.
        const TensorInfo* gate = find(pre + "mlp.gate_proj.weight");
        const TensorInfo* up = find(pre + "mlp.up_proj.weight");
        const TensorInfo* down = find(pre + "mlp.down_proj.weight");
        if (!is2d(gate) || (int64_t) gate->shape[0] != hidden)
            return fail("qwen4exp: dflash2 " + gate->name + " is " + shape_str(*gate) + ", expected [" +
                        std::to_string(hidden) + ", <ff>]");
        if (!is2d(up) || (int64_t) up->shape[0] != hidden || up->shape[1] != gate->shape[1])
            return fail("qwen4exp: dflash2 " + up->name + " is " + shape_str(*up) + ", expected [" +
                        std::to_string(hidden) + ", " + std::to_string(gate->shape[1]) + "] like " + gate->name);
        if (!is2d(down) || down->shape[0] != gate->shape[1] || (int64_t) down->shape[1] != hidden)
            return fail("qwen4exp: dflash2 " + down->name + " is " + shape_str(*down) + ", expected [" +
                        std::to_string(gate->shape[1]) + ", " + std::to_string(hidden) + "]");
        for (const char* conv : {"attention_conv.base_kernel", "mlp_conv.base_kernel"}) {
            const TensorInfo* t = find(pre + conv);
            bool empty = t->shape.empty();
            for (uint64_t d : t->shape) empty = empty || d == 0;
            if (empty)
                return fail("qwen4exp: dflash2 " + t->name + " is " + shape_str(*t) +
                            ", expected non-empty conv kernel dims");
        }
        for (const char* proj : {"attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight"}) {
            const TensorInfo* t = find(pre + proj);
            if (!is2d(t))
                return fail("qwen4exp: dflash2 " + t->name + " is " + shape_str(*t) +
                            ", expected a 2-D projection");
        }
    }
    p.ok = true;
    p.layers = kDflash2Layers;
    p.names = want;
    return p;
}

/// Reads the PLE table's own type and row width from its GGUF tensor record, so the row stride comes from
/// THIS tensor and never from the trunk's quant type.  A file whose trunk is Q4_K and whose
/// per_layer_token_embd.weight is Q8_0 gets the Q8_0 stride (136 bytes for 128 values), not the trunk's.
/// A type with no row decoder leaves ple_row_bytes 0, and PleTable::open() refuses it by type id and tensor
/// name.  ne0 is the row width; ne1 is the row count, which the reader takes from the same record.
inline void read_qwen4_ple_tensor(const hyper::TensorInfo& tensor, Qwen4Shape& s) {
    s.ple_type = (int) tensor.type;
    const int64_t row_width = tensor.shape.empty() ? 0 : (int64_t) tensor.shape[0];
    s.ple_row_bytes = row_width > 0 ? qwen4::ple_row_bytes_for((int) tensor.type, row_width) : 0;
}

namespace qwen4_detail {

/// Reads an integer array; every item must be numeric.  False with `err` when it is absent, not an array,
/// truncated by the reader's sample limit, or holds a non-number.
inline bool read_ints(const hyper::MetaValue* v, const char* key, std::vector<int64_t>& out, std::string& err) {
    if (!v) {
        err = std::string("qwen4exp: ") + key + " is missing";
        return false;
    }
    if (v->type != hyper::MetaType::ARRAY) {
        err = std::string("qwen4exp: ") + key + " is not an array";
        return false;
    }
    if (v->count != v->items.size()) {
        err = std::string("qwen4exp: ") + key + " has " + std::to_string(v->count) +
              " values, more than this reader keeps";
        return false;
    }
    out.clear();
    out.reserve(v->items.size());
    for (const hyper::MetaValue& e : v->items) {
        if (!e.is_num()) {
            err = std::string("qwen4exp: ") + key + " holds a value that is not a number";
            return false;
        }
        out.push_back((int64_t) e.u);
    }
    return true;
}

}  // namespace qwen4_detail

/// Reads and checks every key the qwen4exp port depends on, naming the first key that is missing or wrong.
/// `get` is a callable taking a full GGUF key and returning a const MetaValue* (or null).
template <class Get>
bool read_qwen4_shape(Get get, Qwen4Shape& s, std::string& err) {
    s = Qwen4Shape{};
    err.clear();
    const std::string prefix = "qwen4exp.";

    auto fail = [&](const std::string& what) {
        err = "qwen4exp: " + what;
        return false;
    };
    auto find = [&](const char* key) { return get((prefix + key).c_str()); };
    auto expect = [&](const char* key, long long got, long long want) {
        if (got == want) return true;
        return fail(std::string(key) + " is " + std::to_string(got) + ", this port expects " +
                    std::to_string(want));
    };
    auto num = [&](const char* key, int64_t& out) {
        const hyper::MetaValue* v = find(key);
        if (!v) return fail(std::string(key) + " is missing");
        if (!v->is_num()) return fail(std::string(key) + " is not a number");
        out = (int64_t) v->u;
        return true;
    };
    auto real = [&](const char* key, double& out) {
        const hyper::MetaValue* v = find(key);
        if (!v) return fail(std::string(key) + " is missing");
        if (!v->is_num()) return fail(std::string(key) + " is not a number");
        out = v->num();
        return true;
    };
    auto ints = [&](const char* key, std::vector<int64_t>& out) {
        return qwen4_detail::read_ints(find(key), key, out, err);
    };

    int64_t v = 0;
    double d = 0.0;

    // 40 blocks is the trunk alone; 41 is the trunk plus block 40, the nextn/MTP block.  The final check below
    // pairs the count with nextn_predict_layers, so a 40-block file must declare no nextn block and a 41-block
    // file one.
    if (!num("block_count", v)) return false;
    if (v != 40 && v != 41)
        return fail("block_count is " + std::to_string(v) +
                    ", this port runs 40 trunk blocks (block_count 40 with no nextn block, or 41 with one)");
    s.block_count = (int) v;
    // context_length is the file's declared maximum, and a finetune may declare another (131072, 262144, ...).
    // It is read, never applied: the run is bounded by qwen4_meta::context_refusal() against --max-context. The
    // only floors are the engine's 16-token minimum and an int-safe ceiling; anything else is refused by name.
    if (!num("context_length", v)) return false;
    if (v < 16 || v > kQwen4MaxContext)
        return fail("context_length is " + std::to_string(v) + ", this port runs 16 to " +
                    std::to_string(kQwen4MaxContext) + " tokens of context");
    s.context_length = (int) v;
    if (!num("embedding_length", v) || !expect("embedding_length", v, 2048)) return false;
    s.n_embd = (int) v;

    if (!num("attention.head_count", v) || !expect("attention.head_count", v, 16)) return false;
    s.n_head = (int) v;
    if (!num("attention.head_count_kv", v) || !expect("attention.head_count_kv", v, 2)) return false;
    s.n_kv = (int) v;
    if (!num("attention.key_length", v) || !expect("attention.key_length", v, 256)) return false;
    s.head_dim = (int) v;
    if (!num("attention.value_length", v) || !expect("attention.value_length", v, 256)) return false;
    s.value_dim = (int) v;
    if (s.n_head * s.head_dim != 4096) return fail("attention.head_count * attention.key_length is not 4096");

    if (!num("rope.dimension_count", v) || !expect("rope.dimension_count", v, 64)) return false;
    s.n_rot = (int) v;
    if (!real("rope.freq_base", d) || std::fabs(d - 10000000.0) > 1e-6) {
        return fail("rope.freq_base is " + std::to_string(d) + ", this port expects 10000000.0");
    }
    s.freq_base = (float) d;
    {
        std::vector<int64_t> sec;
        if (!ints("rope.dimension_sections", sec)) return false;
        if (sec.size() != 4) return fail("rope.dimension_sections has " + std::to_string(sec.size()) +
                                         " values, this port expects 4");
        const int want[4] = {11, 11, 10, 0};
        for (int i = 0; i < 4; ++i) {
            if (!expect("rope.dimension_sections", sec[(size_t) i], want[i])) return false;
            s.rope_sections[i] = (int) sec[(size_t) i];
        }
    }
    // The file stores 1e-6 as float32; comparing it to the double literal would refuse every real file.
    if (!real("attention.layer_norm_rms_epsilon", d) || std::fabs(d - 1e-06) > 1e-12) {
        return fail("attention.layer_norm_rms_epsilon is " + std::to_string(d) + ", this port expects 1e-06");
    }
    s.rms_eps = (float) d;

    // expert_count is the finetune's to choose: a pruned or widened MoE (128, 512) is legal. Every slot array
    // and buffer is sized from the value; the only hard ceiling is the card router, which orders ROUTE_PER*WARP
    // (512) experts. Above it the router has no lane, so the file is refused by name, never run wrongly.
    if (!num("expert_count", v)) return false;
    if (v < 1 || v > kQwen4MaxExperts)
        return fail("expert_count is " + std::to_string(v) + ", this port runs 1 to " +
                    std::to_string(kQwen4MaxExperts) + " routed experts");
    s.n_expert = (int) v;
    // expert_used_count is the finetune's to choose up to kMaxUsed: the engine's fixed stack arrays
    // (int ids[kMaxUsed], CpuExpert host[kCpuRows*kMaxUsed], ...) and route_rows()'s one-warp-a-token kernel
    // hold exactly that many, and route_rows throws above 32. A value above it is refused by name.
    if (!num("expert_used_count", v)) return false;
    if (v < 1 || v > kQwen4MaxUsed)
        return fail("expert_used_count is " + std::to_string(v) + ", this port routes 1 to " +
                    std::to_string(kQwen4MaxUsed) + " experts a token");
    s.n_used = (int) v;
    if (s.n_used > s.n_expert)
        return fail("expert_used_count is " + std::to_string(s.n_used) + ", more than the " +
                    std::to_string(s.n_expert) + " experts the file has");
    // expert_feed_forward_length is the finetune's to choose; it must be whole native quant blocks so every
    // product can walk a row. 32 is the finest block (q4_0/q5_0/q8_0/IQ4_NL); a coarser type the file ships is
    // held to its own block at load by cpu_expert_types_ok(), which refuses by tensor name. The buffers that
    // hold a width (g_split_, q8_split_, ff) are sized from the value, so only divisibility is required here.
    if (!num("expert_feed_forward_length", v)) return false;
    if (v < kQwen4FfBlock || v % kQwen4FfBlock != 0)
        return fail("expert_feed_forward_length is " + std::to_string(v) +
                    ", this port needs a positive multiple of " + std::to_string(kQwen4FfBlock));
    s.n_ff = (int) v;
    // expert_shared_feed_forward_length is optional: absent, the shared expert is as wide as a routed one (the
    // qwen4_meta::shared_feed_forward rule, now reachable). When present it is held to the same whole-block rule.
    if (const hyper::MetaValue* sv = find("expert_shared_feed_forward_length")) {
        if (!sv->is_num()) return fail("expert_shared_feed_forward_length is not a number");
        const int64_t want = (int64_t) sv->u;
        if (want < kQwen4FfBlock || want % kQwen4FfBlock != 0)
            return fail("expert_shared_feed_forward_length is " + std::to_string(want) +
                        ", this port needs a positive multiple of " + std::to_string(kQwen4FfBlock));
        s.n_ff_shexp = (int) want;
    } else {
        s.n_ff_shexp = s.n_ff;   // equal-width default; load_shape() prints the one line that names it
    }
    // The nextn/MTP block is optional.  A file published without it (ggml-org, OpenUncensored, synthetic0x) is a
    // 40-block trunk and loads with the drafter off; the key absent means 0.  A value above 1 is still refused by
    // name, because this engine guesses with one block at most.
    {
        const hyper::MetaValue* nv = find("nextn_predict_layers");
        if (nv == nullptr) {
            s.n_nextn = 0;
        } else {
            if (!nv->is_num()) return fail("nextn_predict_layers is not a number");
            const int64_t n = (int64_t) nv->u;
            if (n < 0 || n > 1)
                return fail("nextn_predict_layers is " + std::to_string(n) +
                            ", this port runs a file with 0 or 1 nextn blocks");
            s.n_nextn = (int) n;
        }
    }

    if (!num("ssm.conv_kernel", v) || !expect("ssm.conv_kernel", v, 4)) return false;
    s.ssm_conv = (int) v;
    if (!num("ssm.state_size", v) || !expect("ssm.state_size", v, 128)) return false;
    s.ssm_state = (int) v;
    if (!num("ssm.group_count", v) || !expect("ssm.group_count", v, 16)) return false;
    s.ssm_groups = (int) v;
    if (!num("ssm.time_step_rank", v) || !expect("ssm.time_step_rank", v, 32)) return false;
    s.ssm_rank = (int) v;
    if (!num("ssm.inner_size", v) || !expect("ssm.inner_size", v, 4096)) return false;
    s.ssm_inner = (int) v;
    if (!num("full_attention_interval", v) || !expect("full_attention_interval", v, 4)) return false;
    s.attn_interval = (int) v;

    // The split is the file's own boolean array; full_attention_interval is only a summary of it.
    std::vector<int64_t> rec;
    if (!ints("attention.recurrent_layers", rec)) return false;
    if (!expect("attention.recurrent_layers (count)", (long long) rec.size(), s.block_count)) return false;
    s.recurrent.assign(rec.begin(), rec.end());
    int n_rec = 0;
    for (int i = 0; i < s.block_count; ++i) {
        const bool bit = rec[(size_t) i] != 0;
        const bool want = i != 3 && i != 7 && i != 11 && i != 15 && i != 19 && i != 23 && i != 27 &&
                          i != 31 && i != 35 && i != 39 && i != 40;
        if (bit != want) {
            return fail("attention.recurrent_layers[" + std::to_string(i) + "] is " + (bit ? "true" : "false") +
                        ", this port expects block " + std::to_string(i) +
                        (want ? " to be a gated delta net block" : " to be a full-attention block"));
        }
        if (bit) ++n_rec;
    }
    if (!expect("attention.recurrent_layers (true count)", n_rec, 30)) return false;
    s.n_recurrent = n_rec;
    s.n_attn = s.block_count - n_rec;

    std::vector<int64_t> cr;
    if (!ints("attention.compress_ratios", cr)) return false;
    if (!expect("attention.compress_ratios (count)", (long long) cr.size(), s.block_count)) return false;
    s.compress.assign(cr.begin(), cr.end());
    for (int i = 0; i < s.block_count; ++i) {
        const int64_t c = cr[(size_t) i];
        if (c != 0 && c != 4)
            return fail("attention.compress_ratios[" + std::to_string(i) + "] is " + std::to_string(c) +
                        ", this port expects 0 or 4");
        const int64_t want = s.recurrent_at(i) ? 0 : 4;
        if (c != want)
            return fail("attention.compress_ratios[" + std::to_string(i) + "] is " + std::to_string(c) +
                        ", this port expects " + std::to_string(want));
    }

    if (!num("hyper_connection.count", v) || !expect("hyper_connection.count", v, 4)) return false;
    s.hc = (int) v;
    if (!num("hyper_connection.low_rank", v) || !expect("hyper_connection.low_rank", v, 256)) return false;
    s.hc_lr = (int) v;
    if (!num("attention.indexer.head_count", v) || !expect("attention.indexer.head_count", v, 4)) return false;
    s.idx_heads = (int) v;
    if (!num("attention.indexer.key_length", v) || !expect("attention.indexer.key_length", v, 128)) return false;
    s.idx_key = (int) v;
    if (!num("attention.indexer.top_k", v) || !expect("attention.indexer.top_k", v, 2048)) return false;
    s.idx_top_k = (int) v;

    {
        std::vector<int64_t> layers;
        if (!ints("ple.layers", layers)) return false;
        if (layers.size() != 1 || layers[0] != 1)
            return fail("ple.layers is [" + [&] {
                std::string out;
                for (size_t i = 0; i < layers.size(); ++i)
                    out += (i ? ", " : "") + std::to_string(layers[i]);
                return out;
            }() + "], this port expects exactly [1]");
        s.ple_layers.assign(layers.begin(), layers.end());
    }
    if (!num("ple.ngram_size", v) || !expect("ple.ngram_size", v, 3)) return false;
    s.ple_ngram = (int) v;
    if (!num("ple.heads_per_ngram", v) || !expect("ple.heads_per_ngram", v, 8)) return false;
    s.ple_heads_per_ngram = (int) v;
    if (!num("ple.conv_kernel", v) || !expect("ple.conv_kernel", v, 4)) return false;
    s.ple_conv = (int) v;
    if (!num("ple.eos_token_id", v) || !expect("ple.eos_token_id", v, 248044)) return false;
    s.ple_eos = (int) v;
    if (!num("ple.image_token_id", v) || !expect("ple.image_token_id", v, 248056)) return false;
    s.ple_image = (int) v;
    if (!num("embedding_length_per_layer_input", v) ||
        !expect("embedding_length_per_layer_input", v, 128)) return false;
    s.ple_head_dim = (int) v;

    if (!ints("ple.layer_multipliers", s.ple_layer_multipliers)) return false;
    if (!expect("ple.layer_multipliers (count)", (long long) s.ple_layer_multipliers.size(), 3)) return false;
    if (!ints("ple.head_offsets", s.ple_head_offsets)) return false;
    if (!expect("ple.head_offsets (count)", (long long) s.ple_head_offsets.size(), 16)) return false;
    if (!ints("ple.head_vocab_sizes", s.ple_head_vocab_sizes)) return false;
    if (!expect("ple.head_vocab_sizes (count)", (long long) s.ple_head_vocab_sizes.size(), 16)) return false;
    int64_t previous_end = 0;
    for (int h = 0; h < 16; ++h) {
        const int64_t at = s.ple_head_offsets[(size_t) h];
        const int64_t rows = s.ple_head_vocab_sizes[(size_t) h];
        if (rows <= 0) return fail("ple.head_vocab_sizes[" + std::to_string(h) + "] is " + std::to_string(rows) +
                                   ", this port expects a positive row count");
        if (at < previous_end) return fail("ple.head_offsets[" + std::to_string(h) + "] is " +
                                           std::to_string(at) + ", before the head before it ends at " +
                                           std::to_string(previous_end));
        if (at + rows > Qwen4Shape::kPleTableRows)
            return fail("ple head " + std::to_string(h) + " ends at " + std::to_string(at + rows) +
                        ", past the table's " + std::to_string(Qwen4Shape::kPleTableRows) + " rows");
        previous_end = at + rows;
    }

    // 40 trunk blocks either way: a 40-block file carries no nextn block, a 41-block file carries one.  Name both
    // shapes so a file with a mismatched pair says which counts it could have had.
    if (s.block_count - s.n_nextn != 40)
        return fail("block_count - nextn_predict_layers is " + std::to_string(s.block_count - s.n_nextn) +
                    ", this port expects 40 trunk blocks: block_count 40 with no nextn block, or 41 with 1 "
                    "(the file has block_count " + std::to_string(s.block_count) + " and nextn_predict_layers " +
                    std::to_string(s.n_nextn) + ")");
    s.n_layer = s.block_count - s.n_nextn;
    return true;
}

// ------------------------------------------------------------------------------------------------- host rules
// Rules qwen4.cpp and its host tests share.  Header-only so a test can exercise the arithmetic the unit runs
// without a card, a model or an Engine instance.
namespace qwen4 {

/// A call's row r sits at call_pos + r.  Engine::shift_rows() moves pos_ itself, so the unit must never add the
/// shift again: the whole path and each half of a window use the same rule.
inline int64_t row_position(int64_t call_pos, int64_t row) { return call_pos + row; }

/// One indexer cache's per-token save cost: the raw key row, and a whole pooled row reserved at every token.
/// The pooled row is written only in the token that completes its block; the rest of the reservation keeps the
/// row stride constant, because a session's pieces are cut at arbitrary row boundaries.  kQsaRatio is 4, so a
/// token carries a quarter of a pooled row on average and the other three quarters are padding.
struct IndexerRows {
    int64_t raw_row = 0;      ///< idx_key * elem_bytes
    int64_t pooled_row = 0;   ///< the same width, a block's mean key
    int64_t row_bytes() const { return raw_row + pooled_row; }
};
inline IndexerRows indexer_rows(int idx_key, int elem_bytes) {
    IndexerRows g;
    g.raw_row = (int64_t) idx_key * (int64_t) (elem_bytes > 0 ? elem_bytes : 0);
    g.pooled_row = g.raw_row;
    return g;
}

/// The same rows when a key's whole width is already known (a packed q4_0/q8_0 key is not idx_key * elem_bytes).
inline IndexerRows indexer_rows_bytes(int key_bytes) {
    IndexerRows g;
    g.raw_row = key_bytes > 0 ? key_bytes : 0;
    g.pooled_row = g.raw_row;
    return g;
}

/// What a saved state's rows carry for the indexer beside the KV rows: one IndexerRows a token a layer.
inline int64_t indexer_state_row_bytes(int64_t kv_row, int layers, const IndexerRows& g) {
    return kv_row + (int64_t) (layers > 0 ? layers : 0) * g.row_bytes();
}

/// HYPER_QWEN4_KV_SNAPSHOT_PACK: only the exact word "1" arms it.  Unset, empty, "0" and every other word
/// keep today's snapshot byte for byte (model/attend_store.cpp reads it once).  The resident KV format is
/// unchanged either way - this arm moves only what a saved row carries.
inline bool kv_snapshot_pack_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

/// One token's share of its block's pooled row in a packed snapshot: pooled_row / ratio bytes, or -1 when
/// the pooled row does not divide by the block's compress ratio (then no constant packed stride exists and
/// the pack is refused by name in attend_store.cpp).  At the defaults (pooled 72, ratio 4) the share is 18:
/// a token carries exactly its resident-effective pooled density instead of a whole pooled row, so the
/// packed saved row is 7,326 B/tok at the shipped shape against 7,920 unpacked (594 B/tok of pooled
/// padding dropped, 54 a layer).  The four shares of one block, in token order, are the pooled row itself.
inline int64_t indexer_packed_share(int64_t pooled_row, int ratio) {
    if (ratio <= 0 || pooled_row <= 0 || pooled_row % ratio != 0) return -1;
    return pooled_row / ratio;
}

/// One token's packed indexer cost for one saved layer: the raw row whole, plus one pooled share.
/// -1 when the share does not exist (see indexer_packed_share).
inline int64_t indexer_packed_row_bytes(const IndexerRows& g, int ratio) {
    const int64_t share = indexer_packed_share(g.pooled_row, ratio);
    return share < 0 ? -1 : g.raw_row + share;
}

/// Whether pooled block `block` holds a completed pooled key in the resident cache at position `pos`:
/// its last token (ratio * (block + 1) - 1) has been read.  A packed save writes that block's shares; for
/// a block not yet complete in the resident cache it writes zeros, exactly as today's save zeroes the
/// pooled reservation outside the blocks it fills - an incomplete block's resident pooled slot is not
/// part of a snapshot in either layout, and the pool kernel overwrites it whole when the block completes.
inline bool packed_pool_block_valid(int64_t block, int64_t ratio, int64_t pos) {
    return ratio > 0 && block >= 0 && (block + 1) * ratio <= pos;
}

/// Whether a saved state carries this block's indexer cache.  Every trunk layer with a used pool is saved;
/// block 40's pool is written and read only when the drafter's own QSA runs (mtp_qsa_enabled()), so a run
/// with it off must not reserve or copy an empty pool.  One rule for the row stride, the save and the load.
inline bool indexer_layer_saved(int il, int n_layer, bool pool, bool raw, bool mtp_qsa) {
    if (il < 0 || !pool || !raw) return false;
    if (il < n_layer) return true;
    return il == n_layer && mtp_qsa;
}

/// The complete blocks whose last token (ratio * b + ratio - 1) is inside [first, first + rows).
struct BlockSpan {
    int64_t b0 = 0;
    int64_t count = 0;
    bool empty() const { return count <= 0; }
};
inline BlockSpan complete_blocks(int64_t first, int64_t rows, int ratio) {
    BlockSpan s;
    if (first < 0 || rows <= 0 || ratio <= 0 || first + rows - 1 < ratio - 1) return s;
    const int64_t last = first + rows - 1;
    const int64_t last_b = (last - (ratio - 1)) / ratio;
    const int64_t first_b = first < ratio - 1 ? 0 : first / ratio;
    if (first_b > last_b) return s;
    s.b0 = first_b;
    s.count = last_b - first_b + 1;
    return s;
}

/// The mask's dense selection: no selected blocks, and the tail is token 0 with last -1, so the mask kernel
/// attends the whole causal prefix.  Written on every early return where the mask path is already chosen.
inline void dense_selection(int rows, int32_t* sel, int stride, int32_t* tail) {
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < stride; ++i) sel[(size_t) r * (size_t) stride + (size_t) i] = -1;
        tail[(size_t) r * 2] = 0;
        tail[(size_t) r * 2 + 1] = -1;
    }
}

/// Why --qsa-top cannot be honoured, or an empty string.  The selection buffer is max_blocks wide and the
/// selector keeps complete blocks, so a top that is above it or off the compress ratio cannot be written.
inline std::string top_blocks_problem(int top, int max_blocks, int ratio) {
    if (top >= 1 && top <= max_blocks && (ratio <= 1 || top % ratio == 0)) return std::string();
    return "qwen4exp: --qsa-top " + std::to_string(top) + " cannot be honoured: the indexer keeps 1 to " +
           std::to_string(max_blocks) + " complete blocks and a multiple of the compress ratio " +
           std::to_string(ratio) + "; use 0 for the published default or a value in that range";
}

/// Whether --batch-mtp must be refused on this unit, or an empty string.  Block 40's attention now takes n rows
/// (Qwen4::block_attend), so the flag is no longer refused.  The engine's draft_rows_of() still feeds the
/// single-stream nextn input, and the trunk has no per-row recurrent snapshot, so a batched guess is not wired
/// end to end yet; the unit says so at load and the flag adds no guess until that hook lands.
inline std::string batch_mtp_problem(bool batch_mtp) {
    (void) batch_mtp;
    return std::string();
}

/// Whether the final mixer still needs its two global matrices uploaded.  The guard is the handles, not the
/// layer number, so a split load whose first visited block is above 0 still gets them.
inline bool final_mixer_needed(bool up_present, bool down_present) { return !up_present || !down_present; }

/// The MoE route: ggml's softmax over every expert's score, the n_used likeliest, renormalised.  This is the
/// one-pass form the card kernel uses; the repeated search is the fallback for a shape or a score it cannot
/// order (no such Qwen4 file, and not a finite probability).
inline void route_experts(const float* logits, int n_expert, int n_used, int* ids, float* w, float* probs) {
    constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
    constexpr int kMost = 16;                          // the most experts any of the four families routes to
    float mx = logits[0];
    for (int e = 1; e < n_expert; ++e) mx = logits[e] > mx ? logits[e] : mx;
    const auto general = [&] {
        double all = 0.0;
        for (int e = 0; e < n_expert; ++e) all += probs[e] = std::exp(logits[e] - mx);
        const float inv = (float) (1.0 / all);
        float sum = 0.f;
        for (int k = 0; k < n_used; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert; ++e)
                if (probs[e] > probs[best]) best = e;
            ids[k] = best;
            w[k] = probs[best] * inv;
            sum += w[k];
            probs[best] = -1.f;
        }
        const float denom = sum > kMinWeightSum ? sum : kMinWeightSum;
        for (int k = 0; k < n_used; ++k) w[k] /= denom;
    };
    if (n_used <= 0 || n_used > kMost) {
        general();
        return;
    }
    float best_p[kMost];
    int best_i[kMost];
    int m = 0;
    double all = 0.0;
    for (int e = 0; e < n_expert; ++e) {
        const float p = std::exp(logits[e] - mx);
        if (!std::isfinite(p)) {   // the old search decides exactly as it did
            general();
            return;
        }
        all += p;
        // equal probabilities keep the lower expert first, as the repeated search did
        if (m == n_used && p <= best_p[n_used - 1]) continue;
        int at = m < n_used ? m++ : n_used - 1;
        for (; at > 0 && best_p[at - 1] < p; --at) {
            best_p[at] = best_p[at - 1];
            best_i[at] = best_i[at - 1];
        }
        best_p[at] = p;
        best_i[at] = e;
    }
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used; ++k) {
        ids[k] = best_i[k];
        w[k] = best_p[k] * inv;
        sum += w[k];
    }
    const float denom = sum > kMinWeightSum ? sum : kMinWeightSum;
    for (int k = 0; k < n_used; ++k) w[k] /= denom;
}

// ------------------------------------------------------------------------------------------ resident estimate
// What a loaded file costs before the engine decides whether it fits.  Header-only and GPU-free so the loader
// and the geometry test share one arithmetic.  The loader can print estimate_line() once at load and refuse with
// check_resident_fit().message when the file cannot fit; a file that fits is never refused, whatever its size.

/// The GGML type id of a full-precision weight (BF16, 30).  F32 (0) and F16 (1) also take the host
/// gemv/gemm path, but only BF16 is a type a published Qwen4 set ships as, so the estimate names it.
constexpr uint32_t kGgmlTypeBf16 = 30;

/// One tensor's name, its payload byte count and its GGUF type id: the three facts the estimate reads.
/// `type` is defaulted so a caller that only lists names and bytes (a test fixture) still compiles; the
/// loader always passes the real id, because the BF16 terms and the named refusal both read it.
struct TensorBytes {
    std::string name;
    uint64_t bytes = 0;
    uint32_t type = 0;
};

/// Whether a tensor is read through the model's read-only file mapping instead of being uploaded to the card:
/// exactly the token embedding table.  runtime/engine/load.cpp keeps it in the file ("the token table stays in
/// the file, a row a token, and embed() reads a row in whatever type it has") and holds only the mapping pointer
/// (`tok_embd_ = gg_->data(*te)`, load.cpp:706-716); runtime.hpp's data() resolves to
/// `file->tensor_data(t)`, the mmapped bytes (gguf_reader.hpp:455).  The PLE table is not this: it is opened by
/// PleTable on its own streamed path.  A mapped tensor costs file bytes, not card bytes.
inline bool mapped_tensor(const std::string& name) { return name == "token_embd.weight"; }

/// Whether a tensor is held on the card for the whole run.  Three classes are not.  A routed expert stack lives
/// in the bounded expert cache (only some slots are resident); per_layer_token_embd.weight is streamed from disk
/// by its own reader; and token_embd.weight is read out of the file's mapping (mapped_tensor()).  Everything else
/// (the head, dense block weights, the shared expert, the MTP block) is resident.  The test uses this to prove an
/// expert, the PLE table or the token table never inflates the resident number.
inline bool resident_tensor(const std::string& name) {
    if (mapped_tensor(name)) return false;
    if (name == "per_layer_token_embd.weight") return false;
    if (name.find("ffn_gate_exps") != std::string::npos) return false;
    if (name.find("ffn_up_exps") != std::string::npos) return false;
    if (name.find("ffn_down_exps") != std::string::npos) return false;
    // Some files pack gate and up into one tensor (load.cpp prefers this form), and its name carries neither
    // "ffn_gate_exps" nor "ffn_up_exps": without this line the whole expert payload counted as resident.
    if (name.find("ffn_gate_up_exps") != std::string::npos) return false;
    return true;
}

/// q4_0 packs 32 values into 18 bytes (one f16 scale and 16 bytes of nibbles).
inline uint64_t q4_0_row_bytes(int64_t values) {
    return values > 0 ? (uint64_t) ((values + 31) / 32) * 18 : 0;
}

/// One sequence's KV at the run context, q4_0.  The engine's own allocator (model/qwen4.cpp) sizes a cache with
/// n_kv*head_dim/2 quant bytes and n_kv*(head_dim/32) f16 scales, for K and for V: 576 bytes a token a block at
/// the reference shape.  The indexer cache adds one raw key a token and a pooled key every compress ratio, which
/// is 72 + 18 bytes a token a block.  q4_0 is the default and the target.
inline uint64_t kv_bytes_per_token(const Qwen4Shape& s, int n_attn) {
    if (n_attn <= 0) return 0;
    const uint64_t per_layer = 2ull * q4_0_row_bytes((int64_t) s.n_kv * (int64_t) s.head_dim);
    const uint64_t indexer = q4_0_row_bytes(s.idx_key) + q4_0_row_bytes(s.idx_key) / 4;
    return (per_layer + indexer) * (uint64_t) n_attn;
}

/// The card-side state one sequence keeps beside the weights: each gated delta net block's state (one float a
/// ssm_rank x state x state cell) and its convolution history, plus one attention score row a block.  It is
/// arithmetic from the shape, not a measurement; a larger window scratch is the loader's reserve, not this.
inline uint64_t scratch_bytes(const Qwen4Shape& s) {
    // Conv history is 3 rows of the full qkv width (2 * ssm_inner), matching the kernel's recurrent layout
    // (3 * 8192 at the reference shape), not 3 * ssm_inner. C0 fix 2026-12-10.
    const uint64_t per_gdn = ((uint64_t) s.ssm_rank * (uint64_t) s.ssm_state * (uint64_t) s.ssm_state +
                              6ull * (uint64_t) s.ssm_inner) * sizeof(float);
    const uint64_t attn_row = (uint64_t) s.n_head * (uint64_t) s.head_dim * sizeof(float);
    const uint64_t rec = (uint64_t) (s.n_recurrent > 0 ? s.n_recurrent : 0);
    const uint64_t attn = (uint64_t) (s.n_attn > 0 ? s.n_attn : 0);
    return per_gdn * rec + attn_row * attn;
}

/// The estimate for one loaded file at one run context.
struct ResidentEstimate {
    uint64_t file_bytes = 0;      ///< every shard on disk, header and padding included
    uint64_t total_bytes = 0;     ///< every tensor's payload, padding excluded
    uint64_t resident_bytes = 0;  ///< the weights that must be on the card for the run
    uint64_t mapped_bytes = 0;    ///< read through the file's mapping (the token table), never uploaded
    uint64_t kv_bytes = 0;        ///< one sequence's KV at the run context, q4_0
    uint64_t scratch_bytes = 0;   ///< one sequence's card-side state
    /// Resident weights that are BF16 (GGUF type 30), of which full-precision Qwen4 sets are made.  They are
    /// inside resident_bytes; this term names them because BF16 is read by the host gemv/gemm path, not by the
    /// packed MMQ kernels, so a reader can see how much of the card holds a type those kernels do not take.
    uint64_t bf16_bytes = 0;
    /// The BF16 expert stacks (gate/up/down), which are not card-resident: the grouped expert MMQ row has no BF16
    /// case, so they are read host-side (experts/cpu_experts.cpp, the documented full-precision fallback).  A BF16
    /// set's 100-plus GiB lives in this term, on the host, not in resident_bytes.
    uint64_t bf16_expert_bytes = 0;
    /// Non-empty: a tensor the estimate cannot size.  The loader refuses by this line instead of counting a
    /// zero-byte row (tensor_payload_bytes() returns 0 for an unknown type, an un-whole row or an overflow, and a
    /// sum that silently skips it would under-report the file).  This is the named refusal, not a crash or a zero.
    std::string refusal;
    /// The free VRAM the engine needs before it can serve one sequence.  mapped_bytes is a file cost and is
    /// deliberately not in it.
    uint64_t required_bytes() const { return resident_bytes + kv_bytes + scratch_bytes; }
};

/// Estimate from a list of tensors and the shape already read from the same file.  `context` is the run context
/// the caller will serve, not the file's declared maximum.  `file_bytes` is the sum of the shards' sizes.
/// A tensor is counted once: mapped (the token table) into mapped_bytes, resident into resident_bytes, and the
/// expert stacks and the PLE table into neither.  total_bytes is every tensor's payload.
inline ResidentEstimate estimate_resident(const std::vector<TensorBytes>& tensors, const Qwen4Shape& s,
                                          int64_t context, uint64_t file_bytes) {
    ResidentEstimate e;
    e.file_bytes = file_bytes;
    for (const TensorBytes& t : tensors) {
        if (t.bytes == 0) {
            // A zero payload is not a small tensor: the reader could not size it.  Name it once and let the
            // loader refuse; a silent zero would report a file smaller than it is and load past the gap.
            if (e.refusal.empty())
                e.refusal = "hyper: qwen4: tensor " + t.name + " has no readable row geometry (GGUF type " +
                            std::to_string(t.type) + "); the resident estimate refuses it rather than counting it "
                            "as zero bytes";
            continue;
        }
        e.total_bytes += t.bytes;
        if (mapped_tensor(t.name)) {
            e.mapped_bytes += t.bytes;
        } else if (resident_tensor(t.name)) {
            e.resident_bytes += t.bytes;
            if (t.type == kGgmlTypeBf16) e.bf16_bytes += t.bytes;
        } else if (t.type == kGgmlTypeBf16 && t.name != "per_layer_token_embd.weight") {
            // The remaining non-resident class is the routed expert stacks; in BF16 they have no grouped MMQ row
            // and run host-side, so this is the term the estimate reports for a full-precision set.
            e.bf16_expert_bytes += t.bytes;
        }
    }
    const uint64_t ctx = context > 0 ? (uint64_t) context : 0;
    e.kv_bytes = kv_bytes_per_token(s, s.n_attn) * ctx;
    e.scratch_bytes = scratch_bytes(s);
    return e;
}

/// Estimate straight from an opened model (the reader's GgufModel: shards, tensors, file sizes).  A single-shard
/// file opened as a whole model is the one-shard case of the same loop.
template <class Model>
inline ResidentEstimate estimate_resident(const Model& model, const Qwen4Shape& s, int64_t context) {
    std::vector<TensorBytes> tensors;
    uint64_t file_bytes = 0;
    for (size_t i = 0; i < model.size(); ++i) {
        const auto& shard = model.shard(i);
        file_bytes += shard.file_size();
        for (const auto& t : shard.tensors()) tensors.push_back({t.name, hyper::tensor_payload_bytes(t), t.type});
    }
    return estimate_resident(tensors, s, context, file_bytes);
}

/// Bytes to whole MiB, floored for a size and rounded up for a shortfall (a shortfall of 1 byte is still 1 MiB
/// on the refusal line, never 0).
inline uint64_t estimate_mib(uint64_t bytes) { return bytes / (1024ull * 1024ull); }
inline uint64_t estimate_mib_ceil(uint64_t bytes) { return (bytes + 1024ull * 1024ull - 1) / (1024ull * 1024ull); }

/// The one line printed at load, in the shape the workspace expects.  The mapped term is a file cost: it sits
/// beside the total, not inside it, so a reader can see how much of the file never reaches the card.  A BF16
/// set gets one more clause, because its weight mass is on the host path and its expert stacks are not resident;
/// a quant file prints exactly the line it printed before (the clause is omitted when both BF16 terms are zero).
inline std::string estimate_line(const ResidentEstimate& e) {
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "hyper: qwen4exp: resident estimate: %llu MiB weights + %llu MiB KV + %llu MiB scratch = "
                  "%llu MiB (%llu MiB mapped from file); file %llu MiB",
                  (unsigned long long) estimate_mib(e.resident_bytes),
                  (unsigned long long) estimate_mib(e.kv_bytes),
                  (unsigned long long) estimate_mib(e.scratch_bytes),
                  (unsigned long long) estimate_mib(e.required_bytes()),
                  (unsigned long long) estimate_mib(e.mapped_bytes),
                  (unsigned long long) estimate_mib(e.file_bytes));
    std::string out(buf);
    if (e.bf16_bytes != 0 || e.bf16_expert_bytes != 0) {
        char tail[220];
        std::snprintf(tail, sizeof tail,
                      "; BF16 %llu MiB resident on the host gemv path, %llu MiB of BF16 expert stacks read host-side "
                      "(not card-resident)",
                      (unsigned long long) estimate_mib(e.bf16_bytes),
                      (unsigned long long) estimate_mib(e.bf16_expert_bytes));
        out += tail;
    }
    return out;
}

/// The verdict on one estimate.  `refuse` false means the file loads.  `vram_free_bytes` is what the card reports
/// free at load and `margin_bytes` is the reserve the run keeps, so a 24 GB card loads every file that fits in
/// 24 GB minus its own margin.  A full-precision file is never refused by name; the check scales with the card.
struct ResidentFit {
    bool refuse = false;
    uint64_t shortfall_bytes = 0;
    std::string message;
};

inline ResidentFit check_resident_fit(const ResidentEstimate& e, uint64_t vram_free_bytes, uint64_t margin_bytes) {
    ResidentFit f;
    const uint64_t room = vram_free_bytes > margin_bytes ? vram_free_bytes - margin_bytes : 0;
    const uint64_t need = e.required_bytes();
    if (need <= room) return f;
    f.refuse = true;
    f.shortfall_bytes = need - room;
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "hyper: qwen4exp: this file needs %llu MiB of VRAM for one sequence (%llu weights + %llu KV + "
                  "%llu scratch), the card has %llu MiB free and the run keeps a %llu MiB margin, so it is %llu MiB "
                  "short; there is no smaller path that keeps the model - run a card that fits or a smaller quant, "
                  "or use --allow-oversize (text only, no flag exists yet) to load it anyway. --vram-reserve-mib 0 is "
                  "not the escape: the weights themselves do not fit",
                  (unsigned long long) estimate_mib_ceil(need),
                  (unsigned long long) estimate_mib(e.resident_bytes),
                  (unsigned long long) estimate_mib(e.kv_bytes),
                  (unsigned long long) estimate_mib(e.scratch_bytes),
                  (unsigned long long) estimate_mib(vram_free_bytes),
                  (unsigned long long) estimate_mib(margin_bytes),
                  (unsigned long long) estimate_mib_ceil(f.shortfall_bytes));
    f.message = buf;
    return f;
}

}  // namespace qwen4

}  // namespace hyper
