// tests/core/qwen4_geometry_test.cpp - Qwen4-35B-A3B's shape from a synthetic qwen4exp header: no model, no GPU.
//
// The metadata is the exact set RAW/plan/qwen4-2026-12-04/FACTS.md records from the owner's file.  The test
// asserts the geometry read_qwen4_shape() returns and that a wrong or missing key is refused by name.
#include "gguf_fixture.hpp"

#include "model/qwen4_layout.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("hyper-qwen4-geometry-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

/// Qwen4-35B-A3B's metadata, exactly as FACTS.md records it.
std::vector<fixture::Kv> qwen4_keys() {
    using namespace fixture;
    const std::string p = "qwen4exp.";
    std::vector<uint64_t> recurrent(41, 1);
    std::vector<uint64_t> compress(41, 0);
    for (int i : {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40}) {
        recurrent[(size_t) i] = 0;
        compress[(size_t) i] = 4;
    }
    return {
        str("general.architecture", "qwen4exp"),
        u32(p + "block_count", 41),
        u32(p + "context_length", 1048576),
        u32(p + "embedding_length", 2048),
        u32(p + "attention.head_count", 16),
        u32(p + "attention.head_count_kv", 2),
        u32(p + "attention.key_length", 256),
        u32(p + "attention.value_length", 256),
        u32(p + "rope.dimension_count", 64),
        u32s(p + "rope.dimension_sections", {11, 11, 10, 0}),
        f32(p + "rope.freq_base", 10000000.0f),
        f32(p + "attention.layer_norm_rms_epsilon", 1e-06f),
        u32(p + "expert_count", 256),
        u32(p + "expert_used_count", 8),
        u32(p + "expert_feed_forward_length", 512),
        u32(p + "expert_shared_feed_forward_length", 512),
        u32(p + "nextn_predict_layers", 1),
        u32(p + "ssm.conv_kernel", 4),
        u32(p + "ssm.state_size", 128),
        u32(p + "ssm.group_count", 16),
        u32(p + "ssm.time_step_rank", 32),
        u32(p + "ssm.inner_size", 4096),
        u32(p + "full_attention_interval", 4),
        u32s(p + "attention.recurrent_layers", recurrent),
        u32s(p + "attention.compress_ratios", compress),
        u32(p + "hyper_connection.count", 4),
        u32(p + "hyper_connection.low_rank", 256),
        u32(p + "attention.indexer.head_count", 4),
        u32(p + "attention.indexer.key_length", 128),
        u32(p + "attention.indexer.top_k", 2048),
        u32s(p + "ple.layers", {1}),
        u32(p + "ple.ngram_size", 3),
        u32(p + "ple.heads_per_ngram", 8),
        u32(p + "ple.conv_kernel", 4),
        u32(p + "ple.eos_token_id", 248044),
        u32(p + "ple.image_token_id", 248056),
        u32(p + "embedding_length_per_layer_input", 128),
        u32s(p + "ple.layer_multipliers", {1, 2, 3}),
        u32s(p + "ple.head_offsets",
             {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
              80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747}),
        u32s(p + "ple.head_vocab_sizes",
             {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
              10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339}),
    };
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/// Writes `kv` beside the others and reads it back through the same reader the engine uses.
std::string shape_of(const fs::path& dir, const std::vector<fixture::Kv>& kv, hyper::Qwen4Shape& shape) {
    static int n = 0;
    const fs::path p = dir / ("q" + std::to_string(n++) + ".gguf");
    fixture::write(p, kv, {});
    const hyper::GgufFile f(p.string());
    std::string err;
    if (!hyper::read_qwen4_shape([&](const char* key) { return f.get(key); }, shape, err)) return err;
    return {};
}

/// The reference shape, read through the same path, for the estimate tests.
hyper::Qwen4Shape reference_shape(const fs::path& dir) {
    hyper::Qwen4Shape s;
    const std::string err = shape_of(dir, qwen4_keys(), s);
    if (!err.empty()) std::fprintf(stderr, "  estimate shape: %s\n", err.c_str());
    return s;
}

/// Writes `ts` as a whole single-shard model and estimates it through the reader, exactly as the loader will.
hyper::qwen4::ResidentEstimate estimate_of(const fs::path& dir, const std::vector<fixture::Tensor>& ts,
                                          const hyper::Qwen4Shape& s, int64_t context) {
    static int n = 0;
    const fs::path p = dir / ("est" + std::to_string(n++) + ".gguf");
    fixture::write(p, {}, ts);
    const hyper::GgufModel model({p.string()});
    return hyper::qwen4::estimate_resident(model, s, context);
}

/// Token embedding, output head, one routed expert stack and the PLE table: mapped, resident, streamed, streamed.
/// The token table is the one tensor load.cpp reads through the file's mapping (tok_embd_ = gg_->data(*te)).
std::vector<fixture::Tensor> estimate_tensors(int width) {
    fixture::Tensor emb;
    emb.name = "token_embd.weight";
    emb.shape = {(uint64_t) width, 8};
    emb.type = 0;   // F32
    fixture::Tensor out;
    out.name = "output.weight";
    out.shape = {8, (uint64_t) width};
    out.type = 0;
    fixture::Tensor exps;
    exps.name = "blk.0.ffn_gate_exps.weight";
    exps.shape = {32, 2, 2};
    exps.type = 0;
    fixture::Tensor ple;
    ple.name = "per_layer_token_embd.weight";
    ple.shape = {32, 2};
    ple.type = 0;
    return {emb, out, exps, ple};
}

constexpr uint64_t kMib = 1024ull * 1024ull;

}  // namespace

int main() {
    std::printf("qwen4_geometry_test\n");
    TempDir d;
    {
        hyper::Qwen4Shape s;
        const std::string err = shape_of(d.path, qwen4_keys(), s);
        check(err.empty(), "a complete qwen4exp file passes" + (err.empty() ? "" : ": " + err));
        check(s.block_count == 41 && s.n_nextn == 1 && s.n_layer == 40, "41 blocks, 1 nextn, 40 trunk layers");
        check(s.n_recurrent == 30 && s.n_attn == 11, "30 GDN blocks and 11 attention blocks");
        check(s.recurrent_at(3) == false && s.recurrent_at(4) == true && s.recurrent_at(40) == false,
              "block 3 and block 40 are attention, block 4 is a GDN block");
        check(s.compress[(size_t) 3] == 4 && s.compress[(size_t) 4] == 0, "compress_ratios is 4 on attention layers");
        check(s.n_expert == 256 && s.n_used == 8 && s.n_ff == 512 && s.n_ff_shexp == 512,
              "256 experts, top 8, feed forward 512/512");
        check(s.n_head == 16 && s.n_kv == 2 && s.head_dim == 256 && s.value_dim == 256,
              "16 heads, 2 KV heads, 256 values");
        check(s.n_rot == 64 && s.rope_sections[0] == 11 && s.rope_sections[1] == 11 &&
                  s.rope_sections[2] == 10 && s.rope_sections[3] == 0,
              "rope 64 with sections 11/11/10/0");
        check(s.hc == 4 && s.hc_lr == 256, "hyper-connections 4 streams, rank 256");
        check(s.idx_heads == 4 && s.idx_key == 128 && s.idx_top_k == 2048, "indexer 4x128, top 2048");
        check(s.ple_layers == std::vector<int>{1} && s.ple_head_dim == 128, "PLE on layer 1, head dim 128");
        check(s.ple_head_offsets.size() == 16 && s.ple_head_vocab_sizes.size() == 16, "16 PLE heads");
        check(s.n_layer == 40 && s.n_layer + s.n_nextn == s.block_count,
              "block 40 is the MTP block and is not one of the 40 trunk layers");
        check(hyper::qwen4_mtp_problem(s, false, true, true, true).empty(),
              "block 40 is accepted as the drafter: full attention, routed experts, nextn tensors");
        check(has(hyper::qwen4_mtp_problem(s, true, true, true, true), "gated delta net"),
              "a gated delta net block 40 is refused as the drafter");
        check(has(hyper::qwen4_mtp_problem(s, false, false, true, true), "full-attention tensors"),
              "block 40 without its attention tensors is refused as the drafter");
        check(has(hyper::qwen4_mtp_problem(s, false, true, false, true), "routed experts"),
              "block 40 without routed experts is refused as the drafter");
        check(has(hyper::qwen4_mtp_problem(s, false, true, true, false), "nextn"),
              "block 40 without its nextn tensors is refused as the drafter");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.nextn_predict_layers") { it->u = 0; break; }
        const std::string err = shape_of(d.path, kv, s);
        // 41 blocks with no nextn block is not a 40-block trunk file: the pair is inconsistent.
        check(has(err, "40 trunk blocks") && has(err, "block_count 40"),
              "41 blocks with nextn_predict_layers 0 is refused as an inconsistent pair");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.attention.recurrent_layers") { kv.erase(it); break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "attention.recurrent_layers") && has(err, "missing"),
              "a file without attention.recurrent_layers is refused, naming the key");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.block_count") { it->u = 40; break; }
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.nextn_predict_layers") { it->u = 0; break; }
        // A 40-block file carries 40-entry per-block arrays, not 41: block 40 does not exist.
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if ((it->key == "qwen4exp.attention.recurrent_layers" || it->key == "qwen4exp.attention.compress_ratios") &&
                it->arr.size() == 41)
                it->arr.pop_back();
        const std::string err = shape_of(d.path, kv, s);
        if (!err.empty()) std::fprintf(stderr, "  trunk-only refusal: %s\n", err.c_str());
        check(err.empty() && s.block_count == 40 && s.n_layer == 40 && s.n_nextn == 0,
              "block_count 40 with no nextn layers loads as a trunk-only model");
        std::vector<fixture::Kv> bad = kv;
        for (auto it = bad.begin(); it != bad.end(); ++it)
            if (it->key == "qwen4exp.nextn_predict_layers") { it->u = 1; break; }
        const std::string err2 = shape_of(d.path, bad, s);
        check(has(err2, "block_count") && has(err2, "40") && has(err2, "41"),
              "block_count 40 with a nextn block is refused, naming both shapes");
    }
    {
        // A finetune may legally change the expert count, the routed count and the FF widths. This is the order's
        // example (128 experts, top 4, width 256) with the shared width key erased, so the equal-width fallback
        // runs. It must load, not be refused.
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto& e : kv) {
            if (e.key == "qwen4exp.expert_count") e.u = 128;
            else if (e.key == "qwen4exp.expert_used_count") e.u = 4;
            else if (e.key == "qwen4exp.expert_feed_forward_length") e.u = 256;
        }
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.expert_shared_feed_forward_length") { kv.erase(it); break; }
        const std::string err = shape_of(d.path, kv, s);
        check(err.empty() && s.n_expert == 128 && s.n_used == 4 && s.n_ff == 256 && s.n_ff_shexp == 256,
              "a 128-expert, top-4, ff-256 finetune with no shared width loads (fallback 256)" +
                  (err.empty() ? "" : ": " + err));
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.expert_count") { it->u = 0; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "expert_count") && has(err, "0"), "expert_count 0 is refused, naming the key and value");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.expert_count") { it->u = 513; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "expert_count") && has(err, "513"), "expert_count 513 is refused, naming the key and value");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.expert_used_count") { it->u = 33; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "expert_used_count") && has(err, "33"),
              "expert_used_count 33 is refused, naming the key and value");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.expert_feed_forward_length") { it->u = 250; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "expert_feed_forward_length") && has(err, "250"),
              "expert_feed_forward_length 250 (not a multiple of 32) is refused, naming key and value");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.context_length") { it->u = 131072; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(err.empty() && s.context_length == 131072,
              "context_length 131072 (a finetune's own maximum) loads" + (err.empty() ? "" : ": " + err));
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.context_length") { it->u = 8; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "context_length") && has(err, "8"),
              "context_length 8 (below the engine's 16-token floor) is refused, naming key and value");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.attention.recurrent_layers") { it->arr[(size_t) 3] = 1; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "attention.recurrent_layers[3]"),
              "a GDN bit on attention block 3 is refused, naming the entry");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.attention.indexer.top_k") { kv.erase(it); break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "attention.indexer.top_k") && has(err, "missing"),
              "a file without the indexer's top_k is refused, naming the key");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.attention.compress_ratios") { it->arr[(size_t) 4] = 4; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "attention.compress_ratios[4]"),
              "compress_ratios 4 on a GDN block is refused, naming the entry");
    }
    // The shape bakes in model/qwen4.cpp (C5/C6) rely on these three refusals; pin them so a
    // removal lets a sibling-geometry file load and answer wrongly: a 2560-wide file, a
    // single-KV-head file, and a 128-wide key file must each be refused by name.
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.embedding_length") { it->u = 2560; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "embedding_length") && has(err, "2560"),
              "embedding_length 2560 (the sibling width) is refused, naming key and value");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.attention.head_count_kv") { it->u = 1; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "attention.head_count_kv") && has(err, "1"),
              "head_count_kv 1 is refused, naming key and value");
    }
    {
        hyper::Qwen4Shape s;
        std::vector<fixture::Kv> kv = qwen4_keys();
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen4exp.attention.key_length") { it->u = 128; break; }
        const std::string err = shape_of(d.path, kv, s);
        check(has(err, "attention.key_length") && has(err, "128"),
              "key_length 128 is refused, naming key and value");
    }
    // The resident estimate: one line at load, and a named refusal only when the file cannot fit the card.
    {
        // What each class of tensor is, named from the loader's own shapes.  A joined gate|up stack is the form
        // the loader prefers; without its own rule the whole expert payload counted as resident.
        check(!hyper::qwen4::resident_tensor("blk.3.ffn_gate_up_exps.weight"),
              "the joined gate|up expert stack the loader prefers is not resident");
        check(!hyper::qwen4::resident_tensor("blk.3.ffn_gate_exps.weight"),
              "a separate gate expert stack is not resident");
        check(!hyper::qwen4::resident_tensor("token_embd.weight"),
              "the token table is mapped from the file, not uploaded, so it is not resident");
        check(hyper::qwen4::mapped_tensor("token_embd.weight") && !hyper::qwen4::mapped_tensor("output.weight"),
              "the token table is mapped; the head is not");
        check(hyper::qwen4::resident_tensor("output.weight"),
              "the output head is uploaded and is resident");

        const hyper::Qwen4Shape s = reference_shape(d.path);
        const std::vector<fixture::Tensor> ts = estimate_tensors(2048);
        const hyper::qwen4::ResidentEstimate e = estimate_of(d.path, ts, s, 131072);
        check(e.file_bytes > 0 && e.total_bytes > 0, "the estimate reads the file and the tensor bytes");
        // The expert stack and the PLE table are streamed and the token table is mapped; only the head is resident.
        uint64_t streamed = 0;
        uint64_t emb_bytes = 0;
        for (const auto& t : ts) {
            hyper::TensorInfo info;
            info.shape = t.shape;
            info.type = t.type;
            const uint64_t payload = hyper::tensor_payload_bytes(info);
            if (t.name == "token_embd.weight") emb_bytes = payload;
            if (hyper::qwen4::resident_tensor(t.name) || hyper::qwen4::mapped_tensor(t.name)) continue;
            streamed += payload;
        }
        check(e.resident_bytes + e.mapped_bytes + streamed == e.total_bytes,
              "resident + mapped + streamed accounts for every tensor byte");
        check(emb_bytes > 0 && e.mapped_bytes == emb_bytes,
              "the token table's payload is the mapped term");
        check(e.resident_bytes < e.total_bytes, "a routed expert stack and the PLE table are not resident");
        // KV q4_0 at the reference shape is 7,326 B a token: 576 + 90 bytes a token over 11 attention blocks.
        check(e.kv_bytes == 7326ull * 131072ull, "KV is q4_0: 7,326 B a token over 131,072 tokens");
        check(e.scratch_bytes > 0 && e.required_bytes() == e.resident_bytes + e.kv_bytes + e.scratch_bytes,
              "the required VRAM is weights + KV + scratch");
        // C0: conv history is 3 rows of the full 2*ssm_inner width (3*8192 at reference), not 3*ssm_inner.
        check(e.scratch_bytes == hyper::qwen4::scratch_bytes(s) &&
                  hyper::qwen4::scratch_bytes(s) ==
                      ((uint64_t) s.ssm_rank * (uint64_t) s.ssm_state * (uint64_t) s.ssm_state +
                       6ull * (uint64_t) s.ssm_inner) *
                              sizeof(float) * (uint64_t) s.n_recurrent +
                          (uint64_t) s.n_head * (uint64_t) s.head_dim * sizeof(float) * (uint64_t) s.n_attn,
              "scratch counts the GDN conv history at the full qkv width");
        check(e.mapped_bytes > 0 &&
                  e.required_bytes() < e.resident_bytes + e.mapped_bytes + e.kv_bytes + e.scratch_bytes,
              "the required VRAM still excludes the mapped term");
        const std::string line = hyper::qwen4::estimate_line(e);
        check(has(line, "hyper: qwen4exp: resident estimate: ") && has(line, " MiB weights + ") &&
                  has(line, " MiB KV + ") && has(line, " MiB scratch = ") && has(line, " MiB (") &&
                  has(line, " MiB mapped from file); file ") && has(line, " MiB"),
              "the load line has the expected shape and the mapped term: " + line);
        // A 24 GB card loads a file this small: the refusal is not a property of the file alone.
        const hyper::qwen4::ResidentFit big =
            hyper::qwen4::check_resident_fit(e, 24ull * 1024 * kMib, 1024 * kMib);
        check(!big.refuse, "a 24 GB card does not refuse a file that fits");
        // A card with no room refuses by name, naming the shortfall and a flag that would allow it.
        const hyper::qwen4::ResidentFit tiny = hyper::qwen4::check_resident_fit(e, 0, 0);
        check(tiny.refuse && tiny.shortfall_bytes == e.required_bytes(),
              "a card with no room refuses, and the shortfall is the whole requirement");
        check(has(tiny.message, "--allow-oversize") && has(tiny.message, "--vram-reserve-mib 0") &&
                  has(tiny.message, "short") && has(tiny.message, "MiB"),
              "the refusal names --allow-oversize, excludes --vram-reserve-mib 0, and gives MiB: " + tiny.message);
        check(has(tiny.message, std::to_string(hyper::qwen4::estimate_mib_ceil(tiny.shortfall_bytes)).c_str()),
              "the refusal prints the shortfall in MiB");
        // The estimate is monotone in file size: a wider embedding is a larger estimate on every term.
        const hyper::qwen4::ResidentEstimate wider = estimate_of(d.path, estimate_tensors(4096), s, 131072);
        check(wider.file_bytes > e.file_bytes && wider.total_bytes > e.total_bytes &&
                  wider.resident_bytes > e.resident_bytes && wider.required_bytes() > e.required_bytes(),
              "the estimate rises with the file size");
        // T153: a BF16 set.  A BF16 dense weight is resident and read by the host gemv path; a BF16 expert stack is
        // host-side (the grouped expert MMQ row has no BF16 case), so it is named and kept out of the card need.
        std::vector<hyper::qwen4::TensorBytes> bf16;
        bf16.push_back({"output.weight", 8ull * 2048ull * 2ull, 30});
        bf16.push_back({"blk.0.ffn_gate_exps.weight", 111ull * 1024ull * 1024ull, 30});
        bf16.push_back({"per_layer_token_embd.weight", 10ull * 1024ull * 1024ull, 30});
        const hyper::qwen4::ResidentEstimate be =
            hyper::qwen4::estimate_resident(bf16, s, 4096, 200ull * 1024ull * 1024ull);
        check(be.bf16_bytes == 8ull * 2048ull * 2ull, "a BF16 dense weight is counted in the BF16 term");
        check(be.bf16_expert_bytes == 111ull * 1024ull * 1024ull,
              "a BF16 expert stack is counted host-side, not card-resident");
        check(be.required_bytes() == be.resident_bytes + be.kv_bytes + be.scratch_bytes &&
                  be.resident_bytes == be.bf16_bytes,
              "the BF16 expert stack and the PLE table are excluded from the resident VRAM requirement");
        check(be.refusal.empty() && has(hyper::qwen4::estimate_line(be), "BF16") &&
                  has(hyper::qwen4::estimate_line(be), "host-side"),
              "a BF16 set estimates cleanly and the line names the host path: " + hyper::qwen4::estimate_line(be));
        // A type with no readable row geometry is a named refusal, not a silent zero byte.
        std::vector<hyper::qwen4::TensorBytes> bad;
        bad.push_back({"blk.0.ffn_down_exps.weight", 0, 15});
        const hyper::qwen4::ResidentEstimate br =
            hyper::qwen4::estimate_resident(bad, s, 4096, 4096);
        check(!br.refusal.empty() && has(br.refusal, "hyper: qwen4: tensor blk.0.ffn_down_exps.weight") &&
                  has(br.refusal, "zero bytes"),
              "a tensor with no readable row geometry is refused by name, not counted as zero: " + br.refusal);
    }
    std::printf(g_fail ? "qwen4_geometry_test: %d FAILED\n" : "qwen4_geometry_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
