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
    std::printf(g_fail ? "qwen4_geometry_test: %d FAILED\n" : "qwen4_geometry_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
