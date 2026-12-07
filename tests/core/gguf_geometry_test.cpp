// tests/core/gguf_geometry_test.cpp - the architecture guard on synthetic GGUFs: no model, no GPU.
//
// The guard reads the metadata shard: Qwen3.6-35B-A3B (qwen35moe) must carry every key its geometry is read
// from (core::geometry_from_gguf), and any other architecture is refused by name before its keys are looked for.
//
// `gguf_geometry_test --real SHARD`: the guard's verdict on a real model's metadata shard.
#include "gguf_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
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
               ("hyper-gguf-geometry-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

/// Qwen3.6-35B-A3B's metadata, as its GGUF carries it.
std::vector<fixture::Kv> qwen36_keys(size_t vocab = 1000) {
    using namespace fixture;
    const std::string p = "qwen35moe.";
    std::vector<std::string> tokens(vocab);
    for (size_t i = 0; i < vocab; ++i) tokens[i] = "t" + std::to_string(i);
    return {str("general.architecture", "qwen35moe"),
            u32(p + "block_count", 41),
            u32(p + "embedding_length", 2048),
            u32(p + "attention.head_count", 16),
            u32(p + "attention.head_count_kv", 2),
            u32(p + "attention.key_length", 256),
            u32(p + "attention.value_length", 256),
            u32(p + "expert_count", 256),
            u32(p + "expert_used_count", 8),
            u32(p + "expert_feed_forward_length", 512),
            u32(p + "expert_shared_feed_forward_length", 512),
            u32(p + "ssm.conv_kernel", 4),
            u32(p + "ssm.state_size", 128),
            u32(p + "ssm.group_count", 16),
            u32(p + "ssm.time_step_rank", 32),
            u32(p + "ssm.inner_size", 4096),
            u32(p + "full_attention_interval", 4),
            u32(p + "nextn_predict_layers", 1),
            str_array("tokenizer.ggml.tokens", tokens)};
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

std::string guard_of(const fs::path& dir, const std::vector<fixture::Kv>& kv) {
    static int n = 0;
    const fs::path p = dir / ("m" + std::to_string(n++) + ".gguf");
    fixture::write(p, kv, {});
    return hyper::check_architecture(hyper::GgufFile(p.string()));
}

int real_model(const std::string& shard) {
    try {
        const hyper::GgufFile f(shard);
        const std::string err = hyper::check_architecture(f);
        std::printf("  architecture guard: %s\n", err.empty() ? "ok" : err.c_str());
        return err.empty() ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real") return real_model(argv[2]);
    std::printf("gguf_geometry_test\n");
    TempDir d;
    {
        const std::string err = guard_of(d.path, qwen36_keys());
        check(err.empty(), "a complete qwen35moe file passes the guard" + (err.empty() ? "" : ": " + err));
        check(hyper::check_engine_architecture(hyper::GgufFile((d.path / "m0.gguf").string()))
                  .find("does not run it yet") != std::string::npos,
              "the engine guard names the recognised family it does not run");
    }
    {
        for (const char* key : {"block_count", "embedding_length", "expert_count", "expert_used_count",
                                "attention.head_count", "attention.head_count_kv", "ssm.time_step_rank",
                                "nextn_predict_layers"}) {
            std::vector<fixture::Kv> kv = qwen36_keys();
            for (auto it = kv.begin(); it != kv.end(); ++it)
                if (it->key == std::string("qwen35moe.") + key) { kv.erase(it); break; }
            const std::string err = guard_of(d.path, kv);
            check(has(err, "missing") && has(err, key), std::string("a file without ") + key + " is refused, naming it");
        }
    }
    {
        const std::string err = guard_of(d.path, {fixture::str("general.architecture", "llama")});
        check(has(err, "'llama'"), "another architecture is refused by name");
        const std::string none = guard_of(d.path, {});
        check(none == "missing general.architecture", "a file without general.architecture says so");
        std::vector<fixture::Kv> bad = qwen36_keys();
        for (auto it = bad.begin(); it != bad.end(); ++it)
            if (it->key == "qwen35moe.nextn_predict_layers") { it->u = 41; break; }
        const std::string mtp = guard_of(d.path, bad);
        check(has(mtp, "nextn_predict_layers is not smaller"), "MTP layers at the block count are refused");
    }
    {
        // Big-endian writers store the magic and the version first-byte-most-significant.  Both are
        // real files in the wild; the refusal must name the endianness, not "bad magic" or a comic v.
        auto raw = [&](const char* name, const std::vector<uint8_t>& bytes) {
            const fs::path p = d.path / name;
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            f.write((const char*) bytes.data(), (std::streamsize) bytes.size());
            f.close();   // the reader opens the file with FILE_SHARE_READ only
            std::string why;
            try { hyper::GgufFile g(p.string()); }
            catch (const std::exception& e) { why = e.what(); }
            return why;
        };
        const std::string be_magic = raw("be-magic.gguf", {0x46, 0x55, 0x47, 0x47, 0, 0, 0, 3});
        check(has(be_magic, "big-endian") && has(be_magic, "little-endian"),
              "a big-endian magic is refused as big-endian, not as a bad magic");
        const std::string be_version = raw("be-version.gguf", {0x47, 0x47, 0x55, 0x46, 0, 0, 0, 3});
        check(has(be_version, "big-endian") && has(be_version, "little-endian"),
              "a little-endian magic with a big-endian version is refused as big-endian");
        const std::string bad_version = raw("v2.gguf", {0x47, 0x47, 0x55, 0x46, 2, 0, 0, 0});
        check(has(bad_version, "v2") && !has(bad_version, "big-endian"),
              "a real v2 file still reports its version, not an endian guess");
    }
    std::printf(g_fail ? "gguf_geometry_test: %d FAILED\n" : "gguf_geometry_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
