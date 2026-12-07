// tests/engines/qwen4/model/qwen4_metadata_test.cpp - the metadata keys a missing value must not
// silently replace: each case builds a minimal metadata map and asserts either the named refusal or the one
// line that names the assumed value.  Host-only: no card, no file, no engine.
#include "model/qwen4_meta.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>

using hyper::MetaType;
using hyper::MetaValue;
using namespace hyper::qwen4_meta;

namespace {

int checks = 0;

// A minimal metadata map, filled per case.  Keys are the full GGUF keys.
struct Meta {
    std::map<std::string, MetaValue> m;

    Meta& num(const char* key, int64_t v) {
        MetaValue e;
        e.type = MetaType::U32;
        e.u = (uint64_t) v;
        e.count = 1;
        m[key] = e;
        return *this;
    }
    Meta& real(const char* key, double v) {
        MetaValue e;
        e.type = MetaType::F32;
        e.f = v;
        e.count = 1;
        m[key] = e;
        return *this;
    }
    Meta& str(const char* key, const char* v) {
        MetaValue e;
        e.type = MetaType::STRING;
        e.s = v;
        e.count = 1;
        m[key] = e;
        return *this;
    }
    Meta& ints(const char* key, std::initializer_list<int64_t> vs) {
        MetaValue e;
        e.type = MetaType::ARRAY;
        e.elem = MetaType::U32;
        e.count = vs.size();
        for (int64_t v : vs) {
            MetaValue i;
            i.type = MetaType::U32;
            i.u = (uint64_t) v;
            e.items.push_back(i);
        }
        m[key] = e;
        return *this;
    }
    const MetaValue* at(const char* key) const {
        auto it = m.find(key);
        return it == m.end() ? nullptr : &it->second;
    }
};

void ok(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::_Exit(1);
    }
    ++checks;
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

void test_nextn() {
    {
        const Decision d = nextn_layers(nullptr);
        ok(!d.refused && d.value == 0, "nextn absent is a trunk-only file, not a refusal");
    }
    {
        Meta f;
        f.str("qwen4exp.nextn_predict_layers", "one");
        const Decision d = nextn_layers(f.at("qwen4exp.nextn_predict_layers"));
        ok(d.refused && has(d.text, "nextn_predict_layers"), "nextn that is not a number is refused by name");
    }
    {
        Meta f;
        f.num("qwen4exp.nextn_predict_layers", 1);
        const Decision d = nextn_layers(f.at("qwen4exp.nextn_predict_layers"));
        ok(!d.refused && d.value == 1 && d.text.empty(), "nextn present 1 is taken as is");
    }
}

void test_vocab() {
    {
        Meta f;   // no vocab_size: only the table width is known
        const Decision d = vocab_size(f.at("qwen4exp.vocab_size"), 248320);
        ok(!d.refused, "vocab fallback is not a refusal");
        ok(d.value == 248320, "vocab fallback takes the table width");
        ok(has(d.text, "qwen4exp.vocab_size") && has(d.text, "248320"),
           "vocab fallback names the key and the assumed value");
    }
    {
        Meta f;
        f.num("qwen4exp.vocab_size", 250000);
        const Decision d = vocab_size(f.at("qwen4exp.vocab_size"), 248320);
        ok(d.value == 250000 && d.text.empty(), "vocab present prints nothing");
    }
}

void test_shared_ff() {
    {
        Meta f;
        const Decision d = shared_feed_forward(f.at("qwen4exp.expert_shared_feed_forward_length"), 512);
        ok(!d.refused && d.value == 512, "shexp fallback takes the routed width");
        ok(has(d.text, "expert_shared_feed_forward_length") && has(d.text, "512"),
           "shexp fallback names the key and the assumed value");
    }
    {
        Meta f;
        f.num("qwen4exp.expert_shared_feed_forward_length", 1024);
        const Decision d = shared_feed_forward(f.at("qwen4exp.expert_shared_feed_forward_length"), 512);
        ok(d.value == 1024 && d.text.empty(), "shexp present prints nothing");
    }
}

void test_split() {
    {
        Meta f;
        const Decision d = split_count(f.at("split.count"));
        ok(!d.refused && d.value == 1, "split absent is one file");
        ok(has(d.text, "split.count") && has(d.text, "1"), "split absent names the key and the assumed value");
    }
    {
        Meta f;
        f.num("split.count", 3);
        const Decision d = split_count(f.at("split.count"));
        ok(d.value == 3 && d.text.empty(), "split present prints nothing");
    }
    {
        Meta f;
        f.str("split.count", "three");
        const Decision d = split_count(f.at("split.count"));
        ok(d.refused && has(d.text, "split.count"), "split that is not a number is refused by name");
    }
}

void test_stop_ids() {
    {
        Meta f;
        const StopIds s = stop_ids(f.at("tokenizer.ggml.eos_token_id"), f.at("tokenizer.ggml.eot_token_id"),
                                   f.at("tokenizer.ggml.eom_token_id"));
        ok(!s.refusal.empty(), "no eos/eot/eom is a refusal");
        ok(has(s.refusal, "tokenizer.ggml.eos_token_id") && has(s.refusal, "tokenizer.ggml.eot_token_id") &&
               has(s.refusal, "tokenizer.ggml.eom_token_id"),
           "the refusal names all three keys");
    }
    {
        Meta f;
        f.num("tokenizer.ggml.eos_token_id", 248044);
        f.num("tokenizer.ggml.eot_token_id", 248046);
        const StopIds s = stop_ids(f.at("tokenizer.ggml.eos_token_id"), f.at("tokenizer.ggml.eot_token_id"),
                                   f.at("tokenizer.ggml.eom_token_id"));
        ok(s.refusal.empty(), "eos and eot present is not a refusal");
        ok(s.ids.size() == 2 && s.ids[0] == 248044 && s.ids[1] == 248046, "both ids are used");
        ok(has(s.note, "tokenizer.ggml.eos_token_id") && has(s.note, "tokenizer.ggml.eot_token_id"),
           "the one-time line names the keys it read");
    }
    {
        Meta f;
        f.ints("tokenizer.ggml.eom_token_id", {7, 9});
        const StopIds s = stop_ids(f.at("tokenizer.ggml.eos_token_id"), f.at("tokenizer.ggml.eot_token_id"),
                                   f.at("tokenizer.ggml.eom_token_id"));
        ok(s.refusal.empty() && s.ids.size() == 2 && s.ids[0] == 7 && s.ids[1] == 9, "an array of ids is used");
        ok(has(s.note, "tokenizer.ggml.eom_token_id"), "the array's key is named");
    }
}

void test_rope() {
    const int64_t ctx = 1048576;
    {
        Meta f;
        ok(rope_refusal(f.at("rope.scaling.type"), f.at("rope.scaling.factor"),
                        f.at("rope.scaling.original_context_length"), ctx)
               .empty(),
           "no rope.scaling key is not a refusal");
    }
    {
        Meta f;
        f.str("rope.scaling.type", "none");
        f.real("rope.scaling.factor", 1.0);
        f.num("rope.scaling.original_context_length", ctx);
        ok(rope_refusal(f.at("rope.scaling.type"), f.at("rope.scaling.factor"),
                        f.at("rope.scaling.original_context_length"), ctx)
               .empty(),
           "type none with factor 1 is not scaling");
    }
    {
        Meta f;
        f.str("rope.scaling.type", "yarn");
        const std::string why = rope_refusal(f.at("rope.scaling.type"), f.at("rope.scaling.factor"),
                                             f.at("rope.scaling.original_context_length"), ctx);
        ok(!why.empty() && has(why, "rope.scaling.type") && has(why, "yarn"), "a scaling type is refused by name");
    }
    {
        Meta f;
        f.real("rope.scaling.factor", 4.0);
        const std::string why = rope_refusal(f.at("rope.scaling.type"), f.at("rope.scaling.factor"),
                                             f.at("rope.scaling.original_context_length"), ctx);
        ok(!why.empty() && has(why, "rope.scaling.factor"), "a scaling factor is refused by name");
    }
    {
        Meta f;
        f.num("rope.scaling.original_context_length", 32768);
        const std::string why = rope_refusal(f.at("rope.scaling.type"), f.at("rope.scaling.factor"),
                                             f.at("rope.scaling.original_context_length"), ctx);
        ok(!why.empty() && has(why, "rope.scaling.original_context_length") && has(why, "32768"),
           "a shortened original context is refused by name");
    }
}

void test_context() {
    ok(context_refusal(1048576, 131072).empty(), "a context below the file's is allowed");
    ok(context_refusal(1048576, 1048576).empty(), "a context at the file's is allowed");
    const std::string why = context_refusal(1048576, 2097152);
    ok(!why.empty() && has(why, "2097152") && has(why, "1048576"), "a context above the file's names both numbers");
}

}  // namespace

int main() {
    test_nextn();
    test_vocab();
    test_shared_ff();
    test_split();
    test_stop_ids();
    test_rope();
    test_context();
    std::printf("qwen4_metadata_test: %d checks passed\n", checks);
    return 0;
}
