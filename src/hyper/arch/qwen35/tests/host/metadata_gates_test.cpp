// src/hyper/arch/qwen35/tests/host/metadata_gates_test.cpp - the metadata keys that decide a run.
//
// A key that changes the arithmetic, the positional encoding or the stop condition is present or the
// file is refused by name.  context_length is a ceiling: a larger --max-context is refused with both
// numbers, a smaller one is accepted and printed once.  No card and no model file: the decisions are
// the host functions in model/metadata_gates.hpp.
//
//   g++ -std=c++20 -I src/hyper/arch/qwen35 src/hyper/arch/qwen35/tests/host/metadata_gates_test.cpp \
//       -o metadata_gates_test && ./metadata_gates_test
#include "model/metadata_gates.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace hyper;

namespace {

int checks = 0;
void check(bool ok, const char* what, const std::string& got = {}) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s%s%s\n", what, got.empty() ? "" : " -> ", got.c_str());
        std::exit(1);
    }
}

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// A line printed once: the text is there and one line, not two.
bool one_line(const std::string& s) { return !s.empty() && s.find('\n') == std::string::npos; }

}  // namespace

int main() {
    // A 262144-token file and a 131072-token request runs at 131072, printed once.
    {
        const ContextGate g = gate_context(262144, 131072, "qwen35moe");
        check(g.refusal.empty(), "a smaller context is accepted");
        check(one_line(g.line), "the effective context is one line", g.line);
        check(has(g.line, "131072"), "the printed line names the effective value", g.line);
    }
    // A request above the file's declared length is refused, naming both numbers.
    {
        const ContextGate g = gate_context(262144, 524288, "qwen35moe");
        check(!g.refusal.empty(), "a larger context is refused");
        check(has(g.refusal, "262144"), "the refusal names the file's length", g.refusal);
        check(has(g.refusal, "524288"), "the refusal names the request", g.refusal);
        check(g.line.empty(), "a refusal prints no context line");
    }
    // nextn_predict_layers absent: draft off, printed once with the reason.
    {
        const DraftGate g = gate_draft(-1, false, true, false, "qwen35moe");
        check(g.refusal.empty(), "an absent nextn key is not a refusal by itself");
        check(one_line(g.line), "the draft-off message is one line", g.line);
        check(has(g.line, "nextn_predict_layers"), "it names the absent key", g.line);
        check(has(g.line, "draft is off"), "it says the draft is off", g.line);
    }
    // The requested flags need the block: absent nextn is then a refusal by name.
    {
        const DraftGate g = gate_draft(-1, false, true, true, "qwen35moe");
        check(!g.refusal.empty(), "a flag that needs the block is refused");
        check(has(g.refusal, "nextn_predict_layers"), "the refusal names the missing key", g.refusal);
    }
    // All three stop keys absent: refuse by name before generation.
    {
        const char* const keys[] = {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                    "tokenizer.ggml.eom_token_id"};
        const int64_t ids[] = {-1, -1, -1};
        const StopGate g = gate_stops(ids, keys, 3);
        check(!g.refusal.empty(), "no stop token is refused");
        check(has(g.refusal, "tokenizer.ggml.eos_token_id"), "the refusal names eos", g.refusal);
        check(has(g.refusal, "tokenizer.ggml.eom_token_id"), "the refusal names eom", g.refusal);
        check(g.ids.empty(), "a refusal carries no ids");
    }
    // One stop key present: accepted, and the ids used are printed once.
    {
        const char* const keys[] = {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                    "tokenizer.ggml.eom_token_id"};
        const int64_t ids[] = {248046, -1, -1};
        const StopGate g = gate_stops(ids, keys, 3);
        check(g.refusal.empty(), "one stop token is enough");
        check(g.ids.size() == 1 && g.ids[0] == 248046, "the id used is kept");
        check(one_line(g.line) && has(g.line, "248046"), "the printed line names the id", g.line);
    }
    // A missing vocabulary names the token table, not the block or embedding counts.
    {
        const std::string why = missing_token_table("qwen35moe");
        check(has(why, "token_embd.weight"), "the refusal names the token table", why);
        check(!has(why, "embedding_length"), "it does not blame embedding_length", why);
    }
    // rope.dimension_count absent: the assumed width is printed, not defaulted silently.
    {
        const RopeGate g = gate_rope(false, 256, "qwen35moe");
        check(one_line(g.line) && has(g.line, "256"), "the assumed rotary width is printed", g.line);
        const RopeGate none = gate_rope(true, 256, "qwen35moe");
        check(none.line.empty(), "a present key prints nothing");
    }
    std::printf("metadata_gates_test: %d checks passed\n", checks);
    return 0;
}
