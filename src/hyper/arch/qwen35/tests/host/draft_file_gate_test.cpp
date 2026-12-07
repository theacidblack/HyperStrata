// src/hyper/arch/qwen35/tests/host/draft_file_gate_test.cpp - a standalone draft/MTP head, by its shape.
//
// A separate MTP-only GGUF (ggml-org, bartowski, TokenTinkerer) carries the nextn block and no
// blk.0.* trunk.  Loaded as --model it used to fail on "the GGUF has no tensor blk.0.attn_q.weight";
// the file is a draft head and must be named as one, and as --draft-model it must be accepted when its
// head tensors are complete.  No card and no model file: the decision is the host function in
// model/metadata_gates.hpp, given a minimal tensor-name map per case.
//
//   g++ -std=c++20 -I src/hyper/arch/qwen35 src/hyper/arch/qwen35/tests/host/draft_file_gate_test.cpp \
//       -o draft_file_gate_test && ./draft_file_gate_test
#include "model/metadata_gates.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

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

// The minimal tensor-name map a case needs: what the file has, and nothing else.
struct Map {
    std::vector<std::string> names;

    bool has_tensor(const std::string& n) const {
        for (const std::string& t : names)
            if (t == n) return true;
        return false;
    }
    bool has_nextn() const {
        for (const std::string& t : names)
            if (t.find(".nextn.") != std::string::npos) return true;
        return false;
    }
    bool has_trunk() const {
        for (const std::string& t : names)
            if (t.rfind("blk.0.", 0) == 0) return true;
        return false;
    }
};

Map map(std::initializer_list<const char*> names) {
    Map m;
    for (const char* n : names) m.names.emplace_back(n);
    return m;
}

// The published draft-only file: 41 blocks, nextn_predict_layers 1, the nextn tensors at block 40 and
// no blk.0.* at all.
Map draft_only() {
    return map({"blk.40.nextn.eh_proj.weight", "blk.40.nextn.enorm.weight",
                "blk.40.nextn.hnorm.weight", "blk.40.nextn.shared_head_norm.weight"});
}

DraftFileGate gate(bool as_draft, int nextn_layers, const Map& m) {
    // The engine's callback resolves a bare nextn suffix against the file's last block
    // (`blk.40.nextn.eh_proj.weight` for `nextn.eh_proj.weight`), so the map must answer the same way.
    return gate_draft_file(as_draft, nextn_layers, m.has_nextn(), m.has_trunk(), "draft.gguf",
                           [&m](const std::string& n) {
                               for (const std::string& t : m.names) {
                                   if (t.size() <= n.size()) continue;
                                   if (t.compare(t.size() - n.size(), n.size(), n) != 0) continue;
                                   if (t[t.size() - n.size() - 1] == '.') return true;
                               }
                               return false;
                           });
}

}  // namespace

int main() {
    // A draft-only file loaded as --model: refused by name, pointing at --draft-model.
    {
        const DraftFileGate g = gate(false, 1, draft_only());
        check(g.standalone, "the draft-only shape is recognised");
        check(!g.refusal.empty(), "a draft-only file is refused as a model");
        check(has(g.refusal, "--draft-model"), "the refusal names --draft-model", g.refusal);
        check(has(g.refusal, "draft/MTP head"), "the refusal says what the file is", g.refusal);
        check(!has(g.refusal, "blk.0.attn_q.weight"), "it does not name a trunk tensor", g.refusal);
        check(g.line.empty(), "a refusal prints no load line");
    }
    // The same file loaded as --draft-model: accepted, one line.
    {
        const DraftFileGate g = gate(true, 1, draft_only());
        check(g.standalone, "the shape is still a draft head");
        check(g.refusal.empty(), "a complete head is accepted as --draft-model");
        check(!g.line.empty() && has(g.line, "--draft-model"), "the line says how it is read", g.line);
    }
    // An incomplete head loaded as --draft-model: refused, naming the tensor that is missing.
    {
        Map m = draft_only();
        m.names.erase(m.names.begin() + 1);  // drop blk.40.nextn.enorm.weight
        const DraftFileGate g = gate(true, 1, m);
        check(!g.refusal.empty(), "a head missing a tensor is refused");
        check(has(g.refusal, "nextn.enorm.weight"), "the refusal names the missing tensor", g.refusal);
        check(g.line.empty(), "a refusal prints no load line");
    }
    // A normal model that carries its own nextn block: unchanged in both roles.
    {
        const Map m = map({"blk.0.attn_q.weight", "blk.0.attn_norm.weight",
                           "blk.40.nextn.eh_proj.weight", "blk.40.nextn.enorm.weight",
                           "blk.40.nextn.hnorm.weight"});
        const DraftFileGate as_model = gate(false, 1, m);
        check(!as_model.standalone, "a trunk file is not a standalone head");
        check(as_model.refusal.empty() && as_model.line.empty(), "a normal model is untouched");
        const DraftFileGate as_draft = gate(true, 1, m);
        check(as_draft.refusal.empty() && as_draft.line.empty(), "a trunk file as --draft-model is untouched");
    }
    // A trunk-only model with no nextn at all: also unchanged.
    {
        const Map m = map({"blk.0.attn_q.weight", "blk.0.attn_norm.weight"});
        const DraftFileGate g = gate(false, -1, m);
        check(!g.standalone, "a file with no nextn block is not a head");
        check(g.refusal.empty() && g.line.empty(), "a trunk-only model is untouched");
    }
    std::printf("draft_file_gate_test: %d checks passed\n", checks);
    return 0;
}
