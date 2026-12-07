// src/hyper/arch/qwen4/tests/host/nextn_optional_test.cpp - the optional nextn/MTP block, three ways.
//
// A file published without block 40's nextn tensors (ggml-org, OpenUncensored, synthetic0x) must load, with the
// drafter off and one line saying why.  A file with some of the tensors but no usable block must be refused
// naming the tensor, not a nearby trunk tensor.  A run that asked for the head by flag and finds none must be
// refused naming the flag.  Host-only: no card, no model, no engine.  plan_nextn() is the loader's own rule.
#include "model/qwen4_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <set>
#include <string>

using hyper::NextnPlan;
using hyper::plan_nextn;

namespace {

int checks = 0;

void ok(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::_Exit(1);
    }
    ++checks;
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/// A synthetic block whose `present` tensors exist and whose others do not.  The block is block 40 of a file
/// whose trunk is 40 blocks, the shape every published 40-block file has.
NextnPlan plan(std::initializer_list<const char*> present, bool draft_required = false, const char* flag = "") {
    const std::string prefix = "blk.40.";
    std::set<std::string> have;
    for (const char* name : present) have.insert(prefix + name);
    return plan_nextn([&](const std::string& full) { return have.count(full) != 0; }, prefix, draft_required, flag);
}

}  // namespace

int main() {
    // 1. No nextn block at all: the trunk loads, the drafter is off, one note says why.  Not a refusal.
    {
        const NextnPlan p = plan({});
        ok(p.refusal.empty(), "a file with no nextn block is not refused");
        ok(p.trunk_only && !p.draft, "the trunk loads with the drafter off");
        ok(has(p.note, "no nextn block"), "the note names the missing nextn block");
        ok(has(p.note, "off"), "the note says the drafter is off");
    }
    // 2. Some nextn tensors but no usable block: refused, naming the first missing tensor, not a trunk tensor.
    {
        const NextnPlan p = plan({"nextn.eh_proj.weight", "nextn.enorm.weight"});
        ok(!p.refusal.empty(), "a partial nextn block is refused");
        ok(has(p.refusal, "blk.40.nextn.hnorm.weight"), "the refusal names the missing nextn tensor");
        ok(!has(p.refusal, "attn_q") && !has(p.refusal, "ffn_gate") && !has(p.refusal, "token_embd"),
           "the refusal does not name a nearby trunk tensor");
    }
    // 3. A flag that asks for the head, with no block in the model or the draft file: refused naming the flag.
    {
        const NextnPlan p = plan({}, true, "--draft-model");
        ok(!p.refusal.empty(), "a flag that requires the head with no block is refused");
        ok(has(p.refusal, "--draft-model"), "the refusal names the flag");
        ok(has(p.refusal, "blk.40"), "the refusal names the block");
    }
    // The block that does exist stays the drafter: this is the path that must not move.
    {
        const NextnPlan p = plan({"nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
                                  "nextn.hc_head_up.weight", "nextn.hc_head_down.weight", "nextn.hc_head_norm.weight"});
        ok(p.refusal.empty() && p.draft && !p.trunk_only, "a complete nextn block is the drafter");
        ok(p.note.empty(), "a complete block prints no note");
    }
    std::printf("nextn_optional_test: %d checks passed\n", checks);
    return 0;
}
