// tests/core/qwen4_replay_test.cpp - the rule that decides which Qwen4 layers have their launches recorded and
// replayed, and the wiring that puts it on the layers and bands the recordings.
//
// The law: a gated delta net replays; an attention layer replays now that its launches read the position on the
// card, in every QSA mode.  Modes 2 and 3 both reach dense(), and its host copy comes from page-locked memory,
// so both are capture-legal; block 1 never replays because its per-layer-embedding rows come from the call's
// token ids.
//
// The predicate is exercised directly.  The two source assertions guard the wiring the predicate alone cannot:
// a revert of load_layer() to `B.gdn && il != 1` would leave the predicate correct and every layer eager, and a
// revert of head_key() would replay a recording sized for one room() band at another position.  Host only: no
// card, no model, no GPU.
#include "../lib/check.hpp"

#include "model/qwen4_replay.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace fs = std::filesystem;
using hyper::test::check;
using hyper::test::check_has;
using hyper::test::check_lacks;

namespace {

/// The engine source beside this test: tests/core/../../src/hyper, from the compiler's own __FILE__.
fs::path source_dir() {
    const fs::path here = __FILE__;
    return here.parent_path().parent_path().parent_path() / "src" / "hyper" / "arch" / "qwen4";
}

std::string read_source(const char* name) {
    const std::string path = (source_dir() / name).string();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "FAIL cannot open %s\n", path.c_str());
        hyper::test::failures += 1;
        hyper::test::checks += 1;
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
    using hyper::qwen4::layer_replays;

    // A gated delta net replays in every mode; block 1 (a GDN block) is the one exception.
    check(layer_replays(true, 0, 1), "a GDN layer replays");
    check(layer_replays(true, 30, 1), "a later GDN layer replays");
    check(layer_replays(true, 2, 2), "a GDN layer is unaffected by the QSA mode");
    check(!layer_replays(true, 1, 1), "block 1 never replays (its PLE rows come from the token ids)");
    check(!layer_replays(false, 1, 1), "block 1 never replays, attention or not");
    // The block-1 hold-back is the PLE gather, not the layer's kind: with the PLE off the gather is gone and
    // block 1 is an ordinary layer.  Passing ple = false must therefore allow it, and only it.
    check(layer_replays(true, 1, 1, false), "block 1 replays as a GDN layer when the PLE is off");
    check(layer_replays(false, 1, 1, false), "block 1 replays as an attention layer when the PLE is off");
    check(layer_replays(false, 1, 2, false), "block 1 replays as an attention layer in QSA mode 2 when the PLE is off");
    check(layer_replays(false, 2, 1, true), "the PLE flag does not change a later layer (attention, shipped mode)");

    // Full attention replays in the shipped mode and in the explicit dense mode.
    check(layer_replays(false, 3, 1), "an attention layer replays in QSA mode 1");
    check(layer_replays(false, 39, 1), "the last trunk attention layer replays in QSA mode 1");
    check(layer_replays(false, 3, 0), "an attention layer replays in the dense mode 0");

    // Mode 2 forces the mask at any length and mode 3 selects densely at every length; both reach dense(), which
    // fills and copies the page-locked IdxSelSpan, so both captures are legal and both replay.
    check(layer_replays(false, 3, 2), "attention replays in QSA mode 2 (mask at any length)");
    check(layer_replays(false, 3, 3), "attention replays in QSA mode 3 (dense selection, pinned span)");
    check(layer_replays(false, 39, 3), "the last trunk attention layer replays in QSA mode 3");
    check(layer_replays(false, 1, 3, false), "block 1 replays in QSA mode 3 when the PLE is off");

    // The wiring, which the predicate cannot see: load_layer() must set the flag from the rule, and an attention
    // layer's recording must be banded by room_key() so a recording never replays outside the size it was made
    // for.
    // The model split (2026-12-09): load_layer() is model/loader.cpp, head_key() is model/block.cpp.
    const std::string loader = read_source("model/loader.cpp");
    const std::string block = read_source("model/block.cpp");
    check_has(loader, "L.fixed = replay_on && qwen4::layer_replays(B.gdn, il, qsa_mode_, ple_on_);",
              "load_layer sets Layer::fixed from the replay rule, with the PLE flag");
    check_lacks(loader, "L.fixed = B.gdn && il != 1;", "the eager-attention expression is gone");
    check_has(block, "int Qwen4::head_key(int il, int n) const", "Qwen4 overrides head_key()");
    check_has(block, "blocks_[(size_t) il].gdn ? 0 : room_key(n)",
              "an attention layer's recording is numbered by its room() band");

    // Mode 2's allowance rests on dense() being capture-legal: its host copy must come from the page-locked
    // IdxSelSpan bound at load, never from a pageable std::vector that a capture may not copy.  A revert of the
    // span (assign on a vector, or no binding at the load site) must fail here.
    const std::string attend = read_source("model/attend.cpp");
    const std::string cpp = read_source("model/qwen4.cpp");
    const std::string hpp = read_source("qwen4.hpp");
    check_has(attend, "std::fill_n(idx_hsel_.data(), sel, -1);",
              "dense() fills the fixed selection span instead of assigning a vector");
    check_lacks(attend, "idx_hsel_.assign(", "dense() has no pageable vector assign (capture-legal)");
    check_lacks(hpp, "std::vector<int32_t> idx_hsel_", "the selection host copy is not a pageable vector");
    check_has(hpp, "class IdxSelSpan", "the selection host span is the pinned type");
    check_has(cpp, "idx_hsel_.bind(idx_hsel_pin_", "assign_scratch() binds the pinned selection span");

    return hyper::test::report("qwen4_replay_test");
}
