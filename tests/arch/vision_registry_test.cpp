// tests/arch/vision_registry_test.cpp - which architectures accept --mmproj, and that no projector
// means no change at all.
//
// Header-only, no GPU, no model, no llama.cpp: the one per-arch picture table is read as the engine
// and server read it.
#include "hyper/vision_registry.hpp"
#include "lib/check.hpp"

#include <string>

namespace {

using strata::poly::mmproj_refusal;
using strata::poly::vision_arch;
using strata::poly::vision_help_names;
using strata::poly::vision_projector;

const std::string kMmproj = "mmproj.gguf";

}  // namespace

int main() {
    using namespace strata::test;

    // Absent --mmproj: every architecture is text only, exactly as before.
    for (const char* arch : {"qwen35moe", "clover_moe", "flint", "inkling2", "qwen4exp"})
        check_text(mmproj_refusal(arch, ""), "", (std::string(arch) + " without --mmproj is unchanged").c_str());

    // Qwen3.6 accepts a paired projector.
    check_text(mmproj_refusal("qwen35moe", kMmproj), "", "qwen35moe accepts --mmproj");
    check_text(vision_projector("qwen35moe"), "qwen3vl_merger", "qwen35moe expects the qwen3vl merger");

    // Inkling 2 accepts its own projector, and it is not Qwen's.
    check_text(mmproj_refusal("inkling2", kMmproj), "", "inkling2 accepts --mmproj");
    check_text(vision_projector("inkling2"), "inkling2v", "inkling2 expects its own projector");
    check(vision_projector("inkling2") != vision_projector("qwen35moe"), "the two projectors differ");

    // Qwen4 accepts the Qwen3VL merger in its own mmproj file.
    check_text(mmproj_refusal("qwen4exp", kMmproj), "", "qwen4exp accepts --mmproj");
    check_text(vision_projector("qwen4exp"), "qwen3vl_merger", "qwen4exp expects the qwen3vl merger");

    // clover_moe is inside the Qwen family but has no picture path: the refusal names the arch.
    const std::string clover = mmproj_refusal("clover_moe", kMmproj);
    check_has(clover, "clover_moe", "clover_moe's refusal names the arch");
    check_has(clover, "text only", "clover_moe's refusal says it reads text only");
    check_text(vision_projector("clover_moe"), "", "clover_moe has no projector");

    // Flint is text only.
    const std::string flint = mmproj_refusal("flint", kMmproj);
    check_has(flint, "flint", "flint's refusal names the arch");
    check_text(vision_projector("flint"), "", "flint has no projector");

    // An architecture this engine does not run is refused too, never given a projector.
    check_has(mmproj_refusal("llama", kMmproj), "llama", "an unknown arch is refused by name");
    check(!!vision_arch("qwen35moe"), "qwen35moe is in the table");
    check(!vision_arch("llama"), "llama is not in the table");

    // The help names only the arches that accept --mmproj.
    const std::string names = vision_help_names();
    check_has(names, "qwen35moe", "help names qwen35moe");
    check_has(names, "inkling2", "help names inkling2");
    check_has(names, "qwen4exp", "help names qwen4exp");
    check_lacks(names, "clover_moe", "help leaves out clover_moe");
    check_lacks(names, "flint", "help leaves out flint");

    return report("vision_registry_test");
}
