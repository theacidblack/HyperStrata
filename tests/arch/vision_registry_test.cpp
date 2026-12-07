// tests/arch/vision_registry_test.cpp - which architectures accept --mmproj, and that no projector
// means no change at all.
//
// Header-only, no GPU, no model, no llama.cpp. The registry is per arch now: this reads the Qwen4
// container's table as that engine and the server read it. The other containers carry their own
// rows in the same shape.

#include "vision/vision_registry.hpp"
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

    // Absent --mmproj: the family is text only, exactly as before.
    check_text(mmproj_refusal("qwen4exp", ""), "", "qwen4exp without --mmproj is unchanged");

    // Qwen4 accepts the Qwen3VL merger in its own mmproj file.
    check_text(mmproj_refusal("qwen4exp", kMmproj), "", "qwen4exp accepts --mmproj");
    check_text(vision_projector("qwen4exp"), "qwen3vl_merger", "qwen4exp expects the qwen3vl merger");

    // An architecture this engine does not run is refused too, never given a projector.
    check_has(mmproj_refusal("llama", kMmproj), "llama", "an unknown arch is refused by name");
    check(!!vision_arch("qwen4exp"), "qwen4exp is in the table");
    check(!vision_arch("llama"), "llama is not in the table");
    check(!vision_arch("qwen35moe"), "a family this container does not run is not in its table");

    // The help names only the arches that accept --mmproj.
    const std::string names = vision_help_names();
    check_has(names, "qwen4exp", "help names qwen4exp");

    return report("vision_registry_test");
}
