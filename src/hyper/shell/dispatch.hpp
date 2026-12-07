// src/hyper/shell/dispatch.hpp - which engine a GGUF architecture string belongs to.
//
// One table, no engine header: the shell maps a model's general.architecture (or an
// explicit --arch name) to one of the four containers and calls that container's
// entry point. Header-only and free of CUDA so the mapping is testable without a card.
#pragma once

#include <string>

namespace strata::shell {

/// The container that runs `arch`, or nullptr when no engine claims it. Both the GGUF
/// architecture strings and the short container names are accepted, so --arch qwen35
/// and a file declaring qwen35moe reach the same engine.
inline const char* family_for(const std::string& arch) {
    if (arch == "qwen35" || arch == "qwen35moe" || arch == "clover_moe" || arch == "tiel36" ||
        arch == "qwen36")
        return "qwen35";
    if (arch == "flint") return "flint";
    if (arch == "inkling2" || arch == "inkling2_loop") return "inkling2";
    if (arch == "qwen4" || arch == "qwen4exp") return "qwen4";
    return nullptr;
}

}  // namespace strata::shell
