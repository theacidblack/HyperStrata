// src/hyper/vision_registry.hpp - which architectures read pictures, and the projector each one expects.
//
// The image path is per arch, like the rest of the engine.  One row says whether an architecture has a
// picture path and which projector its mmproj file must carry.  The engine's --mmproj check and the
// server's choice of encoder both read this table; no shared code branches on an arch name outside it.
//
// The table is header-only and free of CUDA and llama.cpp, so a test can check it without a card or a
// model.  Qwen3.6 (qwen35moe) expects the qwen3vl merger.  clover_moe is a Qwen3.6-family file with no
// picture path.  Flint is text only.  Inkling 2 expects its own inkling2v projector.  Qwen4 expects
// the qwen3vl merger in its mmproj-BF16 file.
#pragma once

#include <string>

namespace strata::poly {

struct VisionArch {
    const char* arch;       // the GGUF general.architecture string
    bool reads_pictures;    // false: --mmproj is refused and no encoder is loaded
    const char* projector;  // the clip projector type the mmproj file must declare, when reads_pictures
    const char* why;        // the refusal's reason when reads_pictures is false
};

constexpr VisionArch kVisionArchs[] = {
    {"qwen35moe", true, "qwen3vl_merger", nullptr},
    {"clover_moe", false, nullptr, "this model reads text only; its architecture has no picture projector"},
    {"flint", false, nullptr, "this model reads text only; its architecture has no picture projector"},
    {"inkling2", true, "inkling2v", nullptr},
    {"qwen4exp", true, "qwen3vl_merger", nullptr},
};

// The row for an architecture, or nullptr when the engine does not run it.
inline const VisionArch* vision_arch(const std::string& arch) {
    for (const VisionArch& v : kVisionArchs)
        if (arch == v.arch) return &v;
    return nullptr;
}

// Why `--mmproj FILE` is refused for this architecture, or "" when the arch accepts it.  An empty
// `mmproj` means the option was not given: every architecture is unchanged then, text only as today.
inline std::string mmproj_refusal(const std::string& arch, const std::string& mmproj) {
    if (mmproj.empty()) return {};
    const VisionArch* v = vision_arch(arch);
    if (!v) return "--mmproj is not supported for the '" + arch + "' architecture";
    if (!v->reads_pictures)
        return "--mmproj is not supported for the '" + arch + "' architecture: " + v->why;
    return {};
}

// The projector an architecture expects, or "" when it has no picture path.
inline std::string vision_projector(const std::string& arch) {
    const VisionArch* v = vision_arch(arch);
    return v && v->reads_pictures && v->projector ? v->projector : std::string();
}

// The architectures that accept --mmproj, joined for --help: "qwen35moe and Inkling 2".
inline std::string vision_help_names() {
    std::string out;
    int n = 0;
    for (const VisionArch& v : kVisionArchs) {
        if (!v.reads_pictures) continue;
        out += n == 0 ? "" : n == 1 ? " and " : ", ";
        out += v.arch;
        ++n;
    }
    return out;
}

}  // namespace strata::poly
