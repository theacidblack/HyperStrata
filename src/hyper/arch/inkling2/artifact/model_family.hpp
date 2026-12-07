// include/hyper/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture.
//
// The metadata reader, geometry and layout tables know Qwen3.6-35B-A3B (`qwen35moe`) here.  The live hyper engine
// runs its three families through its own registry (src/hyper/engine.cpp); this header is the metadata parser and
// guard only.  A family this engine path does not run is refused with `model_family_not_supported`, not mis-run.
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace hyper {

enum class ModelFamily {
    Unknown = 0,
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
};

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    return ModelFamily::Unknown;
}

/// The GGUF architecture string (also the metadata key prefix: "<arch>.block_count").
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    default:
        return "";
    }
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen35Moe:
        return "Qwen3.6-35B-A3B";
    default:
        return "an unknown model";
    }
}

/// Whether this header's engine path runs the family.  None does: the live engine selects its family in
/// src/hyper/engine.cpp, so a recognised family here is refused with `model_family_not_supported`.
inline bool model_family_runs(ModelFamily) { return false; }

/// The refusal for a recognised family this engine path does not run (empty when it runs it).
inline std::string model_family_not_supported(ModelFamily f) {
    if (model_family_runs(f)) return {};
    if (f == ModelFamily::Unknown) return "this is not a model family Hyper knows";
    return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
           "'): this engine path does not run it yet";
}

}  // namespace hyper
