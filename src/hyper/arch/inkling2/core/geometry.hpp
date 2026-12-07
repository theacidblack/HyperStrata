// src/hyper/arch/inkling2/core/geometry.hpp - the Inkling-2-Mini geometry: one struct for the shape the
// model file declares, written once so a kernel that pins a number can name the same value.
//
// The live shape is read from the GGUF by load_geometry() (model/inkling2.cpp:35) and held in Engine's
// members; the numbers here restate the published Inkling-2-Mini values.  A model file of another shape
// is refused at load by load_geometry()/load_shape(), not here.
//
// What this file asserts: exactly one field, ssm_state_size, is checked against a compiled constant, by
// the inherited GDN reference kernel (kernels/verify_kernels.cu:28, compiled here per BUILD.txt:29).
// Nothing else in this engine reads ModelGeometry or kCompiledGeometry: no other kernel static_asserts a
// field, and no engine source names the struct.  The remaining values are documentation of the shipped
// model, not a loader contract.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include <cstdint>

namespace hyper::core {

/// Every field below is an Inkling-2-Mini number, cited at the line that reads or records it.  A change
/// to ssm_state_size is a change to the verify kernel's contract; the rest change nothing at build time.
struct ModelGeometry {
    int64_t n_embd = 2304;          ///< embedding_length (runtime/engine.cpp:1851; docs/models/inkling2.md:50)
    int64_t n_layers = 24;          ///< physical layers; block_count is 24 in the loop layout and 48 slots in
                                    ///< the root layout (docs/models/inkling2.md:42; model/inkling2.cpp:66-73)
    int64_t n_vocab = 201024;       ///< padded vocab_size (docs/models/inkling2.md:276; engine.cpp:1855-1857)
    double rms_eps = 1e-6;          ///< attention.layer_norm_rms_epsilon (runtime/engine.cpp:1864; docs/models/inkling2.md:53)

    int64_t n_head = 24;            ///< attention.head_count (model/inkling2.cpp:85; docs/models/inkling2.md:45)
    int64_t n_head_kv = 8;          ///< attention.head_count_kv (model/inkling2.cpp:86; docs/models/inkling2.md:45)
    int64_t head_dim = 128;         ///< attention.key_length (= attention.value_length) (inkling2.cpp:87; docs:45)

    int64_t n_expert = 128;         ///< expert_count (runtime/engine.cpp:1865; docs/models/inkling2.md:51)
    int64_t n_expert_used = 8;      ///< expert_used_count (runtime/engine.cpp:1866; docs/models/inkling2.md:51)
    int64_t n_ff = 1152;            ///< expert_feed_forward_length (runtime/engine.cpp:1867; docs/models/inkling2.md:50)

    /// The one compiled constant this engine checks: the inherited GDN reference kernel pins its state
    /// size here.  It is not an Inkling-2 dimension; it is kept because kernels/verify_kernels.cu:28 reads it.
    int64_t ssm_state_size = 128;   ///< kernels/verify_kernels.cu:28 static_assert
};

/// The shape the kernels are compiled for.  A kernel that pins a dimension at compile time asserts this field.
inline constexpr ModelGeometry kCompiledGeometry{};

}  // namespace hyper::core
