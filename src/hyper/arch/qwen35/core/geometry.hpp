// include/hyper/core/geometry.hpp - the model's geometry: one struct for the shape a model file declares and
// the shape the kernels are compiled for.
//
// This engine runs one model family and reads its shape in load_geometry() (`model/qwen35.cpp`) from the
// GGUF metadata, refusing a key whose value it cannot run.  `kCompiledGeometry` records the Qwen3.6-35B-A3B
// shape once, for the kernels' reference.  Only `kernels/verify_kernels.cu` pins a field (`ssm_state_size`)
// with a `static_assert`; no other kernel asserts against this struct, so every other default below is
// documentation of the shape the kernels are written for, not a build-enforced contract.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include "artifact/model_family.hpp"

#include <cstdint>

namespace hyper::core {

/// Every field is a dimension the shape declares, not a tuning knob.  The defaults are the Qwen3.6-35B-A3B
/// shape for reference; the GGUF key the loader reads is named beside it (the two hc fields have no key here).
struct ModelGeometry {
    int64_t n_embd = 2048;          ///< embedding_length
    int64_t n_layers = 40;          ///< block_count (the trunk; an in-file MTP block is counted in n_mtp_layers)
    int64_t qsa_interval = 4;       ///< full_attention_interval: every 4th layer is full attention, 3, 7, ... 39
    int64_t n_vocab = 248320;       ///< the length of tokenizer.ggml.tokens
    double rms_eps = 1e-6;          ///< attention.layer_norm_rms_epsilon

    // GDN (30 layers)
    int64_t ssm_state_size = 128;        ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = 16;            ///< ssm.group_count
    int64_t ssm_v_heads = 32;            ///< ssm.time_step_rank
    int64_t ssm_d_conv = 4;              ///< ssm.conv_kernel
    int64_t ssm_conv_channels = 8192;    ///< 2*128*16 + 128*32, derived
    int64_t ssm_value_dim = 4096;        ///< ssm.inner_size, 128 * 32

    // QSA (10 layers)
    int64_t n_head = 16;            ///< attention.head_count
    int64_t n_head_kv = 2;          ///< attention.head_count_kv
    int64_t head_dim = 256;         ///< attention.key_length (= attention.value_length)
    int64_t n_rot = 64;             ///< rope.dimension_count: the rotated slice of head_dim

    // gated residual: this model has none.  load_geometry() reads no hyper_connection key and load_layer()
    // builds a plain pre-norm residual (attn_norm / post_attention_norm).
    int64_t hc = 0;                 ///< hyper_connection.count
    int64_t hc_lr = 0;              ///< hyper_connection.low_rank

    // MoE, on every layer
    int64_t n_expert = 256;         ///< expert_count; pruned variants (GSQ-RCO Coder) ship fewer
    int64_t n_expert_used = 8;      ///< expert_used_count
    int64_t n_ff = 512;             ///< expert_feed_forward_length (= expert_shared_feed_forward_length)

    // appended for the model families (Qwen3.6 = qwen35moe); the defaults keep the compiled values
    int64_t n_ff_shexp = 512;       ///< the shared expert's FFN width (equal to n_ff in the compiled shape)
    ModelFamily family = ModelFamily::Unknown;
    int64_t n_mtp_layers = 0;       ///< MTP blocks inside the model file, after the trunk (qwen35moe: blk.40)

    constexpr bool has_hyper_connections() const { return hc > 0; }             ///< false: plain pre-norm residual
    constexpr int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// The shape the kernels are compiled for.  `kernels/verify_kernels.cu` asserts `ssm_state_size`; the rest
/// is reference for a reader, not a build-enforced contract.
inline constexpr ModelGeometry kCompiledGeometry{};

/// True for the full-attention layers: `layer % qsa_interval == qsa_interval - 1` (3, 7, ... 39 on a
/// 40-layer trunk), the schedule `docs/models/qwen36.md` names.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

}  // namespace hyper::core
