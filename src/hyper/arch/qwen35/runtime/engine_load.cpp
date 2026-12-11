// src/hyper/arch/qwen35/runtime/engine_load.cpp - the load path: shape read, per-layer MoE
// upload, the load itself and the draft block (extracted from engine.cpp, QW-22d).
// No behaviour change: same code, same order, its own translation unit.
#include "engine.hpp"
#include "engine_constants.hpp"
#include "platform/page_lock.hpp"
#include "env_policy.hpp"
#include "halves_policy.hpp"
#include "dev_instruments.hpp"
#include "experts/stage_copy.hpp"
#include "experts/stage_plan.hpp"

#include "vision/vision_registry.hpp"
#include "kernels/mmq.hpp"
#include "kernels/mmq_gate.hpp"
#include "model/metadata_gates.hpp"
#include "qwen35.hpp"
#include "runtime.hpp"
#include "kernels/kernels.hpp"
#include "core/batch_rows.hpp"
#include "core/family_split.hpp"
#include "core/hold_quota.hpp"
#include "core/tail_policy.hpp"
#include "core/window_budget.hpp"
#include "kernels/native_mmvq.hpp"
#include "platform/memory.hpp"
#include "platform/utf8_path.hpp"

#include "ggml.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <platform/cpu_relax.hpp>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef __linux__
#include <sched.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>
#include <psapi.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#endif

namespace hyper {

// What every architecture's file says of the model: its layers, its width, its vocabulary and its experts.
//
// The block that guesses a second token after the model's own is one more block after the model's.  It is the
// model's and not a file's: a file that leaves it out can take it from another file of the model (draft_model).
// One converter gives the block a token table or an output matrix of its own, which this engine does not run.
void Engine::load_shape() {
    const std::string arch = gg_->get("general.architecture")->s;
    // A standalone draft/MTP head has the nextn block and no blk.0.* trunk at all.  It is published for
    // --draft-model; loaded with --model it can only fail on the first trunk tensor, which names the wrong
    // thing, so name the file for what it is before any shape key is read.
    const auto draft_file = [&](const Shards& g, bool as_draft, const std::string& path) {
        const MetaValue* nl = meta_in(g, "nextn_predict_layers");
        const MetaValue* bc = meta_in(g, "block_count");
        const int last = bc && bc->is_num() ? (int) bc->u - 1 : 0;
        const DraftFileGate f = gate_draft_file(
            as_draft, nl && nl->is_num() ? (int) nl->u : -1, g.has_nextn_tensor(), g.has_trunk_block(), path,
            [&g, last](const std::string& n) { return g.find(blk(last, n.c_str())) != nullptr; });
        if (!f.refusal.empty()) throw std::runtime_error(f.refusal);
        if (!f.line.empty()) std::fprintf(stderr, "hyper: %s\n", f.line.c_str());
    };
    draft_file(*gg_, false, opt_.model);
    if (dg_) draft_file(*dg_, true, opt_.draft_model);
    // The declared context is a ceiling on --max-context: a larger request is refused with both numbers,
    // a smaller one is taken and the effective value is printed once here.
    {
        const MetaValue* ctx = meta_in(*gg_, "context_length");
        const ContextGate g = gate_context(ctx && ctx->is_num() ? (int64_t) ctx->u : -1, opt_.max_context, arch);
        if (!g.refusal.empty()) throw std::runtime_error(g.refusal);
        std::fprintf(stderr, "hyper: %s\n", g.line.c_str());
    }
    const MetaValue* nextn = meta_in(*gg_, "nextn_predict_layers");
    if (nextn && nextn->u > 1)
        throw std::runtime_error(opt_.model + " carries " + std::to_string(nextn->u) +
                                 " nextn blocks (nextn_predict_layers); this engine guesses with one");
    n_layer_ = shape_i("block_count") - (nextn ? (int) nextn->u : 0);
    if (opt_.draft && opt_.window != 1) {
        const std::string probe = blk(n_layer_, "nextn.eh_proj.weight");
        if (nextn && nextn->u == 1 && gg_->find(probe)) block_ = gg_.get();
        else if (dg_ && dg_->find(probe)) block_ = dg_.get();
        else if (dg_)
            throw std::runtime_error(opt_.draft_model + " has no block that guesses ahead for " + opt_.model +
                                     ": no tensor " + probe);
    }
    draft_ = block_ && !tensor(n_layer_, "nextn.embed_tokens.weight") &&
             !tensor(n_layer_, "nextn.shared_head_head.weight");
    if (!draft_) block_ = nullptr;
    block_layer_ = draft_;
    // A file with no nextn_predict_layers has no block to guess ahead; say so once, or refuse when
    // --draft-model or --batch-mtp asked for one.
    {
        const DraftGate g = gate_draft(nextn ? (int) nextn->u : -1, draft_, opt_.draft && opt_.window != 1,
                                       !opt_.draft_model.empty() || opt_.batch_mtp, arch);
        if (!g.refusal.empty()) throw std::runtime_error(g.refusal);
        if (!g.line.empty()) std::fprintf(stderr, "hyper: %s\n", g.line.c_str());
    }
    n_embd_ = shape_i("embedding_length");
    // a file without the key has as many tokens as its token table
    const MetaValue* vocab = meta_in(*gg_, "vocab_size");
    const TensorInfo* te = gg_->find("token_embd.weight");
    n_vocab_ = vocab ? (int) vocab->u : te && te->shape.size() == 2 ? (int) te->shape[1] : 0;
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    n_expert_ = shape_i("expert_count");
    n_used_ = shape_i("expert_used_count");
    n_ff_exp_ = shape_i("expert_feed_forward_length");
    const MetaValue* shexp = meta_in(*gg_, "expert_shared_feed_forward_length");
    n_ff_shexp_ = shexp ? (int) shexp->u : n_ff_exp_;

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    // A zero vocabulary names the missing token table, never the block or embedding counts.
    if (n_vocab_ <= 0) throw std::runtime_error(missing_token_table(arch));
    need(n_layer_ > 0 && n_embd_ > 0 && n_embd_ % 32 == 0, "bad block_count or embedding_length");
    need(n_used_ >= 1 && n_used_ <= kMaxUsed && n_used_ <= n_expert_, "bad expert_used_count");

    // a block from another file must be this model's: a pruned model's has fewer experts to choose among
    if (block_ && block_ != gg_.get()) {
        const TensorInfo* gate = tensor(n_layer_, "ffn_gate_inp.weight");
        if (!gate || gate->shape.size() != 2 || (int64_t) gate->shape[0] != n_embd_ ||
            (int64_t) gate->shape[1] != n_expert_)
            throw std::runtime_error(opt_.draft_model + " is not a file of this model: its block's router is " +
                                     (gate ? shape_of(*gate) : std::string("missing")) + ", the model's layers have [" +
                                     std::to_string(n_embd_) + ", " + std::to_string(n_expert_) + "]");
    }
}

// A MoE layer: its router and shared expert to VRAM, and its routed experts' places in the file, where they
// stay; fill_expert_cache() copies the ones VRAM has room for.  A file may keep an expert's gate and up in one
// tensor, the gate's rows first.
void Engine::load_moe(int il, bool shared) {
    Layer& L = layers_[(size_t) il];
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    L.moe = true;
    L.gate_inp = mat("ffn_gate_inp.weight", n_embd_, n_expert_);
    if (shared) {
        L.sh_gate = mat("ffn_gate_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
    }

    auto exps = [&](const char* n, int64_t n_in, int64_t rows) -> const TensorInfo& {
        const TensorInfo* t = tensor(il, n);
        if (!t) throw std::runtime_error("the GGUF has no tensor " + blk(il, n));
        if (t->shape.size() != 3 || (int64_t) t->shape[0] != n_in || (int64_t) t->shape[1] != rows ||
            (int64_t) t->shape[2] != n_expert_)
            throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                     std::to_string(rows) + ", " + std::to_string(n_expert_) + "]");
        return *t;
    };
    const TensorInfo& td = exps("ffn_down_exps.weight", n_ff_exp_, n_embd_);
    L.d_type = td.type;
    L.d_bytes = home(td).payload(td) / (size_t) n_expert_;
    L.exp_down = home(td).data(td);
    if (tensor(il, "ffn_gate_up_exps.weight")) {
        const TensorInfo& gu = exps("ffn_gate_up_exps.weight", n_embd_, 2 * n_ff_exp_);
        L.gu_type = gu.type;
        L.gu_stride = home(gu).payload(gu) / (size_t) n_expert_;
        L.gu_bytes = L.gu_stride / 2;
        L.exp_gate = home(gu).data(gu);
        L.exp_up = L.exp_gate + L.gu_bytes;
        L.u_type = L.gu_type;
        L.u_bytes = L.gu_bytes;
        L.u_stride = L.gu_stride;
    } else {
        const TensorInfo& tg = exps("ffn_gate_exps.weight", n_embd_, n_ff_exp_);
        const TensorInfo& tu = exps("ffn_up_exps.weight", n_embd_, n_ff_exp_);
        L.gu_type = tg.type;
        L.gu_stride = L.gu_bytes = home(tg).payload(tg) / (size_t) n_expert_;
        L.u_type = tu.type;
        L.u_stride = L.u_bytes = home(tu).payload(tu) / (size_t) n_expert_;
        L.exp_gate = home(tg).data(tg);
        L.exp_up = home(tu).data(tu);
        // up starts gu_bytes into a slot, which keeps every slot's blocks at 8 bytes (see the slot sizes)
        if (L.mixed() && L.gu_bytes % 8 != 0)
            throw std::runtime_error(tg.name + " and " + tu.name + " have different types and the gate of an expert is "
                                     + std::to_string(L.gu_bytes) + " bytes, not a multiple of 8");
    }
    L.gu_step = L.gu2();
    if (L.mixed()) {   // e.g. 335,872 + 270,336 bytes: whole blocks of neither IQ2_S (82) nor IQ2_XXS (66)
        const size_t unit = std::lcm(std::lcm(ggml_type_size((ggml_type) L.gu_type), ggml_type_size((ggml_type) L.u_type)),
                                     size_t(8));
        L.gu_step = (L.gu_step + unit - 1) / unit * unit;
    }
    // NVFP4 experts converted from NVIDIA's checkpoints carry each expert's global scale of gate, up and down
    // (llama.cpp's ffn_*_exps_s).  Gate's and up's go on their products ahead of the activation (ExpertScales),
    // down's on the expert's weight in its token's sum.  Only NVFP4's: a non-NVFP4 file's ffn_down_exps.scale is its own.
    const bool nv = L.gu_type == GGML_TYPE_NVFP4 || L.u_type == GGML_TYPE_NVFP4 || L.d_type == GGML_TYPE_NVFP4;
    // A file may keep gate and up in one tensor: then it has one scale an expert for both halves, and the same
    // factor goes on each product.  Read after the separate scales below, so that their absence cannot clear it.
    const TensorInfo* joined_s = nv ? tensor(il, "ffn_gate_up_exps.scale") : nullptr;
    // A projection of another type in the same layer has none (Qwen3.6 NVFP4-MTP-HQ: some ups are Q4_K).
    const auto one = [&](const char* n, uint32_t type, Dev& d, std::vector<float>& h) {
        const TensorInfo* t = tensor(il, n);
        h.clear();
        if (type != GGML_TYPE_NVFP4 || !t) return;
        if (t->type != kTypeF32) throw std::runtime_error(t->name + " is not F32");
        d = upload(t, blk(il, n), n_expert_, 1, kF32);
        h.resize((size_t) n_expert_);
        std::memcpy(h.data(), home(*t).data(*t), h.size() * sizeof(float));
    };
    one("ffn_gate_exps.scale", L.gu_type, L.s_gate, L.h_s_gate);
    one("ffn_up_exps.scale", L.u_type, L.s_up, L.h_s_up);
    one("ffn_down_exps.scale", L.d_type, L.s_down, L.h_s_down);
    if (joined_s) {
        if (L.gu_type != GGML_TYPE_NVFP4 || L.u_type != L.gu_type)
            throw std::runtime_error(joined_s->name + " is the scale of a joined gate and up, but this layer's are not");
        if (joined_s->type != kTypeF32 || (int64_t) joined_s->elements() != n_expert_)
            throw std::runtime_error(joined_s->name + " is " + shape_of(*joined_s) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        L.s_gate = upload(joined_s, blk(il, "ffn_gate_up_exps.scale"), n_expert_, 1, kF32);
        L.s_up = L.s_gate;
        L.h_s_gate.resize((size_t) n_expert_);
        std::memcpy(L.h_s_gate.data(), home(*joined_s).data(*joined_s), L.h_s_gate.size() * sizeof(float));
        L.h_s_up = L.h_s_gate;
    }
    std::string err;
    if (!cpu_expert_types_ok((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_, err) ||
        !cpu_expert_types_ok((int) L.u_type, (int) L.d_type, n_embd_, n_ff_exp_, err))
        throw std::runtime_error(blk(il, "ffn_*_exps.weight: ") + err);
    L.slot.assign((size_t) n_expert_, nullptr);
    ++n_moe_;
}

// QW-14: the one-row family registry (FamilyDesc/kFamilies/ArchName) is collapsed to plain constants.
// This folder runs exactly one family - Qwen3.6 (`qwen35moe`, plus `clover_moe` files) - which allows
// every KV format and cache-bias, has no VRAM-reserve floor, swaps 1024/512 MiB of phase, and never
// pipelines its CPU experts.  The two arch strings are the only per-file choice left.
inline bool arch_runs(const std::string& name) { return name == "qwen35moe" || name == "clover_moe"; }

constexpr int kPhaseSwapPrefillMib = 1024;   // the 8 GB card working point (2026-11-28)
constexpr int kPhaseSwapDecodeMib = 512;

std::string kv_format_help(KvFmt fmt) {
    // QW-14 literals: the one family allows every format; q4_0 names both arch strings.
    switch (fmt) {
    case KvFmt::kQ4_0: return "qwen35moe and clover_moe";
    case KvFmt::kQ8_0: return "qwen35moe";
    case KvFmt::kFp16: return "qwen35moe";
    default: break;
    }
    return {};
}

std::string cache_bias_help() { return "qwen35moe"; }

// The engine for a model file: its general.architecture says which.
std::unique_ptr<Engine> Engine::open(const Options& o) {
    const Shards file(o.model);
    const MetaValue* arch = file.get("general.architecture");
    const std::string name = arch ? arch->s : std::string();
    const bool runs = arch_runs(name);
    // The picture path is per arch (vision_registry.hpp).  An arch without one refuses --mmproj here, before
    // any projector is allocated, so its text path is exactly what it was.
    if (const std::string why = mmproj_refusal(name, o.mmproj); !why.empty())
        throw std::runtime_error(why);
    // An arch this engine does not run has no capabilities, so the checks below still answer its --kv choice
    // first, as they did before; the factory's own message is kept for when they pass.  The one family here
    // allows q4_0, q8_0, fp16 and cache-bias, so for a running arch none of these fire (QW-14).
    if (!runs && o.kv_format == KvFmt::kQ8_0)
        throw std::runtime_error("--kv q8_0 is supported for qwen35moe models; this is a '" + name + "' model");
    if (!runs && o.kv_format == KvFmt::kQ4_0)
        throw std::runtime_error("--kv q4_0 is supported for qwen35moe models; this "
                                 "is a '" + name + "' model");
    // (--kv int8/int8k: no enum values remain to refuse here; the CLI parse refuses them by name, QW-11.)
    if (!runs && o.cache_bias > 0.f)
        throw std::runtime_error("--cache-bias is supported for qwen35moe models; this is a '" + name + "' model");
    const auto make = [&]() -> std::unique_ptr<Engine> {
        if (runs) return std::make_unique<Qwen35>();
        throw std::runtime_error(o.model + " is a '" + name + "' model, which this engine does not run");
    };
    int cards = 1, devices = 1;
    std::string split = o.layer_split;
    // (QW-14/IF-3: hyper/core/family_split.hpp's resolve_family_split was an always-true stub for the one
    // family; the call is gone.  `split` passes through untouched, as it did.)
    if (!split.empty()) ck(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    cards = devices;
    // HYPER_CARDS=N: a split's N parts on the devices there are, in turn, so that a split is tried on one card
    if (const char* v = std::getenv("HYPER_CARDS"); v && !split.empty()) cards = std::max(1, std::atoi(v));
    std::vector<int> starts;
    if (cards > 1) {
        const MetaValue* blocks = file.get(name + ".block_count");
        const MetaValue* nextn = file.get(name + ".nextn_predict_layers");
        if (!blocks) throw std::runtime_error("the GGUF has no " + name + ".block_count");
        int was = 0;
        ck(cudaGetDevice(&was), "cudaGetDevice");
        starts = layer_starts(split, file, (int) blocks->u - (nextn ? (int) nextn->u : 0), cards);
        ck(cudaSetDevice(was), "cudaSetDevice");
    }
    if (starts.empty()) {
        std::unique_ptr<Engine> engine = make();
        engine->family_log_ = "qwen35moe";
        engine->arch_log_ = name == "clover_moe" ? "clover_moe" : "qwen35moe";   // static literals, not name.c_str()
        engine->load(o);
        return engine;
    }

    // a card after another, each with the next run of layers; the last one has the output and the draft block
    std::unique_ptr<Engine> first;
    Engine* prev = nullptr;
    for (size_t k = 0; k < starts.size(); ++k) {
        std::unique_ptr<Engine> e = make();
        e->family_log_ = "qwen35moe";
        e->arch_log_ = name == "clover_moe" ? "clover_moe" : "qwen35moe";   // static literals, not name.c_str()
        const bool last = k + 1 == starts.size();
        Options so = o;
        if (!last) {
            so.draft = false;
            so.draft_model.clear();
        }
        if (first) {
            so.window = first->opt_.window;   // every card's windows are the first one's
            e->workers_ = first->workers_;
        }
        e->lo_ = starts[k];
        e->end_ = last ? -1 : starts[k + 1];
        e->split_ = true;
        ck(cudaSetDevice((int) k % devices), "cudaSetDevice");
        try {
            e->load(so);
        } catch (const std::runtime_error& err) {
            throw std::runtime_error("card " + std::to_string(k) + ": " + err.what());
        }
        Engine* at = e.get();
        if (prev) prev->next_ = std::move(e);
        else first = std::move(e);
        prev = at;
    }
    ck(cudaSetDevice(0), "cudaSetDevice");
    int k = 0;
    for (const Engine* e = first.get(); e; e = e->next_.get(), ++k)
        std::fprintf(stderr, "hyper: layers %d to %d on card %d: %d of %d routed experts in VRAM (%.1f GiB)\n",
                     e->lo_, e->hi_ - 1, k, e->cached_, e->n_moe_ * e->n_expert_, double(e->exp_at_) / double(1ull << 30));
    return first;
}

// The file a tensor is in.
const Shards& Engine::home(const TensorInfo& t) const {
    return block_ && gg_->find(t.name) != &t ? *block_ : *gg_;
}

void Engine::load(const Options& o) {
    const auto t_load = std::chrono::steady_clock::now();
    const auto since = [&t_load] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
    };
    // A second load() on this Engine replaces the mapping and the layer set: the prefetch thread from the first
    // load must stop before anything it reads moves, and its job, warm marks and views go with it.  A pool load
    // leaves prefetch_k_ set without a thread.  The block near the end of load() starts a fresh thread if the new
    // load asks for prefetch.
    if (pre_ready_ || prefetch_k_ > 0) {
        {
            std::lock_guard<std::mutex> l(pre_m_);
            pre_quit_ = true;
            pre_have_ = false;
        }
        pre_cv_.notify_all();
        if (pre_thread_.joinable()) pre_thread_.join();
        pre_job_.clear();
        pre_job_warm_.clear();
        pre_done_.clear();
        pre_warmed_.clear();
        views_.clear();
        pre_ready_ = false;
        prefetch_k_ = 0;
        hfree(h_ahead_);
        h_ahead_ = nullptr;
        ahead_dev_ = nullptr;   // the old buffer stays in dev_allocs_ and is freed at destruction
    }
    opt_ = o;
    cache_gen_ = opt_.expert_cache >= 2 ? 2 : 1;   // v2 is opt-in; anything else is today's v1
    if (const char* v = std::getenv("HYPER_CARD_ROUTING")) card_route_learn_ = std::atoi(v) == 1;
    card_seen_ = 0;        // a second load's card counters start over
    card_pending_ = 0;
    if (card_route_learn_)
        std::fprintf(stderr, "hyper: card routing is reported to the expert policy every 128 tokens\n");
    // The family's shipped swap (QW-14 constants); --phase-swap overrides it, and 0,0 turns it off.
    if (opt_.phase_prefill_mib < 0) opt_.phase_prefill_mib = kPhaseSwapPrefillMib;
    if (opt_.phase_decode_mib < 0) opt_.phase_decode_mib = kPhaseSwapDecodeMib;
    asked_reserve_mib_ = o.vram_reserve_mib;
    if (opt_.max_context < 16) throw std::runtime_error("the context must be at least 16 tokens");
    if (opt_.prompt_batch < 1 || opt_.prompt_batch > 4096)
        throw std::runtime_error("a prompt batch is 1 to 4096 tokens");
    if (opt_.stage_mib < 0) throw std::runtime_error("the staging buffer must be at least 1 MiB (0: the default)");
    if (opt_.stage_ahead < 0) throw std::runtime_error("the batch size to stage ahead from cannot be negative");
    if (opt_.expert_swaps < -1 || opt_.expert_swaps > 65536)
        throw std::runtime_error("--expert-swaps: -1 (derived: every resident slot) or 0..65536 experts on their "
                                 "way into the cache at a time; 0 keeps the cache as loaded");
    if (opt_.window < 0 || opt_.window > 8)
        throw std::runtime_error("a window is 1 to 8 tokens, or 0 for the model's own");
    if (opt_.lock_experts && opt_.ram_experts_mib >= 0)
        throw std::runtime_error("--lock-experts locks every expert outside VRAM in RAM, so it does not go with "
                                 "--ram-experts-mib");
    if (opt_.tail_skip < 0) throw std::runtime_error("--tail-skip (HYPER_ROUTE_TAIL_SKIP) cannot be negative");
    if (!(opt_.skip_weight >= 0.f && opt_.skip_weight < 1.f))
        throw std::runtime_error("--skip-weight is a share of a token's experts' weight: 0 (off) up to below 1");
    if (!(opt_.cache_bias >= 0.f && opt_.cache_bias <= 16.f))
        throw std::runtime_error("--cache-bias is added to a router score: 0 (off) up to 16");
    if (opt_.dump || std::min(opt_.prompt_batch, opt_.max_context) == 1) opt_.window = 1;
    stage_ab_ = stage_ab_enabled();   // the staging path's control arm, read once here and not on the hot path
    const char* stream_stage = std::getenv("HYPER_STREAM_STAGE");
    const bool requested_stream_stage = stream_stage && std::atoi(stream_stage) == 1;
    stream_stage_ = requested_stream_stage && stage_copy_streaming_available();
    if (requested_stream_stage)
        std::fprintf(stderr, "hyper: HYPER_STREAM_STAGE: %s\n",
                     stream_stage_ ? "streaming CPU stores for expert staging" : "unsupported CPU build; stock copies");
    gg_ = std::make_unique<Shards>(opt_.model);
    // The first load of a Windows session pays for what every later load finds warm: the 16-23 GiB file opened and
    // its pages faulted in, the CUDA driver's context, and cuBLAS.  These lines name which one takes the time, so a
    // slow first start is a measured step and not a guess.
    std::fprintf(stderr, "hyper: load: model file opened in %.1f s\n", since());
    // The engine reads rope.freq_base only: a file that scales its rotary for a longer context is loaded unscaled.
    const MetaValue* rope_type = meta_in(*gg_, "rope.scaling.type");
    if ((rope_type && !(rope_type->type == MetaType::STRING && rope_type->s == "none")) ||
        meta_in(*gg_, "rope.scaling.factor") || meta_in(*gg_, "rope.scaling.original_context_length"))
        std::fprintf(stderr, "hyper: %s carries rope.scaling.type/factor/original_context_length; this engine ignores "
                             "rope scaling, so the model may degrade past its trained context\n", opt_.model.c_str());
    if (!opt_.draft_model.empty() && opt_.draft && opt_.window != 1) dg_ = std::make_unique<Shards>(opt_.draft_model);
    // q4_0 is the format this fork tests and ships.  No --kv means it.
    if (!opt_.kv_given && opt_.kv_format == KvFmt::kQ4_0) {
        const MetaValue* arch = gg_->get("general.architecture");
        const std::string name = arch ? arch->s : std::string();
        if (arch_runs(name))
            std::fprintf(stderr, "hyper: --kv not given, using q4_0, the tested cache format\n");
    }
    if (opt_.kv_rotate)
        std::fprintf(stderr, "hyper: --kv-rotate: every KV head is held in the orthonormal Hadamard basis\n");
    load_geometry();
    if (block_ != dg_.get()) dg_.reset();
    hi_ = end_ < 0 ? n_layer_ : end_;

    // HYPER_STAGED_TILES=8,16,32: a prompt batch's staged experts go to llama.cpp's MMQ in size classes, the
    // experts of up to 8 rows in one launch, up to 16 in the next, up to 32 in the next, the rest in the last.  One
    // launch takes its tile width from its largest expert, and a tile computes that many columns whatever rows
    // are in them: with the median staged expert at 15 rows, a 64-column tile is 43% full.  The numbers are
    // ascending row counts.  The results are one launch's to the bit, except where llama.cpp's MMQ uses stream-k
    // (Mmq::split_exact()), which adds a row's partial sums in an order set by the launch's tile count.
    if (const char* v = std::getenv("HYPER_STAGED_TILES"); v && *v) {
        std::vector<int> t;
        bool ok = true;
        for (const char* p = v; *p && ok;) {
            char* end = nullptr;
            const long x = std::strtol(p, &end, 10);
            ok = end != p && x > 0 && x < 100000 && (t.empty() || x > t.back()) && (*end == ',' || !*end) &&
                 (int) t.size() < kMaxStagedTiles - 1;
            t.push_back((int) x);
            p = *end ? end + 1 : end;
        }
        if (ok) {
            staged_tiles_ = t;
        } else {
            std::fprintf(stderr, "hyper: HYPER_STAGED_TILES=%s is not ascending row counts a comma apart: "
                                 "ignored\n", v);
        }
    }
    // HYPER_FREEZE_EXPERTS=1: an answer's experts are the cache's as it was at the request's first token.  The
    // split between the card's experts and the CPU's (moe()) decides a layer's sums to the last bit - the two
    // paths add in different orders - so a greedy answer is a function of the request alone only while the split
    // is.  A freeze holds it still from the request's first token to its last: the followers' uploads are still
    // made and still arrive, but their slots are claimed only between requests, where nothing reads the cache.
    // What it costs: an expert the answer keeps using but that arrived after its first token is computed on the
    // CPU instead (the cache holds it, but the split is the first token's).  What it buys: greedy answers that
    // repeat bit for bit, which is what a test, a benchmark of quality or a comparison with another engine needs.
    freeze_experts_ = freeze_experts_asked_ = std::getenv("HYPER_FREEZE_EXPERTS") != nullptr;
    if (freeze_experts_)
        std::fprintf(stderr, "hyper: the experts' split is frozen for the engine's whole run "
                             "(HYPER_FREEZE_EXPERTS): greedy answers are a function of the request alone, "
                             "and the only cache change after load is the serve VRAM resize\n");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate");
    st_ = st;
    for (void*& row : ev_row_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        row = ev;
    }
    ev_ = ev_row_[0];
    blas_ = blas_create(st_);
    std::fprintf(stderr, "hyper: load: CUDA and cuBLAS ready in %.1f s\n", since());
    // The card maps VRAM onto reserved addresses a piece at a time: the attention caches grow with the sequence,
    // and the expert cache has what a short one leaves (cover()).  With --kv-whole the attention caches are one
    // allocation each (kv_alloc()) and the expert cache still gives VRAM to other programs and takes it back
    // (mind_vram()): refilled in one allocation instead, it only ever got smaller.
    ck(cudaGetDevice(&device_), "cudaGetDevice");
    CUdevice dev = 0;
    int vmm = 0;
    if (cuDeviceGet(&dev, device_) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS && vmm) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        vmm_ = cuMemGetAllocationGranularity(&grain_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS &&
               grain_ > 0;
    }
    pool_on_ = opt_.vram_pool && vmm_ && opt_.kv_grow;
    if (opt_.vram_pool && !pool_on_)
        std::fprintf(stderr, "hyper: --vram-pool needs VMM and growing attention caches: off\n");
    if (pool_on_) pg_ = up_to(size_t(2) << 20, grain_);
    // HYPER_SPLIT_MOE=1: a bounded share of a decode call's misses is staged to VRAM and computed on the card
    // beside the CPU's (moe()).  Read once, as HYPER_FATTN_Q4 is; unset or any other value is the path without the
    // lane.  Off under the RAM pool, which owns the miss path, and when the card's experts are off.
    split_moe_ = split_moe_env() && opt_.gpu_experts && opt_.ram_experts_mib < 0;
    if (split_moe_)
        std::fprintf(stderr, "hyper: HYPER_SPLIT_MOE=1: up to %.0f%% of a decode call's experts outside VRAM "
                             "on the card\n", (double) split_share_ * 100.0);


    // the token table stays in the file, a row a token, and embed() reads a row in whatever type it has
    const TensorInfo* te = gg_->find("token_embd.weight");
    const ggml_type_traits* tt = te ? ggml_get_type_traits((ggml_type) te->type) : nullptr;
    if (!te || te->shape.size() != 2 || (int64_t) te->shape[0] != n_embd_ || (int64_t) te->shape[1] != n_vocab_ ||
        !tt || tt->blck_size <= 0 || n_embd_ % tt->blck_size != 0 || (te->type != kTypeF32 && !tt->to_float))
        throw std::runtime_error("token_embd.weight must be [" + std::to_string(n_embd_) + ", " +
                                 std::to_string(n_vocab_) + "] in a type ggml converts to floats, it is " +
                                 (te ? shape_of(*te) : "missing"));
    tok_row_ = gg_->payload(*te) / (size_t) n_vocab_;
    tok_type_ = te->type;
    tok_embd_ = gg_->data(*te);

    // twice: the first pass adds up the arena, the second fills it
    for (int pass = 0; pass < 2; ++pass) {
        const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
        layers_.assign((size_t) n_all, Layer{});
        n_moe_ = 0;
        dense_at_ = 0;
        begin_pass();
        for (int il = 0; il < n_all; ++il) {
            if (runs(il)) load_layer(il);
            // The lab's load screen reads this line. Pass 0 only sizes the
            // arena, so the weights' own progress is pass 1 over the layers.
            if (pass == 1 && (il + 1 == n_all || ((il + 1) * 10) / n_all != (il * 10) / n_all))
                std::fprintf(stderr, "hyper: load: %d%% (weights)\n", ((il + 1) * 10 / n_all) * 10);
        }
        if (hi_ == n_layer_) {
            const char* norm_name = output_norm_name();
            const TensorInfo* norm = gg_->find(norm_name);
            if (const Names* a = norm ? nullptr : tensor_alias(norm_name))
                for (const char* other : a->other)
                    if (other && !norm) norm = gg_->find(other);
            out_norm_ = upload(norm, norm_name, output_norm_width(), 1, kF32);
            // a file without an output matrix ties the output to the token table
            const TensorInfo* head = gg_->find("output.weight");
            output_ = upload(head ? head : gg_->find("token_embd.weight"), "output.weight", n_embd_, n_vocab_,
                             kAnyMat);
        }
        if (draft_) load_drafter();
        if (pass == 0) {
            dense_bytes_ = dense_at_;
            dense_ = (uint8_t*) dmalloc(dense_bytes_ + 256, "the dense weights");
            zero_vram(dense_, dense_bytes_ + 256);   // between the tensors: kTail
        }
    }
    std::fprintf(stderr, "hyper: load: weights mapped in %.1f s\n", since());
    fill_cold_weight();   // the rating's per-layer visit count, once, before any ordering reads it

    // A guess needs the recurrent layers' state as it was before it.  The window scratch keeps at most kSnapPlaces
    // records whatever --window is (window_budget.hpp), so a longer window costs no more VRAM than four.  The
    // default is still four for a model whose every guess keeps a copy: that is a decode-speed choice now, not a
    // VRAM one.  A model without such layers pays nothing for a longer one.  The layers are counted by now.
    if (opt_.window == 0) opt_.window = 8;   // IF-5: snaps_spread() was true here (window 8 forever)
    opt_.window = std::min({opt_.window, opt_.prompt_batch, opt_.max_context});
    // A model that guesses its own block runs every layer for it, so on one card.  Off unless HYPER_BLOCK_GUESS=1:
    // a call of a few tokens costs about as much more as it has tokens, each with experts of its own, and the block is
    // one more such call a round.  With every expert on an RTX PRO 6000 Clover wrote 157 tokens/s after a 30K prompt
    // with its blocks and 204 without, and the policy asked for few (docs/BACKENDS.md).
    const char* bg = std::getenv("HYPER_BLOCK_GUESS");
    block_guess_ = bg && std::atoi(bg) == 1 && !draft_ && opt_.draft && opt_.window > 1 && block_mask() >= 0 &&
                   !split_;
    if (block_guess_) std::fprintf(stderr, "hyper: HYPER_BLOCK_GUESS: the model guesses its own blocks\n");
    alloc();
    std::fprintf(stderr, "hyper: load: caches in %.1f s\n", since());
    // The partner memory, once the layer shape is known.  A model too large for the fixed table leaves it empty, and
    // the partner term is zero; the rating still runs on hot and used.
    {
        uint16_t counts[ExpertHint::kMaxLayers];
        const int nl = std::min<int>((int) layers_.size(), ExpertHint::kMaxLayers);
        for (int l = 0; l < nl; ++l) counts[l] = layers_[(size_t) l].moe ? (uint16_t) n_expert_ : 0;
        hint_.init(nl, counts);
        // A model above the table's cap leaves it empty: no partner share, so the policy's prediction term is zero
        // and --expert-stage-mib has no candidate.  Say so once, rather than let a stage arm look inert.
        int hint_total = 0;
        for (int l = 0; l < nl; ++l) hint_total += (int) counts[l];
        if (hint_.layers() == 0 && hint_total > 0)
            std::fprintf(stderr,
                         "hyper: partner table: %d experts in %d layers is above the %d it holds; co-activation "
                         "prediction and expert staging are off for this model\n",
                         hint_total, nl, ExpertHint::kMaxExpertsTotal);
    }
    // The profile: format 2 carries the task rating (hot) and the lifetime rating (used); version 1 carries the counts
    // only and loads as used with hot 0.  A format 2 file whose identity is another model is refused, cold start.
    // Start from nothing every load: a reused Engine must never carry another model's seeds into this one.
    profile_state_ = 0;
    profile_saved_ = 0;
    prior_.clear();
    recent_.clear();
    if (!opt_.profile.empty()) {
        std::error_code ec;
        if (!std::filesystem::exists(opt_.profile, ec)) {
            profile_state_ = 0;   // no file
        } else {
            ProfileId want;
            want.bytes = gg_->bytes();
            want.arch = family_log_ ? family_log_ : "";
            want.layer = n_moe_;
            want.expert = n_expert_;
            want.routed = n_used_;
            want.sample = model_sample(gg_->views(), want.bytes);
            bool match = false, records_ok = false;
            int64_t saved = 0;
            ProfileId seen;
            if (read_profile2(opt_.profile, want, (int) layers_.size(), n_expert_, prior_, recent_, match, saved, seen,
                              records_ok)) {
                profile_saved_ = saved;
                if (!records_ok) {   // a version 2 header with no usable records
                    profile_state_ = 3;
                    prior_.clear();
                    recent_.clear();
                } else if (match) {
                    profile_state_ = 1;
                } else {
                    profile_state_ = 2;   // another build's: never seed from it
                    prior_.clear();
                    recent_.clear();
                }
            } else {
                // version 1 ("layer expert count"): it loads as used with hot 0, and upgrades on the next save.
                read_profile(opt_.profile, (int) layers_.size(), n_expert_, prior_);
                const bool any = std::any_of(prior_.begin(), prior_.end(), [](int64_t v) { return v > 0; });
                profile_state_ = any ? 1 : 3;
                if (!any) {
                    prior_.clear();
                    recent_.clear();
                }
            }
        }
    }
    // Seed recent_ (hot) from the profile so the load order, the warm and the hold follow the last task; start_swaps()
    // keeps a sized recent_ instead of zeroing it.
    std::fprintf(stderr, "hyper: load: profile read in %.1f s\n", since());
    {
        const size_t ne_all = layers_.size() * (size_t) n_expert_;
        if (recent_.size() != ne_all) recent_.assign(ne_all, 0.f);
    }
    warm_on_load_ = true;
    fill_expert_cache();
    std::fprintf(stderr, "hyper: load: expert cache in %.1f s\n", since());
    ensure_stage();
    // The weights and the expert cache are written on st_ now (h2d(), zero_vram()): the load is not over until
    // those are done, so that everything after it - a read of what the cache holds, the first request's cover()
    // mapping the attention caches - finds what it expects.
    ck(cudaStreamSynchronize(cs(st_)), "the load");
    // The card has the dense weights now, and the CPU does not read them again.
    for (const auto& [p, n] : uploaded_) core::drop_pages(p, n);
    uploaded_ = {};
    // The Heat Map starts from the cache as the load left it, not from the file of the last session.
    write_live_heat();
    // A card of a split that has less free beside its layers than the reserve it keeps by default runs out of VRAM
    // in a later request, where one card alone can do nothing else.  It may be that another program held VRAM when
    // the split was made.  A larger reserve asked for (--vram-reserve-mib) only leaves the card without experts.
    if (split_ && !exp_) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const int need = default_reserve_mib(total_b, ram_tight_);
        if (free_b <= (size_t(need) << 20))
            throw std::runtime_error("layers " + std::to_string(lo_) + " to " + std::to_string(hi_ - 1) + " leave " +
                                     std::to_string(free_b >> 20) + " MiB of VRAM free, less than the " +
                                     std::to_string(need) + " MiB the card needs beside them: give it fewer layers "
                                     "(--layer-split), or free VRAM another program holds");
    }
    // A card that holds every expert has VRAM to spare, and the attention caches take the whole context's rows
    // there now when they fit: VRAM left free is what another program takes, and the caches would then grow out of
    // the expert cache (cover()), which does not get it back when that program ends.  A piece of the expert cache
    // (kArenaPiece) is the margin, so that cover() cuts nothing.
    if (!kv_.empty() && all_cached()) {
        size_t more = 0;
        for (const Kv& k : kv_) more += k.reserved - k.mapped;
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) more += k.reserved - k.mapped;
        if ((int64_t) ((more + kArenaPiece) >> 20) + reserve_mib_ <= vram_free_mib()) {
            for (int s = sequences() - 1; s >= 0; --s) {   // ends with the first one bound
                if (s != bound_) {
                    park_bound();
                    take_bound(s);
                }
                cover(opt_.max_context);
            }
        }
    }
    const int threads = opt_.threads > 0 ? opt_.threads : default_threads();
    mind_memory();
    // The card's expert set is final now (mind_memory() grows the cache): warm the RAM side, the experts it does not
    // hold, and only those.  The thread is joined below, before READY.
    start_warm(false);
    // the routed experts in the mapped files, and of them the ones the CPU reads through the mapping: those the
    // card does not have, as many as Options::ram_experts_mib keeps
    std::vector<std::pair<const uint8_t*, size_t>> spans;
    const auto to = [](auto& v) { return [&v](const uint8_t* p, size_t n) { v.emplace_back(p, n); }; };
    outside_bytes_ = 0;
    for (const Layer& L : layers_)
        if (L.moe)
            expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e]; },
                        [&](const uint8_t*, size_t n) { outside_bytes_ += n; });
    // Options::ram_experts_mib below -1, the default: every expert outside VRAM in RAM when they fit in what is free,
    // with kRamHeadroom left for the rest of the process; else a budget of what is free less that.  Through the
    // mapping, experts that do not fit are read back a fault at a time: on the lab's machine held to 12 GB, Qwen3.6
    // UD-Q3_K_M wrote 51, 73 and 99 tokens/s (a chat, after a 24,000-token prompt, a chat again) with every expert
    // mapped and 61, 88 and 120 with a budget of 6 GiB.
    // The default is the whole file mapped: VRAM takes the experts that fit,
    // and the CPU reads the rest through the mapping. No second buffer, no
    // copy of the experts in RAM. --ram-experts-mib still asks for a pool when
    // the user wants one explicitly.
    if (opt_.ram_experts_mib >= 0) {
        // each size of slot takes the share of the budget its experts outside VRAM have of all of those
        pool_size_of_.assign(layers_.size(), 0);
        std::vector<size_t> outside;   // by size
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t b = (L.gu2() + L.d_bytes + 63) / 64 * 64;
            size_t c = 0;
            while (c < pool_sizes_.size() && pool_sizes_[c].bytes != b) ++c;
            if (c == pool_sizes_.size()) {
                pool_sizes_.push_back({b, 0, 0, 0, 0});
                outside.push_back(0);
            }
            pool_size_of_[il] = (uint8_t) c;
            for (int e = 0; e < n_expert_; ++e) outside[c] += L.slot[(size_t) e] ? 0 : b;
        }
        const size_t want = ((size_t) opt_.ram_experts_mib << 20) / 4;   // a quarter of the budget; kept_ has the rest
        size_t all = 0, slots = 0;
        for (size_t b : outside) all += b;
        for (size_t c = 0; c < pool_sizes_.size(); ++c) {
            // a call's experts are of one layer, so one size; one that finds every slot of its size held by this
            // call and the next goes through the mapping (pool_take())
            PoolSize& z = pool_sizes_[c];
            const double part = all ? (double) outside[c] / (double) all : 0.0;
            z.n = std::max<size_t>((size_t) ((double) want * part) / z.bytes, 64);
            const size_t turn = std::min(z.n, (size_t) 2 * kCpuRows * kMaxUsed);   // a call's and the next one's
            z.prot_max = z.n - std::max(turn, z.n / 4);
            z.first = slots;
            z.at = pool_bytes_;
            slots += z.n;
            pool_bytes_ += z.n * z.bytes;
        }
        pool_.reset(new uint8_t[pool_bytes_]);
        pool_of_.assign(layers_.size() * (size_t) n_expert_, -1);
        pool_who_.assign(slots, -1);
        pool_tick_.assign(slots, 0);
        pool_ref_.assign(slots, 0);
        pool_prot_.assign(slots, 0);
        pool_pin_.assign(slots, 0);
        prompt_use_.assign(layers_.size() * (size_t) n_expert_, 0.f);
        pool_pending_.reset(new std::atomic<int>[slots]);
        pool_failed_.reset(new std::atomic<uint8_t>[slots]);
        for (size_t v = 0; v < slots; ++v) pool_pending_[v].store(0), pool_failed_[v].store(0);
        // 8: on the laptop 4 left a call waiting for its reads 8% longer; 12 were no better than 8
        for (int t = 0; t < 8; ++t) pool_threads_.emplace_back([this] { pool_loop(); });
        pool_state_.reset(new std::atomic<uint8_t>[slots]);
        for (size_t s = 0; s < slots; ++s) pool_state_[s].store(0);
        // the next layer's top 8: the best of 0, 8, 12 and 16, and of 8 with the layer after's top 8 as well
        prefetch_k_ = 8;
        const size_t part = 16 * (size_t) n_expert_;   // a part's rows: up to 16
        ahead_dev_ = (float*) dmalloc(8 * part * sizeof(float), "scratch");
        h_ahead_ = (float*) hmalloc(8 * part * sizeof(float), "pinned memory");
    }
    const std::vector<uint8_t> keep = ram_keep();
    if (opt_.ram_experts_mib >= 0) {
        kept_ = keep;
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
    }
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        expert_bytes(L, 0, n_expert_, to(spans));
    }
    if (!workers_) {   // a later card's engine has the first one's
        if (opt_.stay_near) {   // before any thread that reads the experts is started
            std::vector<std::string> files = gg_->paths();
            if (dg_) files.insert(files.end(), dg_->paths().begin(), dg_->paths().end());
            node_ = stay_near(spans, files, threads, node_share_);
        }
        workers_ = std::make_shared<Workers>(threads);
    }
    route_tmp_.assign((size_t) workers_->threads() * 2 * n_expert_, 0.f);
    if (opt_.cache_bias > 0.f) bias_rl_.assign((size_t) n_expert_, 0.f);
    start_swaps();
    reset();
    std::vector<std::pair<int, int>> outside;
    if (opt_.lock_experts) {
        locked_.assign(layers_.size() * (size_t) n_expert_, 0);
        for (size_t il = 0; il < layers_.size(); ++il)
            for (int e = 0; layers_[il].moe && e < n_expert_; ++e)
                if (!layers_[il].slot[(size_t) e]) outside.emplace_back((int) il, e);
    }
    // nothing is read from the files when every expert is in VRAM
    if (warm_thread_.joinable()) {
        warm_thread_.join();
        warm_on_load_ = false;
        const double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_started_).count();
        std::fprintf(stderr, "hyper: load: 100%% (warm)\n");
        std::fprintf(stderr, "hyper: load: %.1f GiB warm in %.1f s\n", (double) warm_.total / (1 << 30), ws);
        warm_spans_.clear();
        if (!outside.empty()) lock_outside(outside, " (--lock-experts)");
        else hold_experts();
    } else if (!all_cached()) {
        // No thread ran (the card had no room to fill, or a resize): read the
        // same chosen set on this thread. One copy, the file's own pages.
        start_warm(true);
        if (!warm_spans_.empty()) {
            std::fprintf(stderr, "hyper: load: 100%% (warm)\n");
            std::fprintf(stderr, "hyper: load: %.1f GiB warm in %.1f s\n", (double) warm_.total / (1 << 30),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_started_).count());
            warm_spans_.clear();
        }
        if (!outside.empty()) lock_outside(outside, " (--lock-experts)");
        else hold_experts();
    } else {
        hold_experts();
    }
    warm_on_load_ = false;
    refresh_scores();
    refresh_partners();
    report_rating();
    // HYPER_PREFETCH=1: with no RAM pool, moe_router() also scores the next MoE layer's router, and a thread of
    // the engine's reads that layer's likeliest experts through the file cache while this layer is computed. The
    // CPU's read of them then finds the pages warm. No slot, no lock, no copy kept: the thread holds one buffer
    // and drops it. Unset, prefetch_k_ stays 0 and none of this runs.
    if (!pool_ && !all_cached() && prefetch_wanted() && !pre_ready_) {
        prefetch_k_ = 4;                              // the next layer's best four experts of each token
        const size_t part = 16 * (size_t) n_expert_;  // a part's rows: up to 16
        ahead_dev_ = (float*) dmalloc(8 * part * sizeof(float), "scratch");
        h_ahead_ = (float*) hmalloc(8 * part * sizeof(float), "pinned memory");
        pre_warmed_.assign(layers_.size() * (size_t) n_expert_, 0);
        // read_file() reads through the view it is given: the files' bytes, as read_file() has them for a pool
        views_.clear();
        for (const Shards* sh : {gg_.get(), dg_.get()}) {
            if (!sh) continue;
            const auto v = sh->views();
            for (size_t i = 0; i < v.size(); ++i)
                if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
        }
        pre_quit_ = false;   // a prior load() left it true when it stopped that load's thread
        pre_thread_ = std::thread([this] { prefetch_loop(); });
        pre_ready_ = true;
    }
}

void Engine::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", n_embd_, 1, kF32);
    // without a norm of its own, the block's output goes through the model's
    d_head_ = tensor(n_layer_, "nextn.shared_head_norm.weight")
                  ? part("nextn.shared_head_norm.weight", n_embd_, 1, kF32)
                  : out_norm_;
}


}  // namespace hyper
