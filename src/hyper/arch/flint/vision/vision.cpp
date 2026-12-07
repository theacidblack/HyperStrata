// src/hyper/arch/flint/vision/vision.cpp
//
// The encoder is the same llama.cpp clip path the separate strata-vision tool uses, with the same
// preprocessor choice and the same SVE1 output record.  It runs on the CPU in RAM: use_gpu is false,
// so clip never opens a CUDA context.

#include "vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(STRATA_ENABLE_VISION)

#include "clip.h"
#include "clip-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd-image.h"
#include "mtmd-helper.h"

namespace strata::poly {

namespace {

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

std::unique_ptr<mtmd_image_preprocessor> make_preprocessor(clip_ctx* ctx) {
    const clip_hparams& hp = *clip_get_hparams(ctx);
    switch (clip_get_projector_type(ctx)) {
        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_MLP_NORM:
        case PROJECTOR_TYPE_LDP:
        case PROJECTOR_TYPE_LDPV2:
        case PROJECTOR_TYPE_COGVLM:
        case PROJECTOR_TYPE_JANUS_PRO:
        case PROJECTOR_TYPE_GLM_EDGE:
            if (!hp.image_res_candidates.empty())
                return std::make_unique<mtmd_image_preprocessor_llava_uhd>(ctx);
            return std::make_unique<mtmd_image_preprocessor_fixed_size>(ctx);
        case PROJECTOR_TYPE_MINICPMV:
            return std::make_unique<mtmd_image_preprocessor_llava_uhd>(ctx);
        case PROJECTOR_TYPE_MINICPMV4_6:
            return std::make_unique<mtmd_image_preprocessor_minicpmv>(ctx);
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_MIMOVL:
        case PROJECTOR_TYPE_MINIMAX_M3:
        case PROJECTOR_TYPE_KIMIVL:
        case PROJECTOR_TYPE_KIMIK25:
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_PHI4:
        case PROJECTOR_TYPE_DOTS_OCR:
        case PROJECTOR_TYPE_DOTS3NOTE_V:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_PADDLEOCR:
        case PROJECTOR_TYPE_GEMMA4V:
        case PROJECTOR_TYPE_GEMMA4UV:
        case PROJECTOR_TYPE_EXAONE4_5:
            return std::make_unique<mtmd_image_preprocessor_dyn_size>(ctx);
        case PROJECTOR_TYPE_YOUTUVL:
            return std::make_unique<mtmd_image_preprocessor_youtuvl>(ctx);
        case PROJECTOR_TYPE_YASA2:
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_GEMMA3NV:
        case PROJECTOR_TYPE_NEMOTRON_V2_VL:
            return std::make_unique<mtmd_image_preprocessor_fixed_size>(ctx);
        case PROJECTOR_TYPE_IDEFICS3:
            return std::make_unique<mtmd_image_preprocessor_idefics3>(ctx);
        case PROJECTOR_TYPE_INTERNVL:
            return std::make_unique<mtmd_image_preprocessor_internvl>(ctx);
        case PROJECTOR_TYPE_LLAMA4:
            return std::make_unique<mtmd_image_preprocessor_llava_uhd>(ctx);
        case PROJECTOR_TYPE_STEP3VL:
            return std::make_unique<mtmd_image_preprocessor_step3vl>(ctx);
        case PROJECTOR_TYPE_LIGHTONOCR:
            return std::make_unique<mtmd_image_preprocessor_longest_edge>(ctx);
        case PROJECTOR_TYPE_LFM2:
            return std::make_unique<mtmd_image_preprocessor_lfm2>(ctx);
        case PROJECTOR_TYPE_GRANITE4_VISION:
            return std::make_unique<mtmd_image_preprocessor_granite>(ctx);
        case PROJECTOR_TYPE_MUSE_GLIMMER:
            return std::make_unique<mtmd_image_preprocessor_muse_glimmer>(ctx);
        default:
            return nullptr;
    }
}

bool image_batch(const mtmd_image_preproc_out& preproc, clip_image_f32_batch& batch, std::string& err) {
    if (!preproc.entries.empty()) {
        if ((preproc.grid_x > 0 && preproc.grid_y > 0) || preproc.has_overview()) {
            err = "the encoder splits this picture into tiles, a layout the text-free encoder cannot place";
            return false;
        }
        if (preproc.entries.size() != 1) {
            err = "the encoder made " + std::to_string(preproc.entries.size()) +
                  " images from one picture, a layout the text-free encoder cannot place";
            return false;
        }
        batch.entries = preproc.entries;
        return true;
    }
    if (preproc.has_overview()) {
        batch.entries.push_back(preproc.overview);
        return true;
    }
    err = "the image could not be preprocessed";
    return false;
}

bool encode_batch(clip_ctx* ctx, int n_threads, int n_embd, clip_image_f32_batch& batch, std::vector<float>& embd,
                  int& n_tokens, int& nx, int& ny, std::string& err) {
    const clip_image_f32* img = &batch.entries[0];
    const int n_all = clip_n_output_tokens(ctx, img);
    n_tokens = n_all;
    nx = clip_n_output_tokens_x(ctx, img);
    ny = clip_n_output_tokens_y(ctx, img);
    if (n_all <= 0) { err = "the vision encoder reports no image tokens"; return false; }
    if (nx <= 0 || ny <= 0) { nx = n_all; ny = 1; }
    else if (nx * ny != n_all) {
        err = "the vision encoder reports " + std::to_string(n_all) + " tokens for a " + std::to_string(nx) +
              "x" + std::to_string(ny) + " grid";
        return false;
    }
    embd.assign((size_t) n_all * (size_t) n_embd, 0.f);
    if (!clip_image_batch_encode(ctx, n_threads, &batch, embd)) { err = "the vision encoder failed"; return false; }
    return true;
}

bool encode_image(clip_ctx* ctx, int n_threads, int n_embd, const mtmd_image_preproc_out& preproc,
                  std::vector<float>& embd, int& n_tokens, int& nx, int& ny, std::string& err) {
    clip_image_f32_batch batch;
    if (!image_batch(preproc, batch, err)) return false;
    return encode_batch(ctx, n_threads, n_embd, batch, embd, n_tokens, nx, ny, err);
}

}  // namespace

struct VisionEncoder::Impl {
    clip_ctx* ctx = nullptr;
    std::unique_ptr<mtmd_image_preprocessor> preproc;
    int n_embd = 0;
    int threads = 0;
    std::string projector;

    ~Impl() { if (ctx) clip_free(ctx); }
};

VisionEncoder::VisionEncoder(const std::string& mmproj, const std::string& arch, const std::string& projector,
                             int model_embd, int threads) {
    impl_ = std::make_unique<Impl>();
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    impl_->threads = threads;
    // The text model is not opened: clip is called directly, as strata-vision does, because llama.cpp's
    // mtmd init wants a text vocabulary this engine's arches do not all have.
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    llama_backend_init();

    clip_context_params cp = {};
    cp.use_gpu = false;   // owner rule: the image encoder runs on the CPU, in RAM, never on the GPU
    cp.warmup = false;    // the one warm-up below is the proof
    if (ggml_cpu_has_avx512()) cp.flash_attn_type = CLIP_FLASH_ATTN_TYPE_DISABLED;
    clip_init_result res = clip_init(mmproj.c_str(), cp);
    impl_->ctx = res.ctx_v;
    if (res.ctx_a) clip_free(res.ctx_a);
    if (res.ctx_gen_a) clip_free(res.ctx_gen_a);
    if (!impl_->ctx || !clip_has_vision_encoder(impl_->ctx))
        throw std::runtime_error("cannot load the vision encoder " + mmproj + " for the '" + arch + "' architecture");

    const projector_type got = clip_get_projector_type(impl_->ctx);
    auto name = PROJECTOR_TYPE_NAMES.find(got);
    impl_->projector = name == PROJECTOR_TYPE_NAMES.end() ? "unknown" : name->second;
    if (!projector.empty() && impl_->projector != projector)
        throw std::runtime_error("the projector file is a '" + impl_->projector + "' encoder, but the '" + arch +
                                 "' architecture expects '" + projector + "'");

    int n_embd = 0;
    {
        gguf_init_params gp{true, nullptr};
        gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int64_t k = gg ? gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        if (gg) gguf_free(gg);
    }
    if (n_embd <= 0) throw std::runtime_error("the vision encoder has no projection_dim");
    if (model_embd > 0 && n_embd != model_embd)
        throw std::runtime_error("the projector writes " + std::to_string(n_embd) + " values a token, but the '" +
                                 arch + "' model reads " + std::to_string(model_embd));
    impl_->n_embd = n_embd;
    impl_->preproc = make_preprocessor(impl_->ctx);
    if (!impl_->preproc)
        throw std::runtime_error("the '" + impl_->projector + "' projector has no image layout in this engine");

    // Warm up before the first picture, so a broken encoder fails at load, not on a request.  512x512 is
    // 256 image tokens on Qwen, enough to prove the graph without a 1,024-token picture's cost.
    const uint32_t side = 512;
    clip_image_u8 img;
    img.set_size({(int) side, (int) side}, false);
    img.cpy_buf(std::vector<uint8_t>((size_t) side * side * 3, (uint8_t) 128));
    const mtmd_image_preproc_out pre = impl_->preproc->preprocess(img);
    clip_image_f32_batch batch;
    std::vector<float> embd;
    std::string err;
    int n = 0, wx = 0, wy = 0;
    if (!image_batch(pre, batch, err)) {
        std::fprintf(stderr, "hyper: vision warm-up skipped: %s\n", err.c_str());
    } else if (!encode_batch(impl_->ctx, threads, n_embd, batch, embd, n, wx, wy, err)) {
        throw std::runtime_error("the vision encoder failed its warm-up: " + err);
    }
}

VisionEncoder::~VisionEncoder() = default;

int VisionEncoder::n_embd() const { return impl_->n_embd; }
const std::string& VisionEncoder::projector() const { return impl_->projector; }

std::string VisionEncoder::encode(const std::string& image, const std::string& out, Result& result) {
    const auto t0 = std::chrono::steady_clock::now();
    mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(nullptr, image.c_str(), false,
                                                                        mtmd_helper_init_opt_default());
    std::string err;
    clip_image_u8 img;
    if (bw.bitmap) {
        const size_t n_bytes = mtmd_bitmap_get_n_bytes(bw.bitmap);
        const unsigned char* data = mtmd_bitmap_get_data(bw.bitmap);
        img.set_size({(int) mtmd_bitmap_get_nx(bw.bitmap), (int) mtmd_bitmap_get_ny(bw.bitmap)}, false);
        img.cpy_buf(std::vector<uint8_t>(data, data + n_bytes));
    } else {
        err = "cannot read the image " + image;
    }
    std::vector<float> embd;
    int n = 0, nx = 0, ny = 0;
    if (err.empty()) {
        const mtmd_image_preproc_out pre = impl_->preproc->preprocess(img);
        encode_image(impl_->ctx, impl_->threads, impl_->n_embd, pre, embd, n, nx, ny, err);
    }
    if (err.empty() && (int) embd.size() != n * impl_->n_embd)
        err = "the encoder returned " + std::to_string(embd.size()) + " values, expected " +
              std::to_string(n * impl_->n_embd);
    if (err.empty()) {
        size_t bad = 0;
        for (float v : embd) if (!std::isfinite(v)) ++bad;
        if (bad != 0) err = "the encoder returned " + std::to_string(bad) + " non-finite values";
    }
    if (err.empty()) {
        FILE* f = std::fopen(out.c_str(), "wb");
        if (!f) err = "cannot write " + out;
        if (f) {
            const int32_t hdr[5] = {0x31455653, n, nx, ny, impl_->n_embd};
            bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                      std::fwrite(embd.data(), sizeof(float), (size_t) n * impl_->n_embd, f) ==
                          (size_t) n * impl_->n_embd;
            std::fclose(f);
            if (!ok) err = "short write to " + out;
        }
    }
    if (bw.bitmap) mtmd_bitmap_free(bw.bitmap);
    if (bw.video_ctx) mtmd_helper_video_free(bw.video_ctx);
    result.n_tokens = n;
    result.nx = nx;
    result.ny = ny;
    result.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return err;
}

bool vision_compiled() { return true; }

}  // namespace strata::poly

#else  // !STRATA_ENABLE_VISION

namespace strata::poly {

struct VisionEncoder::Impl {};

VisionEncoder::VisionEncoder(const std::string&, const std::string& arch, const std::string&, int, int) {
    throw std::runtime_error("this hyper build has no image encoder; rebuild with STRATA_ENABLE_VISION=ON "
                             "to use --mmproj (the '" + arch + "' architecture accepts a projector)");
}
VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::n_embd() const { return 0; }
const std::string& VisionEncoder::projector() const { static const std::string none; return none; }
std::string VisionEncoder::encode(const std::string&, const std::string&, Result&) {
    return "this hyper build has no image encoder";
}
bool vision_compiled() { return false; }

}  // namespace strata::poly

#endif
