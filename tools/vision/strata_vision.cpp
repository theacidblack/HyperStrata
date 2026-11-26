// tools/vision/strata_vision.cpp - the image half of Strata's multimodal path.
//
// Turns an image into the embeddings the text model reads in place of its <|image_pad|> tokens, with llama.cpp's
// clip library and the model's mmproj file (vision encoder + projector).  The engine does the rest: it places the
// rows at the image's pad tokens and gives them their 2-D M-RoPE positions (see --serve GENI in generate.cpp, and
// src/hyper/main.cpp for the models hyper runs).
//
//   strata-vision --mmproj <mmproj.gguf> [--threads N] [--max-tokens N] [--min-tokens N]
//                 [--flash-attn on|off|auto] [--model <path>] [--no-model] [--image-pad N] [--gpu]
// Flash attention defaults to auto, and to off on the CPU when ggml is built with AVX-512 (see main).
//
// The text model is never opened.  mtmd_init_from_file() wants it for three things only: a vocab for the marker's
// <|vision_start|>/<|vision_end|> text, the decoder's rope type for the grid, and a width check - and llama.cpp's
// llama-arch.cpp knows only `qwen35moe` of the five architectures hyper runs (no `clover_moe`, `flint`, `inkling2`
// or `inkling2_loop`), so a vocab-only load fails before the encoder is even reached.  This tool calls clip
// directly instead, at the same pinned llama.cpp: the mmproj carries the encoder, the projector and its
// image_size/patch_size, so the grid and the rows come from the projector alone.
// "--model" and "--no-model" are accepted and ignored; "--gpu" is accepted but the encoder always runs on the CPU,
// in RAM (owner rule), and says so once.
//
// Resident: prints "READY <n_embd>", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   QUIT
// The output file is one record  int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then float32
// [n_tokens][n_embd], row i at grid position (x = i % nx, y = i / nx), in prompt order.
#include "clip.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd-image.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <array>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

// "ENC <image> <out>": paths may contain spaces, so the image path ends at the last " " before the output path;
// the server always writes paths without spaces, but a user calling the tool by hand might not
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

// The image preprocessor for this projector, the same choice mtmd's init_vision() makes (mtmd.cpp:627-915) minus the
// tokens it would look up in the text vocab.  A null result is a projector whose picture layout this tool does not
// know, and the caller answers ERR.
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
        case PROJECTOR_TYPE_INKLING2V:
            return std::make_unique<mtmd_image_preprocessor_inkling2v>(ctx);
        default:
            // HunyuanVL and DeepSeek4V need per-chunk token state (a BOI/EOI/newline position layout, leading pads)
            // that mtmd builds from the text model's tokenizer; DeepSeekOCR adds separator rows per tile.  Without a
            // text model they would write rows the engine cannot place, so they are named as unsupported instead.
            return nullptr;
    }
}

// One picture is one batch of one entry for every projector hyper's models use.  A projector that cuts a picture
// into an overview plus tiles puts those in preproc.entries with grid_x/grid_y set (mtmd-image.cpp:488-500), and mtmd
// turns each tile into its own chunk whose decoder positions this tool has no access to without a text model; the
// engine needs one record and one pad run per tile, so such a picture is refused rather than written wrong.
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
    if (preproc.has_overview()) {   // a picture smaller than the slice size: the overview is the whole picture
        batch.entries.push_back(preproc.overview);
        return true;
    }
    err = "the image could not be preprocessed";
    return false;
}

// Encode one prepared batch and report its row count and grid.  clip_n_output_tokens_x/y is what mtmd asks the
// projector for when the decoder uses M-RoPE (mtmd.cpp:1507-1515); a projector that answers n_tokens for x and 1
// for y counts its rows like text, and keeps a one-row grid.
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
        // a real 2-D grid that does not multiply out means the projector and the grid disagree: refuse, do not guess
        err = "the vision encoder reports " + std::to_string(n_all) + " tokens for a " + std::to_string(nx) +
              "x" + std::to_string(ny) + " grid";
        return false;
    }
    // clip_encode copies into a buffer the caller sizes (mtmd.cpp:1790): an empty one is skipped, not filled.
    embd.assign((size_t) n_all * (size_t) n_embd, 0.f);
    if (!clip_image_batch_encode(ctx, n_threads, &batch, embd)) { err = "the vision encoder failed"; return false; }
    return true;
}

bool encode_image(clip_ctx* ctx, int n_threads, int n_embd, const mtmd_image_preproc_out& preproc, std::vector<float>& embd,
                  int& n_tokens, int& nx, int& ny, std::string& err) {
    clip_image_f32_batch batch;
    if (!image_batch(preproc, batch, err)) return false;
    return encode_batch(ctx, n_threads, n_embd, batch, embd, n_tokens, nx, ny, err);
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model;
    bool gpu = false, no_model = false;
    int threads = 0, max_tokens = 0, min_tokens = 0, image_pad = -1;
    clip_flash_attn_type fa = CLIP_FLASH_ATTN_TYPE_AUTO;
    bool fa_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();                 // accepted for older configs, never opened
        else if (a == "--no-model") no_model = true;             // the config's word for the same thing
        else if (a == "--image-pad") image_pad = std::atoi(next().c_str());   // the engine's pad id; not needed here
        else if (a == "--gpu") gpu = true;                       // accepted; forced to the CPU below
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());   // clip image_min_tokens (#767)
        else if (a == "--flash-attn") {   // FA keeps K and V in FP16; off = the attention in FP32
            const std::string v = next();
            fa = v == "on" ? CLIP_FLASH_ATTN_TYPE_ENABLED
               : v == "off" ? CLIP_FLASH_ATTN_TYPE_DISABLED
                            : CLIP_FLASH_ATTN_TYPE_AUTO;
            fa_given = true;
        }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty()) {
        std::fprintf(stderr, "usage: strata-vision --mmproj <mmproj.gguf> [--threads N] [--max-tokens N] "
                             "[--min-tokens N] [--flash-attn on|off|auto] [--model <path>] [--no-model] "
                             "[--image-pad N] [--gpu]\n");
        return 2;
    }
    if (!model.empty())
        std::fprintf(stderr, "strata-vision: --model is ignored: the encoder does not open the text model\n");
    (void) no_model;
    (void) image_pad;   // the encoder writes rows; the engine places them at its own pad tokens
    if (gpu)
        std::fprintf(stderr, "strata-vision: --gpu is ignored: the encoder runs on the CPU, in RAM, always\n");
    // The GPU stays unseen: a CUDA build otherwise opens a context there (measured: 0.4-0.7 GB of VRAM, 150-260
    // expert slots less for the engine beside it).  Before anything reaches the CUDA runtime.
#ifdef _WIN32
    _putenv_s("CUDA_VISIBLE_DEVICES", "-1");
#else
    setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
#endif
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);   // this also sets clip's logger (mtmd-helper.cpp:62)
    llama_backend_init();

    const auto load_t0 = std::chrono::steady_clock::now();
#if !defined(_WIN32) && !defined(__APPLE__)   // macOS has no posix_fadvise
    // ask the OS for the projector file up front (128 KiB steps) so the loader's sequential reads find it cached;
    // STRATA_READ_AHEAD=0 turns it off, as in the engine
    if (const char* ra = std::getenv("STRATA_READ_AHEAD"); ra == nullptr || std::atoi(ra) != 0) {
        const int fd = open(mmproj.c_str(), O_RDONLY);
        if (fd >= 0) {
            const off_t n = lseek(fd, 0, SEEK_END);
            for (off_t at = 0; at < n; at += (off_t) (128 << 10))
                (void) posix_fadvise(fd, at, std::min<off_t>((off_t) (128 << 10), n - at), POSIX_FADV_WILLNEED);
            close(fd);
        }
    }
#endif
    clip_context_params cp = {};
    cp.use_gpu = false;
    cp.warmup = false;   // the warm-up below is the one that proves the encoder
    // On the CPU "auto" turns flash attention on.  ggml's fast (tiled) CPU kernel for it needs the head size, 72 in
    // this encoder, to be a multiple of the vector width: 8 floats with AVX2 (the release builds), 16 with AVX-512
    // (a build from source on a CPU that has it), where ggml falls back to a kernel that is several times slower and
    // accumulates in FP16.  A 1024x1024 picture on a Ryzen 7 7700X, 8 threads: AVX2 8-10 s with it, 14-15 s without;
    // AVX-512 44 s with it (26% off the FP32 attention's output), 13 s without.
    if (!fa_given && ggml_cpu_has_avx512()) fa = CLIP_FLASH_ATTN_TYPE_DISABLED;
    cp.flash_attn_type = fa;
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    if (min_tokens > 0) cp.image_min_tokens = min_tokens;
    clip_init_result res = clip_init(mmproj.c_str(), cp);
    clip_ctx* ctx = res.ctx_v;
    if (res.ctx_a) clip_free(res.ctx_a);            // an audio-only mmproj is not an image encoder
    if (res.ctx_gen_a) clip_free(res.ctx_gen_a);
    if (!ctx || !clip_has_vision_encoder(ctx)) {
        std::printf("ERR cannot load the vision encoder %s\n", mmproj.c_str());
        std::fflush(stdout);
        return 1;
    }
    std::fprintf(stderr, "strata-vision: model files loaded in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count());
    std::unique_ptr<mtmd_image_preprocessor> preproc = make_preprocessor(ctx);
    if (!preproc) {
        std::printf("ERR the vision encoder's projector has no image layout in this tool\n");
        std::fflush(stdout);
        return 1;
    }
    // the width comes from the projector: its output is the model's input, and a text-free path has no hparams to
    // read it from
    int n_embd = 0;
    {
        gguf_init_params gp{true, nullptr};
        gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int64_t k = gg ? gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        if (gg) gguf_free(gg);
    }
    if (n_embd <= 0) { std::printf("ERR the vision encoder has no projection_dim\n"); std::fflush(stdout); return 1; }
    std::fprintf(stderr, "strata-vision: on the CPU, %d threads\n", threads);
    // Warm up before READY so the first picture does not pay the first graph's setup, and so a broken encoder fails
    // here instead of on a request.  On the CPU there is no VRAM to reserve, so 512x512 (256 image tokens on Qwen)
    // proves the encode without the 6 s a 1,024-token picture costs.
    {
        const auto warm_t0 = std::chrono::steady_clock::now();
        const uint32_t side = 512;
        clip_image_u8 img;
        img.set_size({(int) side, (int) side}, false);
        img.cpy_buf(std::vector<uint8_t>((size_t) side * side * 3, (uint8_t) 128));
        const mtmd_image_preproc_out pre = preproc->preprocess(img);
        clip_image_f32_batch batch;
        std::vector<float> embd;
        std::string err;
        int n = 0, wx = 0, wy = 0;
        if (!image_batch(pre, batch, err)) {
            std::fprintf(stderr, "strata-vision: warm-up skipped: %s\n", err.c_str());
        } else if (!encode_batch(ctx, threads, n_embd, batch, embd, n, wx, wy, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            return 1;
        } else {
            std::fprintf(stderr, "strata-vision: warmed up at %d image tokens in %.1f s\n", n,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
        }
    }
    std::printf("READY %d\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img_path, out;
        if (!parse_enc(line, img_path, out)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        // the bitmap helper reads ctx only for audio and video (mtmd-helper.cpp:390-435); a picture is stb_image, and
        // an audio file is not an ENC input
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(nullptr, img_path.c_str(), false,
                                                                            mtmd_helper_init_opt_default());
        std::string err;
        clip_image_u8 img;
        if (bw.bitmap) {
            const size_t n_bytes = mtmd_bitmap_get_n_bytes(bw.bitmap);
            const unsigned char* data = mtmd_bitmap_get_data(bw.bitmap);
            img.set_size({(int) mtmd_bitmap_get_nx(bw.bitmap), (int) mtmd_bitmap_get_ny(bw.bitmap)}, false);
            img.cpy_buf(std::vector<uint8_t>(data, data + n_bytes));
        } else {
            err = "cannot read the image " + img_path;
        }
        std::vector<float> embd;
        int n = 0, nx = 0, ny = 0;
        if (err.empty()) {
            const mtmd_image_preproc_out pre = preproc->preprocess(img);
            encode_image(ctx, threads, n_embd, pre, embd, n, nx, ny, err);
        }
        if (err.empty() && (int) embd.size() != n * n_embd)
            err = "the encoder returned " + std::to_string(embd.size()) + " values, expected " +
                  std::to_string(n * n_embd);
        if (err.empty()) {
            // a wrong graph can still return the right count; a non-finite row is the cheap proof it did not
            size_t bad = 0;
            for (float v : embd) if (!std::isfinite(v)) ++bad;
            if (bad != 0)
                err = "the encoder returned " + std::to_string(bad) + " non-finite values";
        }
        if (err.empty()) {
            FILE* f = std::fopen(out.c_str(), "wb");
            if (!f) err = "cannot write " + out;
            if (f) {
                const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
                bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                          std::fwrite(embd.data(), sizeof(float), (size_t) n * n_embd, f) == (size_t) n * n_embd;
                std::fclose(f);
                if (!ok) err = "short write to " + out;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ok) std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
            }
        }
        if (!err.empty()) std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
        if (bw.bitmap) mtmd_bitmap_free(bw.bitmap);
        if (bw.video_ctx) mtmd_helper_video_free(bw.video_ctx);
    }
    clip_free(ctx);
    llama_backend_free();
    return 0;
}
