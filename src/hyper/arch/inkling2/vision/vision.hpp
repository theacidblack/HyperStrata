// src/hyper/arch/inkling2/vision/vision.hpp - the image encoder that can live inside hyper.exe.
//
// When the engine is built with STRATA_ENABLE_VISION, this wraps llama.cpp's mtmd/clip encoder and the
// model's mmproj file.  The encoder is always the CPU's, in RAM, as the separate strata-vision tool is.
// It turns one picture into the rows the text model reads in place of its <|image_pad|> tokens and
// writes the same SVE1 record the separate tool writes (tools/vision/strata_vision.cpp).
//
// A build without the encoder still compiles this file: the constructor refuses with one sentence, so
// --mmproj is reported in the engine's usual one-line style and nothing else changes.
#pragma once

#include <memory>
#include <string>

namespace strata::poly {

class VisionEncoder {
public:
    struct Result {
        int n_tokens = 0;
        int nx = 0;
        int ny = 0;
        double ms = 0.0;
    };

    /// Load `mmproj` for `arch`.  `projector` is the clip projector type the arch expects, read from
    /// vision_registry.hpp.  `model_embd` is the text model's embedding width: the projector's output
    /// must equal it.  Throws std::runtime_error with a precise sentence on a bad or mismatched file.
    VisionEncoder(const std::string& mmproj, const std::string& arch, const std::string& projector,
                  int model_embd, int threads);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    int n_embd() const;
    const std::string& projector() const;

    /// Encode one picture to `out` (one SVE1 record).  Returns "" on success, or the error's sentence.
    std::string encode(const std::string& image, const std::string& out, Result& result);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Whether this binary carries the encoder at all.
bool vision_compiled();

}  // namespace strata::poly
