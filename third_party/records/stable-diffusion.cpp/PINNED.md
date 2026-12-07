# stable-diffusion.cpp: pinned version

- Component: leejet/stable-diffusion.cpp (MIT, `third_party/licenses/stable-diffusion.cpp-MIT.txt`)
- Pinned commit: `2988060a4338a5dcd94721c964a8e87003c1ac8b` ("add TAEQI2.1 support for Qwen Image 2.1", #2123)
- Its ggml submodule: leejet/ggml at `d25b121ce1d6ae0c7e62ad080460d9fc1e46dd93`
- Fetch: `tools/image/qimage.py` downloads the archive of that commit and builds `sd-cli` for this PC's card.

## What we add to it

`patches/` holds Hyper's native Qwen-Image-2.1 DiT runner. `tools/image/sdcpp_native/apply.py`
copies the two files into a checkout at the pinned commit and makes two small edits:
`qi21-native.cu` into `ggml/src/ggml-cuda/` (compiled by the checkout's glob) and
`qwen_image_2_1_native.hpp` into `src/model/diffusion/`, then `model_builders.cpp` and
`CMakeLists.txt` pick the runner under `--model-args qwen_image_2_1_native=1`.

The stock runner stays the default. The patch is idempotent; a checkout at another commit is
refused by the marker check.

## Why

The stock runner reads the model's projections one graph at a time and keeps the whole DiT in
memory. The native runner keeps the GEMMs on the sd.cpp backend and calls four fused launchers
(norm+mod, QKV post, attention output, MLP) on the backend's own stream, which is the shape the
Qwen-Image-2.1 DiT was published in.

## What is not here

The checkout itself: `.gitignore` excludes fetched third-party trees. Only the record and the
adapted files are committed.
