# tools/vision - strata-vision, the image encoder for Strata's multimodal path (optional).  Uses llama.cpp's mtmd
# library at the same pinned commit as the engine's ggml.  There is no llama.cpp copy in this repository, so point
# LLAMA_DIR at a checkout of the pinned commit:
#
#   cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=<llama.cpp checkout>
#         [-DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native]
#   cmake --build build-vision --target strata-vision
#
# The encoder is always native to the PC that builds it.  A portable build is never shipped, so the old
# STRATA_PORTABLE switch is forced OFF and an old script that still passes it has no effect.
cmake_minimum_required(VERSION 3.21)
project(strata_vision C CXX)

set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/llama.cpp" CACHE PATH "llama.cpp checkout")
# There is no llama.cpp copy in this repository, so the default lands on nothing.  Say what to pass instead of
# failing inside add_subdirectory with a path the reader cannot act on.
if(NOT EXISTS "${LLAMA_DIR}/CMakeLists.txt")
  message(FATAL_ERROR
    "strata-vision needs a llama.cpp checkout: configure with -DLLAMA_DIR=<path to llama.cpp> "
    "(the default '${LLAMA_DIR}' is not in this tree).")
endif()
option(STRATA_VISION_CUDA "run the vision encoder on the GPU (builds ggml-cuda)" OFF)
set(STRATA_PORTABLE OFF CACHE BOOL "always OFF: every build is native to this PC" FORCE)
mark_as_advanced(STRATA_PORTABLE)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
# The encoder reads pictures only, and it calls the bitmap helper without an mtmd context (there is no text model to
# build one from).  That helper reads the context only on its audio and video branches (mtmd-helper.cpp:390-435), so
# with video off a file stb_image cannot read is a clean error instead of a video fallback that wants the context.
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
# this PC's instruction set; a build folder that was native before gets a fresh native build's settings back
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
set(GGML_OPENMP ON CACHE BOOL "" FORCE)
foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
  set(${_f} OFF CACHE BOOL "" FORCE)
endforeach()
message(STATUS "strata-vision: native build for this CPU - not for other PCs")
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA ${STRATA_VISION_CUDA} CACHE BOOL "" FORCE)

add_subdirectory(${LLAMA_DIR} llama EXCLUDE_FROM_ALL)

add_executable(strata-vision strata_vision.cpp)
target_link_libraries(strata-vision PRIVATE mtmd llama)
target_compile_features(strata-vision PRIVATE cxx_std_17)
set_target_properties(strata-vision PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
