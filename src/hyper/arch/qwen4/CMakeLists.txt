# arch/qwen4/CMakeLists.txt - the Qwen4 engine container's own target.
#
# NOT ADDED BY THE PARENT YET. CMakeLists.txt does not call add_subdirectory() on this
# folder; the parent still builds the flat tree (hyper and the hs_<arch> scaffold wrappers).
# Wiring hyper_qwen4_unit in is a separate change with the parent's target list, and until then
# this file documents the intended unit build and provides a target for a manual configure.
#
# One family only: this target compiles the Qwen4 unit plus the shared engine TUs this copy
# carries (engine, cpu_experts, dev_*, main, spill, vision). No other arch's unit, kernel or
# test is listed: qwen35*, q35_*, flint*, inkling2* and ink_* are absent.
#
# BUILD.txt is the authoritative list: 33 compiled sources (16 C++ and 17 CUDA). The parent
# builds this engine through the generated wrappers in src/hyper/shell/gen/qwen4/. The source
# list below is a partial manual target.
#
# Sources are the module .cpp/.cu files minus the tests, benches and parity harnesses.
# Those harnesses build as their own executables (ctest), never into the unit.
#
# The shared CUDA primitives this folder carries (mmq.cu, mmq_nvfp4*.cu, kernels.cu,
# fwht.cu) overlap with hyper_mmq and hyper_engine, so they are excluded from the
# unit until wave 2 resolves the duplication; listing them here would define their symbols twice.
#
# The unused qwen4_attn_chain.cu/.hpp pair was deleted on 2026-12-07: nothing in the folder
# included the header and no target compiled the source. Its unregistered test under
# tests/core/ is not this target's file.

set(_hyper_qwen4_sources
  # shared engine TUs this container carries
  experts/cpu_experts.cpp
  runtime/dev_env.cpp
  runtime/dev_log.cpp
  runtime/dev_steps.cpp
  runtime/engine.cpp
  runtime/main.cpp
  cache/spill.cpp
  vision/vision.cpp
  # the Qwen4 unit
  model/qwen4.cpp
  ple/qwen4_ple.cpp
  model/qwen4_profile.cpp
  attention/qwen4_qsa.cpp
  attention/qwen4_attend_flash.cu
  attention/qwen4_attend_mask.cu
  gdn/qwen4_gdn.cu
  hyper_connections/qwen4_hc.cu
  hyper_connections/qwen4_hc2.cu
  drafter/qwen4_mtp.cu
  ple/qwen4_ple_block.cu
  attention/qwen4_qsa.cu
  experts/qwen4_shexp.cu
)

add_library(hyper_qwen4_unit STATIC ${_hyper_qwen4_sources})

# llama.cpp headers come from the pinned source tree the parent resolves, never from a local
# checkout path.
if(hyper_llamacpp_SOURCE_DIR)
  set(_hyper_qwen4_llama_root ${hyper_llamacpp_SOURCE_DIR})
else()
  message(FATAL_ERROR
    "hyper_qwen4_unit needs the pinned llama.cpp source tree; configure the parent first so "
    "hyper_llamacpp_SOURCE_DIR is defined")
endif()

target_include_directories(hyper_qwen4_unit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
  ${_hyper_qwen4_llama_root}/include
  ${_hyper_qwen4_llama_root}/ggml/include
  ${_hyper_qwen4_llama_root}/src
  ${_hyper_qwen4_llama_root}/tools/mtmd
  ${CUDAToolkit_INCLUDE_DIRS}
  ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_compile_definitions(hyper_qwen4_unit PRIVATE
  HYPER_DEV_ENV_CUDA=1
  HYPER_Q6K_EXPERTS=1
  GGML_USE_CPU
  HYPER_GDN_MMA_KERNELS=1
)
if(HYPER_ENABLE_VISION)
  target_compile_definitions(hyper_qwen4_unit PRIVATE HYPER_ENABLE_VISION=1)
endif()

if(MSVC)
  # /bigobj is an MSVC object flag. Passed bare to nvcc it is read as a second input file,
  # which fails the compile phase. Route it per language.
  target_compile_options(hyper_qwen4_unit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

target_link_libraries(hyper_qwen4_unit PRIVATE
  hyper_mmq hyper_kernels hyper_spec ggml-cpu ggml-base Threads::Threads)
if(HYPER_ENABLE_VISION)
  target_link_libraries(hyper_qwen4_unit PRIVATE mtmd llama)
endif()
