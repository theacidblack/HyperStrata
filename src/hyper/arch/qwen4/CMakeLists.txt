# arch/qwen4/CMakeLists.txt - the Qwen4 engine container's own target.
#
# NOT ADDED BY THE PARENT YET. dev/CMakeLists.txt does not call add_subdirectory() on this
# folder; the parent still builds the flat tree (hyper and the hs_<arch> scaffold wrappers).
# Wiring hs_qwen4_unit in is a separate change with the parent's target list, and until then
# this file documents the intended unit build and provides a target for a manual configure.
#
# One family only: this target compiles the Qwen4 unit plus the shared engine TUs this copy
# carries (engine, cpu_experts, dev_*, main, spill, vision). No other arch's unit, kernel or
# test is listed: qwen35*, q35_*, flint*, inkling2* and ink_* are absent.
#
# Sources are the root .cpp/.cu files minus the tests, benches and parity harnesses, and nothing
# under deps/. Those harnesses build as their own executables (ctest), never into the unit.
# deps/ is an inert snapshot of the shared layer: it is never compiled here, and its headers are
# only a fallback, placed after every live include directory.
#
# The shared CUDA primitives this folder carries (mmq.cu, mmq_nvfp4*.cu, fattn.cu, kernels.cu,
# fwht.cu) overlap with strata_poly_mmq and strata_poly_engine, so they are excluded from the
# unit until wave 2 resolves the duplication; listing them here would define their symbols twice.
#
# The unused qwen4_attn_chain.cu/.hpp pair was deleted on 2026-12-07: nothing in the folder
# included the header and no target compiled the source. Its unregistered test under
# dev/tests/core/ is not this target's file.

set(_hs_qwen4_sources
  # shared engine TUs this container carries
  cpu_experts.cpp
  dev_env.cpp
  dev_log.cpp
  dev_steps.cpp
  engine.cpp
  main.cpp
  spill.cpp
  vision.cpp
  # the Qwen4 unit
  qwen4.cpp
  qwen4_ple.cpp
  qwen4_profile.cpp
  qwen4_qsa.cpp
  qwen4_attend_flash.cu
  qwen4_attend_mask.cu
  qwen4_gdn.cu
  qwen4_hc.cu
  qwen4_hc2.cu
  qwen4_mtp.cu
  qwen4_ple_block.cu
  qwen4_qsa.cu
  qwen4_shexp.cu
)

add_library(hs_qwen4_unit STATIC ${_hs_qwen4_sources})

# llama.cpp headers come from the pinned source tree the parent resolves, never from a local
# checkout path. deps/include stays last so the live include directory wins every lookup.
if(strata_llamacpp_SOURCE_DIR)
  set(_hs_qwen4_llama_root ${strata_llamacpp_SOURCE_DIR})
else()
  message(FATAL_ERROR
    "hs_qwen4_unit needs the pinned llama.cpp source tree; configure the parent first so "
    "strata_llamacpp_SOURCE_DIR is defined")
endif()

target_include_directories(hs_qwen4_unit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
  ${_hs_qwen4_llama_root}/include
  ${_hs_qwen4_llama_root}/ggml/include
  ${_hs_qwen4_llama_root}/src
  ${_hs_qwen4_llama_root}/tools/mtmd
  ${CMAKE_CURRENT_SOURCE_DIR}/deps/include
  ${CUDAToolkit_INCLUDE_DIRS}
  ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

target_compile_definitions(hs_qwen4_unit PRIVATE
  STRATA_DEV_ENV_CUDA=1
  STRATA_Q6K_EXPERTS=1
  GGML_USE_CPU
  STRATA_POLY_GDN_MMA=1
)
if(STRATA_ENABLE_VISION)
  target_compile_definitions(hs_qwen4_unit PRIVATE STRATA_ENABLE_VISION=1)
endif()

if(MSVC)
  # /bigobj is an MSVC object flag. Passed bare to nvcc it is read as a second input file,
  # which fails the compile phase. Route it per language.
  target_compile_options(hs_qwen4_unit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

target_link_libraries(hs_qwen4_unit PRIVATE
  strata_poly_mmq strata_kernels strata_spec ggml-cpu ggml-base Threads::Threads)
if(STRATA_ENABLE_VISION)
  target_link_libraries(hs_qwen4_unit PRIVATE mtmd llama)
endif()
