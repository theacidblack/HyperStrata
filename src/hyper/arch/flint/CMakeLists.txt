# Flint engine container.
#
# NOT ADDED BY THE PARENT YET. CMakeLists.txt still builds the multi-arch
# shell from the generated wrappers under src/hyper/shell/gen/, so this file is
# inert until the parent calls add_subdirectory(src/hyper/arch/flint).
#
# It names this folder's own engine C++ translation units only. The shared CUDA
# primitives this folder carries (mmq.cu, mmq_nvfp4*.cu, fattn.cu, kernels.cu,
# fwht.cu) overlap with hyper_mmq and hyper_engine, so they are
# excluded from the unit until wave 2 resolves the duplication. Every other arch
# lives in its own folder and is not visible here.

set(FLINT_CPP
  experts/cpu_experts.cpp
  runtime/dev_env.cpp
  runtime/dev_log.cpp
  runtime/dev_steps.cpp
  runtime/engine.cpp
  model/flint.cpp
  runtime/main.cpp
  cache/spill.cpp
  vision/vision.cpp)

if(NOT DEFINED hyper_llamacpp_SOURCE_DIR)
  message(FATAL_ERROR "Hyper: the parent must set hyper_llamacpp_SOURCE_DIR to the pinned llama.cpp checkout before adding src/hyper/arch/flint")
endif()
set(_flint_llama ${hyper_llamacpp_SOURCE_DIR})
set(_flint_gg ${_flint_llama}/ggml)

add_library(hyper_flint_unit STATIC ${FLINT_CPP})

target_include_directories(hyper_flint_unit PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_flint_llama}/include
  ${_flint_llama}/src
  ${_flint_llama}/tools/mtmd
  ${_flint_gg}/include
  ${_flint_gg}/src)

target_compile_definitions(hyper_flint_unit PRIVATE
  HYPER_DEV_ENV_CUDA=1
  HYPER_Q6K_EXPERTS=1
  HYPER_GDN_MMA=1
  GGML_USE_CPU)

if(MSVC)
  target_compile_options(hyper_flint_unit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

target_link_libraries(hyper_flint_unit PRIVATE
  hyper_mmq hyper_kernels hyper_spec ggml-cpu ggml-base Threads::Threads)

if(TARGET mtmd AND TARGET llama)
  target_compile_definitions(hyper_flint_unit PRIVATE HYPER_ENABLE_VISION=1)
  target_link_libraries(hyper_flint_unit PRIVATE mtmd llama)
endif()
