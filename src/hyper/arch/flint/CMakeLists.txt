# Flint engine container.
#
# NOT ADDED BY THE PARENT YET. dev/CMakeLists.txt still builds the multi-arch
# shell from the generated wrappers under src/hyper/shell/gen/, so this file is
# inert until the parent calls add_subdirectory(src/hyper/arch/flint).
#
# It names this folder's own engine C++ translation units only. The shared CUDA
# primitives this folder carries (mmq.cu, mmq_nvfp4*.cu, fattn.cu, kernels.cu,
# fwht.cu) overlap with strata_poly_mmq and strata_poly_engine, so they are
# excluded from the unit until wave 2 resolves the duplication. deps/ is an inert
# snapshot: it is not compiled and is not on any include path. Every other arch
# lives in its own folder and is not visible here.

set(FLINT_CPP
  cpu_experts.cpp
  dev_env.cpp
  dev_log.cpp
  dev_steps.cpp
  engine.cpp
  flint.cpp
  main.cpp
  spill.cpp
  vision.cpp)

if(NOT DEFINED strata_llamacpp_SOURCE_DIR)
  message(FATAL_ERROR "Strata: the parent must set strata_llamacpp_SOURCE_DIR to the pinned llama.cpp checkout before adding src/hyper/arch/flint")
endif()
set(_flint_llama ${strata_llamacpp_SOURCE_DIR})
set(_flint_gg ${_flint_llama}/ggml)

add_library(hs_flint_unit STATIC ${FLINT_CPP})

target_include_directories(hs_flint_unit PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_flint_llama}/include
  ${_flint_llama}/src
  ${_flint_llama}/tools/mtmd
  ${_flint_gg}/include
  ${_flint_gg}/src)

target_compile_definitions(hs_flint_unit PRIVATE
  STRATA_DEV_ENV_CUDA=1
  STRATA_Q6K_EXPERTS=1
  STRATA_POLY_GDN_MMA=1
  GGML_USE_CPU)

if(MSVC)
  target_compile_options(hs_flint_unit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

target_link_libraries(hs_flint_unit PRIVATE
  strata_poly_mmq strata_kernels strata_spec ggml-cpu ggml-base Threads::Threads)

if(TARGET mtmd AND TARGET llama)
  target_compile_definitions(hs_flint_unit PRIVATE STRATA_ENABLE_VISION=1)
  target_link_libraries(hs_flint_unit PRIVATE mtmd llama)
endif()
