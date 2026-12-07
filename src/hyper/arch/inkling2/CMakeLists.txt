# arch/inkling2/CMakeLists.txt - the Inkling 2 engine unit.
#
# NOT ADDED BY THE PARENT YET.  Nothing in dev/CMakeLists.txt does
# add_subdirectory(src/hyper/arch/inkling2), so this file is inert until an owner
# order wires it in.  It builds ONE static library, hs_inkling2_unit, from this
# folder's own engine translation units: the root *.cpp and *.cu except the tests,
# the benches and the expert-parity tool.  The shared CUDA primitives this folder
# carries (mmq.cu, mmq_nvfp4*.cu, fattn.cu, kernels.cu, fwht.cu) overlap with the
# parent's strata_poly_mmq and strata_poly_engine libraries, so they are excluded
# from the unit below until wave 2 resolves the duplication.  No source under
# deps/ is compiled here; the conversation store's bodies
# (deps/src/core/conversation_*.cpp) are therefore not in this library and a final
# executable that links it needs them from its host target.  That omission is
# deliberate: the container owns its files, not the shared tree.
#
# The targets this library links (strata_poly_mmq, strata_kernels, strata_spec,
# ggml-cpu, ggml-base) are defined by dev/CMakeLists.txt.  A standalone configure
# of this folder has to define them first.

file(GLOB _hs_inkling2_unit_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")

# Tests, benches and the parity tool are their own executables, never part of the unit.
list(FILTER _hs_inkling2_unit_sources EXCLUDE REGEX "_test\\.(cpp|cu)$")
list(FILTER _hs_inkling2_unit_sources EXCLUDE REGEX "_bench\\.cpp$")
list(FILTER _hs_inkling2_unit_sources EXCLUDE REGEX "/expert_parity\\.cpp$")

# Shared primitives that also live in strata_poly_mmq / strata_poly_engine.
list(FILTER _hs_inkling2_unit_sources EXCLUDE REGEX "/mmq\\.cu$")
list(FILTER _hs_inkling2_unit_sources EXCLUDE REGEX "/mmq_nvfp4(_halves)?\\.cu$")
list(FILTER _hs_inkling2_unit_sources EXCLUDE REGEX "/fattn\\.cu$")
list(FILTER _hs_inkling2_unit_sources EXCLUDE REGEX "/kernels\\.cu$")
list(FILTER _hs_inkling2_unit_sources EXCLUDE REGEX "/fwht\\.cu$")

add_library(hs_inkling2_unit STATIC ${_hs_inkling2_unit_sources})

target_include_directories(hs_inkling2_unit PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_strata_gg}/include
  ${_strata_gg}/src
  ${CMAKE_SOURCE_DIR}/src
  ${strata_llamacpp_SOURCE_DIR}/include
  ${strata_llamacpp_SOURCE_DIR}/tools/mtmd
  ${CMAKE_CUDA_INCLUDE_DIRECTORIES}
  ${CUDAToolkit_INCLUDE_DIRS}
  ${_strata_gpu_include_directories})

target_compile_definitions(hs_inkling2_unit PRIVATE
  STRATA_DEV_ENV_CUDA=1
  STRATA_Q6K_EXPERTS=1
  GGML_USE_CPU
  STRATA_POLY_GDN_MMA=1)

if(STRATA_ENABLE_VISION)
  target_compile_definitions(hs_inkling2_unit PRIVATE STRATA_ENABLE_VISION=1)
  target_link_libraries(hs_inkling2_unit PRIVATE mtmd llama)
endif()

if(MSVC)
  # /bigobj is an MSVC object flag. Passed bare to nvcc it is read as a second
  # input file, which fails the compile phase. Route it per language.
  target_compile_options(hs_inkling2_unit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

find_package(Threads REQUIRED)
target_link_libraries(hs_inkling2_unit PRIVATE
  strata_poly_mmq strata_kernels strata_spec ggml-cpu ggml-base
  Threads::Threads)
