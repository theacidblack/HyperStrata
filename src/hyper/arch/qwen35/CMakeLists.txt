# arch/qwen35/CMakeLists.txt - the Qwen3.6 engine container as one static unit.
#
# NOT ADDED BY THE PARENT YET.  The parent builds this folder through the generated
# per-file wrappers in src/hyper/shell/gen/qwen35/, which read BUILD.txt.  BUILD.txt is the
# authoritative source list; this file repeats it so a manual configure of the module tree
# stays possible, and is inert until the parent calls
# add_subdirectory(src/hyper/arch/qwen35).  It is written to run from that parent scope: it
# reads the parent's strata_llamacpp_SOURCE_DIR (falling back to _strata_llama_root),
# _strata_gpu_include_directories, _strata_gpu_blas_target, _strata_gpu_runtime_target and
# _strata_poly_driver variables and adds no target that the parent does not yet link.
#
# The target holds this folder's own engine translation units only, in the module tree:
# runtime/ model/ kernels/ attention/ experts/ cache/ drafter/ platform/ vision/.  It takes
# no test, bench or parity source.  The shared CUDA primitives this folder carries
# (kernels.cu, mmq*.cu, fattn.cu, fwht.cu) overlap with the parent's strata_poly_mmq and
# strata_poly_engine libraries; the parent compiles each once and that duplication is a
# separate job.
add_library(hs_qwen35_unit STATIC)

target_sources(hs_qwen35_unit PRIVATE
  runtime/main.cpp
  runtime/engine.cpp
  model/qwen35.cpp
  runtime/dev_log.cpp
  runtime/dev_env.cpp
  runtime/dev_steps.cpp
  experts/cpu_experts.cpp
  cache/spill.cpp
  vision/vision.cpp
  platform/gpu_lane.cpp
  platform/memory.cpp
  drafter/draft_policy.cpp
  drafter/suffix_drafter.cpp
  kernels/kernels.cu
  kernels/fwht.cu
  kernels/mmq.cu
  kernels/mmq_nvfp4.cu
  kernels/mmq_nvfp4_halves.cu
  kernels/native_mmvq.cu
  kernels/fused_gr.cu
  platform/device.cu
  attention/fattn.cu)

# The pinned llama.cpp tree supplies ggml.h and the CUDA kernel headers.  The parent must set it;
# fail here with a clear message rather than configure against a missing tree.
if(strata_llamacpp_SOURCE_DIR)
  set(_hs_qwen35_llama_root "${strata_llamacpp_SOURCE_DIR}")
elseif(_strata_llama_root)
  set(_hs_qwen35_llama_root "${_strata_llama_root}")
else()
  message(FATAL_ERROR "Strata: arch/qwen35 needs the pinned llama.cpp tree.  The parent must set strata_llamacpp_SOURCE_DIR (or _strata_llama_root) before add_subdirectory(src/hyper/arch/qwen35).")
endif()

# Includes inside the container are engine-relative ("runtime/engine.hpp",
# "kernels/mmq.hpp"), so the engine root is the only container include dir.
target_include_directories(hs_qwen35_unit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/src
  ${_hs_qwen35_llama_root}/include
  ${_hs_qwen35_llama_root}/ggml/include
  ${_hs_qwen35_llama_root}/ggml/src
  ${_hs_qwen35_llama_root}/tools/mtmd
  ${_strata_gpu_include_directories})

# Q6_K experts, the ssm_a/GGML lane the engine reads, the GDN MMA opt-in, and dev_env.cpp's card
# read.  The vision define follows the parent's option, like the flat `hyper` target does.
target_compile_definitions(hs_qwen35_unit PRIVATE
  STRATA_DEV_ENV_CUDA=1 STRATA_Q6K_EXPERTS=1 GGML_USE_CPU STRATA_POLY_GDN_MMA=1)
if(STRATA_ENABLE_VISION)
  target_compile_definitions(hs_qwen35_unit PRIVATE STRATA_ENABLE_VISION=1)
endif()

# One engine TU is a large switch over the tensor directory; MSVC needs the object flag, and nvcc
# takes it only through -Xcompiler.
if(MSVC)
  target_compile_options(hs_qwen35_unit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

target_link_libraries(hs_qwen35_unit PRIVATE
  strata_poly_mmq strata_kernels strata_spec ggml-cpu ggml-base
  ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
  ${_strata_poly_driver}
  Threads::Threads)
if(STRATA_ENABLE_VISION)
  # The encoder's translation unit calls mtmd/clip; the rest of the unit never sees these headers.
  target_link_libraries(hs_qwen35_unit PRIVATE mtmd llama)
endif()
