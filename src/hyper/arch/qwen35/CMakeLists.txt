# arch/qwen35/CMakeLists.txt - the Qwen3.6 engine container as one static unit.
#
# NOT ADDED BY THE PARENT YET.  The parent builds this folder through the generated
# per-file wrappers in src/hyper/shell/gen/qwen35/, which read BUILD.txt.  BUILD.txt is the
# authoritative source list; this file repeats it so a manual configure of the module tree
# stays possible, and is inert until the parent calls
# add_subdirectory(src/hyper/arch/qwen35).  It is written to run from that parent scope: it
# reads the parent's hyper_llamacpp_SOURCE_DIR (falling back to _hyper_llama_root),
# _hyper_gpu_include_directories, _hyper_gpu_blas_target, _hyper_gpu_runtime_target and
# _hyper_driver variables and adds no target that the parent does not yet link.
#
# The target holds this folder's own engine translation units only, in the module tree:
# runtime/ model/ kernels/ attention/ experts/ cache/ drafter/ platform/ vision/.  It takes
# no test, bench or parity source.  The shared CUDA primitives this folder carries
# (kernels.cu, mmq*.cu, fattn.cu, fwht.cu) overlap with the parent's hyper_mmq and
# hyper_engine libraries; the parent compiles each once and that duplication is a
# separate job.
add_library(hyper_qwen35_unit STATIC)

target_sources(hyper_qwen35_unit PRIVATE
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
if(hyper_llamacpp_SOURCE_DIR)
  set(_hyper_qwen35_llama_root "${hyper_llamacpp_SOURCE_DIR}")
elseif(_hyper_llama_root)
  set(_hyper_qwen35_llama_root "${_hyper_llama_root}")
else()
  message(FATAL_ERROR "Hyper: arch/qwen35 needs the pinned llama.cpp tree.  The parent must set hyper_llamacpp_SOURCE_DIR (or _hyper_llama_root) before add_subdirectory(src/hyper/arch/qwen35).")
endif()

# Includes inside the container are engine-relative ("runtime/engine.hpp",
# "kernels/mmq.hpp"), so the engine root is the only container include dir.
target_include_directories(hyper_qwen35_unit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/src
  ${_hyper_qwen35_llama_root}/include
  ${_hyper_qwen35_llama_root}/ggml/include
  ${_hyper_qwen35_llama_root}/ggml/src
  ${_hyper_qwen35_llama_root}/tools/mtmd
  ${_hyper_gpu_include_directories})

# Q6_K experts, the ssm_a/GGML lane the engine reads, the GDN MMA opt-in, and dev_env.cpp's card
# read.  The vision define follows the parent's option, like the flat `hyper` target does.
target_compile_definitions(hyper_qwen35_unit PRIVATE
  HYPER_DEV_ENV_CUDA=1 HYPER_Q6K_EXPERTS=1 GGML_USE_CPU HYPER_GDN_MMA=1)
if(HYPER_ENABLE_VISION)
  target_compile_definitions(hyper_qwen35_unit PRIVATE HYPER_ENABLE_VISION=1)
endif()

# One engine TU is a large switch over the tensor directory; MSVC needs the object flag, and nvcc
# takes it only through -Xcompiler.
if(MSVC)
  target_compile_options(hyper_qwen35_unit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

target_link_libraries(hyper_qwen35_unit PRIVATE
  hyper_mmq hyper_kernels hyper_spec ggml-cpu ggml-base
  ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target}
  ${_hyper_driver}
  Threads::Threads)
if(HYPER_ENABLE_VISION)
  # The encoder's translation unit calls mtmd/clip; the rest of the unit never sees these headers.
  target_link_libraries(hyper_qwen35_unit PRIVATE mtmd llama)
endif()
