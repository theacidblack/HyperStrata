# Hyper Engine - top-level build (P1.S1).
#
# Targets (phase-1 P1.S1): `hyper_artifact` (no CUDA dependency), `tests`.  `hyper_plan` and the C++
# `hyper-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA targets arrive in Phase 2.  The kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard
# below refuses anything older: silently building for a pre-Ampere arch would produce a binary that runs
# and is wrong about its own performance, which is the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
project(hyper VERSION 0.2.0 LANGUAGES CXX)
add_compile_definitions(HYPER_VERSION="${PROJECT_VERSION}")
# Build stamp (owner order 2026-12-10): every engine prints HYPER_BUILD_ID next to its version, so a
# binary in the wild names the commit it was built from and the UTC time the build was configured.
# The lab reads it back through --version; a stamp older than the last commit means a stale binary.
# Date only, never the clock time: configure_file rewrites the stamp header only when its content
# changes, so a repeat press at the same commit on the same day recompiles and relinks nothing.
# A seconds stamp changed on every configure and forced a full relink every press (2026-12-10).
string(TIMESTAMP HYPER_BUILD_STAMP_UTC "%Y-%m-%d" UTC)
set(HYPER_BUILD_COMMIT "nogit")
find_package(Git QUIET)
if(Git_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short=9 HEAD
                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                  OUTPUT_VARIABLE HYPER_BUILD_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE
                  ERROR_QUIET)
  if(NOT HYPER_BUILD_COMMIT)
    set(HYPER_BUILD_COMMIT "nogit")
  endif()
endif()
# The stamp reaches code as a generated header, included only by the files that print the version.
# A global compile definition would change value at every configure and rebuild the whole tree;
# the header rebuilds only its includers (owner order 2026-12-10: incremental stays incremental).
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/generated)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/build_stamp.hpp.in
               ${CMAKE_BINARY_DIR}/generated/hyper_build_stamp.hpp @ONLY)
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line.  `$<CONFIG:Release>`, not CMAKE_BUILD_TYPE: that variable is empty under the
# Visual Studio multi-config generator, which is the documented Windows path, so the old test never applied there.
if(MSVC)
  # Embedded (/Z7) debug info, not a shared PDB (/Zi): cacheable by sccache,
  # no shared-PDB contention between parallel compiles, and the linker still
  # writes the PDB beside the exe from the embedded records (/DEBUG below).
  if(POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
  endif()
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Release,RelWithDebInfo,Debug>:Embedded>")
  add_link_options($<$<CONFIG:Release>:/DEBUG> $<$<CONFIG:Release>:/OPT:REF> $<$<CONFIG:Release>:/OPT:ICF>)
endif()

# Every build is native to the PC that runs it: the CPU code takes this machine's instruction set and the engine
# carries code only for the CUDA architectures it was configured with.  There is no portable build and no switch
# for one; a machine that needs a binary builds it.
# The CPU instruction floor, for a build made for another PC or for a CPU this host's probe reads wrong.  ggml-cpu,
# which then computes every CPU expert row, is built for this floor instead of the build host's instruction set:
#   avx512  x86-64-v4: AVX-512F/CD/BW/DQ/VL (Intel Skylake-X 2017+, AMD Zen 4 2022+)
#   avx2    x86-64-v3: AVX2, FMA, F16C, BMI2 (Intel Haswell 2013+, AMD Excavator 2015+ / Zen 2017+)
#   avx     AVX without AVX2 (Intel Sandy/Ivy Bridge 2011-12, AMD Bulldozer/Piledriver 2011-12)
#   none    x86-64-v2: SSE4.2 + POPCNT (Intel Nehalem 2008+, AMD Bulldozer 2011+)
# Hyper's own AVX-512/AVX2/AVX1 kernels stay in every binary behind their CPU checks; the router lookahead gets an
# AVX1 kernel.  Empty (the default) keeps GGML_NATIVE, the old behaviour: the build host's own instruction set.
set(HYPER_ISA_FLOOR "" CACHE STRING "CPU instruction floor: empty (native), avx512, avx2, avx, or none (SSE4.2)")
set_property(CACHE HYPER_ISA_FLOOR PROPERTY STRINGS "" avx512 avx2 avx none)
if(NOT HYPER_ISA_FLOOR MATCHES "^(|avx512|avx2|avx|none)$")
  message(FATAL_ERROR "HYPER_ISA_FLOOR must be empty, avx512, avx2, avx or none (got '${HYPER_ISA_FLOOR}')")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- the CPU expert kernels' host requirement -------------------------------
# src/kernels/cpu/ is x86 only: its kernel files include <immintrin.h> and implement AVX / AVX-512 code, and there is
# no NEON path.  A non-x86 host is refused HERE, before the pinned llama.cpp download and before any target exists, so
# an aarch64 configure stops with this sentence instead of linking an engine with no CPU expert path (the old empty
# placeholder unit let the build look complete).
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|i[3-6]86)$")
  message(FATAL_ERROR
    "aarch64 needs NEON CPU kernels; none exist yet.  Every file in src/kernels/cpu/ is x86 AVX / AVX-512 intrinsics, "
    "so a build on '${CMAKE_SYSTEM_PROCESSOR}' would link an engine with no CPU expert path.  Build on x86-64 "
    "(AMD64 / x86_64), or add the NEON kernels before porting this tree.")
endif()

# macOS runs the lab but builds no engine: there is no CUDA device and this tree has no Metal backend.  The guard is
# here, before enable_language(CUDA), so a Mac gets one sentence instead of a raw toolkit error.  This is the one
# host switch every later install/branch reads.
if(APPLE)
  message(FATAL_ERROR
    "macOS builds no engine: the engine needs CUDA, and there is no Metal backend.  "
    "Use a Windows or Linux PC with an NVIDIA card; the lab itself can run on macOS.")
endif()
set(HYPER_HOST_KIND "linux")
if(WIN32)
  set(HYPER_HOST_KIND "windows")
elseif(UNIX)
  set(HYPER_HOST_KIND "linux")
endif()

option(HYPER_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
# HIP is not a lane in this tree.  The name stays a declared option so an old script that passes
# -DHYPER_ENABLE_HIP=ON stops at configure with one sentence, instead of failing later on a target that is not here.
option(HYPER_ENABLE_HIP "AMD ROCm/HIP backend (not supported: this tree is CUDA only)" OFF)
if(HYPER_ENABLE_HIP)
  message(FATAL_ERROR
    "This tree supports CUDA only.  HYPER_ENABLE_HIP is not wired here: no HIP language and no HIP target exist.  "
    "Configure with -DHYPER_ENABLE_CUDA=ON for an NVIDIA card, or leave both OFF for the CPU-only targets.")
endif()
# Fat build (owner order 2026-12-10): one artifact per CUDA toolkit major carrying SASS for every lane
# of that toolkit, plus every CPU instruction variant ggml can build, chosen at run time.  It is an
# explicit testing/shipping mode; the default stays the native build tuned for this PC.  OFF leaves the
# native path byte-identical.  A fat compile is slower (nvcc compiles every lane, every CPU variant);
# run-time speed on the owner's own lane is unchanged, because it runs the SASS built for its card and
# the CPU variant its instruction set selects.
option(HYPER_FAT_BUILD "Build every lane of the CUDA toolkit and every CPU instruction variant" OFF)
option(HYPER_PREFILL_MMQ "Build the optional GGML MMQ prefill path" OFF)
# MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K (Unsloth's UD-Q4/Q5/Q6_K_XL experts).
option(HYPER_MMQ_KQUANTS "Build the MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K: the experts of Unsloth's K-quant files, and on HIP the dense GGUF projections (HYPER_DENSE_MMQ)" ON)
# Q6_K gate/up in the grouped expert kernels (Unsloth's UD-Q6_K_XL, and layer 2 of UD-Q5_K_XL; docs/QUANTS.md).  On by
# default since MODEL-UPDATE Phase 1: one more instance per grouped kernel in iq_kernels.cu, +19 KB of sm_60 code,
# measured to leave every expert-cache slot count as it was (P100, R9700).  -DHYPER_Q6K_EXPERTS=OFF drops it.
option(HYPER_Q6K_EXPERTS "Build the Q6_K gate/up grouped expert kernels (UD-Q6_K_XL, UD-Q5_K_XL)" ON)
if(HYPER_Q6K_EXPERTS)
  add_compile_definitions(HYPER_Q6K_EXPERTS=1)
endif()
option(HYPER_ORCA_Q4KS_MMQ "Build the GGML Q5_0 MMQ instance for OrcaRouter Q4_K_S" OFF)
# CUDA: the pointer-table MMQ behind HYPER_MMQ_DIRECT=1.  Off by default (VRAM and compile time).
option(HYPER_MMQ_TAB "Build the pointer-table prompt MMQ for HYPER_MMQ_DIRECT=1 (CUDA; ~37 MiB VRAM per GPU)" OFF)
option(HYPER_ALLOW_OLD_CUDA_RTX50 "Allow an RTX 50 (sm_120) build with CUDA older than 13.0 (12.8 crashed on long prompts)" OFF)
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_hyper_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_hyper_tests_default ON)
endif()
option(HYPER_BUILD_TESTS "Build the test suite" ${_hyper_tests_default})
option(HYPER_BUILD_CONVERSATION_TESTS "Build standalone conversation cache tests" OFF)
# Link llama.cpp's mtmd/clip encoder into hyper.exe, so --mmproj is served in-process (one binary, no
# hyper-vision.exe at run time).  The encoder is always CPU-only.  Needs the same llama.cpp source the
# ggml build uses; with HYPER_ENABLE_VISION=ON that source is added whole (llama + mtmd + ggml).
option(HYPER_ENABLE_VISION "Link the image encoder (mtmd/clip) into hyper for --mmproj (always on)" ON)
option(HYPER_WERROR "Treat compiler warnings as errors" OFF)
# #2027: defined here, before the GPU section reads it to register the native-expert tests (it was defined at the
# native-experts section far below, so a first configure registered four tests fewer than the second)
option(HYPER_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)

if(HYPER_BUILD_CONVERSATION_TESTS)
  enable_testing()
  add_executable(conversation_memory_test tests/core/conversation_memory_test.cpp src/hyper/host/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(qwen4_conversations_test tests/engines/qwen4/host/conversations_test.cpp src/hyper/arch/qwen4/cache/spill.cpp)
  add_test(NAME qwen4_conversations_test COMMAND qwen4_conversations_test)
  add_executable(qwen4_guesses_test tests/engines/qwen4/host/guesses_test.cpp src/hyper/arch/qwen4/drafter/draft_policy.cpp)
  target_include_directories(qwen4_guesses_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME qwen4_guesses_test COMMAND qwen4_guesses_test)
  add_executable(conversation_file_test tests/core/conversation_file_test.cpp src/hyper/host/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE include)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  # fixes-engine-runtime item 3: a session is republished while another handle still reads it; the publish must
  # succeed and the reader must keep the bytes it opened.  Windows needs FILE_SHARE_DELETE on the reader and
  # ReplaceFileW (not MoveFileExW) in the publish; POSIX rename already replaces an open name.
  add_executable(conversation_share_test tests/core/conversation_share_test.cpp src/hyper/host/conversation_file.cpp)
  target_include_directories(conversation_share_test PRIVATE include)
  add_test(NAME conversation_share_test COMMAND conversation_share_test)
endif()

if(NOT HYPER_ENABLE_CUDA AND NOT HYPER_ENABLE_HIP)
  message(WARNING "No GPU backend is on. The hyper engine is CUDA only and is not built here; only the CPU helper targets are. Configure with -DHYPER_ENABLE_CUDA=ON for an NVIDIA card.")
endif()

# The architectures this binary carries, for src/core/device.cu (compiled_gpu_archs() and cuda_arch_problem()).
# CMake emits SASS for `86` and `86-real`, PTX for `86` and `86-virtual`, and both for a bare `86`.  The lists go
# into a generated header (below) that only device.cu includes, so an architecture change does not rebuild every
# .cu.  `native` / `all` / `all-major` cannot be resolved to a list here and leave it empty; the engine reads an
# empty list as "unknown", never as "no card can run this".
set(HYPER_CUDA_BUILD 0)
set(HYPER_CUDA_SASS_ARCHS "")
set(HYPER_CUDA_PTX_ARCHS "")
set(_hyper_cuda_sass_init "")
set(_hyper_cuda_ptx_init "")
set(_hyper_cuda_sass_text "")
set(_hyper_cuda_ptx_text "")

if(HYPER_ENABLE_CUDA)
  # #585: CMake links CUDA code with the STATIC runtime by default, and the host-side targets below also name a runtime
  # of their own (the selection after the arch rules; on MSVC it is CUDA::cudart, the DLL's import library).  MSVC with
  # a CUDA 12.x toolkit - the experimental Pascal/Volta build - then fails with
  # LNK1169 (every cudart symbol defined twice); GNU ld lets it pass.  That build links the shared runtime alone.  The
  # ready-made engine (CUDA 13, no HYPER_EXPERIMENTAL_SM60) is unchanged; -DCMAKE_CUDA_RUNTIME_LIBRARY overrides.
  if(MSVC AND HYPER_EXPERIMENTAL_SM60 AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
  # B1: some CMake versions seed CMAKE_CUDA_ARCHITECTURES in the cache when the language is enabled, which
  # makes "did the caller pass a value?" unanswerable afterwards.  Record the answer before that seed exists.
  set(_hyper_cuda_archyper_arg "${CMAKE_CUDA_ARCHITECTURES}")
  if(NOT HYPER_FAT_BUILD)
    # A lane-pinned or native configure forgets the fat list it last wrote, so turning fat back on
    # rebuilds the toolkit's list instead of treating the stale value as a caller's override.
    unset(HYPER_FAT_ARCHS_WRITTEN CACHE)
  endif()
  # The architecture rules below run BEFORE enable_language(CUDA).  CUDA's compiler test compiles for every arch in
  # the list, so a 60/61/70 lane on CUDA 13 dies inside nvcc with "Unsupported gpu architecture" before this file can
  # say what is wrong.  FindCUDAToolkit needs no language and reports the toolkit version those rules test; an explicit
  # CMAKE_CUDA_COMPILER names its own toolkit, so the version tested is the one nvcc will be.  It also brings in the
  # imported targets (`CUDA::cudart`, `CUDA::cudart_static`), which `enable_language(CUDA)` does not: the host-side
  # tests call cudaMalloc themselves.
  if(CMAKE_CUDA_COMPILER AND NOT CUDAToolkit_ROOT)
    get_filename_component(_hyper_nvcc_dir "${CMAKE_CUDA_COMPILER}" DIRECTORY)
    get_filename_component(_hyper_nvcc_root "${_hyper_nvcc_dir}" DIRECTORY)
    if(EXISTS "${_hyper_nvcc_root}/include/cuda_runtime.h")
      set(CUDAToolkit_ROOT "${_hyper_nvcc_root}")
    endif()
  endif()
  find_package(CUDAToolkit REQUIRED)
  set(_hyper_cuda_toolkit_version "${CUDAToolkit_VERSION}")
  # The release lane: one binary a CUDA major, because a binary links one libcudart and no loader can bridge two.
  # cu12 runs on drivers 525..579 and carries every card up to sm_90; cu13 runs on 580 and above and carries
  # sm_100/103/120 as well.  The lane goes into the executable's name, so a machine can never be handed a binary
  # whose toolkit its driver does not have.  This is not a portable build and adds no switch: the lane is read
  # from the toolkit that is actually compiling.
  string(REGEX MATCH "^[0-9]+" _hyper_cuda_major "${CUDAToolkit_VERSION}")
  if(_hyper_cuda_major STREQUAL "13")
    set(HYPER_LANE cu13)
  elseif(_hyper_cuda_major STREQUAL "12")
    set(HYPER_LANE cu12)
  else()
    set(HYPER_LANE "cu${_hyper_cuda_major}")
  endif()
  add_compile_definitions(HYPER_LANE="${HYPER_LANE}")
  message(STATUS "Hyper: lane ${HYPER_LANE} (CUDA ${CUDAToolkit_VERSION})")
  option(HYPER_EXPERIMENTAL_SM60 "community build for GPUs below compute capability 7.5: Pascal sm_60, Volta sm_70 (#236)" OFF)
  option(HYPER_SINGLE_ARCH "Build only for the card in this PC (native), for fast iteration" OFF)
  # A lane is FAT: its default carries SASS for every card of that CUDA major, plus PTX for the newest one, so a
  # card newer than the list can still run through JIT (the engine still refuses PTX JIT unless
  # HYPER_ALLOW_PTX_JIT=1).  A lane never spans two CUDA majors: a binary links one libcudart and no loader can
  # bridge two, so each major ships its own binary.
  #
  # The list comes from the toolkit version, never a guess: 12 keeps Turing 75, Ampere 80/86, Ada 89 and Hopper
  # 90; 13 keeps those and adds Blackwell 100/103/120.  A value the toolkit cannot carry is dropped with a line
  # rather than failing the configure.  Pascal 60/61 and Volta 70 join a CUDA 12 lane only with the experimental
  # switch, exactly as before; CUDA 13 has no code for them and they are not added.
  if(_hyper_cuda_toolkit_version VERSION_GREATER_EQUAL 13.0)
    set(_hyper_cuda_lane_archs 75 80 86 89 90 100 103 120)
  elseif(_hyper_cuda_toolkit_version VERSION_GREATER_EQUAL 12.0)
    set(_hyper_cuda_lane_archs 75 80 86 89 90)
  else()
    # CUDA 11 and older is no lane in this tree: keep the floor alone rather than name an arch this toolkit
    # may not have.
    set(_hyper_cuda_lane_archs 75)
  endif()
  if(HYPER_EXPERIMENTAL_SM60 AND _hyper_cuda_toolkit_version VERSION_GREATER_EQUAL 13.0)
    message(STATUS "Hyper: HYPER_EXPERIMENTAL_SM60 is ON but CUDA ${_hyper_cuda_toolkit_version} has no sm_60, "
      "sm_61 or sm_70; they are not added to the lane list.")
  endif()
  if(HYPER_EXPERIMENTAL_SM60 AND _hyper_cuda_toolkit_version VERSION_LESS 13.0)
    list(PREPEND _hyper_cuda_lane_archs 60 61 70)
  endif()
  set(_hyper_cuda_lane_default "")
  set(_hyper_cuda_lane_dropped "")
  set(_hyper_cuda_lane_top "")
  foreach(_a IN LISTS _hyper_cuda_lane_archs)
    if(_a LESS 60
       OR (_a LESS 75 AND NOT HYPER_EXPERIMENTAL_SM60)
       OR (_a LESS 75 AND _hyper_cuda_toolkit_version VERSION_GREATER_EQUAL 13.0)
       OR (_a GREATER_EQUAL 100 AND _hyper_cuda_toolkit_version VERSION_LESS 13.0))
      list(APPEND _hyper_cuda_lane_dropped "${_a}")
      continue()
    endif()
    list(APPEND _hyper_cuda_lane_default "${_a}-real")
    set(_hyper_cuda_lane_top "${_a}")
  endforeach()
  if(NOT _hyper_cuda_lane_top STREQUAL "")
    list(APPEND _hyper_cuda_lane_default "${_hyper_cuda_lane_top}-virtual")
  endif()
  if(NOT _hyper_cuda_lane_dropped STREQUAL "")
    message(STATUS "Hyper: not in the ${HYPER_LANE} lane list on CUDA ${_hyper_cuda_toolkit_version}: "
      "${_hyper_cuda_lane_dropped} (this toolkit cannot build them).")
  endif()
  if(HYPER_FAT_BUILD)
    # Fat build: SASS for every lane this toolkit can compile.  A lane list belongs to the toolkit major,
    # not to the project.  The two lists overlap on purpose: 75/80/86/89/90 run on CUDA 12 and on CUDA 13,
    # so each artifact carries them and the user picks the artifact that matches the toolkit they build or
    # install with.  Keep the overlap; do not deduplicate the lists into one.
    if(_hyper_cuda_toolkit_version VERSION_GREATER_EQUAL 13.0)
      set(_hyper_cuda_fat_archs 75 80 86 89 90 100 103 120)
    elseif(_hyper_cuda_toolkit_version VERSION_GREATER_EQUAL 12.0)
      set(_hyper_cuda_fat_archs 60 61 70 75 80 86 89 90)
    else()
      set(_hyper_cuda_fat_archs 75)
    endif()
    # Pascal 60/61 and Volta 70 are in the CUDA 12 list, and they need the experimental code paths.
    if(_hyper_cuda_toolkit_version VERSION_LESS 13.0 AND NOT HYPER_EXPERIMENTAL_SM60)
      set(HYPER_EXPERIMENTAL_SM60 ON CACHE BOOL "Pascal/Volta code paths (needed by a CUDA 12 fat build)" FORCE)
    endif()
    set(_hyper_cuda_fat_text "")
    foreach(_a IN LISTS _hyper_cuda_fat_archs)
      list(APPEND _hyper_cuda_fat_text "${_a}-real")
    endforeach()
    # The list this file wrote last configure is not a caller's choice.  Any other non-empty value is an
    # explicit CMAKE_CUDA_ARCHITECTURES and wins over the fat default, as the caller's always does.
    if(NOT HYPER_FAT_ARCHS_WRITTEN STREQUAL ""
       AND NOT _hyper_cuda_archyper_arg STREQUAL ""
       AND NOT _hyper_cuda_archyper_arg STREQUAL "${HYPER_FAT_ARCHS_WRITTEN}")
      message(STATUS "Hyper: HYPER_FAT_BUILD=ON, using the caller's arch list "
        "'${_hyper_cuda_archyper_arg}' instead of the ${HYPER_LANE} fat list ${_hyper_cuda_fat_text}.")
    else()
      set(CMAKE_CUDA_ARCHITECTURES "${_hyper_cuda_fat_text}" CACHE STRING "CUDA architectures" FORCE)
      set(HYPER_FAT_ARCHS_WRITTEN "${_hyper_cuda_fat_text}" CACHE INTERNAL "the fat list this file wrote" FORCE)
      message(STATUS "Hyper: HYPER_FAT_BUILD=ON; SASS for every ${HYPER_LANE} lane: ${_hyper_cuda_fat_text}.  "
        "Compile time is longer (nvcc per lane); run time on this PC is unchanged, because the card runs the SASS "
        "built for it.  Pass -DCMAKE_CUDA_ARCHITECTURES=<list> to override.")
    endif()
  elseif(NOT _hyper_cuda_archyper_arg STREQUAL "")
    # The caller's value wins as it stands: `86`, `86-real` (the lab's form), a list `75;86`, or `native`
    # for the card in this machine (CMake resolves `native`; the card must be present at configure time).
    set(CMAKE_CUDA_ARCHITECTURES "${_hyper_cuda_archyper_arg}" CACHE STRING "CUDA architectures" FORCE)
  elseif(HYPER_SINGLE_ARCH)
    # The fast path for a developer's own PC: one card, no PTX, the shortest build.  CMake resolves `native`
    # from the card present at configure time; the result runs on no other card.
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures" FORCE)
    message(STATUS "Hyper: HYPER_SINGLE_ARCH=ON; building for the card in this PC only (native).  Fastest build and "
      "smallest binary; the result runs on no other card.")
  else()
    # Nothing passed: the lane's whole generation, so the binary runs on every card of this CUDA major.
    set(CMAKE_CUDA_ARCHITECTURES "${_hyper_cuda_lane_default}" CACHE STRING "CUDA architectures" FORCE)
    message(STATUS "Hyper: no CMAKE_CUDA_ARCHITECTURES given; using the ${HYPER_LANE} lane: "
      "${_hyper_cuda_lane_default}.  SASS for every card of this CUDA major, PTX for ${_hyper_cuda_lane_top} so a "
      "newer card can run through JIT.  Build time and binary size grow with the list (PENDING, not measured); "
      "run-time speed does not, because each card runs its own SASS.  Pass -DCMAKE_CUDA_ARCHITECTURES=<value> for "
      "one card, or -DHYPER_SINGLE_ARCH=ON for the card in this PC.")
  endif()
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Turing port: developed and measured on sm_120 (RTX 50); the tf32 mma in the QSA scorer has a
    # portable fp32-FMA fallback, so RTX 20 (75), 30 (86), RTX 40 (89) and RTX 50 (120) build too.
    # Pre-sm_75 is refused.
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    # HYPER_EXPERIMENTAL_SM60: a Pascal (sm_60, GP100-class) or Volta (sm_70, V100 / Titan V, #236) build.
    # These sit below every architecture the kernels were written for, so two intrinsics are replaced below
    # their arch - `__dp4a` (6.1+) and `__nanosleep` (7.0+) - in include/hyper/kernels/dp4a.hpp, which is
    # bit-exact for the first and merely a shorter pause for the second (sm_70 has both).  Community-tested,
    # not in the ready-made engine; RTX 20/30/40/50 cards must use the release engine instead.  It needs a CUDA
    # 12.x toolkit: CUDA 13 dropped sm_60 and sm_70, and its nvcc would fail the compiler test with "compute_70" -
    # which is why the toolkit version below is checked here, before enable_language(CUDA).
    if(_base LESS 75 AND NOT HYPER_EXPERIMENTAL_SM60)
      message(FATAL_ERROR
        "Hyper needs an NVIDIA GPU of compute capability 7.5 or newer (RTX 20 / 30 / 40 / 50 series), but "
        "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}'.  (A Pascal sm_60 or Volta sm_70 build is "
        "-DHYPER_EXPERIMENTAL_SM60=ON; upstream does not support it.)")
    endif()
    if(_base LESS 60)
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES '${CMAKE_CUDA_ARCHITECTURES}': even the experimental build "
                          "needs compute capability 6.0 (sm_60) or newer")
    endif()
    # CUDA 13 also dropped sm_60/61/70, so an experimental Pascal/Volta build needs a 12.x toolkit: say that here,
    # rather than let nvcc refuse the arch during the compiler test below.
    if(_base LESS 75 AND _hyper_cuda_toolkit_version VERSION_GREATER_EQUAL 13.0)
      message(FATAL_ERROR
        "sm_${_base} (Pascal / Volta) needs a CUDA 12.x toolkit: CUDA 13 removed sm_60, sm_61 and sm_70 and cannot "
        "build them.  This toolkit is ${_hyper_cuda_toolkit_version}.  Install CUDA 12.x (12.4 is proven) and "
        "configure with -DCMAKE_CUDA_COMPILER=<that toolkit>/bin/nvcc -DHYPER_EXPERIMENTAL_SM60=ON.")
    endif()
    # Every lane of compute capability 10.0 and above (100, 103, 110, 120, 121) exists only in CUDA 13.0 and newer, so
    # a CUDA 12 toolkit is refused at configure time for all of them, not just for RTX 50 (sm_120).  #220 / #224: RTX 50
    # engines built with CUDA 12.8 crashed in the prompt path on Linux (13.0 and newer did not).
    if(_base GREATER_EQUAL 100 AND _hyper_cuda_toolkit_version VERSION_LESS 13.0)
      if(_base EQUAL 120 AND HYPER_ALLOW_OLD_CUDA_RTX50)
        message(WARNING "Building for sm_${_base} (RTX 50) with CUDA ${_hyper_cuda_toolkit_version}: engines built with "
                        "CUDA 12.8 crashed on long prompts on these cards (issues #220, #224). HYPER_ALLOW_OLD_CUDA_RTX50 "
                        "is ON, so the build goes on.")
      elseif(_base EQUAL 120)
        message(FATAL_ERROR
          "sm_${_base} (RTX 50) needs CUDA 13.0 or newer; this toolkit is ${_hyper_cuda_toolkit_version}. CUDA 12.8 built "
          "engines that crashed on long prompts on these cards (issues #220, #224). Install CUDA 13.x, or configure with "
          "-DHYPER_ALLOW_OLD_CUDA_RTX50=ON if you accept that risk.")
      else()
        message(FATAL_ERROR
          "sm_${_base} needs CUDA 13.0 or newer; this toolkit is ${_hyper_cuda_toolkit_version}.  Compute capability 10.0 "
          "and above (100, 103, 110, 120, 121) has no code in a CUDA 12 toolkit.  Install CUDA 13.x, or configure with "
          "the value of the card in this PC.")
      endif()
    endif()
  endforeach()
  enable_language(CUDA)
  if(HYPER_EXPERIMENTAL_SM60)
    # every target sees it: the Pascal / Volta code paths (the Volta prompt attention, PR #600) are compiled into this
    # build only, so the ready-made engine (sm_75+) keeps exactly the code it had
    add_compile_definitions(HYPER_EXPERIMENTAL_SM60=1)
  endif()
  set(HYPER_CUDA_BUILD 1)
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(STRIP "${_a}" _a)
    if(_a STREQUAL "" OR _a STREQUAL "native" OR _a STREQUAL "all" OR _a STREQUAL "all-major")
      continue()
    endif()
    set(_sass TRUE)
    set(_ptx TRUE)
    if(_a MATCHES "-real$")
      string(REGEX REPLACE "-real$" "" _base "${_a}")
      set(_ptx FALSE)
    elseif(_a MATCHES "-virtual$")
      string(REGEX REPLACE "-virtual$" "" _base "${_a}")
      set(_sass FALSE)
    else()
      set(_base "${_a}")
    endif()
    if(NOT _base MATCHES "^[0-9]+$")
      continue()
    endif()
    if(_sass)
      list(APPEND HYPER_CUDA_SASS_ARCHS "${_base}")
    endif()
    if(_ptx)
      list(APPEND HYPER_CUDA_PTX_ARCHS "${_base}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES HYPER_CUDA_SASS_ARCHS)
  list(REMOVE_DUPLICATES HYPER_CUDA_PTX_ARCHS)
  string(REPLACE ";" ", " _hyper_cuda_sass_init "${HYPER_CUDA_SASS_ARCHS}")
  string(REPLACE ";" ", " _hyper_cuda_ptx_init "${HYPER_CUDA_PTX_ARCHS}")
  set(_hyper_cuda_sass_text "${_hyper_cuda_sass_init}")
  set(_hyper_cuda_ptx_text "${_hyper_cuda_ptx_init}")
  message(STATUS "Hyper: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  # One cudart for the whole build.  CUDA's language rules default to the STATIC runtime, so the host-side targets that
  # name a runtime explicitly take CUDA::cudart_static as well where the toolkit ships it: on Linux, CUDA::cudart was
  # the shared library, and an engine that also contained the static runtime still needed the toolkit's lib64 on
  # LD_LIBRARY_PATH (or a copy of libcudart.so* beside it).  MSVC keeps the shared import: cudart_static.lib is built
  # with /MT and cannot be mixed into this /MD engine without a default-library conflict, and the ready-made Windows
  # engine links as it always has (#585 keeps the CUDA 12 experimental build on the shared runtime alone).
  if(NOT MSVC AND TARGET CUDA::cudart_static)
    set(_hyper_gpu_runtime_target CUDA::cudart_static)
  else()
    set(_hyper_gpu_runtime_target CUDA::cudart)
  endif()
  set(_hyper_gpu_blas_target CUDA::cublas)
  set(_hyper_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

# A template file in the source tree would be a second new file for three lists; file(GENERATE) writes the header at
# generate time, before any compile, into the build tree.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/hyper_build_arch.h" CONTENT
"// Generated by CMakeLists.txt from CMAKE_CUDA_ARCHITECTURES; do not edit.
#pragma once
#define HYPER_CUDA_BUILD ${HYPER_CUDA_BUILD}
#define HYPER_CUDA_SASS_ARCHS { ${_hyper_cuda_sass_init} }
#define HYPER_CUDA_PTX_ARCHS { ${_hyper_cuda_ptx_init} }
#define HYPER_CUDA_SASS_TEXT \"${_hyper_cuda_sass_text}\"
#define HYPER_CUDA_PTX_TEXT \"${_hyper_cuda_ptx_text}\"
")

# Only device.cu includes the generated header, so only its compile line grows an include directory: putting it on
# hyper_core itself would rebuild every .cu of the library whenever an architecture changes.
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/core/device.cu PROPERTIES
  INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}/generated")

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(hyper_warnings INTERFACE)
target_compile_options(hyper_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  # the twin of -Xcompiler=/W4: nvcc's host pass on GCC / Clang gets the same warning set as the C++ files, so a
  # Linux-only warning in a .cu file cannot pass silently.  Not -Werror unless HYPER_WERROR is on, as for C++.
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Xcompiler=-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Xcompiler=-Wextra>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(HYPER_WERROR)
  target_compile_options(hyper_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- hyper_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(hyper_artifact INTERFACE)
target_include_directories(hyper_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hyper_artifact INTERFACE hyper_warnings)

add_executable(hyper-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(hyper-gguf PRIVATE hyper_artifact)

add_executable(hyper-dequant src/artifact/dequant.cpp)
target_link_libraries(hyper-dequant PRIVATE hyper_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(hyper-dequant PRIVATE HYPER_DEQUANT_SELFTEST)
if(HYPER_BUILD_TESTS)
  add_executable(logit_bias_test tests/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE include)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  # a non-finite logits row cannot be sampled from: the decision must be refused and a finite token left behind
  add_executable(logit_guard_test tests/core/logit_guard_test.cpp)
  target_include_directories(logit_guard_test PRIVATE include)
  add_test(NAME logit_guard_test COMMAND logit_guard_test)
  # the judge's comparisons: the first differing row, a deterministic head, and an exact periodic tail (no GPU)
  add_executable(diff_judge_test tests/core/diff_judge_test.cpp)
  target_include_directories(diff_judge_test PRIVATE include)
  add_test(NAME diff_judge_test COMMAND diff_judge_test)
  # a batch slot's finish reason: a non-finite row wins over every clean one (no GPU)
  add_executable(batch_finish_test tests/core/batch_finish_test.cpp)
  target_include_directories(batch_finish_test PRIVATE include)
  add_test(NAME batch_finish_test COMMAND batch_finish_test)
  # the shell's dispatch table: every supported GGUF string reaches one engine, nothing else does
  add_executable(dispatch_test tests/shell/dispatch_test.cpp)
  target_include_directories(dispatch_test PRIVATE src/hyper/shell)
  add_test(NAME dispatch_test COMMAND dispatch_test)
  # when an expert outside VRAM may be left out: exact on a prompt read, light places only on decode (no GPU)
  add_executable(tail_policy_test tests/core/tail_policy_test.cpp)
  target_include_directories(tail_policy_test PRIVATE include)
  add_test(NAME tail_policy_test COMMAND tail_policy_test)
  # a speculative window's scratch budget, snapshot slots and replay keys (header-only, no GPU)
  add_executable(window_budget_test tests/core/window_budget_test.cpp)
  target_include_directories(window_budget_test PRIVATE include)
  add_test(NAME window_budget_test COMMAND window_budget_test)
  set_tests_properties(window_budget_test PROPERTIES LABELS suite)
  # the adaptive expert-cache policy: decay, reuse rhythm, tiers, cost of a copy, thrash (no GPU)
  add_executable(expert_policy_test tests/core/expert_policy_test.cpp)
  target_include_directories(expert_policy_test PRIVATE include)
  add_test(NAME expert_policy_test COMMAND expert_policy_test)
  # the CUDA architecture rule (header-only, no GPU): SASS minor-version compatibility, PTX JIT, empty = unknown
  add_executable(cuda_arch_test tests/core/cuda_arch_test.cpp)
  target_include_directories(cuda_arch_test PRIVATE include)
  add_test(NAME cuda_arch_test COMMAND cuda_arch_test)
  # the compute lanes the engine builds for: one limit per lane, and the memory refusal (no GPU)
  add_executable(gpu_lane_test tests/core/gpu_lane_test.cpp src/core/gpu_lane.cpp)
  target_include_directories(gpu_lane_test PRIVATE include)
  add_test(NAME gpu_lane_test COMMAND gpu_lane_test)
  # each supported lane's kernel tier (flash / fp16 mma / int8 mma), the switch that pins the portable tier,
  # and the option combinations walked so no single one is left without an implementation (no GPU, no OS calls)
  add_executable(gpu_tier_test tests/core/gpu_tier_test.cpp)
  target_include_directories(gpu_tier_test PRIVATE include)
  add_test(NAME gpu_tier_test COMMAND gpu_tier_test)
  # a family that runs on one card is refused before a layer split is built: Inkling 2's loop cannot be cut
  add_executable(family_split_test tests/core/family_split_test.cpp)
  target_include_directories(family_split_test PRIVATE include)
  add_test(NAME family_split_test COMMAND family_split_test)
  # tests/ - the suite's own laws: lanes, capacity, quality, watchdog.  No GPU, no model, no network.
  # Every one of them is a pure host program so it runs on any machine that built the tree.
  function(hyper_add_suite_test name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE include)
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES LABELS suite)
  endfunction()
  hyper_add_suite_test(lane_occupancy_test tests/gpu/lane_occupancy_test.cpp src/core/gpu_lane.cpp)
  hyper_add_suite_test(kv_footprint_test tests/quality/kv_footprint_test.cpp src/core/gpu_lane.cpp)
  hyper_add_suite_test(quant_roundtrip_test tests/quality/quant_roundtrip_test.cpp)
  hyper_add_suite_test(numerics_test tests/quality/numerics_test.cpp)
  hyper_add_suite_test(capacity_guard_test tests/overload/capacity_guard_test.cpp src/core/gpu_lane.cpp)
  hyper_add_suite_test(tdr_budget_test tests/edge/tdr_budget_test.cpp src/core/gpu_lane.cpp)
  hyper_add_suite_test(hold_quota_test tests/speed/hold_quota_test.cpp)
  hyper_add_suite_test(qwen4_profile_test tests/speed/qwen4_profile_test.cpp)
  target_include_directories(qwen4_profile_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  # the decode profile's arming rule, its bounded window, the report line, and the capture bypass: host-only,
  # no card and no model, so the reason a per-step clock exists is checked in the fast lane
  hyper_add_suite_test(qwen4_profile_decode_test tests/engines/qwen4/model/qwen4_profile_decode_test.cpp)
  target_include_directories(qwen4_profile_decode_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test tests/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE hyper_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE hyper_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the expert hint table (header-only, no GPU): partners, next, decay, bounds, exact size (synthetic)
  add_executable(expert_hint_test tests/core/expert_hint_test.cpp)
  target_include_directories(expert_hint_test PRIVATE src ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME expert_hint_test COMMAND expert_hint_test)
  # the model families (qwen4exp, qwen35moe): the guards, the geometry from metadata, the layout tables (synthetic)
  add_executable(model_family_test tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE hyper_artifact)
  add_test(NAME model_family_test COMMAND model_family_test)
  # how --batch cuts a prompt read into pieces (a layer split with no slot decoding must still reach a BYIELD)
  add_executable(batch_read_test tests/program/batch_read_test.cpp)
  target_include_directories(batch_read_test PRIVATE include)
  add_test(NAME batch_read_test COMMAND batch_read_test)
  # the per-arch picture table: which arches accept --mmproj, and that no projector changes nothing
  add_executable(vision_registry_test tests/arch/vision_registry_test.cpp)
  target_include_directories(vision_registry_test PRIVATE src tests ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME vision_registry_test COMMAND vision_registry_test)
  # the model's geometry from its metadata, and the check against the kernels' compiled shape (synthetic)
  add_executable(gguf_geometry_test tests/core/gguf_geometry_test.cpp)
  target_link_libraries(gguf_geometry_test PRIVATE hyper_artifact)
  add_test(NAME gguf_geometry_test COMMAND gguf_geometry_test)
  # Qwen4-35B-A3B's shape from a synthetic qwen4exp header: geometry and refusals (no GPU, no model)
  add_executable(qwen4_geometry_test tests/core/qwen4_geometry_test.cpp)
  target_include_directories(qwen4_geometry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
 target_compile_definitions(qwen4_geometry_test PRIVATE "GGUF_READER_HEADER=\"artifact/gguf_reader.hpp\"")
  target_link_libraries(qwen4_geometry_test PRIVATE hyper_artifact)
  add_test(NAME qwen4_geometry_test COMMAND qwen4_geometry_test)

  # Qwen4's gated delta net gate (sigmoid, not Qwen3.6's silu): host arithmetic, no GPU, no model
  add_executable(qwen4_gdn_math_test tests/core/qwen4_gdn_math_test.cpp)
  target_include_directories(qwen4_gdn_math_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  add_test(NAME qwen4_gdn_math_test COMMAND qwen4_gdn_math_test)

  # Qwen4's four-stream hyper-connection read/write: host arithmetic, no GPU, no model
  add_executable(qwen4_hc_math_test tests/core/qwen4_hc_math_test.cpp)
  target_include_directories(qwen4_hc_math_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  add_test(NAME qwen4_hc_math_test COMMAND qwen4_hc_math_test)

  # the low-residency cache rules (swap damper, half-life clamp) and that nothing moves at 25 percent or above
  add_executable(qwen4_low_residency_rules_test tests/engines/qwen4/host/qwen4_low_residency_rules_test.cpp)
  target_include_directories(qwen4_low_residency_rules_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_low_residency_rules_test COMMAND qwen4_low_residency_rules_test)

  # step(): a guess is not conditioned on the batched head, and the refusal names what is actually missing
  add_executable(qwen4_steps_guesses_gate_test tests/engines/qwen4/host/qwen4_steps_guesses_gate_test.cpp)
  target_include_directories(qwen4_steps_guesses_gate_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_steps_guesses_gate_test COMMAND qwen4_steps_guesses_gate_test)

  # the KV selection window: 0/0 is exactly today's top-k, and the split is sink + top + local + tail, ascending
  add_executable(qwen4_qsa_window_test tests/engines/qwen4/model/qwen4_qsa_window_test.cpp src/hyper/arch/qwen4/attention/qwen4_qsa.cpp)
  target_include_directories(qwen4_qsa_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_qsa_window_test COMMAND qwen4_qsa_window_test)

  # the CPU/GPU partition of a layer's misses: five call-size buckets, the self-tune, and the no-walls guard
  add_executable(qwen4_cpu_share_test tests/engines/qwen4/host/qwen4_cpu_share_test.cpp)
  target_include_directories(qwen4_cpu_share_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_cpu_share_test COMMAND qwen4_cpu_share_test)

  # the three arms the product path runs with: brain and host KV tier on, tail auto, and one word to turn each off
  add_executable(arms_defaults_test tests/engines/qwen4/host/arms_defaults_test.cpp)
  target_include_directories(arms_defaults_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME arms_defaults_test COMMAND arms_defaults_test)

  # the mixed lane reproduces the host's tail skip exactly, residents exempt, and the lane is admitted with one on
  add_executable(mixed_tail_test tests/engines/qwen4/host/mixed_tail_test.cpp)
  target_include_directories(mixed_tail_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME mixed_tail_test COMMAND mixed_tail_test)

  # the KV prefetch scheduler: fetch order, LRU residency, no double fetch, and a late block is reported not resident
  add_executable(qwen4_kv_prefetch_test tests/engines/qwen4/host/kv_prefetch_scheduler_test.cpp)
  target_include_directories(qwen4_kv_prefetch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_kv_prefetch_test COMMAND qwen4_kv_prefetch_test)

  # the expert slot arithmetic: per-layer strides, the 16-byte alignment, and the mean-slot control that reproduces 1,553
  add_executable(qwen4_cache_slot_size_test tests/engines/qwen4/host/cache_slot_size_test.cpp)
  target_include_directories(qwen4_cache_slot_size_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_cache_slot_size_test COMMAND qwen4_cache_slot_size_test)

  # the 8-row Q4_K host kernel against the scalar reference, with GFLOP/s at one and six threads
  add_executable(qwen4_cpu_q4k8_q4k_test tests/engines/qwen4/host/cpu_q4k8_q4k_test.cpp src/hyper/arch/qwen4/experts/cpu_iq8.cpp)
  target_include_directories(qwen4_cpu_q4k8_q4k_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${_hyper_gg}/include ${_hyper_gg}/src)
  target_link_libraries(qwen4_cpu_q4k8_q4k_test PRIVATE llama hyper_kernels_cpu)
  if(MSVC)
    target_compile_options(qwen4_cpu_q4k8_q4k_test PRIVATE /arch:AVX2)
  else()
    target_compile_options(qwen4_cpu_q4k8_q4k_test PRIVATE -mavx2 -mfma -mf16c)
  endif()
  add_test(NAME qwen4_cpu_q4k8_q4k_test COMMAND qwen4_cpu_q4k8_q4k_test)

  # the 8-row Q5_K host kernel against ggml's own vec_dot, with the arm's three states
  add_executable(qwen4_cpu_q5k_test tests/engines/qwen4/host/cpu_q5k_test.cpp src/hyper/arch/qwen4/experts/cpu_q5k.cpp)
  target_include_directories(qwen4_cpu_q5k_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${_hyper_gg}/include ${_hyper_gg}/src)
  target_link_libraries(qwen4_cpu_q5k_test PRIVATE llama hyper_kernels_cpu)
  if(MSVC)
    target_compile_options(qwen4_cpu_q5k_test PRIVATE /arch:AVX2)
  else()
    target_compile_options(qwen4_cpu_q5k_test PRIVATE -mavx2 -mfma -mf16c)
  endif()
  add_test(NAME qwen4_cpu_q5k_test COMMAND qwen4_cpu_q5k_test)

  # the vector silu epilogue against the std::exp reference: the arm's exact-1 rule, the dispatch
  # refusals, and the measured error bound printed over a swept range (both saturations included)
  add_executable(qwen4_cpu_silu_test tests/engines/qwen4/host/cpu_silu_test.cpp src/hyper/arch/qwen4/experts/cpu_silu.cpp)
  target_include_directories(qwen4_cpu_silu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  target_link_libraries(qwen4_cpu_silu_test PRIVATE llama hyper_kernels_cpu)
  if(MSVC)
    target_compile_options(qwen4_cpu_silu_test PRIVATE /arch:AVX2)
  else()
    target_compile_options(qwen4_cpu_silu_test PRIVATE -mavx2 -mfma)
  endif()
  add_test(NAME qwen4_cpu_silu_test COMMAND qwen4_cpu_silu_test)

  # the vector Q8_K quantizer against ggml's scalar reference: the arm's exact-1 rule, the dispatch
  # refusals, and the measured code diff printed over swept rows (zero blocks, .5 ties, extremes)
  add_executable(qwen4_cpu_quant_test tests/engines/qwen4/host/cpu_quant_test.cpp src/hyper/arch/qwen4/experts/cpu_quant.cpp)
  target_include_directories(qwen4_cpu_quant_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  target_link_libraries(qwen4_cpu_quant_test PRIVATE llama hyper_kernels_cpu)
  if(MSVC)
    target_compile_options(qwen4_cpu_quant_test PRIVATE /arch:AVX2)
  else()
    target_compile_options(qwen4_cpu_quant_test PRIVATE -mavx2 -mfma)
  endif()
  add_test(NAME qwen4_cpu_quant_test COMMAND qwen4_cpu_quant_test)

  # the ported Qwen4 units (2026-12-10): each pins its own arm, its fallback and its arithmetic
  hyper_add_suite_test(moe_fused_iq_test tests/engines/qwen4/host/moe_fused_iq_test.cpp)
  target_include_directories(moe_fused_iq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(moe_persistent_test tests/engines/qwen4/host/moe_persistent_test.cpp)
  target_include_directories(moe_persistent_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(hc_gr_fused_test tests/engines/qwen4/host/hc_gr_fused_test.cpp)
  target_include_directories(hc_gr_fused_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(hc_merge1_test tests/engines/qwen4/host/hc_merge1_test.cpp)
  target_include_directories(hc_merge1_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(attend_two_cells_test tests/engines/qwen4/host/attend_two_cells_test.cpp)
  target_include_directories(attend_two_cells_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(gdn_wide64_test tests/engines/qwen4/host/gdn_wide64_test.cpp)
  target_include_directories(gdn_wide64_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(prefill_mmq_down_test tests/engines/qwen4/host/prefill_mmq_down_test.cpp)
  target_include_directories(prefill_mmq_down_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(fat_build_lanes_test tests/engines/qwen4/host/fat_build_lanes_test.cpp)
  target_include_directories(fat_build_lanes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(hc_plan72_test tests/engines/qwen4/host/hc_plan72_test.cpp)
  target_include_directories(hc_plan72_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  # the per-sequence state table needs its own .cpp compiled in
  add_executable(qwen4_seq_state_test tests/engines/qwen4/host/seq_state_test.cpp src/hyper/arch/qwen4/runtime/multi/seq_state.cpp)
  target_include_directories(qwen4_seq_state_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_seq_state_test COMMAND qwen4_seq_state_test)
  # the PLE-ahead handle needs the PLE reader, prefetch and block compiled in
  add_executable(qwen4_ple_ahead_test tests/engines/qwen4/host/ple_ahead_test.cpp
                                      src/hyper/arch/qwen4/ple/qwen4_ple.cpp
                                      src/hyper/arch/qwen4/ple/reader/qwen4_ple_reader.cpp
                                      src/hyper/arch/qwen4/ple/prefetch/qwen4_ple_prefetch.cpp
                                      src/hyper/arch/qwen4/ple/prefetch/ple_ahead.cpp
                                      src/hyper/arch/qwen4/ple/block/qwen4_ple_block.cpp)
  target_include_directories(qwen4_ple_ahead_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME qwen4_ple_ahead_test COMMAND qwen4_ple_ahead_test)
  # the mapped CPU-tier buffer
  add_executable(qwen4_mapped_tier_test tests/engines/qwen4/host/mapped_tier_test.cpp src/hyper/arch/qwen4/runtime/engine/experts/mapped_tier.cpp)
  target_include_directories(qwen4_mapped_tier_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_mapped_tier_test COMMAND qwen4_mapped_tier_test)
  add_executable(qwen4_video_frames_test tests/engines/qwen4/host/video_frames_test.cpp src/hyper/arch/qwen4/vision/qwen4_video.cpp)
  target_include_directories(qwen4_video_frames_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_video_frames_test COMMAND qwen4_video_frames_test)
  hyper_add_suite_test(qsa_select_radix_test tests/engines/qwen4/host/qsa_select_radix_test.cpp)
  target_include_directories(qsa_select_radix_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(brain_tuned_test tests/engines/qwen4/host/brain_tuned_test.cpp)
  target_include_directories(brain_tuned_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_executable(qwen4_prefill_stats_test tests/engines/qwen4/host/prefill_stats_test.cpp)
  target_include_directories(qwen4_prefill_stats_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_prefill_stats_test COMMAND qwen4_prefill_stats_test)

  # the join map of a layer's CPU expert products: moe_add() joins before the H2D copy and the axpy into fo_,
  # the card lane starts its CPU set behind the landed copy alone with no stream drain, moe() posts early
  # before the split lane and the launches, and layer_tail() consumes fo_ so the join cannot move past it
  hyper_add_suite_test(cpu_join_map_test tests/engines/qwen4/host/cpu_join_map_test.cpp)
  target_include_directories(cpu_join_map_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the prefill staging ring: slot g % STAGE, no reuse of an unsignalled slot, lookahead 2, a late group waits on
  # the GPU and never on the host, an unpinned source goes through the pinned bounce, arm off replays the old order
  add_executable(qwen4_stage_ring_test tests/engines/qwen4/host/stage_ring_test.cpp)
  target_include_directories(qwen4_stage_ring_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  add_test(NAME qwen4_stage_ring_test COMMAND qwen4_stage_ring_test)

  # the prompt chunk's own budget: candidates, the shared byte budget, the 90 percent loan cap and the fallback
  hyper_add_suite_test(chunk_auto_test tests/engines/qwen4/host/chunk_auto_test.cpp)
  target_include_directories(chunk_auto_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the KV slab is one pool for the admitted sequences: 256 MiB at concurrency 1, four shares at four, and a
  # refusal by name with sequences / MiB needed / MiB available when the budget cannot carry them
  add_executable(qwen4_kv_slab_count_test tests/engines/qwen4/host/kv_slab_count_test.cpp)
  target_include_directories(qwen4_kv_slab_count_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_kv_slab_count_test COMMAND qwen4_kv_slab_count_test)

  # per-layer admission bands: the partition totals exactly the pool, empty bands under slots < layers, and the
  # ranked fill plus the no-evict-inside-a-step gate
  hyper_add_suite_test(layer_bands_test tests/engines/qwen4/host/layer_bands_test.cpp
    src/hyper/arch/qwen4/experts/policy/layer_bands.cpp)
  target_include_directories(layer_bands_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the pinned RAM complement: one arena, a flat (layer, expert) index, every non-resident pair read once, and a
  # named fallback when the cap, the free RAM or the lock refuses
  hyper_add_suite_test(expert_complement_test tests/engines/qwen4/host/expert_complement_test.cpp
    src/hyper/arch/qwen4/cache/host/expert_complement.cpp src/hyper/arch/qwen4/platform/memory.cpp)
  target_include_directories(expert_complement_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)

  # a sequence bind is a pointer swap: the plan's laws, and the two halves of alloc_caches()
  add_executable(cache_plan_bind_test tests/engines/qwen4/host/cache_plan_bind_test.cpp)
  target_include_directories(cache_plan_bind_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME cache_plan_bind_test COMMAND cache_plan_bind_test)

  # the PLE block hashes each row from that row's own sequence: the row rule, the dispatch and the arm's gate
  add_executable(ple_row_dispatch_test tests/engines/qwen4/host/ple_row_dispatch_test.cpp)
  target_include_directories(ple_row_dispatch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME ple_row_dispatch_test COMMAND ple_row_dispatch_test)

  # the sm_86 draft-confidence default is off, and only lane 86 with an untouched flag can take it
  add_executable(qwen4_mtp_sm86_default_test tests/engines/qwen4/host/mtp_sm86_default_test.cpp)
  target_include_directories(qwen4_mtp_sm86_default_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_mtp_sm86_default_test COMMAND qwen4_mtp_sm86_default_test)

  # Qwen4's shared expert fused for decode: the fused reference against a double oracle and the split six steps
  # over the same synthetic Q8_0 / Q8_1 bytes (host only, no GPU, no model)
  hyper_add_suite_test(qwen4_shexp_test tests/core/qwen4_shexp_test.cpp)
  target_include_directories(qwen4_shexp_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)

  # how --cpu-threads and its deprecated alias --cpu-cores read a logical processor count, list and
  # ranges, with no GPU, no model and no engine (host only)
  hyper_add_suite_test(cpu_pin_list_test tests/core/cpu_pin_list_test.cpp)
  target_include_directories(cpu_pin_list_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)

  # the expert staging path's host plan (copy count, chunk bounds, fill width, the kept round) with no card:
  # a pool expert is two copies with the change on, three in the control arm and for a mapped expert
  hyper_add_suite_test(stage_plan_test tests/core/stage_plan_test.cpp)
  target_include_directories(stage_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)

  # the developer metrics line (HYPER_DEV_LOG): exact key order, rounding, no space in a value,
  # and the switch itself off for unset/0/false, on for 1/on/true (host only, no GPU, no model)
  hyper_add_suite_test(dev_log_test tests/core/dev_log_test.cpp src/hyper/arch/qwen4/runtime/dev_log.cpp)
  target_include_directories(dev_log_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)

  # the net-load class table: one row a memory class, tier sums, floors, names (no GPU, no model)
  hyper_add_suite_test(net_load_classes_test tests/core/net_load_classes_test.cpp src/hyper/arch/qwen4/runtime/net_load/classes.cpp)
  target_include_directories(net_load_classes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the net-load report: exact line and detail text, MiB flooring, (tier, name) order (no GPU, no model)
  hyper_add_suite_test(net_load_report_test tests/core/net_load_report_test.cpp src/hyper/arch/qwen4/runtime/net_load/classes.cpp src/hyper/arch/qwen4/runtime/net_load/report.cpp)
  target_include_directories(net_load_report_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the persisted expert heat map: round trip, hash identity, trim/sanitize, refusals (no GPU, no model)
  hyper_add_suite_test(heat_map_test tests/core/heat_map_test.cpp src/hyper/arch/qwen4/experts/brain/heat_map.cpp)
  target_include_directories(heat_map_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the expert C/W/B/P state machine: promotion, demotion, exploration, deterministic replay (no GPU)
  hyper_add_suite_test(expert_tiers_test tests/core/expert_tiers_test.cpp src/hyper/arch/qwen4/experts/brain/tiers.cpp)
  target_include_directories(expert_tiers_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the draft-fed expert prediction: a verify window's guesses are future token-window inputs, and the
  # context predictor may propose their experts without ever teaching a table (no GPU, no model)
  hyper_add_suite_test(draft_prefetch_test tests/core/draft_prefetch_test.cpp
    src/hyper/arch/qwen4/experts/policy/value.cpp
    src/hyper/arch/qwen4/experts/policy/admit.cpp
    src/hyper/arch/qwen4/experts/policy/evict.cpp
    src/hyper/arch/qwen4/experts/policy/predictors.cpp)
  target_include_directories(draft_prefetch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the KV host tier's residency: the VRAM slot pool, CLOCK, overflow, the Vram/Ram/Nvme tiers (no GPU)
  hyper_add_suite_test(kv_page_table_test tests/core/kv_page_table_test.cpp src/hyper/arch/qwen4/cache/kv_host/page_table.cpp)
  target_include_directories(kv_page_table_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the prompt MoE count loop lifted to a pure helper: the arithmetic the engine must match (no GPU, no model)
  hyper_add_suite_test(qwen4_moe_count_parity_test tests/core/qwen4_moe_count_parity_test.cpp)
  target_include_directories(qwen4_moe_count_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the KV host prefix index: content-addressed keys, exact ids on a hash hit, collisions refused (no GPU)
  hyper_add_suite_test(kv_prefix_test tests/core/kv_prefix_test.cpp src/hyper/arch/qwen4/cache/kv_host/prefix.cpp)
  target_include_directories(kv_prefix_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the KV host cross-conversation LRU: touch order, pin never evicted, oldest unpinned victim (no GPU)
  hyper_add_suite_test(kv_lru_test tests/core/kv_lru_test.cpp src/hyper/arch/qwen4/cache/kv_host/lru.cpp)
  target_include_directories(kv_lru_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the draft ring: its own KV region, exact rollback to the marker, wrap, over-rollback refused (no GPU)
  hyper_add_suite_test(kv_draft_ring_test tests/core/kv_draft_ring_test.cpp src/hyper/arch/qwen4/cache/kv_host/draft_ring.cpp)
  target_include_directories(kv_draft_ring_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the KV host arena: the pinned authoritative bytes, block copies, bounds, page alignment (no GPU)
  hyper_add_suite_test(kv_arena_test tests/core/kv_arena_test.cpp src/hyper/arch/qwen4/cache/kv_host/arena.cpp)
  target_include_directories(kv_arena_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the KV host tier conductor: host planes always written, the QSA selection placed in the slab,
  # position -> slab row mapping, overflow, deterministic victim (no GPU)
  hyper_add_suite_test(kv_tier_test tests/core/kv_tier_test.cpp src/hyper/arch/qwen4/cache/kv_host/kv_tier.cpp src/hyper/arch/qwen4/cache/kv_host/page_table.cpp src/hyper/arch/qwen4/cache/kv_host/arena.cpp)
  target_include_directories(kv_tier_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
hyper_add_suite_test(balancer_test tests/core/balancer_test.cpp
  src/hyper/arch/qwen4/runtime/net_load/balancer.cpp src/hyper/arch/qwen4/runtime/net_load/batch.cpp
  src/hyper/arch/qwen4/runtime/net_load/classes.cpp)
target_include_directories(balancer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  # the raw key three-tier store: ring -> RAM -> NVMe, exact bytes, tier per row, pooled drop (no GPU)
  hyper_add_suite_test(qwen4_raw_store_test tests/core/qwen4_raw_store_test.cpp
    src/hyper/arch/qwen4/attention/qsa/tier.cpp
    src/hyper/arch/qwen4/attention/qsa/raw_store.cpp)
  target_include_directories(qwen4_raw_store_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper
                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the placement solver: one answer per machine from measured rates, the 4-24 GB
  # ladder, the named shortfall, per-step classes off NVMe, determinism (no GPU)
  hyper_add_suite_test(solver_test tests/core/solver_test.cpp
    src/hyper/arch/qwen4/runtime/net_load/solver.cpp
    src/hyper/arch/qwen4/runtime/net_load/classes.cpp)
  target_include_directories(solver_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the fit report: roomy/tight/degraded/refused with advice and depth recommendations (no GPU)
  hyper_add_suite_test(fit_test tests/core/fit_test.cpp src/hyper/arch/qwen4/runtime/net_load/classes.cpp src/hyper/arch/qwen4/runtime/net_load/fit.cpp src/hyper/arch/qwen4/runtime/net_load/solver.cpp)
  target_include_directories(fit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the startup probe: bytes/delay, best of two, a failed lane named, finite step (no GPU, no model)
  hyper_add_suite_test(probe_test tests/core/probe_test.cpp src/hyper/arch/qwen4/runtime/net_load/probe.cpp)
  target_include_directories(probe_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the per-step byte budget: over-budget/deadline refusal, one-direction steps, EWMA, stalls, slack (no GPU)
  hyper_add_suite_test(traffic_test tests/core/traffic_test.cpp src/hyper/arch/qwen4/runtime/net_load/traffic.cpp)
  target_include_directories(traffic_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the aggressive-offload arbiter: the copy-back law, eviction by value per byte with
  # RAM before NVMe, deterministic ties, the shortfall by name (no GPU, no model)
  hyper_add_suite_test(arbiter_test tests/core/arbiter_test.cpp src/hyper/arch/qwen4/runtime/net_load/arbiter.cpp src/hyper/arch/qwen4/runtime/net_load/classes.cpp)
  target_include_directories(arbiter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the raw key cold tier's fixed-page file: exact pages, dense ids, truncation refused (no GPU)
  hyper_add_suite_test(disk_page_io_test tests/core/disk_page_io_test.cpp src/hyper/arch/qwen4/cache/disk/page_io.cpp)
  target_include_directories(disk_page_io_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

hyper_add_suite_test(disk_tier_test tests/core/disk_tier_test.cpp
  src/hyper/arch/qwen4/cache/disk/expert_file.cpp src/hyper/arch/qwen4/cache/disk/park.cpp
  src/hyper/arch/qwen4/cache/disk/queue.cpp src/hyper/arch/qwen4/cache/disk/bounce.cpp)
target_include_directories(disk_tier_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the indexer cache split plan: pooled in VRAM, raw in a host tier with a one-window VRAM ring, host only
  add_executable(qwen4_idx_tier_test tests/core/qwen4_idx_tier_test.cpp
                                            src/hyper/arch/qwen4/attention/qsa/tier.cpp)
  target_include_directories(qwen4_idx_tier_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper
                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_idx_tier_test COMMAND qwen4_idx_tier_test)

  # the activation matrices: signature geometry, replace at threshold, eviction, loop detection, determinism (no GPU)
  hyper_add_suite_test(activation_test tests/core/activation_test.cpp src/hyper/arch/qwen4/experts/brain/activation.cpp)
  target_include_directories(activation_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the park store: identity-checked resume, page truncation, verify, failed park leaves no file (no GPU)
  if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  # Qwen4's head tile: ROWS weight rows a block against one activation, bitwise equal to the one-row launch
  add_executable(qwen4_head_tile_parity_test tests/engines/qwen4/kernels/head_tile_parity_test.cu src/hyper/arch/qwen4/kernels/misc/kernels.cu)
  target_include_directories(qwen4_head_tile_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_head_tile_parity_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_head_tile_parity_test COMMAND qwen4_head_tile_parity_test)
  set_tests_properties(qwen4_head_tile_parity_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4's fused grouped MoE: gate+up+SwiGLU+Q8_1 then down, byte-exact to the unfused sequence
add_executable(qwen4_moe_fused_parity_test tests/engines/qwen4/kernels/moe_fused_parity_test.cu
  src/hyper/arch/qwen4/kernels/misc/kernels.cu src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
target_include_directories(qwen4_moe_fused_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/tests/lib ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_moe_fused_parity_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_moe_fused_parity_test COMMAND qwen4_moe_fused_parity_test)
set_tests_properties(qwen4_moe_fused_parity_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4 native rows-down: exact per-expert row counts, bit-equal to native_q5_k_mmvq row by row
add_executable(qwen4_mmvq_rows_down_parity_test tests/engines/qwen4/kernels/mmvq_rows_down_parity_test.cu
  src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
target_include_directories(qwen4_mmvq_rows_down_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/tests/lib ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_mmvq_rows_down_parity_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_mmvq_rows_down_parity_test COMMAND qwen4_mmvq_rows_down_parity_test)
set_tests_properties(qwen4_mmvq_rows_down_parity_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4 act Q8_1 epilogue: fused act+quantize memcmp Q8_1 and bit-equal vs act-then-quantize sequence
add_executable(qwen4_act_q8_1_parity_test tests/engines/qwen4/kernels/act_q8_1_parity_test.cu
  src/hyper/arch/qwen4/kernels/misc/kernels.cu)
target_include_directories(qwen4_act_q8_1_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/tests/lib ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_act_q8_1_parity_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_act_q8_1_parity_test COMMAND qwen4_act_q8_1_parity_test)
set_tests_properties(qwen4_act_q8_1_parity_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4 fused IQ MoE (IQ4_XS gate/up + Q5_K down): bit-equal vs native unfused sequence, memcmp
add_executable(qwen4_moe_fused_iq_parity_test tests/engines/qwen4/kernels/moe_fused_iq_parity_test.cu
  src/hyper/arch/qwen4/kernels/moe/moe_fused_iq.cu src/hyper/arch/qwen4/kernels/misc/kernels.cu src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
target_include_directories(qwen4_moe_fused_iq_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/tests/lib ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_moe_fused_iq_parity_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_moe_fused_iq_parity_test COMMAND qwen4_moe_fused_iq_parity_test)
set_tests_properties(qwen4_moe_fused_iq_parity_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  # Qwen4's host KV gather: one kernel moves every planned block of every plane from the pinned host
  # arena into the slab and maps its rows; a second plan leaves an untouched slot byte for byte alone.
  add_executable(qwen4_kv_host_gather_test tests/engines/qwen4/model/kv_host_gather_test.cu src/hyper/arch/qwen4/cache/kv_host/gather.cu)
  target_include_directories(qwen4_kv_host_gather_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_kv_host_gather_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_kv_host_gather_test COMMAND qwen4_kv_host_gather_test)
  set_tests_properties(qwen4_kv_host_gather_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  # Qwen4's CPU rows in mapped pinned memory: the host writes a layer's rows straight into the ring, the device
  # reads them back byte for byte, and a slot nobody touched reads as zeros (the pinning is honest)
  add_executable(qwen4_cpu_mapped_rows_test tests/engines/qwen4/kernels/cpu_mapped_rows_test.cu
    src/hyper/arch/qwen4/runtime/doorbell.cu)
  target_include_directories(qwen4_cpu_mapped_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_cpu_mapped_rows_test PRIVATE ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_cpu_mapped_rows_test COMMAND qwen4_cpu_mapped_rows_test)
  set_tests_properties(qwen4_cpu_mapped_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4's tier plan: the card's plan equals a host reference, the tier combine is add_scaled's bits when all
# resident, and a 3-entry delta travels as arguments while a 300-entry delta travels as a span copy
add_executable(qwen4_tier_plan_parity_test tests/engines/qwen4/kernels/tier_plan_parity_test.cu
  src/hyper/arch/qwen4/kernels/misc/kernels.cu src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
target_include_directories(qwen4_tier_plan_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/tests/lib ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_tier_plan_parity_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_tier_plan_parity_test COMMAND qwen4_tier_plan_parity_test)
set_tests_properties(qwen4_tier_plan_parity_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4's KV selection window on the CARD: every shape selects the same block list the host oracle selects, and
# the 0/0 arm is exactly today's full top-k
add_executable(qwen4_qsa_device_window_test tests/engines/qwen4/model/qwen4_qsa_device_window_test.cu
  src/hyper/arch/qwen4/attention/qwen4_qsa.cpp src/hyper/arch/qwen4/attention/qsa/pool.cu
  src/hyper/arch/qwen4/attention/qsa/score.cu src/hyper/arch/qwen4/attention/qsa/select.cu
  src/hyper/arch/qwen4/attention/qsa/cache.cu)
target_include_directories(qwen4_qsa_device_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_qsa_device_window_test PRIVATE ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_qsa_device_window_test COMMAND qwen4_qsa_device_window_test)
set_tests_properties(qwen4_qsa_device_window_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4's split argmax: bit-identical to the serial scan including ties, NaN and -inf, and faster at 151,936
add_executable(qwen4_argmax_multi_test tests/engines/qwen4/kernels/argmax_multi_test.cu
  src/hyper/arch/qwen4/drafter/argmax_multi.cu src/hyper/arch/qwen4/platform/device.cu)
target_include_directories(qwen4_argmax_multi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4
  ${CMAKE_CURRENT_BINARY_DIR}/generated ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_argmax_multi_test PRIVATE ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_argmax_multi_test COMMAND qwen4_argmax_multi_test)
set_tests_properties(qwen4_argmax_multi_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# The PLE block run a row at a time on its own position ring: a row is its own ring's single-row call bit for
# bit, and neither ring is changed outside its own row's slot
add_executable(qwen4_ple_row_ring_test tests/core/qwen4_ple_row_ring_test.cpp
  src/hyper/arch/qwen4/ple/qwen4_ple_block.cu)
target_include_directories(qwen4_ple_row_ring_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_ple_row_ring_test PRIVATE ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_ple_row_ring_test COMMAND qwen4_ple_row_ring_test)
set_tests_properties(qwen4_ple_row_ring_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4's one-launch router: ids and weights equal the gemv+softmax+top-k sequence, including ties and a
# duplicate-score row, and the launch count for a routing call drops from 3 to 1
add_executable(qwen4_router_fused_test tests/engines/qwen4/kernels/router_fused_test.cu
  src/hyper/arch/qwen4/experts/router_fused.cu src/hyper/arch/qwen4/runtime/doorbell.cu)
target_include_directories(qwen4_router_fused_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_router_fused_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_router_fused_test COMMAND qwen4_router_fused_test)
set_tests_properties(qwen4_router_fused_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4's shared expert as the 9th row of the routed grid: the same numbers as 8 routed rows plus the separate
# shared launch, and 4 launches fewer a layer
add_executable(qwen4_moe_shexp_fold_test tests/engines/qwen4/kernels/moe_shexp_fold_test.cu
  src/hyper/arch/qwen4/experts/shexp_fold.cu src/hyper/arch/qwen4/kernels/misc/kernels.cu
  src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
target_include_directories(qwen4_moe_shexp_fold_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/lib ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_moe_shexp_fold_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_moe_shexp_fold_test COMMAND qwen4_moe_shexp_fold_test)
set_tests_properties(qwen4_moe_shexp_fold_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4's fused pair on the PROMPT grouped path: the same bytes as the unfused sequence at 64 and 256 rows, and
# a class's launch count drops from 4 to 2
add_executable(qwen4_moe_fused_prompt_parity_test tests/engines/qwen4/kernels/moe_fused_prompt_parity_test.cu
  src/hyper/arch/qwen4/kernels/misc/kernels.cu src/hyper/arch/qwen4/kernels/native/native_mmvq.cu)
target_include_directories(qwen4_moe_fused_prompt_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/tests/lib ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_moe_fused_prompt_parity_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_moe_fused_prompt_parity_test COMMAND qwen4_moe_fused_prompt_parity_test)
set_tests_properties(qwen4_moe_fused_prompt_parity_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
# Qwen4's two launch-saving hyper-connection arms: each gives the default read's bytes, and the two-launch arm
# issues 2 launches where the default issues 3
add_executable(qwen4_hc_two_launch_test tests/engines/qwen4/model/qwen4_hc_two_launch_test.cu
  src/hyper/arch/qwen4/hyper_connections/qwen4_hc.cu)
target_include_directories(qwen4_hc_two_launch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4
  ${CMAKE_CURRENT_SOURCE_DIR}/tests/lib ${_hyper_gpu_include_directories})
target_link_libraries(qwen4_hc_two_launch_test PRIVATE ${_hyper_gpu_runtime_target})
add_test(NAME qwen4_hc_two_launch_test COMMAND qwen4_hc_two_launch_test)
set_tests_properties(qwen4_hc_two_launch_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

hyper_add_suite_test(kv_park_store_test tests/core/kv_park_store_test.cpp
    src/hyper/arch/qwen4/cache/kv_host/park_store.cpp
    src/hyper/arch/qwen4/cache/disk/park.cpp
    src/hyper/arch/qwen4/cache/kv_host/prefix.cpp
    src/hyper/arch/qwen4/cache/kv_host/lru.cpp)
  target_include_directories(kv_park_store_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the net-load transfer scheduler: EDF within class, mandatory before warm before guess, drop/late (no GPU)
  hyper_add_suite_test(net_load_schedule_test tests/core/net_load_schedule_test.cpp src/hyper/arch/qwen4/runtime/net_load/schedule.cpp)
  target_include_directories(net_load_schedule_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the scheduler glue: the engine's channel->class mapping and deadline arithmetic (no GPU)
  hyper_add_suite_test(net_load_schedule_glue_test tests/core/net_load_schedule_glue_test.cpp)
  target_include_directories(net_load_schedule_glue_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the multi-layer expert preload planner: value by distance, resident skip, depth, stability (no GPU)
  hyper_add_suite_test(expert_preload_test tests/core/expert_preload_test.cpp src/hyper/arch/qwen4/experts/brain/preload.cpp)
  target_include_directories(expert_preload_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the auto memory policy: every share from measured hardware, the graceful ladder, no refusal while dense fits
  hyper_add_suite_test(net_load_policy_test tests/core/net_load_policy_test.cpp src/hyper/arch/qwen4/runtime/net_load/policy.cpp)
  target_include_directories(net_load_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the conductor: observe -> depth -> preloads -> evicts, one authority, deterministic (no GPU)
  hyper_add_suite_test(expert_conductor_test tests/core/expert_conductor_test.cpp src/hyper/arch/qwen4/experts/brain/conductor.cpp src/hyper/arch/qwen4/experts/brain/preload.cpp src/hyper/arch/qwen4/experts/brain/tiers.cpp src/hyper/arch/qwen4/runtime/net_load/schedule.cpp)
  target_include_directories(expert_conductor_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the census contract: 20 classes, no duplicate, sums, honest zero rows, the report line (no GPU)
  hyper_add_suite_test(net_load_census_test tests/core/net_load_census_test.cpp src/hyper/arch/qwen4/runtime/net_load/classes.cpp src/hyper/arch/qwen4/runtime/net_load/report.cpp)
  target_include_directories(net_load_census_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the brain wiring contract: depth from copy/layer time, clamped to the views, deterministic (no GPU)
  hyper_add_suite_test(expert_brain_wiring_test tests/core/expert_brain_wiring_test.cpp src/hyper/arch/qwen4/experts/brain/conductor.cpp src/hyper/arch/qwen4/experts/brain/preload.cpp src/hyper/arch/qwen4/experts/brain/tiers.cpp src/hyper/arch/qwen4/runtime/net_load/schedule.cpp)
  target_include_directories(expert_brain_wiring_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # the policy wiring contract: the -2 default yields a pool and a nonzero prefetch depth (no GPU)
  hyper_add_suite_test(net_load_wiring_test tests/core/net_load_wiring_test.cpp src/hyper/arch/qwen4/runtime/net_load/policy.cpp)
  target_include_directories(net_load_wiring_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)

  # HYPER_WINDOW_HALVES: the value decides, and an arch's refusal is final (the halves bug)
  hyper_add_suite_test(halves_policy_test tests/core/halves_policy_test.cpp)
  target_include_directories(halves_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  target_compile_definitions(halves_policy_test PRIVATE
                             HYPER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

  # the decode step histogram (HYPER_DEV_LOG): percentiles, the worst step, and the tail count
  hyper_add_suite_test(dev_steps_test tests/core/dev_steps_test.cpp src/hyper/arch/qwen4/runtime/dev_steps.cpp)
  target_include_directories(dev_steps_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)

  # the dense attention row chunk and the QSA scored-block band: the two per-call prefill sizing rules
  # (host only, no GPU, no model)
  hyper_add_suite_test(qwen4_prefill_rules_test tests/core/qwen4_prefill_rules_test.cpp)
  target_include_directories(qwen4_prefill_rules_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)

  # a prompt read's residual: the grouped path for a multi-stream family, and its control arm
  hyper_add_suite_test(read_policy_test tests/core/read_policy_test.cpp)
  target_include_directories(read_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  target_compile_definitions(read_policy_test PRIVATE
                             HYPER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

  # the conversation cache's answer-end checkpoint defaults on; an explicit false value is the control
  hyper_add_suite_test(cache_policy_test tests/core/cache_policy_test.cpp)
  target_include_directories(cache_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)

  # the default-on arms: the router fence spin, and the one rule every one of them shares
  hyper_add_suite_test(env_policy_test tests/core/env_policy_test.cpp)
  target_include_directories(env_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  target_compile_definitions(env_policy_test PRIVATE
                             HYPER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

  # the startup storybook (HYPER_DEV_LOG's DEV_ENV header): fixed key order, spaces folded,
  # unknown for a failed read, HYPER_* sorted, and the same switch as the request line
  # (host only, no GPU, no model; the CUDA half stays out of this target)
  hyper_add_suite_test(dev_env_test tests/core/dev_env_test.cpp src/hyper/arch/qwen4/runtime/dev_env.cpp src/hyper/arch/qwen4/runtime/dev_log.cpp)
  target_include_directories(dev_env_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)

  # Qwen4's hyper-connection fusions: the gated mean with h0's Q8_1 image, and the write-back with the next
# read's norm and its image, each against the calls it replaces, byte for byte.  Needs a card; skips (77).
if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  add_executable(qwen4_hc_fused_test tests/core/qwen4_hc_fused_test.cu src/hyper/arch/qwen4/hyper_connections/qwen4_hc.cu src/hyper/kernels.cu)
  target_include_directories(qwen4_hc_fused_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                         ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_hc_fused_test PRIVATE hyper_kernels ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_hc_fused_test COMMAND qwen4_hc_fused_test)
  set_tests_properties(qwen4_hc_fused_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

# Qwen4's two-launch hyper-connection read (norm, down, inject, up, gated mean, optional write-back), the
# whole read against the five calls it replaces, byte for byte, at rows 1, 2, 3 and 8.  Needs a card; skips (77).
if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  add_executable(qwen4_hc2_test tests/core/qwen4_hc2_test.cu src/hyper/arch/qwen4/hyper_connections/qwen4_hc2.cu src/hyper/arch/qwen4/hyper_connections/qwen4_hc.cu)
  target_include_directories(qwen4_hc2_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                     ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                     ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_hc2_test PRIVATE hyper_kernels ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_hc2_test COMMAND qwen4_hc2_test)
  set_tests_properties(qwen4_hc2_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()


# Qwen4 block 40's input pack: [enorm(token) ; hnorm(stream)] order, streams independent, row bound
  add_executable(qwen4_mtp_test tests/core/qwen4_mtp_test.cpp)
  target_include_directories(qwen4_mtp_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  add_test(NAME qwen4_mtp_test COMMAND qwen4_mtp_test)

  # Qwen4 block 40's batched attention is wired for n rows, --batch-mtp is no longer refused, and no batched
  # guess is advertised before the engine hook can batch one (host only, no GPU, no model)
  add_executable(qwen4_block_batch_test tests/core/qwen4_block_batch_test.cpp)
  target_include_directories(qwen4_block_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  target_link_libraries(qwen4_block_batch_test PRIVATE hyper_artifact)
  add_test(NAME qwen4_block_batch_test COMMAND qwen4_block_batch_test)

  # Qwen4's saved session rows: the indexer cache beside the KV rows, whole and partial restore, the row
  # stride that refuses an older state, and the one-shift position rule (host only, no GPU, no model)
  add_executable(qwen4_state_test tests/core/qwen4_state_test.cpp)
  target_include_directories(qwen4_state_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  target_link_libraries(qwen4_state_test PRIVATE hyper_artifact)
  add_test(NAME qwen4_state_test COMMAND qwen4_state_test)

  # Qwen4's mask selection stride against a --qsa-top override, the dense selection below one block, and the
  # --batch-mtp gate (accepted, with the engine hook still named) (host only, no GPU, no model)
  add_executable(qwen4_selection_test tests/core/qwen4_selection_test.cpp)
  target_include_directories(qwen4_selection_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  target_link_libraries(qwen4_selection_test PRIVATE hyper_artifact)
  add_test(NAME qwen4_selection_test COMMAND qwen4_selection_test)

  # Qwen4's one-pass MoE route against the repeated search: random logits, ties, renormalisation (host only)
  add_executable(qwen4_route_test tests/core/qwen4_route_test.cpp)
  target_include_directories(qwen4_route_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  target_link_libraries(qwen4_route_test PRIVATE hyper_artifact)
  add_test(NAME qwen4_route_test COMMAND qwen4_route_test)

  # main.cpp's two Qwen4 environment flags: --ple-cache-mb and --qsa-top parse, refuse and write the
  # variables the unit reads (host only, no GPU, no model)
  add_executable(main_cli_env_test tests/core/main_cli_env_test.cpp)
  target_include_directories(main_cli_env_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  add_test(NAME main_cli_env_test COMMAND main_cli_env_test)

  # Which Qwen4 layers may have their launches recorded and replayed, and the wiring that puts the rule on the
  # layers and bands an attention recording by room() (host only, no GPU, no model)
  add_executable(qwen4_replay_test tests/core/qwen4_replay_test.cpp)
  target_include_directories(qwen4_replay_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  add_test(NAME qwen4_replay_test COMMAND qwen4_replay_test)

  # the auto layer split's minimum stage size (#1616): header-only rule, no GPU
  add_executable(split_rules_test tests/program/split_rules_test.cpp)
  target_include_directories(split_rules_test PRIVATE include)
  add_test(NAME split_rules_test COMMAND split_rules_test)

  # the default CPU prefill share is not armed when every expert is resident (#1595): header-only rule, no GPU
  add_executable(share_rules_test tests/prefill/share_rules_test.cpp)
  target_include_directories(share_rules_test PRIVATE include)
  add_test(NAME share_rules_test COMMAND share_rules_test)

  # the Windows HIP auto prefill chunk cap (#1630) and the commit-limit verdict (#1607): header-only, no GPU
  add_executable(host_limits_test tests/platform/host_limits_test.cpp)
  target_include_directories(host_limits_test PRIVATE include)
  add_test(NAME host_limits_test COMMAND host_limits_test)

  # a model path that is UTF-8 and past MAX_PATH opens through the reader's own helper (Windows CreateFileW
  # with the extended-length prefix; plain open() elsewhere): a temp tree, no model, no GPU
  add_executable(utf8_model_path_test tests/core/utf8_model_path_test.cpp)
  target_include_directories(utf8_model_path_test PRIVATE include)
  add_test(NAME utf8_model_path_test COMMAND utf8_model_path_test)

  # fixes-engine-runtime item 2: a region larger than RLIMIT_MEMLOCK keeps and reports the bytes it
  # did lock.  Linux only; elsewhere the program prints the reason and exits 0.  No GPU.
  add_executable(platform_memory_partial_test tests/platform/memory_partial_test.cpp src/platform/memory.cpp)
  target_include_directories(platform_memory_partial_test PRIVATE include)
  add_test(NAME platform_memory_partial_test COMMAND platform_memory_partial_test)

  # fixes-engine-runtime item 4: a path with non-ASCII UTF-8 bytes opens, writes and reads back
  # through fopen_utf8.  Windows and Linux, no GPU.
  add_executable(utf8_path_test tests/platform/utf8_path_test.cpp)
  target_include_directories(utf8_path_test PRIVATE include)
  add_test(NAME utf8_path_test COMMAND utf8_path_test)

  # fixes-engine-runtime item 3: a session is republished while another handle reads it (Windows
  # needs FILE_SHARE_DELETE and ReplaceFileW in the publish).  Host-only, no GPU.  Registered next
  # to the other conversation tests (HYPER_BUILD_CONVERSATION_TESTS) as conversation_share_test.
endif()

# fixes-build items 1-2: an unsupported CUDA architecture is refused by the configure itself, with
# its own sentence.  The script skips with a printed reason when no CUDA toolkit is present.
# (fixes-engine-runtime item 3's test, conversation_share_test, is registered above with the other
# conversation tests.)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/run/configure_arch_gate.py")
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME configure_arch_gate
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/run/configure_arch_gate.py
              --cmake ${CMAKE_COMMAND} --source ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(configure_arch_gate PROPERTIES TIMEOUT 300 LABELS suite)
  else()
    message(STATUS "Hyper tests: no Python3 interpreter found; configure_arch_gate is not registered")
  endif()
endif()

# ---- hyper_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(hyper_plan INTERFACE)
target_include_directories(hyper_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hyper_plan INTERFACE hyper_warnings)

add_executable(hyper-plan src/plan/plan_main.cpp)
target_link_libraries(hyper-plan PRIVATE hyper_plan)

# ---- pinned ggml source: the i-quant kernels' block layouts and codebook grids ----
# ggml-common.h (MIT) is llama.cpp's, and the kernels include it from its source tree.  The tree is a local
# checkout with -DHYPER_GGML_DIR=..., otherwise the pinned upstream commit; there is no copy in this repository.
set(HYPER_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(HYPER_NATIVE_EXPERTS OR HYPER_ENABLE_CUDA OR HYPER_ENABLE_HIP)
  if(HYPER_GGML_DIR)
    set(_hyper_gg ${HYPER_GGML_DIR}/ggml)
    set(_hyper_llama_root ${HYPER_GGML_DIR})
  else()
    include(FetchContent)
    # Source tarball at the pinned commit, not a git clone: 36 MB instead of
    # 1.0 GB of history, and it needs no git at all. The archive is cached by
    # CMake per build folder; set FETCHCONTENT_SOURCE_DIR_HYPER_LLAMACPP to an
    # unpacked tree to skip the download on every clean build.
    FetchContent_Declare(hyper_llamacpp
      URL https://github.com/ggml-org/llama.cpp/archive/3cf03257f219afbe7334045ff7c6a06ac68c627d.tar.gz
      URL_HASH SHA256=c076d7534afa0e5d0ec2a0d425b11e791c16f3de0d727221aea071cef156a280
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_GetProperties(hyper_llamacpp)
    if(NOT hyper_llamacpp_POPULATED)
      FetchContent_Populate(hyper_llamacpp)
    endif()
    set(_hyper_gg ${hyper_llamacpp_SOURCE_DIR}/ggml)
    set(_hyper_llama_root ${hyper_llamacpp_SOURCE_DIR})

    # MSVC has no /arch:SSE4.2 switch, and the pinned ggml asks for it whenever
    # GGML_SSE42 is on â€” every floor turns it on, including avx/avx2/avx512.
    # x64 has SSE2 as its baseline and MSVC emits SSE4.2 intrinsics without an
    # /arch switch, so the flag goes and the GGML_SSE42 define stays.  The patch
    # is idempotent: it only replaces text that is still there.
    if(MSVC AND HYPER_ISA_FLOOR)
      set(_hyper_ggml_cpu_cmake "${_hyper_gg}/src/ggml-cpu/CMakeLists.txt")
      if(EXISTS "${_hyper_ggml_cpu_cmake}")
        file(READ "${_hyper_ggml_cpu_cmake}" _hyper_ggml_cpu_text)
        string(REPLACE "list(APPEND ARCH_FLAGS /arch:SSE4.2)"
          "# MSVC has no /arch:SSE4.2: the SSE4.2 intrinsics use the x64 baseline"
          _hyper_ggml_cpu_patched "${_hyper_ggml_cpu_text}")
        if(NOT _hyper_ggml_cpu_patched STREQUAL _hyper_ggml_cpu_text)
          file(WRITE "${_hyper_ggml_cpu_cmake}" "${_hyper_ggml_cpu_patched}")
        endif()
      endif()
    endif()
  endif()
endif()

# ---- hyper_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(HYPER_ENABLE_CUDA OR HYPER_ENABLE_HIP)
  add_library(hyper_core STATIC src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/core/graph.cpp src/core/weights.cpp
                               src/core/layout.cpp src/core/gpu_lane.cpp)
  target_include_directories(hyper_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(HYPER_ENABLE_CUDA AND HYPER_EXPERIMENTAL_SM60)
    # the runtime device check (src/core/device.cu) admits the cards this build was made for (#236)
    target_compile_definitions(hyper_core PRIVATE HYPER_EXPERIMENTAL_SM60=1)
  endif()
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(hyper_core PUBLIC hyper_plan hyper_warnings ${_hyper_gpu_runtime_target})

  add_executable(hyper-device src/core/device_main.cpp)
  target_link_libraries(hyper-device PRIVATE hyper_core)

  # ---- hyper_kernels (P2.S2) ----
  # Test support only: `hyper` does not link this library.  Each engine compiles the
  # kernels it uses (native_mmvq, fused_gr, ...) inside its own namespace; what remains
  # here is the inherited primitive surface and the parity tests that guard it.
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `hyper_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(hyper_kernels STATIC src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
                          src/kernels/cuda/s_gemv.cu
                          src/kernels/cuda/s2_gemv_quads.cu
                          src/kernels/cuda/s2_gemv_fast.cu
                          src/kernels/cuda/router_top10.cu
                          src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
                          src/kernels/cuda/sampler.cu
                          src/kernels/cuda/s2_gemv_q8.cu
    src/kernels/cuda/s2_expert_grouped.cu
                          src/kernels/cuda/shared_expert.cu
                          src/kernels/cuda/gr.cu
                          src/kernels/cuda/gdn.cu
                          src/kernels/cuda/qsa.cu
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_gr_norm.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/native_gdn.cu
                          src/kernels/cuda/native_gr_postops.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/route_prior.cu
                          src/kernels/cuda/native_gdn_preprocess.cu
                          src/kernels/cuda/native_qsa.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_ple_postops.cu
                          src/kernels/cuda/native_flash_attn.cu
                          src/kernels/cuda/native_qsa_indexer.cu
                          src/kernels/cuda/native_qsa_score.cu
                          src/kernels/cuda/ple.cu
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/kv_stream.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/fused_gr.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/qsa_decode_attn.cu
                          src/kernels/cuda/qsa_prompt_attn.cu
                          src/kernels/cuda/fused_gdn.cu
                          src/kernels/cuda/dequant_bf16.cu
                          src/kernels/cuda/qsa_select.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/iq_kernels.cu
                          src/kernels/ngram.cpp
                          src/ngram/ple_reader.cpp
                          src/platform/direct_file.cpp)
  target_link_libraries(hyper_kernels PUBLIC hyper_core hyper_artifact)
  # Exact gfx1100 prompt scorer (PR1825 method port): optional standalone test,
  # also available where the published source omits tests/.
  option(HYPER_PARITY_GFX1100_QSA_SCORES "Build the exact gfx1100 QSA score/ID check" OFF)
  if(HYPER_ENABLE_HIP AND (HYPER_BUILD_TESTS OR HYPER_PARITY_GFX1100_QSA_SCORES))
    set_source_files_properties(tests/kernels/cuda/qsa_scores_gfx1100_test.cu
                                src/kernels/qsa_scores_gfx1100_parity.cpp PROPERTIES LANGUAGE HIP)
    add_executable(qsa_scores_gfx1100_parity src/kernels/qsa_scores_gfx1100_parity.cpp
                                           tests/kernels/cuda/qsa_scores_gfx1100_test.cu)
    target_include_directories(qsa_scores_gfx1100_parity PRIVATE ${_hyper_gpu_include_directories}
                               ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda)
    target_link_libraries(qsa_scores_gfx1100_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    enable_testing()
    add_test(NAME qsa_scores_gfx1100_parity COMMAND qsa_scores_gfx1100_parity --full)
    set_tests_properties(qsa_scores_gfx1100_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180
      ENVIRONMENT "HYPER_SCORES_THREAD=1;HYPER_SCORES_THREAD_TRACE=1")
  endif()
  # perf-review D-1: the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
  # the tests, or alone with -DHYPER_PARITY_PROMPT_ATTN=ON.  CUDA only: HIP compiles the tensor-core kernel out.
  if((HYPER_BUILD_TESTS OR HYPER_PARITY_PROMPT_ATTN) AND HYPER_ENABLE_CUDA)
    add_executable(qsa_prompt_attn_parity src/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  endif()
  # #512: the top-k's active-block bound (Turing's dispatch, forced on any card by HYPER_TOPK_ACTIVE_ANY) against
  # the capacity rule, selected ids bitwise
  if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
    add_executable(qsa_topk_active_parity src/kernels/qsa_topk_active_parity.cpp)
    target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_topk_active_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
    set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
    # HYPER_QSA_SLOTS: a batch window's scores, top-k and attention as one launch over rows of different slots
    # against one call per row, bitwise (synthetic, no model)
    add_executable(qsa_slots_parity src/kernels/qsa_slots_parity.cpp)
    target_include_directories(qsa_slots_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_slots_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME qsa_slots_parity COMMAND qsa_slots_parity)
    add_test(NAME qsa_slots_parity_lanecell COMMAND qsa_slots_parity)
    set_tests_properties(qsa_slots_parity qsa_slots_parity_lanecell PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_slots_parity_lanecell PROPERTIES ENVIRONMENT "HYPER_ATTN_LANECELL=1")
    # the Daily arm: the Daily's decode attention (HYPER_ATTN_DAILY=1: PR #540's chunk kernel on every card and the bounded
    # merge) against upstream's kernels, bitwise; the production entries checked with the variable off and on
    add_executable(qsa_merge_daily_parity src/kernels/qsa_merge_daily_parity.cpp)
    target_include_directories(qsa_merge_daily_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_merge_daily_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME qsa_merge_daily_parity_default COMMAND qsa_merge_daily_parity)
    add_test(NAME qsa_merge_daily_parity_daily COMMAND qsa_merge_daily_parity)
    set_tests_properties(qsa_merge_daily_parity_default PROPERTIES ENVIRONMENT "HYPER_ATTN_DAILY=0"
                         SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_merge_daily_parity_daily PROPERTIES ENVIRONMENT "HYPER_ATTN_DAILY=1"
                         SKIP_RETURN_CODE 77)
    # the prompt path's block scores on the thread-per-head kernel (Turing) against the warp kernel, bitwise
    add_executable(qsa_scores_parity src/kernels/qsa_scores_parity.cpp)
    target_include_directories(qsa_scores_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_scores_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME qsa_scores_parity COMMAND qsa_scores_parity)
    set_tests_properties(qsa_scores_parity PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "HYPER_SCORES_THREAD=1")
  endif()
  # QSAROWS (docs/internals/QSAROWS.md): what the T rows of a verification window cost in a QSA layer's decode kernels at a long
  # context (block scores, top-k, attention over each row's selection, indexer append), row by row; GPU, synthetic, no
  # model.  Not in the default build: `cmake --build <dir> --target qsa_rows_bench`.
  if(HYPER_ENABLE_CUDA)
    add_executable(qsa_rows_bench EXCLUDE_FROM_ALL src/kernels/qsa_rows_bench.cpp)
    target_include_directories(qsa_rows_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_rows_bench PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  endif()
  # the QSA selection (block scores on the warp kernel and the tensor-core one, top-k): a GPU bench with a
  # scorer-vs-scorer comparison and an FP64 accuracy gate (synthetic, no model); the ctest runs a 32K context under a
  # 262144-cell capacity (the top-k dispatch follows the capacity) and exits non-zero on a failed gate
  if((HYPER_BUILD_TESTS OR HYPER_PARITY_PROMPT_ATTN) AND HYPER_ENABLE_HIP)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    set_source_files_properties(src/kernels/qsa_select_bench.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(qsa_select_bench PRIVATE hyper_kernels hyper_hip_runtime)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    # the FP32 tiled scorer (HYPER_SELECT_SIMT=1) on HIP: FP64 gate and selections against the warp kernel at 131K
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "HYPER_SELECT_SIMT=1")
  endif()
  # the same on CUDA: the tensor-core scorer (sm_80+) or the FP32 tiled one (below sm_80, and forced on any card by
  # HYPER_QSA_WARP=1 in the second test) against the warp kernel and FP64, at 32K and 131K
  if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    target_include_directories(qsa_select_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_select_bench PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "HYPER_QSA_WARP=1;HYPER_SELECT_SIMT=1")
  endif()
  if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)   # the prompt attention on a recorded selection (HYPER_QSA_DUMP)
    add_executable(pa_bench tests/cuda/pa_bench.cpp)
    target_include_directories(pa_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(pa_bench PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, from the pinned
  # ggml source tree)
  target_include_directories(hyper_kernels PRIVATE ${_hyper_gg}/src)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(HYPER_ENABLE_CUDA)
    set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
      src/kernels/cuda/native_gr_norm.cu
      src/kernels/cuda/native_moe.cu
      src/kernels/cuda/native_gdn.cu
      src/kernels/cuda/native_gr_postops.cu
      src/kernels/cuda/native_router.cu
      src/kernels/cuda/native_gdn_preprocess.cu
      src/kernels/cuda/native_qsa.cu
      src/kernels/cuda/native_rope.cu
      src/kernels/cuda/native_ple_postops.cu
      src/kernels/cuda/native_flash_attn.cu
      src/kernels/cuda/native_qsa_indexer.cu
      src/kernels/cuda/native_qsa_score.cu
      PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${HYPER_HIP_GFX906}>,,--use_fast_math>")
  elseif(HYPER_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties(src/kernels/cuda/elementwise.cu src/kernels/cuda/quantize_act.cu
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()

  set(HYPER_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(HYPER_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(HYPER_ENABLE_CUDA AND HYPER_ORACLE_SOURCE_DIR AND HYPER_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_gr_norm native_moe native_gdn native_gr_postops native_router native_gdn_preprocess native_gdn_pipeline native_qsa native_rope native_ple_postops native_flash_attn native_qsa_indexer native_qsa_score)
    add_executable(${parity}_parity bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${HYPER_ORACLE_SOURCE_DIR}/ggml/include" ${_hyper_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "HYPER_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${HYPER_ORACLE_BUILD_DIR}/ggml/src" "${HYPER_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${HYPER_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    if(WIN32)
      set_tests_properties(${parity}_parity PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HYPER_ORACLE_BUILD_DIR}/bin")
    endif()
    endforeach()
  endif()

  if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA AND NOT HYPER_HIP_GFX906)
    add_executable(host_graph_launch_test tests/core/host_graph_launch_test.cu)
    target_include_directories(host_graph_launch_test PRIVATE include)
    target_link_libraries(host_graph_launch_test PRIVATE ${_hyper_gpu_runtime_target} Threads::Threads)
    add_test(NAME host_graph_launch_test COMMAND host_graph_launch_test)
    set_tests_properties(host_graph_launch_test PROPERTIES TIMEOUT 30)
  endif()
  if(HYPER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exchange_storage_test.cpp")
    add_executable(exchange_storage_test tests/core/exchange_storage_test.cpp)
    target_include_directories(exchange_storage_test PRIVATE include)
    target_link_libraries(exchange_storage_test PRIVATE Threads::Threads)
    add_test(NAME exchange_storage_test COMMAND exchange_storage_test)
    set_tests_properties(exchange_storage_test PROPERTIES TIMEOUT 60)
  endif()

  # available_host_bytes(): MemAvailable, cgroup limits and the operator's --memory-limit-mib cap on fixture directories
  # - no GPU, no CUDA
  if(HYPER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/memory_guard_test.cpp")
    add_executable(memory_guard_test tests/core/memory_guard_test.cpp src/hyper/host/conversation_memory.cpp)
    target_include_directories(memory_guard_test PRIVATE include)
    add_test(NAME memory_guard_test COMMAND memory_guard_test)
    set_tests_properties(memory_guard_test PROPERTIES TIMEOUT 60)
  endif()

  if(HYPER_ENABLE_HIP)
    enable_testing()
    set(_hyper_hip_tests)
    add_executable(hip_q2_zero tests/hip/q2_zero.cpp)
    target_link_libraries(hip_q2_zero PRIVATE hyper_kernels hyper_hip_runtime)
    add_test(NAME hip_q2_zero COMMAND hip_q2_zero)
    list(APPEND _hyper_hip_tests hip_q2_zero)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/intrinsics.cpp")
      add_executable(hip_intrinsics tests/hip/intrinsics.cpp)
      target_link_libraries(hip_intrinsics PRIVATE hyper_hip_runtime)
      add_test(NAME hip_intrinsics COMMAND hip_intrinsics)
      list(APPEND _hyper_hip_tests hip_intrinsics)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/handoff.cpp")
      add_executable(hip_handoff tests/hip/handoff.cpp)
      target_link_libraries(hip_handoff PRIVATE hyper_kernels hyper_hip_runtime)
      add_test(NAME hip_handoff COMMAND hip_handoff)
      list(APPEND _hyper_hip_tests hip_handoff)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/mapped_alias.cpp")
      # #325: reports what a hipHostGetDevicePointer alias is on this stack (on Windows: the host pointer, and a
      # D2D copy into it does not land - hip_handoff's timeout there). A diagnosis: exits 0 whenever it ran.
      add_executable(hip_mapped_alias tests/hip/mapped_alias.cpp)
      target_link_libraries(hip_mapped_alias PRIVATE hyper_kernels hyper_hip_runtime)
      add_test(NAME hip_mapped_alias COMMAND hip_mapped_alias)
      set_tests_properties(hip_mapped_alias PROPERTIES SKIP_RETURN_CODE 77)
      list(APPEND _hyper_hip_tests hip_mapped_alias)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/native_qsa_score.cpp")
      add_executable(hip_native_qsa_score tests/hip/native_qsa_score.cpp)
      target_link_libraries(hip_native_qsa_score PRIVATE hyper_kernels hyper_hip_runtime)
      add_test(NAME hip_native_qsa_score COMMAND hip_native_qsa_score)
      list(APPEND _hyper_hip_tests hip_native_qsa_score)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_native_batch.cpp")
      add_executable(hip_prefill_native_batch tests/hip/prefill_native_batch.cpp)
      target_link_libraries(hip_prefill_native_batch PRIVATE hyper_kernels hyper_hip_runtime)
      add_test(NAME hip_prefill_native_batch COMMAND hip_prefill_native_batch)
      list(APPEND _hyper_hip_tests hip_prefill_native_batch)
    endif()
    # S6: the AMD fast router against the portable kernel, bitwise
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_link_libraries(hip_router_fast PRIVATE hyper_kernels hyper_hip_runtime)
    add_test(NAME hip_router_fast COMMAND hip_router_fast)
    list(APPEND _hyper_hip_tests hip_router_fast)
    # S6: the RDNA4 matrix-core prompt attention (HYPER_HIP_WMMA) against the FP32 kernel and FP64; skips off gfx12
    add_executable(hip_prompt_attn_wmma src/kernels/qsa_prompt_attn_parity.cpp)
    target_link_libraries(hip_prompt_attn_wmma PRIVATE hyper_kernels hyper_hip_runtime)
    add_test(NAME hip_prompt_attn_wmma COMMAND hip_prompt_attn_wmma 32768 2048 3)
    set_tests_properties(hip_prompt_attn_wmma PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    list(APPEND _hyper_hip_tests hip_prompt_attn_wmma)
    if(_hyper_hip_tests)
      set_tests_properties(${_hyper_hip_tests} PROPERTIES TIMEOUT 60)
    endif()
    if(TARGET hip_prefill_native_batch)
      set_tests_properties(hip_prefill_native_batch PROPERTIES TIMEOUT 120)
    endif()
  endif()

  add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
  # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)

  add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)

  add_executable(iq_parity src/kernels/iq_parity.cpp)
  target_include_directories(iq_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(iq_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  # TODO 24: the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
  # and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
  # BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
  # explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  # the generator needs an interpreter WITH numpy: probe the configured one, the setup's .venv, and the
  # system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
  set(_iq_python "")
  set(_iq_candidates "")
  if(IQ_FIXTURE_PYTHON)
    list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
  else()
    if(Python3_Interpreter_FOUND)
      list(APPEND _iq_candidates ${Python3_EXECUTABLE})
    endif()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                /usr/bin/python3
                                python3)
  endif()
  foreach(_cand IN LISTS _iq_candidates)
    if(_cand STREQUAL "")
      continue()
    endif()
    execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
    if(_iq_probe EQUAL 0)
      set(_iq_python "${_cand}")
      break()
    endif()
  endforeach()
  # The fixture script was removed with the IQ-only formats; without it the
  # setup test cannot run, so neither it nor its dependent test is registered.
  if(NOT _iq_python STREQUAL "" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py")
    add_test(NAME iq_parity_fixtures
             COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    # exit 3: numpy or the vendored gguf-py is missing (a trimmed third_party) - a skip, not a failure
    set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
    add_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  else()
    message(STATUS "Python tests: no python3 with numpy was found (the configured interpreter and .venv "
                   "were probed) - the iq_parity fixtures and its test are not registered; the fixtures "
                   "need python3 with numpy and the repository's vendored gguf-py")
  endif()
  if(HYPER_ENABLE_CUDA)
    # native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
    # bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
    add_executable(mmvq_multi_parity src/kernels/mmvq_multi_parity.cpp)
    target_include_directories(mmvq_multi_parity PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(mmvq_multi_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
    if(HYPER_HIP_GFX906)   # the CUDA layout, where the negative control has power (the wave64 one is exact at every T)
      add_test(NAME mmvq_multi_parity_cuda_layout COMMAND mmvq_multi_parity)
      set_tests_properties(mmvq_multi_parity_cuda_layout PROPERTIES ENVIRONMENT "HYPER_MMVQ_WAVE=0")
    endif()
  endif()
  if(HYPER_ENABLE_CUDA)
    # F4: the 2-4 column dense projections from the interleaved q8_1 copy, bitwise vs native_mmvq (GPU, synthetic)
    add_executable(mmvq_il_parity src/kernels/mmvq_il_parity.cpp)
    target_include_directories(mmvq_il_parity PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(mmvq_il_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME mmvq_il_parity COMMAND mmvq_il_parity)
    # the wide dequant kernels (a thread per 8 values; sm_61's default), bitwise vs the per-group ones (GPU, synthetic,
    # no model; --bench adds old/new timings)
    add_executable(dequant_wide_parity src/kernels/dequant_wide_parity.cpp)
    target_include_directories(dequant_wide_parity PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(dequant_wide_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME dequant_wide_parity COMMAND dequant_wide_parity)
  endif()
  # programmatic dependent launch (pdl.hpp) in a captured verify-shaped chain: bitwise vs ordinary launches over
  # replays with poisoned buffers, and only kernel-to-kernel programmatic edges (GPU, synthetic, no model; the edges
  # are only made on sm_90+, elsewhere it checks that there are none).  NVIDIA only: PDL is a CUDA feature.
  if(HYPER_ENABLE_CUDA AND NOT HYPER_HIP_GFX906)
    add_executable(pdl_parity src/kernels/pdl_parity.cpp)
    target_include_directories(pdl_parity PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(pdl_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME pdl_parity COMMAND pdl_parity)
    # PDL is opt-in (HYPER_DF_PDL); the test checks the opted-in path, whose PDL capture forces programmatic launches
    set_tests_properties(pdl_parity PROPERTIES ENVIRONMENT "HYPER_DF_PDL=1")
  endif()
  # the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
  # (GPU, synthetic, no model; --bench adds old/new timings)
  add_executable(iq_multi_parity src/kernels/iq_multi_parity.cpp)
  target_include_directories(iq_multi_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(iq_multi_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME iq_multi_parity COMMAND iq_multi_parity)
  # the prompt path's DeltaNet recurrence: gdn_rec_kh_kernel against gdn_rec_cols_pipe_kernel, bitwise (GPU,
  # synthetic, no model; --bench adds timings).  NVIDIA only: cp.async and the CUDA occupancy API (not on gfx906)
  if(HYPER_ENABLE_CUDA AND NOT HYPER_HIP_GFX906)
    # Independent pinned expert uploads: byte parity and stream/event ordering.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/dma_batch_parity.cu")
      add_executable(dma_batch_parity tests/core/dma_batch_parity.cu)
      target_include_directories(dma_batch_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_link_libraries(dma_batch_parity PRIVATE ${_hyper_gpu_runtime_target})
      add_test(NAME dma_batch_parity COMMAND dma_batch_parity)
      set_tests_properties(dma_batch_parity PROPERTIES TIMEOUT 120)
      if(WIN32)
        add_test(NAME dma_batch_registered_parity COMMAND dma_batch_parity --registered)
        set_tests_properties(dma_batch_registered_parity PROPERTIES TIMEOUT 120)
      endif()
    endif()
  endif()
  # native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the launches before them (GPU, synthetic,
  # no model; --bench adds v1/new timings of a window's 48 calls in a graph)
  add_executable(native_grouped_parity src/kernels/native_grouped_parity.cpp)
  target_include_directories(native_grouped_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(native_grouped_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME native_grouped_parity COMMAND native_grouped_parity)
  add_executable(mmvf_rows_parity src/kernels/mmvf_rows_parity.cpp)
  target_include_directories(mmvf_rows_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(mmvf_rows_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME mmvf_rows_parity COMMAND mmvf_rows_parity)
  set_tests_properties(mmvf_rows_parity PROPERTIES ENVIRONMENT "HYPER_MMVF_ROWS=1" TIMEOUT 120)
  if(HYPER_HIP_GFX906)
    add_test(NAME native_grouped_fused_parity COMMAND native_grouped_parity)
    set_tests_properties(native_grouped_fused_parity PROPERTIES
      ENVIRONMENT "HYPER_HIP_SWIGLU_FUSED=1;HYPER_EXP_MODE=7" TIMEOUT 120)
  endif()
  add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)
  # the split / batched verify-window kernels (from an earlier engine), bitwise vs the kernels they replace; CUDA only
  if(HYPER_ENABLE_CUDA)
    add_executable(verify_parity src/kernels/verify_parity.cpp)
    target_include_directories(verify_parity PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(verify_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME verify_parity COMMAND verify_parity --selftest)
  endif()

  add_executable(fused_gr_bench src/kernels/fused_gr_bench.cpp)
  target_include_directories(fused_gr_bench PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(fused_gr_bench PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_executable(router_chain_bench src/kernels/router_chain_bench.cpp)
  target_include_directories(router_chain_bench PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(router_chain_bench PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  # B6: the dense projections' time per verify row at the model's shapes, default vs HYPER_B6_MMVQ_ROWS, bitwise
  if(HYPER_ENABLE_CUDA)
    add_executable(b6_mmvq_bench src/kernels/b6_mmvq_bench.cpp)
    target_include_directories(b6_mmvq_bench PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(b6_mmvq_bench PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  endif()
  add_executable(gr_parity src/kernels/gr_parity.cpp)
  target_include_directories(gr_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(gr_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME gr_parity COMMAND gr_parity --selftest)

  add_executable(gdn_parity src/kernels/gdn_parity.cpp)
  target_include_directories(gdn_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(gdn_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME gdn_parity COMMAND gdn_parity --selftest)

  add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

  add_executable(sampler_parity src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity PROPERTIES ENVIRONMENT "HYPER_OLD_SAMPLER=0;HYPER_SAMPLER_ONE_BLOCK=0")
  # the GPU verifier of probabilistic draft acceptance against the host reference (HYPER_SPEC_PROB)
  add_executable(spec_verify_parity src/kernels/spec_verify_parity.cpp)
  target_include_directories(spec_verify_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(spec_verify_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME spec_verify_parity COMMAND spec_verify_parity)
  set_tests_properties(spec_verify_parity PROPERTIES ENVIRONMENT "HYPER_OLD_SAMPLER=0;HYPER_SAMPLER_ONE_BLOCK=0")
  # the same fixtures on the other two sampled paths: the one-block kernel and the 0.1.20 kernel
  add_test(NAME sampler_parity_one_block COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_one_block PROPERTIES ENVIRONMENT "HYPER_OLD_SAMPLER=0;HYPER_SAMPLER_ONE_BLOCK=1")
  add_test(NAME sampler_parity_old COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_old PROPERTIES ENVIRONMENT "HYPER_OLD_SAMPLER=1;HYPER_SAMPLER_ONE_BLOCK=0")
  # S19: the decode QSA top-k and the greedy argmax on thread-block clusters (sm_90+) vs the one-CTA kernels, bitwise,
  # captured in a graph too (GPU, synthetic, no model; skips below sm_90); --bench: per-call times
  if(HYPER_ENABLE_CUDA)
    add_executable(decode_cluster_parity src/kernels/decode_cluster_parity.cpp)
    target_include_directories(decode_cluster_parity PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(decode_cluster_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
  endif()

  add_executable(rope_parity src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)

  add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  # the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
  add_executable(route_window_parity src/kernels/route_window_parity.cpp)
  target_include_directories(route_window_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(route_window_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME route_window_parity COMMAND route_window_parity)

  # HYPER_ROUTE_RESIDENT's swap: the warp-per-token kernel against a scalar reference of the same semantics,
  # bitwise on the ids, the weights and the four counters (GPU, synthetic, no model)
  add_executable(route_resident_parity src/kernels/route_resident_parity.cu)
  target_include_directories(route_resident_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(route_resident_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME route_resident_parity COMMAND route_resident_parity)
  set_tests_properties(route_resident_parity PROPERTIES TIMEOUT 120)

  add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)
  # #783 PR-c: the multi-token router and the k = 10 float4 combine, bitwise against the single-token contracts
  add_executable(native_multi_parity src/kernels/native_multi_parity.cpp)
  target_include_directories(native_multi_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(native_multi_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME native_multi_parity COMMAND native_multi_parity)
  # #783 PR-d: the batched K/V append (INT8, Q4_0, the hybrid fold) against the per-cell appends, memcmp
  add_executable(kv_steps_parity src/kernels/kv_steps_parity.cpp)
  target_include_directories(kv_steps_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(kv_steps_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME kv_steps_parity COMMAND kv_steps_parity)
  # #783 PR-e: the device-built expert plan (parallel grouping + prefix scan) against a host replay of its contract
  add_executable(resident_plan_parity src/kernels/resident_plan_parity.cpp)
  target_include_directories(resident_plan_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(resident_plan_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME resident_plan_parity COMMAND resident_plan_parity)
  # #783 PR-g: the multi-token hyper-connection read/write (exact-T projections under them) against the single-token calls
  add_executable(gr_multi_parity src/kernels/gr_multi_parity.cpp)
  target_include_directories(gr_multi_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(gr_multi_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME gr_multi_parity COMMAND gr_multi_parity)
  # HYPER_HC_PERSIST=1: the persistent hyper-connection read against the default multi read (bounded, two runs bitwise),
  # and with the variable unset it never runs (a skip where the card cannot hold its 80 blocks, and on CUDA)
  add_executable(hc_persist_parity src/kernels/hc_persist_parity.cpp)
  target_include_directories(hc_persist_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(hc_persist_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME hc_persist_parity COMMAND hc_persist_parity)
  add_test(NAME hc_persist_default_off COMMAND hc_persist_parity --off)
  if(HYPER_HIP_GFX906)
    # the S6 router (HYPER_HIP_ROUTER_FAST=1 on gfx906) against the portable kernel, bitwise, on wave64
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_include_directories(hip_router_fast PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(hip_router_fast PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  endif()

  add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

  add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

  add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

  add_executable(qsa_parity src/kernels/qsa_parity.cpp)
  target_include_directories(qsa_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(qsa_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME qsa_parity COMMAND qsa_parity --selftest)

  # the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
  # kernel's reach, with tied and with equal scores (synthetic, no model)
  add_executable(qsa_topk_parity src/kernels/qsa_topk_parity.cpp)
  target_include_directories(qsa_topk_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(qsa_topk_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)
  # the register kernel from the smallest prompt batch (the line gfx1151 moves to 4096 blocks): same ids at every case
  add_test(NAME qsa_topk_parity_reg_always COMMAND qsa_topk_parity --selftest)
  set_tests_properties(qsa_topk_parity_reg_always PROPERTIES ENVIRONMENT "HYPER_TOPK_REG_MIN_BLOCKS=0")

  # ---- P2.S4: the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `hyper_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
  # INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
  # re-learning.
  add_executable(ple_parity src/kernels/ple_parity.cpp)
  target_include_directories(ple_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(ple_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  set(HYPER_PLE_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  # The comment above is the rule: no fixtures, no test.  A tree without bench/micro must not register a test
  # that can only fail; say so at configure time instead of printing a red line on every run.
  if(EXISTS "${HYPER_PLE_FIXTURE_DIR}/ple_in.bin" AND EXISTS "${HYPER_PLE_FIXTURE_DIR}/ple_out.bin")
    add_test(NAME ple_parity COMMAND ple_parity --selftest
      --in "${HYPER_PLE_FIXTURE_DIR}/ple_in.bin" --out "${HYPER_PLE_FIXTURE_DIR}/ple_out.bin"
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  else()
    message(STATUS "Hyper: ple_parity not registered: no ple_in.bin/ple_out.bin in ${HYPER_PLE_FIXTURE_DIR}")
  endif()

  # Plan v0.3 P7: INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
  add_executable(kv_q8_parity src/kernels/kv_q8_parity.cpp)
  target_include_directories(kv_q8_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(kv_q8_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME kv_q8_parity COMMAND kv_q8_parity)

  # KV streaming (docs/kv-streaming-design.md): streamed vs resident attention, bitwise (GPU, synthetic, no model).
  add_executable(kv_stream_parity src/kernels/kv_stream_parity.cpp)
  target_include_directories(kv_stream_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(kv_stream_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME kv_stream_parity COMMAND kv_stream_parity)

  # #2403: the verify window's KV calls on a streamed layer and on a ring (steps appends with the host copy, batched
  # resolve + attention, plain launches and graph replays), q4_0 / int8 / K8V4 (GPU, synthetic, no model).
  add_executable(kv_window_parity src/kernels/kv_window_parity.cpp)
  target_include_directories(kv_window_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(kv_window_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME kv_window_parity COMMAND kv_window_parity)

  # PR #120: the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
  add_executable(kv_hybrid_parity src/kernels/kv_hybrid_parity.cpp)
  target_include_directories(kv_hybrid_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(kv_hybrid_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
  target_include_directories(kv_q4_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(kv_q4_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
  # the verify window's one-launch forms (hyper-connection write, PLE post-ops with the commit's
  # history snapshots) vs the per-token launches they replace, bitwise (GPU, synthetic, no model)
  add_executable(verify_batch_parity src/kernels/verify_batch_parity.cpp)
  target_include_directories(verify_batch_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(verify_batch_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME verify_batch_parity COMMAND verify_batch_parity)
  # #2234: the batch window's one-launch-for-all-rows kernels vs the per-row launches, bitwise (GPU, synthetic)
  add_executable(batch_rows_parity src/kernels/batch_rows_parity.cpp)
  target_include_directories(batch_rows_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(batch_rows_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME batch_rows_parity COMMAND batch_rows_parity)
  add_executable(cvec_parity src/kernels/cvec_parity.cpp)
  target_include_directories(cvec_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(cvec_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME cvec_parity COMMAND cvec_parity)

  # The rewritten per-hit and grouped expert kernels vs the previous ones, bitwise (GPU, synthetic, no model).
  # `--bench` adds previous/new timings on engine-like shapes.
  add_executable(s2_expert_grouped_parity src/kernels/s2_expert_grouped_parity.cpp)
  target_include_directories(s2_expert_grouped_parity PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(s2_expert_grouped_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.
  if(HYPER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/native_mmvq_multi.cpp")
    add_executable(native_mmvq_multi bench/micro/native_mmvq_multi.cpp)
    target_include_directories(native_mmvq_multi PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(native_mmvq_multi PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    add_test(NAME native_mmvq_multi COMMAND native_mmvq_multi --selftest)
  endif()

  # Plan v0.3 P0.1: working-set lock of a host region (CPU only).
  add_executable(platform_memory_test tests/platform/memory_test.cpp)
  target_link_libraries(platform_memory_test PRIVATE hyper_core ${_hyper_gpu_runtime_target})
  add_test(NAME platform_memory_test COMMAND platform_memory_test)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pinned_shared_test tests/core/pinned_shared_test.cpp)
    target_link_libraries(pinned_shared_test PRIVATE hyper_core ${_hyper_gpu_runtime_target})
    add_test(NAME pinned_shared_test COMMAND pinned_shared_test)
  endif()

  # Plan v0.3 P2: the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
  add_executable(ple_reader_test tests/ngram/ple_reader_test.cpp)
  target_include_directories(ple_reader_test PRIVATE ${_hyper_gpu_include_directories})
  target_link_libraries(ple_reader_test PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)

  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  if(HYPER_ENABLE_CUDA)
    add_test(NAME cuda_device_selftest COMMAND hyper-device --selftest)
  else()
    add_test(NAME hip_device_selftest COMMAND hyper-device --selftest)
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `hyper_core` and not `hyper_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.
  if(HYPER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/graph_registry_test.cu")
    add_executable(graph_registry_test bench/micro/graph_registry_test.cu)
    target_include_directories(graph_registry_test PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(graph_registry_test PRIVATE hyper_core ${_hyper_gpu_runtime_target})
    add_test(NAME graph_registry_test COMMAND graph_registry_test)
  endif()

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.
  if(HYPER_ENABLE_CUDA AND HYPER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/pinned_capture.cu")
    add_executable(pinned_capture bench/micro/pinned_capture.cu)
    target_include_directories(pinned_capture PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(pinned_capture PRIVATE ${_hyper_gpu_runtime_target})
    add_test(NAME pinned_capture COMMAND pinned_capture)
  endif()

  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(HYPER_ENABLE_CUDA)
    set(HYPER_CUDA_TESTS ON)
  endif()
endif()

# ---- hyper_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `hyper_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
# Test support only: `hyper` does not link this target.  Every engine compiles its own
# draft_policy.cpp and suffix_drafter.cpp inside its namespace.
add_library(hyper_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp
            src/spec/draft_source.cpp)
target_include_directories(hyper_spec PUBLIC include)
if(HYPER_BUILD_TESTS)
  add_executable(suffix_drafter_test tests/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE hyper_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test tests/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE hyper_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test tests/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE hyper_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
endif()
if(HYPER_BUILD_TESTS OR HYPER_BUILD_CONVERSATION_TESTS)
  # the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
  add_executable(bf16_bits_test tests/kernels/bf16_bits_test.cpp)
  target_include_directories(bf16_bits_test PRIVATE include)
  add_test(NAME bf16_bits_test COMMAND bf16_bits_test)
  # the batch window's row layout (a slot's group of proposed rows, the layer split's hand-off capacity; header-only, CPU)
  add_executable(batch_rows_test tests/core/batch_rows_test.cpp)
  target_include_directories(batch_rows_test PRIVATE include)
  add_test(NAME batch_rows_test COMMAND batch_rows_test)
endif()

# The host is x86-64: the guard near the top of this file already refused anything else, so there is one source list.
# (The old arm_placeholder.cpp branch let an aarch64 configure link an engine with no CPU expert path; there are no
# NEON kernels to put there.)
add_library(hyper_kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp)
target_include_directories(hyper_kernels_cpu PUBLIC include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  set_source_files_properties(src/kernels/cpu/expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
# AVX-VNNI (Alder Lake, Sapphire Rapids and later): the AVX-2 expert kernels' vpdpwssd / vpdpbusd copies (q2_avx2.cpp,
# iq_avx2.cpp; *_rows.inl), taken at run time where cpu_avxvnni_ok().  GCC and Clang compile only those functions with
# target("avxvnni") - never -mavxvnni on a file, which would let the compiler use it anywhere - and MSVC takes the
# intrinsics under /arch:AVX2.  A compiler without them (GCC < 11, Clang < 12) builds the files without the copies.
include(CheckCXXSourceCompiles)
if(MSVC)
  set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
else()
  set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
endif()
check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] HYPER_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(HYPER_HAVE_AVXVNNI_INTRINSICS)
  set(_hyper_avxvnni HYPER_AVXVNNI=1)
else()
  set(_hyper_avxvnni HYPER_AVXVNNI=0)
  message(STATUS "Hyper: this compiler has no AVX-VNNI intrinsics (_mm256_dpbusd_avx_epi32); q2_avx2.cpp and "
                 "iq_avx2.cpp are built without their vpdpbusd / vpdpwssd copies (GCC < 11, Clang < 12), so this "
                 "build has fewer CPU expert copies than an MSVC build.  The result is the same; only speed differs.")
endif()
set_property(SOURCE src/kernels/cpu/q2_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_hyper_avxvnni})
find_package(Threads REQUIRED)
target_link_libraries(hyper_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from the pinned llama.cpp source
# resolved above (a local checkout with -DHYPER_GGML_DIR=..., otherwise the fetched upstream commit).
if(HYPER_PREFILL_MMQ AND NOT HYPER_NATIVE_EXPERTS)
  message(FATAL_ERROR "HYPER_PREFILL_MMQ requires HYPER_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(HYPER_ORCA_Q4KS_MMQ AND NOT HYPER_NATIVE_EXPERTS)
  message(FATAL_ERROR "HYPER_ORCA_Q4KS_MMQ requires HYPER_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(HYPER_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(HYPER_FAT_BUILD)
    # Fat build: no single host instruction set and no single CPU variant.  ggml-cpu is built once per
    # instruction set (x64, SSE4.2, AVX, AVX2, AVX-512, AMX) and the backend whose features the CPU has is
    # the one that runs.  This overrides the native pin below; the native build keeps GGML_NATIVE=ON.
    if(HYPER_ISA_FLOOR)
      message(FATAL_ERROR
        "HYPER_FAT_BUILD=ON builds every CPU instruction variant; HYPER_ISA_FLOOR='${HYPER_ISA_FLOOR}' pins one.  "
        "Use one or the other.")
    endif()
    message(STATUS "Hyper: HYPER_FAT_BUILD=ON overrides GGML_NATIVE=ON; ggml-cpu is built as every instruction-set "
      "variant and picks this CPU's at run time.  ggml's all-variants build requires dynamic backends, so ggml "
      "is shared here instead of static.")
    set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
    set(GGML_STATIC OFF CACHE BOOL "" FORCE)
    set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
    # GGML_BACKEND_DL makes every CPU variant a MODULE library (ggml-cpu-<isa>) that ggml's registry
    # loads and scores at run time; the plain `ggml-cpu` target does not exist.  Point the engine's
    # existing `ggml-cpu` link at the ggml registry so those link lines resolve, and define
    # HYPER_FAT_BUILD for the sites that must not reference the module's symbols directly.
    if(NOT TARGET ggml-cpu)
      add_library(ggml-cpu INTERFACE)
      target_link_libraries(ggml-cpu INTERFACE ggml-base ggml)
    endif()
    set(_hyper_fat_define HYPER_FAT_BUILD=1)
    # A local llama.cpp checkout belongs to the user and is never rewritten for a build.  The
    # whitelist patch below edits the fetched tree only, so a fat build names the conflict instead.
    if(HYPER_GGML_DIR)
      message(FATAL_ERROR
        "HYPER_FAT_BUILD=ON is not supported with HYPER_GGML_DIR='${HYPER_GGML_DIR}'.  The fat build "
        "adds the type-traits proc to the ggml source it fetches; a local checkout is left untouched.  "
        "Drop HYPER_GGML_DIR or build without HYPER_FAT_BUILD.")
    endif()
    # The backend-DL interface (ggml_backend_reg_get_proc_address) reaches a fixed list of ggml-cpu
    # functions, and that list does not name ggml_get_type_traits_cpu.  The loaded variant's table is
    # the table a native build links, so the accessor is added to the list in the fetched tree before
    # ggml is added.  The patch is idempotent: it writes only when the line is not there yet.
    set(_hyper_ggml_cpu_cpp "${_hyper_gg}/src/ggml-cpu/ggml-cpu.cpp")
    if(EXISTS "${_hyper_ggml_cpu_cpp}")
      file(READ "${_hyper_ggml_cpu_cpp}" _hyper_ggml_cpu_text)
      string(FIND "${_hyper_ggml_cpu_text}" "ggml_get_type_traits_cpu\") == 0" _hyper_ggml_proc_hit)
      if(_hyper_ggml_proc_hit EQUAL -1)
        string(REPLACE "    if (strcmp(name, \"ggml_backend_cpu_set_threadpool\") == 0) {"
          "    if (strcmp(name, \"ggml_get_type_traits_cpu\") == 0) {\n        return (void *)ggml_get_type_traits_cpu;\n    }\n    if (strcmp(name, \"ggml_backend_cpu_set_threadpool\") == 0) {"
          _hyper_ggml_cpu_patched "${_hyper_ggml_cpu_text}")
        if(NOT _hyper_ggml_cpu_patched STREQUAL _hyper_ggml_cpu_text)
          file(WRITE "${_hyper_ggml_cpu_cpp}" "${_hyper_ggml_cpu_patched}")
        endif()
      endif()
    endif()
    message(STATUS
      "Hyper: HYPER_FAT_BUILD=ON: ggml-cpu is runtime-loaded variants; each engine resolves "
      "ggml_get_type_traits_cpu through the loaded CPU backend's proc address, and refuses the CPU "
      "expert path by name when that proc is absent.")
  elseif(HYPER_ISA_FLOOR)
    # A build for a named floor instead of this host: one ggml-cpu for that floor, never the build host's newer set.
    # From an earlier engine (rwkeyes).  ggml's defaults turn the rest on when GGML_NATIVE is off: all off here,
    # then the floor's own features on.  MSVC implies FMA/F16C under AVX2/AVX512 and has no AMX.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_SSE42 GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2 GGML_AVX_VNNI
               GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI GGML_AVX512_BF16
               GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16)
      set(${_f} OFF CACHE BOOL "" FORCE)
    endforeach()
    set(GGML_SSE42 ON CACHE BOOL "" FORCE)
    if(HYPER_ISA_FLOOR STREQUAL "avx" OR HYPER_ISA_FLOOR STREQUAL "avx2" OR HYPER_ISA_FLOOR STREQUAL "avx512")
      set(GGML_AVX ON CACHE BOOL "" FORCE)
    endif()
    if(HYPER_ISA_FLOOR STREQUAL "avx2" OR HYPER_ISA_FLOOR STREQUAL "avx512")
      set(GGML_AVX2 ON CACHE BOOL "" FORCE)
      set(GGML_BMI2 ON CACHE BOOL "" FORCE)
      set(GGML_FMA ON CACHE BOOL "" FORCE)
      set(GGML_F16C ON CACHE BOOL "" FORCE)
    endif()
    if(HYPER_ISA_FLOOR STREQUAL "avx512")
      set(GGML_AVX512 ON CACHE BOOL "" FORCE)
    endif()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  endif()
  if(HYPER_ENABLE_VISION)
    # --mmproj in this binary: add the whole llama.cpp tree once (ggml, llama and mtmd), because mtmd needs
    # llama.  Adding ggml alone first and llama beside it would define ggml twice.  Tools, tests, examples,
    # the server and the HTTP client stay out; only the three libraries the encoder needs are built.
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
    set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
    set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)   # pictures only: no ffmpeg, no video fallback
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
    set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
    # llama.cpp's own library is C++17 source (its LU8 macro is C++20-aware, but the pinned tree is built as
    # C++17).  The engine above stays C++20: this scope is the subdirectory's alone.
    set(_hyper_cxx_standard "${CMAKE_CXX_STANDARD}")
    set(CMAKE_CXX_STANDARD 17)
    add_subdirectory(${_hyper_llama_root} ${CMAKE_BINARY_DIR}/llama EXCLUDE_FROM_ALL)
    set(CMAKE_CXX_STANDARD "${_hyper_cxx_standard}")
  elseif(HYPER_GGML_DIR)
    add_subdirectory(${HYPER_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    add_subdirectory(${_hyper_gg} ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  # Clang turns ggml-cpu's i-quant grid lookups (_mm256_set_epi32 of eight table loads, IQ2_*/IQ3_*) into
  # vpgatherdd, which Intel's Gather Data Sampling microcode mitigation (2023) made slow on Skylake to Tiger Lake.
  # -mno-gather keeps them scalar loads: the same values, so the same products.  On an i9-9980HK (Windows, ROCm's
  # clang, one thread) a 2048-value IQ2_S row went from 500 to 183 ns and an IQ3_XXS row from 978 to 269 ns;
  # IQ4_XS, Q3_K and Q8_0 rows did not move.  On by default only where a GNU-style clang compiles ggml-cpu for
  # x86-64 on an Intel CPU (the Windows HIP build on one: the engine is compiled on the PC it runs on); it was not
  # measured on an AMD CPU or on an Intel one newer than Tiger Lake.  -DHYPER_CPU_NO_GATHER=ON / OFF sets it.
  set(_hyper_no_gather_default OFF)
  if(CMAKE_C_COMPILER_ID STREQUAL "Clang" AND NOT CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" AND
     CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|amd64)$" AND NOT HYPER_ISA_FLOOR)
    cmake_host_system_information(RESULT _hyper_host_cpu QUERY PROCESSOR_DESCRIPTION)
    include(CheckCCompilerFlag)
    check_c_compiler_flag(-mno-gather HYPER_HAVE_MNO_GATHER)
    if(HYPER_HAVE_MNO_GATHER AND _hyper_host_cpu MATCHES "GenuineIntel")
      set(_hyper_no_gather_default ON)
    endif()
  endif()
  option(HYPER_CPU_NO_GATHER "Compile ggml-cpu with -mno-gather (scalar table loads in place of gathers)"
         ${_hyper_no_gather_default})
  if(HYPER_CPU_NO_GATHER AND TARGET ggml-cpu)
    message(STATUS "ggml-cpu: -mno-gather (HYPER_CPU_NO_GATHER)")
    target_compile_options(ggml-cpu PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-mno-gather>)
  endif()
  # part of hyper_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  target_sources(hyper_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                           src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx2.cpp
                                           src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/q2_avx1.cpp src/kernels/cpu/iq_avx1.cpp
                                           src/kernels/cpu/nvfp4_avx512.cpp src/kernels/cpu/nvfp4_avx2.cpp)
  target_include_directories(hyper_kernels_cpu PRIVATE ${_hyper_gg}/src)
  if(MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp
                                PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    # the router lookahead's AVX1 dot (older CPUs; called behind cpu_avx1_ok): no FMA, no 256-bit integer ops
    set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): 128-bit integer lanes,
    # no FMA/F16C, its own #error guard; called only behind cpu_avx1_ok() && !cpu_avx2_ok()
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): 128-bit SSSE3/SSE2 integer, SSE2 float, no FMA/F16C
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  else()
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): SSE4.2 + AVX with
    # AVX2/FMA/F16C explicitly off, so a -march=native build host cannot leak AVX2 code into the file that
    # runs on a Sandy Bridge Xeon
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): SSE4.2 + AVX with AVX2/FMA/F16C explicitly off, so a
    # -march=native build host cannot leak AVX2 code into the file that runs on a Sandy Bridge Xeon
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  endif()
  set_property(SOURCE src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_hyper_avxvnni})
  if(HYPER_ISA_FLOOR STREQUAL "avx512")
    target_compile_definitions(hyper_kernels_cpu PRIVATE HYPER_ISA_FLOOR_AVX512=1)
  elseif(HYPER_ISA_FLOOR STREQUAL "avx2")
    target_compile_definitions(hyper_kernels_cpu PRIVATE HYPER_ISA_FLOOR_AVX2=1)
  elseif(HYPER_ISA_FLOOR STREQUAL "avx")
    target_compile_definitions(hyper_kernels_cpu PRIVATE HYPER_ISA_FLOOR_AVX=1)
  elseif(HYPER_ISA_FLOOR STREQUAL "none")
    target_compile_definitions(hyper_kernels_cpu PRIVATE HYPER_ISA_FLOOR_NONE=1)
  endif()
  target_link_libraries(hyper_kernels_cpu PUBLIC ggml-cpu ggml-base)
  # PRIVATE: the engine's sources see ggml-cpu through this library's PUBLIC link, but the code that asks
  # "is this pack native" lives in expert_layout.cpp inside the library; the macro does not leak into hyper's
  # own compile line or into hyper_qwen4.
  target_compile_definitions(hyper_kernels_cpu PRIVATE HYPER_NATIVE_EXPERTS=1 ${_hyper_fat_define})
  if(HYPER_BUILD_TESTS)
    # the Q5_1 block dequantizer (a Q5_1 PLE table) against ggml's, synthetic blocks: no model, no GPU
    add_executable(dequant_q5_1_test tests/core/dequant_q5_1_test.cpp)
    target_link_libraries(dequant_q5_1_test PRIVATE hyper_artifact ggml-base)
    add_test(NAME dequant_q5_1_test COMMAND dequant_q5_1_test)
  endif()
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity src/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE hyper_kernels_cpu)
  if(HYPER_BUILD_TESTS)
    add_executable(pool_tasks_test tests/kernels/cpu/pool_tasks_test.cpp)
    target_link_libraries(pool_tasks_test PRIVATE hyper_kernels_cpu)
    add_test(NAME pool_tasks_test COMMAND pool_tasks_test)
    set_tests_properties(pool_tasks_test PROPERTIES TIMEOUT 180)
    add_test(NAME router_dot_parity COMMAND router_dot_parity)
    add_test(NAME router_dot_parity_avx COMMAND ${CMAKE_COMMAND} -E env HYPER_FORCE_ISA=avx $<TARGET_FILE:router_dot_parity>)
  endif()
  # the AVX-2 expert kernels' variants (iq_avx2.cpp, q2_avx2.cpp) bit for bit against each other at 1..8 tokens and
  # against ggml-cpu's dot, on random blocks; --bench: ms per expert on one thread, the weights streamed from DRAM
  add_executable(iq_avx2_parity src/kernels/cpu/iq_avx2_parity.cpp)
  target_link_libraries(iq_avx2_parity PRIVATE hyper_kernels_cpu)
  # MODEL-UPDATE: the pool's expert rows per format on T threads against the RAM bandwidth (a benchmark, no test)
  add_executable(kq_cpu_bench src/kernels/cpu/kq_cpu_bench.cpp)
  target_link_libraries(kq_cpu_bench PRIVATE hyper_kernels_cpu)
  if(HYPER_BUILD_TESTS)
    add_test(NAME iq_avx2_parity COMMAND iq_avx2_parity)
    add_test(NAME iq_avx2_parity_iq3s_mt1 COMMAND ${CMAKE_COMMAND} -E env HYPER_IQ3S_MT1=1 $<TARGET_FILE:iq_avx2_parity>)
  endif()
  # the older CPUs' AVX1 expert rows (iq_avx1.cpp) against ggml-cpu's dots and against their own one-token
  # rows at every width; --bench: ms per expert, the weights streamed from DRAM.  Runs on any AVX CPU:
  # on an AVX2 machine it checks the older-CPU path as an AVX-only machine would run it.
  add_executable(iq_avx1_parity src/kernels/cpu/iq_avx1_parity.cpp)
  target_link_libraries(iq_avx1_parity PRIVATE hyper_kernels_cpu)
  if(HYPER_BUILD_TESTS)
    add_test(NAME iq_avx1_parity COMMAND iq_avx1_parity)
  endif()
  # the AVX-2 Q8_K activation quantizer against ggml's, byte for byte (--bench: its time)
  add_executable(q8k_quant_parity src/kernels/cpu/q8k_quant_parity.cpp)
  target_link_libraries(q8k_quant_parity PRIVATE hyper_kernels_cpu)
  if(HYPER_BUILD_TESTS)
    add_test(NAME q8k_quant_parity COMMAND q8k_quant_parity)
    add_test(NAME q8k_quant_parity_avx COMMAND ${CMAKE_COMMAND} -E env HYPER_FORCE_ISA=avx $<TARGET_FILE:q8k_quant_parity>)
  endif()
  if(HYPER_ENABLE_HIP)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE hyper_kernels hyper_hip_runtime ggml-base)
  endif()
  # the NVFP4 AVX-512 and AVX2 rows vs ggml-cpu's vec_dot, and their speed (CPU only; optional arg: a pack's experts.bin)
  add_executable(nvfp4_avx512_parity src/kernels/cpu/nvfp4_avx512_parity.cpp)
  target_link_libraries(nvfp4_avx512_parity PRIVATE hyper_kernels_cpu)
  add_test(NAME nvfp4_cpu_parity COMMAND nvfp4_avx512_parity)   # random blocks; the AVX2 rows bit-equal to ggml's
  set_tests_properties(nvfp4_cpu_parity PROPERTIES TIMEOUT 120)
  if(HYPER_ENABLE_CUDA)   # the NVFP4 decode kernels vs ggml's reference
    add_executable(nvfp4_expert_gpu_parity src/kernels/nvfp4_expert_gpu_parity.cpp)
    target_link_libraries(nvfp4_expert_gpu_parity PRIVATE hyper_kernels ggml-base ${_hyper_gpu_runtime_target})
    # the decode experts' weight bandwidth on random blobs of a format pair, and an output hash (bit-for-bit checks)
    add_executable(nvfp4_decode_bench src/kernels/nvfp4_decode_bench.cpp)
    target_link_libraries(nvfp4_decode_bench PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  endif()
  if(HYPER_ENABLE_CUDA OR HYPER_ENABLE_HIP)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(native_expert_parity PRIVATE hyper_kernels hyper_kernels_cpu hyper_artifact ${_hyper_gpu_runtime_target})
    add_executable(native_expert_bench src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE hyper_kernels hyper_kernels_cpu hyper_artifact ${_hyper_gpu_runtime_target})
    # MODEL-UPDATE: the dense Q8_0 GEMVs at the engine's shapes against the memory bandwidth (a benchmark, no test)
    add_executable(q8_gemv_bench src/kernels/q8_gemv_bench.cpp)
    target_include_directories(q8_gemv_bench PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(q8_gemv_bench PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    if(HYPER_ENABLE_CUDA)
      # EXPDEC (docs/internals/EXPERTDEC.md): the grouped experts' default kernels against HYPER_EXPDEC=1 at T = 1..4, bit for bit
      # and in microseconds, on synthetic blobs read cold from DRAM
      add_executable(expdec_bench EXCLUDE_FROM_ALL src/kernels/expdec_bench.cpp)
      target_include_directories(expdec_bench PRIVATE ${_hyper_gpu_include_directories})
      target_link_libraries(expdec_bench PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
    endif()
    if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
      # Unsloth UD-Q4_K_XL's three expert pairs (and Q8_0 alone, its embedding) on synthetic ggml-quantized weights
      # at 2560/640: GPU and CPU experts against the float reference, GPU dequantizers against to_float.
      # q4_K/q5_0 and q5_0/q8_0: a plain llama-quantize "_M" tier GGUF (not Unsloth's dynamic method) commonly
      # puts Q5_0 on down-projections (sometimes gate/up too) where this model's native_experts.txt had no GPU
      # kernel for it before; q5_0/q5_0 (both roles Q5_0) is left out of this list since stacking the same
      # lower-precision format on both roles pushes the GPU path over this test's 3% threshold (quantization
      # noise, not a kernel bug -- see the PR).
      # q4_0/q4_0 and q4_0/q4_1: a plain llama-quantize Q4_0 file (bartowski's Qwen3.8-Flash-Next-Q4_0: gate/up Q4_0,
      # down Q4_0 on 42 layers and Q4_1 on 6)
      # q6_K/q8_0: Unsloth UD-Q6_K_XL gate/up Q6_K with Q8_0 down (docs/UNSLOTH_Q6.md). Layer 2 is q8_0/q8_0, already listed.
      set(_hyper_parity_pairs q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q4_0/q4_0 q4_0/q4_1)
      if(HYPER_Q6K_EXPERTS)
        list(APPEND _hyper_parity_pairs q6_K/q8_0)
      else()   # a pair without GPU kernels (Q6_K gate/up) is refused by native_expert_supported, not run
        add_test(NAME native_expert_parity_refuses_q6_K COMMAND native_expert_parity --synthetic q6_K/q8_0)
        set_tests_properties(native_expert_parity_refuses_q6_K PROPERTIES WILL_FAIL TRUE)
      endif()
      foreach(_pair ${_hyper_parity_pairs})
        string(REPLACE "/" "_" _name "${_pair}")
        add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
        set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
      endforeach()
      add_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
      # #290: the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit
      add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
    endif()
  endif()
  # #296's real-weight checks (OrcaRouter Q4_K_S files; docs/ORCA_Q4_K_S.md) - test programs, not part of a release
  if(HYPER_ENABLE_CUDA AND HYPER_BUILD_TESTS)
    add_executable(ple_q5_parity src/kernels/ple_q5_parity.cpp)
    target_link_libraries(ple_q5_parity PRIVATE hyper_kernels hyper_artifact ggml-base ${_hyper_gpu_runtime_target})
    add_executable(q5_projection_parity src/kernels/q5_projection_parity.cpp)
    target_include_directories(q5_projection_parity PRIVATE ${_hyper_gpu_include_directories})
    target_link_libraries(q5_projection_parity PRIVATE hyper_kernels hyper_artifact ggml-base ${_hyper_gpu_runtime_target})
    # #291: the FP8 PLE table (tools/ple_fp8_pack.py) through PleTable vs the checkpoint's own values
    add_executable(ple_fp8_parity src/kernels/ple_fp8_parity.cpp)
    target_link_libraries(ple_fp8_parity PRIVATE hyper_kernels ${_hyper_gpu_runtime_target})
  endif()
endif()

if(HYPER_ENABLE_CUDA AND HYPER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE hyper_kernels hyper_kernels_cpu ${_hyper_gpu_runtime_target})
endif()

if(HYPER_BUILD_TESTS)
  if(WIN32)
    add_executable(pool_affinity_test tests/kernels/cpu/pool_affinity_test.cpp)
    target_include_directories(pool_affinity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
    target_link_libraries(pool_affinity_test PRIVATE hyper_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pool_affinity_test tests/kernels/cpu/pool_affinity_linux_test.cpp)
    target_include_directories(pool_affinity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
    target_link_libraries(pool_affinity_test PRIVATE hyper_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from tools/gpu_session.py)
  if(HYPER_ENABLE_CUDA OR HYPER_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test tests/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE hyper_kernels hyper_artifact ${_hyper_gpu_runtime_target})
  endif()

  add_executable(expert_multi_test tests/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE hyper_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)
  set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)   # no AVX-512: skipped

  # PR #706: the opt-in AVX-2 Q2_0 bit-plane kernel (HYPER_Q2_BITPLANE=1) against the legacy one, bitwise alone/window
  if(HYPER_BUILD_TESTS AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64|X86")
    add_executable(q2_bitplane_parity src/kernels/cpu/q2_bitplane_parity.cpp)
    target_link_libraries(q2_bitplane_parity PRIVATE hyper_kernels_cpu)
    add_test(NAME q2_bitplane_parity COMMAND q2_bitplane_parity)
    set_tests_properties(q2_bitplane_parity PROPERTIES ENVIRONMENT "HYPER_Q2_BITPLANE=1")
  endif()

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE hyper_kernels_cpu)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file would otherwise be reported as a pass by a test that skipped everything.
  add_test(NAME expert_parity COMMAND expert_parity --selftest
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(pool_test tests/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE hyper_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE hyper_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)

  # #795: nothing an AVX2-only CPU can reach may hold AVX-512 / AVX-VNNI-class instructions.  (1) the linked test binary
  # (every CPU kernel file plus ggml-cpu; on Linux, the kernel library) is disassembled and any function with such instructions must be a kernel of
  # a wide-ISA file, not a weak / COMDAT copy and not a probe or helper that every CPU runs; (2) with -DHYPER_SDE=<sde>
  # (Intel SDE) the CPU tests run on an emulated AVX2-only Haswell and on an Alder Lake (AVX-VNNI, no AVX-512): SDE stops
  # at the first instruction the chip does not have.
  if(TARGET iq_avx2_parity)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      if(MSVC)
        target_link_options(iq_avx2_parity PRIVATE /MAP)
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
                 $<TARGET_FILE:iq_avx2_parity> --map $<TARGET_FILE_DIR:iq_avx2_parity>/iq_avx2_parity.map)
      else()
        # the library, not the binary: a Linux source build compiles ggml-cpu for the build machine on purpose
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
                 $<TARGET_FILE:hyper_kernels_cpu>)
      endif()
      set_tests_properties(isa_guard_check PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  endif()
  set(HYPER_SDE "" CACHE FILEPATH "Intel SDE (sde / sde64): also run the CPU tests on an emulated AVX2-only and an AVX-VNNI-only CPU")
  if(HYPER_SDE AND TARGET iq_avx2_parity)
    foreach(_chip hsw adl)
      foreach(_t iq_avx2_parity q8k_quant_parity router_dot_parity pool_tasks_test q2_bitplane_parity)
        if(TARGET ${_t})
          add_test(NAME sde_${_chip}_${_t} COMMAND ${HYPER_SDE} -${_chip} -- $<TARGET_FILE:${_t}>)
          set_tests_properties(sde_${_chip}_${_t} PROPERTIES TIMEOUT 900)
        endif()
      endforeach()
      if(TARGET q2_bitplane_parity)
        set_tests_properties(sde_${_chip}_q2_bitplane_parity PROPERTIES ENVIRONMENT "HYPER_Q2_BITPLANE=1")
      endif()
    endforeach()
  endif()

  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
    add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
  # --aux-cpus: the CPU-set derivation (pure) and the placement of live threads; header-only, no GPU
  add_executable(aux_cpus_test tests/platform/aux_cpus_test.cpp)
  target_include_directories(aux_cpus_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(aux_cpus_test PRIVATE Threads::Threads)
  add_test(NAME aux_cpus_test COMMAND aux_cpus_test)
endif()

# Host-only tests, including on non-CUDA builds.
if(HYPER_BUILD_TESTS)
  add_executable(hyper_q35_scratch_arena_test tests/engines/qwen35/model/q35_scratch_arena_test.cpp)
  target_include_directories(hyper_q35_scratch_arena_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35)
  add_test(NAME hyper_q35_scratch_arena_test COMMAND hyper_q35_scratch_arena_test)
  add_executable(qwen4_stage_copy_test tests/engines/qwen4/host/stage_copy_test.cpp)
  target_include_directories(qwen4_stage_copy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_stage_copy_test COMMAND qwen4_stage_copy_test)
  add_executable(qwen4_vram_hysteresis_test tests/engines/qwen4/host/vram_hysteresis_test.cpp)
  target_include_directories(qwen4_vram_hysteresis_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_vram_hysteresis_test COMMAND qwen4_vram_hysteresis_test)
endif()

# Shared prepared-input GDN recurrence. Either engine may link this library;
# only the Hyper Qwen35 adapter is integrated initially. Keep FP32/BF16 hi+lo math
# separate from the MMQ targets' -use_fast_math compilation options.
if(HYPER_NATIVE_EXPERTS AND HYPER_ENABLE_CUDA)
  add_library(hyper_gdn_mma STATIC src/kernels/cuda/gdn_mma.cu)
  target_include_directories(hyper_gdn_mma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_gg}/src/ggml-cuda)
  target_link_libraries(hyper_gdn_mma PRIVATE ggml-base ${_hyper_gpu_runtime_target})
  if(HYPER_BUILD_TESTS)
    add_executable(hyper_gdn_mma_policy_test tests/kernels/gdn_mma_policy_test.cpp)
    target_include_directories(hyper_gdn_mma_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME hyper_gdn_mma_policy_test COMMAND hyper_gdn_mma_policy_test)
    add_executable(gdn_mma_test tests/kernels/gdn_mma_test.cu)
    target_link_libraries(gdn_mma_test PRIVATE hyper_gdn_mma ${_hyper_gpu_runtime_target})
    add_test(NAME gdn_mma_test COMMAND gdn_mma_test)
    set_tests_properties(gdn_mma_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()

# ---- hyper: Qwen3.6 / Cyber-Tiel, Flint and Inkling 2, read from their GGUF files ----
#
# The product engine.  It shares the quantized matvec kernels and the GGUF reader, and takes the
# CPU experts' dot products from ggml-cpu.  On HIP it is the same CUDA-shaped code through the hip_compat headers
# (the wave32 RDNA backend; gfx906's wave64 compat layer is not supported here).
if(HYPER_NATIVE_EXPERTS AND (HYPER_ENABLE_CUDA OR HYPER_ENABLE_HIP) AND NOT HYPER_HIP_GFX906)
  # The prompt path's quantized products: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the types the model's
  # GGUFs keep their matrices in (the list in src/hyper/mmq.cu), from the same llama.cpp checkout and
  # with the same host symbols.  A library of its own, so that what `hyper` multiplies with MMQ stays as it is.
  if(NOT _hyper_mmq)   # a HIP build without HYPER_PREFILL_MMQ has not set these up yet
    set(_hyper_mmq ${_hyper_gg}/src/ggml-cuda)
  endif()
  # Navi 12 / Navi 14 (gfx1011, gfx1012) have the signed dot4 that llama.cpp's ggml_cuda_dp4a leaves to RDNA1's SDWA
  # sequence (its vendors/hip.h counts gfx1012 as RDNA1); include/hyper/hip_compat/intrinsics.hpp has the
  # measurement.  A HIP build for either has the checkout's common.cuh take __builtin_amdgcn_sdot4 there as well: the
  # same products.  The checkout is downloaded, not part of this tree, so it is patched here, once, by its exact line;
  # HYPER_GFX1012_SDWA_DOT=ON (the HIP build options) leaves it as it is.
  if(HYPER_ENABLE_HIP AND CMAKE_HIP_ARCHITECTURES MATCHES "gfx101[12]" AND NOT HYPER_GFX1012_SDWA_DOT)
    set(_hyper_cc ${_hyper_mmq}/common.cuh)
    file(READ ${_hyper_cc} _hyper_cc_text)
    set(_hyper_cc_old "#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__)\n    c = __builtin_amdgcn_sdot4")
    set(_hyper_cc_new "#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__) || defined(__gfx1011__) || defined(__gfx1012__)\n    c = __builtin_amdgcn_sdot4")
    string(FIND "${_hyper_cc_text}" "${_hyper_cc_old}" _hyper_cc_at)
    if(_hyper_cc_at GREATER -1)
      string(REPLACE "${_hyper_cc_old}" "${_hyper_cc_new}" _hyper_cc_text "${_hyper_cc_text}")
      file(WRITE ${_hyper_cc} "${_hyper_cc_text}")
      message(STATUS "gfx1011/gfx1012: ${_hyper_cc}'s ggml_cuda_dp4a takes the signed dot4")
    endif()
  endif()
  set(_hyper_mmq_instances "")
  foreach(_t q4_0 q4_1 q5_0 q5_1 q8_0 q2_k q3_k q4_k q5_k q6_k iq1_s iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl
             iq4_xs)
    list(APPEND _hyper_mmq_instances ${_hyper_mmq}/template-instances/mmq-instance-${_t}.cu)
  endforeach()
  # MXFP4 and NVFP4: on RTX 50 llama.cpp's tiles use the FP4 MMA with block scales, which exists only in the
  # arch-specific target, so on CUDA their instances alone are built with 12x -> 12xa, as Hyper's W4A4 unit is.  A
  # Blackwell other than 12.0 has no image of them, and Mmq::fits() leaves MXFP4 out there.  NVFP4 takes this
  # instance only on a 12.0 card with HYPER_PREFILL_NVFP4=w4a4; otherwise its tiles are mmq_nvfp4.cu's int8 ones,
  # built for the architectures as given.  On HIP there is no NVFP4 prompt product.
  set(_hyper_mxfp4 ${_hyper_mmq}/template-instances/mmq-instance-mxfp4.cu)
  if(HYPER_ENABLE_HIP)
    list(APPEND _hyper_mmq_instances ${_hyper_mxfp4})
  else()
    list(APPEND _hyper_mxfp4 ${_hyper_mmq}/template-instances/mmq-instance-nvfp4.cu)
    # `native`, `all` and `all-major` are resolved by CMake only after enable_language(CUDA), into
    # CMAKE_CUDA_ARCHITECTURES_NATIVE / _ALL / _ALL_MAJOR, so rewriting this list as given would silently drop the FP4
    # `a` suffix.  Resolve those three inputs first, then add the suffix to every 12.x entry.
    set(_hyper_fp4_archs "")
    foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
      if(_a STREQUAL "native")
        list(APPEND _hyper_fp4_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
      elseif(_a STREQUAL "all")
        list(APPEND _hyper_fp4_archs ${CMAKE_CUDA_ARCHITECTURES_ALL})
      elseif(_a STREQUAL "all-major")
        list(APPEND _hyper_fp4_archs ${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR})
      else()
        list(APPEND _hyper_fp4_archs "${_a}")
      endif()
    endforeach()
    if(_hyper_fp4_archs STREQUAL "")
      message(FATAL_ERROR
        "CMAKE_CUDA_ARCHITECTURES '${CMAKE_CUDA_ARCHITECTURES}' could not be resolved to a numeric list (CMake's own "
        "native detection found no card), so the FP4 '12xa' target cannot be written.  Pass the card's value, such as "
        "-DCMAKE_CUDA_ARCHITECTURES=120.")
    endif()
    list(TRANSFORM _hyper_fp4_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _hyper_fp4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(hyper_mmq_mxfp4 OBJECT ${_hyper_mxfp4})
    set_target_properties(hyper_mmq_mxfp4 PROPERTIES CUDA_ARCHITECTURES "${_hyper_fp4_archs}")
    target_include_directories(hyper_mmq_mxfp4 PRIVATE ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_mmq})
    target_compile_options(hyper_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(hyper_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    list(APPEND _hyper_mmq_instances $<TARGET_OBJECTS:hyper_mmq_mxfp4>)
  endif()
  if(HYPER_ENABLE_HIP)
    # CMake does not infer HIP from the .cu suffixes outside src/ (and drops a .cu source it has no language
    # for), and ggml's MMQ sources take its native HIP path (vendors/hip.h) instead of the hip_compat headers.
    set_source_files_properties(${_hyper_mmq}/quantize.cu ${_hyper_mmq_instances} PROPERTIES LANGUAGE HIP)
  endif()
  # S1: the one third-party import an engine names.  An engine lists no ggml path and
  # links this interface target plus hyper_mmq; the pinned checkout's headers come
  # through here, never through a per-engine include list.
  add_library(hyper_llamacpp INTERFACE)
  target_include_directories(hyper_llamacpp INTERFACE
    ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_mmq})

  # llama.cpp's CUDA adapter: the prompt quantizer, the MMQ template instances and the
  # host symbols both call.  This is third-party code with global symbols; our MMQ facade
  # (`mmq.cu`, `mmq_nvfp4*.cu`) is compiled per engine, not here.
  add_library(hyper_mmq STATIC third_party/records/llama.cpp/glue/ggml_cuda_host.cu ${_hyper_mmq}/quantize.cu
              ${_hyper_mmq_instances})
  target_include_directories(hyper_mmq PRIVATE ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_mmq}
                                                    ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(hyper_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  if(MSVC)
    target_compile_options(hyper_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
  endif()
  if(HYPER_ENABLE_HIP)
    target_compile_definitions(hyper_mmq PRIVATE GGML_USE_HIP=1)
    target_link_libraries(hyper_mmq PUBLIC ggml-base hip::host)
  else()
    target_compile_definitions(hyper_mmq PRIVATE HYPER_NVFP4=1)
    target_link_libraries(hyper_mmq PUBLIC ggml-base ${_hyper_gpu_runtime_target})
  endif()

  if(HYPER_ENABLE_CUDA)
    target_compile_definitions(hyper_mmq PUBLIC HYPER_GDN_MMA=1)
    # Private: an engine carries its own gdn_mma.cu (S3), so the shared library is
    # linked only to satisfy the adapter's own test, never the engines.
    target_link_libraries(hyper_mmq PRIVATE hyper_gdn_mma)

    add_executable(hyper_gdn_mma_test tests/oracle/gdn_mma_test.cu src/hyper/kernels.cu)
    target_include_directories(hyper_gdn_mma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                               ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda)
    target_link_libraries(hyper_gdn_mma_test PRIVATE hyper_gdn_mma hyper_mmq ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
    add_test(NAME hyper_gdn_mma_test COMMAND hyper_gdn_mma_test)
    set_tests_properties(hyper_gdn_mma_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  # The engine binary is the shell plus the four containers; see the block below. The flat
  # four-family tree is retired and its sources are gone. The hyper_<arch> libraries are defined
  # below; CMake resolves forward target links at generate time.
  add_executable(hyper src/hyper/shell/main.cpp
    src/hyper/arch/qwen4/runtime/cli/defaults.cpp src/hyper/arch/qwen4/runtime/cli/defaults.hpp
    src/hyper/host/conversation_memory.cpp src/hyper/host/conversation_file.cpp)
  # The launcher defaults are inline in defaults.hpp and compiled into the engine through args.cpp: the
  # generated wrapper puts args.cpp in the engine's namespace, so a separate unit cannot hold the table.
  # Both files are listed here so the target shows them, but neither is compiled on its own.
  set_source_files_properties(
    src/hyper/arch/qwen4/runtime/cli/defaults.cpp src/hyper/arch/qwen4/runtime/cli/defaults.hpp
    PROPERTIES HEADER_FILE_ONLY TRUE)
  target_include_directories(hyper PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${_hyper_gpu_include_directories}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell)
  target_compile_definitions(hyper PRIVATE HYPER_DEV_ENV_CUDA=1)
  # the driver's virtual memory calls: the attention caches grow with the conversation; on HIP they are HIP's
  # memory management calls, which the HIP runtime itself provides (hip_compat/cuda.h)
  if(HYPER_ENABLE_HIP)
    set(_hyper_driver "")
  else()
    set(_hyper_driver CUDA::cuda_driver)
  endif()
  target_link_libraries(hyper PRIVATE hyper_qwen35 hyper_flint hyper_inkling2 hyper_qwen4
    hyper_kernels_cpu
    ggml-cpu ggml-base ${_hyper_gpu_blas_target}
    ${_hyper_gpu_runtime_target} ${_hyper_driver} Threads::Threads)
  if(HYPER_ENABLE_VISION)
    target_compile_definitions(hyper PRIVATE HYPER_ENABLE_VISION=1)
    target_link_libraries(hyper PRIVATE mtmd llama)
  endif()
  # cudart is static, but cuBLAS is a pair of DLLs loaded at startup.  Copy them beside hyper.exe, so the engine
  # starts without the toolkit's bin on PATH; a machine with only the driver would otherwise fail before the first
  # token with a missing-DLL dialog.  CUDA 13 puts them in bin\x64, older toolkits in bin, so both are searched.
  # The install rule carries the same files.
  if(WIN32 AND HYPER_ENABLE_CUDA)
    set(_hyper_cuda_dirs "")
    if(CUDAToolkit_BIN_DIR)
      list(APPEND _hyper_cuda_dirs "${CUDAToolkit_BIN_DIR}" "${CUDAToolkit_BIN_DIR}/x64")
    endif()
    if(CMAKE_CUDA_COMPILER)
      get_filename_component(_hyper_nvcc_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
      list(APPEND _hyper_cuda_dirs "${_hyper_nvcc_bin}" "${_hyper_nvcc_bin}/x64")
    endif()
    list(REMOVE_DUPLICATES _hyper_cuda_dirs)
    set(_hyper_cublas_dlls "")
    foreach(_dir IN LISTS _hyper_cuda_dirs)
      file(GLOB _found "${_dir}/cublas64_*.dll" "${_dir}/cublasLt64_*.dll")
      if(_found)
        list(APPEND _hyper_cublas_dlls ${_found})
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _hyper_cublas_dlls)
    if(_hyper_cublas_dlls)
      foreach(_dll IN LISTS _hyper_cublas_dlls)
        add_custom_command(TARGET hyper POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:hyper>"
          VERBATIM)
        install(FILES "${_dll}" DESTINATION .)
      endforeach()
      message(STATUS "Hyper: copying cuBLAS next to hyper.exe: ${_hyper_cublas_dlls}")
    else()
      message(WARNING "Hyper: no cublas64_*.dll under the CUDA toolkit's bin or bin/x64; hyper.exe will need "
                      "the toolkit's bin on PATH at run time")
    endif()
    install(TARGETS hyper RUNTIME DESTINATION .)
  elseif(UNIX AND NOT APPLE AND HYPER_ENABLE_CUDA)
    # B2: on Linux cuBLAS stays a shared library.  The install tree carries that pair beside hyper and hyper
    # finds it through $ORIGIN, so a `cmake --install` prefix runs without LD_LIBRARY_PATH and without the
    # toolkit on the machine.  Only these two libraries are copied, never the rest of the toolkit.
    set(_hyper_cublas_sos "")
    if(CUDAToolkit_LIBRARY_DIR)
      file(GLOB _found "${CUDAToolkit_LIBRARY_DIR}/libcublas.so*" "${CUDAToolkit_LIBRARY_DIR}/libcublasLt.so*")
      if(_found)
        list(APPEND _hyper_cublas_sos ${_found})
        list(REMOVE_DUPLICATES _hyper_cublas_sos)
      endif()
    endif()
    # cudart is the STATIC runtime here (CUDA::cudart_static above), so there is normally no libcudart.so to carry.  A
    # toolkit without the static import falls back to CUDA::cudart (the shared library): copy it too, or the engine
    # needs the toolkit's lib64 on LD_LIBRARY_PATH even in an install tree.
    set(_hyper_cudart_sos "")
    if(_hyper_gpu_runtime_target STREQUAL "CUDA::cudart" AND CUDAToolkit_LIBRARY_DIR)
      file(GLOB _found_runtime "${CUDAToolkit_LIBRARY_DIR}/libcudart.so*")
      if(_found_runtime)
        list(APPEND _hyper_cudart_sos ${_found_runtime})
        list(REMOVE_DUPLICATES _hyper_cudart_sos)
      endif()
    endif()
    # $ORIGIN on the build tree as well: the lab copies build/hyper to build/,
    # not the install tree, and a build-only rpath points into the toolkit.
    set_target_properties(hyper PROPERTIES INSTALL_RPATH "\$ORIGIN" BUILD_RPATH "\$ORIGIN")
    # The build tree needs the same pair: the lab copies build/hyper to build/ and does not
    # walk the toolkit, so the two libraries must sit beside the built engine already.
    if(_hyper_cublas_sos)
      foreach(_so IN LISTS _hyper_cublas_sos)
        add_custom_command(TARGET hyper POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_so}" "$<TARGET_FILE_DIR:hyper>"
          VERBATIM)
      endforeach()
      message(STATUS "Hyper: copying cuBLAS next to hyper: ${_hyper_cublas_sos}")
    endif()
    if(_hyper_cudart_sos)
      foreach(_so IN LISTS _hyper_cudart_sos)
        add_custom_command(TARGET hyper POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_so}" "$<TARGET_FILE_DIR:hyper>"
          VERBATIM)
      endforeach()
      message(STATUS "Hyper: no static cudart in this toolkit; copying the shared one next to hyper: ${_hyper_cudart_sos}")
    endif()
    install(TARGETS hyper RUNTIME DESTINATION .)
    if(_hyper_cublas_sos)
      install(FILES ${_hyper_cublas_sos} DESTINATION .)
      message(STATUS "Hyper: installing cuBLAS beside hyper: ${_hyper_cublas_sos}")
    else()
      message(WARNING "Hyper: no libcublas under '${CUDAToolkit_LIBRARY_DIR}'; hyper will need the toolkit's "
                      "lib64 on LD_LIBRARY_PATH at run time")
    endif()
    if(_hyper_cudart_sos)
      install(FILES ${_hyper_cudart_sos} DESTINATION .)
    endif()
  endif()

  # The lab learns which flags it may send by running `<engine> --help` and reading every
  # `--flag` in the output. A bare --help that refuses therefore costs the run its
  # --max-context, and the engine starts on its own default of 8192. These pin the answering
  # contract: exit 0, and the option list present with and without an engine chosen.
  if(HYPER_BUILD_TESTS)
    add_test(NAME hyper_help_test COMMAND hyper --help)
    set_tests_properties(hyper_help_test PROPERTIES
      PASS_REGULAR_EXPRESSION "--max-context[^\n]*default 8192"
      LABELS suite)
    add_test(NAME hyper_arch_help_test COMMAND hyper --arch qwen4 --help)
    set_tests_properties(hyper_arch_help_test PROPERTIES
      PASS_REGULAR_EXPRESSION "--max-context"
      LABELS suite)
    add_test(NAME hyper_version_test COMMAND hyper --version)
    set_tests_properties(hyper_version_test PROPERTIES
      PASS_REGULAR_EXPRESSION "hyper"
      LABELS suite)
  endif()

  # ---- one binary, four engines ----
  # Each arch folder is a self-contained engine: its host, its model code, its kernels,
  # its quantized products, its device and memory layer, and its drafter policy. The
  # generated wrapper TUs compile that copy inside its own namespace (hyper_<arch>) so four
  # engines link into one hyper.exe without colliding. Nothing here links a shared engine
  # library; the only shared targets are ggml, llama.cpp's CUDA adapter (quantize.cu, the
  # MMQ template instances, ggml_cuda_host.cu) and the GDN adapter.
  set(_hyper_arches qwen35 flint inkling2 qwen4)
  foreach(_arch IN LISTS _hyper_arches)
    # One wrapper per source file, generated by tools/make_unity.py.
    file(GLOB _hyper_sources
      "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/${_arch}/*.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/${_arch}/*.cu")
    if(NOT _hyper_sources)
      message(FATAL_ERROR "Hyper: no wrappers for ${_arch}; run tools/make_unity.py --all")
    endif()
    add_library(hyper_${_arch} STATIC ${_hyper_sources})
    # Every engine includes its own headers relative to its root
    # (`#include "model/qwen4.hpp"`), so a file can move module without
    # rewriting a path relative to its old neighbour.
    # Its own folder heads the list: every copied header (S2) resolves locally.  The only
    # other project path is the host contract (`hyper/host/`), allowed by the program plan.
    # No ggml or MMQ path here: hyper_llamacpp carries them.
    target_include_directories(hyper_${_arch} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_arch}
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_BINARY_DIR}/generated
      ${_hyper_gpu_include_directories})
    target_compile_definitions(hyper_${_arch} PRIVATE
      HYPER_DEV_ENV_CUDA=1 HYPER_Q6K_EXPERTS=1 HYPER_GDN_MMA=1 HYPER_NVFP4=1 ${_hyper_fat_define})
    # The Qwen4 unit's chunked GDN prefill (kernels/gdn_mma.cu) sits behind this
    # compile guard, and ARCHITECTURE.md documents the prefill as using it by
    # default with HYPER_GDN_MMA=0 as the control arm.  Without the guard the call
    # sites in kernels.cu compile out, so the documented path never existed in
    # this build and a prompt read ran the row-at-a-time chain instead.  Scoped to
    # this arch: the other three do not define it and their behaviour is unchanged.
    if(_arch STREQUAL "qwen4")
      target_compile_definitions(hyper_qwen4 PRIVATE HYPER_GDN_MMA_KERNELS=1)
      # The 8-row Q4_K host expert kernel (experts/cpu_iq8.cpp) checks AVX2/FMA/F16C at run time.
      # The TU that includes it must be built with that ISA, or the check can only ever fall back.
      # The vector silu epilogue (experts/cpu_silu.cpp) is the same shape: its own TU `/arch:AVX2`,
      # CPUID-dispatched, returning false to keep the scalar std::exp byte for byte.  The vector Q8_K
      # quantizer (experts/cpu_quant.cpp) is the same shape again: returning false keeps ggml's
      # from_float byte for byte.
      if(MSVC)
        set_source_files_properties(
          "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/qwen4/w_cpu_iq8.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/qwen4/w_cpu_q5k.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/qwen4/w_cpu_silu.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/qwen4/w_cpu_quant.cpp"
          PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      else()
        set_source_files_properties(
          "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/qwen4/w_cpu_iq8.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/qwen4/w_cpu_q5k.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/qwen4/w_cpu_silu.cpp"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/shell/gen/qwen4/w_cpu_quant.cpp"
          PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
      endif()
    endif()
    if(MSVC)
      # /bigobj is an MSVC object flag. Passed bare to nvcc it is read as a second
      # input file, which fails the compile phase. Route it per language.
      target_compile_options(hyper_${_arch} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    # llama.cpp's launch-policy lambdas and the MMQ tiles: the adapter is built with
    # these, so a copy built without them would not match its arithmetic.
    target_compile_options(hyper_${_arch} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(HYPER_ENABLE_VISION)
      target_compile_definitions(hyper_${_arch} PRIVATE HYPER_ENABLE_VISION=1)
      target_link_libraries(hyper_${_arch} PRIVATE mtmd llama)
    endif()
    target_link_libraries(hyper_${_arch} PRIVATE hyper_llamacpp hyper_mmq
      ggml-cpu ggml-base ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target}
      ${_hyper_driver} Threads::Threads)
    list(APPEND _hyper_engine_libs hyper_${_arch})
  endforeach()

  # needs the model file, so it is run by hand: hyper_expert_parity MODEL.gguf
  add_executable(hyper_expert_parity tests/engines/qwen4/tools/expert_parity.cpp src/hyper/arch/qwen4/experts/cpu_experts.cpp src/hyper/arch/qwen4/kernels/mmq/mmq.cu src/hyper/kernels.cu)
  target_include_directories(hyper_expert_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                       ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4
                                                       ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_gg}/src/ggml-cuda
                                                       ${_hyper_gpu_include_directories})
  target_compile_options(hyper_expert_parity PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  target_link_libraries(hyper_expert_parity PRIVATE hyper_mmq hyper_kernels hyper_kernels_cpu ggml-cpu ggml-base
                                                  ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target}
                                                  Threads::Threads)
  # what a CPU drafter would cost a window: the block's products and its attention, on this CPU's kernels.
  # Needs the drafter file, so it is run by hand: hyper_draft_cpu_bench DRAFTER.gguf [THREADS] [POS]
  add_executable(hyper_draft_cpu_bench tests/engines/qwen4/tools/draft_cpu_bench.cpp src/hyper/arch/qwen4/experts/cpu_experts.cpp)
  target_include_directories(hyper_draft_cpu_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  target_link_libraries(hyper_draft_cpu_bench PRIVATE hyper_kernels_cpu ggml-cpu ggml-base Threads::Threads)
  # its attention is plain C++ loops: fast math lets the compiler vectorize them, as a hand-written kernel would be.
  # A bench, not the engine (the engine's CPU kernels are intrinsics, see src/kernels/cpu/).
  if(MSVC)
    set_source_files_properties(tests/engines/qwen4/tools/draft_cpu_bench.cpp PROPERTIES COMPILE_OPTIONS "/fp:fast;/arch:AVX2")
  else()
    set_source_files_properties(tests/engines/qwen4/tools/draft_cpu_bench.cpp PROPERTIES COMPILE_OPTIONS "-ffast-math")
  endif()
  # a prompt batch's routing on the card against the hosts' routing; needs a card, so it is run by hand
  add_executable(hyper_route_test tests/oracle/route_test.cu src/hyper/kernels.cu)
  target_include_directories(hyper_route_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                    ${_hyper_gpu_include_directories})
  target_link_libraries(hyper_route_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  # the fused residual sum, RMS norm and Q8_1 quantization against the three launches; needs a card, run by hand
  add_executable(hyper_norm_q8_test tests/oracle/norm_q8_test.cu src/hyper/kernels.cu)
  target_include_directories(hyper_norm_q8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                      ${_hyper_gpu_include_directories})
  target_link_libraries(hyper_norm_q8_test PRIVATE hyper_kernels ${_hyper_gpu_blas_target}
                                                  ${_hyper_gpu_runtime_target})
  # a prompt batch's products with few outputs against the same sums on the host; needs a card, run by hand
  add_executable(hyper_gemm_small_test tests/oracle/gemm_small_test.cu src/hyper/kernels.cu)
  target_include_directories(hyper_gemm_small_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${_hyper_gpu_include_directories})
  target_link_libraries(hyper_gemm_small_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  # attend()'s blocks of rows against its other kernels and itself; needs a card, so it is run by hand
  add_executable(hyper_attend_test tests/oracle/attend_test.cu src/hyper/kernels.cu)
  target_include_directories(hyper_attend_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                     ${_hyper_gpu_include_directories})
  target_link_libraries(hyper_attend_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  # the KV head's Hadamard transform against a host reference, self-inverse, dot product invariant;
  # needs a card, so it is run by hand
  add_executable(hyper_fwht_test tests/oracle/fwht_test.cu src/hyper/fwht.cu)
  target_include_directories(hyper_fwht_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                    ${_hyper_gpu_include_directories})
  target_link_libraries(hyper_fwht_test PRIVATE ${_hyper_gpu_runtime_target})
  add_test(NAME hyper_fwht_test COMMAND hyper_fwht_test)
  set_tests_properties(hyper_fwht_test PROPERTIES SKIP_RETURN_CODE 77)
  # the fused --kv-rotate paths (store and gate) against fwht_rows() then the plain path; needs a card
  add_executable(hyper_store_rot_test tests/oracle/store_rot_test.cu src/hyper/kernels.cu src/hyper/fwht.cu)
  target_include_directories(hyper_store_rot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${_hyper_gpu_include_directories})
  target_link_libraries(hyper_store_rot_test PRIVATE hyper_mmq hyper_kernels ${_hyper_gpu_blas_target}
                                                  ${_hyper_gpu_runtime_target})
  add_test(NAME hyper_store_rot_test COMMAND hyper_store_rot_test)
  set_tests_properties(hyper_store_rot_test PROPERTIES SKIP_RETURN_CODE 77)
  # Inkling 2's attention over the same K/V in q4_0, q8_0 and fp16: each lane against a host reference of its own
  # cache bytes, then the quantized lanes against the fp16 lane; needs a card, so it is run by hand
  add_executable(hyper_ink_kv_fmt_test tests/engines/inkling2/model/ink_kv_fmt_test.cu src/hyper/arch/inkling2/model/inkling2.cu src/hyper/kernels.cu
                                    src/hyper/fwht.cu)
  target_include_directories(hyper_ink_kv_fmt_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2
                                                          ${_hyper_gpu_include_directories})
  target_link_libraries(hyper_ink_kv_fmt_test PRIVATE hyper_mmq hyper_kernels ${_hyper_gpu_blas_target}
                                                    ${_hyper_gpu_runtime_target})
  add_test(NAME hyper_ink_kv_fmt_test COMMAND hyper_ink_kv_fmt_test)
  set_tests_properties(hyper_ink_kv_fmt_test PROPERTIES SKIP_RETURN_CODE 77)
  # The quant tables of each engine must agree on which types have a row.  Each test compiles the
  # engine's own iq_kernels.cu and native_mmvq.cu, not the shared copies, so it proves the engine
  # rather than its twin.  Host only: no card, no CUDA context, fast lane.  HYPER_Q6K_EXPERTS
  # matches the engine build, because type 14 is present in both modes in some engines and
  # flag-gated in others.
  foreach(_qeng qwen35 flint inkling2 qwen4)
    # Qwen4's kernel files are grouped by role under kernels/ (mmq, iq, native, verify, gdn,
    # misc).  The other three engines keep every kernel file flat in kernels/, so these
    # variables are the flat folder for them and the role folder for Qwen4.
    set(_qk_iq ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels)
    set(_qk_native ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels)
    # The PDL/verify TU the tests link beside native_mmvq.cu (launch_pdl calls pdl_scope/pdl_launch_ok):
    # qwen35 keeps only the PDL probe (pdl_scope.cu, QW-9); the others still carry their verify set.
    set(_qk_verify_file ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels/verify_kernels.cu)
    if(_qeng STREQUAL "qwen35")
      set(_qk_verify_file ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels/pdl_scope.cu)
    endif()
    set(_qk_mmq ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels)
    if(_qeng STREQUAL "qwen4")
      set(_qk_iq ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels/iq)
      set(_qk_native ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels/native)
      set(_qk_verify_file ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels/verify/verify_kernels.cu)
      set(_qk_mmq ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels/mmq)
    endif()
    add_executable(${_qeng}_quant_rows_test
      tests/engines/${_qeng}/kernels/quant_rows_test.cpp
      ${_qk_iq}/iq_kernels.cu
      ${_qk_native}/native_mmvq.cu
      ${_qk_verify_file})
    target_include_directories(${_qeng}_quant_rows_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng}/kernels
      ${_hyper_gg}/include ${_hyper_gg}/src
      ${_hyper_gpu_include_directories})
    target_compile_definitions(${_qeng}_quant_rows_test PRIVATE HYPER_Q6K_EXPERTS=1)
    target_link_libraries(${_qeng}_quant_rows_test PRIVATE
      ${_hyper_gpu_runtime_target} ggml-base Threads::Threads)
    add_test(NAME ${_qeng}_quant_rows_test COMMAND ${_qeng}_quant_rows_test)

    # The IQ1_S entry and the MMQ tile rule, per engine.  Host-only tests stay in the fast
    # lane; the device parity tests are one per engine and skip 77 when there is no card.
    set(_qs ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_qeng})
    set(_qts ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/${_qeng})
    foreach(_t mmq_tile_test mmq_gate_test)
      if(EXISTS ${_qts}/kernels/${_t}.cpp)
        # A host-shaped test still links the engine's own kernel translation units: the
        # functions it calls (Mmq::tile_J, the fallback entry) are defined there, and the
        # test must prove the engine, not a shared twin.
        add_executable(${_qeng}_${_t}
          ${_qts}/kernels/${_t}.cpp
          ${_qk_iq}/iq_kernels.cu ${_qk_native}/native_mmvq.cu
          ${_qk_verify_file} ${_qk_mmq}/mmq.cu ${_qk_mmq}/mmq_nvfp4.cu
          ${CMAKE_CURRENT_SOURCE_DIR}/third_party/records/llama.cpp/glue/ggml_cuda_host.cu)
        target_include_directories(${_qeng}_${_t} PRIVATE
          ${CMAKE_CURRENT_SOURCE_DIR}/include ${_qs} ${_qs}/kernels
          ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_gg}/src/ggml-cuda
          ${_hyper_gpu_include_directories})
        target_compile_definitions(${_qeng}_${_t} PRIVATE HYPER_Q6K_EXPERTS=1)
        target_link_libraries(${_qeng}_${_t} PRIVATE
          hyper_mmq ${_hyper_gpu_runtime_target} ggml-base Threads::Threads)
        add_test(NAME ${_qeng}_${_t} COMMAND ${_qeng}_${_t})
      endif()
    endforeach()
    foreach(_t iq1s_parity_test iq1_s_test iq1_s_parity_test mmq_fallback_test mmvq_splitk_parity_test mmvq_planned_down_parity_test)
      if(EXISTS ${_qts}/kernels/${_t}.cu)
        add_executable(${_qeng}_${_t}
          ${_qts}/kernels/${_t}.cu
          ${_qk_iq}/iq_kernels.cu ${_qk_native}/native_mmvq.cu
          ${_qk_verify_file} ${_qk_mmq}/mmq.cu ${_qk_mmq}/mmq_nvfp4.cu
          ${CMAKE_CURRENT_SOURCE_DIR}/third_party/records/llama.cpp/glue/ggml_cuda_host.cu)
        target_include_directories(${_qeng}_${_t} PRIVATE
          ${CMAKE_CURRENT_SOURCE_DIR}/include ${_qs} ${_qs}/kernels
          ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_gg}/src/ggml-cuda
          ${_hyper_gpu_include_directories})
        target_compile_definitions(${_qeng}_${_t} PRIVATE HYPER_Q6K_EXPERTS=1)
        target_link_libraries(${_qeng}_${_t} PRIVATE
          hyper_mmq ${_hyper_gpu_runtime_target} ggml-base Threads::Threads)
        add_test(NAME ${_qeng}_${_t} COMMAND ${_qeng}_${_t})
        set_tests_properties(${_qeng}_${_t} PROPERTIES SKIP_RETURN_CODE 77)
      elseif(EXISTS ${_qts}/kernels/${_t}.cpp)
        # Same sources, C++ test translation unit (a host reference that still links the kernel
        # definitions it calls).
        add_executable(${_qeng}_${_t}
          ${_qts}/kernels/${_t}.cpp
          ${_qk_iq}/iq_kernels.cu ${_qk_native}/native_mmvq.cu
          ${_qk_verify_file} ${_qk_mmq}/mmq.cu ${_qk_mmq}/mmq_nvfp4.cu
          ${CMAKE_CURRENT_SOURCE_DIR}/third_party/records/llama.cpp/glue/ggml_cuda_host.cu)
        target_include_directories(${_qeng}_${_t} PRIVATE
          ${CMAKE_CURRENT_SOURCE_DIR}/include ${_qs} ${_qs}/kernels
          ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_gg}/src/ggml-cuda
          ${_hyper_gpu_include_directories})
        target_compile_definitions(${_qeng}_${_t} PRIVATE HYPER_Q6K_EXPERTS=1)
        target_link_libraries(${_qeng}_${_t} PRIVATE
          hyper_mmq ${_hyper_gpu_runtime_target} ggml-base Threads::Threads)
        add_test(NAME ${_qeng}_${_t} COMMAND ${_qeng}_${_t})
        set_tests_properties(${_qeng}_${_t} PROPERTIES SKIP_RETURN_CODE 77)
      endif()
    endforeach()

  endforeach()

  # Metadata policy tests: each engine's resolver is host-pure, so these run in the fast lane
  # with no card.  They pin the refusal text and the one-time assumption note per key.
  set(_meta_tests
    "qwen4:model/qwen4_metadata_test.cpp"
    "qwen35:host/metadata_gates_test.cpp"
    "inkling2:host/meta_required_test.cpp"
    "flint:host/meta_policy_test.cpp")
  foreach(_pair IN LISTS _meta_tests)
    string(REPLACE ":" ";" _parts "${_pair}")
    list(GET _parts 0 _me)
    list(GET _parts 1 _mp)
    set(_ms ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_me})
    set(_mts ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/${_me})
    if(EXISTS ${_mts}/${_mp})
      add_executable(${_me}_meta_test ${_mts}/${_mp})
      target_include_directories(${_me}_meta_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${_ms} ${_ms}/model ${_ms}/runtime ${_ms}/kernels)
      target_link_libraries(${_me}_meta_test PRIVATE ggml-base)
      add_test(NAME ${_me}_meta_test COMMAND ${_me}_meta_test)
    endif()
  endforeach()

  # Header-only host tests: no card, no model, no engine source.  Each one pins a rule the
  # engine gates on, so it must fail when the rule is reverted.
  set(_host_only_tests
    "qwen4:model/qwen4_route_card_test.cpp"
    "qwen4:model/qwen4_row_table_test.cpp"
    "qwen4:model/qwen4_moe_group_test.cpp"
    "qwen4:model/qwen4_draft_depth_test.cpp"
    "flint:host/resident_gate_test.cpp")
  foreach(_pair IN LISTS _host_only_tests)
    string(REPLACE ":" ";" _parts "${_pair}")
    list(GET _parts 0 _he)
    list(GET _parts 1 _hp)
    set(_hs ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/${_he})
    set(_hts ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/${_he})
    if(EXISTS ${_hts}/${_hp})
      get_filename_component(_hname ${_hp} NAME_WE)
      add_executable(${_he}_${_hname} ${_hts}/${_hp})
      target_include_directories(${_he}_${_hname} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${_hs} ${_hs}/model ${_hs}/runtime ${_hs}/kernels)
      target_link_libraries(${_he}_${_hname} PRIVATE ggml-base)
      add_test(NAME ${_he}_${_hname} COMMAND ${_he}_${_hname})
    endif()
  endforeach()

  # qwen35's --check-batch harness, moved out of the shipping binary (QW-17): a manual tool against a
  # real model on a card, so it is built but not registered as a ctest.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen35/host/check_batch_test.cpp)
    add_executable(qwen35_check_batch_test
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen35/host/check_batch_test.cpp)
    target_include_directories(qwen35_check_batch_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35/model
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35/runtime
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35/kernels)
    target_link_libraries(qwen35_check_batch_test PRIVATE hyper_qwen35
      ggml-cpu ggml-base ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target} Threads::Threads)
  endif()

  # qwen35's draft-only GGUF gate: host-only, header-only, no card.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen35/host/draft_file_gate_test.cpp)
    add_executable(qwen35_draft_file_gate_test
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen35/host/draft_file_gate_test.cpp)
    target_include_directories(qwen35_draft_file_gate_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35/model
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35/runtime)
    target_link_libraries(qwen35_draft_file_gate_test PRIVATE ggml-base)
    add_test(NAME qwen35_draft_file_gate_test COMMAND qwen35_draft_file_gate_test)
  endif()

  # qwen35's router-cache + heat-law port: host-only source-shape pins, no card.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen35/host/qwen35_router_cache_test.cpp)
    add_executable(qwen35_router_cache_test
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen35/host/qwen35_router_cache_test.cpp)
    target_include_directories(qwen35_router_cache_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35/model
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35/runtime)
    target_link_libraries(qwen35_router_cache_test PRIVATE ggml-base)
    add_test(NAME qwen35_router_cache_test COMMAND qwen35_router_cache_test)
  endif()

  # qwen4's optional nextn/MTP block: host-only, header-only, no card.  A trunk-only file must
  # load with the drafter off; a partial block or a flag-required missing head must be refused.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen4/host/nextn_optional_test.cpp)
    add_executable(qwen4_nextn_optional_test
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen4/host/nextn_optional_test.cpp)
    target_include_directories(qwen4_nextn_optional_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4/model
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4/runtime)
    target_link_libraries(qwen4_nextn_optional_test PRIVATE ggml-base)
    add_test(NAME qwen4_nextn_optional_test COMMAND qwen4_nextn_optional_test)
  endif()

  # the layer-complete residency arm: whole-layer admission, spare < one layer, never evict a whole layer (no card)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen4/host/layer_complete_test.cpp)
    add_executable(qwen4_layer_complete_test
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen4/host/layer_complete_test.cpp)
    target_include_directories(qwen4_layer_complete_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4/runtime)
    add_test(NAME qwen4_layer_complete_test COMMAND qwen4_layer_complete_test)
  endif()

  # the dense attention chunk: 512 rows from the 16 MiB budget, a 1024-row call in 2 launches (no card)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen4/host/dense_chunk_test.cpp)
    add_executable(qwen4_dense_chunk_test
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/engines/qwen4/host/dense_chunk_test.cpp)
    target_include_directories(qwen4_dense_chunk_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
    add_test(NAME qwen4_dense_chunk_test COMMAND qwen4_dense_chunk_test)
  endif()

  # attend_batch() against attend() with Flint's heads, sinks and window ring; needs a card
  add_executable(hyper_sink_attend_test tests/oracle/sink_attend_test.cu src/hyper/kernels.cu)
  target_include_directories(hyper_sink_attend_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${_hyper_gpu_include_directories})
  target_link_libraries(hyper_sink_attend_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  # fattn_q8(), fattn_q4() and fattn_f16() (llama.cpp's flash-attention kernel) against attend_batch(), and with
  # `dec` fdec_q8() against attend(); needs a card, run by hand
  add_executable(hyper_fattn_test tests/oracle/fattn_test.cu src/hyper/kernels.cu
                 src/hyper/arch/qwen35/attention/fattn.cu)
  target_include_directories(hyper_fattn_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                    ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_gg}/src/ggml-cuda
                                                    ${_hyper_gpu_include_directories})
  target_compile_options(hyper_fattn_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  target_link_libraries(hyper_fattn_test PRIVATE hyper_mmq ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  # the shipped decode kernel (fdec_q8/q4/f16) had no registered gate; 'dec' covers q4 K/V to 170k rows
  add_test(NAME hyper_fattn_test COMMAND hyper_fattn_test)
  set_tests_properties(hyper_fattn_test PROPERTIES SKIP_RETURN_CODE 77)
  # the decode kernel at a 128-value head (Qwen3.6): q4_0, q8_0 and fp16 against attend(); needs a card
  add_executable(hyper_fdec128_test tests/oracle/fdec128_test.cu src/hyper/kernels.cu
                 src/hyper/arch/qwen35/attention/fattn.cu)
  target_include_directories(hyper_fdec128_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                       ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_gg}/src/ggml-cuda
                                                       ${_hyper_gpu_include_directories})
  target_compile_options(hyper_fdec128_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  target_link_libraries(hyper_fdec128_test PRIVATE hyper_mmq ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME hyper_fdec128_test COMMAND hyper_fdec128_test)
  set_tests_properties(hyper_fdec128_test PROPERTIES SKIP_RETURN_CODE 77)
  # HYPER_STAGED_TILES: the staged experts in size classes, each a launch of its own tile width, against one
  # launch, bit for bit; needs a card
  add_executable(hyper_mmq_tiles_test tests/oracle/mmq_tiles_test.cu src/hyper/arch/qwen4/kernels/mmq/mmq.cu)
  target_include_directories(hyper_mmq_tiles_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4/kernels/mmq ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                        ${_hyper_gg}/include ${_hyper_gg}/src ${_hyper_gg}/src/ggml-cuda
                                                        ${_hyper_gpu_include_directories})
  target_compile_options(hyper_mmq_tiles_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  target_link_libraries(hyper_mmq_tiles_test PRIVATE hyper_mmq ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME hyper_mmq_tiles_test COMMAND hyper_mmq_tiles_test)
  set_tests_properties(hyper_mmq_tiles_test PROPERTIES SKIP_RETURN_CODE 77)
  # the pool of the CPU experts, without a model
  add_executable(qwen4_workers_test tests/engines/qwen4/host/workers_test.cpp src/hyper/arch/qwen4/experts/cpu_experts.cpp)
  target_include_directories(qwen4_workers_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                        ${CMAKE_CURRENT_SOURCE_DIR}/include ${_hyper_gg}/include)
  target_link_libraries(qwen4_workers_test PRIVATE hyper_kernels_cpu ggml-cpu ggml-base Threads::Threads)
  add_test(NAME qwen4_workers_test COMMAND qwen4_workers_test)
  # Qwen4's IQ4_XS gate/up dot on hyper_kernels_cpu's runtime-dispatched iq256_rows: one random row and one
  # Q8_K activation against ggml's vec_dot (rel <= 1e-5), and the call site's CPUID-probed dispatch.  Host only.
  add_executable(qwen4_iq4xs_dot_parity src/hyper/arch/qwen4/experts/iq4xs_dot_parity.cpp
                 src/hyper/arch/qwen4/experts/cpu_experts.cpp)
  target_include_directories(qwen4_iq4xs_dot_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                           ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  target_link_libraries(qwen4_iq4xs_dot_parity PRIVATE hyper_kernels_cpu ggml-cpu ggml-base Threads::Threads)
  add_test(NAME qwen4_iq4xs_dot_parity COMMAND qwen4_iq4xs_dot_parity)
  # the conductor's activation wiring: one push a pass, one loop line, the control arm, depth seeding (no GPU)
  add_executable(qwen4_activation_matrix_test tests/engines/qwen4/host/activation_matrix_test.cpp
                 src/hyper/arch/qwen4/experts/brain/conductor.cpp
                 src/hyper/arch/qwen4/experts/brain/preload.cpp
                 src/hyper/arch/qwen4/experts/brain/tiers.cpp
                 src/hyper/arch/qwen4/experts/brain/activation.cpp)
  target_include_directories(qwen4_activation_matrix_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  add_test(NAME qwen4_activation_matrix_test COMMAND qwen4_activation_matrix_test)
  set_tests_properties(qwen4_activation_matrix_test PROPERTIES LABELS suite)
  # post()/join(): a posted batch returns unfinished, join() waits, and a chain runs its stages in order (host only)
  add_executable(workers_pipeline_test tests/core/workers_pipeline_test.cpp src/hyper/arch/qwen4/experts/cpu_experts.cpp)
  target_include_directories(workers_pipeline_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                           ${CMAKE_CURRENT_SOURCE_DIR}/include ${_hyper_gg}/include)
  target_link_libraries(workers_pipeline_test PRIVATE hyper_kernels_cpu ggml-cpu ggml-base Threads::Threads)
  add_test(NAME workers_pipeline_test COMMAND workers_pipeline_test)
  set_tests_properties(workers_pipeline_test PROPERTIES LABELS suite)
  # the card's MXFP4 product against ggml's dequantizer on random blocks, without a model; needs a card, run by hand
  add_executable(hyper_mxfp4_test tests/oracle/mxfp4_test.cu)
  target_include_directories(hyper_mxfp4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_hyper_gg}/include
                                                    ${_hyper_gpu_include_directories})
  target_link_libraries(hyper_mxfp4_test PRIVATE hyper_kernels ggml-base ${_hyper_gpu_runtime_target})
  # the Q8_0 KV cache kernels (store_q8 / store_q8_at) against a host reference (GPU, synthetic, no model)
  if(HYPER_BUILD_TESTS)
    add_executable(hyper_kv_q8_test tests/oracle/kv_q8_test.cpp src/hyper/kernels.cu)
    target_include_directories(hyper_kv_q8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                       ${_hyper_gpu_include_directories})
    target_link_libraries(hyper_kv_q8_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target}
                                                  Threads::Threads)
    add_test(NAME hyper_kv_q8_test COMMAND hyper_kv_q8_test)
  endif()
endif()

# `enable_testing()` is unconditional and outside the option: HYPER_BUILD_TESTS builds the test binaries, it does not
# decide whether a build tree has a test list.  Gated on it, a default configure wrote no CTestTestfile.cmake and
# `ctest` reported "No tests were found" even though this file registers many (host-only and suite) tests above.
enable_testing()
# Model-level checks may be absent from source distributions.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
  add_subdirectory(tests)
endif()

# Qwen4's PLE n-gram table: the hash, the IQ4_NL row decode and the page reader (read-only mapping by
# default, the unbuffered positioned path with HYPER_PLE_MMAP=0) with a bounded
# row cache.  A synthetic 72-byte-row table in a temp folder: no GPU, no model, no 10.7 GiB download.
if(HYPER_BUILD_TESTS)
  add_executable(qwen4_ple_test tests/core/qwen4_ple_test.cpp src/hyper/arch/qwen4/ple/qwen4_ple.cpp)
  target_include_directories(qwen4_ple_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  add_test(NAME qwen4_ple_test COMMAND qwen4_ple_test)
  # D3: the PLE read split into issue()/collect() behind HYPER_QWEN4_PLE_SPLIT, with today's blocking
  # gather as the fallback arm.  One token in flight per table, and both arms decode the same floats.
  # Host only, synthetic 72-byte rows in the temp folder.  Links the four ple sources the reader needs.
  add_executable(qwen4_ple_split_test tests/engines/qwen4/host/ple_split_test.cpp
                                      src/hyper/arch/qwen4/ple/qwen4_ple.cpp
                                      src/hyper/arch/qwen4/ple/reader/qwen4_ple_reader.cpp
                                      src/hyper/arch/qwen4/ple/prefetch/qwen4_ple_prefetch.cpp
                                      src/hyper/arch/qwen4/ple/block/qwen4_ple_block.cpp)
  target_include_directories(qwen4_ple_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  add_test(NAME qwen4_ple_split_test COMMAND qwen4_ple_split_test)
  # The router doorbell's bookkeeping and every arm it must turn down, host only: the flag parse, the
  # publish/fallback predicates, the bounded wait and its give-up.  The device kernels need a card.
  add_executable(doorbell_test tests/engines/qwen4/host/doorbell_test.cpp)
  target_include_directories(doorbell_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME doorbell_test COMMAND doorbell_test)
  # The Qwen4 tier registry is the only place a lane's optional kernel tier is written down, and
  # gdn_mma_arch asks it instead of testing a captured architecture.  Host only: a synthetic lane feeds
  # the resolver, so a lane this machine lacks is still covered.
  add_executable(qwen4_lane_tier_test tests/engines/qwen4/host/qwen4_lane_tier_test.cpp
                                      src/hyper/arch/qwen4/platform/gpu_lane.cpp)
  target_include_directories(qwen4_lane_tier_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME qwen4_lane_tier_test COMMAND qwen4_lane_tier_test)
  # The MTP draft head scored on a bounded candidate row set instead of the whole vocabulary head:
  # the builder's order, cap and minimum, the -INFINITY mask that makes an untouched row unsamplable,
  # and the full-head fallback arms.  Host only.
  add_executable(head_subset_test tests/engines/qwen4/host/head_subset_test.cpp)
  target_include_directories(head_subset_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME head_subset_test COMMAND head_subset_test)
  # The expert cache updated during generation: a 32-token decayed usage score, a re-rank cadence that never
  # evicts an expert the near layers are about to read, and the arm off leaving the placement untouched.
  add_executable(cache_decay_test tests/engines/qwen4/host/cache_decay_test.cpp
                                   src/hyper/arch/qwen4/experts/brain/conductor.cpp
                                   src/hyper/arch/qwen4/experts/brain/tiers.cpp
                                   src/hyper/arch/qwen4/experts/brain/preload.cpp
                                   src/hyper/arch/qwen4/experts/brain/activation.cpp)
  target_include_directories(cache_decay_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME cache_decay_test COMMAND cache_decay_test)
  # The decode token's wait census: the waits that remain are written down, and a new one on the token path
  # fails the test.  Also pins the reused scratch buffers and the load-time flag reads.  Source reading only.
  add_executable(latency_census_test tests/engines/qwen4/host/latency_census_test.cpp)
  target_include_directories(latency_census_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME latency_census_test COMMAND latency_census_test)
  # The QSA selection doorbell's gate, bounded poll and give-up: a selection is read only after its event
  # answered, and an unanswered one takes today's blocking wait instead of a stale row.  Host only.
  add_executable(sel_doorbell_test tests/engines/qwen4/host/sel_doorbell_test.cpp)
  target_include_directories(sel_doorbell_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME sel_doorbell_test COMMAND sel_doorbell_test)
  # PLE start/long-read overlap: the flag, the issue-before-consume order, and gather() as the due-now arm.
  add_executable(ple_latency_test tests/engines/qwen4/host/ple_latency_test.cpp
                                  src/hyper/arch/qwen4/ple/qwen4_ple.cpp
                                  src/hyper/arch/qwen4/ple/reader/qwen4_ple_reader.cpp
                                  src/hyper/arch/qwen4/ple/prefetch/qwen4_ple_prefetch.cpp
                                  src/hyper/arch/qwen4/ple/block/qwen4_ple_block.cpp)
  target_include_directories(ple_latency_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME ple_latency_test COMMAND ple_latency_test)
  # The draft/sample head seam: a draft row takes the bounded head, the trunk step takes the full head.
  add_executable(output_lin_draft_test tests/engines/qwen4/host/output_lin_draft_test.cpp)
  target_include_directories(output_lin_draft_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME output_lin_draft_test COMMAND output_lin_draft_test)
  # The live draft gear (1-2 base, 3 gated on a held decode rate, 2 s window) and the MTP sampling laws.
  add_executable(mtp_gear_test tests/engines/qwen4/host/mtp_gear_test.cpp)
  target_include_directories(mtp_gear_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME mtp_gear_test COMMAND mtp_gear_test)
  # The idle keep-warm: the flag, no wake while a request runs, the 3 s gate, and the bounded touch plan.
  add_executable(keepwarm_test tests/engines/qwen4/host/keepwarm_test.cpp)
  target_include_directories(keepwarm_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME keepwarm_test COMMAND keepwarm_test)
  # The binary is the flag truth: every new arm and setting is a --defaults row read from its constant, and
  # usage() names every environment arm.
  add_executable(launcher_defaults_test tests/engines/qwen4/host/launcher_defaults_test.cpp)
  target_include_directories(launcher_defaults_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME launcher_defaults_test COMMAND launcher_defaults_test)
  # A small incremental read keeps the expert cache: no per-request phase swap below 8192 rows.
  add_executable(phase_warm_test tests/engines/qwen4/host/phase_warm_test.cpp)
  target_include_directories(phase_warm_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME phase_warm_test COMMAND phase_warm_test)
  # The deferred KV append: publish/consume order, the generation guard, and the full-ring/gap fallbacks.
  add_executable(kv_append_ring_test tests/engines/qwen4/host/kv_append_ring_test.cpp)
  target_include_directories(kv_append_ring_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME kv_append_ring_test COMMAND kv_append_ring_test)
  # No card read or AMD name outside platform/, every new tier row has a fallback, the dead macros are gone.
  add_executable(portability_hygiene_test tests/engines/qwen4/host/portability_hygiene_test.cpp
                                          src/hyper/arch/qwen4/platform/gpu_lane.cpp)
  target_include_directories(portability_hygiene_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME portability_hygiene_test COMMAND portability_hygiene_test)
  # A chunk builds every layer's expert plan once, before its first copy, instead of asking layer by layer.
  add_executable(stage_chunk_plan_test tests/engines/qwen4/host/stage_chunk_plan_test.cpp)
  target_include_directories(stage_chunk_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 include)
  add_test(NAME stage_chunk_plan_test COMMAND stage_chunk_plan_test)
  # The crash guards (a ring row must be a kept position of the live window, the verify window never
  # reads a guess that was not written), the read's staging room against the cache floor, and the
  # CPU expert sum's two buffers.
  hyper_add_suite_test(kv_ring_guard_test tests/engines/qwen4/host/kv_ring_guard_test.cpp src/hyper/arch/qwen4/drafter/draft_policy.cpp)
  target_include_directories(kv_ring_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(prefill_room_test tests/engines/qwen4/host/prefill_room_test.cpp)
  target_include_directories(prefill_room_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(cpu_pipe_test tests/engines/qwen4/host/cpu_pipe_test.cpp)
  target_include_directories(cpu_pipe_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(cpu_down_test tests/engines/qwen4/host/cpu_down_test.cpp src/hyper/arch/qwen4/experts/cpu_experts.cpp)
  target_include_directories(cpu_down_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/include ${_hyper_gg}/include)
  target_link_libraries(cpu_down_test PRIVATE hyper_kernels_cpu ggml-cpu ggml-base Threads::Threads)
  hyper_add_suite_test(step_drain_test tests/engines/qwen4/host/step_drain_test.cpp)
  target_include_directories(step_drain_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(attn_fast_plan_test tests/engines/qwen4/host/attn_fast_plan_test.cpp)
  target_include_directories(attn_fast_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(capture_miss_test tests/engines/qwen4/host/capture_miss_test.cpp)
  target_include_directories(capture_miss_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(miss_promote_test tests/engines/qwen4/host/miss_promote_test.cpp src/hyper/arch/qwen4/runtime/net_load/schedule.cpp)
  target_include_directories(miss_promote_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(cpu_spin_placement_test tests/engines/qwen4/host/cpu_spin_placement_test.cpp)
  target_include_directories(cpu_spin_placement_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(layer_graph_test tests/engines/qwen4/host/layer_graph_test.cpp)
  target_include_directories(layer_graph_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(cpu_pool_budget_test tests/engines/qwen4/host/cpu_pool_budget_test.cpp)
  target_include_directories(cpu_pool_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(cpu_run_tile_test tests/engines/qwen4/host/cpu_run_tile_test.cpp)
  target_include_directories(cpu_run_tile_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(cpu_path_layout_test tests/engines/qwen4/host/cpu_path_layout_test.cpp)
  target_include_directories(cpu_path_layout_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(host_path_test tests/engines/qwen4/host/host_path_test.cpp)
  target_include_directories(host_path_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(policy_v3_test tests/engines/qwen4/host/policy_v3_test.cpp
    src/hyper/arch/qwen4/experts/policy/value.cpp
    src/hyper/arch/qwen4/experts/policy/admit.cpp
    src/hyper/arch/qwen4/experts/policy/evict.cpp
    src/hyper/arch/qwen4/experts/policy/predictors.cpp)
  target_include_directories(policy_v3_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(device_route_test tests/engines/qwen4/host/device_route_test.cpp)
  target_include_directories(device_route_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(mmvq_slots_wide_stride_test tests/engines/qwen4/host/mmvq_slots_wide_stride_test.cpp)
  hyper_add_suite_test(tier_plan_test tests/engines/qwen4/host/tier_plan_test.cpp
    src/hyper/arch/qwen4/experts/brain/tier_plan.cpp)
  target_include_directories(tier_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(netload_executor_test tests/engines/qwen4/host/netload_executor_test.cpp
    src/hyper/arch/qwen4/runtime/net_load/executor.cpp
    src/hyper/arch/qwen4/runtime/net_load/hit_rate.cpp)
  target_include_directories(netload_executor_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(expert_predictor_test tests/engines/qwen4/host/expert_predictor_test.cpp
    src/hyper/arch/qwen4/experts/brain/expert_predictor.cpp)
  target_include_directories(expert_predictor_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
  hyper_add_suite_test(mixed_route_test tests/engines/qwen4/host/mixed_route_test.cpp)
  target_include_directories(mixed_route_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4)
endif()

# Qwen4's QSA indexer: mean-pool then norm then rope, the rectified head score, top-512 selection with ties
# and the trailing partial block, and the two indexer-cache arrays.  Host only: no GPU, no model.
if(HYPER_BUILD_TESTS)
  # Qwen4's sparse attention (attend_mask_q4) against attend() with an empty selection, and against doubles;
  # needs a card
  add_executable(qwen4_attend_mask_test tests/engines/qwen4/model/qwen4_attend_mask_test.cu src/hyper/arch/qwen4/attention/qwen4_attend_mask.cu
                                       src/hyper/arch/qwen4/kernels/misc/kernels.cu)
  target_include_directories(qwen4_attend_mask_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                            ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                            ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_attend_mask_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_attend_mask_test COMMAND qwen4_attend_mask_test)
  set_tests_properties(qwen4_attend_mask_test PROPERTIES SKIP_RETURN_CODE 77)
  # Qwen4's tiled tensor-core QSA attention against attend_mask_q4 on the same cache and selection, the tile cut
  # against the walk it is cut from, and the gather's time at 131072; needs a card
  add_executable(qwen4_attend_flash_test tests/engines/qwen4/model/qwen4_attend_flash_test.cu src/hyper/arch/qwen4/attention/qwen4_attend_mask.cu)
  target_include_directories(qwen4_attend_flash_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                             ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                             ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_attend_flash_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_attend_flash_test COMMAND qwen4_attend_flash_test)
  set_tests_properties(qwen4_attend_flash_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
  add_executable(qwen4_qsa_test tests/core/qwen4_qsa_test.cpp src/hyper/arch/qwen4/attention/qwen4_qsa.cpp)
  target_compile_definitions(qwen4_qsa_test PRIVATE
                             HYPER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_include_directories(qwen4_qsa_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  add_test(NAME qwen4_qsa_test COMMAND qwen4_qsa_test)
  # Qwen4's sparse-mask visibility walk against the pre-walk per-position scan, on randomised selections.
  # Host only: the header carries the one rule the kernel and this test share.
  add_executable(qwen4_attend_mask_walk_test tests/core/qwen4_attend_mask_walk_test.cpp)
  target_include_directories(qwen4_attend_mask_walk_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint)
  add_test(NAME qwen4_attend_mask_walk_test COMMAND qwen4_attend_mask_walk_test)
endif()
# Qwen4 QSA device selection against the host oracle: identical set and ascending order at 1, 4, 63, 64,
# 1023, 4096 and 32768 blocks, and kernel time at 4096, 16384 and 32768.  Needs a card; skips (77) without one.
if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  add_executable(qwen4_qsa_gpu_test tests/core/qwen4_qsa_test.cpp src/hyper/arch/qwen4/attention/qwen4_qsa.cpp src/hyper/arch/qwen4/attention/qsa/pool.cu
                                   src/hyper/arch/qwen4/attention/qsa/score.cu
                                   src/hyper/arch/qwen4/attention/qsa/select.cu
                                   src/hyper/arch/qwen4/attention/qsa/cache.cu)
  target_compile_definitions(qwen4_qsa_gpu_test PRIVATE QSA_GPU_TEST)
  target_include_directories(qwen4_qsa_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                       ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_qsa_gpu_test PRIVATE ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_qsa_gpu_test COMMAND qwen4_qsa_gpu_test)
  set_tests_properties(qwen4_qsa_gpu_test PROPERTIES SKIP_RETURN_CODE 77)
  # P1's packing: qsa_select_device's QsaSelection into the mask's idx_sel_ rows and idx_tail_ (the strided
  # copies and -1 padding qwen4.cpp uses), against the host selection.  Needs a card; skips (77).
  add_executable(qwen4_select_pack_test tests/core/qwen4_select_pack_test.cpp src/hyper/arch/qwen4/attention/qwen4_qsa.cpp
                                     src/hyper/arch/qwen4/attention/qsa/pool.cu
                                   src/hyper/arch/qwen4/attention/qsa/score.cu
                                   src/hyper/arch/qwen4/attention/qsa/select.cu
                                   src/hyper/arch/qwen4/attention/qsa/cache.cu)
  target_include_directories(qwen4_select_pack_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                           ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_select_pack_test PRIVATE ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_select_pack_test COMMAND qwen4_select_pack_test)
  set_tests_properties(qwen4_select_pack_test PROPERTIES SKIP_RETURN_CODE 77)
  # Qwen4's PLE block over a chunk: the batch calls equal the one-row-per-call chain bit for bit, and the
  # block issues 6 launches a chunk, not 6 a row.  Needs a card; skips (77).
  add_executable(qwen4_ple_block_batch_test tests/core/qwen4_ple_block_batch_test.cpp
                                            src/hyper/arch/qwen4/ple/qwen4_ple_block.cu)
  target_include_directories(qwen4_ple_block_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                               ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_ple_block_batch_test PRIVATE ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_ple_block_batch_test COMMAND qwen4_ple_block_batch_test)
  set_tests_properties(qwen4_ple_block_batch_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
  # Qwen4's indexer score kernel against the rule's exact 128-thread tree sum, and the -INFINITY padding.
  # Needs a card; skips (77).
  add_executable(qwen4_qsa_score_test tests/core/qwen4_qsa_score_test.cpp src/hyper/arch/qwen4/attention/qsa/pool.cu
                                   src/hyper/arch/qwen4/attention/qsa/score.cu
                                   src/hyper/arch/qwen4/attention/qsa/select.cu
                                   src/hyper/arch/qwen4/attention/qsa/cache.cu
                                     src/hyper/arch/qwen4/attention/qwen4_qsa.cpp)
  target_include_directories(qwen4_qsa_score_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                          ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_qsa_score_test PRIVATE ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_qsa_score_test COMMAND qwen4_qsa_score_test)
  set_tests_properties(qwen4_qsa_score_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
  # The packed indexer cache (q4_0, q8_0) against f16 end to end: store -> pool -> score on a fixed
  # seed, the cache pre-filled so a skipped pool block cannot pass.  Also pins the recorded (at) arm
  # to the host-position arm byte for byte.  Needs a card; skips (77).
  add_executable(qwen4_qsa_packed_test tests/core/qwen4_qsa_packed_test.cpp src/hyper/arch/qwen4/attention/qsa/pool.cu
                                   src/hyper/arch/qwen4/attention/qsa/score.cu
                                   src/hyper/arch/qwen4/attention/qsa/select.cu
                                   src/hyper/arch/qwen4/attention/qsa/cache.cu
                                     src/hyper/arch/qwen4/attention/qwen4_qsa.cpp)
  target_include_directories(qwen4_qsa_packed_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                          ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_qsa_packed_test PRIVATE ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_qsa_packed_test COMMAND qwen4_qsa_packed_test)
  set_tests_properties(qwen4_qsa_packed_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
  # A recorded launch reads the position on the card: every Qwen4 step that reads a position gives the same
  # bytes from `at` as from the host's own, so a replayed graph is never at a stale one.  Needs a card; skips (77).
  add_executable(qwen4_replay_at_test tests/core/qwen4_replay_at_test.cu src/hyper/arch/qwen4/attention/qsa/pool.cu
                                   src/hyper/arch/qwen4/attention/qsa/score.cu
                                   src/hyper/arch/qwen4/attention/qsa/select.cu
                                   src/hyper/arch/qwen4/attention/qsa/cache.cu
                 src/hyper/arch/qwen4/attention/qwen4_qsa.cpp
                                     src/hyper/arch/qwen4/attention/qwen4_attend_mask.cu src/hyper/arch/qwen4/attention/qwen4_attend_flash.cu)
  target_include_directories(qwen4_replay_at_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                         ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                         ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_replay_at_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_replay_at_test COMMAND qwen4_replay_at_test)
  set_tests_properties(qwen4_replay_at_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
  # The expert staging plan through real host and card copies: a kept round copies nothing, a call's copies stay
  # inside the chunk, and the bytes staged are the expert's own gate, up and down.  Needs a card; skips (77).
  add_executable(stage_dma_test tests/cuda/stage_dma_test.cu)
  target_include_directories(stage_dma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                    ${_hyper_gpu_include_directories})
  target_link_libraries(stage_dma_test PRIVATE ${_hyper_gpu_runtime_target})
  add_test(NAME stage_dma_test COMMAND stage_dma_test)
  set_tests_properties(stage_dma_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()
# Qwen4's fused GDN step (convolution, delta rule and sigmoid(z) gate in one launch) against the sequence the
# unit runs today: conv4_silu, gdn_step, axpy and mul_sigmoid, at 1, 4, 64 and 256 tokens, plus the time of each
# path at 1 and 64, and the chunked MMA prefill the unit takes at 64 rows or more.  Needs a card; skips (77).
if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  add_executable(qwen4_gdn_test tests/engines/qwen4/model/qwen4_gdn_test.cu src/hyper/arch/qwen4/gdn/qwen4_gdn.cu src/hyper/kernels.cu)
  target_include_directories(qwen4_gdn_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                    ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                    ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_gdn_test PRIVATE hyper_mmq hyper_kernels ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_gdn_test COMMAND qwen4_gdn_test)
  set_tests_properties(qwen4_gdn_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Qwen4's beta|alpha projection: one several-matrix launch (gdn_project_beta_alpha) must give the bytes two
# native_mmvq launches give, for the formats and row counts a GDN block uses, and refuse a row count past the
# slot list.  Needs a card; skips (77).
if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  add_executable(qwen4_gdn_pair_test tests/core/qwen4_gdn_pair_test.cu src/hyper/arch/qwen4/gdn/qwen4_gdn.cu
                                      src/hyper/kernels.cu)
  target_include_directories(qwen4_gdn_pair_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                          ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_gdn_pair_test PRIVATE hyper_kernels ${_hyper_gpu_blas_target}
                                                       ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_gdn_pair_test COMMAND qwen4_gdn_pair_test)
  set_tests_properties(qwen4_gdn_pair_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Qwen4's three KV formats, row bytes and refusal: the row and per-token cost computed from the model's
# attention shape and the allocation arithmetic in qwen4.cpp, plus the refusal of a fourth format by name.
# Host only: no card, no model.
if(HYPER_BUILD_TESTS)
  add_executable(qwen4_kv_formats_test tests/core/qwen4_kv_formats_test.cpp)
  add_test(NAME qwen4_kv_formats_test COMMAND qwen4_kv_formats_test)
endif()

# Qwen4's q4_0, q8_0 and fp16 KV lanes through the same attend() path attn() calls: each store's bytes
# dequantized on the host, the lane against its own reference, and the last token's top-1 over a 2048-token
# context.  Needs a card; skips (77) without one and is marked hardware so the fast lane leaves it out.
if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  add_executable(qwen4_kv_fmt_test tests/engines/qwen4/model/qwen4_kv_fmt_test.cu src/hyper/kernels.cu)
  target_include_directories(qwen4_kv_fmt_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                       ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                       ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_kv_fmt_test PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_kv_fmt_test COMMAND qwen4_kv_fmt_test)
  set_tests_properties(qwen4_kv_fmt_test PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()

# Qwen4 block 40's attention over n rows: the same Qwen4 shape and q4_0 cache, three rows in one launch against
# three one-row launches at the same positions, dense and through the sparse mask (dense and selected blocks).
# Needs a card; skips (77) without one and is marked hardware so the fast lane leaves it out.
if(HYPER_BUILD_TESTS AND HYPER_ENABLE_CUDA)
  add_executable(qwen4_block_batch_test_gpu tests/core/qwen4_block_batch_test.cu src/hyper/kernels.cu
                                                                src/hyper/arch/qwen4/attention/qwen4_attend_mask.cu)
  target_include_directories(qwen4_block_batch_test_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                               ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/qwen35 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/inkling2 ${CMAKE_CURRENT_SOURCE_DIR}/src/hyper/arch/flint
                                                               ${_hyper_gpu_include_directories})
  target_link_libraries(qwen4_block_batch_test_gpu PRIVATE ${_hyper_gpu_blas_target} ${_hyper_gpu_runtime_target})
  add_test(NAME qwen4_block_batch_test_gpu COMMAND qwen4_block_batch_test_gpu)
  set_tests_properties(qwen4_block_batch_test_gpu PROPERTIES SKIP_RETURN_CODE 77 LABELS hardware)
endif()





# ---- the commit's name ------------------------------------------------------
# The binary is named for the commit it was built from: hyper_74eacd05a.exe.  The name is a pointer -
# any log, benchmark or record that names the file names the exact source state that produced it, so a
# good result is always recoverable by checking out that commit (owner order 2026-12-10).  The plain
# hyper.exe the lab and the run chain look for is written as a copy, so both names are the same binary
# and nothing downstream changes.
set_target_properties(hyper PROPERTIES OUTPUT_NAME "hyper_${HYPER_BUILD_COMMIT}")
add_custom_command(TARGET hyper POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:hyper>"
          "$<TARGET_FILE_DIR:hyper>/hyper${CMAKE_EXECUTABLE_SUFFIX}"
  COMMENT "hyper_${HYPER_BUILD_COMMIT} written, and hyper${CMAKE_EXECUTABLE_SUFFIX} as its copy")
