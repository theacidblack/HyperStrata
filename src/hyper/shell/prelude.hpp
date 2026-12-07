// Shared global-scope prelude for the per-arch unity translation units.
//
// Every external header is included once, here, at global scope, so its declarations
// keep their real linker names. The arch copy is then included inside namespace hs_<arch>
// by unity_<arch>.cpp/.cu, and its own repeated `#include` lines become no-ops through
// the include guards. Only project-local headers (the 108 files in the copy) end up
// namespaced.
//
// Do not add a project-local header here: it would be shared and reintroduce a blast
// radius.
#pragma once

// C++ standard library, the union used by the engine copy.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cfloat>
#include <cinttypes>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// CUDA, cuBLAS and the vendored compute headers.
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "ggml.h"

// Platform headers. Namespacing windows.h is not legal in practice, so it is global.
#ifdef _WIN32
// windows.h defines min/max as macros, which breaks std::min/std::max in the shared
// headers the engine uses. The flat build never sees windows.h first; the prelude does.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <immintrin.h>
#include <intrin.h>
#include <windows.h>
// windows.h still defines the legacy Win16 `far`/`near` macros; they turn identifiers
// like `far` in the engine into syntax errors.
#undef far
#undef near
#include <psapi.h>
#include <winternl.h>
#else
#include <cpuid.h>
#include <emmintrin.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

// The engine kernel surface is shared in this first milestone: `kernels.cu`, `fwht.cu`,
// `mmq.cu` and `fattn.cu` are compiled once, globally, and the four arch copies call them
// through the using-directive below. Their headers must therefore be global too, or a copy
// would redeclare the same types inside hs_<arch> and disagree with the shared bodies.
// Forking these into each container is the next step; until then they are shared risk.
#include "strata/hyper/kernels.hpp"
#include "strata/hyper/fwht.hpp"
#include "../mmq.hpp"
#include "../fattn.hpp"
#include "../gdn_mma.hpp"

// llama.cpp's clip and mtmd surface is a C/C++ API compiled into the mtmd and llama
// libraries under its real, global names. The namespaced vision.cpp must call those,
// not namespaced copies, so the headers are included here at global scope. The engine
// includes them again inside its namespace; the include guards make that a no-op.
#if defined(STRATA_ENABLE_VISION)
#include "clip.h"
#include "clip-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd-image.h"
#include "mtmd-helper.h"
#endif

// Project headers (strata/..., engine headers) are NOT global. Each arch copy includes
// them inside its own namespace, and its own deps copy compiles their bodies, so the
// four engines share no compiled project code. The shell includes the one header it
// needs (the GGUF reader) at global scope itself.

// Shared project headers. Their bodies are compiled once into the shared libraries
// (strata_kernels, strata_poly_mmq, strata_spec, strata_core), so they stay global.
// `strata/hyper/*` is absent on purpose: those bodies live in each arch copy and are
// namespaced with it.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/batch_finish.hpp"
#include "strata/core/batch_rows.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/device.hpp"
#include "strata/core/expert_policy.hpp"
#include "strata/core/expert_prefetch.hpp"
#include "strata/core/family_split.hpp"
#include "strata/core/gpu_lane.hpp"
#include "strata/core/gpu_tier.hpp"
#include "strata/core/hold_quota.hpp"
#include "strata/core/logit_guard.hpp"
#include "strata/core/tail_policy.hpp"
#include "strata/core/window_budget.hpp"
// dp4a.hpp holds device functions (`__dp4a`, `__nanosleep`). A host TU cannot parse it:
// `__nanosleep` has no host declaration. Only the .cu wrappers (nvcc) include it.
#if defined(__CUDACC__)
#include "strata/kernels/dp4a.hpp"
#endif
#include "strata/kernels/gdn_mma.hpp"
#include "strata/kernels/gdn_mma_policy.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/platform/cpu_relax.hpp"
#include "strata/platform/memory.hpp"
#include "strata/platform/utf8_path.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
