// Shared global-scope prelude for the per-arch translation units.
//
// Every header here is external or shell-owned. The engine's own headers are included
// inside `namespace hyper_<arch>` by the wrappers, so their declarations and bodies belong
// to that engine. This prelude exists to fix the linkage of the few global surfaces an
// engine still calls: the shell's conversation store, llama.cpp's GDN adapter, the CUDA
// and ggml APIs, and the platform headers.
//
// Do not add an engine header here: it would be shared and reintroduce a blast radius.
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
#include <dxgi1_4.h>
// windows.h still defines the legacy Win16 `far`/`near` macros; they turn identifiers
// like `far` in the engine into syntax errors.
#undef far
#undef near
// rpcndr.h's Win16 `small` macro would rewrite a local of that name into `char`.
#undef small
#include <psapi.h>
#include <winternl.h>
// rpcndr.h (pulled in by the SDK headers above, not by windows.h under WIN32_LEAN_AND_MEAN)
// defines `hyper` as `__int64`; our namespace is hyper.  Undefine it only after the last SDK
// header that may include rpcndr.h.
#if defined(hyper)
#undef hyper
#endif
// Every SDK header above still uses the SAL annotation macros `IN`/`OUT` as empty
// markers, so they must be undefined only after the last one is included: doing it
// earlier makes nvcc's cudafe++ abort on winternl.h.  An engine kernel declares
// `template<bool OUT>` and tests `if (!OUT)`, which the macro turns into `if (!)` -
// "expected an expression" with no mention of OUT.  The flat build never sees
// windows.h first, so only the wrappers broke.
#undef OUT
#undef IN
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

// The engine kernel surface is per engine: each copy is compiled inside hyper_<arch>
// from its own directory. Nothing below may include a project header that an engine
// also compiles, or that engine's copy would bind to this declaration instead.
//
// Two project surfaces stay global on purpose:
//  - the conversation store, which belongs to the shell, not to an engine;
//  - llama.cpp's GDN adapter, third-party code linked once.
#include "hyper/artifact/gguf_reader.hpp"
#include "hyper/core/conversation_file.hpp"
#include "hyper/core/conversation_memory.hpp"
#include "hyper/kernels/gdn_mma.hpp"

// llama.cpp's clip and mtmd surface is a C/C++ API compiled into the mtmd and llama
// libraries under its real, global names. The namespaced vision.cpp must call those,
// not namespaced copies, so the headers are included here at global scope. The engine
// includes them again inside its namespace; the include guards make that a no-op.
#if defined(HYPER_ENABLE_VISION)
#include "clip.h"
#include "clip-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd-image.h"
#include "mtmd-helper.h"
#endif

