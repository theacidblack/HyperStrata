// src/hyper/arch/qwen35/platform/device.cu - P2.S1: the CUDA side of the runtime core.
#include "core/device.hpp"

#include "hyper_build_arch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hyper::core {

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw CudaError(std::string(what) + ": " + cudaGetErrorString(e), (int) e);
    }
}

// A NaN pattern, not zero.  Zeros read from uninitialised memory are indistinguishable from real zeros in a
// dequantized weight or a masked attention score, which is exactly the kind of wrong-but-plausible value the
// Phase 1 harnesses kept catching.
#if !defined(HYPER_GPU_METAL)
__global__ void poison_kernel(float* p, uint64_t n_floats) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_floats) p[i] = __int_as_float(0x7fc00000);
}
#endif

}  // namespace

const char* compiled_gpu_archs() {
#if HYPER_CUDA_BUILD
    // a virtual-only build carries PTX but no SASS; name that list rather than nothing
    return HYPER_CUDA_SASS_TEXT[0] != '\0' ? HYPER_CUDA_SASS_TEXT : HYPER_CUDA_PTX_TEXT;
#else
    return "";
#endif
}

std::string cuda_arch_problem(int ordinal) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || ordinal < 0 || ordinal >= count) {
        cudaGetLastError();
        return "";
    }
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return "";
    }
    static const std::vector<int> sass = HYPER_CUDA_SASS_ARCHS;
    static const std::vector<int> ptx = HYPER_CUDA_PTX_ARCHS;
    if (sass.empty() && ptx.empty()) return "";   // native/all/all-major: the build did not record a list
    const int card = p.major * 10 + p.minor;
    // A binary that carries machine code for a lower major only would have every kernel JIT-compiled from PTX on
    // this card.  The kernels' feature gates read the compiled arch while the launch parameters are chosen from
    // the card's, so the fast paths would fall back or trap.  Refuse, unless the user asks for the JIT by name.
    if (!sass.empty()) {
        int best_major = -1;
        for (const int a : sass) best_major = std::max(best_major, a / 10);
        if (card / 10 > best_major) {
            const char* allow = std::getenv("HYPER_ALLOW_PTX_JIT");
            if (allow == nullptr || *allow == '\0' || *allow == '0') {
                return "this engine carries machine code only for sm_" + std::to_string(best_major) +
                       "x; the card is sm_" + std::to_string(card) +
                       ", so every kernel would be compiled from PTX at load time and the fast paths would not "
                       "match the code. Rebuild with arch " + std::to_string(card) +
                       " (HYPER_ALLOW_PTX_JIT=1 overrides this refusal)";
            }
        }
    }
    if (cuda_arch_runs(card, sass, ptx)) return "";
    // name what the binary carries; a virtual-only build has PTX and no SASS
    const std::vector<int>& built = sass.empty() ? ptx : sass;
    std::string built_text;
    for (const int a : built) {
        if (!built_text.empty()) built_text += ", ";
        built_text += "sm_" + std::to_string(a);
    }
    return "this engine was built for " + built_text + "; the card is sm_" + std::to_string(card) +
           ", which this build has no code for; rebuild with arch " + std::to_string(card);
}

int device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count < 0 ? 0 : count;
}

// HYPER_PRIMARY_DEVICE: see the declaration in device.hpp.  0 = upstream's behavior (the runtime's first
// visible device).  Set once, before any context exists, by generate.cpp's HYPER_PRIMARY_DEVICE handling.
static int g_primary_device = 0;

void set_primary_device(int ordinal) { g_primary_device = ordinal; }
int primary_device() { return g_primary_device; }

bool device_summary(int ordinal, std::string& name, std::string& detail) {
    cudaDeviceProp p{};
    if (ordinal < 0 || ordinal >= device_count() || cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "compute capability %d.%d, %.1f GiB", p.major, p.minor,
                  (double) p.totalGlobalMem / (1024.0 * 1024 * 1024));
    name = p.name;
    detail = buf;
    return true;
}

int device_cc(int ordinal) {
    cudaDeviceProp p{};
    if (ordinal < 0 || ordinal >= device_count() || cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return p.major * 10 + p.minor;
}

}  // namespace hyper::core


namespace hyper::core {

std::string gpu_arch_problem(int ordinal) {
    return cuda_arch_problem(ordinal);
}

std::string device_code_error() {
#if defined(HYPER_GPU_METAL)
    return "";   // unified memory: poison_kernel is not compiled, so there is no CUDA kernel probe to make
#else
    // every .cu of the engine is compiled for the same CMAKE_CUDA_ARCHITECTURES, so this kernel stands for all
    cudaFuncAttributes a{};
    const cudaError_t e = cudaFuncGetAttributes(&a, poison_kernel);
    if (e == cudaSuccess) return {};
    cudaGetLastError();
    return cudaGetErrorString(e);
#endif
}

DeviceInfo device_info(int ordinal) {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count == 0) {
        throw CudaError("no CUDA device is present; Hyper needs an NVIDIA GPU (RTX 20 series or newer, "
                        "compute capability 7.5)",
                        -1);
    }
    if (ordinal < 0 || ordinal >= count) {
        throw CudaError("device ordinal " + std::to_string(ordinal) + " is out of range (have " +
                            std::to_string(count) + ")",
                        -1);
    }
    DeviceInfo d;
    d.ordinal = ordinal;
    check(cudaSetDevice(ordinal), "cudaSetDevice");

    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, ordinal), "cudaGetDeviceProperties");
    d.name = p.name;
    d.cc_major = p.major;
    d.cc_minor = p.minor;
    d.multi_processor_count = p.multiProcessorCount;

    size_t free_b = 0, total_b = 0;
    check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    d.free_bytes = free_b;
    d.total_bytes = total_b;

    check(cudaDriverGetVersion(&d.driver_version), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&d.runtime_version), "cudaRuntimeGetVersion");

    // The engine supports compute capability 7.5 and newer (Turing: the QSA scorer's tf32 mma has a portable
    // fp32-FMA fallback below sm_80, the tensor-core prompt kernels refuse and fall back).  Compiling for a
    // supported arch is enforced by CMake; RUNNING on an older card is caught here, because a binary can be carried
    // to a machine with an older card and would otherwise silently take whatever path the driver chose.
    // #236: the experimental build (-DHYPER_EXPERIMENTAL_SM60=ON: Pascal sm_60, Volta sm_70) runs on the cards it
    // was built for - refusing them below 7.5 there made the flag useless; the release engine keeps 7.5
#if defined(HYPER_EXPERIMENTAL_SM60)
    constexpr int kMinCc = 60;
    const char* const kNeed = "6.0 or newer (this is the experimental Pascal / Volta build)";
#else
    constexpr int kMinCc = 75;
    const char* const kNeed = "7.5 or newer (RTX 20 / 30 / 40 / 50 series)";
#endif
    if (d.cc_major * 10 + d.cc_minor < kMinCc) {
        throw CudaError("device " + d.name + " reports compute capability " + std::to_string(d.cc_major) +
                            "." + std::to_string(d.cc_minor) + "; Hyper needs compute capability " + kNeed,
                        -1);
    }
    return d;
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (bytes == 0) throw CudaError("DeviceArena of 0 bytes", -1);
    check(cudaSetDevice(ordinal), "cudaSetDevice");
    // One allocation for the whole region.  cudaMalloc of a large block is the thing that can fail late, so it
    // happens once, here, before anything depends on it.
    check(cudaMalloc(&base_, (size_t) bytes), "cudaMalloc");
#if defined(HYPER_GPU_METAL)   // unified memory: the CPU writes the pattern through the allocation's CPU view
    if (poison_) {
        uint32_t* h = (uint32_t*) hyper::gpu::host_view(base_);
        for (uint64_t i = 0; i < bytes / sizeof(float); ++i) h[i] = 0x7fc00000u;
    }
#else
    if (poison_) {
        const int threads = 256;
        const uint64_t n = bytes / sizeof(float);
        const uint64_t blocks = (n + threads - 1) / threads;
        // gridDim.x is 32-bit, so a large region needs a loop.  12 GB of floats is 3e9 elements = 1.2e7
        // blocks, which fits, but the loop keeps it correct for any size rather than for today's sizes.
        const uint64_t max_blocks = 0x7FFFFFFFull;
        for (uint64_t b = 0; b < blocks; b += max_blocks) {
            const uint64_t chunk = (blocks - b < max_blocks) ? (blocks - b) : max_blocks;
            poison_kernel<<<(unsigned) chunk, threads>>>((float*) base_ + b * threads, n - b * threads);
            check(cudaGetLastError(), "poison_kernel");
        }
        check(cudaDeviceSynchronize(), "poison sync");
    }
#endif
}

DeviceArena::~DeviceArena() {
    if (base_) cudaFree(base_);          // best effort: a destructor must not throw
}

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (bytes == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) {
        throw CudaError("DeviceArena::alloc alignment must be a power of two", -1);
    }
    const uint64_t start = (used_ + align - 1) & ~(align - 1);
    if (start + bytes > capacity_) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "DeviceArena out of memory: asked for %llu B at offset %llu (align %llu) in a %llu B "
                      "region - the plan from P1.S9 did not close",
                      (unsigned long long) bytes, (unsigned long long) start, (unsigned long long) align,
                      (unsigned long long) capacity_);
        throw CudaError(msg, -1);
    }
    used_ = start + bytes;
    return (char*) base_ + start;
}

}  // namespace hyper::core
