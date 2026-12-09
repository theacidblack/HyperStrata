// src/hyper/arch/qwen4/runtime/dev_env.cpp - the gather and the formatter for the startup storybook.
//
// The formatter is pure: it walks DevEnv in a fixed order.  The gather is the only part that reads
// the machine, and every call is guarded, so an older driver or a missing card prints "unknown"
// rather than a garbage number.  CUDA is compiled in only for the engine target; the unit test
// builds this file without it and sees the same "unknown" shape.
#include "dev_env.hpp"
#include "dev_log.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(HYPER_DEV_ENV_CUDA)
#include <cublas_v2.h>
#include <cuda_runtime.h>
// The card's name and lane come from the platform resolver; this file owns no cudaDeviceProp read.
#include "platform/device.hpp"
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#include <winternl.h>
#if defined(hyper)
#undef hyper   // rpcndr.h defines hyper as __int64; our namespace is hyper
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#include <sys/utsname.h>
#include <unistd.h>
extern char** environ;
#endif

namespace hyper {
namespace {

#define HYPER_ENV_STRINGIFY2(x) #x
#define HYPER_ENV_STRINGIFY(x) HYPER_ENV_STRINGIFY2(x)

/// Printable ASCII only, and no space: a value may never split a line.
std::string fold(const std::string& v) {
    if (v.empty()) return "unknown";
    std::string out = v;
    for (char& c : out) {
        const unsigned char u = (unsigned char) c;
        if (u < 0x21 || u > 0x7e) c = '_';
    }
    return out;
}

std::string number(long long v) {
    return v < 0 ? std::string("unknown") : std::to_string(v);
}

std::string fixed2(double v) {
    if (v < 0.0) return "unknown";
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
}

std::string fixed1(double v) {
    if (v < 0.0) return "unknown";
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", v);
    return b;
}

void add(std::vector<std::string>& out, const char* key, const std::string& value) {
    out.push_back(std::string("DEV_ENV ") + key + "=" + fold(value));
}

void add_num(std::vector<std::string>& out, const char* key, long long value) {
    add(out, key, number(value));
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return std::string();
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

#if defined(_WIN32)
std::string cpu_brand() {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    char brand[49] = {};
    __cpuid(regs, (int) 0x80000000);
    const unsigned max = (unsigned) regs[0];
    if (max < 0x80000004u) return std::string();
    for (int i = 0; i < 3; ++i) {
        __cpuid(regs, (int) (0x80000002u + (unsigned) i));
        std::memcpy(brand + i * 16, regs, 16);
    }
    return trim(brand);
#else
    unsigned regs[4] = {0, 0, 0, 0};
    char brand[49] = {};
    if (__get_cpuid_max(0x80000000u, nullptr) < 0x80000004u) return std::string();
    for (int i = 0; i < 3; ++i) {
        __get_cpuid(0x80000002u + (unsigned) i, &regs[0], &regs[1], &regs[2], &regs[3]);
        std::memcpy(brand + i * 16, regs, 16);
    }
    return trim(brand);
#endif
}
#endif

#if !defined(_WIN32)
std::string first_field(const char* path, const char* key) {
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) return std::string();
    char line[512];
    std::string found;
    const size_t n = std::strlen(key);
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::strncmp(line, key, n) != 0) continue;
        const char* colon = std::strchr(line, ':');
        if (colon == nullptr) continue;
        found = trim(colon + 1);
        break;
    }
    std::fclose(f);
    return found;
}

std::string os_release_value(const char* key) {
    std::FILE* f = std::fopen("/etc/os-release", "r");
    if (f == nullptr) return std::string();
    char line[256];
    std::string found;
    const size_t n = std::strlen(key);
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::strncmp(line, key, n) != 0) continue;
        const char* eq = std::strchr(line, '=');
        if (eq == nullptr) continue;
        found = trim(eq + 1);
        if (found.size() >= 2 && found.front() == '"' && found.back() == '"')
            found = found.substr(1, found.size() - 2);
        break;
    }
    std::fclose(f);
    return found;
}

long long meminfo_mib(const char* key) {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return -1;
    char line[256];
    long long kib = -1;
    const size_t n = std::strlen(key);
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::strncmp(line, key, n) != 0) continue;
        long long v = 0;
        if (std::sscanf(line + n, " %lld", &v) == 1) kib = v;
        break;
    }
    std::fclose(f);
    return kib < 0 ? -1 : kib / 1024;
}
#endif

#if defined(HYPER_DEV_ENV_CUDA)
std::string cuda_version(int v) {
    if (v <= 0) return "unknown";
    char b[32];
    std::snprintf(b, sizeof b, "%d.%d", v / 1000, (v % 1000) / 10);
    return b;
}
#endif

void gather_os_cpu(DevEnv& out) {
#if defined(_WIN32)
    out.os = "Windows";
    {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        using Fn = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4191)   // GetProcAddress's FARPROC to the declared shape
#endif
        Fn fn = ntdll ? reinterpret_cast<Fn>(GetProcAddress(ntdll, "RtlGetVersion")) : nullptr;
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
        RTL_OSVERSIONINFOW vi{};
        vi.dwOSVersionInfoSize = sizeof vi;
        if (fn != nullptr && fn(&vi) == 0) {
            char b[64];
            std::snprintf(b, sizeof b, "%lu.%lu.%lu", vi.dwMajorVersion, vi.dwMinorVersion, vi.dwBuildNumber);
            out.os_version = b;
            std::snprintf(b, sizeof b, "%lu", vi.dwBuildNumber);
            out.os_build = b;
        }
    }
    SYSTEM_INFO si{};
    GetNativeSystemInfo(&si);
    switch (si.wProcessorArchitecture) {
        case PROCESSOR_ARCHITECTURE_AMD64: out.arch = "x86_64"; break;
#if defined(PROCESSOR_ARCHITECTURE_ARM64)
        case PROCESSOR_ARCHITECTURE_ARM64: out.arch = "aarch64"; break;
#endif
        case PROCESSOR_ARCHITECTURE_INTEL: out.arch = "x86"; break;
        default: out.arch = "unknown"; break;
    }
    out.cpu = cpu_brand();
    out.threads = (long long) GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);

    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (bytes > 0) {
        std::vector<char> buf((size_t) bytes);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(),
                                             &bytes)) {
            long long cores = 0;
            for (DWORD at = 0; at < bytes;) {
                auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + at);
                if (e->Relationship == RelationProcessorCore) ++cores;
                if (e->Size == 0) break;
                at += e->Size;
            }
            out.cores = cores;
        }
    }

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        out.ram_total_mib = (long long) (ms.ullTotalPhys >> 20);
        out.ram_avail_mib = (long long) (ms.ullAvailPhys >> 20);
        out.pagefile_mib = (long long) (ms.ullTotalPageFile >> 20);
    }
#else
    struct utsname u {};
    if (uname(&u) == 0) {
        out.os = "Linux";
        out.os_version = os_release_value("VERSION_ID");
        if (out.os_version.empty()) out.os_version = os_release_value("PRETTY_NAME");
        out.os_build = u.release;
        out.arch = u.machine;
    }
    out.cpu = first_field("/proc/cpuinfo", "model name");
    out.cores = -1;
    {
        const std::string c = first_field("/proc/cpuinfo", "cpu cores");
        if (!c.empty()) out.cores = std::atoll(c.c_str());
    }
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    if (online > 0) out.threads = online;
    out.ram_total_mib = meminfo_mib("MemTotal:");
    out.ram_avail_mib = meminfo_mib("MemAvailable:");
    out.pagefile_mib = meminfo_mib("SwapTotal:");
#endif
}

void gather_gpu(DevEnv& out) {
    out.gpu = "unknown";
    out.cc = "unknown";
    out.driver = "unknown";
    out.cuda_runtime = "unknown";
    out.cublas = "unknown";
    out.gpu_count = 0;
#if defined(HYPER_DEV_ENV_CUDA)
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess) {
        out.gpu_count = count;
        if (count > 0) {
            // Name and lane come from the platform resolver; the report does not read the card itself.
            std::string name, detail;
            if (hyper::core::device_summary(0, name, detail)) out.gpu = name;
            const int cc = hyper::core::device_cc(0);
            if (cc > 0) {
                char b[32];
                std::snprintf(b, sizeof b, "%d.%d", cc / 10, cc % 10);
                out.cc = b;
            }
            size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                out.vram_free_mib = (long long) (free_bytes >> 20);
                out.vram_total_mib = (long long) (total_bytes >> 20);
            }
        }
    }
    int driver = 0, runtime = 0;
    if (cudaDriverGetVersion(&driver) == cudaSuccess) out.driver = cuda_version(driver);
    if (cudaRuntimeGetVersion(&runtime) == cudaSuccess) out.cuda_runtime = cuda_version(runtime);
    if (driver > 0 && runtime > 0 && driver < runtime) {
        out.notes.push_back("the driver supports CUDA " + cuda_version(driver) + ", the engine was built against " +
                            cuda_version(runtime));
    }
    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS) {
        int v = 0;
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)   // cublasGetVersion is the call the task asks for; CUDA marks it deprecated
#endif
        if (cublasGetVersion(handle, &v) == CUBLAS_STATUS_SUCCESS) out.cublas = std::to_string(v);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
        cublasDestroy(handle);
    }
#endif
}

void gather_build(DevEnv& out) {
    out.build_date = __DATE__;
    out.build_time = __TIME__;
#if defined(_MSC_VER)
    out.compiler = "msvc_" HYPER_ENV_STRINGIFY(_MSC_VER);
#elif defined(__clang__)
    out.compiler = std::string("clang_") + __clang_version__;
#elif defined(__GNUC__)
    out.compiler = "gcc_" __VERSION__;
#else
    out.compiler = "unknown";
#endif
}

}  // namespace

bool dev_env_enabled() {
    return dev_log_enabled();
}

std::vector<std::pair<std::string, std::string>> dev_env_hyper_vars() {
    std::vector<std::pair<std::string, std::string>> out;
#if defined(_WIN32)
    LPCH block = GetEnvironmentStringsA();
    if (block == nullptr) return out;
    for (LPCH p = block; *p != '\0'; p += std::strlen(p) + 1) {
        const char* eq = std::strchr(p, '=');
        if (eq == nullptr || eq == p) continue;
        const std::string name(p, (size_t) (eq - p));
        if (name.compare(0, 7, "HYPER_") != 0) continue;
        out.emplace_back(name, std::string(eq + 1));
    }
    FreeEnvironmentStringsA(block);
#else
    for (char** e = environ; e != nullptr && *e != nullptr; ++e) {
        const char* eq = std::strchr(*e, '=');
        if (eq == nullptr || eq == *e) continue;
        const std::string name(*e, (size_t) (eq - *e));
        if (name.compare(0, 7, "HYPER_") != 0) continue;
        out.emplace_back(name, std::string(eq + 1));
    }
#endif
    std::sort(out.begin(), out.end(),
              [](const std::pair<std::string, std::string>& a, const std::pair<std::string, std::string>& b) {
                  return a.first < b.first;
              });
    return out;
}

DevEnv dev_env_gather(const DevEnvInputs& in) {
    DevEnv out;
    gather_os_cpu(out);
    gather_gpu(out);
    gather_build(out);

    out.sm = in.sm;
    out.model_file = in.model_file;
    out.model_bytes = in.model_bytes;
    out.model_arch = in.model_arch;
    out.model_quant = in.model_quant;
    out.n_layer = in.n_layer;
    out.n_expert = in.n_expert;
    out.n_ctx_train = in.n_ctx_train;
    out.shards = in.shards;

    out.ctx = in.ctx;
    out.kv = in.kv;
    out.kv_rot = in.kv_rot;
    out.idx_kv = in.idx_kv;
    out.mtp_depth = in.mtp_depth;
    out.window = in.window;
    out.batch = in.batch;
    out.tail_skip = in.tail_skip;
    out.engine_threads = in.engine_threads;
    out.expert_policy = in.expert_policy;
    out.expert_stage_mib = in.expert_stage_mib;
    out.expert_adapt_every = in.expert_adapt_every;
    out.expert_hit_target = in.expert_hit_target;
    out.expert_swaps = in.expert_swaps;
    out.conversation_cache_mib = in.conversation_cache_mib;
    out.vram_reserve_mib = in.vram_reserve_mib;

    out.expert_cache_experts = in.expert_cache_experts;
    out.expert_cache_gib = in.expert_cache_gib;
    if (in.vram_free_mib >= 0) out.vram_free_mib = in.vram_free_mib;
    out.env = dev_env_hyper_vars();

    if (out.gpu_count == 0) out.notes.push_back("no CUDA device was enumerated");
    if (out.sm.empty()) out.notes.push_back("the build recorded no sm architecture");
    if (out.model_quant.empty()) out.notes.push_back("the GGUF metadata names no model quant");
    out.notes.push_back("the build carries no commit define");
    out.notes.push_back("ple_bytes is not exposed by this model");
    if (std::getenv("HYPER_ALLOW_PTX_JIT") != nullptr)
        out.notes.push_back("HYPER_ALLOW_PTX_JIT is set: a card newer than the compiled SASS is allowed");
    return out;
}

std::vector<std::string> dev_env_lines(const DevEnv& env) {
    std::vector<std::string> out;
    add(out, "os", env.os);
    add(out, "os_version", env.os_version);
    add(out, "os_build", env.os_build);
    add(out, "arch", env.arch);
    add(out, "cpu", env.cpu);
    add_num(out, "cores", env.cores);
    add_num(out, "threads", env.threads);
    add_num(out, "ram_total_mib", env.ram_total_mib);
    add_num(out, "ram_avail_mib", env.ram_avail_mib);
    add_num(out, "pagefile_mib", env.pagefile_mib);
    add(out, "gpu", env.gpu);
    add_num(out, "gpu_count", env.gpu_count);
    add(out, "cc", env.cc);
    add_num(out, "vram_total_mib", env.vram_total_mib);
    add_num(out, "vram_free_mib", env.vram_free_mib);
    add(out, "driver", env.driver);
    add(out, "cuda_runtime", env.cuda_runtime);
    add(out, "cublas", env.cublas);
    add(out, "build_date", env.build_date);
    add(out, "build_time", env.build_time);
    add(out, "compiler", env.compiler);
    add(out, "sm", env.sm);
    add(out, "model_file", env.model_file);
    add_num(out, "model_bytes", env.model_bytes);
    add(out, "model_arch", env.model_arch);
    add(out, "model_quant", env.model_quant);
    add_num(out, "n_layer", env.n_layer);
    add_num(out, "n_expert", env.n_expert);
    add_num(out, "n_ctx_train", env.n_ctx_train);
    add_num(out, "shards", env.shards);
    add_num(out, "ctx", env.ctx);
    add(out, "kv", env.kv);
    add_num(out, "kv_rot", env.kv_rot);
    add(out, "idx_kv", env.idx_kv);
    add_num(out, "mtp_depth", env.mtp_depth);
    add_num(out, "window", env.window);
    add_num(out, "batch", env.batch);
    add_num(out, "tail_skip", env.tail_skip);
    add_num(out, "engine_threads", env.engine_threads);
    add(out, "expert_policy", env.expert_policy);
    add_num(out, "expert_stage_mib", env.expert_stage_mib);
    add_num(out, "expert_adapt_every", env.expert_adapt_every);
    add(out, "expert_hit_target", fixed1(env.expert_hit_target));
    add_num(out, "expert_swaps", env.expert_swaps);
    add_num(out, "conversation_cache_mib", env.conversation_cache_mib);
    add_num(out, "vram_reserve_mib", env.vram_reserve_mib);
    for (const auto& [name, value] : env.env) add(out, ("env_" + name).c_str(), value);
    add_num(out, "expert_cache_experts", env.expert_cache_experts);
    add(out, "expert_cache_gib", fixed2(env.expert_cache_gib));
    for (const std::string& note : env.notes) out.push_back("DEV_NOTE " + fold(note));
    return out;
}

std::string dev_env_header(const DevEnv& env) {
    const std::vector<std::string> lines = dev_env_lines(env);
    std::string out;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i != 0) out += '\n';
        out += lines[i];
    }
    return out;
}

}  // namespace hyper
