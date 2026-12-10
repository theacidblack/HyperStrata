// src/hyper/arch/qwen4/platform/thread_affinity.hpp - pin the calling thread to one logical processor.
//
// The CPU expert pool places one worker a physical core, at that core's first logical processor
// (experts/cpu_experts.cpp).  Windows has SetThreadAffinityMask, Linux has pthread_setaffinity_np;
// both take a processor index inside the process affinity mask.  This is the one seam they meet at,
// so the pool never spells either API itself.  A core index the system refuses leaves the thread
// where the OS put it: the worker runs unpinned, which is slower but never a failed load.
#pragma once

#ifdef _WIN32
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
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace hyper {
namespace platform {

// Pins the calling thread to logical processor `core` within the process mask.  True when the
// system accepted the mask, false on a refused or out-of-range index and on a build with no affinity
// API (the documented no-op fallback: the thread simply stays where the OS scheduled it).
inline bool pin_current_thread(int core) noexcept {
    if (core < 0) return false;
#ifdef _WIN32
    if (core >= (int) (sizeof(DWORD_PTR) * 8)) return false;   // a mask bit past the word: no such processor
    return SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << core) != 0;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof set, &set) == 0;
#else
    (void) core;   // no affinity API here: a documented no-op, never a failure of the load
    return false;
#endif
}

}  // namespace platform
}  // namespace hyper
