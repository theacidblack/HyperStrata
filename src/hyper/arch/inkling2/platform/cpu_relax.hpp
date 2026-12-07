#pragma once

// A pause for a spin loop, on every CPU this engine builds for.
//
// x86 has PAUSE.  ARM has YIELD.  MSVC needs the header, GCC and Clang have a
// builtin.  Nothing here is a timing device: a caller must not count pauses.
// The old code included <immintrin.h> directly, which does not exist on ARM and
// stopped the Jetson, Thor and GB10 builds at the first source file.

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__i386__) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace hyper::platform {

inline void cpu_relax() noexcept {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__i386__) || defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    // No pause instruction: the loop still runs, it just spins harder.
#endif
}

}  // namespace hyper::platform
