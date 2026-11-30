// The CPU expert library is x86 only: every other file in it includes
// <immintrin.h> and implements AVX / AVX-512 kernels.  On an ARM host this one
// empty unit keeps the target name valid for the rest of the build.  No test
// links it there, because the kernels it would test do not exist on ARM.

namespace strata::kernels::cpu {

[[maybe_unused]] const bool cpu_expert_kernels_absent = true;

}  // namespace strata::kernels::cpu
