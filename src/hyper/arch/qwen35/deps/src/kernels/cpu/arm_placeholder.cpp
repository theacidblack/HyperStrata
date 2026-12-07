// Not compiled.  The CPU expert library is x86 only: every other file in it
// includes <immintrin.h> and implements AVX / AVX-512 kernels, and no NEON
// path exists.  CMakeLists.txt therefore refuses an aarch64 host at configure
// time ("aarch64 needs NEON CPU kernels; none exist yet") instead of linking
// this empty unit into an engine with no CPU expert path.  The file is kept so
// that the refusal names the reason; it is in no target.

namespace strata::kernels::cpu {

[[maybe_unused]] const bool cpu_expert_kernels_absent = true;

}  // namespace strata::kernels::cpu
