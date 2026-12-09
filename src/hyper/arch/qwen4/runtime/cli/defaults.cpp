// src/hyper/arch/qwen4/runtime/cli/defaults.cpp - the build anchor for the launcher defaults header.
//
// The launcher defaults live inline in defaults.hpp.  The generated wrapper for args.cpp compiles that
// header inside the engine's own namespace, so an out-of-line table in a separate translation unit would
// land in another namespace and the engine could not see it.  The header is therefore the one home for
// the rows, and this unit is listed with it in the hyper target as a header-only anchor.  No code lives
// here on purpose; the table is compiled into the binary through args.cpp's include of defaults.hpp.
