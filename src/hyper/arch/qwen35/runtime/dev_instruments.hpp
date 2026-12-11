// src/hyper/arch/qwen35/runtime/dev_instruments.hpp - the compile-time gate for the dev instruments (QW-15).
//
// The developer metrics surface (dev_env/dev_log/dev_steps in main.cpp), the HYPER_STAGE_INFO staging
// counters and the HYPER_HOLD_TRACE report are instruments: they cost a clock read, a counter increment or
// a branch on paths that run every token.  They are compiled OUT unless HYPER_DEV_INSTRUMENTS is defined
// to 1 for the build (the lab's dev build).  The engine-clock lines (TEL reqend, the per-request line)
// are not instruments and are never gated.  save_profile()/write_live_heat() are features (the profile
// orders the expert cache; both are --profile-gated), not instruments, and stay.
#pragma once

#ifndef HYPER_DEV_INSTRUMENTS
#define HYPER_DEV_INSTRUMENTS 0
#endif
