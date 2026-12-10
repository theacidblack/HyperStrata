// experts/arms.hpp - REMOVED 2026-12-10 (remediation).
//
// This header centralized the compiled defaults of the KV host tier, the expert brain, the tail rule
// and the fused MoE pair behind one-word env parsers.  Flipping its constants turned the host KV tier
// and the brain on by default; measured on the owner's rig that decayed prefill 511 -> 113 t/s and
// decode 22.0 -> 4.6 t/s as the prompt grew at 262144 context, and decode 38.8 -> 26.2 t/s for the
// brain.  The defaults now live as plain literals in runtime/engine.hpp (kv_host_mib = 0,
// tail_skip = 0, tail_skip_auto = false), the brain check is the direct HYPER_BRAIN read in
// runtime/engine/load.cpp (on by default, =0 disarms it), and the fused pair reads HYPER_QWEN4_MOE_FUSED in moe.cpp/rows.cpp -
// the pre-2026-12-10 shapes.  Nothing includes this file any more; it stays as the record of why.
#pragma once
