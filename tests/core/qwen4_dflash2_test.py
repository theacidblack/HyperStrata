"""tests/core/qwen4_dflash2_test.py - the DFlash2 arm and session seam (TODO.md R2, slice 1).

DFlash2 drafting is opt-in on the GGUF path (the upstream note section 4b): a separate
RadixArk pack (81 tensors, 405.4 MB q4_0 / 222.7 MB
q4_0+selector), upstream GGUF default --spec 6 --draft-conf 0.35, sm_75+, tapped at block-input
(post-HC-mix, pre-attention).  Ours drafts today through block 40: the trunk's pre-final-mixer
residual is kept in mtp_h_ (model/block.cpp output_rows), block 40 runs per guess
(model/mtp.cpp draft_step, reached from Engine::draft), and session.hpp's guess loop prices each
guess through guesses.wants/takes before the verify window.

Slice 1 is map + arm skeleton, no behaviour change: the arm HYPER_QWEN4_DFLASH2 (exact "1" only,
off by default) and a dispatch seam in session.hpp's draft-choice site that falls through to
today's block-40 path because no loader, tap capture, forward or draft-conf gate exists yet.
No fake drafter is pinned here - the seam must stay a fall-through until those pieces land.

Source-shape only (no card, no model).  Fails when the arm reader, the exact-1 rule, the seam,
the blocker text naming the missing pieces, the intact MTP fallback, the --defaults row or the
--help line goes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_dflash2")
    mtp = (SRC / "drafter/qwen4_mtp.hpp").read_text(encoding="utf-8")
    session = (SRC / "runtime/cli/session.hpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")
    layout = (SRC / "model/qwen4_layout.hpp").read_text(encoding="utf-8")
    loader = (SRC / "model/loader.cpp").read_text(encoding="utf-8")
    load_cpp = (SRC / "runtime/engine/load.cpp").read_text(encoding="utf-8")
    args_cpp = (SRC / "runtime/cli/args.cpp").read_text(encoding="utf-8")
    engine_hpp = (SRC / "runtime/engine.hpp").read_text(encoding="utf-8")
    qwen4_hpp = (SRC / "qwen4.hpp").read_text(encoding="utf-8")
    block_cpp = (SRC / "model/block.cpp").read_text(encoding="utf-8")
    qwen4_cpp = (SRC / "model/qwen4.cpp").read_text(encoding="utf-8")

    # --- 1. the arm: HYPER_QWEN4_DFLASH2, exact "1" only, unset is off.
    s.has(mtp, 'std::getenv("HYPER_QWEN4_DFLASH2")', "the arm is read from HYPER_QWEN4_DFLASH2")
    s.has(mtp, "inline bool dflash2_armed(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\\0'; }",
          "only the exact word 1 arms it; unset, empty and every other word keep block 40")
    s.has(mtp, "inline bool dflash2_enabled() {", "the one-read arm reader exists")
    s.has(defaults, "inline constexpr bool kEnvDflash2Default = false;", "the compiled default is off")
    s.has(mtp, "inline constexpr int kDflash2Spec = 6;", "the upstream GGUF --spec 6 default is named for the later forward")
    s.has(mtp, "inline constexpr float kDflash2Conf = 0.35f;", "the upstream --draft-conf 0.35 default is named, product unit")
    s.has(mtp, "block-input (post-HC-mix, pre-attention)", "the header names the upstream tap, not mtp_h_")
    s.lacks(mtp, "dflash2_forward", "no fake DFlash2 forward was added beside the arm reader")
    s.lacks(mtp, "dflash2_draft", "no fake DFlash2 draft entry point was added beside the arm reader")

    # --- 2. the seam: asked at the draft-choice site, blocker text names the missing pieces by file:line.
    s.has(session, '#include "drafter/qwen4_mtp.hpp"', "session.hpp sees the arm reader it dispatches on")
    s.has(session, "const bool dflash2_ask = hyper::qwen4::dflash2_enabled();", "the seam reads the one arm reader")
    s.has(session, "if (dflash2_ask) {", "the seam is a dispatch on the arm")
    s.has(session, "No producer exists yet: armed or not, the loop below is the draft.",
          "the seam states it produces nothing yet")
    s.has(session, "model/loader.cpp:391", "blocker 1: no separate-file loader (only in-file blk.40 nextn reads)")
    s.has(session, "model/block.cpp:469", "blocker 2: the block-input tap capture point (post-HC-mix xn_)")
    s.has(session, "model/block.cpp:478", "blocker 2: the tap sits before the attention/GDN branch")
    s.has(session, "model/block.cpp:561", "blocker 2: today's mtp_h_ copy in output_rows")
    s.has(session, "model/mtp.cpp:100", "blocker 3: today's only forward is block 40's draft_step")
    s.has(session, "runtime/engine/decode.cpp:1174", "blocker 3: Engine::draft reaches it per guess")
    s.has(session, "runtime/engine/decode.cpp:719 draft_many", "blocker: the batch draft path is a later slice")
    s.has(session, "drafter/qwen4_mtp.hpp:120-131", "blocker 4: --draft-conf's unit is not --mtp-min-p")
    s.has(session, "drafter/guesses.hpp:136", "blocker 4: guesses.takes() is where draft probs are consumed")
    s.has(session, "platform/gpu_lane.hpp", "blocker 5: the sm_75+ gate goes through the platform resolver")

    # --- 3. the fallback is today's draft path, intact and reached after the seam.
    s.has(session, "const bool ask = guesses.begin(blocks, policy, block_window);",
          "the block is still asked through Guesses::begin")
    s.has(session, "const bool want = guesses.wants(n_d);", "guesses.wants still gates the chain before a guess")
    s.has(session, "d[n_d] = engine.draft(from, n_d, &p);", "each guess still comes from Engine::draft (block 40)")
    s.has(session, "const bool taken = guesses.takes(n_d, (gated_subset && p > 0.f) ? 1.0f : p, ms_since(asked_at));",
          "guesses.takes still prices the guess's probability")
    s.eq(session.count("engine.draft("), 1, "exactly one draft call site: no fake DFlash2 producer was added")
    s.lacks(session, "dflash2_draft", "no fake drafter entry point exists in the session")
    seam_at = session.index("const bool dflash2_ask = hyper::qwen4::dflash2_enabled();")
    draft_at = session.index("d[n_d] = engine.draft(from, n_d, &p);")
    s.check(seam_at < draft_at, "the seam is asked before today's MTP draft loop, and falls through to it")

    # --- 4. registration: every arm the binary reads is printed (--defaults row, --help line).
    s.has(defaults, '{"dflash2", default_dflash2,', "the --defaults row exists")
    s.has(defaults, "static_assert(!kEnvDflash2Default, \"DFlash2 is off by default\");",
          "the row's default is asserted compiled-off")
    s.has(defaults, "return default_on_off(hyper::qwen4::dflash2_armed(nullptr));",
          "the row prints the reader's own rule with the variable unset, not a copy")
    s.has(main_cpp, "HYPER_QWEN4_DFLASH2", "the --help line names the arm")
    s.has(main_cpp, "(upstream --spec 6 --draft-conf 0.35, sm_75+, block-input tap)",
          "the --help line names the upstream shape and tap")
    s.has(main_cpp, "slice 1 carries the arm only, so today's block40 MTP draft still runs",
          "the --help line says honestly that block 40 still drafts")

    # --- 5. slice 2a plan: the 81-name set (6 + 15x5), refusals by name, dtype + shape gates.
    s.has(layout, "inline constexpr int kDflash2Tensors = kDflash2Globals + kDflash2PerLayer * kDflash2Layers;",
          "2a: the pack size is built as 6 + 15*layers, not a bare 81")
    s.has(layout, 'static_assert(kDflash2Tensors == 81, "the DFlash2 pack is 6 + 15x5 = 81 tensors");',
          "2a: 5 drafter layers are pinned by the quoted 81 count")
    s.has(layout, '"fc.weight", "hidden_norm.weight", "norm.weight",',
          "2a: the 6 global names open the builder")
    s.has(layout, '"candidate_selector.predecessor_codebook",',
          "2a: the selector codebooks are in the global set")
    s.has(layout, '"layers." + std::to_string(i) + "." + s',
          "2a: per-layer names are layers.<i>.<suffix>, the GGUF prefix mapping is in code")
    s.has(layout, '"attention_conv.base_kernel"',
          "2a: the conv base kernels carry no .weight suffix, as the reference wanted() names them")
    s.has(layout, '"mlp_conv.kernel_projection.weight"',
          "2a: the conv kernel projections close the 15-name suffix list")
    s.has(layout, '": missing; the sidecar must carry the exact 81-tensor name set (6 + 15x5)"',
          "2a: a missing tensor is refused by that tensor's name")
    s.has(layout, '": unexpected; the sidecar must carry the exact 81-tensor name set (6 + 15x5)"',
          "2a: an extra tensor is refused by that tensor's name (exact-set gate)")
    s.has(layout, '") not supported in slice 2"',
          "2a: an unquoted GGUF type is refused by name, type named")
    s.has(layout, "auto type_ok = [](uint32_t t) { return t == 0 || t == 2 || t == 8 || t == 30; };",
          "2a: only F32/Q4_0/Q8_0/BF16 pass the slice-2 dtype gate")
    s.has(layout, 'std::to_string(hidden) + "*targets, "',
          "2a: fc.weight's shape refusal names the pinned geometry")
    s.has(layout, "] in GGUF order [in, out] (the reference's [hidden, hidden*targets] transposed)",
          "2a: fc is [hidden*targets, hidden] in GGUF order, tap count derived not hardcoded")
    s.has(layout, "is out of range; a tap reads layer t+1",
          "2a: a target with no t+1 trunk layer is refused by layer number")
    s.has(layout, "inline bool dflash2_gguf_sidecar_name(const std::string& path) {",
          "2a: the GGUF-only name gate is a named fn the open site calls")
    s.lacks(layout, "df2_tap_", "2a/2b: no tap buffer exists in the plan header (slice 2c)")

    # --- 6. slice 2b loader: df2_ open beside dg_, lane gate, plan stored, NO upload, arm-off first.
    s.has(engine_hpp, "std::unique_ptr<Shards> df2_;",
          "2b: df2_ is an Engine member beside dg_, never a reuse of --draft-model's file")
    s.has(load_cpp, "if (qwen4::dflash2_enabled()) {",
          "2b: the open is inside the exact-1 arm")
    s.has(load_cpp, '"DF2P .pack and safetensors inputs are refused by name (conversion slice owed)"',
          "2b: non-GGUF sidecar inputs are refused by name before Shards probes the file")
    arm_at = load_cpp.index("if (qwen4::dflash2_enabled()) {")
    path_at = load_cpp.index('std::getenv("HYPER_QWEN4_DFLASH2_MODEL")')
    open_at = load_cpp.index("df2_ = std::make_unique<Shards>(sidecar);")
    s.check(arm_at < path_at < open_at,
            "2b: arm-off reaches no getenv and no open (zero opens); the env path is read only when armed")
    s.has(qwen4_hpp, "void load_dflash2();", "2b: the loader hook is declared beside load_drafter()")
    s.has(qwen4_hpp, "Dflash2Plan df2_plan_;", "2b: the validated plan is stored on the unit")
    s.has(loader, "load_dflash2();   // DFlash2 slice 2: plan + lane gate only when armed + a sidecar is open; arm off returns first",
          "2b: load_geometry calls the hook once, after df2_ was opened in load()")
    df2_at = loader.index("void Qwen4::load_dflash2() {")
    df2_end = loader.index("void Qwen4::check_draft_block()", df2_at)
    df2_block = loader[df2_at:df2_end]
    s.has(df2_block, "gpu_lane(cc)->mma_f16", "2b: the sm_75+ gate goes through the lane resolver, mma_f16")
    s.has(df2_block, "needs sm_75+", "2b: a below-75 card is refused by name")
    s.has(df2_block, "if (!df2_) return;", "2b: arm on with no sidecar path returns untouched (flag owed, env seam)")
    s.has(df2_block, "df2_plan_ = plan;", "2b: a validated plan is stored, a refused one throws")
    s.check(df2_block.index("if (!qwen4::dflash2_enabled()) return;") < df2_block.index("df2_->each"),
            "2b: arm-off returns before df2_ is enumerated (zero opens, zero allocs beyond today)")
    s.lacks(df2_block, "upload(", "2b: no weight upload in the loader block; upload lands with the forward slice")
    s.lacks(df2_block, "cudaMemcpy", "2b: no tap copy in the loader block (slice 2c)")
    s.lacks(df2_block, "df2_tap_", "2b: no tap buffer is declared by the loader (slice 2c)")

    # --- 7. --dflash2-model flag: mirrors --draft-model, flag > env, neither = untouched.
    s.has(args_cpp, 'else if (a == "--dflash2-model") o.dflash2_model = val();',
          "flag: --dflash2-model parses into Options exactly as --draft-model does (val() or exit 2)")
    s.check(args_cpp.index('else if (a == "--draft-model") o.draft_model = val();')
            < args_cpp.index('else if (a == "--dflash2-model") o.dflash2_model = val();'),
            "flag: the parse sits beside --draft-model's, not in a new shape")
    s.has(engine_hpp, "std::string dflash2_model;",
          "flag: Options carries dflash2_model, the draft_model-shaped field")
    s.check(engine_hpp.index("std::string draft_model;") < engine_hpp.index("std::string dflash2_model;"),
            "flag: the field sits beside draft_model in Options")
    flag_at = load_cpp.index("std::string sidecar = opt_.dflash2_model;")
    env_at = load_cpp.index('std::getenv("HYPER_QWEN4_DFLASH2_MODEL")')
    refusal_at = load_cpp.index("if (!dflash2_gguf_sidecar_name(sidecar))")
    open2_at = load_cpp.index("df2_ = std::make_unique<Shards>(sidecar);")
    s.has(load_cpp, "if (sidecar.empty()) {",
          "precedence: the env is consulted only when the flag left the path empty")
    s.check(arm_at < flag_at < env_at < refusal_at < open2_at,
            "precedence: arm -> flag (opt_.dflash2_model) -> env fallback -> GGUF refusal -> open; "
            "flag wins, and a flag path is refused by the same name gate as an env path")
    s.has(load_cpp, "if (!sidecar.empty()) {",
          "neither: an empty flag and an unset/empty env open nothing (sidecar stays empty, df2_ stays reset)")
    s.check(load_cpp.index("df2_.reset();") < arm_at < flag_at < env_at < open2_at,
            "arm-off retained: reset first, then the arm gate - flag read, env read and open are all "
            "inside it, so arm-off still reaches no getenv and no open (zero opens)")
    s.has(main_cpp, '"  --dflash2-model FILE',
          "flag: the --help line names --dflash2-model FILE beside --draft-model")
    s.has(main_cpp, "the flag wins over HYPER_QWEN4_DFLASH2_MODEL; neither set opens nothing",
          "flag: --help states the precedence and the neither-set case")
    s.has(main_cpp, "(default: empty, no sidecar)", "flag: --help states the empty/off default")
    s.has(defaults, '{"dflash2-model", default_dflash2_model,', "flag: the --defaults row exists")
    s.has(defaults, "inline std::string default_dflash2_model(const Args& a) {",
          "flag: the row's reader names the Args field it prints")
    s.has(defaults, "return a.o.dflash2_model;",
          "flag: the row prints the parser's own field (empty with no flags), not a copied literal")
    s.has(defaults, "the flag wins over HYPER_QWEN4_DFLASH2_MODEL, and neither set (the default, empty) opens nothing",
          "flag: the --defaults row documents the env var, the precedence and the empty default")

    # --- 8. slice 2c tap: pinned consts, derived +1, gated alloc, copy site, fc-count refusal once.
    s.has(mtp, "inline constexpr int kDflash2Count = 5;", "2c: N=5 is named once beside the arm")
    s.has(mtp, "inline constexpr int kDflash2Targets[kDflash2Count] = {19, 23, 27, 31, 35};",
          "2c: targets are the pinned-rev list [19, 23, 27, 31, 35] (rev e2d5734)")
    s.has(mtp, "if (il == kDflash2Targets[k] + 1) return k;",
          "2c: the tap slot derives il == target+1 at the copy site; no second tap list is stored")
    s.lacks(mtp, "{20, 24, 28, 32, 36}", "2c: no stored tap-layer list beside the targets")
    s.lacks(block_cpp, "{20, 24, 28, 32, 36}", "2c: block.cpp stores no tap-layer list either")
    s.has(qwen4_hpp, "void dflash2_tap(int il, int n);", "2c: the tap is declared beside dmtp_tap()")
    s.has(qwen4_hpp, "float* df2_tap_ = nullptr;", "2c: the tap buffer member is null until armed + plan + fc==5")
    s.has(qwen4_hpp, "int df2_rows_ = 0;", "2c: the allocated row count is kept beside the buffer")

    s.has(qwen4_cpp, "if (qwen4::dflash2_enabled() && df2_plan_.ok && df2_plan_.targets == qwen4::kDflash2Count) {",
          "2c: alloc only when armed + a validated plan + fc tap count 5")
    s.has(qwen4_cpp, "df2_tap_ = fbuf((size_t) rows_ * qwen4::kDflash2Count * (size_t) n_embd_);",
          "2c: buffer is rows_*5*n_embd_ floats, sized by rows_ at alloc time per mtp_h_")
    s.has(qwen4_cpp, "rows_ * 5 * 2048 * 4 bytes",
          "2c: byte arithmetic is named at the alloc (rows_*5*2048*4 at the pinned width)")
    df2_alloc_at = qwen4_cpp.index("df2_tap_ = fbuf(")
    s.check(qwen4_cpp.index("mtp_h_ = fbuf((size_t) rows_ * hce);") < df2_alloc_at,
            "2c: the tap buffer is allocated beside mtp_h_ (after it, in assign_scratch)")
    s.check(qwen4_cpp.index("qwen4::dflash2_enabled() && df2_plan_.ok") < df2_alloc_at,
            "2c: arm-off reaches no alloc (zero alloc; the else leaves df2_tap_ null)")
    s.has(qwen4_cpp, "df2_tap_ = nullptr;", "2c: gate-out leaves zero alloc (buffer null, rows 0)")

    tap_at = qwen4_cpp.index("void Qwen4::dflash2_tap(int il, int n) {")
    tap_body = qwen4_cpp[tap_at:qwen4_cpp.index("\n}\n", tap_at)]
    s.has(tap_body, "if (!df2_plan_.ok) return;", "2c: no plan is a silent zero tap")
    s.has(tap_body, "df2_plan_.targets != qwen4::kDflash2Count || df2_tap_ == nullptr",
          "2c: an fc-count mismatch (or no buffer) refuses instead of copying")
    s.has(tap_body, "static bool told = false;", "2c: the fc-count refusal prints once")
    s.has(tap_body, "dflash2 tap refused: the sidecar plan taps", "2c: the refusal names the tap count gate")
    s.has(tap_body, "qwen4::dflash2_tap_slot(il)", "2c: the copy site derives the slot (+1), never a stored list")
    s.has(tap_body, "if (slot < 0 || n <= 0) return;", "2c: layers outside the derived tap set copy nothing")
    s.has(tap_body, "cudaMemcpyAsync(df2_tap_ + (size_t) slot * (size_t) df2_rows_ * (size_t) n_embd_, xn_,",
          "2c: the copy lands in [slot][row][n_embd] slot-major order")
    s.has(tap_body, "cudaMemcpyDeviceToDevice, cs(st_)", "2c: same-stream D2D copy on st_, the mtp_h_ form")

    s.has(block_cpp, "if (qwen4::dmtp_tap_enabled()) dmtp_tap(il, n);",
          "2c: the DMTP tap sibling is undisturbed at the same site")
    s.has(block_cpp, "if (qwen4::dflash2_enabled()) dflash2_tap(il, n);",
          "2c: arm-off is one cached bool at the copy site (no call taken, byte-for-byte)")
    attn_at = block_cpp.index("hc_mix(r_, L.attn_norm")
    dmtp_at = block_cpp.index("if (qwen4::dmtp_tap_enabled()) dmtp_tap(il, n);")
    df2_site_at = block_cpp.index("if (qwen4::dflash2_enabled()) dflash2_tap(il, n);")
    branch_at = block_cpp.index("if (B.gdn) {", df2_site_at)
    ffn_at = block_cpp.index("hc_mix(r_, L.ffn_norm", df2_site_at)
    s.check(attn_at < dmtp_at < df2_site_at < branch_at < ffn_at,
            "2c: copy order - after the attn hc_mix wrote xn_, beside the DMTP tap, before the branch "
            "split and before the FFN hc_mix overwrites xn_")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
