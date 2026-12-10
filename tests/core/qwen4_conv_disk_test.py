"""tests/core/qwen4_conv_disk_test.py - the conversation disk tier's arm, plug point and budget.

The census is RAW/ref/qwen4-upstream-2026-12-10/disk-tier-vs-ours.md.  Ours already holds the hard
parts - a crash-safe page file (cache/disk/park.cpp), a whole-conversation park format (QPS1 in
cache/kv_host/park_store.cpp) and identity-first resume - but nothing live in the engine reaches
them: parking is RAM only, and the store is compiled and dormant.

Slice 1 is arm + one write at the RAM-admission point: HYPER_QWEN4_CONV_DISK (exact "1" only, off by
default), --conversation-cache-disk-dir and --conversation-cache-disk-mib, and one ParkStore::park()
call that rides an admission grant.  The store builds its blob in RAM before it writes, so this is
evict-after-the-fact, not Poly's straight-to-disk overflow.

Slice 2 (conv-disk-restore-design.md) makes that write QPS2 -- the QPS1 rows plus a trailing
checkpoint meta block (prompt, state/row bytes, idx_basis, the last-two-plus-end marks) and its
digest -- and reads it back: Conversations::resume()'s at == 0 branch consults the
CacheOptions::disk_restore hook, whose body in session.cpp scans the park directory by identity,
probes each file (identity first), applies the marked() gates, and installs the best candidate.
Any refusal falls back to today's re-read from token 0.  Rows alone cannot resume: the recurrent
state at the resume position exists only in a checkpoint, so QPS1 files are refused by name.

Source-shape only (no card, no model, no file written).  Fails when the arm, its compiled default,
the directory and budget flags, the arm+dir gate, the single park call site, the unchanged admission
verdict, the budget refusal, the QPS2 format pins, the meta write site, the v1-for-restore refusal
text, the resume hook gates or the fallback return goes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SRC = DEV / "src/hyper/arch/qwen4"


def main() -> int:
    s = Suite("qwen4_conv_disk")
    session = (SRC / "runtime/cli/session.cpp").read_text(encoding="utf-8")
    defaults = (SRC / "runtime/cli/defaults.hpp").read_text(encoding="utf-8")
    main_cpp = (SRC / "runtime/cli/main.cpp").read_text(encoding="utf-8")
    args_cpp = (SRC / "runtime/cli/args.cpp").read_text(encoding="utf-8")
    park_cpp = (SRC / "cache/kv_host/park_store.cpp").read_text(encoding="utf-8")
    conv_hpp = (SRC / "cache/conversations.hpp").read_text(encoding="utf-8")

    # --- 1. the arm: HYPER_QWEN4_CONV_DISK, exact "1" only, compiled default off.
    s.has(session, 'std::getenv("HYPER_QWEN4_CONV_DISK")', "the arm is read from HYPER_QWEN4_CONV_DISK")
    s.has(session, "return v != nullptr && v[0] == '1' && v[1] == '\\0';",
          "only the exact word 1 arms it; unset, empty and every other word keep today's path")
    s.has(session, "bool conv_disk_armed() {", "the one-read arm reader exists")
    s.has(defaults, "inline constexpr bool kEnvConvDiskDefault = false;", "the compiled default is off")
    s.has(defaults, 'static_assert(!kEnvConvDiskDefault, "the conversation disk tier is off by default");',
          "the --defaults row asserts the arm compiled off")

    # --- 2. the plug point: the admit lambda, gated arm first and directory second.
    s.has(session, "const bool room = hyper::core::conversation_memory_admit(hyper::core::available_host_bytes(), bytes, floor);",
          "the RAM-admission verdict is still the one predicate, unchanged")
    s.has(session, "if (room) conv_disk_after_admit();",
          "the disk half rides the grant, so a refused admission never writes")
    s.has(session, "return room;", "the lambda still returns the RAM verdict and nothing else")
    s.has(session, "if (!conv_disk_armed()) return;", "the hook returns at once when the arm is off")
    s.has(session, "if (set.dir.empty()) return;", "an empty directory is no disk write")
    arm_at = session.index("if (!conv_disk_armed()) return;")
    dir_at = session.index("if (set.dir.empty()) return;")
    park_at = session.index("store.park(path, view, budget, err)")
    s.check(arm_at < dir_at, "the arm test is read before the directory, so off costs one bool")
    s.check(dir_at < park_at, "no directory means the park call site is never reached")

    # --- 3. one write site, through the existing store, in its own QPS2 format (meta pins in 7).
    s.eq(session.count("store.park("), 1, "exactly one park call site: no second writer was added")
    s.has(session, "hyper::kv_host::ParkStore store(0);", "the write goes through the existing ParkStore")
    s.eq(session.count("#include \"cache/kv_host/park_store.hpp\""), 1,
         "the store is included once by this unit alone")
    s.has(session, "plane.bytes_per_token = row;", "a plane is bytes a token, as ParkStore validates")
    s.has(session, "e.save_rows(0, (int64_t) ids.size(), plane.bytes.data());",
          "the payload is the engine's own row stream, copied out for the park")
    s.has(session, "view.identity.arch = e.arch_name();", "the park carries the model identity")
    s.has(session, "const uint64_t identity = session_binds(e);",
          "the identity hash is the session files' own binding, not a second one")
    s.has(session, "not a straight-to-disk", "the comment does not claim Poly's RAM-refusal overflow")
    s.has(session, "blob in host RAM before it writes",
          "evict-after-the-fact is stated at the site")

    # --- 4. the budget: a write over --conversation-cache-disk-mib is refused, and the store cap agrees.
    s.has(session, "const uint64_t budget = (uint64_t) set.mib << 20;", "the budget is the flag in bytes")
    s.has(session, "if (bytes > budget || conv_disk_written + bytes > budget) {",
          "a blob over the budget, or one that would cross it, is refused")
    s.has(session, "(--conversation-cache-disk-mib); the conversation is not written",
          "the refusal names the flag")
    s.has(session, "store.park(path, view, budget, err)", "the same budget is the store's own max_bytes")
    s.has(session, "if (set.mib < 1) {", "no budget is no disk write, not an unlimited one")

    # --- 5. restored now, and the slice-1 unsafe note is repaired: rows alone cannot resume.
    s.lacks(session, "Write-only: nothing reads these files back yet.",
            "the write-only text is gone: the files are read back")
    s.lacks(session, "write-only: nothing reads it back yet", "the parked line no longer says write-only")
    s.has(session, "re-reading the last token after loading rows does NOT rebuild it",
          "the unsafe re-read-the-last-token claim is repaired at the writer")
    s.lacks(session, "take its state from a read of the last token",
            "the slice-1 claim that a last-token read rebuilds the state is gone")
    s.has(session, "Rows alone cannot resume", "the writer comment names why the meta block exists")
    s.has(session, "QPS1 file carries ", "a QPS1 candidate is refused by name in the scan")
    s.has(session, "no checkpoint meta; rows alone cannot resume",
          "the v1-for-restore refusal names the missing meta")
    s.has(session, "store.resume(best_path, view, err)", "the full read goes through ParkStore::resume()")
    s.has(session, "probe.peek(file, expect, pk, err)", "each candidate is probed before it is read")

    # --- 6. registration: flags, defaults rows and the --help env line.
    s.has(args_cpp, 'else if (a == "--conversation-cache-disk-dir") conv_disk_setting().dir = val();',
          "the directory flag is parsed beside the RAM cache flags")
    s.has(args_cpp, 'else if (a == "--conversation-cache-disk-mib") conv_disk_setting().mib = std::atoll(val());',
          "the budget flag is parsed beside it")
    s.has(defaults, "struct ConvDiskSetting {", "the two parsed values have one owner")
    s.has(defaults, '{"conversation-cache-disk", default_conv_disk,', "the arm's --defaults row exists")
    s.has(defaults, '{"conversation-cache-disk-dir", default_conv_disk_dir,',
          "the directory's --defaults row exists")
    s.has(defaults, '{"conversation-cache-disk-mib", default_conv_disk_mib,',
          "the budget's --defaults row exists")
    s.has(main_cpp, "--conversation-cache-disk-dir DIR", "the --help line names the directory flag")
    s.has(main_cpp, "--conversation-cache-disk-mib N", "the --help line names the budget flag")
    s.has(main_cpp, "HYPER_QWEN4_CONV_DISK", "the --help env list names the arm")
    s.lacks(main_cpp, "slice 1 is write-only", "the --help env line no longer says write-only")
    s.lacks(main_cpp, "write-only today", "the --help directory line no longer says write-only")
    s.lacks(defaults, "slice 1 is write-only", "the --defaults row and its comment no longer say write-only")
    s.lacks(defaults, "nothing reads it back yet", "the --defaults row no longer says nothing reads it back")
    s.has(main_cpp, "also write one QPS2 park file in DIR (rows + checkpoint meta + digest),",
          "the --help directory line names the QPS2 write on admission grant")
    s.has(main_cpp, "park file (rows + checkpoint meta + digest) under",
          "the --help env line names the QPS2 rows, meta and digest")
    s.has(main_cpp, "disk_restore hook (identity-first; QPS1 refused by name; any",
          "the --help lines name the at==0 resume hook and its refusals")
    s.has(defaults, "QPS2 park file (rows + checkpoint meta + digest) under --conversation-cache-disk-dir, capped by --conversation-cache-disk-mib, and resumes at at==0 via the disk_restore hook (identity-first; QPS1 refused by name; any refusal = re-read)",
          "the --defaults row names the QPS2 write, the disk_restore resume and the budget")

    # --- 7. QPS2 format pins in the store: magic, version, header, meta block, digest, refusals.
    s.has(park_cpp, "0x32535051", "QPS2 magic is 0x32535051")
    s.has(park_cpp, "0x31535051", "the legacy QPS1 magic is still named for old files")
    s.has(park_cpp, "kStoreVersion = 2", "the written store version is 2")
    s.has(park_cpp, "kStoreFixedBytesV2 = 64", "the v2 fixed header is 64 bytes")
    s.has(park_cpp, "put64(header + 48, meta_len)", "meta_len rides at header offset 48")
    s.has(park_cpp, "put32(header + 56, kMetaFlagPresent)", "meta_flags rides at header offset 56")
    s.has(park_cpp, "put64(mhead + 0, m.prompt)", "the meta block starts with prompt")
    s.has(park_cpp, "put64(mhead + 8, m.state_bytes)", "the meta block carries state_bytes")
    s.has(park_cpp, "put64(mhead + 16, m.row_bytes)", "the meta block carries row_bytes")
    s.has(park_cpp, "put32(mhead + 24, m.idx_basis)", "the meta block carries idx_basis")
    s.has(park_cpp, "hash_bytes(blob.data(), static_cast<std::size_t>(meta_off + meta_len))",
          "the trailing digest covers every preceding blob byte")
    s.has(park_cpp, "checkpoint meta digest mismatch", "a bad digest is refused by name")
    s.has(park_cpp, "truncated checkpoint meta", "a short meta block is refused by name")
    s.has(park_cpp, "checkpoint meta would be lost", "v2 drop_after is refused by name")
    s.has(park_cpp, "magic == kStoreMagicV2 && version == kStoreVersion",
          "the parser branches on version first; a v2 file in an old binary dies at the version check")
    s.has(park_cpp, "magic == kStoreMagicV1 && version == kStoreVersionV1",
          "a v1 file is still read back by the new binary's generic resume")
    s.has(park_cpp, "bool ParkStore::peek(", "the probe exists beside the identity probe")
    s.has(park_cpp, "peek refused (identity arch mismatch)", "the probe checks identity first, by name")

    # --- 8. the resume hook: option field, at == 0 consult, gates, install, fallback to re-read.
    s.has(conv_hpp, "DiskRestore&)> disk_restore;", "CacheOptions carries the disk_restore hook")
    s.has(conv_hpp, "offered = o_.disk_restore(ids, cand);", "resume() consults the hook in the at == 0 branch")
    s.has(conv_hpp, "if (offered && disk_prepare(cand, ids, built))",
          "a candidate is prepared (shapes and marked() limit) before anything is touched")
    s.has(conv_hpp, "if (cand.at > limit) return false;", "the marked() limit gates the candidate")
    s.has(conv_hpp, "e_.load_state(state, cand.at);", "the install loads the checkpoint state at the mark")
    s.has(conv_hpp, "return 0;  // mid-load cut: the caller re-reads from token 0",
          "a mid-load cut resets and returns 0, so the caller re-reads")
    s.has(conv_hpp, "int64_t prompt_len() const", "the writer's prompt accessor exists beside seq()")
    s.has(conv_hpp, "saved_marks()", "the writer's checkpoint accessor exists beside save_bytes()")
    hook_at = conv_hpp.index("if (o_.disk_restore) {")
    reread_at = conv_hpp.index("nothing kept starts like this", hook_at)
    s.check(hook_at < reread_at, "the hook is consulted before the re-read fallback in the same branch")
    s.has(session, "if (conv_disk_armed() && !hyper::cli::conv_disk_setting().dir.empty())",
          "the hook is set only when armed with a directory")
    s.has(session, "o.disk_restore = [](const std::vector<int32_t>& ids, hyper::DiskRestore& out)",
          "with_floor sets the hook body")
    s.has(session, "return conv_disk_try_restore(ids, out);", "the hook body is the session's scan")
    s.has(session, "name.rfind(prefix, 0) != 0", "the scan filters by the identity prefix in the filename")
    s.has(session, "conv-%016llx-", "the scan prefix is conv-<identity16>-")
    s.has(session, "pk.file_bytes > budget", "the scan gates the logical file bytes on the disk budget")
    s.has(session, "pk.version != 2 || !pk.has_meta", "the scan refuses a meta-less candidate by version")
    s.has(session, "pk.tokens.size() > (size_t) e.max_context()", "the scan caps tokens at max_context")
    s.has(session, "pk.row_bytes != (uint64_t) e.row_bytes()", "the scan gates row_bytes against the engine")
    s.has(session, "pk.state_bytes != (uint64_t) e.state_bytes()", "the scan gates state_bytes against the engine")
    s.has(session, "pk.idx_basis != (uint32_t) e.indexer_basis()", "the scan gates idx_basis against the run")
    s.has(session, "pk.planes != 1", "the scan refuses a multi-plane generic layout by name")
    s.has(session, "std::min(common, (int64_t) ids.size() - 1)", "the marked() limit uses the common prefix")
    s.has(session, "(at > best_at || (at == best_at && common > best_common))",
          "the best candidate wins by (pos desc, common desc)")
    s.has(session, "file changed between ", "a file changed under the scan is refused by name")

    # --- 9. the writer carries the meta fields the restore gates on, and budgets for them.
    s.has(session, "kept.saved_marks()", "the writer takes save()'s checkpoint selection")
    s.has(session, "view.meta.present = true;", "the writer marks the view as QPS2")
    s.has(session, "view.meta.prompt = (uint64_t) kept.prompt_len();", "the writer writes the prompt length")
    s.has(session, "view.meta.state_bytes = state;", "the writer writes state_bytes")
    s.has(session, "view.meta.row_bytes = row;", "the writer writes row_bytes")
    s.has(session, "view.meta.idx_basis = (uint32_t) e.indexer_basis();",
          "the writer writes idx_basis, distinct from indexer_pooled")
    s.has(session, "saved.size() * (8 + state) + 72", "the budget estimate grows by the meta block")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())
