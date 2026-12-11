# Rules for this directory

Read `README.md` here first: one binary, four Hyper Engines. These rules are binding on every change
in `src/hyper`, including a change that only touches one file. The workspace rules in `../../AGENTS.md`
and the repo rules in `../AGENTS.md` still apply; this page is the local, specific form of them.

## Engine organization (owner order 2026-12-07)

The product is the Hyper Engine. There are four of them in one `hyper` binary, and each one is our
own code: the engine for Qwen4, the engine for Qwen3.6, the engine for Inkling 2 and the engine for
Flint. They are not four models running through one shared model layer.

- Each engine carries the complete path its model takes: loader, geometry, attention, experts,
  cache, KV, drafter, projector, kernels, quant dispatch, flags, defaults and tests. Nothing on that
  path is reached through a library built for another model.
- A layer exists only if it serves the engine that owns it. Code carried for a family this engine
  does not run is deleted, not gated: no runtime switch, no feature flag and no fallback arm keeps
  another model's shape alive in this engine.
- The binary is a thin host: CLI, config, the chosen engine, the serve protocol, logging and metrics.
  It does not hold a generic model layer that the four engines parameterise.
- The only shared layer is the invariant external surface: the GGUF reader, the platform shims, the
  conversation store and the serve protocol. When an engine needs one of those to behave differently,
  the file is copied into that engine and the copies diverge. Shared libraries that exist to serve
  four engines at once are debt, not architecture: `hyper_mmq` and `hyper_gdn_mma` are on the list to
  become per-engine sources.
- No monkey patching: an engine never reopens, aliases, macro-renames or weak-links another unit's
  symbols to change its behaviour. The generated wrapper namespace is a build boundary for symbol
  isolation, not a hook; a behaviour change lives in the file that owns the behaviour.
- Duplication is the design. Two engines may hold near-identical kernels and loaders; they diverge
  when their models need it, and neither edit reaches the other.

## Containers

1. One arch, one directory: `arch/qwen35/`, `arch/flint/`, `arch/inkling2/`, `arch/qwen4/`. The
   shell is `shell/`. This root holds no compiled engine code: the root `kernels.cu`, `fwht.cu`,
   `mmq*`, `fattn*` and `gdn_mma*` files are the kernel tests' inputs only, because every container
   compiles its own copies. There is no `core/` directory; each container carries its own host and
   registry.
2. An arch directory owns its unit, its kernels, its KV rules, its loader, its flags and its tuning
   constants. Its tests live under `tests/engines/<arch>/`. If a file is used by only one arch, it
   belongs to that arch.
3. Two doors only: the `Engine` virtual interface, and the registry row. Anything else that lets
   one arch see another is a defect, even if it compiles.
4. Shared code never names an arch except in the registry row. No `if (arch == "...")` anywhere
   else. No arch string in a shared default, a log line or a switch.

## Files

5. No god files. One responsibility per file. A file that gains a second responsibility is split in
   the same change that adds it, not later. A new helper for one arch goes in that arch.
6. A file that reaches 800 lines without being a single table or a single generated map is a signal
   to split. Size alone is not the test; mixed responsibility is.
7. Dead code is deleted in the change that makes it dead, not commented out and not left behind a
   flag nobody sets.

## Sharing

17. Duplication is cheaper than coupling. A shared file is a blast radius: one edit there is an edit
    in four engines, and it will break the one nobody was looking at. Copy code into a container
    freely; two containers may hold near-identical files and diverge when their models need it.
18. The only files meant to stay shared are the ones that are truly invariant: the GGUF reader, the
    platform shims, the conversation store and the serve protocol. The host and the registry are
    per container. If one arch needs to change even one shared file, fork it into the container and
    say so; the shared copy stays for the arches that did not need the change.
19. Kernels belong to the engine that runs them. Each container compiles its own `kernels.cu`,
    `fwht.cu`, `mmq*`, `native_mmvq.cu`, `fused_gr.cu`, `device.cu`, `gpu_lane.cpp`, `memory.cpp`
    and drafter sources; Qwen3.6 alone compiles `fattn.cu`. When an arch needs a different shape,
    tile, quant path or precision, it changes its own copy. Never slow one arch to keep a shared
    kernel serving all - there is no shared kernel any more.

## Freeze and guard

20. Tune an arch to its target, then freeze it. A frozen arch is not re-measured by hand on every
    change; it is guarded by a pinned bench that fails if its number moves. Tuning moves to the next
    arch.
21. A change inside one container runs only that container's tests and its pinned bench. The other
    arches are not re-run, because nothing of theirs changed - that is the point of the boundary.
22. A change in a shared file runs the pinned bench of every arch that links it. That is the cost of
    sharing, which is why the shared layer stays small and why forking into a container is the
    normal answer.
23. Each container keeps its own `BENCH.md`: the pinned numbers, the binary and the date they were
    measured, and the prompt and config. PENDING until measured, never guessed. The guard compares
    live against pinned and reports the delta.
23a. Every recorded number names its commit. The three best decode results ever measured are kept at
    the top of that file with their commit and the reason they were fast, and the full history is
    append-only, never pruned. A fast build must always be recoverable and explainable.
23b. The best three are pinned as git tags, immutable: `perf/<arch>/<sha7>-<yyyymmdd>` plus the three
    moving pointers `perf/<arch>/best1..3`. A tag is never moved or deleted, so every build that
    ever held a place stays checkoutable. Only the orchestrator runs git; the guard prints the
    commands.
24. The aim is a small set - a handful of engines, each at its best, each guarded. Not a fleet that
    must be re-tuned together.

## Performance

8. A change inside one arch must leave the other three unchanged in behaviour and in speed. If it
   cannot, it is a shared change and the shared rules apply.
9. A shared change is measured on all four arches with a same-binary A/B. A number from one arch is
   never quoted for another.
10. Do not unify two arches for tidiness. A generic path that serves two arches by slowing one is a
    defect. Each arch may carry its own device lanes, quant paths and batch shapes.
11. A speed claim needs the engine's own clock, the same prompt, and one variable per run.

## Help and defaults (owner order 2026-12-09)

Every engine answers for itself, because up to three built engines are kept and the user may roll one
back. A newer lab must be able to show an older binary's own truth, so the binary is the source:

- `<engine> --help` prints every flag the engine accepts and every environment variable it reads,
  each with its default, its range or allowed values where it has one, and one line of meaning. A
  flag or an environment arm the binary reads but does not print is a defect.
- `<engine> --defaults` prints one row per setting: the key, the value this build uses with no
  flags, and what it sets. Every value comes from the parser's own default or the compiled
  constant, never a literal that can drift from the code.
- The launcher reads `--help` and `--defaults` from the selected binary. It does not keep its own
  copy of a value, a range or a name. A table in the lab is a cache of what the binary printed,
  refreshed from it.
- On an engine update the launcher preserves the user's common values (context, KV format, quant,
  vision, threads, model path) and resets special and speed arms to the new binary's defaults. A
  value the new binary no longer names is dropped, not carried by hope.
- A new arm ships in the same change: the parser, the `--help` line, the `--defaults` row, its
  test, and the launcher row that reads it.

## Engine evolution and updates (owner order 2026-12-11)

An engine installed today must still run in five years. A new release never nukes a user setup:
the user updates in minutes and keeps running. The engine ships its own evolution record and
the lab resolves old launchers against the new binary - the lab originates nothing.

- Each arch carries `arch/<arch>/UPDATES.md`, shipped with the engine. One `## <version>` section
  per release, newest first, one `- ` bullet a user-visible change: flag added, flag renamed,
  flag removed, default changed, preset value changed. The lab reads this file from the engine
  install and shows what changed per engine during install/update. No entry, no release.
- Flag lifecycle, never silent breakage: a flag is deprecated (still parsed, `--help` says so)
  for at least one release, then renamed (old name still parsed one more release, mapped loudly),
  then removed. A removed flag is named in `UPDATES.md` and in the lab's rename/drop table before
  the release that drops it. Env arms follow the same lifecycle by name.
- A default may change between releases only with an `UPDATES.md` entry naming the old value, the
  new value and why. The lab resets speed arms to the new binary's `--defaults` on update and says
  so; user preferences (model, context, KV format, quant, vision, threads, sampling, port) are
  never reset by an engine update.
- Saved launchers resolve, never corrupt: on engine update the lab re-probes `--help` and
  `--defaults` from the new binary, maps renames, drops unknown flags/env with one logged note
  each, and keeps every preference listed above. An unprobeable engine changes nothing.
- The preference line is fixed (owner order 2026-12-11), so no update ever makes the user redo
  their setup by hand. USER VALUES (never changed, byte-for-byte): model file and tokenizer,
  `--max-context`, threads/pin, runner count, vision flags, VRAM reserve, sampling, port,
  display name, thinking preservation, RAM margin - and every tuning flag the user set
  themselves (window, tail-skip, expert arms, speed env rows): a saved flag may be giving a
  real boost on the user's rig, and silently changing it is fatal. Resolution on update does
  exactly two things: ADD core preset flags the saved launcher does not carry, at the new
  binary's `--defaults` value (logged by name); REMOVE flags/env the new engine no longer lists
  (logged by name). No launcher at all gets the full standard preset from the engine. The lists
  live in `runconfig.USER_PREFERENCE_FLAGS` / `ENGINE_OWNED_FLAGS` / `CORE_PRESET_FLAGS`; a new
  core preset flag joins `CORE_PRESET_FLAGS` in the same change that adds it.
- The precheck (`dev/launcher/newlab/tests/test_engine_compat_precheck.py`) runs in the fast lane:
  every arch has `UPDATES.md`, every preset field has an engine `--defaults` row, and no lab preset
  value disagrees with the engine's printed default where the engine prints one. A change that
  breaks the precheck does not land.

## Tests

12. Each arch keeps its own tests under `tests/engines/<arch>/`. A test that pins one arch's trait
    lives in that realm and never edits another arch's expectations to pass.
13. A change ships a test that fails when the change is reverted. No test, no commit.
14. Cross-arch invariants - the registry, the interface, the refusal of an unknown file - belong in
    the shared tests.

## Adding or removing an arch

15. Adding an arch touches: its own directory, one row in each of the four registries, one page
    under `docs/models/`, and nothing inside another arch. Removing one follows the same list in
    reverse and deletes its files.
16. A fine-tune is not an arch. It shares its family's directory and unit, and gets a preset name
    and a section on its family page.

## Why these rules exist

They are not style. They are what lets four engines live in one binary without one operator's
tuning session quietly costing another operator speed; what lets a new arch be added without a
regression hunt across the other three; and what lets an arch be tuned to the metal for its own
model instead of to a compromise that fits four. Treat each arch as its own container: if the
boundary is real, the work inside it is free.
