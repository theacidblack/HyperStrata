# Rules for this directory

Read `README.md` here first: one binary, four containers. These rules are binding on every change
in `src/hyper`, including a change that only touches one file. The workspace rules in `../../AGENTS.md`
and the repo rules in `../AGENTS.md` still apply; this page is the local, specific form of them.

## Containers

1. One arch, one directory. **Planned layout:** `arch/qwen35/`, `arch/flint/`, `arch/inkling2/`,
   `arch/qwen4/`, with shared code in `core/`. The move has not landed yet; until it does, follow
   the rules as if the directories existed, because the review holds the same line.
2. An arch directory owns its unit, its kernels, its KV rules, its loader, its flags, its tuning
   constants and its tests. If a file is used by only one arch, it belongs to that arch.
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

## Performance

8. A change inside one arch must leave the other three unchanged in behaviour and in speed. If it
   cannot, it is a shared change and the shared rules apply.
9. A shared change is measured on all four arches with a same-binary A/B. A number from one arch is
   never quoted for another.
10. Do not unify two arches for tidiness. A generic path that serves two arches by slowing one is a
    defect. Each arch may carry its own device lanes, quant paths and batch shapes.
11. A speed claim needs the engine's own clock, the same prompt, and one variable per run.

## Tests

12. Each arch keeps its own tests beside its own code. A test that pins one arch's trait lives with
    that arch and never edits another arch's expectations to pass.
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
