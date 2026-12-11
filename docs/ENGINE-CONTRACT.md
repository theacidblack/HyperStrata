# The engine contract: flags, presets, autoheal

One binary, four engines. Each engine is the sole authority for its own
flags and preset; the lab is a reader and resolver, never an author.

## What each engine ships (per arch, inside its own binary)

| surface | answers | source of truth |
|---|---|---|
| `--help` | every flag and env arm it accepts, with default, range and one-line meaning | the parser itself |
| `--defaults` | the preset: one `name=value` row per setting, effective values (computed sentinels resolved) | default-constructed parser options |
| `UPDATES.md` | per-release changes: flag added/renamed/removed, default changed (old → new) | shipped beside the engine, shown by the lab at install/update |

Flags are unique per arch: a flag name means that arch's semantics only.
`--window` in Qwen4 and `--window` in Flint are different knobs with
different defaults; the lab never assumes a shared meaning, it probes the
selected binary (`--arch <name> --help` / `--defaults`).

## What the lab does with it

1. Reads the GGUF header → arch → engine binary (like the tokenizer pack:
   the file names its reader, the lab loads it).
2. Probes that binary's `--help` (accepted flags/env) and `--defaults`
   (its preset values).
3. Creates launchers from the engine's preset values; saves only the
   user's choices on top (model, context, threads, sampling, port, and
   any flag the user set themselves).
4. Lists launchers sorted by arch group, then engine binary, then name.

## Autoheal on engine update (the only mutations, ever)

A saved launcher crossing to a new binary is resolved exactly three ways:

- **Add** — a core preset flag the launcher does not carry joins at the
  new engine's `--defaults` value. Logged by name.
- **Remove** — a flag or env name the new engine does not list is dropped.
  Logged by name. Nothing unknown is ever passed to the engine.
- **Rename** — a flag the engine declares renamed is mapped to its new
  name, value kept. Logged by name.

Everything the user set — preferences and tuning alike — is kept
byte-for-byte. A user flag may be giving a real boost on their rig;
changing it silently would be fatal. Defaults reach a launcher only via
the shipped preset (new launcher) or the Add rule (missing core flags).

## Lifecycle rules (so updates stay boring for years)

- Flag: added → deprecated (still parsed, help says so, ≥1 release) →
  renamed (old name parsed one more release, mapped loudly) → removed
  (named in `UPDATES.md` and the lab table *before* the dropping release).
- Default change: allowed only with an `UPDATES.md` entry naming old
  value, new value and why.
- New flag/arm ships in one change: parser, `--help` line, `--defaults`
  row, `UPDATES.md` entry, tests, and (if core) `CORE_PRESET_FLAGS`.
- The fast-lane precheck enforces the mechanical half today: every arch
  ships `UPDATES.md`, every core preset field has an engine `--defaults`
  row, and 400 seeded old-vs-new resolution cases hold the contract.

## Update ways

Lab check, manual zip/folder, git pull + build, offline built binary —
see `docs/UPDATE-WAYS.md`. All four land in the same place: launchers
re-resolved against the new binary by the three rules above, changes
shown per engine, preferences intact, rollback to any of the last three
engines one click away.
