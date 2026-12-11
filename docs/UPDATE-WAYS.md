# Updating HyperStrata and its engines

Every way to update, what it needs, and what it guarantees. The rule for
all of them: **an update never nukes a user setup.** Launchers re-resolve
against the new engine binary (unknown flags/env dropped and logged,
renames mapped, preferences kept), and the lab shows what changed per
engine from that engine's own `UPDATES.md`.

## The four ways

### 1. Lab update check (in the lab, when online)

- The lab compares the installed engine version against the published one.
- No auto-update, no polling: the check runs when the user asks.
- On update, the lab shows the per-engine changes window (the new engine's
  `UPDATES.md` entries since the installed version), installs the new
  binary into the kept-engines store, and re-resolves every saved launcher
  of that arch against it.
- Needs: network for the check/download only. Running never needs network.

### 2. Manual download (zip or folder, offline-friendly)

- Download a release zip (or pick an unpacked folder) anywhere, then hand
  it to the lab (Settings `U`, or drag onto the update page).
- A ready engine binary (`hyper.exe`/`hyper`) installs as-is; a source
  tree overwrites code files in place and leaves user state alone.
- Archive entries that escape the folder are refused by name before a
  byte is written.
- Needs: nothing beyond the file. No network, no build, no git.

### 3. Git pull + build (developers, offline after first clone)

- `git pull` in the clone, then build in the lab (Build page) or by hand.
  The first configure fetches third-party sources once; after that, builds
  and runs are fully offline when the toolchain (CUDA toolkit, MSVC/GCC,
  CMake, Python) is present.
- The lab's repo-update path inspects the clone, fast-forwards the pull,
  and reads the new binaries' `--defaults` so preset rows re-resolve
  before the first start.

### 4. Build from source / install a built engine file (fully offline)

- Build with the tools on the machine (`docs/BUILD.md`); install the built
  `hyper.exe` from the lab (Settings `U`) or build from a source folder
  (`F`).
- The engine identifies itself by `version + lane`; the store keeps up to
  three built engines and rolls back by pointing `current.json` at the
  previous one.

## What every update guarantees

- **Preferences survive (never reset, byte-for-byte):** model file and
  tokenizer, context (131072 shipped), KV format, quant, vision, threads
  and pin, runner count, sampling, port, display name, RAM margin. These
  are the user's machine choices; no release touches them.
- **User-set flags are never changed:** window, tail-skip, expert arms,
  speed env rows — whatever the user saved stays byte-for-byte, even when
  the new engine's default differs. The user may know what they are doing
  and a saved flag may be giving a real boost. On update the resolver only
  *adds* core preset flags the launcher lacks (at the new engine's
  `--defaults`, logged by name) and *removes* flags the new engine no
  longer lists (logged by name). No existing launcher gets the full
  standard preset; that is only for a brand-new launcher.
- **Flags resolve:** the new binary's `--help` is probed; flags it does not
  list are dropped with a named note, declared renames are mapped, env
  names it does not list are dropped the same way. An engine that cannot
  answer changes nothing.
- **Presets come from the engine:** `--defaults` on the new binary is the
  preset source of truth; speed arms reset to its values and the reset is
  shown. User common values carry over.
- **Changes are shown:** per engine, from its shipped `UPDATES.md`, during
  install/update — flag added/renamed/removed and default changes, old
  value → new value.
- **Rollback exists:** up to three engines kept; switching back re-resolves
  launchers against the older binary the same way.

## Running and building offline

- Running needs no network, ever: model files, tokenizer packs and engine
  binaries are local.
- Building needs no network after the first fetch of the pinned
  third-party checkout, provided CUDA + C++ tools + CMake + Python are
  installed. The lab's first-run setup installs what is missing when
  online; offline it reports the missing item by name.

## The simulation contract

`test_update_resolve_simulation.py` replays 400 seeded old-launcher vs
new-engine cases every run and asserts the guarantees above: preferences
byte-identical, known flags kept, unknown dropped and named, resolution
idempotent, never an exception. A change that breaks the contract fails
that test first.
