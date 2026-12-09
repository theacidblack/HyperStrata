# newlab - developer page

This is the Python lab: a Textual app in `hyperlab/`. The user page is
[../README.md](../README.md). The visual rules are in [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md) and the
module rules are in [ARCHITECTURE.md](ARCHITECTURE.md). If this page and those disagree, those win.

## Run it

```sh
python -m hyperlab
```

Use Python 3.11 or newer. Install `requirements.txt` first. The `newlab.bat`, `newlab.sh` and
`newlab.command` files create a venv outside the repository and then run the same module.
On macOS, double-click `dev/hyper_lab.command`; it hands over to `launcher/newlab.command`. The
Linux entry is `dev/hyper_lab.sh`.

Windows and Linux run the lab and build the engine; macOS runs the lab and cannot build the
engine (no CUDA), and the lab says so in one sentence. The platform branches are tested on
either host by injecting it, and a real Linux UI run belongs to the release gate where a Linux
machine is available.

## Tests

```sh
python -m pytest tests -q
```

The suite includes the structure, token, responsive and branding checks, plus one test file per
page, service and task. A page change is done when its render test passes at every supported size.

## Module tree

```
hyperlab/
  __main__.py              starts the app
  app.py                   the HyperLab app: compose, mount, keys, delegate
  shell/                   one owner per concern: chrome, navigation, lifecycle, commands
  keymap.py                the one key map: bindings, hints and help rows
  termtheme.py             the boot probe: is the terminal background light?
  catalog.py               read-only data layer: paths, models, build, settings, logs
  plan.py                  the build plan and the host probe
  actions.py               the small result type pages return
  tokens/                  colour, spacing, type, shape, motion, breakpoints, theme
  components/<name>/       one widget and its DEFAULT_CSS
  services/                build, server, models, engines, presets, sensors, run config
  pages/<name>/page.py     composition and bindings for that page
  pages/<name>/panels/<panel>/panel.py
  styles/base.tcss         resets and global rules only
tests/                     pytest suite and fixtures
```

Rules:

1. A component knows nothing about a page. Data goes in, an event goes out.
2. A panel knows its own page's data layer, never another page's.
3. `app.py` never draws a panel. It mounts a page.
4. No page imports another page.

## Add a page

1. Make `pages/<name>/page.py` with a class that extends `LabPage` and sets `PAGE_NAME` and
   `BINDINGS = keymap.page_bindings("<name>")`.
2. Export the class from `pages/__init__.py`.
3. Add a row to `_PAGE_ORDER` in `hyperlab/shell/navigation.py`: key, glyph, name, module, class,
   optional. Settings is separate and stays pinned last.
4. Add the key rows to `SCREEN_KEYS` and the title to `SCREEN_TITLES` in `keymap.py`. A page never
   binds a key in `RESERVED_APP_KEYS`; the one documented exception is listed in `SOFT_SHADOWS`.
5. Add `tests/test_<name>_page.py` and include the page in the structure and responsive tests.

## Add a panel

1. Make `pages/<page>/panels/<panel>/panel.py` with its widget, `DEFAULT_CSS` and `__init__.py`
   that exports it.
2. Mount it in the page's `compose()`.
3. Give it a stable `id` and a class that names its role (`-card`, `-stat`, `-chip`).
4. A panel past about 150 lines splits.

## Tokens rule

No literal colour, spacing, radius or size outside `tokens/`. Use the CSS variables the theme
publishes (`$primary`, `$space-2`, `$surface-container`) and the Python tokens for anything the
layout cannot express. A test fails on a hex value in a page or a component. Colour is a role,
never a value in a screen.

## Render laws

1. Every page renders at 80x24, 100x30, 120x36, 160x50, 240x70 and 320x90.
2. Below 80x24 the app shows one centred message, not a broken layout.
3. Width classes: `compact` under 100 columns (glyph rail, one column), `regular` 100-159,
   `wide` 160-219, `ultra` 220 and up.
4. No horizontal scrolling. A long value shortens in the middle.
5. A page has one title. A label sits above or left of its value, never both.
6. A state has a word as well as a colour. A disabled action is a word plus a dim colour.
7. A destructive action opens a dialog that defaults to Cancel.
8. Every key is in the help screen and has a test.
9. A page reloads on mount, on `r`, and on a timer only while it is visible.
10. A page that takes more than 50 ms to build its first frame is a defect.

## Where the design lives

- Values, roles, components, layout, voice and test rules: [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md).
- Folders, breakpoints and performance rules: [ARCHITECTURE.md](ARCHITECTURE.md).
- The same values in code: `hyperlab/tokens/`.

`DESIGN.md` is superseded and holds no rules.
