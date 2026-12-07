# New lab architecture - modules, tokens, breakpoints

Owner order 2026-12-01. Every page is a folder. Every panel is a folder inside its page. Every
reusable element is a component folder. No file holds two concerns.

## Tree

```
hyperlab/
  app.py                     the HyperLab app: compose, mount, keys, delegate
  shell/
    chrome.py                header, tab bar, run bar, rule, hint bar, toast
    navigation.py            page registry, gearbox, page switching, screens
    lifecycle.py             server sync, adoption, quit, exit, shutdown
    commands.py              global actions, help, notices, page action menu
  tokens/
    palette.py              M3 colour roles, dark and light
    spacing.py              4 8 12 16 24 32, named
    type.py                 title, subtitle, body, caption, stat
    shape.py                radius and border roles
    motion.py               durations and easing names
    breakpoints.py          width and height classes
    theme.py                assembles a Textual theme from the tokens
  components/
    <name>/widget.py        one widget, its DEFAULT_CSS, no page knowledge
    <name>/__init__.py      exports only
  pages/
    <name>/page.py          composition and bindings for that page
    <name>/panels/<panel>/panel.py
  styles/base.tcss          only resets and global rules
```

Rules:

1. A component knows nothing about a page. It takes data through its constructor or `update()`.
2. A panel knows its page's data layer, never another page's.
3. `app.py` never draws a panel. It mounts a page, and the shell owners under `shell/` hold the
   chrome, navigation, lifecycle and command concerns. Stop is one key everywhere: `x`.
4. No literal colour, spacing or size outside `tokens/`. A test fails on a hex value in a page or
   component.
5. Every widget has a stable `id` and a class that names its role (`-card`, `-stat`, `-chip`).
6. Page folders are `snake_case`; component folders are `snake_case`; classes are `PascalCase`.

## Components (first set)

`nav_item`, `status_chip`, `stat`, `card`, `panel`, `section_label`, `action_chip`, `meter`,
`list_row`, `form_row`, `empty_state`, `dialog`, `log_line`, `toolbar`.

Each is one file. A component that grows past ~150 lines splits.

## Tokens

Colour, spacing, type, shape and motion are defined in `DESIGN_SYSTEM.md`. That file is the source
of truth for values; this file only says where they live in code (`tokens/`).

## Breakpoints

Width classes, from the terminal's columns:

| class | columns | layout |
| --- | --- | --- |
| compact | under 100 | rail collapses to glyphs, 1 column of panels |
| regular | 100 to 159 | rail 20, 2 columns |
| wide | 160 to 219 | rail 22, 3 columns |
| ultra | 220 and up | rail 24, 4 columns, wider gutters |

Height classes: `short` under 30 rows (drop captions, one-line panels), `normal` 30 to 59,
`tall` 60 and up (show secondary panels).

Rules:

1. Minimum supported size is 80x24. Below that the app shows one message, not a broken layout.
2. A panel never scrolls horizontally. Long values shorten in the middle.
3. The rail never disappears; it becomes glyph-only under 100 columns.
4. At 4K and ultrawide the layout grows in panels per row, not in font size. The terminal owns the
   font.
5. Every page renders at 80x24, 100x30, 120x36, 160x50, 240x70, 320x90, and every combination is
   a test.

## Performance

1. Resize handling is debounced; a resize does not rebuild pages.
2. A page reloads its data on mount, on an explicit key, and on a timer only while it is visible.
3. Lists use `DataTable`; logs keep at most 500 lines in the widget.
4. No periodic timer under 1 s unless the page is the visible one and the data is a sensor.
5. A page that takes more than 50 ms to build its first frame is a defect.

## Tests

- `test_structure.py`: every page has `page.py`; every panel sits under a page; every component is a
  folder; no page imports another page.
- `test_tokens.py`: no hex colour and no magic spacing outside `tokens/`.
- `test_responsive.py`: each page renders at the seven sizes above without exception, overflow or
  horizontal scroll; the expected column count per width class matches.
- `test_no_hardcoded_branding.py`: strings such as the product name come from one module.
