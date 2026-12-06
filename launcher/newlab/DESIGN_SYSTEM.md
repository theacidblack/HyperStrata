# Design system - source of truth

This file defines the lab's visual language and the rules every screen follows. If a screen and
this file disagree, the screen is wrong. Code structure lives in `ARCHITECTURE.md`; this file owns
tokens, components, layout and behaviour.

Units are terminal cells. There are no pixels, no font sizes and no images.

## 1. Colour tokens

Colour is a role, never a value in a screen. The four presets and their values live in
`hyperlab/tokens/palette.py`; the role table below describes the roles they fill. Only the accent
differs between presets (Space Sand, Acid Green, Blue Violet, Orange); text levels, rules and status
roles are shared.

### hyper-dark (default)

| role | value | use |
| --- | --- | --- |
| `primary` | `#D0BCFF` | selection, focus, key numbers, links |
| `on_primary` | `#381E72` | text on a primary fill |
| `primary_container` | `#4F378B` | selected row fill, chips |
| `on_primary_container` | `#EADDFF` | text on that fill |
| `surface` | `#141218` | app background |
| `surface_container` | `#211F26` | panels and cards |
| `surface_container_high` | `#2B2930` | raised card, dialog |
| `on_surface` | `#E6E0E9` | primary text |
| `on_surface_variant` | `#CAC4D0` | captions, labels, secondary text |
| `outline` | `#938F99` | card borders, dividers |
| `outline_variant` | `#49454F` | subtle dividers |
| `error` | `#F2B8B5` | failures, refusals |
| `on_error` | `#601410` | text on an error fill |
| `success` | `#A6D89A` | ready, healthy |
| `warning` | `#F5D48A` | slow path, unproven |

### hyper-light

| role | value |
| --- | --- |
| `primary` | `#6750A4` |
| `on_primary` | `#FFFFFF` |
| `primary_container` | `#EADDFF` |
| `on_primary_container` | `#21005D` |
| `surface` | `#FEF7FF` |
| `surface_container` | `#F3EDF7` |
| `surface_container_high` | `#ECE6F0` |
| `on_surface` | `#1D1B20` |
| `on_surface_variant` | `#49454F` |
| `outline` | `#79747E` |
| `outline_variant` | `#CAC4D0` |
| `error` | `#B3261E` |
| `on_error` | `#FFFFFF` |
| `success` | `#2E6B2B` |
| `warning` | `#7A5900` |

### hyper-contrast

Same roles as dark, with `surface` `#000000`, `on_surface` `#FFFFFF`,
`on_surface_variant` `#FFFFFF`, `outline` `#FFFFFF`, `primary` `#FFFFFF`,
`primary_container` `#FFFFFF` and `on_primary_container` `#000000`.

Rules:

1. Body text contrast is at least 4.5:1. Large text and borders at least 3:1. On the dark
   ramp `dim` is `#757575` and `rule` is `#5A6068`; on the light ramp `dim` is `#6E6E6E` and
   `rule` is `#8A9096`. A grey that fails this is a defect, not a mood.
2. Colour never carries meaning alone. A state also has a word: `READY`, `FAILED`, `NOT MEASURED`.
3. One accent per screen. The accent is accent text on the current tab, never a painted band:
   the selected row and the current tab carry the accent, nothing else. The dark Blue Violet
   accent is `#B388FF` so it reads as body text on black.
4. An error chip is a fill: its text is `on-error`, the field colour, not the body text colour.

### Terminal background

The window never paints: `App` and `Screen` use `ansi_default`, the terminal's own
background, so the host editor theme (Zed, Windows Terminal, a Linux terminal) shows
through. `transparent` is not enough: Textual's Rich bridge renders a zero-alpha
background as black.

Two text ramps exist, chosen once at boot. `termtheme.light_mode()` asks the terminal
for its background (OSC 11, with `COLORFGBG` and `HYPERLAB_TERMINAL=light|dark` as
fallbacks) and the palette picks the dark ramp (light text) on a dark host, or the
light ramp (dark text) on a white or pale host. A silent terminal keeps the dark
ramp. Raised panels own a fill (`surface-container-high`): black in the dark ramp,
white in the light one.

## 2. Spacing tokens

| token | cells | use |
| --- | --- | --- |
| `space-0` | 0 | flush |
| `space-1` | 1 | inside a row, chip padding |
| `space-2` | 2 | card padding, gutter |
| `space-3` | 3 | between cards |
| `space-4` | 4 | between sections |
| `space-6` | 6 | before a new page block |

Rules:

1. Gutters between panels are 2 cells. Never 0, never 3.
2. Card padding is 2 cells horizontally, 1 cell vertically.
3. One blank row between cards, two before the first block.
4. No screen packs two unrelated blocks without a blank row.

## 3. Type tokens

Terminal type is weight, colour and tracking. No font sizes.

| token | shape | use |
| --- | --- | --- |
| `display` | bold, on-surface, digits right-aligned | a single hero number or state |
| `stat` | bold, 1 row | lane, VRAM, context, KV |
| `title` | bold, on-surface | page and panel title |
| `subtitle` | normal, on-surface-variant | one line under a title |
| `body` | normal, on-surface | content |
| `caption` | dim, on-surface-variant | units, timestamps, counts |
| `label` | uppercase, one space between letters, dim | field and section labels |

Rules:

1. A page has exactly one `title`.
2. Labels sit above or left of their value, never both.
3. Numbers use one decimal at most. Units sit in `caption`.
4. No sentence in all caps. Only labels are tracked.

## 4. Shape and elevation

| token | value | use |
| --- | --- | --- |
| `shape-none` | no border | top bar, rail items |
| `shape-soft` | rounded border | cards, panels |
| `shape-hard` | heavy border | dialogs only |
| `shape-pill` | rounded fill | selection, chips |

Elevation is border and fill, not shadow: `surface` under `surface_container` under
`surface_container_high`. Maximum two levels on one screen. Never a card inside a card.

## 5. Components

Each is one widget, one file, with its own CSS.

| component | anatomy | states |
| --- | --- | --- |
| `nav_item` | glyph, label | normal, hover, selected (pill fill) |
| `status_chip` | word, optional dot | ok, warn, error, neutral |
| `stat` | caption, value, unit | value, empty (`--`) |
| `card` | label, body, optional footer | normal, empty, error |
| `panel` | title, subtitle, body, actions | normal, loading, empty, error |
| `section_label` | tracked label | - |
| `action_chip` | verb | normal, primary, disabled |
| `meter` | label, value, 20-cell track | value, empty, warning, error |
| `list_row` | lead, title, meta, trailing | normal, selected, disabled |
| `form_row` | label, value, hint | normal, editable, read-only, invalid |
| `empty_state` | one sentence, one action word | - |
| `dialog` | title, body, two actions | confirm, destructive |
| `log_line` | time, level, text | info, warn, error |
| `toolbar` | chips, right-aligned hint | - |

Rules:

1. A component never queries another component. Data comes in, an event goes out.
2. Disabled is a word plus dim colour, never only a colour.
3. A destructive action always opens `dialog`, defaulting to Cancel.
4. Empty states say what to do next in one sentence.

## 6. Layout and breakpoints

| class | columns | rail | panels per row | gutters |
| --- | --- | --- | --- | --- |
| `compact` | < 100 | 4, glyphs only | 1 | 1 |
| `regular` | 100-159 | 20 | 2 | 2 |
| `wide` | 160-219 | 22 | 3 | 2 |
| `ultra` | >= 220 | 24 | 4 | 2 |

Height: `short` < 30 rows (one-line panels, no subtitles, footer 2 rows), `normal` 30-59 (footer
4 rows), `tall` >= 60 (secondary panels visible, footer 6 rows). `breakpoints.footer_rows` owns
the number. When the page's key list does not fit those rows the last row ends with `+N in ?`;
`?` lists every key, so nothing is silently dropped.

Rules:

1. Minimum size is 80x24. Below it, one centred message.
2. No horizontal scrolling. Long values shorten in the middle.
3. The page title and the first panel start on the same row as the rail's first item.
4. At 4K or ultrawide, add columns, not font size.

## 7. Motion

No decorative animation in the terminal. Allowed: Textual's screen transitions and a 120 ms
highlight on a changed value. A sensor updates at most once a second on the visible page.

## 8. Voice

Plain words, sentence case. Say what changed and what to do. No exclamation marks, no emoji, no
marketing. A refusal names the value, the limit and the fix.

## 9. Testing

1. Every page renders at 80x24, 100x30, 120x36, 160x48, 200x50 (`tokens/breakpoints.SIZES`).
2. Every state above has a render test: empty, loading, error, disabled.
3. No hex colour or spacing number outside `tokens/`; a test fails on one.
4. Every key is listed in the help dialog and asserted by a test.

## 10. Current status

The system is defined and enforced by tests: tokens, components, breakpoints, one key map and the
177-row help list. A screen is still being ported wherever its actions are incomplete; the UX audit
of 2026-12-02 lists what is left in the workspace backlog.
