# New lab design

Target: a calm M3 dark surface, not an admin panel. One accent. Two columns.
Text is the interface; colour marks state, never decoration.

## Palette (M3 baseline dark)

| role | hex | where it is used |
| --- | --- | --- |
| primary | #D0BCFF | stats, selected nav text, focus ring, gauge fill |
| on-primary | #381E72 | text on a filled primary control |
| primary-container | #4F378B | selected nav fill, status chip, button fill |
| on-primary-container | #EADDFF | text on primary-container |
| surface | #141218 | window background |
| surface-container | #211F26 | cards, table body, log body |
| surface-container-high | #2B2930 | dialog body, hover row |
| surface-container-highest | #36343B | inactive chip, action chip |
| on-surface | #E6E0E9 | page titles, values |
| on-surface-variant | #CAC4D0 | labels, captions, log text |
| outline | #938F99 | focus ring on tables and logs |
| outline-variant | #49454F | card border, gauge track |
| error | #F2B8B5 | hot gauge, error level, failing chip |
| on-error | #601410 | text on error fill |
| error-container | #8C1D18 | error chip fill |
| on-error-container | #F9DEDC | text on error-container |

Only primary is an accent. Error is semantic, not a second accent.

## Spacing

Scale: 4, 8, 12, 16, 24.

| step | use |
| --- | --- |
| 4 | inside a chip, label to value |
| 8 | row gap, chip gap |
| 12 | card padding, table cell padding |
| 16 | page padding, gap between two cards |
| 24 | section breaks |

The top bar is one row. One blank row follows it. The rail and the page
content start on the same row. Cards sit directly under the page title row;
there is no gap above the first card.

## Components

- Status chip: one line, filled, uppercase. `ENGINE 0.2.0 - sm_86` or `NO BUILD`.
- Big-number stat: tracked label above, bold primary value below.
- Card: surface-container fill, one round outline, 12 px padding. Never nested.
  Two columns are 50 percent each with a 2-column gap.
- List row: label left, value right, one line, no fill.
- Form row: 24-cell tracked label column, value fills the rest.
- Log line: monospace; a leading timestamp is dim, only the level word takes colour.
- Progress bar: 20 cells plus a one-cell end cap. Label and right-aligned readout
  sit on the row above the track. No text inside the bar.
- Nav item: one row tall, glyph plus label, 18 cells inside a 20-cell rail,
  one cell inset. Selected is a primary-container pill with primary text and
  no border. Unselected is on-surface-variant.
- Empty state: one centred sentence, action word in primary. No table header.

## Rules

- At most two card columns, equal width.
- One accent colour: primary. Error only marks a real limit.
- Borders only on cards and action chips. Never nest a card in a card.
- No table for non-tabular data.
- Numbers right-aligned and file sizes in GiB to one decimal.
- Labels uppercase with one space between letters.
- No emoji.
- No all-caps sentences.
- Focus: one visible ring, primary, one cell. No box around a selected nav pill.
- No mouse-only action; every action has a key.
