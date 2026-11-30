"""Material Design 3 dark tokens for the new lab.

Colours follow the baseline M3 dark scheme.  Spacing is a 4 px scale and the
type scale has four roles.  Every page imports these constants and the shared
CSS block below.
"""

# --- M3 dark colour roles -------------------------------------------------
PRIMARY = "#D0BCFF"
ON_PRIMARY = "#381E72"
PRIMARY_CONTAINER = "#4F378B"
ON_PRIMARY_CONTAINER = "#EADDFF"
SURFACE = "#141218"
SURFACE_CONTAINER = "#211F26"
SURFACE_CONTAINER_HIGH = "#2B2930"
SURFACE_CONTAINER_HIGHEST = "#36343B"
ON_SURFACE = "#E6E0E9"
ON_SURFACE_VARIANT = "#CAC4D0"
OUTLINE = "#938F99"
OUTLINE_VARIANT = "#49454F"
ERROR = "#F2B8B5"
ON_ERROR = "#601410"
ERROR_CONTAINER = "#8C1D18"
ON_ERROR_CONTAINER = "#F9DEDC"

# Semantic aliases used by the gauge and status chips.
OK = PRIMARY
HOT = ERROR

# --- spacing scale --------------------------------------------------------
SPACE_1 = 4
SPACE_2 = 8
SPACE_3 = 12
SPACE_4 = 16
SPACE_6 = 24

# --- type scale -----------------------------------------------------------
TYPE_TITLE = 20
TYPE_SUBTITLE = 16
TYPE_BODY = 14
TYPE_CAPTION = 12


def tracked(label: str) -> str:
    """Uppercase a label with one space between letters."""
    return " ".join(label.upper())

# --- shared Textual CSS ---------------------------------------------------
# Textual owns every border and every box-drawing character.  Pages only
# place widgets.
TEXTUAL_CSS = """
$primary: #D0BCFF;
$on-primary: #381E72;
$primary-container: #4F378B;
$on-primary-container: #EADDFF;
$surface: #141218;
$surface-container: #211F26;
$surface-container-high: #2B2930;
$surface-container-highest: #36343B;
$on-surface: #E6E0E9;
$on-surface-variant: #CAC4D0;
$outline: #938F99;
$outline-variant: #49454F;
$error: #F2B8B5;
$on-error: #601410;
$error-container: #8C1D18;
$on-error-container: #F9DEDC;

Screen {
    background: $surface;
    color: $on-surface;
}

#root {
    height: 1fr;
}

/* --- top bar ------------------------------------------------------------ */
#topbar {
    height: 1;
    padding: 0 1;
    background: $surface;
}

#product {
    width: 1fr;
    text-style: bold;
    color: $on-surface;
    content-align: left middle;
}

#build-chip {
    width: auto;
    height: 1;
    padding: 0 1;
    background: $primary-container;
    color: $on-primary-container;
    text-style: bold;
}

#build-chip.-none {
    background: $surface-container-high;
    color: $on-surface-variant;
}

/* --- navigation rail ---------------------------------------------------- */
#nav {
    width: 20;
    height: 1fr;
    background: $surface-container;
    padding: 0;
}

.nav-item {
    height: 1;
    width: 18;
    margin: 0 1;
    padding: 0;
    content-align: left middle;
    color: $on-surface-variant;
}

.nav-item:hover {
    background: $surface-container-high;
}

.nav-item.-active {
    background: $primary-container;
    color: $primary;
    text-style: bold;
}

.nav-item:focus {
    background: $surface-container-high;
}

.nav-item.-active:focus {
    background: $primary-container;
}

#nav-hint {
    dock: bottom;
    padding: 0 1 1 2;
    color: $on-surface-variant;
}

/* --- page host ---------------------------------------------------------- */
#body {
    height: 1fr;
    margin-top: 1;
}

#page-host {
    width: 1fr;
    height: 1fr;
    padding: 0 2;
    overflow-y: auto;
}

.page {
    width: 1fr;
    height: 1fr;
}

.page-head {
    height: 1;
}

.page-head .title {
    width: auto;
    margin-right: 2;
}

.page-head .subtitle {
    width: 1fr;
    content-align: left middle;
}

.title {
    text-style: bold;
    color: $on-surface;
}

.subtitle {
    color: $on-surface-variant;
}

.body {
    color: $on-surface;
}

.caption {
    color: $on-surface-variant;
}

/* --- two-column card grid: never more than two columns ------------------ */
.card-grid {
    layout: grid;
    grid-size: 2;
    grid-columns: 1fr 1fr;
    grid-rows: auto;
    grid-gutter: 1 2;
    height: auto;
}

.card-grid.-fill {
    height: 1fr;
    grid-rows: 1fr;
}

.card {
    background: $surface-container;
    border: round $outline-variant;
    padding: 1 2;
    height: auto;
}

.card.-fill {
    height: 1fr;
}

.card-title {
    color: $on-surface-variant;
    margin-bottom: 1;
}

/* --- big-number stat ---------------------------------------------------- */
.stat {
    height: auto;
}

.stat-grid {
    layout: grid;
    grid-size: 2;
    grid-gutter: 1 2;
    height: auto;
}

.rows-one {
    height: auto;
}

.strips {
    height: 1;
    margin-top: 1;
}

.strips .caption {
    width: auto;
    margin-right: 3;
}

.note {
    margin-top: 2;
}

.stat-label {
    color: $on-surface-variant;
}

.stat-value {
    text-style: bold;
    color: $primary;
}

.stat-hero {
    text-style: bold;
    color: $primary;
}

.stat-unit {
    color: $on-surface-variant;
}

/* --- status chip -------------------------------------------------------- */
.chip {
    width: auto;
    height: 1;
    padding: 0 1;
    background: $primary-container;
    color: $on-primary-container;
    text-style: bold;
}

.chip.-ok {
    background: $primary-container;
    color: $on-primary-container;
}

.chip.-off {
    background: $surface-container-highest;
    color: $on-surface-variant;
}

.chip.-error {
    background: $error-container;
    color: $on-error-container;
}

/* --- action chips (labels only; no action runs) ------------------------- */
.action-row {
    height: 3;
    margin-top: 1;
}

.action-chip {
    width: auto;
    height: 3;
    padding: 0 2;
    margin-right: 1;
    text-style: bold;
    content-align: center middle;
}

.action-chip.-filled {
    background: $primary-container;
    color: $on-primary-container;
    border: round $primary-container;
}

.action-chip.-outlined {
    background: $surface;
    border: round $primary;
    color: $primary;
}

.action-note {
    height: 1;
    color: $on-surface-variant;
}

/* --- list / form rows --------------------------------------------------- */
.row-label {
    color: $on-surface-variant;
}

.row-value {
    color: $on-surface;
}

.form {
    height: auto;
}

.form-row {
    height: 1;
}

.form-row .row-label {
    width: 24;
    color: $on-surface-variant;
}

.form-row .row-value {
    width: 1fr;
    color: $on-surface;
}

/* --- empty state -------------------------------------------------------- */
.empty-wrap {
    height: 1fr;
    align: center middle;
}

.empty-state {
    width: 60;
    height: auto;
    padding: 1 2;
    background: $surface-container;
    color: $on-surface-variant;
    text-align: center;
}

/* --- gauges ------------------------------------------------------------- */
.gauge {
    height: auto;
    margin-bottom: 1;
}

.gauge-head {
    height: 1;
}

.gauge-label {
    width: 1fr;
    color: $on-surface-variant;
}

.gauge-readout {
    width: auto;
    text-align: right;
    color: $on-surface;
    text-style: bold;
}

.gauge-track {
    width: 20;
    height: 1;
}

.gauge-ok {
    color: $primary;
}

.gauge-hot {
    color: $error;
}

.gauge-empty {
    color: $outline-variant;
}

/* --- logs --------------------------------------------------------------- */
RichLog {
    height: 1fr;
    min-height: 8;
    background: $surface-container;
    padding: 0 1;
}

/* --- data table --------------------------------------------------------- */
DataTable {
    height: auto;
    max-height: 20;
    background: $surface-container;
}

DataTable > .datatable--header {
    background: $surface-container-high;
    color: $on-surface;
    text-style: bold;
}

DataTable > .datatable--cursor {
    background: $primary-container;
    color: $on-primary-container;
}

/* --- focus ring: one ring, primary, one cell ---------------------------- */
Button:focus {
    outline: $primary;
}

DataTable:focus,
RichLog:focus {
    border: round $primary;
}

/* --- modals ------------------------------------------------------------- */
ModalScreen {
    align: center middle;
    background: $surface 80%;
}

.dialog {
    width: 60;
    height: auto;
    max-height: 24;
    background: $surface-container-high;
    border: round $primary;
    padding: 2 3;
}

.dialog .title {
    color: $primary;
}

.dialog-buttons {
    height: auto;
    margin-top: 1;
}

Button {
    margin-right: 2;
    background: $primary-container;
    color: $on-primary-container;
    border: round $primary;
}

Button:hover {
    background: $primary;
    color: $on-primary;
}
"""
