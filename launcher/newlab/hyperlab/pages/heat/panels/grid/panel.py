"""The heat field: one Static holding the whole grid and its detail column."""

from __future__ import annotations

from textual.widgets import Static
from rich.text import Text

from hyperlab.tokens import palette
from ...model import GLYPHS, top_experts
from hyperlab.services.heat_profile import ExpertProfile, Feed


GLYPH_STEPS = len(GLYPHS) - 1
TINTS = ("heat-2", "heat-4", "heat-6")
DETAIL_WIDTH = 34
GUTTER = 7


class HeatGridPanel(Static):
    """One widget, one Text.  A cell is a character, never a widget."""

    DEFAULT_CSS = """
    HeatGridPanel {
        width: 1fr;
        height: 1fr;
        padding: 0;
        /* The field is clipped to its box; content never changes the box. */
        overflow: hidden;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("", **kwargs)
        self.feed: Feed | None = None
        self.cursor_layer = 0
        self.expert = 0
        # Not ``loading``: that name is a Textual reactive that paints a
        # spinner over the widget.  This page has its own loading text.
        self._is_loading = True
        self.visible_layers = 1
        self._last_size: tuple[int, int] | None = None

    def show(self, feed: Feed, layer: int, expert: int) -> None:
        self.feed = feed
        self.cursor_layer = int(layer)
        self.expert = int(expert)
        self._is_loading = False
        self._paint()

    def show_loading(self) -> None:
        self._is_loading = True
        self._paint()

    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event
        # Update only when the box actually changed.  A repaint that also
        # resizes would ping-pong forever and block the message pump.
        size = (int(event.size.width), int(event.size.height))
        if size == self._last_size:
            return
        self._last_size = size
        self._paint()

    def _width(self) -> int:
        try:
            return max(20, int(self.content_size.width) or 80)
        except Exception:  # noqa: BLE001 - not mounted
            return 80

    def _height(self) -> int:
        try:
            return max(8, int(self.content_size.height) or 24)
        except Exception:  # noqa: BLE001 - not mounted
            return 24

    def _theme_name(self) -> str:
        try:
            return str(self.app.theme)
        except Exception:  # noqa: BLE001 - a detached panel still paints
            return palette.DEFAULT_THEME

    def _paint(self) -> None:
        try:
            self.update(self.build_text())
        except Exception:  # noqa: BLE001 - not mounted yet
            pass

    # --- text ----------------------------------------------------------
    def build_text(self, width: int | None = None, height: int | None = None) -> Text:
        room = max(20, width or self._width())
        rows = max(8, height or self._height())
        theme = self._theme_name()
        feed = self.feed
        out: list[Text] = []
        if self._is_loading or feed is None:
            out.append(_text("  Reading expert profiles...", theme, "muted"))
            out.append(_text("  The map opens when the pack is read.", theme, "dim"))
            return Text("\n").join(out)
        profile = feed.profile
        title = feed.title or "model"
        badge = _badge(feed, theme)
        badge_room = len(badge.plain) + 2 if badge is not None else 0
        title_room = max(4, room - 2 - badge_room)
        title = title if len(title) <= title_room else title[: max(1, title_room - 1)] + "\u2026"
        head = Text("  " + title, style=_role(theme, "text"))
        if badge is not None:
            head.append("  ")
            head.append_text(badge)
        out.append(head)

        if profile.dense:
            out.append(_text("  This model has no expert routing (dense).", theme, "text"))
            out.append(
                _text(
                    "  There is no expert grid to map; h/l picks another model.",
                    theme,
                    "dim",
                )
            )
            return Text("\n").join(out)

        if not profile.has_data:
            out.append(_text("  No expert profile yet.", theme, "text"))
            reason = profile.error or feed.note or "no profile rows"
            out.append(_text("  " + reason, theme, "muted"))
            out.append(
                _text(
                    "  Run a model from Launchers; the engine writes the profile when it unloads. r rechecks.",
                    theme,
                    "dim",
                )
            )
            return Text("\n").join(out)

        out.append(_shape_line(profile, feed, theme))
        if feed.note:
            out.append(
                _text(
                    "  " + _clip(feed.note, room - 2),
                    theme,
                    "muted" if not feed.stale else "warn",
                )
            )

        wide = room >= 110
        detail = self._detail(profile, feed, theme, wide)
        if wide:
            grid_rows = max(1, rows - len(out) - 1)
        else:
            grid_rows = max(1, rows - len(out) - len(detail) - 2)
        grid = self._grid(profile, theme, room, grid_rows, wide)
        if wide:
            for index in range(max(len(grid), len(detail))):
                left = grid[index] if index < len(grid) else Text("")
                right = detail[index] if index < len(detail) else Text("")
                line = Text()
                line.append_text(left)
                left_width = _visible(left)
                if left_width < room - DETAIL_WIDTH - 1:
                    line.append(" " * (room - DETAIL_WIDTH - 1 - left_width))
                line.append_text(right)
                out.append(line)
        else:
            out.extend(grid)
            out.append(Text(""))
            out.extend(detail)

        out.append(_legend(profile, feed, theme, room, grid_rows))
        return Text("\n").join(out)

    def _detail(
        self, profile: ExpertProfile, feed: Feed, theme: str, wide: bool
    ) -> list[Text]:
        layer = _clamp(self.cursor_layer, 0, profile.layers - 1)
        expert = _clamp(self.expert, 0, profile.experts - 1)
        hot = profile.hot_at(layer, expert)
        used = profile.used_at(layer, expert)
        out = [
            _text(_clip(f"L{layer} e{expert}", DETAIL_WIDTH), theme, "text", bold=True),
            _text(_clip(f"hot {hot}   used {used}", DETAIL_WIDTH), theme, "muted"),
        ]
        if profile.live:
            where = "in VRAM" if profile.in_vram(layer, expert) else "in RAM"
            out.append(
                _text(
                    _clip(f"{where}   idle {profile.idle_at(layer, expert)} tokens", DETAIL_WIDTH),
                    theme,
                    "muted",
                )
            )
            out.append(
                _text(
                    _clip(
                        f"on card {profile.on_card}/{profile.card_total}   hit {profile.hit}%   "
                        f"swaps {profile.swaps}   {profile.free_mib} MiB free",
                        DETAIL_WIDTH,
                    ),
                    theme,
                    "muted",
                )
            )
        out.append(
            _text(
                _clip(f"layer uses {profile.row_sum[layer]}   peak {profile.peak}", DETAIL_WIDTH),
                theme,
                "muted",
            )
        )
        count = 4 if wide else 3
        ranked = top_experts(profile, layer, count)
        if ranked:
            out.append(_text("top experts", theme, "muted"))
            for index, value in ranked:
                marker = "> " if index == expert else "  "
                out.append(_text(_clip(f"{marker}e{index}  {value}", DETAIL_WIDTH), theme, "text"))
        return out

    def _grid(
        self, profile: ExpertProfile, theme: str, room: int, rows: int, wide: bool
    ) -> list[Text]:
        layers = profile.layers
        experts = profile.experts
        detail = DETAIL_WIDTH + 1 if wide else 0
        columns = max(4, room - GUTTER - detail)
        rows = max(1, rows)
        bucket_l = max(1, -(-layers // rows))
        bucket_e = max(1, -(-experts // columns))
        self.visible_layers = max(1, -(-layers // bucket_l))
        peak = max(1, int(profile.peak or 0))
        accent = _role(theme, "accent")
        field = palette.BACKGROUND

        grid: list[Text] = []
        start = 0
        while start < layers:
            stop = min(layers, start + bucket_l)
            selected_row = start <= self.cursor_layer < stop
            line = Text()
            line.append("> " if selected_row else "  ", style=accent if selected_row else None)
            line.append(f"L{start}".ljust(4), style=_role(theme, "muted"))
            line.append(" ")
            for expert_start in range(0, experts, bucket_e):
                expert_stop = min(experts, expert_start + bucket_e)
                value = 0
                for layer_index in range(start, stop):
                    row = profile.hot[layer_index]
                    for expert_index in range(expert_start, expert_stop):
                        value = max(value, int(row[expert_index]))
                fraction = value / peak
                glyph = GLYPHS[min(GLYPH_STEPS, max(0, int(fraction * GLYPH_STEPS + 0.999)))]
                tint = TINTS[0] if fraction < 0.34 else TINTS[1] if fraction < 0.67 else TINTS[2]
                selected = (
                    expert_start <= self.expert < expert_stop
                    and selected_row
                )
                style = f"bold {accent} on {field}" if selected else f"{_role(theme, tint)} on {field}"
                line.append(glyph, style=style)
            grid.append(line)
            start = stop
        return grid

    def _legend(
        self, profile: ExpertProfile, feed: Feed, theme: str, room: int, rows: int
    ) -> Text:
        line = Text("  ")
        line.append(GLYPHS, style=_role(theme, "text"))
        line.append("  cold to hot", style=_role(theme, "muted"))
        bucket_l = max(1, -(-profile.layers // max(1, rows)))
        columns = max(4, room - GUTTER - (DETAIL_WIDTH + 1 if room >= 110 else 0))
        bucket_e = max(1, -(-profile.experts // columns))
        if bucket_l > 1 or bucket_e > 1:
            suffix = f"   one cell = {bucket_l} layer(s) x {bucket_e} expert(s)"
            if len(line.plain) + len(suffix) <= room:
                line.append(suffix, style=_role(theme, "muted"))
        source = "   live feed" if feed.source == "live" else (
            "   saved profile" if feed.source == "saved" else ""
        )
        if source and len(line.plain) + len(source) <= room:
            line.append(source, style=_role(theme, "muted"))
        return line


def _shape_line(profile: ExpertProfile, feed: Feed, theme: str) -> Text:
    line = Text("  ")
    line.append(
        f"{profile.layers} layers x {profile.experts} experts",
        style=_role(theme, "muted"),
    )
    line.append(f"   {profile.total} uses", style=_role(theme, "muted"))
    if profile.truncated:
        line.append("   ! profile truncated", style=_role(theme, "warn"))
    return line


def _badge(feed: Feed, theme: str) -> Text | None:
    if feed.source == "live":
        return _text(feed.note or "live", theme, "accent", bold=True)
    if feed.source == "saved":
        if feed.stale:
            return _text("! " + (feed.note or "stale"), theme, "warn")
        return _text("saved", theme, "muted")
    return None


def _text(value: str, theme: str, role: str, bold: bool = False) -> Text:
    style = _role(theme, role)
    if bold:
        style = "bold " + style
    return Text(value, style=style)


def _role(theme: str, role: str) -> str:
    return palette.colour(theme, role)


def _visible(text: Text) -> int:
    return len(text.plain)


def _clip(value: str, width: int) -> str:
    value = str(value)
    if width <= 1 or len(value) <= width:
        return value
    return value[: width - 1] + "\u2026"


def _clamp(value: int, low: int, high: int) -> int:
    if high < low:
        return low
    return max(low, min(high, int(value)))


__all__ = ["HeatGridPanel", "GLYPHS"]
