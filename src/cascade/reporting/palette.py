"""One visual system for report figures and the dashboard: surfaces, ink and the blue ramps.

Values are steps of the reference palette of the dataviz method (sequential blue ramp, recessive
greys). Kept in a module with no imports, so the dashboard image can use the same colours as the
report figures without loading the reporting code.
"""

from __future__ import annotations

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES_BLUE = "#2a78d6"
# Ordinal blue steps 250, 400, 550, 700 of the reference ramp: the lightest still clears 2:1 on the
# surface (2.06:1), and darker means worse flying weather.
FLTCAT_COLORS = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
FLTCAT_NAMES = ("VFR", "MVFR", "IFR", "LIFR")
MISSING = "#b9b8b3"  # no state: a neutral grey, never a ramp step
# One colour per leg of an aircraft's day, in this order and never cycled: the method's categorical
# hues, darker than in the report's charts because a leg is a 2 px line or outline. Neighbours stay
# apart for colour-blind readers (checked); legs beyond the list are grey.
LEG_COLORS = ("#2a78d6", "#f47230", "#00a184", "#c98a00", "#d6558f", "#008a17", "#6a4ce2")


def rgb(hex_colour: str) -> list[int]:
    """Return ``[r, g, b]`` for a ``#rrggbb`` colour, the form pydeck takes."""
    value = hex_colour.lstrip("#")
    return [int(value[i : i + 2], 16) for i in (0, 2, 4)]
