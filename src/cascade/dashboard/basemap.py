"""The map's background: US state borders shipped with the package, so the map needs no internet.

A tile service would put the demo at the mercy of the room's network, and chapter 09 section 4
promises that only the live panel needs one. The borders are public-domain US Census data; the file
carries its source and licence.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any

from cascade.reporting.palette import rgb

# A step off the page for the land and one more for the borders: the airports carry the colour.
LAND, BORDER = "#f1f0ec", "#d6d4ce"


@lru_cache(maxsize=1)
def states() -> dict[str, Any]:
    """Return the state borders as a GeoJSON feature collection."""
    text = resources.files("cascade.dashboard").joinpath("us_states.json").read_text("utf-8")
    document = json.loads(text)
    return {"type": document["type"], "features": document["features"]}


def layer() -> Any:
    """Return the pydeck layer that draws the borders under everything else."""
    import pydeck as pdk

    return pdk.Layer(
        "GeoJsonLayer",
        data=states(),
        id="states",
        filled=True,
        stroked=True,
        get_fill_color=rgb(LAND),
        get_line_color=rgb(BORDER),
        line_width_min_pixels=1,
        pickable=False,
    )
