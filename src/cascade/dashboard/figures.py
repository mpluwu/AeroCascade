"""The dashboard's two drawings: the network map and one aircraft's day (chapter 09 section 1).

Both take plain frames and return a pydeck deck or a Plotly figure, so they can be checked without
a browser. A leg keeps one colour in both panels of the rotation figure, taken in fixed order from
a palette whose neighbours stay apart for colour-blind readers.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from cascade.dashboard import basemap
from cascade.dashboard.wording import percent, trigger_text
from cascade.reporting.palette import (
    GRID,
    LEG_COLORS,
    MISSING,
    SERIES_BLUE,
    TEXT,
    TEXT_SECONDARY,
    rgb,
)

PAGE = "#ffffff"  # the page behind both drawings: rings, halos and hollow blocks take its colour

# --- Network map ---------------------------------------------------------------------------------

MAP_HEIGHT = 470
MARKER_COLUMNS = ["airport", "name", "lat", "lon", "radius", "colour", "weather", "traffic"]


def network_map(frame: pd.DataFrame) -> Any:
    """Airports over the state borders: size is departures soon, colour is flight category.

    Sizes are in pixels, so an airport stays readable at any zoom, and small airports are drawn
    last, so a hub never hides its neighbour. Hubs carry their code; the rest have it on hover.
    """
    import pydeck as pdk

    airports = frame.dropna(subset=["lat", "lon"]).sort_values("radius", ascending=False)
    hubs = airports[airports["is_hub"]]
    circles = pdk.Layer(
        "ScatterplotLayer",
        data=airports[MARKER_COLUMNS],
        id="airports",
        get_position=["lon", "lat"],
        get_radius="radius",
        radius_units='"pixels"',
        get_fill_color="colour",
        get_line_color=rgb(PAGE),
        get_line_width=1.5,
        line_width_units='"pixels"',
        stroked=True,
        pickable=True,
        auto_highlight=True,
    )
    codes = pdk.Layer(
        "TextLayer",
        data=hubs.assign(offset=[[0, -radius - 9] for radius in hubs["radius"]])[
            ["airport", "lat", "lon", "offset"]
        ],
        id="hub-codes",
        get_position=["lon", "lat"],
        get_text="airport",
        get_size=13,
        get_color=rgb(TEXT),
        get_pixel_offset="offset",
        font_weight=700,
        # A halo keeps the code readable where another airport's circle lies behind it.
        font_settings={"sdf": True, "radius": 8, "cutoff": 0.2},
        outline_width=3,
        outline_color=rgb(PAGE),
        pickable=False,
    )
    return pdk.Deck(
        layers=[basemap.layer(), circles, codes],
        initial_view_state=pdk.ViewState(latitude=38.3, longitude=-96.0, zoom=3.14),
        # No provider and no style of our own: only then does Streamlit leave its web tiles out.
        map_provider=None,
        tooltip={
            "html": "<b>{airport}</b> {name}<br>{weather}<br>{traffic}",
            "style": {"backgroundColor": TEXT, "color": PAGE, "fontSize": "13px"},
        },
    )


# --- Rotation ------------------------------------------------------------------------------------


def leg_name(leg: Any) -> str:
    """Return ``UA 462`` from a leg's flight id."""
    _, carrier, number, *_ = str(leg.flight_id).split("_")
    return f"{carrier} {number}"


def projected_departure(leg: Any, now: datetime, minutes: float) -> pd.Timestamp:
    """When a leg that has not left is expected out: schedule plus the delay, never in the past."""
    return max(pd.Timestamp(leg.sched_dep_utc) + timedelta(minutes=minutes), pd.Timestamp(now))


def _bar(start: Any, end: Any, lane: float, width: float, **style: Any) -> Any:
    """One horizontal block on a time axis; Plotly wants its length in milliseconds."""
    import plotly.graph_objects as go

    hover = style.pop("hover")
    return go.Bar(
        base=[pd.Timestamp(start)],
        x=[(pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() * 1000],
        y=[lane],
        width=[width],
        orientation="h",
        showlegend=False,
        hovertemplate=f"{hover}<extra></extra>",
        **style,
    )


def _leg_bars(leg: Any, row: int, colour: str, now: datetime) -> list[Any]:
    """The schedule in grey and, under it, what happened or what is projected."""
    name = f"{leg_name(leg)} {leg.origin}→{leg.dest}"
    schedule = f"{pd.Timestamp(leg.sched_dep_utc):%H:%M}-{pd.Timestamp(leg.sched_arr_utc):%H:%M}"
    bars = [
        _bar(
            leg.sched_dep_utc,
            leg.sched_arr_utc,
            row - 0.2,
            0.2,
            marker={"color": MISSING, "cornerradius": 3},
            hover=f"{name}<br>scheduled {schedule} UTC",
        )
    ]
    block = pd.Timestamp(leg.sched_arr_utc) - pd.Timestamp(leg.sched_dep_utc)
    if not pd.isna(leg.act_out_utc):
        start = pd.Timestamp(leg.act_out_utc)
        bars.append(
            _bar(
                start,
                start + block,
                row + 0.12,
                0.36,
                marker={"color": colour, "cornerradius": 3},
                hover=f"{name}<br>left at {start:%H:%M} UTC, {leg.dep_delay_minutes:.0f} min late",
            )
        )
    elif not leg.cancelled and not pd.isna(leg.p_del15):
        start = projected_departure(leg, now, float(leg.delay_q50_min))
        latest = projected_departure(leg, now, float(leg.delay_q90_min))
        text = f"{name}<br>projected out {start:%H:%M} UTC (q50), by {latest:%H:%M} (q90)"
        outline = {"color": colour, "width": 1.5}
        bars.append(
            _bar(
                start,
                start + block,
                row + 0.12,
                0.36,
                marker={"color": PAGE, "line": outline, "cornerradius": 3},
                hover=text,
            )
        )
        if latest > start:
            bars.append(
                _bar(
                    start + block,
                    latest + block,
                    row + 0.12,
                    0.08,
                    marker={"color": colour, "opacity": 0.45},
                    hover=text,
                )
            )
    return bars


def rotation_figure(legs: pd.DataFrame, history: pd.DataFrame, now: datetime) -> Any:
    """Two panels on one clock: the aircraft's legs, and how each leg's probability moved.

    Read together they show the propagation: when a leg leaves late, the lines of the later legs
    jump at that moment, and their outlined blocks slide away from the grey schedule.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    count = len(legs)
    top = 60 + 46 * count
    figure = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[top, 250]
    )
    names = []
    for row, leg in enumerate(legs.itertuples(index=False)):
        colour = LEG_COLORS[row] if row < len(LEG_COLORS) else MISSING
        names.append(f"{leg_name(leg)}  {leg.origin}→{leg.dest}")
        for bar in _leg_bars(leg, row, colour, now):
            figure.add_trace(bar, row=1, col=1)
        scores = history[history["flight_id"] == leg.flight_id]
        if scores.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=scores["snapshot_time"],
                y=[percent(p) for p in scores["p_del15"]],
                mode="lines+markers",
                name=names[-1],
                line={"width": 2, "color": colour},
                marker={
                    "size": 9,
                    "color": colour,
                    "symbol": [
                        "diamond" if t.startswith("event:") else "circle" for t in scores["trigger"]
                    ],
                    "line": {"color": PAGE, "width": 1.5},
                },
                customdata=[trigger_text(t) for t in scores["trigger"]],
                hovertemplate=f"{names[-1]}<br>%{{x|%H:%M}} UTC: %{{y:.0f}}%"
                "<br>%{customdata}<extra></extra>",
            ),
            row=2,
            col=1,
        )
    figure.add_vline(x=now, line={"color": TEXT_SECONDARY, "dash": "6px,4px", "width": 1.5})
    figure.add_annotation(
        x=now, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
        text=f"sim clock {now:%H:%M}", font={"color": TEXT_SECONDARY, "size": 12},
    )  # fmt: skip
    figure.update_yaxes(
        row=1, col=1, tickvals=list(range(count)), ticktext=names, range=[count - 0.45, -0.55],
        showgrid=False, zeroline=False,
    )  # fmt: skip
    figure.update_yaxes(
        row=2, col=1, range=[-4, 104], tickvals=[0, 25, 50, 75, 100],
        ticktext=["0%", "25%", "50%", "75%", "100%"], title_text="P(delay ≥ 15 min)",
        gridcolor=GRID, zeroline=False,
    )  # fmt: skip
    figure.update_xaxes(type="date", gridcolor=GRID, tickformat="%H:%M\n%d %b")
    figure.update_xaxes(row=2, col=1, title_text="UTC")
    for axes in (figure.update_xaxes, figure.update_yaxes):
        axes(tickfont={"color": TEXT_SECONDARY, "size": 12})
    figure.update_layout(
        height=top + 330,
        barmode="overlay",
        bargap=0,
        margin={"l": 10, "r": 16, "t": 28, "b": 10},
        plot_bgcolor=PAGE,
        paper_bgcolor=PAGE,
        legend={"orientation": "h", "y": -0.16, "x": 0},
    )
    return figure


# --- Model quality -------------------------------------------------------------------------------


def score_bars(scores: dict[str, float]) -> Any:
    """Horizontal bars, best last: every method grey, the served model (the last one) blue."""
    import plotly.graph_objects as go

    names = list(scores)
    figure = go.Figure(
        go.Bar(
            x=list(scores.values()),
            y=names,
            orientation="h",
            width=0.56,
            marker={
                "color": [MISSING] * (len(names) - 1) + [SERIES_BLUE],
                "cornerradius": 4,
            },
            text=[f"{value:.3f}" for value in scores.values()],
            textposition="outside",
            textfont={"size": 14, "color": TEXT},
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
            cliponaxis=False,
        )
    )
    figure.update_xaxes(visible=False, range=[0, max(scores.values()) * 1.15])
    figure.update_yaxes(
        autorange="reversed", tickfont={"size": 13, "color": TEXT}, ticks="", ticklabelstandoff=8
    )
    figure.update_layout(
        height=190,
        margin={"l": 0, "r": 10, "t": 4, "b": 4},
        plot_bgcolor=PAGE,
        paper_bgcolor=PAGE,
    )
    return figure


def hourly_outcomes(settled: pd.DataFrame, minimum: int = 10) -> pd.DataFrame:
    """Predicted and actual share of late departures per scheduled hour, in percent.

    Hours with fewer than ``minimum`` flights are left out: one late flight would swing them.
    """
    hours = settled.assign(hour=pd.to_datetime(settled["sched_dep_utc"], utc=True).dt.floor("h"))
    table = hours.groupby("hour").agg(
        flights=("late", "size"), predicted=("p_del15", "mean"), actual=("late", "mean")
    )
    table = table[table["flights"] >= minimum]
    return table.assign(predicted=100 * table["predicted"], actual=100 * table["actual"])


def outcome_figure(hourly: pd.DataFrame) -> Any:
    """Two lines on one axis: if the model is calibrated, they rise and fall together."""
    import plotly.graph_objects as go

    hourly = hourly.asfreq("h")  # an hour left out breaks the line instead of being drawn across
    figure = go.Figure()
    for column, name, colour in (
        ("actual", "Actually late", TEXT_SECONDARY),
        ("predicted", "Predicted 2 h ahead", SERIES_BLUE),
    ):
        figure.add_trace(
            go.Scatter(
                x=hourly.index,
                y=hourly[column],
                name=name,
                mode="lines+markers",
                line={"width": 2.5, "color": colour},
                marker={"size": 8, "line": {"color": PAGE, "width": 1.5}},
                customdata=hourly["flights"],
                hovertemplate=f"{name}: %{{y:.0f}}% of %{{customdata}} flights<extra></extra>",
            )
        )
    figure.update_yaxes(rangemode="tozero", ticksuffix="%", gridcolor=GRID, zeroline=False)
    figure.update_xaxes(
        type="date", tickformat="%H:%M\n%d %b", showgrid=False, hoverformat="%d %b %H:%M UTC"
    )
    for axes in (figure.update_xaxes, figure.update_yaxes):
        axes(tickfont={"color": TEXT_SECONDARY, "size": 12})
    figure.update_layout(
        height=250,
        margin={"l": 0, "r": 10, "t": 30, "b": 0},
        plot_bgcolor=PAGE,
        paper_bgcolor=PAGE,
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.16, "x": 0, "font": {"size": 13}},
    )
    return figure
