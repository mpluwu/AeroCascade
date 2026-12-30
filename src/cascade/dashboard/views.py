"""The OCC dashboard pages (chapter 09 section 1): network, at-risk, rotation, health, what-if.

Every page re-reads its data every ``dashboard.refresh_seconds`` through a Streamlit fragment and
shows the run header first. Two rules hold on every page:

* **Never the future.** Scores, labels and airport states are read as of the sim clock: a score
  made after ``sim_now`` or a gate-out not yet known would show the controller what the system
  could not know yet (golden rule 1, for people).
* **Never certainty.** A probability always sits next to its q50-q90 delay range and never reads
  0% or 100%, factors and triggers use plain words (``cascade.features.labels``,
  ``cascade.dashboard.wording``), and shadow scores are named as such.

Postgres is read as the read-only role; BentoML answers airport state, explanations and what-if
(``cascade.dashboard.services``). When a source is down, its panel says so and the rest works.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from functools import lru_cache, partial
from typing import Any

import pandas as pd
import streamlit as st

from cascade.common.config import get_settings
from cascade.dashboard import figures, queries
from cascade.dashboard.services import Services
from cascade.dashboard.style import card
from cascade.dashboard.wording import (
    METRIC_NAMES,
    SEVERITY,
    action_text,
    metric_value,
    percent,
    percent_text,
    trigger_text,
)
from cascade.features.labels import label
from cascade.monitoring import catalog
from cascade.reporting.palette import FLTCAT_COLORS, FLTCAT_NAMES, MISSING, rgb

STATE_COLUMNS = (
    "fltcat",
    "vis_sm",
    "ceiling_ft",
    "wind_kt",
    "overdue_deps_now",
    "dep_delay_mean_60m",
    "as_of",
)


@st.cache_resource
def services() -> Services:
    """One HTTP client for the process."""
    return Services(get_settings())


@lru_cache(maxsize=1)
def reference_airports() -> pd.DataFrame:
    """Airports with name, position and time zone, from ``data/reference`` (empty if absent)."""
    path = get_settings().data_path / "reference" / "airports.parquet"
    if not path.is_file():
        return pd.DataFrame(columns=["airport", "name", "lat", "lon", "tz"])
    return pd.read_parquet(path, columns=["airport", "name", "lat", "lon", "tz"])


def absent(value: Any) -> bool:
    """Whether a value read from a query or a service is missing."""
    return value is None or bool(pd.isna(value))


def local_time(moment: Any, airport: str) -> str:
    """Format a UTC instant in the airport's local time, e.g. ``18:30 PDT``."""
    if absent(moment):
        return ""
    zones = reference_airports().set_index("airport")["tz"]
    stamp = pd.Timestamp(moment)
    if airport in zones.index:
        stamp = stamp.tz_convert(zones[airport])
        return stamp.strftime("%H:%M %Z")
    return stamp.strftime("%H:%M UTC")


def fltcat_name(value: Any) -> str:
    """Return VFR/MVFR/IFR/LIFR for a category code, or "no report"."""
    if absent(value):
        return "no report"
    index = int(value)
    return FLTCAT_NAMES[index] if 0 <= index < len(FLTCAT_NAMES) else "no report"


def fltcat_colour(value: Any) -> list[int]:
    """Return the ordinal ramp colour of a category; grey when unknown."""
    if absent(value):
        return rgb(MISSING)
    index = int(value)
    return rgb(FLTCAT_COLORS[index]) if 0 <= index < len(FLTCAT_COLORS) else rgb(MISSING)


def ceiling_text(value: Any) -> str:
    """Return a ceiling such as ``2,500``; the features' cap means there is none, so say that."""
    if absent(value):
        return ""
    cap = get_settings().features.ceiling_cap_ft
    return "none" if float(value) >= cap else f"{float(value):,.0f}"


def _legend() -> None:
    swatches = "".join(
        f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
        f'background:{colour};margin:0 5px 0 14px"></span>{name}'
        for name, colour in (*zip(FLTCAT_NAMES, FLTCAT_COLORS, strict=True), ("no report", MISSING))
    )
    st.markdown(
        f"<small>Weather at the airport (darker is worse):{swatches}"
        '<span style="margin-left:24px">Circle size: scheduled departures</span></small>',
        unsafe_allow_html=True,
    )


# --- Header --------------------------------------------------------------------------------------


def header(connection: Any) -> queries.RunView | None:
    """Show the run, its clock and speed, the models served and open alerts; return the run."""
    run = queries.latest_run(connection)
    if run is None:
        st.title("Cascade", anchor=False)
        st.info("No simulation run yet. Start one with `make replay START=...`.")
        return None
    info = services().model_info()
    versions = {m["alias"]: m["version"] for m in (info or {}).get("models", [])}
    champion = versions.get("champion") or run.champion_version
    challenger = f"v{versions['challenger']}" if "challenger" in versions else "none"
    band = st.container(key="band")
    title, clock, replay, models, alerts = band.columns(
        [2.2, 1.5, 1.2, 1.2, 0.7], vertical_alignment="center"
    )
    with title:
        st.title("Cascade", anchor=False)
        st.caption(f"Flight-delay propagation risk · {run.sim_run_id}")
    clock.metric("Sim clock (UTC)", run.sim_now.strftime("%d %b %Y, %H:%M"))
    speed = f", {run.speed:g}x" if run.status == "running" else ""
    replay.metric("Replay", f"{run.status.replace('_', ' ')}{speed}")
    models.metric("Champion / challenger", f"v{champion or '?'} / {challenger}")
    alerts.metric("Open alerts", len(queries.open_alerts(connection, run)))
    if info is None:
        st.caption("BentoML is not answering: model versions come from the run record.")
    return run


def _connection() -> Any:
    from cascade.common.db import connect

    return connect(get_settings().postgres, readonly=True)


# --- Network -------------------------------------------------------------------------------------


def weather_text(row: Any) -> str:
    """An airport's weather for the map's hover text, e.g. ``IFR, visibility 2 sm, ceiling 600``."""
    parts = [row.category]
    if not absent(row.vis_sm):
        parts.append(f"visibility {float(row.vis_sm):g} sm")
    if not absent(row.ceiling_ft):
        parts.append(f"ceiling {ceiling_text(row.ceiling_ft)}")
    return ", ".join(parts)


def traffic_text(row: Any, hours: int) -> str:
    """An airport's traffic for the map's hover text: what is due, what is late."""
    parts = [f"{row.departures} departures in the next {hours} h"]
    if not absent(row.overdue_deps_now):
        parts.append(f"{float(row.overdue_deps_now):.0f} overdue now")
    if not absent(row.dep_delay_mean_60m):
        parts.append(f"mean delay {float(row.dep_delay_mean_60m):.0f} min in the last hour")
    return ", ".join(parts)


def network_frame(
    departures: pd.DataFrame, states: pd.DataFrame | None, hubs: tuple[str, ...], hours: int = 2
) -> pd.DataFrame:
    """Airports to draw: those with departures soon, and every hub, with position and state."""
    airports = sorted(set(departures["airport"]) | set(hubs))
    frame = pd.DataFrame({"airport": airports}).merge(departures, on="airport", how="left")
    frame["departures"] = frame["departures"].fillna(0).astype(int)
    frame = frame.merge(reference_airports(), on="airport", how="left")
    if states is not None and not states.empty:
        frame = frame.merge(states, on="airport", how="left")
    for name in STATE_COLUMNS:
        if name not in frame:
            frame[name] = None
    frame["category"] = frame["fltcat"].map(fltcat_name)
    frame["colour"] = frame["fltcat"].map(fltcat_colour)
    frame["radius"] = 3 + 2.4 * frame["departures"].pow(0.5)
    frame["is_hub"] = frame["airport"].isin(hubs)
    frame["weather"] = [weather_text(row) for row in frame.itertuples(index=False)]
    frame["traffic"] = [traffic_text(row, hours) for row in frame.itertuples(index=False)]
    frame["name"] = frame["name"].fillna("")
    return frame


def hub_table(frame: pd.DataFrame, listed: dict[str, int]) -> pd.DataFrame:
    """The hubs' weather and traffic, one row each, in a fixed order so a row stays where it is.

    ``listed`` counts the flights on the alert list per origin.
    """
    hubs = frame[frame["is_hub"]].sort_values("airport")
    return pd.DataFrame(
        {
            "Hub": hubs["airport"],
            "Weather": hubs["category"],
            "Visibility": hubs["vis_sm"],
            "Ceiling": hubs["ceiling_ft"].map(ceiling_text),
            "Wind": hubs["wind_kt"],
            "Leaving": hubs["departures"],
            "Overdue": hubs["overdue_deps_now"],
            "Mean delay": hubs["dep_delay_mean_60m"],
            "At risk": [listed.get(airport, 0) for airport in hubs["airport"]],
        }
    )


def weather_style(category: str) -> str:
    """Colour a weather cell like its circle on the map, with ink that stays readable on it."""
    if category not in FLTCAT_NAMES:
        return f"color: {MISSING}"
    index = FLTCAT_NAMES.index(category)
    ink = "#ffffff" if index else "#0b0b0b"
    return f"background-color: {FLTCAT_COLORS[index]}; color: {ink}; font-weight: 600"


def alert_list(ranked: pd.DataFrame, share: float) -> pd.DataFrame:
    """The network's highest risks: the share of departures a controller has time for."""
    return ranked.head(max(1, round(len(ranked) * share)))


def _network_tiles(ranked: pd.DataFrame, frame: pd.DataFrame, hours: int) -> None:
    """The state of the network in five numbers."""
    alerts = alert_list(ranked, get_settings().dashboard.alert_budget_share)
    bad = frame[frame["is_hub"] & frame["category"].isin(["IFR", "LIFR"])]["airport"]
    columns = st.columns(5)
    columns[0].metric(f"Departures, next {hours} h", f"{int(frame['departures'].sum()):,}")
    columns[1].metric("On the alert list, next 4 h", f"{len(alerts):,}")
    columns[2].metric(
        "Delay expected on the list",
        f"{alerts['delay_q50_min'].astype(float).sum() / 60:.1f} h",
        help="Sum of the median delays of the flights on the alert list.",
    )
    overdue = pd.to_numeric(frame["overdue_deps_now"], errors="coerce").sum()
    columns[3].metric("Overdue to leave now", f"{overdue:.0f}")
    columns[4].metric(
        "Hubs in low cloud or fog",
        ", ".join(bad) or "none",
        help="Hubs whose weather needs instrument approaches (IFR or LIFR).",
    )


def page_network() -> None:
    """Map of airports (size: departures soon; colour: flight category) and the hub table."""
    settings = get_settings()
    hours = settings.dashboard.network_window_hours

    @st.fragment(run_every=settings.dashboard.refresh_seconds)
    def view() -> None:
        with _connection() as connection:
            run = header(connection)
            if run is None:
                return
            departures = queries.departures_by_airport(connection, run, hours)
            ranked = queries.at_risk(
                connection, run, settings.dashboard.ranking_alpha, settings.dashboard.ranking_beta
            )
        airports = sorted(set(departures["airport"]) | set(settings.scope.hubs))
        states = services().airport_states(airports)
        frame = network_frame(departures, states, settings.scope.hubs, hours)
        listed = alert_list(ranked, settings.dashboard.alert_budget_share)["origin"].value_counts()
        if states is None:
            st.warning("Airport state unavailable (BentoML or Feast): colours show no report.")
        with card("network_tiles"):
            _network_tiles(ranked, frame, hours)
        left, right = st.columns([1.42, 1])
        with left, card("map", height="stretch"):
            st.subheader(f"Network: departures in the next {hours} h", anchor=False)
            if frame["lat"].notna().any():
                st.pydeck_chart(
                    figures.network_map(frame),
                    height=figures.MAP_HEIGHT,
                    alt="Map of US airports by weather and departures; the hubs are in the table",
                )
                _legend()
            else:
                st.info("No airport positions: the reference (data/reference) is not available.")
        with right, card("hubs", height="stretch"):
            st.subheader("Hubs now", anchor=False)
            st.dataframe(
                hub_table(frame, listed.to_dict()).style.map(weather_style, subset=["Weather"]),
                hide_index=True,
                width="stretch",
                row_height=52,
                placeholder="-",
                column_config={
                    "Visibility": st.column_config.NumberColumn(
                        "Vis.", format="%g", help="Visibility in statute miles."
                    ),
                    "Ceiling": st.column_config.TextColumn(
                        alignment="right", help="Lowest broken cloud layer, in feet."
                    ),
                    "Wind": st.column_config.NumberColumn(format="%.0f", help="Knots."),
                    "Leaving": st.column_config.NumberColumn(
                        help=f"Departures scheduled in the next {hours} h."
                    ),
                    "Overdue": st.column_config.NumberColumn(
                        format="%.0f", help="Past their departure time and still at the gate."
                    ),
                    "Mean delay": st.column_config.NumberColumn(
                        "Delay", format="%.0f min", help="Mean departure delay, last 60 min."
                    ),
                    "At risk": st.column_config.NumberColumn(
                        help="Flights on the alert list, next 4 h."
                    ),
                },
            )
            newest = pd.to_datetime(frame["as_of"], utc=True).max()
            st.caption(
                "Weather and traffic "
                + ("" if absent(newest) else f"as of {newest:%H:%M} UTC, ")
                + "pushed by the stream processor every "
                f"{settings.feast.push_interval_min} simulated minutes."
            )

    view()


# --- At-risk flights -----------------------------------------------------------------------------


@st.cache_data(max_entries=2000, show_spinner=False)
def factors(
    flight_id: str,
    snapshot_key: str,
    model_version: str,
    _features: dict[str, Any],
    _schema: str,
    _horizon: int,
) -> str:
    """Top three factors of one score, in plain words; cached per score (they never change)."""
    contributions = services().explain(flight_id, _features, _schema, _horizon, top_k=3)
    if contributions is None:
        return "unavailable"
    return "; ".join(
        f"{'↑' if item['contribution'] > 0 else '↓'} {item.get('label') or label(item['feature'])}"
        for item in contributions
    )


def at_risk_view(table: pd.DataFrame, history: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """The ranked flights as shown: name, route, local departure, probability, range and trend.

    The time left counts from the sim clock. ``horizon_min`` counts from the latest score, which can
    be an hour old, so it only feeds the explanation.
    """
    trend = (
        history.groupby("flight_id")["p_del15"].apply(list).to_dict() if not history.empty else {}
    )
    return table.assign(
        flight=table["flight_id"].str.split("_").str[1:3].str.join(" "),
        route=table["origin"] + " → " + table["dest"],
        sched_dep=[
            local_time(t, o) for t, o in zip(table["sched_dep_utc"], table["origin"], strict=True)
        ],
        minutes_left=(table["sched_dep_utc"] - pd.Timestamp(now)).dt.total_seconds() // 60,
        probability=table["p_del15"].map(percent),
        delay_range=table["delay_q50_min"].round().astype(int).astype(str)
        + "-"
        + table["delay_q90_min"].round().astype(int).astype(str)
        + " min",
        trend=[[percent(p) for p in trend.get(flight, [])] for flight in table["flight_id"]],
        why_now=table["trigger"].map(trigger_text),
    )


RISK_COLUMNS = [
    "flight",
    "route",
    "sched_dep",
    "tail_number",
    "minutes_left",
    "probability",
    "delay_range",
    "trend",
]


# Streamlit wraps the text of a cell only in rows taller than 4 rem; this fits three factors.
FACTOR_ROW_PX, ROW_PX = 66, 35
TABLE_PX = 570


def _risk_table(view: pd.DataFrame, columns: list[str], key: str) -> None:
    """Draw one table of ranked flights; picking a row remembers its aircraft."""
    st.session_state[f"{key}_shown"] = [
        (row.tail_number, f"{row.flight} {row.route}") for row in view.itertuples(index=False)
    ]
    row_px = FACTOR_ROW_PX if "factors" in columns else ROW_PX
    st.dataframe(
        view[columns],
        hide_index=True,
        width="stretch",
        row_height=row_px,
        height=min(ROW_PX + row_px * len(view) + 3, TABLE_PX),
        placeholder="",
        on_select=partial(_remember, key),
        selection_mode="single-row",
        key=key,
        column_config={
            "flight": "Flight",
            "route": "Route",
            "sched_dep": "Departs (local)",
            "tail_number": "Tail",
            "minutes_left": st.column_config.NumberColumn("In (min)", format="%d", width=60),
            "probability": st.column_config.ProgressColumn(
                "P(delay ≥ 15 min)", min_value=0, max_value=100, format="%.0f%%", width=130
            ),
            "delay_range": st.column_config.TextColumn("Delay q50-q90"),
            "trend": st.column_config.LineChartColumn("Trend", y_min=0, y_max=100, width=80),
            "factors": st.column_config.TextColumn("Why: top three factors", width=350),
            "why_now": st.column_config.TextColumn("Last scored", width=175),
        },
    )


def _remember(key: str) -> None:
    """Keep the chosen aircraft, not the row number: rows move when the ranking refreshes."""
    rows = st.session_state[key].selection.rows
    shown = st.session_state.get(f"{key}_shown", [])
    chosen = shown[rows[0]] if rows and rows[0] < len(shown) else None
    if chosen and absent(chosen[0]):
        chosen = None  # BTS leaves the tail out of most cancelled flights: no rotation to open
    st.session_state["at_risk_choice"] = chosen
    if chosen:
        st.session_state["rotation_tail"] = chosen[0]


def _risk_controls(picker: Any) -> tuple[float, float, bool, float]:
    """The two ranking weights and the filters, in one menu next to the origin."""
    settings = get_settings()
    with picker.popover("Ranking and filters", icon=":material/tune:", width="stretch"):
        st.caption("risk = α · probability + β · min(q90 / 120 min, 1)")  # noqa: RUF001
        alpha = st.slider(
            "α: weight of the probability",  # noqa: RUF001 - chapter 09 names this weight alpha
            0.0,
            2.0,
            settings.dashboard.ranking_alpha,
            0.1,
        )
        beta = st.slider(
            "β: weight of the delay size", 0.0, 2.0, settings.dashboard.ranking_beta, 0.1
        )
        hubs_only = st.checkbox("Hub departures only", value=False)
        minimum = st.slider("Minimum probability (%)", 0, 100, 0, 5)
    return alpha, beta, hubs_only, minimum / 100


def page_at_risk() -> None:
    """Flights departing in the next 4 h by risk: the alert list, then the rest."""
    settings = get_settings()

    @st.fragment(run_every=settings.dashboard.refresh_seconds)
    def view() -> None:
        with _connection() as connection:
            run = header(connection)
            if run is None:
                return
            heading, origins, menu = st.columns([3, 1, 1], vertical_alignment="center")
            alpha, beta, hubs_only, minimum = _risk_controls(menu)
            table = queries.at_risk(connection, run, alpha, beta)
            # The alert list belongs to the network, so it is cut before any filter: a filter
            # changes which flights are shown, never which ones are on the list.
            total = len(table)
            budget = max(1, round(total * settings.dashboard.alert_budget_share))
            listed = set(table["flight_id"].head(budget))
            origin = origins.selectbox(
                "Origin", ["All origins", *sorted(table["origin"].unique())],
                key="at_risk_origin", label_visibility="collapsed",
            )  # fmt: skip
            if origin != "All origins":
                table = table[table["origin"] == origin]
            if hubs_only:
                table = table[table["origin"].isin(settings.scope.hubs)]
            table = table[table["p_del15"] >= minimum].reset_index(drop=True)
            history = queries.score_history(connection, run, list(table["flight_id"]))
        heading.subheader(f"At-risk departures: {len(table)} in the next 4 h", anchor=False)
        if table.empty:
            st.info("No departure matches these filters.")
            return
        frame = at_risk_view(table, history, run.sim_now)
        on_list = frame["flight_id"].isin(listed)
        alerts, rest = frame[on_list], frame[~on_list]
        explained = settings.dashboard.explain_max_rows
        choice = st.container()
        st.markdown(
            f"**On the alert list: {len(alerts)}** (the network's {budget} highest risks, "
            f"{settings.dashboard.alert_budget_share:.0%} of its {total} departures). "
            "↑ raises the risk, ↓ lowers it."
            + (f" Reasons are shown for the first {explained}." if len(alerts) > explained else "")
        )
        alerts = alerts.assign(
            factors=[
                factors(
                    row.flight_id,
                    pd.Timestamp(row.snapshot_time).isoformat(),
                    str(row.model_version),
                    row.features or {},
                    row.feature_schema_version,
                    int(row.horizon_min),
                )
                if index < explained
                else ""
                for index, row in enumerate(alerts.itertuples(index=False))
            ]
        )
        if not alerts.empty:
            _risk_table(alerts, [*RISK_COLUMNS, "factors", "why_now"], "at_risk_alerts")
        if not rest.empty:
            st.markdown(f"**Below the alert line: {len(rest)}**")
            _risk_table(rest, [*RISK_COLUMNS, "why_now"], "at_risk_rest")
        st.caption(
            "Probabilities are model estimates, never certainties; q50-q90 is the likely range of "
            "the delay. Select a row to open that aircraft's rotation."
        )
        chosen = st.session_state.get("at_risk_choice")
        if chosen and "rotation" in PAGES:
            choice.page_link(
                PAGES["rotation"],
                label=f"Open the rotation of {chosen[0]} ({chosen[1]})",
                icon=":material/flight:",
            )

    view()


# --- Rotation chain ------------------------------------------------------------------------------


LATE_MIN = 15  # the project's definition of a delayed departure (del15)


def rotation_table(legs: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """One row per leg: schedule, what happened so far, slack and propagated delay, latest score.

    A leg past its scheduled departure with no gate-out known yet is "not out", with how overdue
    it is: the situation a controller most needs to see, and one no score covers any more.
    """

    def feature(row: Any, name: str) -> Any:
        features = row.features if isinstance(row.features, dict) else {}
        return features.get(name)

    rows = []
    for row in legs.itertuples(index=False):
        if not absent(row.act_out_utc):
            departure, state = (
                local_time(row.act_out_utc, row.origin),
                f"out {row.dep_delay_minutes:+.0f} min",
            )
        elif row.cancelled:
            departure, state = "", "cancelled"
        elif pd.Timestamp(row.sched_dep_utc) < pd.Timestamp(now):
            overdue = (pd.Timestamp(now) - pd.Timestamp(row.sched_dep_utc)).total_seconds() / 60
            departure, state = "", f"not out, {overdue:.0f} min overdue"
        elif not absent(row.p_del15):
            projected = figures.projected_departure(row, now, float(row.delay_q50_min))
            departure, state = local_time(projected, row.origin), "projected (q50)"
        else:
            departure, state = "", "scheduled"
        rows.append(
            {
                "Leg": figures.leg_name(row),
                "Route": f"{row.origin} → {row.dest}",
                "Sched dep": local_time(row.sched_dep_utc, row.origin),
                "Sched arr": local_time(row.sched_arr_utc, row.dest),
                "Departure": departure,
                "State": state,
                "Turn slack (min)": feature(row, "slack_min"),
                "Propagated delay est (min)": feature(row, "prop_delay_est_min"),
                "P(delay ≥ 15 min)": percent_text(row.p_del15),
                "Delay q50-q90": ""
                if absent(row.p_del15)
                else f"{row.delay_q50_min:.0f}-{row.delay_q90_min:.0f} min",
                "Last scored": trigger_text(row.trigger),
            }
        )
    return pd.DataFrame(rows)


def rotation_story(legs: pd.DataFrame, now: datetime) -> str:
    """The chain in words: where the aircraft is late, and what that does to the legs after it.

    A leg still at the gate past its schedule has no score any more, so it is told by how overdue
    it is; its last probability was made before that was known and would mislead here.
    """
    open_legs = legs[~legs["cancelled"].eq(True)]
    left = open_legs[open_legs["act_out_utc"].notna()]
    late = left[left["dep_delay_minutes"].astype(float) >= LATE_MIN]
    waiting = open_legs[open_legs["act_out_utc"].isna()]
    due = pd.to_datetime(waiting["sched_dep_utc"], utc=True) <= pd.Timestamp(now)
    parts = []
    if due.any():
        leg = next(waiting[due].itertuples(index=False))
        overdue = (pd.Timestamp(now) - pd.Timestamp(leg.sched_dep_utc)).total_seconds() / 60
        parts.append(
            f"{figures.leg_name(leg)} has not left {leg.origin}, {overdue:.0f} min after schedule."
        )
    elif not late.empty:
        leg = next(late.tail(1).itertuples(index=False))
        parts.append(
            f"{figures.leg_name(leg)} left {leg.origin} {leg.dep_delay_minutes:.0f} min late."
        )
    else:
        parts.append(f"No leg has left {LATE_MIN} min or more late.")
    ahead = waiting[~due & waiting["p_del15"].notna()]
    if not ahead.empty:
        projected = "; ".join(
            f"{figures.leg_name(leg)} {leg.delay_q50_min:.0f} to {leg.delay_q90_min:.0f} min "
            f"({percent_text(leg.p_del15)} risk of {LATE_MIN}+)"
            for leg in ahead.itertuples(index=False)
        )
        parts.append(f"Delay projected for the next legs: {projected}.")
    return " ".join(parts)


def page_rotation() -> None:
    """One aircraft's day: legs, actual or projected times, slack, propagated delay, re-scores."""
    settings = get_settings()

    @st.fragment(run_every=settings.dashboard.refresh_seconds)
    def view() -> None:
        with _connection() as connection:
            run = header(connection)
            if run is None:
                return
            tails = queries.tails_in_window(connection, run)
            if not tails:
                st.info("No aircraft departs in the next 4 h of the sim clock.")
                return
            wanted = st.session_state.get("rotation_tail")
            if wanted not in tails:
                top = queries.at_risk(
                    connection,
                    run,
                    settings.dashboard.ranking_alpha,
                    settings.dashboard.ranking_beta,
                )
                wanted = top["tail_number"].iloc[0] if not top.empty else tails[0]
                wanted = wanted if wanted in tails else tails[0]
            heading, picker = st.columns([4, 1], vertical_alignment="center")
            tail = picker.selectbox(
                "Aircraft (tail)", tails, index=tails.index(wanted), key="rotation_pick",
                label_visibility="collapsed",
            )  # fmt: skip
            st.session_state["rotation_tail"] = tail
            legs = queries.tail_legs(connection, run, tail)
            history = queries.score_history(connection, run, list(legs["flight_id"]))
        heading.subheader(f"Rotation of {tail}, 12 h either side of the sim clock", anchor=False)
        if legs.empty:
            return
        with card("rotation"):
            st.markdown(rotation_story(legs, run.sim_now))
            st.plotly_chart(
                figures.rotation_figure(legs, history, run.sim_now),
                width="stretch",
                config={"displayModeBar": False},
            )
            st.caption(
                "Top: grey is the schedule, a filled block has left, an outlined block is "
                "projected from the latest q50 and its thin tail reaches to q90; blocks keep the "
                "scheduled length. Bottom: each leg's probability; a diamond is a re-score after "
                "something happened upstream, which is the delay travelling down the rotation."
            )
        st.dataframe(
            rotation_table(legs, run.sim_now),
            hide_index=True,
            width="stretch",
            placeholder="",
            column_config={
                "Turn slack (min)": st.column_config.NumberColumn(
                    format="%.0f",
                    help="Turn time left after the minimum turn at that airport; below 0 is late.",
                ),
                "Propagated delay est (min)": st.column_config.NumberColumn(format="%.0f"),
                "P(delay ≥ 15 min)": st.column_config.TextColumn(alignment="right"),
            },
        )

    view()


# --- Model and data health -----------------------------------------------------------------------

SERVICE_NAMES = {
    "bento": "Scoring service (BentoML)",
    "processor": "Stream processor",
    "scorer": "Scorer",
}
TOOL_NAMES = {"grafana": "Grafana", "mlflow": "MLflow", "airflow": "Airflow"}
TIME_SLICE = catalog.slice_name("trigger", "time")
PERFORMANCE_TILES = (
    catalog.PR_AUC,
    catalog.BRIER,
    catalog.ECE,
    catalog.BASE_RATE,
    catalog.MEAN_P,
    catalog.RECALL_TOP10,
)
QUALITY_TILES = (
    catalog.N_PREDICTIONS,
    catalog.STALE_METAR_SHARE,
    catalog.DLQ_COUNT,
    catalog.SCHEMA_VIOLATIONS,
)


def latest_value(metrics: pd.DataFrame, metric: str, alias: str | None = None) -> Any:
    """The latest row of one metric: at the fixed horizons if it has that slice, else overall."""
    if metrics.empty:
        return None
    rows = metrics[metrics["metric"] == metric]
    if alias is not None:
        rows = rows[rows["model_alias"] == alias]
    fixed = rows[rows["slice"] == TIME_SLICE]
    rows = fixed if not fixed.empty else rows[rows["slice"] == catalog.SLICE_ALL]
    return None if rows.empty else next(rows.itertuples(index=False))


def _window_text(row: Any) -> str:
    start, end = pd.Timestamp(row.window_start), pd.Timestamp(row.window_end)
    return f"{start:%d %b %H:%M} to {end:%d %b %H:%M} UTC"


def _outcomes(settled: pd.DataFrame) -> None:
    """Predicted against actual lateness by hour: the live check that needs no closed day."""
    st.subheader("Do the predictions come true?", anchor=False)
    hourly = figures.hourly_outcomes(settled)
    if len(hourly) < 2:
        st.info("Needs two hours of departures with a known outcome.")
        return
    st.plotly_chart(
        figures.outcome_figure(hourly), width="stretch", config={"displayModeBar": False}
    )
    st.caption(
        "Share of departures at least 15 minutes late, by scheduled hour (UTC), last 24 simulated "
        "hours. When the lines move together, the probabilities can be taken at face value."
    )


def _performance(metrics: pd.DataFrame) -> None:
    """The champion's latest daily window, next to the PR-AUC its base rate leads one to expect."""
    st.subheader("Model quality", anchor=False)
    lead = latest_value(metrics, catalog.PR_AUC, "champion")
    if lead is None:
        st.info(
            "No daily window yet: the monitor service writes one at "
            f"{get_settings().monitoring.window_offset_hours:02d}:00 UTC of the sim clock, for "
            "a day the run has covered from its start."
        )
        return
    expected = latest_value(metrics, catalog.PR_AUC_EXPECTED, "champion")
    gap = math.nan if expected is None else float(lead.value) - float(expected.value)
    for column, metric in zip(st.columns(len(PERFORMANCE_TILES)), PERFORMANCE_TILES, strict=True):
        row = latest_value(metrics, metric, "champion")
        compared = metric == catalog.PR_AUC and math.isfinite(gap)
        column.metric(
            METRIC_NAMES[metric],
            "n/a" if row is None else metric_value(metric, row.value),
            delta=f"{gap:+.3f} vs expected" if compared else None,
        )
    st.caption(
        f"Champion v{lead.model_version}, scores at the fixed horizons, {_window_text(lead)}."
    )


def _data_quality(metrics: pd.DataFrame, drift: dict[str, Any] | None) -> None:
    st.subheader("Data quality and drift", anchor=False)
    lead = latest_value(metrics, catalog.N_PREDICTIONS)
    if lead is None and drift is None:
        st.info("No window yet: the monitor service writes the first after 6 simulated hours.")
        return
    columns = st.columns(len(QUALITY_TILES) + 2)
    for column, metric in zip(columns, QUALITY_TILES, strict=False):
        row = latest_value(metrics, metric)
        shown = "n/a" if row is None else metric_value(metric, row.value)
        column.metric(METRIC_NAMES[metric], shown)
    columns[-2].metric(
        METRIC_NAMES[catalog.SHARE_DRIFTED],
        "n/a" if drift is None else f"{float(drift['share_drifted']):.0%}",
    )
    row = latest_value(metrics, catalog.PSI_P_DEL15)
    columns[-1].metric(
        METRIC_NAMES[catalog.PSI_P_DEL15],
        "n/a" if row is None else metric_value(catalog.PSI_P_DEL15, row.value),
    )
    if lead is not None:
        st.caption(
            f"Counts and weather: {_window_text(lead)}. Drift: the latest closed simulated day."
        )


def monitoring_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Every number of the latest windows in words, for the details under the tiles."""
    return pd.DataFrame(
        {
            "Number": [METRIC_NAMES.get(name, name) for name in metrics["metric"]],
            "Value": [
                metric_value(name, value)
                for name, value in zip(metrics["metric"], metrics["value"], strict=True)
            ],
            "Scores": [
                "fixed horizons" if text == TIME_SLICE else "all" for text in metrics["slice"]
            ],
            "Model": [
                "" if absent(alias) else f"{alias} v{version}"
                for alias, version in zip(
                    metrics["model_alias"], metrics["model_version"], strict=True
                )
            ],
            "Window": [_window_text(row) for row in metrics.itertuples(index=False)],
        }
    )


def alert_table(alerts: pd.DataFrame) -> pd.DataFrame:
    """Open alerts as shown, newest first; the time is the wall clock's, when it was raised."""
    return pd.DataFrame(
        {
            "Raised (UTC)": pd.to_datetime(alerts["created_at"], utc=True).dt.strftime(
                "%d %b %H:%M"
            ),
            "Severity": [SEVERITY.get(str(value), str(value)) for value in alerts["severity"]],
            "Rule": alerts["rule"],
            "What happened": alerts["message"],
            "What the system did": alerts["action"].map(action_text),
        }
    )


def page_health() -> None:
    """Service status, live counts, model quality, data quality and drift, alerts, tool links."""
    settings = get_settings()

    @st.fragment(run_every=settings.dashboard.refresh_seconds)
    def view() -> None:
        with _connection() as connection:
            run = header(connection)
            if run is None:
                return
            counts = queries.health_counts(connection, run, settings.features.metar_max_age_min)
            metrics = queries.monitoring_metrics(connection, run)
            drift = queries.latest_drift(connection, run)
            alerts = queries.open_alerts(connection, run)
            settled = queries.outcomes(connection, run, settings.prediction.primary_horizon_min)
        with st.container(horizontal=True, vertical_alignment="center"):
            for health in services().health():
                name = SERVICE_NAMES.get(health.service, health.service)
                if health.ok:
                    st.badge(f"{name}: running", icon=":material/check_circle:", color="green")
                else:
                    st.badge(f"{name}: not answering", icon=":material/error:", color="red")
        with card("hour"):
            st.subheader("Last simulated hour", anchor=False)
            columns = st.columns(5)
            columns[0].metric("Champion scores", f"{counts['predictions_last_hour']:,}")
            columns[1].metric("Shadow scores (challenger)", f"{counts['shadow_last_hour']:,}")
            stale = counts["stale_metar_share"]
            columns[2].metric(
                "Scores on stale weather",
                "n/a" if stale is None else f"{stale:.1%}",
                help="Origin weather report missing or older than "
                f"{settings.features.metar_max_age_min} minutes.",
            )
            mean_p = counts["mean_p_del15"]
            columns[3].metric(
                METRIC_NAMES[catalog.MEAN_P], "n/a" if mean_p is None else f"{mean_p:.0%}"
            )
            base = counts["label_base_rate"]
            columns[4].metric(
                "Delayed 15+ min so far",
                "n/a" if base is None else f"{base:.0%}",
                help=f"Over {counts['labels_known']:,} departures with a known outcome.",
            )
        with card("outcomes"):
            _outcomes(settled)
        with card("quality"):
            _performance(metrics)
        with card("drift"):
            _data_quality(metrics, drift)
            if not metrics.empty:
                with st.expander("Every number of the latest windows"):
                    st.dataframe(monitoring_table(metrics), hide_index=True, width="stretch")
        with card("alerts"):
            st.subheader("Open alerts", anchor=False)
            if alerts.empty:
                st.caption("No open alerts for this run.")
            else:
                st.dataframe(
                    alert_table(alerts),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Raised (UTC)": st.column_config.TextColumn(width=115),
                        "Severity": st.column_config.TextColumn(width=105),
                        "Rule": st.column_config.TextColumn(width=130),
                        "What happened": st.column_config.TextColumn(width=740),
                    },
                )
        with st.container(horizontal=True):
            for name, url in settings.dashboard.links.items():
                st.link_button(
                    f"Open {TOOL_NAMES.get(name, name)}", url, icon=":material/open_in_new:"
                )

    view()


# --- What-if (sim) -------------------------------------------------------------------------------


def what_if_request(
    *,
    carrier: str,
    origin: str,
    dest: str,
    departure: datetime,
    block_min: float,
    inbound: str,
    inbound_arrival_utc: datetime | None,
    dep_delay: float,
    arr_delay: float,
) -> dict[str, Any]:
    """The ``/what_if`` body from the form's values."""
    request: dict[str, Any] = {
        "mode": "sim",
        "carrier": carrier,
        "origin": origin,
        "dest": dest,
        "sched_dep_local": departure.replace(tzinfo=None).isoformat(),
        "sched_block_min": block_min,
    }
    if inbound != "none" and inbound_arrival_utc is not None:
        leg: dict[str, Any] = {
            "status": inbound,
            "sched_arr_utc": inbound_arrival_utc.astimezone(UTC).isoformat(),
        }
        if inbound in ("departed", "arrived"):
            leg["dep_delay_min"] = dep_delay
        if inbound == "arrived":
            leg["arr_delay_min"] = arr_delay
        request["inbound"] = leg
    return request


def _factor_value(value: Any) -> str:
    """Format a feature value for people: text as it is, numbers without trailing decimals."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "not available"
    return f"{value:,.4g}" if isinstance(value, int | float) else str(value)


def page_what_if() -> None:
    """Score a hypothetical flight against the sim airport state, with its factors."""
    settings = get_settings()
    with _connection() as connection:
        run = header(connection)
    if run is None:
        return
    airports = reference_airports()
    codes = sorted(airports["airport"]) or list(settings.scope.hubs)
    st.subheader("What if: score a flight that does not exist, at the sim clock", anchor=False)
    st.caption(
        "Weather and congestion come from the latest airport state the processor pushed; schedule, "
        "rotation and statistics are computed by the same functions as every live score."
    )
    with st.form("what_if"):
        columns = st.columns(4)
        carrier = columns[0].text_input("Carrier", value=settings.scope.carriers[0])
        origin = columns[1].selectbox(
            "Origin", codes, index=codes.index("SFO") if "SFO" in codes else 0
        )
        dest = columns[2].selectbox(
            "Destination", codes, index=codes.index("ORD") if "ORD" in codes else 0
        )
        block = columns[3].number_input("Block time (min)", 20, 900, 240, 5)
        zones = airports.set_index("airport")["tz"] if not airports.empty else pd.Series(dtype=str)
        zone = zones.get(origin, "UTC")
        suggested = pd.Timestamp(run.sim_now + timedelta(hours=2)).tz_convert(zone).round("5min")
        columns = st.columns(2)
        day = columns[0].date_input("Departure date (origin local)", value=suggested.date())
        clock = columns[1].time_input("Departure time (origin local)", value=suggested.time())
        st.markdown("**Inbound aircraft**")
        columns = st.columns(4)
        inbound = columns[0].selectbox("Status", ["none", "scheduled", "departed", "arrived"])
        arrival = columns[1].time_input(
            "Sched arrival (origin local)", value=(suggested - timedelta(minutes=60)).time()
        )
        dep_delay = columns[2].number_input("Departure delay (min)", -30, 600, 0, 5)
        arr_delay = columns[3].number_input("Arrival delay (min)", -60, 600, 0, 5)
        submitted = st.form_submit_button("Score this flight", type="primary")
    if not submitted:
        return
    departure = datetime.combine(day, clock)
    inbound_arrival = pd.Timestamp(datetime.combine(day, arrival)).tz_localize(zone).to_pydatetime()
    if inbound_arrival >= pd.Timestamp(departure).tz_localize(zone).to_pydatetime():
        inbound_arrival -= timedelta(days=1)
    answer, error = services().what_if(
        what_if_request(
            carrier=carrier.strip().upper(),
            origin=origin,
            dest=dest,
            departure=departure,
            block_min=float(block),
            inbound=inbound,
            inbound_arrival_utc=inbound_arrival,
            dep_delay=float(dep_delay),
            arr_delay=float(arr_delay),
        )
    )
    if answer is None:
        st.error(f"Cannot score this flight: {error}")
        return
    with card("answer"):
        _what_if_answer(answer)


def _what_if_answer(answer: dict[str, Any]) -> None:
    """The score of the hypothetical flight, what drives it and what was not known."""
    columns = st.columns(4)
    columns[0].metric("P(delay ≥ 15 min)", percent_text(answer["p_del15"]))
    columns[1].metric(
        "Delay q50-q90", f"{answer['delay_q50_min']:.0f}-{answer['delay_q90_min']:.0f} min"
    )
    columns[2].metric("Minutes to departure", answer["horizon_min"])
    columns[3].metric("Model", f"v{answer['model_version']}")
    st.caption(
        f"As of {pd.Timestamp(answer['as_of']):%d %b %H:%M} UTC on the sim clock. "
        "A model estimate, not a certainty."
    )
    contributions = services().explain(
        "what-if",
        answer["features_used"],
        answer["feature_schema_version"],
        answer["horizon_min"],
        top_k=5,
    )
    if contributions:
        st.markdown("**Top factors**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Factor": [c.get("label") or label(c["feature"]) for c in contributions],
                    "Value": [_factor_value(c["value"]) for c in contributions],
                    "Effect": [
                        "↑ raises the risk" if c["contribution"] > 0 else "↓ lowers the risk"
                        for c in contributions
                    ],
                }
            ),
            hide_index=True,
            column_config={"Value": st.column_config.TextColumn(alignment="right")},
        )
    if answer["partial_features"]:
        with st.expander(f"{len(answer['partial_features'])} inputs were not available"):
            st.write(", ".join(label(name) for name in answer["partial_features"]))


PAGES: dict[str, Any] = {}


def pages() -> list[Any]:
    """The navigation: first the controller's pages, then the two about the system itself."""
    from cascade.dashboard.lifecycle import page_lifecycle

    PAGES.update(
        network=st.Page(
            page_network, title="Network", url_path="network", default=True, icon=":material/map:"
        ),
        at_risk=st.Page(
            page_at_risk, title="At-risk flights", url_path="at-risk", icon=":material/warning:"
        ),
        rotation=st.Page(
            page_rotation, title="Rotation chain", url_path="rotation", icon=":material/flight:"
        ),
        what_if=st.Page(
            page_what_if, title="What-if", url_path="what-if", icon=":material/science:"
        ),
        health=st.Page(
            page_health,
            title="Model & data health",
            url_path="health",
            icon=":material/monitor_heart:",
        ),
        lifecycle=st.Page(
            page_lifecycle, title="ML lifecycle", url_path="lifecycle", icon=":material/cycle:"
        ),
    )
    return list(PAGES.values())
