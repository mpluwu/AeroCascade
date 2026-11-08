"""The OCC dashboard pages (chapter 09 section 1): network, at-risk, rotation, health, what-if.

Every page re-reads its data every ``dashboard.refresh_seconds`` through a Streamlit fragment and
shows the run header first. Two rules hold on every page:

* **Never the future.** Scores, labels and airport states are read as of the sim clock: a score
  made after ``sim_now`` or a gate-out not yet known would show the controller what the system
  could not know yet (golden rule 1, for people).
* **Never certainty.** A probability always sits next to its q50-q90 delay range, factors use plain
  words (``cascade.features.labels``), and shadow scores are named as such.

Postgres is read as the read-only role; BentoML answers airport state, explanations and what-if
(``cascade.dashboard.services``). When a source is down, its panel says so and the rest works.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any

import pandas as pd
import streamlit as st

from cascade.common.config import get_settings
from cascade.dashboard import queries
from cascade.dashboard.services import Services
from cascade.features.labels import label
from cascade.reporting.palette import FLTCAT_COLORS, FLTCAT_NAMES, MISSING, rgb

HUB_COLUMNS = (
    "fltcat",
    "vis_sm",
    "ceiling_ft",
    "wind_kt",
    "overdue_deps_now",
    "dep_delay_mean_60m",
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


def local_time(moment: Any, airport: str) -> str:
    """Format a UTC instant in the airport's local time, e.g. ``18:30 PDT``."""
    if moment is None or (isinstance(moment, float) and math.isnan(moment)) or pd.isna(moment):
        return ""
    zones = reference_airports().set_index("airport")["tz"]
    stamp = pd.Timestamp(moment)
    if airport in zones.index:
        stamp = stamp.tz_convert(zones[airport])
        return stamp.strftime("%H:%M %Z")
    return stamp.strftime("%H:%M UTC")


def fltcat_name(value: Any) -> str:
    """Return VFR/MVFR/IFR/LIFR for a category code, or "no report"."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "no report"
    index = int(value)
    return FLTCAT_NAMES[index] if 0 <= index < len(FLTCAT_NAMES) else "no report"


def fltcat_colour(value: Any) -> list[int]:
    """Return the ordinal ramp colour of a category; grey when unknown."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return rgb(MISSING)
    index = int(value)
    return rgb(FLTCAT_COLORS[index]) if 0 <= index < len(FLTCAT_COLORS) else rgb(MISSING)


def _legend() -> None:
    swatches = "".join(
        f'<span style="display:inline-block;width:10px;height:10px;border-radius:2px;'
        f'background:{colour};margin:0 4px 0 12px"></span>{name}'
        for name, colour in (*zip(FLTCAT_NAMES, FLTCAT_COLORS, strict=True), ("no report", MISSING))
    )
    st.markdown(f"<small>Flight category:{swatches}</small>", unsafe_allow_html=True)


# --- Header --------------------------------------------------------------------------------------


def header(connection: Any) -> queries.RunView | None:
    """Show the run, its clock, speed, the models served and open alerts; return the run."""
    run = queries.latest_run(connection)
    if run is None:
        st.info("No simulation run yet. Start one with `make replay START=...`.")
        return None
    info = services().model_info()
    versions = {m["alias"]: m["version"] for m in (info or {}).get("models", [])}
    champion = versions.get("champion") or run.champion_version
    alerts = queries.open_alerts(connection)
    columns = st.columns(6)
    columns[0].metric("Sim run", run.sim_run_id)
    columns[1].metric("Status", run.status)
    columns[2].metric("Sim clock (UTC)", run.sim_now.strftime("%Y-%m-%d %H:%M"))
    columns[3].metric("Speed", f"{run.speed:g}x")
    challenger = f"v{versions['challenger']}" if "challenger" in versions else "none"
    columns[4].metric("Champion / challenger", f"v{champion or '?'} / {challenger}")
    columns[5].metric("Open alerts", len(alerts))
    if info is None:
        st.caption("BentoML is not answering: model versions come from the run record.")
    return run


def _connection() -> Any:
    from cascade.common.db import connect

    return connect(get_settings().postgres, readonly=True)


# --- Network -------------------------------------------------------------------------------------


def network_frame(
    departures: pd.DataFrame, states: pd.DataFrame | None, hubs: tuple[str, ...]
) -> pd.DataFrame:
    """Airports to draw: those with departures soon, and every hub, with position and state."""
    airports = sorted(set(departures["airport"]) | set(hubs))
    frame = pd.DataFrame({"airport": airports}).merge(departures, on="airport", how="left")
    frame["departures"] = frame["departures"].fillna(0).astype(int)
    frame = frame.merge(reference_airports(), on="airport", how="left")
    if states is not None and not states.empty:
        frame = frame.merge(states, on="airport", how="left")
    for name in (
        "fltcat",
        "vis_sm",
        "ceiling_ft",
        "wind_kt",
        "overdue_deps_now",
        "dep_delay_mean_60m",
        "as_of",
    ):
        if name not in frame:
            frame[name] = None
    frame["category"] = frame["fltcat"].map(fltcat_name)
    frame["colour"] = frame["fltcat"].map(fltcat_colour)
    frame["radius"] = 6000 + 4000 * frame["departures"].pow(0.5)
    frame["is_hub"] = frame["airport"].isin(hubs)
    return frame


def page_network() -> None:
    """Map of airports (size: departures soon; colour: flight category) and the hub table."""
    settings = get_settings()

    @st.fragment(run_every=settings.dashboard.refresh_seconds)
    def view() -> None:
        with _connection() as connection:
            run = header(connection)
            if run is None:
                return
            departures = queries.departures_by_airport(
                connection, run, settings.dashboard.network_window_hours
            )
        airports = sorted(set(departures["airport"]) | set(settings.scope.hubs))
        states = services().airport_states(airports)
        frame = network_frame(departures, states, settings.scope.hubs)
        st.subheader(
            f"Network · departures in the next {settings.dashboard.network_window_hours} h"
        )
        if states is None:
            st.warning("Airport state unavailable (BentoML or Feast): colours show no report.")
        drawable = frame.dropna(subset=["lat", "lon"])
        if drawable.empty:
            st.info("No airport positions: the reference (data/reference) is not available.")
        else:
            import pydeck as pdk

            layer = pdk.Layer(
                "ScatterplotLayer",
                data=drawable[
                    ["airport", "lat", "lon", "radius", "colour", "departures", "category"]
                ],
                get_position=["lon", "lat"],
                get_radius="radius",
                get_fill_color="colour",
                get_line_color=[252, 252, 251],
                line_width_min_pixels=2,
                stroked=True,
                pickable=True,
            )
            st.pydeck_chart(
                pdk.Deck(
                    layers=[layer],
                    initial_view_state=pdk.ViewState(latitude=38.5, longitude=-96.0, zoom=3.2),
                    tooltip={"text": "{airport}: {departures} departures, {category}"},
                ),
                height=420,
            )
            _legend()
        hubs = frame[frame["is_hub"]].sort_values("airport")
        table = pd.DataFrame(
            {
                "Hub": hubs["airport"],
                "Category": hubs["category"],
                "Visibility (sm)": hubs["vis_sm"],
                "Ceiling (ft)": hubs["ceiling_ft"],
                "Wind (kt)": hubs["wind_kt"],
                "Departures overdue now": hubs["overdue_deps_now"],
                "Mean departure delay, last 60 min": hubs["dep_delay_mean_60m"],
                f"Departures next {settings.dashboard.network_window_hours} h": hubs["departures"],
                "State as of (UTC)": pd.to_datetime(hubs["as_of"], utc=True).dt.strftime("%H:%M"),
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            "Airport state is pushed by the processor every "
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


def at_risk_view(table: pd.DataFrame, history: pd.DataFrame, budget: int) -> pd.DataFrame:
    """The table as shown: flight, route, local departure, ranges, trend and the budget flag."""
    trend = (
        history.groupby("flight_id")["p_del15"].apply(list).to_dict() if not history.empty else {}
    )
    view = table.assign(
        flight=table["flight_id"].str.split("_").str[1:3].str.join(" "),
        route=table["origin"] + " → " + table["dest"],
        sched_dep=[
            local_time(t, o) for t, o in zip(table["sched_dep_utc"], table["origin"], strict=True)
        ],
        delay_range=table["delay_q50_min"].round().astype(int).astype(str)
        + "-"
        + table["delay_q90_min"].round().astype(int).astype(str)
        + " min",
        trend=[trend.get(flight, []) for flight in table["flight_id"]],
        in_budget=table.index < budget,
    )
    return view


def page_at_risk() -> None:
    """Flights departing in the next 4 h by risk, with factors, trend and the alert budget."""
    settings = get_settings()
    with st.sidebar:
        st.header("Ranking")
        alpha = st.slider(
            "α · probability of a 15+ min delay",  # noqa: RUF001 - chapter 09 names this weight alpha
            0.0,
            2.0,
            settings.dashboard.ranking_alpha,
            0.1,
        )
        beta = st.slider(
            "β · size of the delay (q90 / 120 min)", 0.0, 2.0, settings.dashboard.ranking_beta, 0.1
        )
        hubs_only = st.checkbox("Hub departures only", value=False)
        min_probability = st.slider("Minimum probability", 0.0, 1.0, 0.0, 0.05)

    @st.fragment(run_every=settings.dashboard.refresh_seconds)
    def view() -> None:
        with _connection() as connection:
            run = header(connection)
            if run is None:
                return
            table = queries.at_risk(connection, run, alpha, beta)
            origins = sorted(table["origin"].unique()) if not table.empty else []
            origin = st.selectbox("Origin", ["All", *origins], key="at_risk_origin")
            if origin != "All":
                table = table[table["origin"] == origin]
            if hubs_only:
                table = table[table["origin"].isin(settings.scope.hubs)]
            table = table[table["p_del15"] >= min_probability].reset_index(drop=True)
            history = queries.score_history(connection, run, list(table["flight_id"]))
        budget = max(1, round(len(table) * settings.dashboard.alert_budget_share))
        st.subheader(f"At-risk departures in the next 4 h · {len(table)} flights")
        st.caption(
            f"Alert budget: the top {budget} rows ({settings.dashboard.alert_budget_share:.0%}) "
            "above the line. Probabilities are model estimates, not certainties; q50-q90 is the "
            "delay range in minutes. Factors: ↑ raises the risk, ↓ lowers it (champion model)."
        )
        if table.empty:
            return
        view_frame = at_risk_view(table, history, budget)
        explained = view_frame.head(min(budget, settings.dashboard.explain_max_rows))
        view_frame["factors"] = [
            factors(
                row.flight_id,
                pd.Timestamp(row.snapshot_time).isoformat(),
                str(row.model_version),
                row.features or {},
                row.feature_schema_version,
                int(row.horizon_min),
            )
            if index in explained.index
            else ""
            for index, row in view_frame.iterrows()
        ]
        selection = st.dataframe(
            view_frame[
                [
                    "in_budget",
                    "flight",
                    "route",
                    "sched_dep",
                    "tail_number",
                    "horizon_min",
                    "p_del15",
                    "delay_range",
                    "trend",
                    "factors",
                    "trigger",
                ]
            ],
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            key="at_risk_table",
            column_config={
                "in_budget": st.column_config.CheckboxColumn("Alert"),
                "flight": "Flight",
                "route": "Route",
                "sched_dep": "Dep (local)",
                "tail_number": "Tail",
                "horizon_min": st.column_config.NumberColumn("Min to dep"),
                "p_del15": st.column_config.ProgressColumn(
                    "P(delay ≥ 15)", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "delay_range": "Delay q50-q90",
                "trend": st.column_config.LineChartColumn(
                    "Risk trend", y_min=0.0, y_max=1.0, width="small"
                ),
                "factors": st.column_config.TextColumn("Top factors", width="large"),
                "trigger": "Last update",
            },
        )
        rows = selection.selection.rows if selection is not None else []
        if rows:
            chosen = view_frame.iloc[rows[0]]
            st.session_state["rotation_tail"] = chosen["tail_number"]
            if "rotation" in PAGES:
                st.page_link(
                    PAGES["rotation"],
                    label=f"Open the rotation of {chosen['tail_number']}",
                    icon="✈️",
                )

    view()


# --- Rotation chain ------------------------------------------------------------------------------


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
        if row.act_out_utc is not None and not pd.isna(row.act_out_utc):
            departure, state = (
                local_time(row.act_out_utc, row.origin),
                f"out {row.dep_delay_minutes:+.0f} min",
            )
        elif row.cancelled:
            departure, state = "", "cancelled"
        elif pd.Timestamp(row.sched_dep_utc) < pd.Timestamp(now):
            overdue = (pd.Timestamp(now) - pd.Timestamp(row.sched_dep_utc)).total_seconds() / 60
            departure, state = "", f"not out, {overdue:.0f} min overdue"
        elif row.p_del15 is not None and not pd.isna(row.p_del15):
            projected = pd.Timestamp(row.sched_dep_utc) + timedelta(
                minutes=float(row.delay_q50_min)
            )
            departure, state = local_time(projected, row.origin), "projected (q50)"
        else:
            departure, state = "", "scheduled"
        rows.append(
            {
                "Leg": f"{row.flight_id.split('_')[1]} {row.flight_id.split('_')[2]}",
                "Route": f"{row.origin} → {row.dest}",
                "Sched dep": local_time(row.sched_dep_utc, row.origin),
                "Sched arr": local_time(row.sched_arr_utc, row.dest),
                "Departure": departure,
                "State": state,
                "Turn slack (min)": feature(row, "slack_min"),
                "Propagated delay est (min)": feature(row, "prop_delay_est_min"),
                "P(delay ≥ 15)": row.p_del15,
                "Delay q50-q90": ""
                if row.p_del15 is None or pd.isna(row.p_del15)
                else f"{row.delay_q50_min:.0f}-{row.delay_q90_min:.0f} min",
                "Last update": row.trigger or "",
            }
        )
    return pd.DataFrame(rows)


def rotation_figure(legs: pd.DataFrame, history: pd.DataFrame, now: datetime) -> Any:
    """Two stacked panels: the legs' schedule with actual or projected departures, and scores."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from cascade.reporting.palette import FLTCAT_COLORS as RAMP
    from cascade.reporting.palette import GRID, SERIES_BLUE, TEXT_SECONDARY

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.45, 0.55],
        subplot_titles=(
            "Legs: scheduled block, actual or projected departure",
            "P(delay ≥ 15) per leg, each re-score",
        ),
    )
    names = [
        f"{f.split('_')[1]} {f.split('_')[2]} {o}→{d}"
        for f, o, d in zip(legs["flight_id"], legs["origin"], legs["dest"], strict=True)
    ]
    for name, row in zip(names, legs.itertuples(index=False), strict=True):
        figure.add_trace(
            go.Scatter(
                x=[row.sched_dep_utc, row.sched_arr_utc],
                y=[name, name],
                mode="lines",
                line={"color": RAMP[0], "width": 10},
                showlegend=False,
                hovertemplate=f"{name}<br>scheduled %{{x}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        actual = row.act_out_utc is not None and not pd.isna(row.act_out_utc)
        if actual or (row.p_del15 is not None and not pd.isna(row.p_del15)):
            moment = (
                row.act_out_utc
                if actual
                else pd.Timestamp(row.sched_dep_utc) + timedelta(minutes=float(row.delay_q50_min))
            )
            figure.add_trace(
                go.Scatter(
                    x=[moment],
                    y=[name],
                    mode="markers",
                    marker={
                        "size": 11,
                        "color": RAMP[3] if actual else "white",
                        "line": {"color": RAMP[3], "width": 2},
                    },
                    name="actual departure" if actual else "projected departure (q50)",
                    showlegend=False,
                    hovertemplate=("actual" if actual else "projected")
                    + " out %{x}<extra></extra>",
                ),
                row=1,
                col=1,
            )
    for name, flight in zip(names, legs["flight_id"], strict=True):
        scores = history[history["flight_id"] == flight]
        if scores.empty:
            continue
        symbols = ["diamond" if t.startswith("event:") else "circle" for t in scores["trigger"]]
        figure.add_trace(
            go.Scatter(
                x=scores["snapshot_time"],
                y=scores["p_del15"],
                mode="lines+markers",
                name=name,
                line={"width": 2},
                marker={"size": 8, "symbol": symbols, "line": {"color": "white", "width": 2}},
                customdata=scores["trigger"],
                hovertemplate=f"{name}<br>%{{x}}: %{{y:.2f}} (%{{customdata}})<extra></extra>",
            ),
            row=2,
            col=1,
        )
    figure.add_vline(x=now, line={"color": TEXT_SECONDARY, "dash": "dash", "width": 1})
    figure.update_yaxes(range=[0, 1], row=2, col=1, title_text="probability", gridcolor=GRID)
    figure.update_yaxes(row=1, col=1, autorange="reversed")
    figure.update_xaxes(gridcolor=GRID)
    figure.update_layout(
        height=520,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        plot_bgcolor="white",
        legend={"orientation": "h", "y": -0.12},
        colorway=[SERIES_BLUE, *RAMP[::-1]],
    )
    return figure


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
            tail = st.selectbox(
                "Aircraft (tail)", tails, index=tails.index(wanted), key="rotation_pick"
            )
            st.session_state["rotation_tail"] = tail
            legs = queries.tail_legs(connection, run, tail)
            history = queries.score_history(connection, run, list(legs["flight_id"]))
        st.subheader(f"Rotation of {tail} · 12 h either side of the sim clock")
        st.caption(
            "A late gate-out upstream re-scores the later legs (event:inbound_out, diamonds): "
            "that is the delay travelling down the rotation. Filled marker: actual departure; "
            "hollow: projected from the latest q50. Slack is the turn time left after the minimum "
            "turn at that airport."
        )
        if legs.empty:
            return
        st.plotly_chart(rotation_figure(legs, history, run.sim_now), width="stretch")
        st.dataframe(rotation_table(legs, run.sim_now), hide_index=True, width="stretch")

    view()


# --- Model and data health -----------------------------------------------------------------------


def page_health() -> None:
    """Service status, models, live counts, monitoring windows, drift, alerts and tool links."""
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
            alerts = queries.open_alerts(connection)
        st.subheader("Services")
        columns = st.columns(3)
        for column, health in zip(columns, services().health(), strict=False):
            column.metric(health.service, "✅ healthy" if health.ok else "❌ not answering")
        st.subheader("Stream, last simulated hour")
        columns = st.columns(5)
        columns[0].metric("Champion scores", counts["predictions_last_hour"])
        columns[1].metric("Shadow scores (challenger)", counts["shadow_last_hour"])
        stale = counts["stale_metar_share"]
        columns[2].metric("Stale METAR share", "n/a" if stale is None else f"{stale:.1%}")
        mean_p = counts["mean_p_del15"]
        columns[3].metric("Mean predicted P", "n/a" if mean_p is None else f"{mean_p:.2f}")
        base = counts["label_base_rate"]
        columns[4].metric("Base rate, labels so far", "n/a" if base is None else f"{base:.2f}")
        st.caption(
            f"{counts['labels_known']} labels known at the sim clock; labels arrive with the "
            "gate-out, so recent windows are incomplete. Stale METAR: origin report missing or "
            f"older than {settings.features.metar_max_age_min} min."
        )
        st.subheader("Model quality, latest window of each metric")
        if metrics.empty:
            st.info("No monitoring window yet: the monitor service writes them as windows close.")
        else:
            st.dataframe(metrics, hide_index=True, width="stretch")
        if drift is not None:
            st.metric("Features drifted, latest window", f"{float(drift['share_drifted']):.0%}")
        st.subheader("Open alerts")
        if alerts.empty:
            st.caption("No open alerts.")
        else:
            st.dataframe(alerts, hide_index=True, width="stretch")
        st.subheader("Tools")
        columns = st.columns(len(settings.dashboard.links) or 1)
        for column, (name, url) in zip(columns, settings.dashboard.links.items(), strict=False):
            column.link_button(name.replace("_", " ").title(), url)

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


def page_what_if() -> None:
    """Score a hypothetical flight against the sim airport state, with its factors."""
    settings = get_settings()
    with _connection() as connection:
        run = header(connection)
    if run is None:
        return
    airports = reference_airports()
    codes = sorted(airports["airport"]) or list(settings.scope.hubs)
    st.subheader("What-if (sim): a flight that does not exist, at the sim clock")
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
        suggested = pd.Timestamp(run.sim_now + timedelta(hours=2)).tz_convert(zone)
        columns = st.columns(2)
        day = columns[0].date_input("Departure date (origin local)", value=suggested.date())
        clock = columns[1].time_input(
            "Departure time (origin local)", value=suggested.time().replace(second=0, microsecond=0)
        )
        st.markdown("**Inbound aircraft**")
        columns = st.columns(4)
        inbound = columns[0].selectbox("Status", ["none", "scheduled", "departed", "arrived"])
        arrival = columns[1].time_input(
            "Sched arrival (origin local)",
            value=(suggested - timedelta(minutes=60)).time().replace(second=0, microsecond=0),
        )
        dep_delay = columns[2].number_input("Departure delay (min)", -30, 600, 0, 5)
        arr_delay = columns[3].number_input("Arrival delay (min)", -60, 600, 0, 5)
        submitted = st.form_submit_button("Score")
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
    columns = st.columns(4)
    columns[0].metric("P(delay ≥ 15)", f"{answer['p_del15']:.2f}")
    columns[1].metric(
        "Delay q50-q90", f"{answer['delay_q50_min']:.0f}-{answer['delay_q90_min']:.0f} min"
    )
    columns[2].metric("Minutes to departure", answer["horizon_min"])
    columns[3].metric("Model", f"v{answer['model_version']}")
    st.caption(
        f"As of {answer['as_of']} (sim). Airport state from {answer['state_as_of']}. "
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
                    "Value": [c["value"] for c in contributions],
                    "Effect": [
                        "raises risk" if c["contribution"] > 0 else "lowers risk"
                        for c in contributions
                    ],
                }
            ),
            hide_index=True,
        )
    if answer["partial_features"]:
        with st.expander(f"{len(answer['partial_features'])} features were not available (NaN)"):
            st.write(", ".join(label(name) for name in answer["partial_features"]))


PAGES: dict[str, Any] = {}


def pages() -> list[Any]:
    """The navigation, in the order of chapter 09's page table (Live is P1, T7.2)."""
    PAGES.update(
        network=st.Page(page_network, title="Network", url_path="network", default=True, icon="🗺️"),
        at_risk=st.Page(page_at_risk, title="At-risk flights", url_path="at-risk", icon="⚠️"),
        rotation=st.Page(page_rotation, title="Rotation chain", url_path="rotation", icon="✈️"),
        health=st.Page(page_health, title="Model & data health", url_path="health", icon="🩺"),
        what_if=st.Page(page_what_if, title="What-if (sim)", url_path="what-if", icon="🔮"),
    )
    return list(PAGES.values())
