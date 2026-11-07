"""OCC dashboard v0 (T1.9): sim run header and the at-risk flights table (chapter 09 section 1).

Run with ``python -m cascade.dashboard``. The page re-reads Postgres every
``dashboard.refresh_seconds`` through a Streamlit fragment, so only the data part re-renders.

UX rules kept from chapter 09: the q50-q90 range sits next to every probability, scores are never
shown as certainty, and the trigger of the last update is visible, so a re-score caused by a late
inbound aircraft can be seen as it happens.
"""

from __future__ import annotations

import streamlit as st

from cascade.common.config import get_settings
from cascade.common.db import connect
from cascade.dashboard.queries import at_risk, latest_run

settings = get_settings()
st.set_page_config(page_title="Cascade OCC", layout="wide")
st.title("Cascade · delay propagation risk")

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
def live_view() -> None:
    """Header and table, re-read on every refresh."""
    with connect(settings.postgres, readonly=True) as connection:
        run = latest_run(connection)
        if run is None:
            st.info("No simulation run yet. Start one with `make replay START=...`.")
            return
        table = at_risk(connection, run, alpha, beta)

    columns = st.columns(5)
    columns[0].metric("Sim run", run.sim_run_id)
    columns[1].metric("Status", run.status)
    columns[2].metric("Sim clock (UTC)", run.sim_now.strftime("%Y-%m-%d %H:%M"))
    columns[3].metric("Speed", f"{run.speed:g}x")
    columns[4].metric("Champion", f"v{run.champion_version}" if run.champion_version else "unknown")

    if hubs_only:
        table = table[table["origin"].isin(settings.scope.hubs)]
    table = table[table["p_del15"] >= min_probability]
    budget = max(1, round(len(table) * settings.dashboard.alert_budget_share))
    st.subheader(f"At-risk departures in the next 4 h · {len(table)} flights")
    st.caption(
        f"Alert budget: the top {budget} rows ({settings.dashboard.alert_budget_share:.0%}). "
        "Probabilities are model estimates, not certainties; q50-q90 is the delay range in minutes."
    )
    if table.empty:
        return
    view = table.assign(
        flight=table["flight_id"].str.split("_").str[1:3].str.join(" "),
        route=table["origin"] + " → " + table["dest"],
        sched_dep=table["sched_dep_utc"].dt.strftime("%H:%M UTC"),
        delay_range=table["delay_q50_min"].round().astype(int).astype(str)
        + "-"
        + table["delay_q90_min"].round().astype(int).astype(str)
        + " min",
        in_budget=table.index < budget,
    )
    st.dataframe(
        view[
            [
                "in_budget",
                "flight",
                "route",
                "sched_dep",
                "tail_number",
                "horizon_min",
                "p_del15",
                "delay_range",
                "risk",
                "trigger",
                "model_version",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "in_budget": st.column_config.CheckboxColumn("Alert"),
            "p_del15": st.column_config.ProgressColumn(
                "P(delay ≥ 15)", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "risk": st.column_config.NumberColumn("Risk", format="%.2f"),
            "horizon_min": st.column_config.NumberColumn("Min to dep"),
            "trigger": "Last update",
        },
    )


live_view()
