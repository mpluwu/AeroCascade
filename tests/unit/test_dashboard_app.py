"""The OCC pages rendered headless with Streamlit's AppTest, on fake queries and services."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from cascade.common.config import get_settings
from cascade.dashboard import views
from cascade.dashboard.queries import RunView, rank
from cascade.dashboard.services import Health

NOW = datetime(2026, 7, 20, 15, 12, tzinfo=UTC)
RUN = RunView(
    sim_run_id="sim-20261107-abc123",
    status="running",
    speed=300.0,
    sim_start=datetime(2026, 7, 20, tzinfo=UTC),
    sim_end=datetime(2026, 7, 21, tzinfo=UTC),
    champion_version="2",
    sim_now=NOW,
)
FEATURES = {"prop_delay_est_min": 50.0, "slack_min": 10.0, "o_vis_sm": None}


def table() -> pd.DataFrame:
    dep = pd.Timestamp("2026-07-20 17:00", tz="UTC")
    return rank(
        pd.DataFrame(
            {
                "flight_id": ["2026-07-20_UA_611_TPA_SFO_0642", "2026-07-20_UA_1_SFO_ORD_0300"],
                "origin": ["TPA", "SFO"],
                "dest": ["SFO", "ORD"],
                "tail_number": ["N1", "N2"],
                "sched_dep_utc": [dep, dep],
                "snapshot_time": [dep - timedelta(hours=2), dep - timedelta(hours=2)],
                "horizon_min": [120, 120],
                "trigger": ["event:inbound_out", "time:h120"],
                "p_del15": [0.9, 0.1],
                "delay_q50_min": [40.0, 1.0],
                "delay_q90_min": [90.0, 20.0],
                "model_version": ["4", "4"],
                "feature_schema_version": ["fs_v1", "fs_v1"],
                "features": [FEATURES, FEATURES],
            }
        ),
        1.0,
        0.5,
    )


def legs() -> pd.DataFrame:
    first = pd.Timestamp("2026-07-20 13:00", tz="UTC")
    return pd.DataFrame(
        {
            "flight_id": ["2026-07-20_UA_10_DEN_SFO_0700", "2026-07-20_UA_11_SFO_ORD_1100"],
            "origin": ["DEN", "SFO"],
            "dest": ["SFO", "ORD"],
            "sched_dep_utc": [first, first + timedelta(hours=4)],
            "sched_arr_utc": [first + timedelta(hours=2), first + timedelta(hours=8)],
            "act_out_utc": [first + timedelta(minutes=40), None],
            "dep_delay_minutes": [40.0, None],
            "cancelled": [False, None],
            "p_del15": [None, 0.8],
            "delay_q50_min": [None, 25.0],
            "delay_q90_min": [None, 70.0],
            "trigger": [None, "event:inbound_out"],
            "snapshot_time": [None, NOW],
            "features": [None, {"slack_min": 5.0, "prop_delay_est_min": 35.0}],
        }
    )


class FakeServices:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state

    def model_info(self) -> dict[str, Any] | None:
        return self.state["model_info"]

    def airport_states(self, airports: Any) -> pd.DataFrame | None:
        return self.state["airport_states"]

    def explain(
        self, flight_id: str, features: Any, schema: str, horizon: int, top_k: int = 3
    ) -> Any:
        self.state["explained"].append(flight_id)
        return [
            {
                "feature": "prop_delay_est_min",
                "label": "Late inbound aircraft (propagated)",
                "value": 50.0,
                "contribution": 2.1,
            },
            {
                "feature": "o_vis_sm",
                "label": "Origin visibility",
                "value": None,
                "contribution": -0.2,
            },
        ][:top_k]

    def what_if(self, request: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        self.state["what_if_requests"].append(request)
        return self.state["what_if"]

    def health(self) -> list[Health]:
        return [
            Health("bento", "u", True, ""),
            Health("processor", "u", True, ""),
            Health("scorer", "u", False, "ConnectError"),
        ]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        "run": RUN,
        "table": table(),
        "readonly": [],
        "explained": [],
        "what_if_requests": [],
        "model_info": {"models": [{"alias": "champion", "version": "4"}]},
        "airport_states": pd.DataFrame(
            {
                "airport": ["SFO", "ORD"],
                "as_of": [NOW, NOW],
                "fltcat": [3.0, 0.0],
                "vis_sm": [0.5, 10.0],
                "ceiling_ft": [300.0, 12000.0],
                "wind_kt": [8.0, 12.0],
                "overdue_deps_now": [6.0, 1.0],
                "dep_delay_mean_60m": [35.0, 4.0],
            }
        ),
        "what_if": (
            {
                "p_del15": 0.72,
                "delay_q50_min": 22.0,
                "delay_q90_min": 61.0,
                "horizon_min": 120,
                "model_version": "4",
                "as_of": "2026-07-20T15:00:00Z",
                "state_as_of": {"SFO": "2026-07-20T15:00:00Z"},
                "feature_schema_version": "fs_v1",
                "features_used": FEATURES,
                "partial_features": ["distance_mi"],
            },
            None,
        ),
    }

    @contextmanager
    def connect(
        postgres: Any, *, database: str | None = None, readonly: bool = False
    ) -> Iterator[None]:
        state["readonly"].append(readonly)
        yield None

    q = "cascade.dashboard.queries"
    monkeypatch.setattr("cascade.common.db.connect", connect)
    monkeypatch.setattr(f"{q}.latest_run", lambda _c: state["run"])
    monkeypatch.setattr(f"{q}.at_risk", lambda _c, _run, _a, _b: state["table"])
    monkeypatch.setattr(
        f"{q}.departures_by_airport",
        lambda _c, _run, _h: pd.DataFrame({"airport": ["SFO", "TPA"], "departures": [14, 3]}),
    )
    monkeypatch.setattr(
        f"{q}.score_history",
        lambda _c, _run, ids: pd.DataFrame(
            {
                "flight_id": [i for i in ids for _ in range(2)],
                "snapshot_time": [NOW - timedelta(minutes=m) for _ in ids for m in (60, 0)],
                "p_del15": [0.3, 0.8] * len(ids),
                "trigger": ["time:h180", "event:inbound_out"] * len(ids),
            }
        ),
    )
    monkeypatch.setattr(f"{q}.tails_in_window", lambda _c, _run: ["N1", "N2"])
    monkeypatch.setattr(f"{q}.tail_legs", lambda _c, _run, _tail: legs())
    monkeypatch.setattr(
        f"{q}.health_counts",
        lambda _c, _run, _age: {
            "predictions_last_hour": 812,
            "shadow_last_hour": 0,
            "flights_last_hour": 400,
            "stale_metar_share": 0.031,
            "mean_p_del15": 0.21,
            "last_prediction_written": NOW,
            "labels_known": 1200,
            "label_base_rate": 0.19,
        },
    )
    monkeypatch.setattr(f"{q}.monitoring_metrics", lambda _c, _run: pd.DataFrame())
    monkeypatch.setattr(f"{q}.latest_drift", lambda _c, _run: None)
    monkeypatch.setattr(f"{q}.open_alerts", lambda _c, limit=20: pd.DataFrame())
    monkeypatch.setattr(views, "Services", lambda _settings: FakeServices(state))
    reference = get_settings().data_path / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "airport": ["SFO", "ORD", "TPA", "DEN", "EWR", "IAH", "IAD", "LAX"],
            "name": [
                "San Francisco",
                "Chicago",
                "Tampa",
                "Denver",
                "Newark",
                "Houston",
                "Dulles",
                "LA",
            ],
            "lat": [37.6, 41.9, 27.9, 39.8, 40.7, 29.9, 38.9, 33.9],
            "lon": [-122.4, -87.9, -82.5, -104.7, -74.2, -95.3, -77.4, -118.4],
            "tz": [
                "America/Los_Angeles",
                "America/Chicago",
                "America/New_York",
                "America/Denver",
                "America/New_York",
                "America/Chicago",
                "America/New_York",
                "America/Los_Angeles",
            ],
        }
    ).to_parquet(reference / "airports.parquet")
    st.cache_resource.clear()
    st.cache_data.clear()
    views.reference_airports.cache_clear()
    yield state
    st.cache_resource.clear()
    views.reference_airports.cache_clear()


def page(name: str) -> AppTest:
    script = f"from cascade.dashboard import views\nviews.{name}()\n"
    return AppTest.from_string(script, default_timeout=30).run()


def metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def test_the_header_shows_the_run_its_clock_and_the_served_models(fake: dict[str, Any]) -> None:
    app = page("page_health")
    assert not app.exception
    shown = metrics(app)
    assert shown["Sim run"] == RUN.sim_run_id
    assert shown["Sim clock (UTC)"] == "2026-07-20 15:12"
    assert shown["Champion / challenger"] == "v4 / none"
    assert shown["Open alerts"] == "0"
    assert fake["readonly"] and all(fake["readonly"])  # every page only ever reads


def test_network_draws_the_map_and_the_hub_table(fake: dict[str, Any]) -> None:
    app = page("page_network")
    assert not app.exception
    assert app.get("deck_gl_json_chart")
    hubs = app.dataframe[0].value.set_index("Hub")
    assert set(hubs.index) == set(get_settings().scope.hubs)
    assert hubs.loc["SFO", "Category"] == "LIFR"
    assert hubs.loc["SFO", "Departures overdue now"] == 6.0
    assert hubs.loc["ORD", "Category"] == "VFR"
    assert hubs.loc["DEN", "Category"] == "no report"


def test_network_without_airport_state_says_so(fake: dict[str, Any]) -> None:
    fake["airport_states"] = None
    app = page("page_network")
    assert not app.exception
    assert "Airport state unavailable" in app.warning[0].value


def test_at_risk_ranks_explains_and_trends(fake: dict[str, Any]) -> None:
    app = page("page_at_risk")
    assert not app.exception
    shown = app.dataframe[0].value
    assert list(shown["flight"]) == ["UA 611", "UA 1"]
    assert list(shown["delay_range"]) == ["40-90 min", "1-20 min"]
    assert shown["in_budget"].tolist() == [True, False]
    assert shown["factors"].iloc[0] == "↑ Late inbound aircraft (propagated); ↓ Origin visibility"
    assert shown["factors"].iloc[1] == ""  # outside the alert budget: not explained
    assert list(shown["trend"].iloc[0]) == [0.3, 0.8]
    assert shown["sched_dep"].iloc[0] == "13:00 EDT"  # Tampa local
    assert fake["explained"] == ["2026-07-20_UA_611_TPA_SFO_0642"]


def test_at_risk_hub_and_probability_filters(fake: dict[str, Any]) -> None:
    app = page("page_at_risk")
    app.checkbox[0].check().run()
    assert list(app.dataframe[0].value["flight"]) == ["UA 1"]
    app.checkbox[0].uncheck().run()
    app.slider[2].set_value(0.5).run()
    assert list(app.dataframe[0].value["flight"]) == ["UA 611"]


def test_no_run_yet_says_how_to_start_one(fake: dict[str, Any]) -> None:
    fake["run"] = None
    for name in ("page_network", "page_at_risk", "page_rotation", "page_health", "page_what_if"):
        app = page(name)
        assert not app.exception, name
        assert "make replay" in app.info[0].value, name


def test_rotation_shows_actual_projected_slack_and_rescoring(fake: dict[str, Any]) -> None:
    app = page("page_rotation")
    assert not app.exception
    assert app.selectbox[0].value == "N1"  # the top at-risk flight's aircraft
    assert app.get("plotly_chart")
    rows = app.dataframe[0].value
    assert list(rows["State"]) == ["out +40 min", "projected (q50)"]
    assert rows["Propagated delay est (min)"].iloc[1] == 35.0
    assert rows["Turn slack (min)"].iloc[1] == 5.0
    assert rows["Sched dep"].iloc[0] == "07:00 MDT"


def test_health_shows_services_counts_and_what_is_not_there_yet(fake: dict[str, Any]) -> None:
    app = page("page_health")
    assert not app.exception
    shown = metrics(app)
    assert shown["bento"] == "✅ healthy"
    assert shown["scorer"] == "❌ not answering"
    assert shown["Stale METAR share"] == "3.1%"
    assert shown["Champion scores"] == "812"
    assert "monitor service" in app.info[0].value
    assert {button.label for button in app.get("link_button")} >= {"Grafana", "Mlflow"}


def test_what_if_scores_the_form_and_shows_factors(fake: dict[str, Any]) -> None:
    app = page("page_what_if")
    assert not app.exception
    # Inside a form, values apply on submit, so they are set first and sent together.
    app.selectbox[2].set_value("departed")
    app.number_input[1].set_value(45)
    app.button[0].click().run()
    assert not app.exception
    shown = metrics(app)
    assert shown["P(delay ≥ 15)"] == "0.72"
    assert shown["Delay q50-q90"] == "22-61 min"
    [request] = fake["what_if_requests"]
    assert request["origin"] == "SFO" and request["dest"] == "ORD"
    assert request["inbound"]["status"] == "departed"
    assert request["inbound"]["dep_delay_min"] == 45.0
    assert "Late inbound aircraft (propagated)" in list(app.dataframe[0].value["Factor"])


def test_what_if_refusal_is_shown_not_raised(fake: dict[str, Any]) -> None:
    fake["what_if"] = (None, "scheduled departure is 400 min after as_of")
    app = page("page_what_if")
    app.button[0].click().run()
    assert not app.exception
    assert "400 min" in app.error[0].value


# --- Pure helpers --------------------------------------------------------------------------------


def test_flight_category_names_and_colours() -> None:
    assert [views.fltcat_name(v) for v in (0.0, 3.0, None, float("nan"))] == [
        "VFR",
        "LIFR",
        "no report",
        "no report",
    ]
    assert views.fltcat_colour(None) == views.fltcat_colour(float("nan"))
    assert views.fltcat_colour(0.0) != views.fltcat_colour(3.0)


def test_what_if_request_body() -> None:
    body = views.what_if_request(
        carrier="UA",
        origin="SFO",
        dest="ORD",
        departure=datetime(2026, 7, 20, 18, 30),
        block_min=250.0,
        inbound="arrived",
        inbound_arrival_utc=datetime(2026, 7, 21, 0, 30, tzinfo=UTC),
        dep_delay=20.0,
        arr_delay=15.0,
    )
    assert body["sched_dep_local"] == "2026-07-20T18:30:00"
    assert body["inbound"] == {
        "status": "arrived",
        "sched_arr_utc": "2026-07-21T00:30:00+00:00",
        "dep_delay_min": 20.0,
        "arr_delay_min": 15.0,
    }
    none = views.what_if_request(
        carrier="UA", origin="SFO", dest="ORD", departure=datetime(2026, 7, 20, 18, 30),
        block_min=250.0, inbound="none", inbound_arrival_utc=None, dep_delay=0.0, arr_delay=0.0,
    )  # fmt: skip
    assert "inbound" not in none


def test_a_leg_past_its_departure_without_a_gate_out_is_overdue() -> None:
    frame = legs().iloc[[1]].assign(p_del15=None, act_out_utc=None)
    later = pd.Timestamp("2026-07-20 17:30", tz="UTC").to_pydatetime()
    [state] = views.rotation_table(frame, later)["State"]
    assert state == "not out, 30 min overdue"
