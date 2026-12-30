"""The OCC pages rendered headless with Streamlit's AppTest, on fake queries and services."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from cascade.common.config import get_settings
from cascade.dashboard import views
from cascade.dashboard.queries import RunView, rank
from cascade.dashboard.services import Health
from cascade.monitoring import catalog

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


def settled() -> pd.DataFrame:
    """Forty flights in two hours: the ten late ones are at SFO, where the model expects them."""
    hour = pd.Timestamp("2026-07-20 13:00", tz="UTC")
    late = [True] * 10 + [False] * 30
    return pd.DataFrame(
        {
            "origin": ["SFO"] * 20 + ["TPA"] * 20,
            "sched_dep_utc": [hour + timedelta(hours=i % 2) for i in range(40)],
            "p_del15": [0.8 if value else 0.1 for value in late],
            "late": late,
        }
    )


GATE = {
    "decision": "promoted",
    "values": {"gain_vs_best_baseline": 0.0326},
}
REGISTRY = {
    "aliases": {"champion": "4", "challenger": "9", "previous": "8"},
    "versions": [
        {
            "version": version,
            "created": pd.Timestamp("2026-12-29", tz="UTC"),
            "run_id": f"r{version}",
            "tags": tags,
        }
        for version, tags in (
            ("9", {"trigger_reason": "new_month"}),
            ("8", {"trigger_reason": "alert", "rolled_back_at": "2026-12-10"}),
            ("4", {"gate_decision": json.dumps(GATE)}),
            ("1", {"skeleton": "true", "gate_decision": "not json"}),
        )
    ],
}
TRAINING_RUN: dict[str, dict[str, Any]] = {
    "metrics": {
        "test_pr_auc_h120": 0.6131,
        "best_baseline_test_pr_auc_h120": 0.5804,
        "test_base_rate_h120": 0.1782,
        "test_ece_h120": 0.0221,
        "test_n_h120": 402681.0,
    },
    "params": {"best_baseline": "B3"},
    "tags": {
        "splits": '{"test": ["2026-01-01", "2026-06-30"]}',
        "dvc_lock_sha": "77741cd683ec",
    },
}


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

    def registry(self) -> dict[str, Any] | None:
        return self.state["registry"]

    def training_run(self, run_id: str) -> dict[str, dict[str, Any]] | None:
        return self.state["training_run"] if run_id == "r4" else None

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
        "metrics": pd.DataFrame(),
        "drift": None,
        "alerts": pd.DataFrame(),
        "model_info": {"models": [{"alias": "champion", "version": "4", "run_id": "r4"}]},
        "outcomes": settled(),
        "registry": REGISTRY,
        "training_run": TRAINING_RUN,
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
    monkeypatch.setattr(f"{q}.outcomes", lambda _c, _run, _horizon: state["outcomes"])
    monkeypatch.setattr(
        f"{q}.last_day",
        lambda _c, _run: {
            "scores": 9000, "shadow_scores": 9000, "from_the_future": 0, "event_scores": 2500,
            "flights": 2170, "outcomes": 2100,
        },
    )  # fmt: skip
    monkeypatch.setattr(f"{q}.monitoring_metrics", lambda _c, _run: state["metrics"])
    monkeypatch.setattr(f"{q}.latest_drift", lambda _c, _run: state["drift"])
    monkeypatch.setattr(f"{q}.open_alerts", lambda _c, _run, limit=20: state["alerts"])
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
    module = "lifecycle" if name == "page_lifecycle" else "views"
    script = f"from cascade.dashboard import {module}\n{module}.{name}()\n"
    return AppTest.from_string(script, default_timeout=30).run()


def metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def test_the_header_shows_the_run_its_clock_and_the_served_models(fake: dict[str, Any]) -> None:
    app = page("page_health")
    assert not app.exception
    shown = metrics(app)
    assert RUN.sim_run_id in app.caption[0].value
    assert shown["Sim clock (UTC)"] == "20 Jul 2026, 15:12"
    assert shown["Replay"] == "running, 300x"
    assert shown["Champion / challenger"] == "v4 / none"
    assert shown["Open alerts"] == "0"
    assert fake["readonly"] and all(fake["readonly"])  # every page only ever reads


def test_network_draws_the_map_and_the_hub_table(fake: dict[str, Any]) -> None:
    app = page("page_network")
    assert not app.exception
    assert app.get("deck_gl_json_chart")
    hubs = app.dataframe[0].value.set_index("Hub")
    assert set(hubs.index) == set(get_settings().scope.hubs)
    assert hubs.loc["SFO", "Weather"] == "LIFR"
    assert hubs.loc["SFO", "Overdue"] == 6.0
    assert hubs.loc["SFO", "Ceiling"] == "300"
    assert hubs.loc["ORD", "Weather"] == "VFR"
    assert hubs.loc["ORD", "Ceiling"] == "none"  # the features' cap: no low cloud
    assert hubs.loc["DEN", "Weather"] == "no report"
    shown = metrics(app)
    assert shown["Departures, next 2 h"] == "17"
    assert shown["On the alert list, next 4 h"] == "1"  # 10% of two flights, never fewer than one
    assert shown["Delay expected on the list"] == "0.7 h"  # UA 611's median, 40 min
    assert shown["Hubs in low cloud or fog"] == "SFO"


def test_a_weather_cell_has_the_colour_of_its_circle() -> None:
    assert views.weather_style("LIFR").startswith("background-color: #0d366b; color: #ffffff")
    assert "background" not in views.weather_style("no report")


def test_network_without_airport_state_says_so(fake: dict[str, Any]) -> None:
    fake["airport_states"] = None
    app = page("page_network")
    assert not app.exception
    assert "Airport state unavailable" in app.warning[0].value


def test_at_risk_splits_at_the_alert_budget_and_explains_the_alerts(fake: dict[str, Any]) -> None:
    app = page("page_at_risk")
    assert not app.exception
    alerts, rest = app.dataframe[0].value, app.dataframe[1].value
    assert list(alerts["flight"]) == ["UA 611"]  # 10% of two flights, never fewer than one
    assert list(rest["flight"]) == ["UA 1"]
    assert list(alerts["delay_range"]) == ["40-90 min"]
    assert list(alerts["probability"]) == [90.0]
    assert alerts["factors"].iloc[0] == "↑ Late inbound aircraft (propagated); ↓ Origin visibility"
    assert "factors" not in rest  # below the alert line: not explained
    assert list(alerts["trend"].iloc[0]) == [30.0, 80.0]
    assert alerts["sched_dep"].iloc[0] == "13:00 EDT"  # Tampa local
    # From the sim clock to departure, not the 120 minutes of the latest score.
    assert list(alerts["minutes_left"]) == [108]
    assert list(alerts["why_now"]) == ["inbound left the gate"]
    assert list(rest["why_now"]) == ["120 min before departure"]
    assert fake["explained"] == ["2026-07-20_UA_611_TPA_SFO_0642"]


def test_at_risk_hub_and_probability_filters(fake: dict[str, Any]) -> None:
    app = page("page_at_risk")
    assert app.markdown[0].value.startswith("**On the alert list: 1** (the network's 1 highest")
    app.checkbox[0].check().run()
    assert [list(table.value["flight"]) for table in app.dataframe] == [["UA 1"]]
    # A filter never promotes a flight: UA 1 is below the line of the whole network.
    assert app.markdown[0].value.startswith("**On the alert list: 0** (the network's 1 highest")
    assert app.markdown[1].value == "**Below the alert line: 1**"
    app.checkbox[0].uncheck().run()
    app.slider[2].set_value(50).run()
    assert [list(table.value["flight"]) for table in app.dataframe] == [["UA 611"]]
    app.checkbox[0].check().run()
    assert not app.dataframe
    assert "No departure matches" in app.info[0].value


def test_only_the_first_alerts_are_explained_and_the_page_says_so(
    fake: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = get_settings()
    tight = settings.dashboard.model_copy(update={"alert_budget_share": 1.0, "explain_max_rows": 1})
    changed = settings.model_copy(update={"dashboard": tight})
    monkeypatch.setattr(views, "get_settings", lambda: changed)
    app = page("page_at_risk")
    assert not app.exception
    [alerts] = app.dataframe
    assert [bool(text) for text in alerts.value["factors"]] == [True, False]
    assert len(fake["explained"]) == 1
    assert app.markdown[0].value.endswith("Reasons are shown for the first 1.")


def test_picking_a_row_keeps_the_aircraft_when_the_ranking_moves(
    fake: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    picked = SimpleNamespace(selection=SimpleNamespace(rows=[1]))
    state = {"t": picked, "t_shown": [("N1", "UA 611 TPA → SFO"), ("N2", "UA 1 SFO → ORD")]}
    monkeypatch.setattr(st, "session_state", state)
    views._remember("t")
    assert state["at_risk_choice"] == ("N2", "UA 1 SFO → ORD")
    assert state["rotation_tail"] == "N2"  # what the rotation page opens on
    state["t_shown"] = [("N1", "UA 611 TPA → SFO"), (None, "UA 7 SFO → SEA")]
    views._remember("t")
    assert state["at_risk_choice"] is None  # no tail, no rotation to open
    assert state["rotation_tail"] == "N2"
    state["t"] = SimpleNamespace(selection=SimpleNamespace(rows=[]))
    views._remember("t")
    assert state["at_risk_choice"] is None


def test_no_run_yet_says_how_to_start_one(fake: dict[str, Any]) -> None:
    fake["run"] = None
    for name in ("page_network", "page_at_risk", "page_rotation", "page_health", "page_what_if",
                 "page_lifecycle"):  # fmt: skip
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
    assert list(rows["P(delay ≥ 15 min)"]) == ["", "80%"]
    assert list(rows["Last scored"]) == ["", "inbound left the gate"]
    assert app.markdown[0].value == (
        "UA 10 left DEN 40 min late. Delay projected for the next legs: "
        "UA 11 25 to 70 min (80% risk of 15+)."
    )
    assert rows["Propagated delay est (min)"].iloc[1] == 35.0
    assert rows["Turn slack (min)"].iloc[1] == 5.0
    assert rows["Sched dep"].iloc[0] == "07:00 MDT"


def monitoring(**values: float) -> pd.DataFrame:
    """One latest window per metric, the way ``queries.monitoring_metrics`` returns them."""
    by_model = set(catalog.PERFORMANCE_METRICS)
    return pd.DataFrame(
        [
            {
                "window_start": NOW - timedelta(days=1),
                "window_end": NOW,
                "metric": name,
                "slice": views.TIME_SLICE if name in by_model else catalog.SLICE_ALL,
                "model_version": "4" if name in by_model else None,
                "model_alias": "champion" if name in by_model else None,
                "value": value,
            }
            for name, value in values.items()
        ]
    )


def test_health_draws_predicted_against_actual_from_the_first_hours(fake: dict[str, Any]) -> None:
    app = page("page_health")
    assert app.get("plotly_chart")
    fake["outcomes"] = settled().head(8)  # too few flights in each hour to say anything
    app = page("page_health")
    assert not app.get("plotly_chart")
    assert "Needs two hours" in app.info[0].value


def test_lifecycle_shows_each_stage_with_its_own_evidence(fake: dict[str, Any]) -> None:
    fake["drift"] = {"share_drifted": 0.33}
    app = page("page_lifecycle")
    assert not app.exception
    tiles = {metric.label: (metric.value, metric.delta) for metric in app.metric}
    assert tiles["Flights handled, last 24 h"] == ("2,170", "")
    assert tiles["Scores that used future data"] == ("0 of 18,000", "")
    assert tiles["Test PR-AUC, 120 min before departure"] == ("0.613", "+0.033 vs best baseline")
    assert tiles["Serving"] == ("Champion v4", "")
    assert tiles["Late departures: predicted / actual"] == ("28% / 25%", "")
    assert tiles["Newest version"] == ("v9", "")
    # Four of the ten late flights fit on a list of 10% of the forty flights.
    assert tiles["Late flights caught by checking 10%"] == ("40%", "")
    versions, groups = (table.value for table in app.dataframe)
    assert list(versions["Role now"]) == ["challenger", "previous", "champion", ""]
    assert list(versions["Why it was trained"]) == [
        "a new month of data", "a quality alert", "first full training", "first end-to-end test",
    ]  # fmt: skip
    assert list(versions["Gate"]) == ["waiting", "rolled back", "promoted", "waiting"]
    assert versions["PR-AUC gain"].iloc[2] == pytest.approx(0.0326)
    assert list(groups["Actually late"]) == [50.0, 0.0]
    assert groups["Late flights caught"].iloc[0] == 40.0
    assert app.get("plotly_chart")


def test_lifecycle_without_the_registry_keeps_the_rest(fake: dict[str, Any]) -> None:
    fake["registry"], fake["training_run"], fake["model_info"] = None, None, None
    fake["outcomes"] = settled().head(0)
    app = page("page_lifecycle")
    assert not app.exception
    shown = metrics(app)
    assert shown["Flights handled, last 24 h"] == "2,170"
    assert shown["Test PR-AUC, 120 min before departure"] == "n/a"
    assert shown["Newest version"] == "n/a"
    said = " ".join(item.value for item in app.info)
    assert "MLflow" in said and "No late departure yet" in said


def test_health_shows_services_counts_and_what_is_not_there_yet(fake: dict[str, Any]) -> None:
    app = page("page_health")
    assert not app.exception
    shown = metrics(app)
    badges = " ".join(item.value for item in app.markdown)
    assert "Scoring service (BentoML): running" in badges
    assert "Scorer: not answering" in badges
    assert shown["Scores on stale weather"] == "3.1%"
    assert shown["Champion scores"] == "812"
    assert "No daily window yet" in app.info[0].value
    assert "No window yet" in app.info[1].value
    assert {button.label for button in app.get("link_button")} >= {"Open Grafana", "Open MLflow"}


def test_health_reads_the_champions_window_against_what_was_expected(fake: dict[str, Any]) -> None:
    fake["metrics"] = monitoring(
        pr_auc=0.733, pr_auc_expected=0.774, brier=0.104, base_rate=0.31, dlq_count=2,
        n_predictions=1041, stale_metar_share=0.21,
    )  # fmt: skip
    fake["drift"] = {"share_drifted": 0.33}
    app = page("page_health")
    assert not app.exception
    tiles = {metric.label: (metric.value, metric.delta) for metric in app.metric}
    assert tiles["PR-AUC"] == ("0.733", "-0.041 vs expected")
    assert tiles["Brier score"] == ("0.104", "")
    assert tiles["Share delayed 15+ min"] == ("31.0%", "")
    assert tiles["Calibration error (ECE)"] == ("n/a", "")  # not in this window
    assert tiles["Dead letters"] == ("2", "")
    assert tiles["Features drifted"] == ("33%", "")
    assert not app.info
    [numbers] = app.dataframe
    assert "PR-AUC expected at this base rate" in list(numbers.value["Number"])


def test_health_says_what_an_alert_means_and_what_was_done(fake: dict[str, Any]) -> None:
    fake["alerts"] = pd.DataFrame(
        {
            "created_at": [NOW, NOW],
            "severity": ["crit", "warn"],
            "rule": ["PerformanceDrop", "StaleWeather"],
            "sim_run_id": [RUN.sim_run_id] * 2,
            "message": ["champion v7: PR-AUC 0.761", "stale METAR on 21%"],
            "action": ["airflow:cascade_retrain_on_alert:manual__1", "check_data_pipeline"],
        }
    )
    app = page("page_health")
    assert metrics(app)["Open alerts"] == "2"
    shown = app.dataframe[0].value
    assert list(shown["Severity"]) == ["🛑 critical", "⚠️ warning"]
    assert list(shown["What the system did"]) == [
        "retraining started in Airflow",
        "asks to check the data pipeline",
    ]


def test_what_if_scores_the_form_and_shows_factors(fake: dict[str, Any]) -> None:
    app = page("page_what_if")
    assert not app.exception
    # Inside a form, values apply on submit, so they are set first and sent together.
    app.selectbox[2].set_value("departed")
    app.number_input[1].set_value(45)
    app.button[0].click().run()
    assert not app.exception
    shown = metrics(app)
    assert shown["P(delay ≥ 15 min)"] == "72%"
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


def test_the_story_of_a_leg_still_at_the_gate_ignores_its_old_score() -> None:
    chain = legs().assign(act_out_utc=None, dep_delay_minutes=None, p_del15=[0.1, 0.8])
    chain["delay_q50_min"], chain["delay_q90_min"] = [0.0, 25.0], [35.0, 70.0]
    now = pd.Timestamp("2026-07-20 14:53", tz="UTC").to_pydatetime()
    story = views.rotation_story(chain, now)
    assert story.startswith("UA 10 has not left DEN, 113 min after schedule.")
    assert "10%" not in story  # scored before it was known to be stuck
    assert "UA 11 25 to 70 min (80% risk of 15+)" in story


def test_the_story_of_a_quiet_or_cancelled_day() -> None:
    chain = legs().assign(dep_delay_minutes=[3.0, None], cancelled=[False, True])
    assert views.rotation_story(chain, NOW) == "No leg has left 15 min or more late."
