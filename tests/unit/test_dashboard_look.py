"""The dashboard's look and wording: offline map, one palette, plain words, no certainty."""

import json
import tomllib
from datetime import UTC, datetime, timedelta
from importlib import resources

import pandas as pd
import pytest

from cascade.dashboard import basemap, figures, style, wording
from cascade.features import engine
from cascade.monitoring import catalog
from cascade.reporting import palette
from cascade.training import retrain

NOW = datetime(2026, 7, 22, 19, 52, tzinfo=UTC)


def airports() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "airport": ["SFO", "TUS", "XXX"],
            "name": ["San Francisco", "Tucson", ""],
            "lat": [37.6, 32.1, None],
            "lon": [-122.4, -110.9, None],
            "radius": [13.0, 5.4, 3.0],
            "colour": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            "weather": ["IFR", "VFR", "no report"],
            "traffic": ["17 departures", "1 departures", "0 departures"],
            "is_hub": [True, False, False],
        }
    )


def test_the_map_asks_the_internet_for_nothing() -> None:
    deck = json.loads(figures.network_map(airports()).to_json())
    # Streamlit fetches web tiles for a provider, for a style and for a missing style; pydeck's own
    # default text is what tells it to draw none (seen in a browser with Streamlit 1.66).
    assert deck.get("mapProvider") is None
    assert deck["mapStyle"] == "__MAP_STYLE__"
    assert "http" not in json.dumps(deck)
    assert [layer["id"] for layer in deck["layers"]] == ["states", "airports", "hub-codes"]


def test_the_map_draws_placed_airports_small_ones_last_and_names_the_hubs() -> None:
    deck = json.loads(figures.network_map(airports()).to_json())
    circles, codes = deck["layers"][1], deck["layers"][2]
    assert [row["airport"] for row in circles["data"]] == ["SFO", "TUS"]  # XXX has no position
    assert circles["radiusUnits"] == "pixels"
    assert [row["airport"] for row in codes["data"]] == ["SFO"]


def test_the_borders_cover_the_country_and_name_their_source() -> None:
    names = {feature["properties"]["name"] for feature in basemap.states()["features"]}
    assert len(names) == 56  # 50 states, DC and the five inhabited territories
    assert {"California", "Alaska", "Hawaii", "Puerto Rico", "Guam"} <= names
    text = resources.files("cascade.dashboard").joinpath("us_states.json").read_text("utf-8")
    document = json.loads(text)
    assert "Census Bureau" in document["source"]
    assert "Permission to use, copy, modify" in document["license"]


def test_the_theme_uses_the_report_palette_and_shows_the_whole_clock() -> None:
    text = (resources.files("cascade.dashboard") / ".streamlit" / "config.toml").read_text("utf-8")
    config = tomllib.loads(text)
    assert config["theme"]["primaryColor"] == palette.SERIES_BLUE
    assert config["theme"]["textColor"] == palette.TEXT
    assert config["theme"]["base"] == "light"
    assert float(config["theme"]["metricValueFontSize"].removesuffix("rem")) <= 1.5


# --- Wording -------------------------------------------------------------------------------------


def test_every_monitoring_metric_has_a_distinct_name() -> None:
    assert set(wording.METRIC_NAMES) == set(catalog.METRICS)
    assert len(set(wording.METRIC_NAMES.values())) == len(wording.METRIC_NAMES)


def test_every_trigger_has_words() -> None:
    for trigger in (
        engine.TRIGGER_INBOUND_OUT,
        engine.TRIGGER_INBOUND_IN,
        engine.TRIGGER_INBOUND_CANCELLED,
        engine.TRIGGER_METAR_FLTCAT,
    ):
        assert wording.trigger_text(trigger) != trigger
    assert wording.trigger_text("time:h120") == "120 min before departure"
    assert wording.trigger_text(None) == ""


@pytest.mark.parametrize(
    ("probability", "shown"), [(0.0, "1%"), (0.724, "72%"), (1.0, "99%"), (None, "")]
)
def test_a_probability_never_reads_as_certain(probability: float | None, shown: str) -> None:
    assert wording.percent_text(probability) == shown


def test_monitoring_numbers_read_as_shares_counts_and_scores() -> None:
    assert wording.metric_value(catalog.STALE_METAR_SHARE, 0.214) == "21.4%"
    assert wording.metric_value(catalog.N_PREDICTIONS, 3128.0) == "3,128"
    assert wording.metric_value(catalog.PR_AUC, 0.7333) == "0.733"
    assert wording.metric_value(catalog.PR_AUC, float("nan")) == "n/a"


def test_what_the_system_did_about_an_alert() -> None:
    assert wording.action_text("airflow:dag:run") == "retraining started in Airflow"
    assert wording.action_text("trigger_failed: refused").startswith("retraining could not start")
    assert wording.action_text("human_review") == "asks for a human review"
    assert wording.action_text(None) == ""


# --- Rotation figure -----------------------------------------------------------------------------


def chain() -> pd.DataFrame:
    """Left on time, stuck at the gate, projected late, cancelled, not scored yet."""
    first = pd.Timestamp("2026-07-22 14:00", tz="UTC")
    hours = [0, 4, 7, 9, 11]
    return pd.DataFrame(
        {
            "flight_id": [
                f"2026-07-22_UA_{460 + i}_AAA_BBB_{h:02d}00" for i, h in enumerate(hours)
            ],
            "origin": ["OMA", "EWR", "CMH", "ORD", "IAH"],
            "dest": ["EWR", "CMH", "ORD", "IAH", "SFO"],
            "sched_dep_utc": [first + timedelta(hours=h) for h in hours],
            "sched_arr_utc": [first + timedelta(hours=h + 2) for h in hours],
            "act_out_utc": [first + timedelta(minutes=3), None, None, None, None],
            "dep_delay_minutes": [3.0, None, None, None, None],
            "cancelled": [False, None, None, True, None],
            "p_del15": [0.07, 0.10, 1.0, 0.5, None],
            "delay_q50_min": [1.0, 0.0, 98.0, 20.0, None],
            "delay_q90_min": [8.0, 35.0, 145.0, 60.0, None],
        }
    )


def history() -> pd.DataFrame:
    flight = chain()["flight_id"].iloc[2]
    return pd.DataFrame(
        {
            "flight_id": [flight, flight],
            "snapshot_time": [NOW - timedelta(hours=1), NOW],
            "p_del15": [0.2, 1.0],
            "trigger": ["time:h120", "event:inbound_out"],
        }
    )


def bars(figure: object) -> list[tuple[pd.Timestamp, float, float]]:
    """Every block as (start, hours, lane)."""
    found = [trace for trace in figure.data if trace.type == "bar"]  # type: ignore[attr-defined]
    return [(pd.Timestamp(t.base[0]), t.x[0] / 3_600_000, round(float(t.y[0]), 2)) for t in found]


def test_a_block_is_what_happened_what_is_projected_or_only_the_schedule() -> None:
    blocks = bars(figures.rotation_figure(chain(), history(), NOW))
    lanes = [block[2] for block in blocks]
    assert [lane for lane in lanes if lane in (-0.2, 0.8, 1.8, 2.8, 3.8)] == [
        -0.2,
        0.8,
        1.8,
        2.8,
        3.8,
    ]
    actual = [block for block in blocks if block[2] == 0.12]
    assert actual == [(pd.Timestamp("2026-07-22 14:03", tz="UTC"), 2.0, 0.12)]
    # Stuck at the gate: a projection before now would be impossible, so it starts at the clock.
    assert min(block[0] for block in blocks if block[2] == 1.12) == pd.Timestamp(NOW)
    projected, tail = [block for block in blocks if block[2] == 2.12]
    assert projected[0] == pd.Timestamp("2026-07-22 22:38", tz="UTC")  # 21:00 plus q50
    assert tail[0] == projected[0] + timedelta(hours=2)
    assert tail[1] == pytest.approx((145 - 98) / 60)
    assert not [block for block in blocks if block[2] in (3.12, 4.12)]  # cancelled, not scored


def test_the_score_panel_marks_rescoring_and_never_shows_certainty() -> None:
    figure = figures.rotation_figure(chain(), history(), NOW)
    [line] = [trace for trace in figure.data if trace.type == "scatter"]
    assert list(line.y) == [20.0, 99.0]
    assert list(line.marker.symbol) == ["circle", "diamond"]
    assert list(line.customdata) == ["120 min before departure", "inbound left the gate"]
    assert figure.layout.yaxis2.range[1] > 100  # a marker at the top is not cut off
    assert figure.layout.xaxis.type == "date"


def test_a_leg_has_one_colour_in_both_panels() -> None:
    figure = figures.rotation_figure(chain(), history(), NOW)
    [line] = [trace for trace in figure.data if trace.type == "scatter"]
    third = [t for t in figure.data if t.type == "bar" and round(float(t.y[0]), 2) == 2.12]
    assert line.line.color == palette.LEG_COLORS[2]
    assert third[0].marker.line.color == palette.LEG_COLORS[2]


# --- Lifecycle page ------------------------------------------------------------------------------


def test_every_retrain_reason_has_words() -> None:
    for reason in retrain.REASONS:
        assert wording.reason_text({"trigger_reason": reason}) not in (reason, "")
    assert wording.reason_text({}) == "first full training"


def test_the_latest_event_of_a_version_is_what_is_told() -> None:
    assert wording.decision_text({}, {"decision": "rejected"}) == "rejected"
    assert wording.decision_text({"manual_promotion": "{}"}, {}) == "promoted by a person"
    gone = {"manual_promotion": "{}", "rolled_back_at": "2026-12-10"}
    assert wording.decision_text(gone, {"decision": "promoted"}) == "rolled back"


def test_hours_with_few_flights_are_not_drawn() -> None:
    hour = pd.Timestamp("2026-07-22 14:00", tz="UTC")
    frame = pd.DataFrame(
        {
            "sched_dep_utc": [hour] * 10 + [hour + timedelta(hours=1)] * 9,
            "p_del15": [0.2] * 19,
            "late": [True] * 5 + [False] * 14,
        }
    )
    hourly = figures.hourly_outcomes(frame)
    assert list(hourly.index) == [hour]
    assert hourly["actual"].iloc[0] == 50.0
    assert hourly["predicted"].iloc[0] == pytest.approx(20.0)
    gap = pd.concat([hourly, hourly.rename(index={hour: hour + timedelta(hours=3)})])
    actual = figures.outcome_figure(gap).data[0]
    assert len(actual.x) == 4 and pd.isna(actual.y[1])  # the line breaks where there is no data


def test_a_fact_from_outside_cannot_become_markup() -> None:
    assert "<b>" not in style.facts([("Schema", "<b>fs_v1</b>")])
