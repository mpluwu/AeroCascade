"""What-if features (06 §4): the engine's own functions on a synthetic one-leg chain."""

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cascade.common.config import load_settings
from cascade.common.timeutils import to_iso_utc
from cascade.events.schemas import EventType, make_event
from cascade.features.airport_state import AIRPORT_STATE_FIELDS
from cascade.features.engine import TRIGGER_INBOUND_OUT, FeatureEngine
from cascade.features.schema import FEATURES
from cascade.features.stats import TableStats
from cascade.serving.schemas import InboundLeg, WhatIfRequest
from cascade.serving.what_if import (
    UNKNOWN_AIRPORT,
    WHAT_IF_TAIL,
    AirportSnapshot,
    WhatIfError,
    what_if_features,
)

ZONES = {"SFO": "America/Los_Angeles", "ORD": "America/Chicago"}
AS_OF = datetime(2026, 7, 15, 23, 15, tzinfo=UTC)  # 16:15 PDT
DEP_LOCAL = datetime(2026, 7, 15, 18, 30)  # 01:30 UTC on the 16th
DEP_UTC = datetime(2026, 7, 16, 1, 30, tzinfo=UTC)
STATS = TableStats(35.0, min_turn={"SFO": 45.0}, padding={"UA|*|*": 7.0})


class Source:
    def __init__(self, states: dict[str, AirportSnapshot] | None = None) -> None:
        self.snapshots = states or {}

    def states(self, airports: Any) -> dict[str, AirportSnapshot]:
        return {a: self.snapshots.get(a, AirportSnapshot(None, {})) for a in airports}

    def stats(self, route_key: str, origin: str, local_hour: int, as_of: datetime) -> TableStats:
        return STATS


def snapshot(when: datetime, **values: float) -> AirportSnapshot:
    return AirportSnapshot(when, {name: values.get(name) for name in AIRPORT_STATE_FIELDS})


def what_if(inbound: InboundLeg | None = None, **overrides: Any) -> WhatIfRequest:
    values: dict[str, Any] = {
        "carrier": "UA",
        "origin": "SFO",
        "dest": "ORD",
        "sched_dep_local": DEP_LOCAL,
        "sched_block_min": 250.0,
        "inbound": inbound,
        "as_of": AS_OF,
    }
    return WhatIfRequest(**{**values, **overrides})


LATE_INBOUND = InboundLeg(
    status="departed",
    sched_dep_utc=datetime(2026, 7, 15, 21, 0, tzinfo=UTC),
    sched_arr_utc=datetime(2026, 7, 16, 0, 30, tzinfo=UTC),
    dep_delay_min=40.0,
)


def same(left: Any, right: Any) -> bool:
    if isinstance(left, float) and isinstance(right, float):
        return (math.isnan(left) and math.isnan(right)) or left == right
    return bool(left == right)


def test_what_if_equals_the_engine_snapshot_of_the_same_situation() -> None:
    """Golden rule 4: the what-if vector is the one the engine builds for those facts."""
    settings = load_settings()
    built = what_if_features(what_if(LATE_INBOUND), settings, ZONES, Source())

    def schedule(flight_id: str, origin: str, dest: str, dep: datetime, arr: datetime) -> Any:
        published = dep - timedelta(hours=24)
        return make_event(
            EventType.FLIGHT_SCHEDULED,
            WHAT_IF_TAIL,
            published,
            published,
            {
                "flight_id": flight_id,
                "carrier": "UA",
                "flight_number": "0",
                "tail_number": WHAT_IF_TAIL,
                "origin": origin,
                "dest": dest,
                "origin_tz": ZONES.get(origin, "UTC"),
                "dest_tz": ZONES.get(dest, "UTC"),
                "sched_dep_utc": to_iso_utc(dep),
                "sched_arr_utc": to_iso_utc(arr),
                "sched_block_min": (arr - dep).total_seconds() / 60,
                "distance_mi": None,
                "flight_date_local": (dep - timedelta(hours=7)).date().isoformat(),
            },
        )

    inbound_dep, inbound_arr = LATE_INBOUND.sched_dep_utc, LATE_INBOUND.sched_arr_utc
    assert inbound_dep is not None and inbound_arr is not None
    out = make_event(
        EventType.FLIGHT_OUT,
        WHAT_IF_TAIL,
        AS_OF,
        AS_OF,
        {
            "flight_id": "in",
            "origin": UNKNOWN_AIRPORT,
            "dest": "SFO",
            "act_out_utc": to_iso_utc(inbound_dep + timedelta(minutes=40)),
            "dep_delay_min": 40.0,
            "dep_delay_minutes": 40.0,
            "del15": True,
        },
    )
    engine = FeatureEngine.from_settings(settings, stats=STATS)
    events = [
        schedule("in", UNKNOWN_AIRPORT, "SFO", inbound_dep, inbound_arr),
        schedule("out", "SFO", "ORD", DEP_UTC, DEP_UTC + timedelta(minutes=250)),
        out,
    ]
    snapshots = [
        s for s in engine.run(sorted(events, key=lambda e: e.sort_key())) if s.flight_id == "out"
    ]
    [engine_snapshot] = [s for s in snapshots if s.trigger == TRIGGER_INBOUND_OUT]
    assert engine_snapshot.snapshot_time == built.as_of
    # Weather and congestion come from Feast's airport_state in the what-if path, whose equality
    # with the snapshot's o_*/d_* values test_airport_state.py proves; the rest is built here.
    built_here = [spec.name for spec in FEATURES if spec.group in ("schedule", "rotation", "stats")]
    assert len(built_here) == 15 + 10 + 5
    for name in built_here:
        assert same(built.features[name], engine_snapshot.features[name]), name
    assert built.features["prop_delay_est_min"] > 0
    assert built.features["inbound_status"] == 2.0


def test_the_horizon_and_the_local_departure_time() -> None:
    built = what_if_features(what_if(), load_settings(), ZONES, Source())
    assert built.horizon_min == 135
    assert built.features["horizon_min"] == 135.0
    assert built.features["sched_dep_hour_local"] == 18.0
    assert built.features["is_first_leg"] == 1.0
    assert built.features["origin_is_hub"] == 1.0


def test_airport_state_fills_weather_and_congestion_with_the_right_prefixes() -> None:
    state_time = AS_OF - timedelta(minutes=5)
    source = Source(
        {
            "SFO": snapshot(state_time, vis_sm=0.5, fltcat=3.0, overdue_deps_now=6.0),
            "ORD": snapshot(state_time, vis_sm=10.0, fltcat=0.0, overdue_arrs_now=2.0),
        }
    )
    built = what_if_features(what_if(), load_settings(), ZONES, source)
    assert built.features["o_vis_sm"] == 0.5
    assert built.features["o_fltcat"] == 3.0
    assert built.features["o_overdue_deps_now"] == 6.0
    assert built.features["d_vis_sm"] == 10.0
    assert built.features["d_overdue_arrs_now"] == 2.0
    assert built.state_as_of == {"SFO": state_time, "ORD": state_time}
    assert "o_vis_sm" not in built.partial_features
    assert "o_wind_kt" in built.partial_features  # present in the state as missing


@pytest.mark.parametrize(
    "state_time",
    [AS_OF + timedelta(minutes=1), AS_OF - timedelta(hours=3, minutes=1)],
    ids=["from the future", "stale"],
)
def test_a_state_from_the_future_or_too_old_is_not_used(state_time: datetime) -> None:
    source = Source({"SFO": snapshot(state_time, vis_sm=0.5)})
    built = what_if_features(what_if(), load_settings(), ZONES, source)
    assert math.isnan(built.features["o_vis_sm"])  # type: ignore[arg-type]
    assert "o_vis_sm" in built.partial_features
    assert built.state_as_of["SFO"] is None


def test_sim_mode_defaults_to_the_latest_state_time() -> None:
    state_time = AS_OF - timedelta(minutes=15)
    source = Source({"SFO": snapshot(state_time, vis_sm=3.0)})
    built = what_if_features(what_if(as_of=None), load_settings(), ZONES, source)
    assert built.as_of == state_time
    assert built.features["o_vis_sm"] == 3.0


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        (what_if(origin="XYZ"), "unknown airport"),
        (what_if(sched_dep_local=datetime(2026, 7, 15, 15, 0)), "min after as_of"),
        (what_if(sched_dep_local=datetime(2026, 7, 15, 22, 0)), "min after as_of"),
        (what_if(InboundLeg(status="scheduled")), "sched_arr_utc is required"),
        (
            what_if(InboundLeg(status="departed", sched_arr_utc=LATE_INBOUND.sched_arr_utc)),
            "dep_delay_min is required",
        ),
        (
            what_if(InboundLeg(status="scheduled", sched_arr_utc=DEP_UTC + timedelta(hours=1))),
            "does not link",
        ),
        (what_if(as_of=None), "no airport state"),
    ],
)
def test_requests_that_cannot_be_scored_say_why(request_: WhatIfRequest, message: str) -> None:
    with pytest.raises(WhatIfError, match=message):
        what_if_features(request_, load_settings(), ZONES, Source())


def test_an_arrived_inbound_uses_its_real_arrival_delay() -> None:
    arrived = LATE_INBOUND.model_copy(update={"status": "arrived", "arr_delay_min": 30.0})
    built = what_if_features(what_if(arrived), load_settings(), ZONES, Source())
    assert built.features["inbound_status"] == 3.0
    assert built.features["inbound_arr_delay_min"] == 30.0
    # Turn 60 min, minimum turn 45: slack 15, so 30 min late propagates 15.
    assert built.features["prop_delay_est_min"] == 15.0
