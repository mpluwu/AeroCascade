"""Rotation and propagation features of one leg as of T (chapter 04 sections 4 B and 5).

The inbound is the last leg of the chain before leg k. Its status says how much is known: 1 means
it has not left yet, 2 that it is in the air (or taxiing), 3 that it is at the gate. Each feature
follows the catalog's definition word for word, and the projected delay comes from
``cascade.features.propagation``, so the what-if path computes the same numbers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

from cascade.features.propagation import (
    ProjectionLeg,
    project_arrival_delay,
    propagated_delay,
)
from cascade.features.stats import StatsProvider
from cascade.rotation.chains import Leg

NAN = math.nan

STATUS_NONE = 0
STATUS_SCHEDULED = 1
STATUS_DEPARTED = 2
STATUS_ARRIVED = 3


def _minutes(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() / 60.0


def projection_legs(
    chain: Sequence[Leg], as_of: datetime, stats: StatsProvider
) -> tuple[list[ProjectionLeg], list[datetime]]:
    """Turn chain legs into projection inputs, keeping only facts available at ``as_of``.

    Also returns the availability stamps of the movements read, for ``max_source_time``.
    """
    inputs: list[ProjectionLeg] = []
    sources: list[datetime] = []
    previous: Leg | None = None
    for leg in chain:
        slack = None
        if previous is not None:
            turn = _minutes(leg.sched_dep, previous.sched_arr)
            slack = turn - stats.min_turn_min(leg.origin, as_of)
        departed = leg.departed_by(as_of)
        arrived = leg.arrived_by(as_of) and leg.arr_delay_min is not None
        if departed and leg.out_at is not None:
            sources.append(leg.out_at)
        if arrived and leg.in_at is not None:
            sources.append(leg.in_at)
        pad = stats.padding_min(leg.route_key, as_of)
        inputs.append(
            ProjectionLeg(
                sched_dep=leg.sched_dep,
                sched_arr=leg.sched_arr,
                pad_min=0.0 if pad is None else pad,
                slack_min=slack,
                dep_delay_min=leg.dep_delay_min if departed else None,
                arr_delay_min=leg.arr_delay_min if arrived else None,
            )
        )
        previous = leg
    return inputs, sources


def rotation_features(
    leg: Leg,
    chain: Sequence[Leg],
    as_of: datetime,
    stats: StatsProvider,
) -> tuple[dict[str, float], list[datetime]]:
    """Return the rotation group plus the chain-based schedule features, and the stamps read."""
    inputs, sources = projection_legs(chain, as_of, stats)
    same_day = sum(1 for earlier in chain if earlier.flight_date_local == leg.flight_date_local)
    features: dict[str, float] = {
        "leg_index_of_day": float(same_day + 1),
        "is_first_leg": float(not chain),
        "upstream_max_delay_min": max(
            [0.0, *(p.dep_delay_min for p in inputs if p.dep_delay_min is not None)]
        ),
        "upstream_unresolved_legs": float(sum(1 for p in inputs if p.arr_delay_min is None)),
    }
    if not chain:
        features.update(
            {
                "sched_turn_min": NAN,
                "inbound_status": float(STATUS_NONE),
                "inbound_dep_delay_min": NAN,
                "inbound_arr_delay_min": NAN,
                "inbound_dep_overdue_min": NAN,
                "inbound_arr_overdue_min": NAN,
                "inbound_arr_delay_est_min": NAN,
                "slack_min": NAN,
                "prop_delay_est_min": 0.0,
            }
        )
        return features, sources

    inbound, projected_inbound = chain[-1], inputs[-1]
    turn = _minutes(leg.sched_dep, inbound.sched_arr)
    slack = turn - stats.min_turn_min(leg.origin, as_of)
    if projected_inbound.arr_delay_min is not None:
        status = STATUS_ARRIVED
    elif projected_inbound.dep_delay_min is not None:
        status = STATUS_DEPARTED
    else:
        status = STATUS_SCHEDULED
    projected = project_arrival_delay(inputs, as_of)
    features.update(
        {
            "sched_turn_min": turn,
            "inbound_status": float(status),
            "inbound_dep_delay_min": NAN
            if projected_inbound.dep_delay_min is None
            else projected_inbound.dep_delay_min,
            "inbound_arr_delay_min": NAN
            if projected_inbound.arr_delay_min is None
            else projected_inbound.arr_delay_min,
            "inbound_dep_overdue_min": max(0.0, _minutes(as_of, inbound.sched_dep))
            if status == STATUS_SCHEDULED
            else 0.0,
            "inbound_arr_overdue_min": max(0.0, _minutes(as_of, inbound.sched_arr))
            if status in (STATUS_SCHEDULED, STATUS_DEPARTED)
            else 0.0,
            "inbound_arr_delay_est_min": NAN if projected is None else projected,
            "slack_min": slack,
            "prop_delay_est_min": propagated_delay(projected, slack),
        }
    )
    return features, sources
