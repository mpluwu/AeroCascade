"""Delay propagation along a rotation chain, as of one moment (chapter 04 section 5).

The question is how late the aircraft will reach leg k's gate. Each earlier leg contributes the best
estimate available at T:

* arrived: its real arrival delay;
* departed, not arrived: its departure delay minus the route's schedule padding, but at least how
  far past its scheduled arrival T already is;
* not departed: the delay pushed in by the leg before (what the turn's slack cannot absorb), but at
  least how far past its scheduled departure T already is, minus padding.

This is the spec's pseudocode with one input per leg, so the worked examples can be checked by hand
and the same function serves the engine and the what-if API (golden rule 4).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ProjectionLeg:
    """What the projection needs about one earlier leg, as known at ``as_of``.

    ``slack_min`` is this leg's turn slack after its own inbound; it is ignored for the first leg of
    the chain, which has no inbound. ``arr_delay_min`` is set only when the arrival was available
    by ``as_of``, and ``dep_delay_min`` only when the departure was.
    """

    sched_dep: datetime
    sched_arr: datetime
    pad_min: float
    slack_min: float | None
    dep_delay_min: float | None
    arr_delay_min: float | None


def _minutes(later: datetime, earlier: datetime) -> float:
    """Return signed minutes from ``earlier`` to ``later``."""
    return (later - earlier).total_seconds() / 60.0


def project_arrival_delay(chain: Sequence[ProjectionLeg], as_of: datetime) -> float | None:
    """Return the projected arrival delay of the last leg in ``chain``; ``None`` for no chain."""
    projected: float | None = None
    for leg in chain:
        if leg.arr_delay_min is not None:
            delay = leg.arr_delay_min
        elif leg.dep_delay_min is not None:
            delay = max(leg.dep_delay_min - leg.pad_min, _minutes(as_of, leg.sched_arr))
        else:
            pushed = 0.0 if projected is None else max(0.0, projected - (leg.slack_min or 0.0))
            departure = max(pushed, _minutes(as_of, leg.sched_dep))
            delay = departure - leg.pad_min
        projected = delay
    return projected


def propagated_delay(inbound_arrival_delay: float | None, slack_min: float | None) -> float:
    """Return ``prop_delay_est_min``: the inbound delay the turn's slack cannot absorb.

    No inbound means nothing propagates, so 0. A known inbound with an unknown slack treats the
    slack as 0, the cautious reading.
    """
    if inbound_arrival_delay is None:
        return 0.0
    return max(0.0, inbound_arrival_delay - (slack_min or 0.0))
