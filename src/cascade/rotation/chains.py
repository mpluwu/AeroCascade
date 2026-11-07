"""Legs of one aircraft and the rule that links them into a rotation chain (chapter 04 section 5).

A delay travels from leg to leg only when the same aircraft flies both, so the chain is what makes
propagation computable at all. The rules:

* legs j and j+1 are linked when ``dest_j == origin_{j+1}`` and the scheduled turn is positive
  and at most ``rotation.max_turn_hours``;
* a cancelled or diverted leg breaks the chain for the legs after it, but only from the moment that
  fact is available. Before then the system could not know it, so using it would be leakage;
* only legs that departed within ``rotation.chain_lookback_hours`` before leg k count. Chains
  can run for days, and without the bound a feature would depend on how much history a process
  happens to hold, which would break batch/stream parity.

Each leg remembers when every fact about it became available, so ``chain_before`` can answer "as of
T" even for a state that already holds later facts, which the what-if path and the tests rely on.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta


@dataclass(slots=True)
class Leg:
    """One scheduled leg and what is known about it; ``*_at`` fields are ``available_at`` stamps."""

    flight_id: str
    carrier: str
    flight_number: str
    tail_number: str | None
    origin: str
    dest: str
    origin_tz: str
    dest_tz: str
    sched_dep: datetime
    sched_arr: datetime
    sched_block_min: float
    distance_mi: float | None
    flight_date_local: date
    scheduled_at: datetime
    out_at: datetime | None = None
    act_out: datetime | None = None
    dep_delay_min: float | None = None
    in_at: datetime | None = None
    act_in: datetime | None = None
    arr_delay_min: float | None = None
    cancelled_at: datetime | None = None
    diverted_at: datetime | None = None

    @property
    def route_key(self) -> str:
        """Return the route key used by the statistics, ``carrier|origin|dest``."""
        return f"{self.carrier}|{self.origin}|{self.dest}"

    def sort_key(self) -> tuple[datetime, str]:
        """Order legs of one tail by scheduled departure, then id, so ties stay stable."""
        return (self.sched_dep, self.flight_id)

    def departed_by(self, as_of: datetime) -> bool:
        """Whether the gate departure was available at ``as_of``."""
        return self.out_at is not None and self.out_at <= as_of

    def arrived_by(self, as_of: datetime) -> bool:
        """Whether the gate arrival was available at ``as_of``."""
        return self.in_at is not None and self.in_at <= as_of

    def break_known_at(self, as_of: datetime) -> datetime | None:
        """Return when a cancellation or diversion of this leg became known, if by ``as_of``."""
        known = [
            moment
            for moment in (self.cancelled_at, self.diverted_at)
            if moment is not None and moment <= as_of
        ]
        return min(known) if known else None


def is_linked(previous: Leg, following: Leg, max_turn: timedelta) -> bool:
    """Whether ``following`` is flown by the aircraft right after ``previous``."""
    turn = following.sched_dep - previous.sched_arr
    return previous.dest == following.origin and timedelta(0) < turn <= max_turn


@dataclass(frozen=True)
class ChainView:
    """The chain before one leg as of one moment, plus every availability stamp read to build it."""

    legs: tuple[Leg, ...]
    sources: tuple[datetime, ...]


def chain_before(
    legs: Sequence[Leg],
    index: int,
    as_of: datetime,
    max_turn: timedelta,
    lookback: timedelta,
) -> ChainView:
    """Return the legs before ``legs[index]`` in its chain as of ``as_of``, oldest first.

    ``legs`` are one tail's legs sorted by ``Leg.sort_key``. Walking backwards stops at the first
    leg that is not linked, that departed before the lookback, whose schedule was not yet published,
    or whose cancellation or diversion was known by ``as_of``. ``sources`` lists the availability
    stamps of every record this walk read, for ``max_source_time``.
    """
    current = legs[index]
    earliest = current.sched_dep - lookback
    chain: list[Leg] = []
    sources: list[datetime] = []
    for position in range(index - 1, -1, -1):
        previous = legs[position]
        if previous.scheduled_at > as_of or previous.sched_dep < earliest:
            break
        if not is_linked(previous, current, max_turn):
            break
        broken = previous.break_known_at(as_of)
        if broken is not None:
            sources.append(broken)
            break
        chain.append(previous)
        sources.append(previous.scheduled_at)
        current = previous
    chain.reverse()
    return ChainView(tuple(chain), tuple(sources))


def position_of(legs: Sequence[Leg], leg: Leg) -> int:
    """Return the index of ``leg`` in a tail's sorted legs; raises ``ValueError`` if absent."""
    index = bisect_left(legs, leg.sort_key(), key=Leg.sort_key)
    if index >= len(legs) or legs[index].flight_id != leg.flight_id:
        raise ValueError(f"{leg.flight_id} is not in this tail's legs")
    return index


def later_legs(legs: Sequence[Leg], leg: Leg) -> Sequence[Leg]:
    """Return the legs of the same tail scheduled after ``leg``."""
    return legs[position_of(legs, leg) + 1 :]
