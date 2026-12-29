"""The replay producer: streams a historical window through Kafka on an accelerated clock (03 §7).

This is the project's "production": the services downstream cannot tell a replay from live
traffic, so everything they do is exercised as it would be live. The steps:

1. insert a ``sim_runs`` row with the topic's current end as ``start_offset``;
2. publish ``RUN_START``;
3. publish the warm-up (``available_at`` in ``[start - replay.warmup_hours, start)``) as fast as
   possible, marked ``warmup=true``: it only builds state, and the processor suppresses triggers
   before ``start``;
4. publish the window paced by ``sim_now = start + (wall_now - wall_start) * speed``, with a
   ``CLOCK_TICK`` every ``events.clock_tick_min`` simulated minutes so time-triggered snapshots fire
   on time even in a quiet hour;
5. publish ``RUN_END`` and mark the run ``finished``; Ctrl-C or ``make replay-stop`` give
   ``aborted``.

Planning and pacing are pure functions with an injectable clock, so tests run them instantly.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from cascade.common.config import Settings
from cascade.common.logs import get_logger
from cascade.common.timeutils import to_iso_utc, utc_now
from cascade.events.builder import iter_envelopes, read_events
from cascade.events.bus import EventBus, encode_event
from cascade.events.schemas import EventEnvelope, EventType, make_event

log = get_logger(__name__)

CLOCK_ENTITY = "clock"


@dataclass(frozen=True)
class ReplayWindow:
    """What one run replays."""

    sim_run_id: str
    start: datetime
    end: datetime
    speed: float
    warmup: timedelta
    tick: timedelta
    drop_metar: frozenset[str] = frozenset()


def load_window_events(settings: Settings, window: ReplayWindow) -> pd.DataFrame:
    """Read the log for warm-up plus window, without METAR of the dropped stations."""
    events = read_events(settings.data_path, window.start - window.warmup, window.end)
    if window.drop_metar:
        dropped = (events["event_type"] == EventType.METAR_OBSERVED.value) & events["station"].isin(
            window.drop_metar
        )
        events = events.loc[~dropped].reset_index(drop=True)
    return events


def tick(when: datetime, sim_run_id: str) -> EventEnvelope:
    """Return a clock tick at a simulated instant."""
    return make_event(
        EventType.CLOCK_TICK,
        CLOCK_ENTITY,
        when,
        when,
        {"sim_time": to_iso_utc(when)},
        sim_run_id=sim_run_id,
    )


def plan(
    window: ReplayWindow, events: Sequence[EventEnvelope]
) -> tuple[list[EventEnvelope], list[EventEnvelope]]:
    """Split events into the warm-up and the paced part, and add ticks to the paced part.

    Ticks sort after every data event of their instant (priority 10), so a tick closes its group.
    Every event gets the run id; warm-up events are marked ``warmup``.
    """
    warmup: list[EventEnvelope] = []
    paced: list[EventEnvelope] = []
    for event in events:
        if event.available_at < window.start:
            warmup.append(
                event.model_copy(update={"sim_run_id": window.sim_run_id, "warmup": True})
            )
        elif event.available_at < window.end:
            paced.append(event.model_copy(update={"sim_run_id": window.sim_run_id}))
    moment = window.start
    while moment < window.end:
        paced.append(tick(moment, window.sim_run_id))
        moment += window.tick
    paced.sort(key=EventEnvelope.sort_key)
    return warmup, paced


def run_marker(
    window: ReplayWindow, kind: EventType, when: datetime, payload: dict[str, object]
) -> EventEnvelope:
    """Return ``RUN_START`` or ``RUN_END`` for this run."""
    return make_event(kind, window.sim_run_id, when, when, payload, sim_run_id=window.sim_run_id)


@dataclass
class Pacer:
    """Maps simulated time to wall time: ``sim_now = start + (wall_now - wall_start) * speed``."""

    start: datetime
    speed: float
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    wall_start: float | None = None
    max_speed: bool = False

    def begin(self) -> None:
        """Anchor the simulated start to now."""
        self.wall_start = self.clock()

    def sim_now(self) -> datetime:
        """Return the current simulated instant."""
        assert self.wall_start is not None, "call begin() first"
        return self.start + timedelta(seconds=(self.clock() - self.wall_start) * self.speed)

    def wait_until(self, moment: datetime, max_wait_s: float) -> bool:
        """Sleep until ``moment`` is due, at most ``max_wait_s``; return whether it is due."""
        if self.max_speed:
            return True
        assert self.wall_start is not None, "call begin() first"
        due_at = self.wall_start + (moment - self.start).total_seconds() / self.speed
        remaining = due_at - self.clock()
        if remaining <= 0:
            return True
        self.sleep(min(remaining, max_wait_s))
        return self.clock() >= due_at


class StopRequested(Exception):
    """The run was asked to stop, by Ctrl-C or ``make replay-stop``."""


def publish_all(
    bus: EventBus,
    topic: str,
    events: Sequence[EventEnvelope],
    pacer: Pacer | None,
    should_stop: Callable[[], bool],
    check_every_s: float,
) -> int:
    """Publish events in order, paced when a pacer is given; return how many were sent.

    ``should_stop`` is asked at least every ``check_every_s`` of waiting, so a stop request is
    honoured within seconds even at a slow speed.
    """
    sent = 0
    last_check = time.monotonic()
    for event in events:
        if pacer is not None:
            while not pacer.wait_until(event.available_at, check_every_s):
                if should_stop():
                    raise StopRequested
        if time.monotonic() - last_check >= check_every_s:
            last_check = time.monotonic()
            if should_stop():
                raise StopRequested
        key, value, headers = encode_event(event)
        bus.publish(topic, key, value, headers)
        sent += 1
    return sent


def envelopes(frame: pd.DataFrame) -> Iterator[EventEnvelope]:
    """Yield the window's events from the log frame."""
    return iter_envelopes(frame)


def replay_started_at() -> str:
    """Return the wall-clock start, stored in the run's notes for latency measurements."""
    return to_iso_utc(utc_now())
