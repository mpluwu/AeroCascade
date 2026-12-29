"""Batch/stream parity on the fixture days (T4.2, ADR-002): same snapshots, triggers and values.

The world is the synthetic month of ``make smoke`` (three airports, four tails, a fog episode at the
hub, a cancellation, a diversion and a red-eye), built by the same pipeline functions as real data.
The batch side is the monthly backfill file; the stream side is the replay's plan (warm-up, clock
ticks, run markers) in the Kafka wire format through the processor's run loop.
"""

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from prometheus_client import CollectorRegistry

from cascade.common.config import Settings
from cascade.common.timeutils import to_iso_utc
from cascade.events.builder import iter_envelopes, read_events
from cascade.events.bus import encode_event
from cascade.events.schemas import EventEnvelope, EventType
from cascade.features.backfill import airport_state_path
from cascade.features.schema import FEATURE_NAMES
from cascade.stream.messages import ScoringRequest
from cascade.stream.parity import compare, requests_frame
from cascade.stream.processor import ProcessorMetrics, RunLoop
from cascade.stream.replay import ReplayWindow, plan, run_marker
from cascade.stream.sim_runs import RUNNING, SimRun

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN = "sim-parity-000000"
OFFSET = 500


def smoke_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "smoke_under_test", REPO_ROOT / "scripts/smoke.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["smoke_under_test"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    # The smoke project keeps its data inside its own folder, as `make smoke` does.
    monkeypatch.delenv("CASCADE__PROJECT__DATA_DIR")
    monkeypatch.delenv("CASCADE__PROJECT__REPORTS_DIR")
    return dict(smoke_module().build_world(tmp_path))


def replay_messages(
    settings: Settings, start: datetime, end: datetime
) -> tuple[list[Any], ReplayWindow]:
    """The run exactly as ``cascade replay run`` publishes it, as fake Kafka messages."""
    window = ReplayWindow(
        sim_run_id=RUN,
        start=start,
        end=end,
        speed=600.0,
        warmup=timedelta(hours=settings.replay.warmup_hours),
        tick=timedelta(minutes=settings.events.clock_tick_min),
    )
    events = list(iter_envelopes(read_events(settings.data_path, start - window.warmup, end)))
    warmup, paced = plan(window, events)
    marker_payload = {
        "sim_run_id": RUN,
        "sim_start": to_iso_utc(start),
        "sim_end": to_iso_utc(end),
        "speed": 600.0,
        "config_hash": settings.config_hash(),
    }
    first = warmup[0].available_at if warmup else start
    run: list[EventEnvelope] = [
        run_marker(window, EventType.RUN_START, first, marker_payload),
        *warmup,
        *paced,
        run_marker(window, EventType.RUN_END, end, {"sim_run_id": RUN, "status": "finished"}),
    ]
    return [Message(encode_event(event)[1], OFFSET + i) for i, event in enumerate(run)], window


class Message:
    def __init__(self, payload: bytes, position: int) -> None:
        self.payload, self.position = payload, position

    def value(self) -> bytes:
        return self.payload

    def key(self) -> bytes:
        return b""

    def offset(self) -> int:
        return self.position

    def partition(self) -> int:
        return 0

    def error(self) -> None:
        return None


class Consumer:
    def __init__(self, messages: list[Message], crash_after: int | None = None) -> None:
        self.messages, self.crash_after, self.served = iter(messages), crash_after, 0
        self.commits: list[int] = []

    def poll(self, timeout: float) -> Message | None:
        if self.crash_after is not None and self.served >= self.crash_after:
            raise SystemExit("killed")
        self.served += 1
        return next(self.messages, None)

    def commit(self, message: Message, asynchronous: bool) -> None:
        self.commits.append(message.position + 1)


class Bus:
    def __init__(self) -> None:
        self.published: list[bytes] = []
        self.delivered = 0

    def publish(self, topic: str, key: str, value: bytes, headers: dict[str, str]) -> None:
        if topic == "scoring.requests.v1":
            self.published.append(value)

    def flush(self) -> None:
        self.delivered = len(self.published)

    def requests(self, upto: int | None = None) -> list[ScoringRequest]:
        return [ScoringRequest.model_validate_json(v) for v in self.published[:upto]]


class Pusher:
    def __init__(self) -> None:
        self.states: list[Any] = []

    def push(self, states: Any) -> None:
        self.states.extend(states)


def stream(
    settings: Settings,
    messages: list[Message],
    *,
    committed: int | None = None,
    crash_after: int | None = None,
) -> tuple[RunLoop, Bus, Pusher, Consumer]:
    run = SimRun(RUN, START, END, 600.0, RUNNING, OFFSET, "1", "x", {})
    consumer, bus, pusher = Consumer(messages, crash_after), Bus(), Pusher()
    loop = RunLoop(
        settings,
        run,
        consumer,
        bus,
        pusher,
        ProcessorMetrics.create(CollectorRegistry()),
        committed,
        refresh=lambda: None,
    )
    return loop, bus, pusher, consumer


START = datetime(2026, 7, 14, 4, tzinfo=UTC)
END = datetime(2026, 7, 16, 12, tzinfo=UTC)


def test_stream_equals_batch_on_every_feature_and_trigger(world: dict[str, Any]) -> None:
    settings, batch = world["settings"], world["snapshots"]
    messages, window = replay_messages(settings, START, END)
    loop, bus, _, _ = stream(settings, messages)
    loop.process()
    report = compare(batch, requests_frame(bus.requests()), START, END - window.tick)
    assert report.ok, report.as_dict()
    assert report.matched_rows >= 150
    triggers = {request.trigger for request in bus.requests()}
    # Every kind of trigger is exercised: horizons, the cascade and the fog re-score.
    assert {"time:h240", "time:h30", "event:metar_fltcat"} <= triggers
    assert {"event:inbound_out", "event:inbound_in"} & triggers


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (datetime(2026, 7, 15, 0, tzinfo=UTC), datetime(2026, 7, 15, 18, tzinfo=UTC)),
        (datetime(2026, 7, 14, 13, 7, tzinfo=UTC), datetime(2026, 7, 15, 9, 53, tzinfo=UTC)),
    ],
)
def test_parity_holds_for_windows_that_start_mid_rotation(
    world: dict[str, Any], start: datetime, end: datetime
) -> None:
    """A replay's warm-up begins 48 h before its start, not at a month's start like the batch."""
    settings, batch = world["settings"], world["snapshots"]
    messages, window = replay_messages(settings, start, end)
    loop, bus, _, _ = stream(settings, messages)
    loop.process()
    report = compare(batch, requests_frame(bus.requests()), start, end - window.tick)
    assert report.ok, report.as_dict()


def test_parity_survives_a_processor_restart_mid_run(world: dict[str, Any]) -> None:
    settings, batch = world["settings"], world["snapshots"]
    messages, window = replay_messages(settings, START, END)
    first, first_bus, _, killed = stream(
        load_small_commit_settings(settings), messages, crash_after=len(messages) // 2
    )
    with pytest.raises(SystemExit):
        first.process()
    committed = killed.commits[-1]
    delivered = first_bus.requests(first_bus.delivered)
    second, second_bus, _, _ = stream(settings, messages, committed=committed)
    second.process()
    union = {r.request_id: r for r in [*delivered, *second_bus.requests()]}
    report = compare(batch, requests_frame(union.values()), START, END - window.tick)
    assert report.ok, report.as_dict()


def load_small_commit_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"stream": settings.stream.model_copy(update={"commit_every_messages": 25})}
    )


def test_airport_states_pushed_by_the_stream_equal_the_backfill_file(
    world: dict[str, Any],
) -> None:
    settings = world["settings"]
    messages, window = replay_messages(settings, START, END)
    loop, _, pusher, _ = stream(settings, messages)
    loop.process()
    batch = pd.read_parquet(airport_state_path(settings.data_path, "2026-07"))
    batch = batch.set_index(["airport", "event_timestamp"])
    compared = 0
    for state in pusher.states:
        if state.as_of > END - window.tick:
            continue
        row = batch.loc[(state.airport, pd.Timestamp(state.as_of))]
        for name, value in state.values.items():
            assert (pd.isna(value) and pd.isna(row[name])) or value == row[name], name
        compared += 1
    assert compared >= 3 * 4 * 24  # three airports, every 15 minutes, for more than a day


def test_the_comparison_catches_a_changed_value_and_a_missing_snapshot(
    world: dict[str, Any],
) -> None:
    """Negative control: the parity check would fail if the stream drifted from the batch."""
    settings, batch = world["settings"], world["snapshots"]
    messages, window = replay_messages(settings, START, END)
    loop, bus, _, _ = stream(settings, messages)
    loop.process()
    frame = requests_frame(bus.requests())
    changed = frame.copy()
    changed.loc[changed.index[0], "prop_delay_est_min"] = 999.0
    changed.loc[changed.index[1], "o_vis_sm"] = None
    report = compare(batch, changed.iloc[:-1], START, END - window.tick)
    assert not report.ok
    assert set(report.feature_mismatches) >= {"prop_delay_est_min"}
    assert len(report.only_batch) == 1
    assert report.as_dict()["features_compared"] == len(FEATURE_NAMES)


def test_the_kafka_check_names_a_missing_backfill() -> None:
    from cascade.common.config import load_settings
    from cascade.stream.parity import batch_frame

    with pytest.raises(FileNotFoundError, match="features backfill"):
        batch_frame(load_settings(), START, END)


def test_duplicate_stream_keys_are_refused(world: dict[str, Any]) -> None:
    settings, batch = world["settings"], world["snapshots"]
    messages, _ = replay_messages(settings, START, END)
    loop, bus, _, _ = stream(settings, messages)
    loop.process()
    frame = requests_frame(bus.requests())
    with pytest.raises(ValueError, match="share a key"):
        compare(batch, pd.concat([frame, frame.iloc[:1]]), START, END)
