"""``make smoke``: the whole pipeline on synthetic fixtures, with no network and no docker (08 §8).

It runs every layer in a scratch project, in the order the real pipeline runs them, and fails
loudly if one of them breaks or if a cross-layer promise does not hold:

1. ingest: the fixture CSV is zipped where a BTS download would land, then filtered;
2. reference: the three synthetic airports with their time zones and stations;
3. normalize flights and METAR;
4. build the event log;
5. backfill feature snapshots;
6. train model v0 and register it as champion in a sqlite MLflow store;
7. serve: the BentoML scoring function with the champion loaded through the registry alias;
8. stream: replay planned with clock ticks, through ``InMemoryBus`` in the Kafka wire format,
   processor, scorer (with an in-process service behind an HTTP mock) and label sink.

Checks: every snapshot is point-in-time correct, the stream produces exactly the batch backfill's
snapshots for the replayed window, with identical feature values (``cascade.stream.parity``),
cascade re-scores happen, the scorer stores one row per request and a replay of the same batch adds
none, and labels are written.

``build_world`` (steps 1 to 5) is also what ``tests/unit/test_parity.py`` builds its world with.

Real Kafka, Postgres and BentoML are left out on purpose: CI has no docker (08 section 7), and
``make demo-skeleton`` exercises them.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
MONTH = "2026-07"
WINDOW_START = datetime(2026, 7, 14, 4, tzinfo=UTC)
WINDOW_END = datetime(2026, 7, 16, 12, tzinfo=UTC)
SMALL_LGBM = {
    "n_estimators": 40,
    "early_stopping_rounds": 10,
    "min_data_in_leaf": 3,
    "num_leaves": 7,
}


class SmokeFailure(AssertionError):
    """A step ran but broke one of the promises the smoke test checks."""


def check(condition: bool, message: str) -> None:
    """Fail the smoke run with a readable message."""
    if not condition:
        raise SmokeFailure(message)


def step(title: str) -> None:
    """Print a step header; the smoke run is read by people in CI logs."""
    print(f"--- {title}", flush=True)


def load_fixture_module() -> object:
    """Import ``tests/fixtures/make_fixtures.py``, which is a script rather than a package."""
    spec = importlib.util.spec_from_file_location("make_fixtures", FIXTURES / "make_fixtures.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_fixtures"] = module
    spec.loader.exec_module(module)
    return module


def project(workdir: Path):  # type: ignore[no-untyped-def]
    """Create a scratch project and return its settings, pointed at the synthetic world."""
    from cascade.common.config import load_settings

    (workdir / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO_ROOT / "configs" / "default.yaml", workdir / "configs" / "default.yaml")
    (workdir / "configs" / "station_overrides.yaml").write_text("overrides: {}\n", encoding="utf-8")
    from mlflow.tracking import MlflowClient

    # Without an explicit artifact location MLflow writes under ./mlruns of the current directory,
    # which is the repository when `make smoke` runs.
    tracking_uri = f"sqlite:///{workdir / 'mlflow.db'}"
    MlflowClient(tracking_uri=tracking_uri).create_experiment(
        "cascade-del15", artifact_location=(workdir / "mlartifacts").as_uri()
    )
    return load_settings(
        config_file=workdir / "configs" / "default.yaml",
        env_file="/dev/null",
        scope={"hubs": ["AAA"], "sample_month": MONTH},
        training={
            "lgbm": SMALL_LGBM,
            "skeleton_train_days": 14,
            "horizon_sampling": {"default": 1.0},
        },
        mlflow={"tracking_uri": tracking_uri},
        monitoring={"reference_rows": 100},
    )


def build_world(workdir: Path) -> dict[str, object]:
    """Steps 1 to 5: a scratch project holding the synthetic month up to its feature snapshots.

    Returns the settings and what later steps and the summary need.
    """
    import pandas as pd

    from cascade.events.builder import build_event_log
    from cascade.features.backfill import backfill, snapshots_path
    from cascade.ingest.bts import filter_zip, interim_path, zip_path
    from cascade.ingest.iem_metar import raw_path
    from cascade.normalize.flights import normalize_month
    from cascade.normalize.metar import normalize_year

    settings = project(workdir)
    data = settings.data_path
    fixtures = load_fixture_module()
    generated = workdir / "fixtures"
    fixtures.write_all(generated)  # type: ignore[attr-defined]

    step("1 ingest: zip the fixture where a download would land, filter the carrier")
    archive = zip_path(data, MONTH)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(
            generated / "bts_synthetic.csv",
            "On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2026_7.csv",
        )
    filtered = filter_zip(archive, settings.scope.carriers)
    interim_path(data, MONTH).parent.mkdir(parents=True, exist_ok=True)
    filtered.to_parquet(interim_path(data, MONTH), index=False)
    check(len(filtered) >= 25, f"expected about 27 legs, got {len(filtered)}")

    step("2 reference: airports and stations")
    reference = data / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    zones = {code: zone for code, (zone, _, _) in fixtures.AIRPORTS.items()}  # type: ignore[attr-defined]
    pd.DataFrame({"airport": list(zones), "tz": list(zones.values())}).to_parquet(
        reference / "airports.parquet"
    )
    pd.DataFrame(
        {
            "airport": list(zones),
            "icao": [f"K{c}" for c in zones],
            "iem_sid": list(zones),
            "rule": "code",
        }
    ).to_parquet(reference / "station_map.parquet")
    for code in zones:
        target = raw_path(data, code, 2026)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(generated / f"metar_{code}.csv", target)

    step("3 normalize flights and METAR")
    report = normalize_month(settings, MONTH)
    check(report.rows_out == report.rows_in, f"rows dropped: {report.as_dict()}")
    check(
        report.cancelled == 1 and report.diverted == 1,
        "the cancellation and diversion must survive",
    )
    check(
        report.time_consistency == 1.0, f"OOOI disagrees with ArrDelay: {report.time_consistency}"
    )
    observations, missing = normalize_year(settings, 2026)
    check(not missing and observations == 3 * 144, f"METAR: {observations} rows, missing {missing}")

    step("4 event log")
    partitions = build_event_log(settings, MONTH, MONTH)
    rebuilt = build_event_log(settings, MONTH, MONTH)
    check(
        [p.content_hash for p in partitions] == [p.content_hash for p in rebuilt],
        "event log is not deterministic",
    )

    step("5 feature backfill")
    [result] = backfill(settings, MONTH, MONTH)
    snapshots = pd.read_parquet(snapshots_path(data, MONTH))
    check(result.rows > 100, f"too few snapshots: {result.rows}")
    check(
        bool((snapshots["max_source_time"] <= snapshots["snapshot_time"]).all()),
        "a snapshot read its future",
    )
    check(
        (snapshots["trigger"] == "event:metar_fltcat").any(), "the AAA fog never re-scored a flight"
    )
    check(
        snapshots["trigger"].str.startswith("event:inbound").any(), "no cascade re-score happened"
    )
    return {
        "settings": settings,
        "report": report,
        "observations": observations,
        "partitions": partitions,
        "result": result,
        "snapshots": snapshots,
    }


def run(workdir: Path) -> dict[str, object]:
    """Run every step; return the numbers the summary prints."""
    import httpx

    from cascade.common.timeutils import to_iso_utc
    from cascade.events.builder import iter_envelopes, read_events
    from cascade.events.bus import InMemoryBus, decode_event, encode_event
    from cascade.events.schemas import EventType
    from cascade.serving.model_manager import ModelManager
    from cascade.serving.schemas import ScoreRequest
    from cascade.serving.service import score_batch
    from cascade.stream.label_sink import statements_for
    from cascade.stream.parity import compare, requests_frame
    from cascade.stream.processor import ProcessorCore
    from cascade.stream.replay import ReplayWindow, plan, run_marker
    from cascade.stream.scorer import BentoClient, ScorerCore
    from cascade.training.train import train_skeleton

    world = build_world(workdir)
    settings = world["settings"]
    report, observations = world["report"], world["observations"]
    partitions, result, snapshots = world["partitions"], world["result"], world["snapshots"]
    data = settings.data_path  # type: ignore[attr-defined]

    step("6 train model v0 and register the champion")
    trained = train_skeleton(settings, MONTH)
    check(trained.model_version == "1", f"unexpected registered version {trained.model_version}")

    step("7 serve through the registry alias")
    models = ModelManager.from_settings(settings)
    check(models.refresh(), "the champion did not load")
    champion = models.get(settings.registry.champion_alias)

    def bento(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        answers = score_batch(
            champion, [ScoreRequest.model_validate(item) for item in body["requests"]]
        )
        return httpx.Response(200, json=[a.model_dump(mode="json") for a in answers])

    step("8 stream: replay plan, processor, scorer and label sink over InMemoryBus")
    run_id = "sim-smoke-000000"
    window = ReplayWindow(
        sim_run_id=run_id,
        start=WINDOW_START,
        end=WINDOW_END,
        speed=1.0,
        warmup=timedelta(hours=settings.replay.warmup_hours),
        tick=timedelta(minutes=settings.events.clock_tick_min),
    )
    events = list(iter_envelopes(read_events(data, WINDOW_START - window.warmup, WINDOW_END)))
    warmup, paced = plan(window, events)
    start = run_marker(
        window,
        EventType.RUN_START,
        warmup[0].available_at if warmup else WINDOW_START,
        {
            "sim_run_id": run_id,
            "sim_start": to_iso_utc(WINDOW_START),
            "sim_end": to_iso_utc(WINDOW_END),
            "speed": 1.0,
            "config_hash": settings.config_hash(),
        },
    )
    end = run_marker(
        window, EventType.RUN_END, WINDOW_END, {"sim_run_id": run_id, "status": "finished"}
    )
    bus = InMemoryBus()
    for event in [start, *warmup, *paced, end]:
        bus.publish(settings.replay.topic, *encode_event(event))
    core = ProcessorCore(settings, run_id)
    requests = []
    statements = []
    for message in bus.consume([settings.replay.topic], "smoke"):
        event = decode_event(message.value)
        requests.extend(core.handle(event))
        statements.extend(statements_for(event))
    check(core.finished, "the processor never saw RUN_END")

    parity = compare(snapshots, requests_frame(requests), WINDOW_START, WINDOW_END - window.tick)
    check(parity.ok, f"parity: {json.dumps(parity.as_dict())}")

    class Sink:
        def __init__(self) -> None:
            self.rows: dict[str, object] = {}

        def write(self, rows: list[object]) -> None:
            for row in rows:
                self.rows.setdefault(row.prediction_id, row)  # type: ignore[attr-defined]

    sink = Sink()
    scorer = ScorerCore(BentoClient(settings, transport=httpx.MockTransport(bento)), sink)
    for index in range(0, len(requests), settings.scorer.max_batch):
        scorer.process(requests[index : index + settings.scorer.max_batch])
    stored = len(sink.rows)
    scorer.process(
        requests[: settings.scorer.max_batch]
    )  # a crash before the commit replays a batch
    check(len(sink.rows) == stored == len(requests), "duplicates or lost predictions")
    labels = [s for s in statements if "cascade.labels" in s.sql]
    check(len(labels) > 10, f"too few label writes: {len(labels)}")

    return {
        "legs": report.rows_out,
        "metar": observations,
        "events": sum(p.rows for p in partitions),
        "snapshots": result.rows,
        "valid_pr_auc_h120": round(
            float(trained.metrics.get("valid_pr_auc_h120", float("nan"))), 3
        ),
        "stream_requests": len(requests),
        "parity_rows": parity.matched_rows,
        "predictions": stored,
        "label_writes": len(labels),
    }


def main() -> int:
    """Run in a temporary directory unless ``--workdir`` keeps the output for inspection."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--workdir", type=Path, help="keep everything in this directory")
    args = parser.parse_args()
    from cascade.common.logs import configure_logging

    configure_logging("smoke", level="WARNING")
    if args.workdir is not None:
        summary = run(args.workdir)
    else:
        with tempfile.TemporaryDirectory(prefix="cascade-smoke-") as scratch:
            summary = run(Path(scratch))
    print("smoke passed:", json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
