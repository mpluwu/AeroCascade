"""``make restart-test``: kill the processor and scorer mid-run; nothing lost or doubled (T4.8).

A paced replay runs on the host while the script kills workers with SIGKILL, the failure that gives
a worker no chance to commit or to leave its consumer group, and starts them again:

1. the processor alone, about a quarter into the paced part;
2. the scorer alone, about halfway;
3. both together, about three quarters in.

When the run has ended and the predictions stop changing, three checks decide:

* **nothing lost, nothing changed:** the stored champion predictions equal the batch backfill of
  the window on every snapshot and every feature (``cascade.stream.parity``, as ``make parity``);
* **nothing duplicated:** each ``(flight, snapshot time, trigger, model version)`` is stored once;
* **nothing dead-lettered:** ``dlq.v1`` received no message during the run.

The result goes to ``reports/assets/restart_test.json``; exit 1 if a check fails. Needs
``make up-stream`` and the backfilled sample month.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any

SETTLE_S = 15.0
SETTLE_TIMEOUT_S = 300.0
HEALTH_TIMEOUT_S = 120.0


def compose(*args: str) -> str:
    """Run ``docker compose`` with both profiles and return its output."""
    command = ["docker", "compose", "--profile", "core", "--profile", "stream", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def container(service: str) -> str:
    """The container id of a compose service."""
    identifier = compose("ps", "-q", service)
    if not identifier:
        raise RuntimeError(f"{service} is not running: make up-stream")
    return identifier


def kill(services: list[str]) -> dict[str, str]:
    """SIGKILL the services' containers; return their ids for the restart."""
    ids = {service: container(service) for service in services}
    subprocess.run(
        ["docker", "kill", "--signal", "KILL", *ids.values()], check=True, capture_output=True
    )
    return ids


def start(ids: dict[str, str]) -> float:
    """Start the containers again (plain docker: compose would also start their dependencies) and
    wait until each reports healthy; return the seconds that took."""
    began = time.monotonic()
    subprocess.run(["docker", "start", *ids.values()], check=True, capture_output=True)
    deadline = began + HEALTH_TIMEOUT_S
    pending = set(ids.values())
    while pending and time.monotonic() < deadline:
        for identifier in list(pending):
            status = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.Health.Status}}", identifier],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if status == "healthy":
                pending.discard(identifier)
        time.sleep(1)
    if pending:
        raise RuntimeError(f"containers not healthy after {HEALTH_TIMEOUT_S} s: {pending}")
    return round(time.monotonic() - began, 1)


def wall_start(settings: Any, sim_run_id: str) -> tuple[datetime, float]:
    """Wait for the run to begin pacing; return the wall instant it began and its speed.

    The run is found by its id, not by creation time: Postgres's clock and the host's can differ.
    """
    from cascade.common.db import connect
    from cascade.common.timeutils import parse_utc

    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        with connect(settings.postgres) as connection:
            row = connection.execute(
                "SELECT notes, speed FROM cascade.sim_runs WHERE sim_run_id = %s", (sim_run_id,)
            ).fetchone()
        if row is not None and row[0] and "wall_start" in json.loads(row[0]):
            return parse_utc(json.loads(row[0])["wall_start"]), float(row[1])
        time.sleep(0.5)
    raise RuntimeError("the replay never started pacing")


def counts(settings: Any, sim_run_id: str) -> tuple[int, int]:
    """Stored champion rows of the run, and the distinct (flight, snapshot, trigger, version)."""
    from cascade.common.db import connect

    with connect(settings.postgres) as connection:
        row = connection.execute(
            """SELECT count(*), count(DISTINCT (flight_id, snapshot_time, trigger, model_version))
                 FROM cascade.predictions WHERE sim_run_id = %s AND NOT is_shadow""",
            (sim_run_id,),
        ).fetchone()
    return (int(row[0]), int(row[1])) if row else (0, 0)


def settle(settings: Any, sim_run_id: str) -> int:
    """Wait until the stored rows stop changing for ``SETTLE_S`` seconds; return their count."""
    deadline = time.monotonic() + SETTLE_TIMEOUT_S
    last, since = -1, time.monotonic()
    while time.monotonic() < deadline:
        current = counts(settings, sim_run_id)[0]
        if current != last:
            last, since = current, time.monotonic()
        elif time.monotonic() - since >= SETTLE_S and current > 0:
            return current
        time.sleep(1)
    raise RuntimeError("predictions did not settle")


def main() -> int:
    """Run the replay, kill and restart the workers on schedule, then check and write the asset."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--start", default="2026-07-16T12:00Z", help="sim start")
    parser.add_argument("--hours", type=float, default=6.0, help="simulated hours")
    parser.add_argument("--speed", type=float, default=120.0, help="replay speed")
    args = parser.parse_args()

    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging
    from cascade.common.timeutils import parse_utc
    from cascade.stream.parity import run_parity
    from cascade.stream.processor import DLQ_TOPIC
    from cascade.stream.replay_runner import run_replay, topic_end_offset
    from cascade.stream.sim_runs import new_run_id

    configure_logging("restart-test", level="WARNING")
    settings = get_settings()
    begin = parse_utc(args.start.replace("Z", "+00:00"))
    end = begin + timedelta(hours=args.hours)
    dlq_before = topic_end_offset(settings, DLQ_TOPIC)
    sim_run_id = new_run_id()
    errors: list[BaseException] = []

    def replay() -> None:
        try:
            run_replay(settings, begin, end, args.speed, sim_run_id=sim_run_id)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=replay, name="replay")
    thread.start()
    paced_from, speed = wall_start(settings, sim_run_id)
    paced_s = args.hours * 3600 / speed
    print(f"run {sim_run_id}: {paced_s:.0f} s paced at {speed:g}x", flush=True)
    kills: list[dict[str, Any]] = []
    for share, services in (
        (0.25, ["processor"]),
        (0.5, ["scorer"]),
        (0.75, ["processor", "scorer"]),
    ):
        due = paced_from.timestamp() + share * paced_s
        time.sleep(max(0.0, due - time.time()))
        ids = kill(services)
        killed_at = datetime.now(UTC)
        time.sleep(3)
        seconds = start(ids)
        kills.append(
            {
                "services": services,
                "killed_at": killed_at.isoformat(),
                "sim_time": (begin + (killed_at - paced_from) * speed).isoformat(),
                "back_healthy_after_s": seconds,
            }
        )
        print(f"killed {services} at {share:.0%}, healthy again after {seconds} s", flush=True)
    thread.join()
    if errors:
        raise errors[0]
    stored = settle(settings, sim_run_id)
    total, distinct = counts(settings, sim_run_id)
    parity = run_parity(settings, sim_run_id)
    dlq_after = topic_end_offset(settings, DLQ_TOPIC)
    checks = {
        "nothing_lost_or_changed": parity.ok,
        "nothing_duplicated": total == distinct,
        "nothing_dead_lettered": dlq_after == dlq_before,
    }
    document = {
        "sim_run_id": sim_run_id,
        "window": [begin.isoformat(), end.isoformat()],
        "speed": speed,
        "kills": kills,
        "stored_champion_predictions": stored,
        "distinct_snapshots_stored": distinct,
        "dlq_messages_during_run": dlq_after - dlq_before,
        "parity": parity.as_dict(),
        "checks": checks,
        "ok": all(checks.values()),
    }
    path = settings.reports_path / "assets" / "restart_test.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(json.dumps(checks), "->", path)
    return 0 if document["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
