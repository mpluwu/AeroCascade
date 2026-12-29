"""``make demo``: check that everything the demo shows is up, then replay the demo day (09 §3-4).

The checks come first because a dead service is found in a second here and in the middle of the
talk otherwise. Nothing starts unless all of them pass. The replay itself is the same one as
``make replay``, so a rehearsal and the demo run exactly what the tests cover.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta

import httpx

from cascade.common.config import Settings
from cascade.common.health import Check, CheckResult
from cascade.common.timeutils import parse_utc

DASHBOARD_URL = "http://localhost:8501"


class DemoDayError(ValueError):
    """The demo day is unknown: no ranking yet, or the day is not in it."""


@dataclass(frozen=True)
class DemoDay:
    """One ranked day: where the replay starts and which hub to watch."""

    day: str
    start: datetime
    hub: str


def choose_day(settings: Settings, day: str | None) -> DemoDay:
    """Return the named day, or the best one, from the ranking ``make demo-days`` wrote."""
    path = settings.reports_path / "assets" / "demo_days.csv"
    if not path.is_file():
        raise DemoDayError("no ranking yet: run make demo-days first")
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    chosen = [row for row in rows if day is None or row["day"] == day]
    if not chosen:
        raise DemoDayError(f"{day} is not a replay day; {path} lists them")
    row = chosen[0]
    return DemoDay(row["day"], parse_utc(row["start_utc"].replace("Z", "+00:00")), row["worst_hub"])


def _answers(name: str, url: str, settings: Settings) -> CheckResult:
    """Whether a health endpoint says 200."""
    try:
        response = httpx.get(url, timeout=settings.health.client_timeout_s)
    except httpx.HTTPError as error:
        return CheckResult(name, False, f"{url} does not answer ({type(error).__name__})")
    ok = response.status_code == 200
    return CheckResult(name, ok, "running" if ok else f"{url} answers {response.status_code}")


def check_models(settings: Settings) -> CheckResult:
    """BentoML answers and has a champion loaded; the detail names every loaded version."""
    url = f"{settings.scorer.bento_url.rstrip('/')}/model_info"
    try:
        response = httpx.post(url, json={}, timeout=settings.health.client_timeout_s)
        response.raise_for_status()
        loaded = {item["alias"]: item["version"] for item in response.json()["models"]}
    except (httpx.HTTPError, KeyError, ValueError) as error:
        return CheckResult("scoring service", False, f"{url}: {type(error).__name__}")
    champion = settings.registry.champion_alias
    names = ", ".join(f"{alias} v{version}" for alias, version in loaded.items())
    return CheckResult("scoring service", champion in loaded, names or "no model loaded")


def check_no_active_run(settings: Settings) -> CheckResult:
    """No replay is running: two at once would mix on the same topic."""
    from cascade.common.db import connect
    from cascade.stream.sim_runs import active_run

    with connect(settings.postgres) as connection:
        run = active_run(connection)
    if run is None:
        return CheckResult("no other replay", True, "none is running")
    return CheckResult(
        "no other replay", False, f"{run.sim_run_id} is {run.status}: run make replay-stop"
    )


def check_events(settings: Settings, start: datetime, end: datetime) -> CheckResult:
    """The event log covers the replay and its warm-up."""
    from cascade.common.timeutils import month_range
    from cascade.events.builder import partition_path

    first = start - timedelta(hours=settings.replay.warmup_hours)
    months = month_range(first.strftime("%Y-%m"), end.strftime("%Y-%m"))
    missing = [m for m in months if not partition_path(settings.data_path, m).is_file()]
    if missing:
        return CheckResult("event log", False, f"no events for {', '.join(missing)}")
    return CheckResult("event log", True, f"covers {start:%Y-%m-%d}")


def demo_checks(settings: Settings, start: datetime, end: datetime) -> dict[str, Check]:
    """Everything the demo script shows, in the order a person would look for the fault."""
    urls = {
        "stream processor": f"{settings.dashboard.processor_url.rstrip('/')}/healthz",
        "scorer": f"{settings.dashboard.scorer_url.rstrip('/')}/healthz",
        "monitor": f"http://localhost:{settings.monitoring.service_port}/healthz",
        "dashboard": f"{DASHBOARD_URL}/_stcore/health",
    }

    def answers(name: str, url: str) -> Check:
        return lambda current: _answers(name, url, current)

    return {
        "scoring service": check_models,
        **{name: answers(name, url) for name, url in urls.items()},
        "event log": lambda current: check_events(current, start, end),
        "no other replay": check_no_active_run,
    }


def script_lines(settings: Settings, day: DemoDay, end: datetime, speed: float) -> list[str]:
    """What to show and in which order, printed before the replay starts (09 section 3)."""
    minutes = (end - day.start).total_seconds() / speed / 60
    grafana = settings.dashboard.links.get("grafana", "")
    return [
        f"{day.day}: {day.start:%H:%M} to {end:%d %b %H:%M} UTC at {speed:g}x, "
        f"about {minutes:.0f} min",
        f"  1. Network        {DASHBOARD_URL}  watch {day.hub}: a darker circle is worse weather",
        f"  2. At-risk        {DASHBOARD_URL}/at-risk  its flights climb the alert list, with why",
        f"  3. Rotation       {DASHBOARD_URL}/rotation  pick one and follow the delay leg by leg",
        f"  4. Health         {DASHBOARD_URL}/health  scores, data quality, drift and alerts",
        f"  5. Grafana        {grafana}  latency, consumer lag, model quality",
        f"  6. What-if        {DASHBOARD_URL}/what-if  a late inbound against an on-time one",
        "Stop early with make replay-stop.",
    ]
