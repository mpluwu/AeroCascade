"""Demo tooling (chapter 09 sections 2 to 4): the day ranking and the checks before a demo."""

from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx
import pandas as pd
import pytest

from cascade.common.config import Settings, load_settings
from cascade.common.health import CheckResult, run_checks
from cascade.reporting import demo_days
from cascade.stream import demo

ZONES = {"SFO": "America/Los_Angeles", "EWR": "America/New_York"}
FOG, STORM, QUIET = date(2026, 7, 20), date(2026, 7, 21), date(2026, 7, 22)


def metar() -> pd.DataFrame:
    """SFO fog 04:00 to 08:59 local on day one; an EWR storm on day two; LIFR elsewhere."""
    rows = []
    for hour in range(24):
        moment = datetime(2026, 7, 20, 7, tzinfo=UTC) + timedelta(hours=hour)  # 00:00 PDT
        rows.append(("SFO", moment, 3.0 if 4 <= hour < 9 else 0.0))
        rows.append(("SFO", moment + timedelta(minutes=20), 2.0 if 4 <= hour < 9 else None))
    rows.append(("EWR", datetime(2026, 7, 21, 20, 10, tzinfo=UTC), 2.0))  # 16:10 EDT
    rows.append(("DEN", datetime(2026, 7, 22, 18, tzinfo=UTC), 3.0))  # not a hub here
    return pd.DataFrame(rows, columns=["station_iata", "obs_time_utc", "fltcat"])


def flights() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "flight_date_local": [FOG] * 3 + [STORM] * 2 + [QUIET] * 2,
            "cancelled": [False, False, True, False, False, False, False],
            "del15": pd.array([True, False, None, True, True, False, False], dtype="boolean"),
            "cause_weather_min": [90.0, None, None, 20.0, 30.0, None, None],
            "cause_late_aircraft_min": [40.0, None, None, None, 60.0, None, None],
        }
    )


def test_ifr_hours_count_local_hours_from_five_once_each() -> None:
    hours = demo_days.hub_ifr_hours(metar(), ZONES, ("SFO", "EWR"))
    found = {(row.day, row.hub): row.ifr_hours for row in hours.itertuples()}
    # Fog from 04:00 to 08:59: 05, 06, 07 and 08 count, two reports in one hour count once.
    assert found == {(FOG, "SFO"): 4, (STORM, "EWR"): 1}


def test_days_rank_by_hub_weather_and_the_delay_it_caused() -> None:
    ranked = demo_days.rank_days(flights(), demo_days.hub_ifr_hours(metar(), ZONES, tuple(ZONES)))
    assert list(ranked["day"]) == [FOG, STORM, QUIET]
    best = ranked.iloc[0]
    assert (best["worst_hub"], best["hubs"], best["weather_min"]) == ("SFO", "SFO 4 h", 90.0)
    assert best["delayed_share"] == pytest.approx(0.5)  # the cancelled flight has no delay
    assert demo_days.describe(best) == (
        "IFR or worse at SFO 4 h; 90 min of weather delay, 40 min from late aircraft; "
        "50% of 3 flights left 15+ min late"
    )
    assert ranked.iloc[2]["hubs"] == ""


def test_the_replay_starts_at_five_where_the_weather_is() -> None:
    assert demo_days.start_of(FOG, ZONES["SFO"]) == datetime(2026, 7, 20, 12, tzinfo=UTC)
    assert demo_days.start_of(FOG, ZONES["EWR"]) == datetime(2026, 7, 20, 9, tzinfo=UTC)


@pytest.fixture
def ranked_settings() -> Settings:
    """Settings whose data folder holds the days above and one from before the replay period."""
    settings = load_settings(
        splits={"replay": ["2026-07-20", None]},
        scope={"hubs": ["SFO", "EWR"], "data_end": "2026-07"},
    )
    from cascade.normalize.flights import processed_path
    from cascade.normalize.metar import processed_path as metar_path

    early = flights().head(1).assign(flight_date_local=date(2026, 7, 4), cause_weather_min=9999.0)
    for path, frame in (
        (processed_path(settings.data_path, "2026-07"), pd.concat([flights(), early])),
        (metar_path(settings.data_path, 2026), metar()),
        (
            settings.data_path / "reference" / "airports.parquet",
            pd.DataFrame({"airport": list(ZONES), "tz": list(ZONES.values())}),
        ),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    demo_days.find_demo_days(settings)
    return settings


def test_the_ranking_is_written_for_make_demo_to_read(ranked_settings: Settings) -> None:
    text = (ranked_settings.reports_path / "assets" / "demo_days.md").read_text("utf-8")
    assert "The 3 best of 3 replay days" in text
    assert "2026-07-04" not in text  # before the replay period: the model trained on such days
    assert "1. **2026-07-20 (Mon)**" in text and "`make demo DAY=2026-07-20`" in text
    best = demo.choose_day(ranked_settings, None)
    assert best == demo.DemoDay("2026-07-20", datetime(2026, 7, 20, 12, tzinfo=UTC), "SFO")
    assert demo.choose_day(ranked_settings, "2026-07-21").hub == "EWR"
    with pytest.raises(demo.DemoDayError, match="2026-07-04 is not a replay day"):
        demo.choose_day(ranked_settings, "2026-07-04")


def test_without_a_ranking_the_demo_says_what_to_run() -> None:
    with pytest.raises(demo.DemoDayError, match="make demo-days"):
        demo.choose_day(load_settings(), None)


# --- The checks ----------------------------------------------------------------------------------

START = datetime(2026, 7, 20, 12, tzinfo=UTC)
END = START + timedelta(hours=18)


@pytest.fixture
def stack(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A stack that answers everything; tests break one part of it."""
    state: dict[str, Any] = {"down": set(), "models": [{"alias": "champion", "version": "4"}]}

    def answer(url: str) -> httpx.Response:
        if any(port in url for port in state["down"]):
            raise httpx.ConnectError("refused")
        return httpx.Response(
            200, json={"models": state["models"]}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(demo.httpx, "get", lambda url, **_: answer(url))
    monkeypatch.setattr(demo.httpx, "post", lambda url, **_: answer(url))
    idle = CheckResult("no other replay", True, "none is running")
    monkeypatch.setattr(demo, "check_no_active_run", lambda _settings: idle)
    return state


def results(settings: Settings) -> dict[str, CheckResult]:
    checks = demo.demo_checks(settings, START, END)
    return {result.name: result for result in run_checks(checks, settings)}


def with_events(*months: str) -> Settings:
    settings = load_settings()
    for month in months:
        path = settings.data_path / "events" / f"{month}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return settings


def test_a_healthy_stack_passes_every_check(stack: dict[str, Any]) -> None:
    found = results(with_events("2026-07"))
    assert all(result.ok for result in found.values()), found
    assert found["scoring service"].detail == "champion v4"
    assert list(found)[-1] == "no other replay"


def test_each_missing_part_fails_its_own_check(stack: dict[str, Any]) -> None:
    stack["down"] = {":8002"}
    stack["models"] = [{"alias": "challenger", "version": "7"}]
    found = results(with_events())
    failed = {name for name, result in found.items() if not result.ok}
    assert failed == {"scorer", "scoring service", "event log"}
    assert "2026-07" in found["event log"].detail


def test_the_warm_up_needs_the_month_before() -> None:
    settings = with_events("2026-08")
    first = datetime(2026, 8, 1, 12, tzinfo=UTC)
    result = demo.check_events(settings, first, first + timedelta(hours=18))
    assert not result.ok and "2026-07" in result.detail


def test_the_script_names_the_hub_the_pages_and_the_length() -> None:
    day = demo.DemoDay("2026-07-20", START, "SFO")
    lines = demo.script_lines(load_settings(), day, END, 300.0)
    assert lines[0] == "2026-07-20: 12:00 to 21 Jul 06:00 UTC at 300x, about 4 min"
    text = "\n".join(lines)
    assert "watch SFO" in text
    for page in ("/at-risk", "/rotation", "/health", "/what-if", ":3001"):
        assert page in text


def test_the_demo_command_starts_nothing_when_a_check_fails(
    ranked_settings: Settings, stack: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from cascade.cli import app

    monkeypatch.setattr("cascade.common.config.get_settings", lambda: ranked_settings)
    # The real call would leave the whole test process logging into this runner's closed stream.
    monkeypatch.setattr("cascade.common.logs.configure_logging", lambda *_a, **_k: None)
    started: list[object] = []
    monkeypatch.setattr(
        "cascade.stream.replay_runner.run_replay",
        lambda _s, start, end, speed: started.append((start, end, speed)) or "sim-x",
    )
    monkeypatch.setattr("cascade.stream.latency.wait_until_drained", lambda *_, **__: 7)
    refused = CliRunner().invoke(app, ["demo", "run"])
    assert refused.exit_code == 1 and not started
    assert "no events for 2026-07" in refused.output
    events = ranked_settings.data_path / "events" / "2026-07.parquet"
    events.parent.mkdir(parents=True, exist_ok=True)
    events.touch()
    assert CliRunner().invoke(app, ["demo", "run", "--check-only"]).exit_code == 0
    assert not started
    done = CliRunner().invoke(app, ["demo", "run", "--speed", "600"])
    assert done.exit_code == 0, done.output
    assert started == [(START, END, 600.0)]
    assert "7 predictions stored" in done.output
