"""The Streamlit page rendered headless with Streamlit's AppTest, on fake query results."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import cascade.dashboard
from cascade.dashboard.queries import RunView, rank

APP = str(Path(cascade.dashboard.__file__).with_name("app.py"))
RUN = RunView(
    sim_run_id="sim-20261107-abc123",
    status="running",
    speed=300.0,
    sim_start=datetime(2026, 7, 20, tzinfo=UTC),
    sim_end=datetime(2026, 7, 21, tzinfo=UTC),
    champion_version="2",
    sim_now=datetime(2026, 7, 20, 8, 12, tzinfo=UTC),
)


def table() -> pd.DataFrame:
    dep = pd.Timestamp("2026-07-20 10:00", tz="UTC")
    return rank(
        pd.DataFrame(
            {
                "flight_id": ["2026-07-20_UA_611_TPA_SFO_0642", "2026-07-20_UA_1_SFO_ORD_0300"],
                "origin": ["TPA", "SFO"],
                "dest": ["SFO", "ORD"],
                "tail_number": ["N1", "N2"],
                "sched_dep_utc": [dep, dep],
                "snapshot_time": [dep, dep],
                "horizon_min": [120, 120],
                "trigger": ["event:inbound_out", "time:h120"],
                "p_del15": [0.9, 0.1],
                "delay_q50_min": [40.0, 1.0],
                "delay_q90_min": [90.0, 20.0],
                "model_version": ["2", "2"],
            }
        ),
        1.0,
        0.5,
    )


@pytest.fixture
def fake_db(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"run": RUN, "table": table(), "readonly": []}

    @contextmanager
    def connect(
        postgres: Any, *, database: str | None = None, readonly: bool = False
    ) -> Iterator[None]:
        state["readonly"].append(readonly)
        yield None

    monkeypatch.setattr("cascade.common.db.connect", connect)
    monkeypatch.setattr("cascade.dashboard.queries.latest_run", lambda _connection: state["run"])
    monkeypatch.setattr(
        "cascade.dashboard.queries.at_risk", lambda _c, _run, _a, _b: state["table"]
    )
    return state


def test_header_and_ranked_table(fake_db: dict[str, Any]) -> None:
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert not page.exception
    metrics = {metric.label: metric.value for metric in page.metric}
    assert metrics["Sim run"] == RUN.sim_run_id
    assert metrics["Sim clock (UTC)"] == "2026-07-20 08:12"
    assert metrics["Champion"] == "v2"
    shown = page.dataframe[0].value
    assert list(shown["flight"]) == ["UA 611", "UA 1"]
    assert list(shown["delay_range"]) == ["40-90 min", "1-20 min"]
    assert shown["in_budget"].tolist() == [True, False]
    assert fake_db["readonly"] and all(fake_db["readonly"])  # the page only ever reads


def test_hub_filter_keeps_hub_departures(fake_db: dict[str, Any]) -> None:
    page = AppTest.from_file(APP, default_timeout=30).run()
    page.checkbox[0].check().run()
    assert list(page.dataframe[0].value["flight"]) == ["UA 1"]


def test_no_run_yet_says_how_to_start_one(fake_db: dict[str, Any]) -> None:
    fake_db["run"] = None
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert not page.exception
    assert "make replay" in page.info[0].value
