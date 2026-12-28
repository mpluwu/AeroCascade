"""Report assets: the diagram comes from the spec, tables and figures from the data (05 §9)."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from cascade.reporting.assets import (
    architecture_diagram,
    flight_tables,
    fltcat_table,
    plot_daily,
    plot_fltcat,
    plot_hubs,
)
from cascade.stream.latency import latency_stats

REPO_ROOT = Path(__file__).resolve().parents[2]


def flights() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "flight_id": ["a", "b", "c", "d", "e"],
            "flight_date_local": [date(2026, 7, 1)] * 3 + [date(2026, 7, 2)] * 2,
            "origin": ["SFO", "SFO", "ORD", "ORD", "XXX"],
            "cancelled": [False, False, False, True, False],
            "diverted": [False, False, False, False, False],
            "del15": pd.array([True, False, True, None, False], dtype="boolean"),
        }
    )


def test_architecture_diagram_is_the_spec_block() -> None:
    diagram = architecture_diagram(REPO_ROOT)
    assert diagram.startswith("flowchart LR")
    assert "replay producer" in diagram


def test_daily_and_hub_tables_leave_cancelled_flights_out_of_the_base_rate() -> None:
    daily, hubs = flight_tables(flights(), ("SFO", "ORD"))
    assert daily["flights"].tolist() == [3, 2]
    assert daily["cancelled"].tolist() == [0, 1]
    assert daily["base_rate"].tolist() == pytest.approx([2 / 3, 0.0])
    assert hubs.set_index("origin")["base_rate"].to_dict() == {"ORD": 1.0, "SFO": 0.5}


def test_fltcat_shares_sum_to_one_and_keep_every_category() -> None:
    metar = pd.DataFrame(
        {"station_iata": ["SFO", "SFO", "SFO", "ORD", "XXX"], "fltcat": [0.0, 0.0, 3.0, 1.0, 2.0]}
    )
    shares = fltcat_table(metar, ("SFO", "ORD")).set_index("hub")
    assert list(shares.columns) == ["VFR", "MVFR", "IFR", "LIFR"]
    assert shares.sum(axis=1).tolist() == pytest.approx([1.0, 1.0])
    assert shares.loc["SFO", "LIFR"] == pytest.approx(1 / 3)


def test_figures_are_written(tmp_path: Path) -> None:
    daily, hubs = flight_tables(flights(), ("SFO", "ORD"))
    plot_daily(daily, tmp_path / "daily.png")
    plot_hubs(hubs, 0.5, tmp_path / "hubs.png")
    shares = fltcat_table(pd.DataFrame({"station_iata": ["SFO"], "fltcat": [1.0]}), ("SFO",))
    plot_fltcat(shares, tmp_path / "fltcat.png")
    for name in ("daily.png", "hubs.png", "fltcat.png"):
        assert (tmp_path / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_latency_follows_the_pacing_formula_and_removes_the_clock_offset() -> None:
    sim_start = datetime(2026, 7, 15, 10, tzinfo=UTC)
    wall_start = datetime(2026, 11, 7, 12, tzinfo=UTC)
    # A trigger 60 simulated minutes in is due 12 wall seconds in at 300x.
    frame = pd.DataFrame(
        {
            "snapshot_time": [sim_start + timedelta(minutes=60)] * 2,
            "created_at": [
                wall_start + timedelta(seconds=14.5),
                wall_start + timedelta(seconds=13),
            ],
            "trigger": ["time:h120", "event:inbound_out"],
        }
    )
    stats = latency_stats(frame, sim_start, 300.0, wall_start, offset_s=0.5)
    assert stats["max_s"] == pytest.approx(2.0)
    assert stats["p50_s"] == pytest.approx(1.25)
    assert stats["share_within_5s"] == 1.0
    assert set(stats["by_trigger_p95_s"]) == {"time", "event"}


def test_evaluation_assets_come_from_the_latest_model_that_passed_the_initial_gate(
    tmp_path: Path,
) -> None:
    import json
    import os

    from cascade.common.config import load_settings
    from cascade.reporting.assets import evaluation_assets

    settings = load_settings()
    root = settings.reports_path / "eval"
    runs = (
        ("old", True, "initial"),
        ("new", True, "initial"),
        ("failed", False, "initial"),
        # A retrain's holdout gate, newer still (Drill C): not the paper's evaluation.
        ("retrain", True, "holdout"),
    )
    for index, (run, passed, gate) in enumerate(runs):
        report = root / run
        report.mkdir(parents=True)
        (report / "summary.md").write_text(f"# {run}\n")
        (report / "pr_curves.png").write_bytes(b"png")
        (report / "gate.json").write_text(json.dumps({"passed": passed, "gate": gate}))
        os.utime(report / "gate.json", (1_000 + index, 1_000 + index))
    entries = evaluation_assets(settings, tmp_path / "assets")
    names = {entry.path.name for entry in entries}
    assert names == {"summary.md", "pr_curves.png", "gate.json"}
    assert (tmp_path / "assets" / "eval" / "summary.md").read_text() == "# new\n"
    assert (
        evaluation_assets(
            load_settings(project={"reports_dir": str(tmp_path / "x")}), tmp_path / "other"
        )
        == []
    )


def test_the_manifest_lists_what_was_measured_and_names_what_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cascade.common.config import load_settings
    from cascade.reporting import assets as module

    settings = load_settings()
    monkeypatch.setattr(module, "data_overview", lambda *_: [])
    monkeypatch.setattr("cascade.reporting.data_report.build_data_report", lambda _settings: [])
    out = settings.reports_path / "assets"
    out.mkdir(parents=True, exist_ok=True)
    (out / "latency.json").write_text("{}", encoding="utf-8")
    module.build_assets(settings)
    listed, missing = (out / "MANIFEST.md").read_text("utf-8").split("Not written yet:")
    assert "`latency.json`" in listed and "`latency.json`" not in missing
    assert "`eval/ablations.csv`" in missing and "(make ablations)" in missing
    for name in module.MEASURED:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).touch()
    module.build_assets(settings)
    complete = (out / "MANIFEST.md").read_text("utf-8")
    assert "Not written yet" not in complete
    assert all(f"`{name}`" in complete for name in module.MEASURED)
