"""The anomaly calendar is well formed; whether its dates are right is for a person (T2.7)."""

from datetime import date
from pathlib import Path

import yaml

from cascade.common.config import load_settings
from cascade.reporting.data_report import load_anomalies

FILE = Path(__file__).resolve().parents[2] / "configs" / "anomalies.yaml"


def entries() -> list[dict[str, object]]:
    loaded = yaml.safe_load(FILE.read_text(encoding="utf-8"))
    items: list[dict[str, object]] = loaded["anomalies"]
    return items


def test_every_entry_has_dates_a_status_and_a_source() -> None:
    for item in entries():
        assert {"name", "start", "end", "airports", "status", "sources"} <= set(item), item
        assert item["status"] in {"proposed", "confirmed"}, item["name"]
        assert item["sources"], item["name"]
        assert date.fromisoformat(str(item["start"])) <= date.fromisoformat(str(item["end"]))


def test_every_entry_falls_inside_the_data_window() -> None:
    scope = load_settings().scope
    for item in entries():
        assert scope.data_start <= str(item["start"])[:7] <= scope.data_end, item["name"]


def test_names_are_unique_and_the_loader_reads_them_all() -> None:
    names = [item["name"] for item in entries()]
    assert len(names) == len(set(names))
    assert [a.name for a in load_anomalies(FILE)] == names


def test_a_missing_calendar_means_no_bands(tmp_path: Path) -> None:
    assert load_anomalies(tmp_path / "absent.yaml") == []


def test_report_figures_only_take_confirmed_entries(tmp_path: Path) -> None:
    calendar = tmp_path / "anomalies.yaml"
    calendar.write_text(
        "anomalies:\n"
        "  - {name: a, start: '2024-01-01', end: '2024-01-02', status: proposed}\n"
        "  - {name: b, start: '2024-02-01', end: '2024-02-02', status: confirmed}\n",
        encoding="utf-8",
    )
    assert [a.name for a in load_anomalies(calendar)] == ["a", "b"]
    assert [a.name for a in load_anomalies(calendar, confirmed_only=True)] == ["b"]
