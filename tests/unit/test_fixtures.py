"""The synthetic fixtures are what their generator writes, and hold the cases 08 §8 asks for."""

import csv
import importlib.util
import sys
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def generator() -> object:
    spec = importlib.util.spec_from_file_location("make_fixtures", FIXTURES / "make_fixtures.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_fixtures"] = module
    spec.loader.exec_module(module)
    return module


def test_committed_fixtures_equal_a_fresh_generation(tmp_path: Path) -> None:
    for path in generator().write_all(tmp_path):  # type: ignore[attr-defined]
        assert path.read_bytes() == (FIXTURES / path.name).read_bytes(), path.name


def test_bts_fixture_holds_every_special_case() -> None:
    with (FIXTURES / "bts_synthetic.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert 25 <= len(rows) <= 35
    assert {row["Origin"] for row in rows} | {row["Dest"] for row in rows} == {"AAA", "BBB", "CCC"}
    assert sum(row["Cancelled"] == "1.00" for row in rows) == 1
    assert sum(row["Diverted"] == "1.00" for row in rows) == 1
    assert sum(row["Tail_Number"] == "" for row in rows) == 1
    red_eye = [row for row in rows if row["Origin"] == "CCC" and row["CRSDepTime"] >= "2300"]
    assert red_eye and red_eye[0]["Dest"] == "AAA"


def test_metar_fixture_has_fog_at_the_hub() -> None:
    with (FIXTURES / "metar_AAA.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert any(float(row["vsby"]) < 1 for row in rows)
    assert any(row["wxcodes"] == "FG" for row in rows)
