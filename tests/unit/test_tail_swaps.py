"""Tail-swap sensitivity on a small synthetic month: seeded, about 5%, and 0% changes nothing."""

import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from cascade.common.config import Settings, load_settings
from cascade.events.builder import build_event_log, read_events
from cascade.features.backfill import run_backfill
from cascade.normalize.flights import normalize_flights, processed_path
from cascade.normalize.metar import normalize_metar
from cascade.normalize.metar import processed_path as metar_path
from cascade.training import tail_swaps
from cascade.training.ablation import NoChampionError

REPO_ROOT = Path(__file__).resolve().parents[2]
AIRPORTS = pd.DataFrame(
    {"airport": ["SFO", "ORD"], "tz": ["America/Los_Angeles", "America/Chicago"]}
)


def bts_row(day: int, number: int, tail: int, origin: str, hour: int) -> dict[str, Any]:
    delay = float((day * 7 + tail * 13 + hour) % 50)
    return {
        "FlightDate": f"2026-03-{day:02d}",
        "Reporting_Airline": "UA",
        "Tail_Number": f"N{tail}",
        "Flight_Number_Reporting_Airline": str(number),
        "Origin": origin,
        "Dest": "ORD" if origin == "SFO" else "SFO",
        "CRSDepTime": f"{hour:02d}00",
        "CRSElapsedTime": "240.00",
        "Distance": "1846.00",
        "DepDelay": f"{delay:.2f}",
        "DepDelayMinutes": f"{delay:.2f}",
        "DepDel15": "1.00" if delay >= 15 else "0.00",
        "TaxiOut": "20.00",
        "AirTime": "200.00",
        "TaxiIn": "10.00",
        "ArrDelay": f"{delay:.2f}",
        "Cancelled": "0.00",
        "CancellationCode": None,
        "Diverted": "0.00",
        "CarrierDelay": None,
        "WeatherDelay": None,
        "NASDelay": None,
        "SecurityDelay": None,
        "LateAircraftDelay": None,
        "source_file": "m.zip",
        "source_row": 0,
    }


@pytest.fixture
def project(tmp_path: Path, local_mlflow: str) -> Settings:
    """Twelve days; ten aircraft a day, each flying out from SFO or ORD and back."""
    config = tmp_path / "configs" / "default.yaml"
    config.parent.mkdir()
    config.write_text(
        (REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    settings = load_settings(config_file=config, mlflow={"tracking_uri": local_mlflow})
    rows = []
    for day in range(2, 14):
        for tail in range(10):
            out, back = ("SFO", "ORD") if tail % 2 else ("ORD", "SFO")
            rows.append(bts_row(day, 100 + tail, tail, out, 6 + tail // 2))
            rows.append(bts_row(day, 200 + tail, tail, back, 15 + tail // 2))
    flights, _ = normalize_flights(pd.DataFrame(rows), AIRPORTS, settings)
    path = processed_path(settings.data_path, "2026-03")
    path.parent.mkdir(parents=True)
    flights.to_parquet(path)
    times = pd.date_range("2026-02-27", "2026-03-16", freq="1h").strftime("%Y-%m-%d %H:%M")
    frames = [
        normalize_metar(
            pd.DataFrame({"valid": times, "vsby": "10.00", "skyc1": "CLR", "metar": f"K{code}"}),
            station_iata=code,
            station_icao=f"K{code}",
            iem_sid=code,
            settings=settings,
        )
        for code in ("SFO", "ORD")
    ]
    metar_path(settings.data_path, 2026).parent.mkdir(parents=True)
    pd.concat(frames, ignore_index=True).to_parquet(metar_path(settings.data_path, 2026))
    build_event_log(settings, "2026-03", "2026-03")
    return settings


def register_champion(settings: Settings) -> None:
    """A champion that scores from the inbound delay; its class is local, so pickled by value."""

    class Propagation(mlflow.pyfunc.PythonModel):  # type: ignore[misc]
        def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> Any:
            delay = pd.to_numeric(model_input["prop_delay_est_min"]).fillna(0).to_numpy()
            return pd.DataFrame({"p_del15": 1 / (1 + np.exp(-(delay - 20) / 10))})

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    mlflow.set_experiment("cascade-del15")
    name = settings.registry.model_name
    with mlflow.start_run():
        mlflow.pyfunc.log_model(name="model", python_model=Propagation())
        uri = f"runs:/{mlflow.active_run().info.run_id}/model"
    version = mlflow.register_model(uri, name)
    MlflowClient().set_registered_model_alias(name, "champion", version.version)


def events_of(settings: Settings) -> pd.DataFrame:
    return read_events(
        settings.data_path,
        pd.Timestamp("2026-02-27", tz="UTC"),
        pd.Timestamp("2026-04-01", tz="UTC"),
    )


def data_files(settings: Settings) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in settings.data_path.rglob("*") if p.is_file()}


def test_about_five_percent_swap_and_the_seed_decides_which(project: Settings) -> None:
    flights = tail_swaps.month_flights(events_of(project), "2026-03")
    swaps = tail_swaps.choose_swaps(flights, 0.05, seed=1)
    assert len(swaps) == 2 * round(0.05 * len(flights) / 2)
    assert swaps == tail_swaps.choose_swaps(flights, 0.05, seed=1)
    assert swaps != tail_swaps.choose_swaps(flights, 0.05, seed=2)
    old = flights.set_index("flight_id").loc[list(swaps)]
    assert (old["tail_number"] != pd.Series(swaps)[old.index]).all()
    # Swapped in pairs: the same tails are flown, by other flights.
    assert sorted(old["tail_number"]) == sorted(swaps.values())


def test_the_swap_changes_only_the_chosen_flights_and_not_the_input(project: Settings) -> None:
    events = events_of(project)
    original = events.copy()
    swaps = tail_swaps.choose_swaps(tail_swaps.month_flights(events, "2026-03"), 0.05, seed=1)
    changed = tail_swaps.swap_events(events, swaps)
    pd.testing.assert_frame_equal(events, original)
    merged = events.merge(changed, on="event_id", suffixes=("", "_new"))
    differs = merged["entity_key"] != merged["entity_key_new"]
    assert set(merged.loc[differs, "flight_id"]) == set(swaps)


def test_replaying_unchanged_events_equals_the_backfill(project: Settings) -> None:
    frame = tail_swaps.replay(project, events_of(project), "2026-03", None)
    pd.testing.assert_frame_equal(frame, run_backfill(project, "2026-03", "2026-03"))


def test_no_swap_gives_exactly_the_original_score(project: Settings) -> None:
    register_champion(project)
    result = tail_swaps.run_tail_swaps(project, "2026-03", fraction=0.0)
    assert result["flights_swapped"] == result["rows_with_changed_features"] == 0
    assert result["pr_auc_swapped"] == result["pr_auc_original"]
    assert (result["delta_pr_auc"], result["delta_low"], result["delta_high"]) == (0, 0, 0)


def test_the_same_seed_gives_the_same_files_and_data_is_untouched(project: Settings) -> None:
    register_champion(project)
    before = data_files(project)
    first = tail_swaps.run_tail_swaps(project, "2026-03")
    assert first["rows_with_changed_features"] > 0
    assert first == tail_swaps.run_tail_swaps(project, "2026-03")
    assert data_files(project) == before
    out = project.reports_path / "assets" / "eval"
    assert json.loads((out / "tail_swaps.json").read_text(encoding="utf-8")) == first
    table = pd.read_csv(out / "tail_swaps.csv")
    assert list(table["variant"]) == ["original", "tail_swaps"]


def test_it_refuses_a_training_month_and_a_missing_champion(project: Settings) -> None:
    with pytest.raises(ValueError, match="not a test month"):
        tail_swaps.run_tail_swaps(project, "2024-03")
    with pytest.raises(NoChampionError, match="make initial-gate"):
        tail_swaps.run_tail_swaps(project, "2026-03")
