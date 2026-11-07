"""BentoML service contract (08 §7), called on the service class directly, with a fake model."""

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest
from bentoml.exceptions import ServiceUnavailable, UnprocessableEntity

from cascade.features.schema import FEATURE_NAMES
from cascade.serving import service as service_module
from cascade.serving.model_manager import LoadedModel, ModelManager, ModelNotLoadedError
from cascade.serving.schemas import ScoreRequest
from cascade.serving.service import CascadeScorer

SCHEMA = {
    "version": "fs_v1",
    "features": list(FEATURE_NAMES),
    "schema_hash": "abc",
    "categories": {},
}


class FakeModel:
    """Scores ``prop_delay_est_min / 100`` and remembers what it was given."""

    def __init__(self) -> None:
        self.frames: list[pd.DataFrame] = []

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        self.frames.append(frame)
        p = (pd.to_numeric(frame["prop_delay_est_min"]).fillna(0) / 100).clip(0, 1)
        return pd.DataFrame({"p_del15": p, "delay_q50_min": p * 10, "delay_q90_min": p * 30})


def loaded(version: str = "7", model: Any = None) -> LoadedModel:
    return LoadedModel(
        "cascade-del15",
        "champion",
        version,
        "run",
        SCHEMA,
        model or FakeModel(),
        datetime(2026, 7, 15, tzinfo=UTC),
    )


def manager(versions: list[str], fail_on: set[str] | None = None) -> ModelManager:
    def resolve(alias: str) -> tuple[str, str | None]:
        return versions[0], "run"

    def load(alias: str, version: str) -> LoadedModel:
        if version in (fail_on or set()):
            raise OSError("artifact store down")
        return loaded(version)

    return ModelManager("cascade-del15", ["champion"], resolve, load)


@pytest.fixture
def scorer(monkeypatch: pytest.MonkeyPatch) -> Any:
    def build() -> ModelManager:
        models = manager(["7"])
        models.refresh()
        return models

    monkeypatch.setattr(service_module, "build_model_manager", build)
    return CascadeScorer.inner()


def request(flight_id: str, propagated: float | None = 50.0, **overrides: Any) -> ScoreRequest:
    features: dict[str, Any] = dict.fromkeys(FEATURE_NAMES, 1.0)
    features.update(origin="SFO", dest="ORD", carrier="UA", prop_delay_est_min=propagated)
    values = {
        "request_id": f"r-{flight_id}",
        "flight_id": flight_id,
        "feature_schema_version": "fs_v1",
        "features": features,
        "horizon_min": 120,
    }
    return ScoreRequest(**{**values, **overrides})


def test_score_answers_each_request_in_order_with_its_model(scorer: Any) -> None:
    responses = scorer.score([request("A", 20.0), request("B", 80.0)])
    assert [r.flight_id for r in responses] == ["A", "B"]
    assert [r.p_del15 for r in responses] == [0.2, 0.8]
    assert {(r.model_name, r.model_version, r.model_alias) for r in responses} == {
        ("cascade-del15", "7", "champion")
    }
    assert all(r.feature_schema_version == "fs_v1" for r in responses)
    assert all(r.served_at.tzinfo is not None for r in responses)


def test_empty_batch_is_an_empty_answer(scorer: Any) -> None:
    assert scorer.score([]) == []


def test_wrong_schema_version_is_422_and_nothing_is_scored(scorer: Any) -> None:
    with pytest.raises(UnprocessableEntity) as error:
        scorer.score([request("A"), request("B", feature_schema_version="fs_v0")])
    assert error.value.error_code == 422
    assert scorer.models.get("champion").model.frames == []


def test_missing_features_reach_the_model_as_nan(scorer: Any) -> None:
    partial = request("A")
    del partial.features["o_vis_sm"]
    scorer.score([partial])
    frame = scorer.models.get("champion").model.frames[-1]
    assert list(frame.columns) == list(FEATURE_NAMES)
    assert np.isnan(frame.loc[0, "o_vis_sm"])


def test_model_info_reports_the_loaded_champion(scorer: Any) -> None:
    info = scorer.model_info()
    assert info.model_name == "cascade-del15"
    assert [(m.alias, m.version, m.schema_hash) for m in info.models] == [("champion", "7", "abc")]
    assert info.load_failures == 0


def test_no_champion_means_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        service_module, "build_model_manager", lambda: manager(["7"], fail_on={"7"})
    )
    scorer = CascadeScorer.inner()
    with pytest.raises(ServiceUnavailable):
        scorer.score([request("A")])


def test_requests_refuse_unknown_fields() -> None:
    with pytest.raises(ValueError):
        ScoreRequest(
            request_id="r",
            flight_id="f",
            feature_schema_version="fs_v1",
            features={},
            horizon_min=1,
            extra=1,
        )


# --- ModelManager -------------------------------------------------------------------------------


def test_refresh_loads_once_and_swaps_on_a_new_version() -> None:
    versions = ["1"]
    loads: list[str] = []

    def load(alias: str, version: str) -> LoadedModel:
        loads.append(version)
        return loaded(version)

    models = ModelManager("cascade-del15", ["champion"], lambda alias: (versions[0], None), load)
    assert models.refresh() is True
    assert models.refresh() is False
    versions[0] = "2"
    assert models.refresh() is True
    assert loads == ["1", "2"]
    assert models.get("champion").version == "2"


def test_a_failed_load_keeps_the_old_model_and_is_counted() -> None:
    versions = ["1"]
    models = manager(versions, fail_on={"2"})
    models.refresh()
    versions[0] = "2"
    assert models.refresh() is False
    assert models.get("champion").version == "1"
    assert models.load_failures == 1


def test_asking_for_an_alias_that_is_not_loaded_raises() -> None:
    with pytest.raises(ModelNotLoadedError):
        manager(["1"]).get("champion")
