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
from cascade.serving.service import CascadeScorer, service_metrics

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


# --- Shadow, explain, what-if, hot reload (T4.4) -------------------------------------------------


class ExplainingModel(FakeModel):
    """A fake pyfunc whose python model explains with fixed contributions."""

    def unwrap_python_model(self) -> Any:
        model = self

        class Inner:
            def explain(self, frame: pd.DataFrame, top_k: int) -> list[dict[str, Any]]:
                model.frames.append(frame)
                items = [
                    {"feature": "prop_delay_est_min", "value": 50.0, "contribution": 1.2},
                    {"feature": "o_vis_sm", "value": None, "contribution": -0.3},
                    {"feature": "origin", "value": "SFO", "contribution": 0.1},
                ]
                return [{"base_log_odds": -1.5, "contributions": items[:top_k]}]

        return Inner()


class Doubling(FakeModel):
    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        scores = super().predict(frame)
        return scores.assign(p_del15=(scores["p_del15"] * 2).clip(0, 1))


class Broken(FakeModel):
    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        raise RuntimeError("challenger cannot score")


def two_models(challenger: Any = None, challenger_version: str | None = "8") -> ModelManager:
    def resolve(alias: str) -> tuple[str, str | None] | None:
        if alias == "challenger":
            return None if challenger_version is None else (challenger_version, "run")
        return "7", "run"

    def load(alias: str, version: str) -> LoadedModel:
        model = challenger if alias == "challenger" else ExplainingModel()
        return LoadedModel(
            "cascade-del15", alias, version, "run", SCHEMA, model, datetime(2026, 7, 15, tzinfo=UTC)
        )

    return ModelManager("cascade-del15", ["champion", "challenger"], resolve, load)


@pytest.fixture
def shadow_scorer(monkeypatch: pytest.MonkeyPatch) -> Any:
    def build() -> ModelManager:
        models = two_models(Doubling())
        models.refresh()
        return models

    monkeypatch.setattr(service_module, "build_model_manager", build)
    return CascadeScorer.inner()


def test_the_challenger_scores_in_shadow_without_changing_the_answer(shadow_scorer: Any) -> None:
    [answer] = shadow_scorer.score([request("A", 20.0)])
    assert answer.p_del15 == 0.2 and answer.model_alias == "champion"
    assert answer.shadow is not None
    assert (answer.shadow.model_version, answer.shadow.p_del15) == ("8", 0.4)


def test_no_shadow_when_it_is_switched_off(shadow_scorer: Any) -> None:
    shadow_scorer.shadow_enabled = False
    [answer] = shadow_scorer.score([request("A")])
    assert answer.shadow is None


def test_a_failing_challenger_costs_only_the_shadow(monkeypatch: pytest.MonkeyPatch) -> None:
    import prometheus_client

    def build() -> ModelManager:
        models = two_models(Broken())
        models.refresh()
        return models

    monkeypatch.setattr(service_module, "build_model_manager", build)
    before = prometheus_client.REGISTRY.get_sample_value("cascade_shadow_failures_total") or 0
    [answer] = CascadeScorer.inner().score([request("A", 30.0)])
    assert answer.p_del15 == 0.3 and answer.shadow is None
    assert (
        prometheus_client.REGISTRY.get_sample_value("cascade_shadow_failures_total") == before + 1
    )


def test_a_missing_challenger_alias_is_not_a_failure_and_unloads_it() -> None:
    versions: dict[str, str | None] = {"challenger": "8"}
    models = ModelManager(
        "cascade-del15",
        ["champion", "challenger"],
        lambda alias: (
            ("7", None)
            if alias == "champion"
            else (None if versions["challenger"] is None else (versions["challenger"] or "", None))
        ),
        lambda alias, version: loaded(version),
    )
    models.refresh()
    assert models.find("challenger") is not None
    versions["challenger"] = None  # promoted or withdrawn
    assert models.refresh() is True
    assert models.find("challenger") is None
    assert models.load_failures == 0


def test_polling_swaps_a_promoted_version_without_a_restart() -> None:
    import time

    versions = ["7"]
    models = ModelManager(
        "cascade-del15", ["champion"], lambda alias: (versions[0], None), lambda a, v: loaded(v)
    )
    models.refresh()
    models.start_polling(0.01)
    try:
        versions[0] = "9"
        deadline = time.monotonic() + 5
        while models.get("champion").version != "9" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert models.get("champion").version == "9"
    finally:
        models.stop_polling()


def test_load_failures_reach_the_callback_per_alias() -> None:
    failures: list[str] = []

    def load(alias: str, version: str) -> LoadedModel:
        raise OSError("artifact store down")

    models = ModelManager(
        "cascade-del15", ["champion"], lambda alias: ("7", None), load, failures.append
    )
    models.refresh()
    assert failures == ["champion"]


def test_on_change_hears_every_load_swap_and_drop_but_not_a_failure() -> None:
    versions: dict[str, str | None] = {"champion": "7", "challenger": "8"}
    heard: list[tuple[str, str | None]] = []

    def load(alias: str, version: str) -> LoadedModel:
        if version == "bad":
            raise OSError("artifact store down")
        return loaded(version)

    def resolve(alias: str) -> tuple[str, str | None] | None:
        version = versions[alias]
        return None if version is None else (version, None)

    models = ModelManager(
        "cascade-del15",
        ["champion", "challenger"],
        resolve,
        load,
        on_change=lambda a, v: heard.append((a, v)),
    )
    models.refresh()
    models.refresh()  # nothing changed, nothing heard
    versions.update(champion="8", challenger=None)  # the challenger was promoted
    models.refresh()
    versions["champion"] = "bad"
    models.refresh()
    assert heard == [
        ("champion", "7"),
        ("challenger", "8"),
        ("champion", "8"),
        ("challenger", None),
    ]


def test_a_failing_change_listener_never_stops_a_refresh() -> None:
    def listener(alias: str, version: str | None) -> None:
        raise RuntimeError("metrics broken")

    models = ModelManager(
        "cascade-del15",
        ["champion"],
        lambda alias: ("7", None),
        lambda a, v: loaded(v),
        on_change=listener,
    )
    assert models.refresh() is True
    assert models.get("champion").version == "7"


def test_the_version_gauge_holds_the_number_and_zero_when_unloaded() -> None:
    import prometheus_client

    metrics = service_metrics()
    metrics.set_model_version("champion", "4")
    metrics.set_model_version("challenger", None)
    sample = prometheus_client.REGISTRY.get_sample_value
    assert sample("cascade_model_version", {"alias": "champion"}) == 4.0
    assert sample("cascade_model_version", {"alias": "challenger"}) == 0.0


def test_explain_returns_labelled_contributions_of_the_champion(shadow_scorer: Any) -> None:
    explanation = shadow_scorer.explain(request("A"), top_k=2)
    assert explanation.base_value == -1.5
    assert explanation.model_version == "7"
    assert [(c.feature, c.label) for c in explanation.contributions] == [
        ("prop_delay_est_min", "Late inbound aircraft (propagated)"),
        ("o_vis_sm", "Origin visibility"),
    ]
    assert explanation.contributions[1].value is None


def test_explain_checks_the_schema_version(shadow_scorer: Any) -> None:
    with pytest.raises(UnprocessableEntity):
        shadow_scorer.explain(request("A", feature_schema_version="fs_v0"))


def test_missing_features_are_counted_per_feature(scorer: Any) -> None:
    import prometheus_client

    partial = request("A")
    del partial.features["d_wind_kt"]
    before = (
        prometheus_client.REGISTRY.get_sample_value(
            "cascade_missing_features_total", {"feature": "d_wind_kt"}
        )
        or 0
    )
    scorer.score([partial, partial])
    after = prometheus_client.REGISTRY.get_sample_value(
        "cascade_missing_features_total", {"feature": "d_wind_kt"}
    )
    assert after == before + 2


def test_what_if_scores_with_the_champion_and_reports_partial_features(
    shadow_scorer: Any,
) -> None:
    from datetime import timedelta

    from cascade.serving.schemas import WhatIfRequest
    from cascade.serving.what_if import AirportSnapshot

    as_of = datetime(2026, 7, 15, 23, 15, tzinfo=UTC)

    class Source:
        def states(self, airports: Any) -> dict[str, AirportSnapshot]:
            return {
                "SFO": AirportSnapshot(as_of, {"vis_sm": 0.5}),
                "ORD": AirportSnapshot(None, {}),
            }

        def stats(self, *args: Any) -> Any:
            from cascade.features.stats import TableStats

            return TableStats(35.0)

    shadow_scorer._zones = {"SFO": "America/Los_Angeles", "ORD": "America/Chicago"}
    shadow_scorer._what_if_sources["sim"] = Source()
    answer = shadow_scorer.what_if(
        WhatIfRequest(
            carrier="UA",
            origin="SFO",
            dest="ORD",
            sched_dep_local=datetime(2026, 7, 15, 18, 30),
            sched_block_min=250,
        )
    )
    assert answer.model_alias == "champion" and answer.horizon_min == 135
    assert answer.as_of == as_of
    assert answer.state_as_of == {"SFO": as_of, "ORD": None}
    assert answer.features_used["o_vis_sm"] == 0.5
    assert "d_vis_sm" in answer.partial_features
    assert answer.features_used["d_vis_sm"] is None
    with pytest.raises(UnprocessableEntity, match="min after as_of"):
        shadow_scorer.what_if(
            WhatIfRequest(
                carrier="UA",
                origin="SFO",
                dest="ORD",
                sched_dep_local=datetime(2026, 7, 15, 18, 30),
                sched_block_min=250,
                as_of=as_of + timedelta(hours=5),
            )
        )


def test_what_if_without_any_sim_state_is_422(shadow_scorer: Any) -> None:
    from cascade.serving.schemas import WhatIfRequest

    class Empty:
        def states(self, airports: Any) -> dict[str, Any]:
            from cascade.serving.what_if import AirportSnapshot

            return {a: AirportSnapshot(None, {}) for a in airports}

        def stats(self, *args: Any) -> Any:
            raise AssertionError("not reached")

    shadow_scorer._zones = {"SFO": "America/Los_Angeles", "ORD": "America/Chicago"}
    shadow_scorer._what_if_sources["sim"] = Empty()
    with pytest.raises(UnprocessableEntity, match="no airport state"):
        shadow_scorer.what_if(
            WhatIfRequest(
                carrier="UA",
                origin="SFO",
                dest="ORD",
                sched_dep_local=datetime(2026, 7, 15, 18, 30),
                sched_block_min=250,
            )
        )


def test_airport_state_returns_the_latest_feast_state_per_airport(shadow_scorer: Any) -> None:
    from cascade.serving.what_if import AirportSnapshot

    when = datetime(2026, 7, 15, 23, 15, tzinfo=UTC)

    class Source:
        def states(self, airports: Any) -> dict[str, AirportSnapshot]:
            return {
                a: AirportSnapshot(when if a == "SFO" else None, {"vis_sm": 0.5}) for a in airports
            }

    shadow_scorer._what_if_sources["sim"] = Source()
    answer = shadow_scorer.airport_state(["sfo", " ORD ", ""])
    assert [(a.airport, a.as_of) for a in answer] == [("SFO", when), ("ORD", None)]
    with pytest.raises(UnprocessableEntity):
        shadow_scorer.airport_state(["SFO"], mode="tomorrow")
