"""The dashboard's HTTP client: parsing, short failures and BentoML's error bodies."""

import json
from typing import Any

import httpx

from cascade.common.config import load_settings
from cascade.dashboard.services import Services


def client(handler: Any) -> Services:
    return Services(load_settings(), transport=httpx.MockTransport(handler))


def test_airport_states_become_one_row_per_airport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/airport_state"
        assert json.loads(request.content) == {"airports": ["SFO", "ORD"], "mode": "sim"}
        return httpx.Response(
            200,
            json=[
                {"airport": "SFO", "as_of": "2026-07-20T11:45:00Z", "values": {"vis_sm": 0.5}},
                {"airport": "ORD", "as_of": None, "values": {"vis_sm": None}},
            ],
        )

    frame = client(handler).airport_states(["SFO", "ORD"])
    assert frame is not None
    assert list(frame["airport"]) == ["SFO", "ORD"]
    assert frame.loc[0, "vis_sm"] == 0.5
    assert str(frame.loc[0, "as_of"]) == "2026-07-20 11:45:00+00:00"


def test_an_absent_service_costs_the_panel_not_the_page() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    services = client(handler)
    assert services.airport_states(["SFO"]) is None
    assert services.explain("F", {}, "fs_v1", 120) is None
    assert services.model_info() is None
    answer, reason = services.what_if({})
    assert answer is None and "unreachable" in (reason or "")
    assert all(not health.ok for health in services.health())


def test_what_if_refusal_reason_comes_from_bentoml_error_list() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json=[{"error": "the model scores 0 to 240 min ahead"}])

    answer, reason = client(handler).what_if({"carrier": "UA"})
    assert answer is None
    assert reason == "the model scores 0 to 240 min ahead"


def test_explain_sends_one_request_and_returns_its_contributions() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["top_k"] == 3
        assert body["request"]["feature_schema_version"] == "fs_v1"
        return httpx.Response(200, json={"contributions": [{"feature": "x", "contribution": 1.0}]})

    assert client(handler).explain("F", {"x": 1.0}, "fs_v1", 120) == [
        {"feature": "x", "contribution": 1.0}
    ]


def test_health_probes_bento_readyz_and_the_workers_healthz() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.url.host}:{request.url.port}{request.url.path}")
        return httpx.Response(200 if "8002" not in str(request.url) else 503, text="x")

    results = {h.service: h.ok for h in client(handler).health()}
    assert results == {"bento": True, "processor": True, "scorer": False}
    assert seen == ["localhost:3000/readyz", "localhost:8001/healthz", "localhost:8002/healthz"]


def test_the_registry_answers_aliases_and_versions_newest_first() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/2.0/mlflow/")
        if path == "registered-models/get":
            model = {"aliases": [{"alias": "champion", "version": "4"}]}
            return httpx.Response(200, json={"registered_model": model})
        if path == "model-versions/search":
            assert request.url.params["filter"] == "name='cascade-del15'"
            stamp = "1798494396323"  # MLflow answers 64-bit numbers as text
            tags = [{"key": "trigger_reason", "value": "new_month"}]
            versions = [
                {"version": "9", "creation_timestamp": stamp, "run_id": "r9", "tags": tags},
                {"version": "10", "creation_timestamp": stamp, "run_id": "r10"},
                {"version": "4", "creation_timestamp": stamp, "run_id": "r4"},
            ]
            return httpx.Response(200, json={"model_versions": versions})
        assert path == "runs/get" and request.url.params["run_id"] == "r9"
        data = {"metrics": [{"key": "test_ece_h120", "value": 0.02}]}
        return httpx.Response(200, json={"run": {"data": data}})

    services = client(handler)
    found = services.registry(limit=2)
    assert found is not None
    assert found["aliases"] == {"champion": "4"}
    assert [item["version"] for item in found["versions"]] == ["10", "9"]
    assert found["versions"][1]["tags"] == {"trigger_reason": "new_month"}
    assert str(found["versions"][0]["created"].date()) == "2026-12-28"
    assert services.training_run("r9") == {
        "metrics": {"test_ece_h120": 0.02},
        "params": {},
        "tags": {},
    }


def test_no_registry_is_not_an_error() -> None:
    services = client(lambda _request: httpx.Response(403, text="host not allowed"))
    assert services.registry() is None
    assert services.training_run("r4") is None
