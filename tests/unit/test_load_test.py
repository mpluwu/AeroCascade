"""scripts/load_test.py: percentiles, the open loop, error accounting and the written assets."""

import asyncio
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "load_test_under_test", REPO_ROOT / "scripts" / "load_test.py"
    )
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    sys.modules["load_test_under_test"] = loaded
    spec.loader.exec_module(loaded)
    return loaded


lt = module()
POOL = [{"flight_id": f"F{n}", "horizon_min": 120, "features": {"x": 1.0}} for n in range(5)]


def slow_service(delay_s: float, fail_every: int = 0) -> httpx.MockTransport:
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        await asyncio.sleep(delay_s)
        if fail_every and calls["n"] % fail_every == 0:
            return httpx.Response(503)
        return httpx.Response(200, json=[])

    return httpx.MockTransport(handler)


def run(scenario: Any, transport: httpx.MockTransport, warmup: float, duration: float) -> Any:
    async def go() -> Any:
        async with httpx.AsyncClient(base_url="http://bento", transport=transport) as client:
            return await lt.run_scenario(
                client, scenario, POOL, warmup_s=warmup, duration_s=duration
            )

    return asyncio.run(go())


@pytest.mark.parametrize("q", [0, 50, 90, 99, 100])
def test_percentile_matches_numpy(q: float) -> None:
    values = [float(v) for v in np.random.default_rng(1).exponential(20, 501)]
    assert lt.percentile(values, q) == pytest.approx(float(np.percentile(values, q)))
    assert math.isnan(lt.percentile([], q))


def test_the_open_loop_keeps_sending_on_schedule_when_the_service_is_slow() -> None:
    """A closed loop would send only ~3 requests in 0.6 s against a 200 ms service."""
    result = run(lt.Scenario("a", 1, 20.0), slow_service(0.2), warmup=0.2, duration=0.6)
    assert result.sent == pytest.approx(12, abs=1)
    assert result.errors == 0
    assert result.latency_ms["p50"] >= 200


def test_warm_up_requests_are_not_counted_and_errors_are() -> None:
    result = run(
        lt.Scenario("b", 4, 25.0), slow_service(0.0, fail_every=4), warmup=0.2, duration=0.4
    )
    assert result.sent == pytest.approx(10, abs=1)
    assert result.errors >= 2
    assert result.error_rate == pytest.approx(result.errors / result.sent)
    assert result.error_examples == ["HTTP 503"]
    assert result.rows_per_s == pytest.approx(result.achieved_rps * 4)


def test_the_target_applies_to_batches_up_to_64_only() -> None:
    fast = [lt.Outcome(0.0, 0.010, True)] * 100
    assert lt.summarize(lt.Scenario("b", 64, 10.0), fast, 10.0).target_met is True
    slow = [lt.Outcome(0.0, 0.200, True)] * 100
    assert lt.summarize(lt.Scenario("b", 64, 10.0), slow, 10.0).target_met is False
    assert lt.summarize(lt.Scenario("c", 256, 2.0), slow, 10.0).target_met is None


def test_requests_cycle_through_the_pool_with_unique_ids() -> None:
    payload = lt.body(POOL, 3, 4, "fs_v1")["requests"]
    assert [r["flight_id"] for r in payload] == ["F3", "F4", "F0", "F1"]
    assert len({r["request_id"] for r in payload}) == 4
    assert {r["feature_schema_version"] for r in payload} == {"fs_v1"}


def test_the_chart_and_its_table_are_written(tmp_path: Path) -> None:
    results = [
        lt.summarize(lt.Scenario("a_x", 1, 50.0), [lt.Outcome(0.0, 0.02, True)] * 10, 1.0),
        lt.summarize(lt.Scenario("b_x", 64, 10.0), [lt.Outcome(0.0, 0.03, True)] * 10, 1.0),
    ]
    png, csv = lt.write_chart(results, tmp_path)
    assert png.read_bytes()[:4] == b"\x89PNG"
    lines = csv.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("scenario,batch_size")
    assert len(lines) == 3
