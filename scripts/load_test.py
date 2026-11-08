"""``make load-test``: latency and throughput of BentoML ``/score`` (chapter 06 section 5, T4.6).

Three scenarios, each 60 s after a 10 s warm-up that is not counted:

* (a) single requests at 50 per second;
* (b) batches of 64 at 10 per second;
* (c) batches of 256 at 2 per second.

The target is p99 <= 150 ms for batches of 64 or fewer, on a laptop. The numbers are measured
honestly and written whatever they show: ``reports/assets/latency.json``, a chart and the same
numbers as CSV beside it.

**Open loop.** A request is sent at its scheduled instant whether or not the previous one has
answered. A closed loop (send, wait, send) slows down with the service and hides exactly the
queueing it should measure ("coordinated omission"). So latency here includes any time a request
waited behind others, and a service that cannot keep up shows it as growing latency and a lower
achieved rate rather than as a polite benchmark.

**Requests.** Feature vectors are real snapshots from ``data/features/snapshots`` (sample month),
sampled with the project seed; without them, synthetic vectors are used and the report says so.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

TARGET_P99_MS = 150.0
TARGET_MAX_BATCH = 64


@dataclass(frozen=True)
class Scenario:
    """One load shape: batches of ``batch_size`` rows sent ``rate`` times a second."""

    name: str
    batch_size: int
    rate: float


SCENARIOS = (
    Scenario("a_single_50rps", 1, 50.0),
    Scenario("b_batch64_10rps", 64, 10.0),
    Scenario("c_batch256_2rps", 256, 2.0),
)


@dataclass
class Outcome:
    """One request: when it was sent (seconds from the scenario start), how long, and status."""

    sent_at: float
    latency_s: float
    ok: bool
    error: str = ""


@dataclass
class ScenarioResult:
    """What one scenario measured."""

    name: str
    batch_size: int
    target_rps: float
    duration_s: float
    sent: int
    ok: int
    errors: int
    error_rate: float
    achieved_rps: float
    rows_per_s: float
    latency_ms: dict[str, float]
    target_p99_ms: float | None
    target_met: bool | None
    error_examples: list[str] = field(default_factory=list)


def percentile(values: list[float], q: float) -> float:
    """Return the q-th percentile (0-100) by linear interpolation; NaN for no values."""
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(scenario: Scenario, outcomes: list[Outcome], duration_s: float) -> ScenarioResult:
    """Turn the measured requests of one scenario into its result."""
    latencies = [o.latency_s * 1000 for o in outcomes if o.ok]
    errors = [o for o in outcomes if not o.ok]
    p99 = percentile(latencies, 99)
    target = TARGET_P99_MS if scenario.batch_size <= TARGET_MAX_BATCH else None
    finished = max((o.sent_at + o.latency_s for o in outcomes), default=duration_s)
    elapsed = max(duration_s, finished)
    ok = len(outcomes) - len(errors)
    return ScenarioResult(
        name=scenario.name,
        batch_size=scenario.batch_size,
        target_rps=scenario.rate,
        duration_s=duration_s,
        sent=len(outcomes),
        ok=ok,
        errors=len(errors),
        error_rate=len(errors) / len(outcomes) if outcomes else math.nan,
        achieved_rps=ok / elapsed if elapsed else math.nan,
        rows_per_s=ok * scenario.batch_size / elapsed if elapsed else math.nan,
        latency_ms={
            "p50": percentile(latencies, 50),
            "p90": percentile(latencies, 90),
            "p99": p99,
            "max": max(latencies) if latencies else math.nan,
            "mean": sum(latencies) / len(latencies) if latencies else math.nan,
        },
        target_p99_ms=target,
        target_met=None if target is None else (not math.isnan(p99) and p99 <= target),
        error_examples=sorted({o.error for o in errors})[:5],
    )


def request_pool(settings: Any, size: int, seed: int) -> tuple[list[dict[str, Any]], str]:
    """Return ``size`` feature vectors as request dicts, and where they came from."""
    from cascade.features.backfill import snapshots_path
    from cascade.features.schema import CATEGORICAL_FEATURES, FEATURE_NAMES

    path = snapshots_path(settings.data_path, settings.scope.sample_month)
    rows: list[dict[str, Any]]
    if path.is_file():
        import pandas as pd

        frame = pd.read_parquet(path, columns=["flight_id", *FEATURE_NAMES])  # horizon_min is one
        frame = frame.sample(n=min(size, len(frame)), random_state=seed)
        rows = []
        for record in frame.to_dict("records"):
            features = {
                name: None
                if record[name] is None
                or (isinstance(record[name], float) and math.isnan(record[name]))
                else (str(record[name]) if name in CATEGORICAL_FEATURES else float(record[name]))
                for name in FEATURE_NAMES
            }
            rows.append(
                {
                    "flight_id": record["flight_id"],
                    "horizon_min": int(record["horizon_min"]),
                    "features": features,
                }
            )
        return rows, str(path)
    import random

    rng = random.Random(seed)
    rows = [
        {
            "flight_id": f"synthetic-{n}",
            "horizon_min": 120,
            "features": {
                name: rng.choice(["SFO", "ORD", "EWR"])
                if name in ("origin", "dest")
                else ("UA" if name == "carrier" else rng.random() * 50)
                for name in FEATURE_NAMES
            },
        }
        for n in range(size)
    ]
    return rows, "synthetic"


def body(pool: list[dict[str, Any]], start: int, size: int, schema_version: str) -> dict[str, Any]:
    """The ``/score`` body of one batch, cycling through the pool."""
    return {
        "requests": [
            {
                "request_id": f"load-{start + i}",
                "flight_id": pool[(start + i) % len(pool)]["flight_id"],
                "feature_schema_version": schema_version,
                "features": pool[(start + i) % len(pool)]["features"],
                "horizon_min": pool[(start + i) % len(pool)]["horizon_min"],
            }
            for i in range(size)
        ]
    }


async def _send(client: httpx.AsyncClient, payload: dict[str, Any], sent_at: float) -> Outcome:
    started = time.perf_counter()
    try:
        response = await client.post("/score", json=payload)
    except httpx.HTTPError as error:
        return Outcome(sent_at, time.perf_counter() - started, False, type(error).__name__)
    latency = time.perf_counter() - started
    if response.status_code != 200:
        return Outcome(sent_at, latency, False, f"HTTP {response.status_code}")
    return Outcome(sent_at, latency, True)


async def run_scenario(
    client: httpx.AsyncClient,
    scenario: Scenario,
    pool: list[dict[str, Any]],
    *,
    warmup_s: float,
    duration_s: float,
    schema_version: str = "fs_v1",
) -> ScenarioResult:
    """Send the scenario open-loop; return the result over the measured part only."""
    interval = 1 / scenario.rate
    total = round((warmup_s + duration_s) * scenario.rate)
    began = time.perf_counter()
    tasks = []
    for index in range(total):
        due = began + index * interval
        delay = due - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        sent_at = time.perf_counter() - began
        payload = body(pool, index * scenario.batch_size, scenario.batch_size, schema_version)
        tasks.append(asyncio.create_task(_send(client, payload, sent_at)))
    outcomes = await asyncio.gather(*tasks)
    measured = [
        Outcome(o.sent_at - warmup_s, o.latency_s, o.ok, o.error)
        for o in outcomes
        if o.sent_at >= warmup_s
    ]
    return summarize(scenario, measured, duration_s)


def model_info(url: str) -> dict[str, Any]:
    """Ask the service which model it serves, to record beside the numbers."""
    try:
        response = httpx.post(f"{url}/model_info", json={}, timeout=10)
        response.raise_for_status()
        return dict(response.json())
    except httpx.HTTPError as error:
        return {"error": str(error)}


def write_chart(results: list[ScenarioResult], directory: Path) -> list[Path]:
    """Write ``latency.png`` (p50, p90, p99 per scenario, target line) and ``latency.csv``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cascade.reporting.palette import GRID, SURFACE, TEXT, TEXT_SECONDARY

    # Ordinal steps of the reference blue ramp (250, 400, 700): darker is the slower tail.
    colours = {"p50": "#86b6ef", "p90": "#3987e5", "p99": "#0d366b"}
    csv = directory / "latency.csv"
    lines = [
        "scenario,batch_size,target_rps,achieved_rps,error_rate,p50_ms,p90_ms,p99_ms,max_ms,target_met"
    ]
    for r in results:
        lines.append(
            f"{r.name},{r.batch_size},{r.target_rps},{r.achieved_rps:.2f},{r.error_rate:.4f},"
            f"{r.latency_ms['p50']:.1f},{r.latency_ms['p90']:.1f},{r.latency_ms['p99']:.1f},"
            f"{r.latency_ms['max']:.1f},{'' if r.target_met is None else r.target_met}"
        )
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    figure, axis = plt.subplots(figsize=(8, 0.9 + 0.75 * len(results)), facecolor=SURFACE)
    axis.set_facecolor(SURFACE)
    names = [
        f"{r.name.split('_', 1)[0]}) batch {r.batch_size} at {r.target_rps:g}/s" for r in results
    ]
    positions = list(range(len(results)))[::-1]
    for y, r in zip(positions, results, strict=True):
        axis.plot(
            [r.latency_ms["p50"], r.latency_ms["p99"]], [y, y], color=GRID, linewidth=2, zorder=1
        )
        for key, colour in colours.items():
            axis.scatter(
                r.latency_ms[key],
                y,
                s=64,
                color=colour,
                edgecolors=SURFACE,
                linewidths=2,
                zorder=3,
                label=key if y == positions[0] else None,
            )
        axis.annotate(
            f"p99 {r.latency_ms['p99']:.0f} ms",
            (r.latency_ms["p99"], y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    axis.axvline(TARGET_P99_MS, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    axis.text(
        TARGET_P99_MS - 2,
        -0.5,
        "target: p99 at most 150 ms for batches up to 64",
        fontsize=8,
        color=TEXT_SECONDARY,
        ha="right",
        va="center",
    )
    axis.set_yticks(positions, names)
    axis.set_xlabel("latency of one /score call (ms)", color=TEXT_SECONDARY, fontsize=9)
    slowest = max(r.latency_ms["p99"] for r in results if not math.isnan(r.latency_ms["p99"]))
    axis.set_xlim(0, max(TARGET_P99_MS * 1.1, slowest * 1.25))
    axis.set_ylim(-0.8, positions[0] + 0.9)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=TEXT_SECONDARY, length=0, labelsize=9)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    legend = axis.legend(loc="upper left", frameon=False, fontsize=8, ncol=3)
    for text in legend.get_texts():
        text.set_color(TEXT_SECONDARY)
    axis.set_title(
        "BentoML /score latency, open-loop load (chapter 06 §5)",
        loc="left",
        fontsize=10,
        color=TEXT,
    )
    figure.tight_layout()
    png = directory / "latency.png"
    figure.savefig(png, dpi=150, facecolor=SURFACE)
    plt.close(figure)
    return [png, csv]


async def run_all(
    url: str,
    scenarios: list[Scenario],
    pool: list[dict[str, Any]],
    warmup_s: float,
    duration_s: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[ScenarioResult]:
    """Run the scenarios one after another on one keep-alive client."""
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=64)
    async with httpx.AsyncClient(
        base_url=url, timeout=30, limits=limits, transport=transport
    ) as client:
        results = []
        for scenario in scenarios:
            print(
                f"--- {scenario.name}: {warmup_s:g} s warm-up, {duration_s:g} s measured",
                flush=True,
            )
            results.append(
                await run_scenario(client, scenario, pool, warmup_s=warmup_s, duration_s=duration_s)
            )
            r = results[-1]
            print(
                f"    p50 {r.latency_ms['p50']:.1f} ms, p99 {r.latency_ms['p99']:.1f} ms, "
                f"{r.achieved_rps:.1f} req/s, errors {r.errors}",
                flush=True,
            )
        return results


def main() -> int:
    """Run the load test and write the assets."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--url", help="service URL (default: scorer.bento_url)")
    parser.add_argument(
        "--duration", type=float, default=60.0, help="measured seconds per scenario"
    )
    parser.add_argument(
        "--warmup", type=float, default=10.0, help="seconds sent first, not counted"
    )
    parser.add_argument("--scenarios", default="a,b,c", help="comma list of a, b, c")
    parser.add_argument("--pool", type=int, default=2000, help="distinct feature vectors to cycle")
    args = parser.parse_args()

    from cascade.common.config import get_settings
    from cascade.common.logs import configure_logging

    configure_logging("load-test", level="WARNING")
    settings = get_settings()
    url = (args.url or settings.scorer.bento_url).rstrip("/")
    chosen = [s for s in SCENARIOS if s.name[0] in set(args.scenarios.split(","))]
    pool, source = request_pool(settings, args.pool, settings.project.seed)
    info = model_info(url)
    results = asyncio.run(run_all(url, chosen, pool, args.warmup, args.duration))
    directory = settings.reports_path / "assets"
    directory.mkdir(parents=True, exist_ok=True)
    document = {
        "measured_at": datetime.now(UTC).isoformat(),
        "url": url,
        "model": info,
        "requests_from": source,
        "warmup_s": args.warmup,
        "open_loop": True,
        "machine": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "python": sys.version.split()[0],
        },
        "target": {"p99_ms": TARGET_P99_MS, "max_batch": TARGET_MAX_BATCH},
        "scenarios": [asdict(r) for r in results],
    }
    path = directory / "latency.json"
    path.write_text(json.dumps(document, indent=2, default=str), encoding="utf-8")
    written = write_chart(results, directory)
    print(f"wrote {path}, {', '.join(str(p) for p in written)}")
    met = [r.target_met for r in results if r.target_met is not None]
    print("target met" if all(met) else "target NOT met (reported as measured)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
