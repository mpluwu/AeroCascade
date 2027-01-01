# Cascade — Specification (v1.1, 2026-11-05)

Cascade is a weather-aware flight-delay propagation risk platform built for the İTÜ YZV448E MLOps
final project. External facts (APIs, versions, data availability) were checked on 2026-11-04/05.
Re-verify them at implementation time; when reality differs, follow reality and record it
in an ADR. v1.1 applies the decisions made after the first pre-flight checks
against the real services.

## Reading order
| # | Chapter | Read it when |
|---|---|---|
| 00 | [Overview](00_overview.md) — problem, stakeholders, framing, scope, success metrics, course map, ADR list | always first |
| 01 | [Architecture](01_architecture.md) — components, modes, stack, storage, full config, ports | Phase 0, then as reference |
| 02 | [Data sources](02_data_sources.md) — BTS, IEM METAR/TAF, AWC, FAA NAS, airports, etiquette | ingestion and validation tasks |
| 03 | [Time, events, replay](03_events_and_time.md) — UTC normalization, event envelope, ordering, replay, Kafka topics | event log, replay, processor |
| 04 | [Features & labels](04_features_and_labels.md) — prediction unit, labels, feature catalog, propagation algorithm, leakage guards, Feast | feature engine, training data |
| 05 | [Modeling & evaluation](05_modeling_and_evaluation.md) — splits, baselines, LightGBM, calibration, quantiles, metrics, MLflow, gates | training/evaluation |
| 06 | [Streaming & serving](06_streaming_and_serving.md) — processor, scorer, label sink, BentoML API, Postgres DDL, failure handling | streaming/serving |
| 07 | [Monitoring & continual learning](07_monitoring_and_continual_learning.md) — metrics, dashboards, drift, alerts, retraining, Airflow | Phase 5 |
| 08 | [Infrastructure, CI, testing](08_infrastructure_ci_testing.md) — compose, images, Makefile, CI, test strategy, DVC | Phase 0 and every PR |
| 09 | [Dashboard & demo](09_dashboard_and_demo.md) — OCC UI, demo script, backup plan | UI and demo tasks |
| 10 | [Ethics, risks, limitations](10_ethics_risks_limitations.md) | design reviews; source notes for the team's paper |

## Priority legend
- **P0 — must.** Needed for the graded end-to-end system and the demo. Build first.
- **P1 — should.** Strong additions once P0 works end to end.
- **P2 — could.** Only with spare time; never at the expense of P0 quality.

## Golden rules
Comments in the code and the decision records refer to these by number.

1. **Point in time.** A feature as of T uses only records with `available_at <= T`.
2. **No leakage columns.** Nothing that is known only after departure is a feature of that flight.
3. **UTC everywhere.** Local time is only for display and calendar features.
4. **One feature engine.** Backfill, stream processor and what-if API call the same functions.
5. **Determinism.** The same inputs, config and seed give the same features, ids and metrics.
6. **Time-based evaluation.** No random splits; all snapshots of a flight stay in one split.
7. **No data in git.** Data is versioned with DVC, models with MLflow.
8. **Polite to public APIs.** Cache, wait between requests, retry with backoff, name ourselves.
9. **Public data only.** No proprietary airline data, no secrets in the repository.
10. **Evidence, not prose.** Generated files hold tables and figures; we write the conclusions.

## Glossary
| Term | Meaning |
|---|---|
| Leg | One flight segment flown by one aircraft (origin → dest). |
| Tail number | Aircraft registration (e.g. N12345); identifies the physical aircraft. |
| Rotation / chain | Consecutive legs flown by the same tail, linked when dest of leg j = origin of leg j+1. |
| OOOI | Out (gate departure), Off (wheels-off), On (wheels-on), In (gate arrival). |
| Turn time | Scheduled departure of leg j+1 minus scheduled arrival of leg j. |
| Slack | Turn time minus the minimum turn time needed at that airport. |
| Padding | Scheduled block time minus actual block time (schedule buffer). |
| Horizon | Minutes between a snapshot and the flight's scheduled departure. |
| Snapshot | Point-in-time feature vector for one flight at one moment (`snapshot_time`). |
| `available_at` | Moment the system may know a record. Features at T use only `available_at <= T`. |
| Sim run | One replay of a historical window through Kafka (`sim_run_id`). |
| METAR / TAF | Airport weather observation / terminal aerodrome forecast. |
| Flight category | VFR / MVFR / IFR / LIFR, derived from ceiling and visibility. |
| GDP / GS | FAA Ground Delay Program / Ground Stop (traffic management initiatives). |
| Champion / challenger | Model version serving decisions / candidate scored in shadow mode. |
| OCC | Airline Operations Control Center, the primary user. |
