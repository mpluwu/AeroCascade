# 00 — Overview

## 1. Problem
Airline Operations Control Centers (OCC) must act on delays before they happen: swap aircraft,
protect connections, re-crew, warn stations. Most delay minutes do not start at the flight that
shows them. They **propagate**: a late inbound aircraft delays its next departure unless the
scheduled turn has slack, and that delay rolls down the aircraft's rotation for the rest of the
day. Weather starts many of these cascades (low ceilings and visibility, thunderstorms, snow and
ice, strong wind), because it cuts airport capacity.

**Question Cascade answers:** *For every flight departing in the next 4 hours, what is the
probability that it departs ≥15 minutes late, how many minutes is it likely to be late, why, and
which later flights of the same aircraft are at risk because of it?*

## 2. Stakeholders and needs
| Stakeholder | Needs | How Cascade serves it |
|---|---|---|
| OCC duty manager (primary user) | Ranked at-risk list ≥2 h ahead; reasons; a small, trustworthy alert set | Calibrated `p_del15`, q50/q90 minutes, top factors, rotation chain view, alert-budget ranking |
| Hub / station control | Airport-level picture: weather, congestion, pending departures | Network map and airport panels |
| Network planning (offline) | Which turns are too tight, which routes propagate delay | Evaluation slices, slack/propagation analysis assets |
| ML / platform team | Reliability, reproducibility, retraining without surprises | Versioned data/features/models, tests, monitoring, gated promotion |
| Course jury | End-to-end MLOps system, design trade-offs, monitoring, ethics | Demo, ADRs, report assets, runbook |

## 3. ML problem framing (course W2)
- **Business objective:** maximize the share of departure-delay minutes flagged at least 2 hours
  ahead, inside an alert budget the OCC can actually review (default 10% of departures).
- **ML task:** binary classification `y_del15` per *(flight, snapshot_time)*, plus quantile
  regression of departure delay minutes (q50, q90).
- **Input:** point-in-time snapshot features: schedule/calendar, rotation and propagation,
  origin/destination weather, airport congestion, historical statistics (TAF forecasts in P1).
- **Output:** calibrated `p_del15`, `delay_q50_min`, `delay_q90_min`, top contributing factors.
- **Objectives:** log loss for the classifier (monotone in propagation features); pinball loss for
  the quantile models. The objectives are **decoupled**: the dashboard ranks by
  `risk = α·p_del15 + β·min(q90/120, 1)`, and α, β can change without retraining.
- **Why ML (W1 criteria):** complex interacting patterns (weather × schedule × rotation ×
  congestion), years of existing data, repetitive predictions at scale (thousands of flights per
  day), patterns that change (seasons, schedules, ATC events), moderate cost of a wrong
  prediction (decision support with a human in the loop). Simpler solutions exist and are
  **mandatory baselines**: route-hour history lookup and a pure propagation heuristic.

## 4. Success metrics (targets to measure honestly, not promises)
| Layer | Metric | Target |
|---|---|---|
| ML | PR-AUC at horizon 120 min, test window | > best baseline by ≥ 0.01 (initial champion gate) |
| ML | Expected calibration error (ECE, 15 bins) | ≤ 0.05 |
| ML | Recall in daily top-10% list at h=120 | reported vs baselines |
| Business proxy | Share of delay minutes (delayed flights) flagged in the top-10% list ≥ 120 min ahead | reported vs baselines |
| Fairness proxy | Gap in PR-AUC between hub and non-hub origins | reported; gap monitored |
| System | BentoML `/score` p99 latency, batch ≤ 64, laptop | ≤ 150 ms |
| System | Trigger → prediction visible in dashboard (wall clock) | ≤ 5 s |
| System | Processor restart | no lost or duplicated predictions (idempotent sinks) |
| System | Batch vs streaming feature parity | exact on fixture days |
| Ops | Retraining DAG for one new BTS month | ≤ 60 min end to end |
| Ops | Injected drift detected | within ≤ 2 monitoring windows |

## 5. Scope
**In (P0):** reporting carrier UA (configurable list), US domestic flights, data window 2023-01 →
2026-08 (extended as BTS publishes new months), METAR for every airport in the carrier's network,
departure-delay ≥ 15 min label, horizons 240/180/120/60/30 min, historical replay through Kafka,
one feature engine, LightGBM + calibration + quantiles, MLflow registry, BentoML serving,
Postgres prediction store, Streamlit dashboard, Prometheus/Grafana, Evidently, Airflow, DVC,
Great Expectations, Feast (sim project), GitHub Actions CI.

**P1:** TAF features (historical + live); live METAR and FAA NAS status layer with a live panel;
Feast live project and what-if scoring on live weather; airport-hour risk model; congestion from
all carriers; ablation study; API-key auth; server-side adaptive batching benchmark.

**P2:** Kubernetes (kind) deployment of serving; image publishing to GHCR; multi-carrier
modelling; cancellation model; watermark-based multi-partition streaming.

**Out:** real-time flight data for the current day (no free public source); passenger, crew or
any personal data; recovery optimization (swap/cancel decisions); any safety-of-flight use.

## 6. Course coverage map
| Week | Topic | Where it lives in Cascade |
|---|---|---|
| W1 | ML systems overview, research vs production | stakeholder table; latency p50/p90/p99 load test; production data issues |
| W2 | ML systems design, MARS, framing | §3 framing, §7 MARS, decoupled objectives (α, β ranking) |
| W3 | Data engineering | CSV → Parquet; Postgres (OLTP) vs DuckDB/Parquet (OLAP); Kafka real-time transport; batch vs stream features |
| W4 | Training data | horizon sampling; natural labels with delayed feedback; class imbalance → PR-AUC, calibration; reservoir sampling in monitoring |
| W5 | Feature engineering | feature catalog, leakage guards, Feast + Redis, Great Expectations |
| W6 | Model development, offline evaluation | baselines, LightGBM, tuning, calibration, slices, ablations; Docker; pytest |
| W7 | Deployment | BentoML (batching, containerization), online vs batch prediction, GitHub Actions |
| W8 | Prediction service II | streaming prediction, event-triggered re-scoring, latency budget |
| W9 | Distribution shift, monitoring | Evidently drift, delayed-label performance monitoring, MLflow |
| W10 | Continual learning, test in production | Airflow retraining, champion/challenger shadow, Prometheus/Grafana (K8s P2) |
| W11 | Infrastructure and tooling | compose profiles, resource sizing, dev environment |
| W12 | Human side of ML | OCC dashboard UX, explanations (LightGBM contributions, SHAP-style), ethics, team roles |

## 7. MARS mapping
- **Reliability:** idempotent sinks, DLQ, retries with backoff, health checks, data-quality
  monitors for silent failures (stale weather, missing features), parity test.
- **Scalability:** stateless scorer workers and BentoML workers scale horizontally; partitioned
  downstream topics; batching. Documented limit: one ordered replay partition and one stateful
  processor (ADR-004).
- **Maintainability:** version everything (code in git, data in DVC, models in MLflow, feature
  schema and event schema versions); ADRs; runbook; tests; CI; typed config.
- **Adaptability:** drift and delayed-label performance monitoring; sliding-window retraining on
  new BTS months and on alerts; champion/challenger with gate and rollback.

## 8. Design decisions to record as ADRs (`docs/adr/`)
| ADR | Decision |
|---|---|
| 001 | Replay historical events as the production simulation (no free real-time flight data; availability times preserved). |
| 002 | One feature engine for batch and streaming; parity beats convenience. |
| 003 | Feature vectors travel inside scoring requests; Feast serves entity lookups for UI and what-if. |
| 004 | Single-partition ordered replay topic (total order, determinism); partitioned downstream topics. |
| 005 | Time-based splits; multi-horizon snapshots with horizon as a feature. |
| 006 | LightGBM + isotonic calibration + monotone constraints; quantile models for minutes. |
| 007 | Stateless sliding-window retraining (monthly + alert-triggered) with gated promotion. |
| 008 | Airflow tasks call the `cascade` CLI in an isolated venv (dependency isolation). |
| 009 | FAA NAS status is a live-only overlay: labels for the recorded period are published after the project ends. |
| 010 | Realized tail assignments define rotations (known limitation, chapter 10). |
| 011 | BentoML loads models from the MLflow alias at runtime (hot swap) instead of baking one model into the image; trade-off: immutability vs fast promotion. |
| 012 | Frozen MinIO image: `bitnamilegacy/minio:2025.7.23-debian-12-r5`, because the upstream images were withdrawn. Accepted and implemented in T0.3. |

## 9. Course timeline (drives the task list)
| Date (2026–27) | Milestone | What the system must provide |
|---|---|---|
| Fri 13 Nov | Individual BentoML class talk (separate from the project) | — |
| Fri 20 Nov | Project proposal (team writes) | walking skeleton running; architecture diagram and data overview assets |
| Fri 27 Nov | Midterm | light week |
| Fri 11 Dec | Progress report (team writes) | full data, first model results vs baselines, working streaming demo |
| Fri 18 Dec | Quiz 2 | light week |
| Mon 28 Dec | Final paper, ICLR format (team writes) | frozen evaluation, monitoring and retraining evidence, all report assets |
| ~Fri 8 Jan | Demo Day (finals week; confirm date) | rehearsed demo, backup recording |
