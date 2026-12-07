# Cascade runbook

How to run, watch and repair the platform on one machine (chapter 07 §9). Commands run from the
repository root in WSL. The README explains what each part is; this page says what to do.

**State on 2026-12-07.** Champion `cascade-del15` v4 by human decision (project notes),
`cascade_evaluate_and_promote` paused in Airflow, `scope.data_end` 2026-08 while 2026-09 is in
`data/`. Check the live state with `uv run cascade registry aliases` before acting on it.

## 1. Start and stop

| Command | Starts | Memory at rest (measured 2026-12-07) |
|---|---|---|
| `make up-core` | Kafka, Postgres, Redis, MinIO, MLflow | 2.4 GB |
| `make up-stream` | core plus BentoML, processor, scorer, label sink, monitor, dashboard | core + 1.6 GB |
| `make up-observe` | core plus Prometheus, Alertmanager, Grafana, kafka-exporter | core + 0.4 GB |
| `make up-airflow` | core plus Airflow (builds `cascade-airflow:3.3.2` first) | core + 1.7 GB, plus 6.5 GB at a retrain's peak |
| `make up-all` | all of the above | 6.1 GB, up to about 12.6 GB during a retrain |

- Every `up-*` target waits until its services are healthy and exits 1 otherwise; `make ps` and
  `make logs SERVICE=<name>` show why. `make check-core` proves the core services work.
- `make down` stops everything and keeps the volumes, so data, models and alerts survive.
- Docker Desktop must be running. If `docker` answers `failed to connect to the docker API at
  npipe:////./pipe/dockerDesktopLinuxEngine`, WSL fell back to the Windows binary because Docker
  Desktop is closed: start it, then wait until `/var/run/docker.sock` exists.
- BentoML needs a `champion` alias in MLflow to become healthy.
- Starting Airflow lets the scheduler run the latest daily interval of `cascade_ingest_bts_monthly`
  at once: if BTS has published a new month, it is ingested and retrained on right away (section 3).
  Pause states live in Postgres and survive restarts.

## 2. Running a simulation

```bash
make up-stream
make replay START=2026-07-15T00:00Z END=2026-07-16T14:00Z SPEED=300   # one run at a time
make replay-stop                                                      # ends it as aborted
curl -s localhost:8003/status                                         # what the monitor did per run
```

- 300x means one simulated day in 4.8 minutes, plus a warm-up replayed at full speed.
- A day's delayed-label performance needs its labels: replay to at least 12:00 UTC of the next day.
  Daily windows start at 08:00 UTC; data quality uses 6-hour windows.
- Watch it on the OCC dashboard (`:8501`) and Grafana's *Model quality & drift* board, whose
  `Sim run` selector replaces the time picker (simulated time).
- `--drop-metar SFO,EWR` (on `cascade replay run`) silences stations, as Drill B does.
- A drill's log: `uv run cascade report drill --drill A|B|C --sim-run-id SIM` writes
  `reports/assets/drills/`.

## 3. New BTS month

**Automatic path.** `cascade_ingest_bts_monthly` asks BTS daily at 05:17 UTC whether the month after
the newest ingested one is published (`cascade ingest next-month`, exit 99 = not yet, every task
skipped). Once it is: download, normalize, validate, events, that month's statistics, feature
backfill, the next month's statistics, then `cascade_train_challenger` with the cutoff at the end of
the month and tuning on. Drill D (2026-09) took 4.2 minutes, then 43 minutes for the tuned retrain.

The retrain registers a `challenger` (BentoML scores it in shadow) and triggers
`cascade_evaluate_and_promote`. That DAG is **paused** by human decision, because a new-month model
now validates on the replay months, so its run waits as *queued*. To decide:

```bash
uv run cascade registry gate --dry-run --challenger N   # the decision, nothing changed
```

- To apply it, unpause the DAG in the Airflow UI (`:8080`) or run `uv run cascade registry gate
  --challenger N`.
- To decline it, mark the queued run *failed* in the Airflow UI with a note saying why.
- Write the drill log with `uv run cascade report drill-d --monthly-run RUN --retrain-run RUN
  --challenger N`.

**After a new month.** The DAG raises `scope.data_end` for its own tasks only. Until
`configs/default.yaml` is changed, `make` targets, the DVC pipeline and the data report stop at the
old month.

**Without Airflow**, the same steps for month `M` (next month `N`):

```bash
export CASCADE__SCOPE__DATA_END=M
uv run cascade ingest bts --start M --end M && uv run cascade ref airports
uv run cascade ingest metar --start M --end M
uv run cascade normalize flights --start M --end M && uv run cascade normalize metar --start M --end M
uv run cascade validate flights --start M --end M && uv run cascade validate metar --start M --end M
uv run cascade events build --start M --end M
uv run cascade features stats --start M --end M
uv run cascade features backfill --start M --end M
uv run cascade features stats --start N --end N
uv run cascade train retrain --cutoff N-01T00:00Z --reason new_month --tune
```

## 4. Promotion and rollback

```bash
uv run cascade registry aliases                       # champion, challenger, previous
uv run cascade registry gate --dry-run                # gate the challenger without acting
uv run cascade registry gate                          # a pass: champion -> challenger, old -> previous
make promote VERSION=n                                # by hand; add a reason with
uv run cascade registry promote n --reason "why"      # ... the CLI directly
make rollback                                         # champion back to previous
curl -s -X POST localhost:3000/model_info -H 'content-type: application/json' -d '{}'
```

- BentoML follows an alias change within 60 s (measured 40-55 s) with no restart. Check
  `/model_info` before trusting a change.
- Rollback removes `previous`, so a second rollback fails instead of bouncing between two versions.
- `previous` is whatever was champion before the last change. After Drill C it is v8, the drill's
  retrained model: **look at the aliases before a rollback.**
- Every decision is recorded three ways: a JSON tag on the version (`gate_decision`,
  `manual_promotion`, `rolled_back_at`), `reports/eval/{run_id}/gate.md`, and an info row in
  `cascade.alerts` (section 5, last entry).
- `make report-assets` copies only the evaluation of the model that passed the initial gate (v4), so
  a later promotion does not change the paper's evaluation tables.

## 5. Alerts

All alerts land in `cascade.alerts`, are counted on Grafana's *Service health* board and appear on
the dashboard's health page. Four are Prometheus rules (`infra/prometheus/rules/cascade.yml`, through
Alertmanager and the monitor's webhook); four are evaluated by the monitor on simulated-time windows.
Acknowledge with `uv run cascade monitor ack ID` or `--all`. A repeated pass or a resent group never
doubles a row (dedupe key).

### ServiceLatencyHigh
*warn*: BentoML `/score` p99 above 0.5 s for 5 minutes (target p99 150 ms, 06 §5).
- **Check:** Grafana *Service health* latency panel; `docker stats` for CPU contention. A retrain
  in Airflow or a feature backfill on the same machine is the usual cause, as is a replay with
  `--max-speed`.
- **Fix:** let the heavy job finish or lower the replay speed. `docker compose restart bento` costs
  about a minute: the scorer holds its batch and pauses, nothing is lost.

### ScorerErrors
*crit*: the scorer failed to score or store a batch.
- **Check:** `make logs SERVICE=scorer`. The reason says which side failed:
  - `bento_unavailable`: BentoML is down or not ready (`/readyz`);
  - a database error: Postgres is away;
  - `bento_refused` (HTTP 4xx): a request BentoML will never accept, such as another feature schema
    version.
- **Behaviour:** the scorer holds the failed batch and pauses its consumer, which stays in its
  group, until the batch scores. A held batch that still fails while BentoML is ready goes to the
  DLQ, so one bad batch cannot stop the stream.
- **Fix:** bring the dependency back. For a schema refusal, roll back to a champion with the
  serving schema.

### ConsumerLagHigh
*warn*: the scorer is more than 5,000 requests behind for 5 minutes.
- **Check:** Grafana *Stream* board, and whether ScorerErrors is firing too (a paused scorer
  builds lag).
- **Fix:** fix the cause. The lag drains by itself, and a replay faster than scoring catches up
  when it ends.

### ModelLoadFailed
*crit*: BentoML could not load the model behind an alias. The model it had keeps serving.
- **Check:** `make logs SERVICE=bento`, `/model_info` (`load_failures`), MLflow (`:5000`) and MinIO
  (`:9001`) health, and that the version's artifacts exist.
- **Fix:** point the alias back with `make rollback`, or `make promote` a version that loads.

### PerformanceDrop
*crit*, daily: the champion's delayed-label PR-AUC (time triggers) is more than 0.10 below what its
calibration expects for the day's base rate, on 2 consecutive days. **Action:** the monitor starts
`cascade_retrain_on_alert` with run id `alert__PerformanceDrop_<sim run>_v<version>`, one per run
and model version, with the cutoff at the simulated time of the alert.
- **Check:** the alert's payload (both days, actual and expected); Grafana *Model quality & drift*;
  whether BaseRateShift fired too. On heavy-delay days the expectation is high: above a base rate of
  about 0.48 the linear expectation passes 1 (project notes, Drills A, B, C).
- **Next:** the retrain takes about 14 minutes. Its gate waits queued while the promotion DAG is
  paused (section 3); decide with `cascade registry gate --dry-run --challenger N`.
- **If Airflow is down:** the alert keeps its trigger action and later passes retry. The run id
  is fixed, so a retry never starts a second retrain.

### FeatureDrift
*warn*, daily: at least half of the drift features beyond their calibrated thresholds (the q95 of
the champion's own test days). Human review only, never a retrain trigger (ADR-007).
- **Check:** `cascade.drift_reports` (`drifted_features`) and Evidently's HTML report in MinIO
  (`s3://reports/drift/{sim_run_id}/`). Ask whether it is a weather day.
- **Context:** on the most weather-drifted replay day (2026-09-20) the share was 0.33, so the alert
  is rare by design. Treat it as a strong multi-feature shift.

### StaleWeather
*warn*, 6 hours: more than 20% of scoring requests have a stale or missing origin METAR. A
data-pipeline problem, not a model one: the model keeps serving with those features missing.
- **Check:** which stations went quiet (METAR events in the processor logs; the live pollers when
  live).
- **Context:** in a replay, check for `--drop-metar`. The rule counts origin METARs, so the share
  follows the traffic mix: in Drill B, 25% at night and 13-15% by day for the same two silent hubs.
- **Fix:** restore the feed.

### BaseRateShift
*info*, daily: the day's delay rate differs from the champion's test period by more than 0.10. It
only annotates the boards. Read PerformanceDrop and FeatureDrift with it in mind.

### PromotionGate, ManualPromotion, Rollback
*info* rows written by `cascade registry gate`, `promote` and `rollback`. They record decisions, not
problems; their payload holds the versions and the reason.

## 6. Where things live

| What | Where |
|---|---|
| Airflow (DAGs, task logs) | `http://localhost:8080`, user `AIRFLOW_ADMIN_USER`, password `AIRFLOW_ADMIN_PASSWORD` in `.env` (dev-only login) |
| Grafana | `http://localhost:3001`, user `admin`, `GRAFANA_ADMIN_PASSWORD` |
| Prometheus, Alertmanager | `:9090`, `:9094` |
| MLflow (runs, registry, aliases) | `http://localhost:5000` |
| MinIO console (artifacts, drift reports, DVC) | `http://localhost:9001`, `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` |
| BentoML, monitor, processor, scorer | `:3000`, `:8003/status`, `:8001/metrics`, `:8002/metrics` |
| OCC dashboard | `http://localhost:8501` |
| Service logs | `make logs SERVICE=<name>` (JSON lines) |
| Simulation results | Postgres `cascade.sim_runs`, `predictions`, `monitoring_metrics`, `drift_reports`, `alerts` |
| Data | `data/` (raw, interim, processed, events, features, training, retrain/`<cutoff>`), DVC in MinIO |
| Reports | `reports/eval/{run_id}/` per model, `reports/assets/` with `MANIFEST.md` (`make report-assets`) |
| Decisions and deviations | project notes, `docs/adr/` |

## 7. Common failures and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `ports are not available` for 5432 | A Windows Postgres service holds the port | `CASCADE__POSTGRES__PORT=5433` in `.env` (this machine has it) |
| `make env` refuses to create `.env` | Volumes exist that are tied to the old secrets | Restore the old `.env`; a new one only after removing the volumes, which deletes their data |
| Bento never healthy | No `champion` alias, or MLflow down | `uv run cascade registry aliases`; `make up-core` |
| A DAG missing in Airflow, no import error | Safe-mode discovery: the file must mention "airflow" and "dag" | Mention both, as `cascade_train_challenger.py` does |
| A code change has no effect in a DAG task | The Airflow image installs Cascade non-editable | `make up-airflow` rebuilds it |
| Airflow exits with `invalid choice` at start | The image passes the command to `airflow` | `command: [bash, script]` (as in compose) |
| A new month ingested as soon as Airflow started | `catchup=False` runs the latest interval | Pause `cascade_ingest_bts_monthly` if unwanted |
| Containers cannot read files under `data/` | Wrong owner or mode | `AIRFLOW_UID` in `.env` (`make env` fills it); `chmod go+r` |
| `Connection pool is full` warnings when loading models | MLflow's parallel artifact download | Harmless |
| A retrain is killed or the machine swaps | Retrain peak 6.5 GB, tuned longer, on top of the stack | Stop the stream profile first, or give WSL more memory (`.wslconfig`, 20 GB here) |
| The scorer stops consuming | It holds a failed batch (ScorerErrors) | Fix BentoML or Postgres; it resumes by itself |
