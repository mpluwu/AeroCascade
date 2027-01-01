# Cascade

**Cascade warns airline controllers, up to four hours ahead, which flights are likely to leave late
because of a delay that started on an earlier flight of the same aircraft.**

It is a complete MLOps system built on public US data: it cleans the data, computes features, trains
and serves a model, shows its predictions on a dashboard, watches their quality and retrains when
that quality drops. YZV448E final project, Istanbul Technical University, Fall 2026.

![Graphical abstract: one late aircraft delays its next flights, Cascade sees it coming, controllers act early](docs/images/graphical_abstract.png)

## Results

Test period: January to June 2026, 402,681 United flights, 120 minutes before departure. 17.8% of
them left at least 15 minutes late, so random guessing has a PR-AUC of 0.178.

| Model | PR-AUC | Late flights found by checking the riskiest 10% |
|---|---|---|
| Hourly delay rate | 0.248 | 15.7% |
| Route and hour history | 0.262 | 17.0% |
| Rule: inbound delay minus spare ground time | 0.381 | 29.2% |
| Logistic regression, same features | 0.580 | 34.7% |
| **Cascade (LightGBM)** | **0.613** | **36.5%** |

Following the aircraft is what makes it work: trained without the rotation features, Cascade falls to
0.476, below logistic regression.

| The running system | Measured |
|---|---|
| Event to new prediction in the database (p95) | 0.41 s with one model, up to 2.4 s with the challenger and monitoring running |
| Scoring service at 50 requests/s (p99) | 98.6 ms |
| Live features equal to the offline ones, one full day | 14,857 of 14,857 predictions |
| Processor and scorer killed during a run | 5,546 of 5,546 predictions arrived, no duplicates |
| Quality alert to a retrained model in charge | 14 min, without help |

## How it works

![The system: one event log feeds training and live scoring; monitoring starts retraining](docs/images/system.png)

| Stage | What happens | Code |
|---|---|---|
| Data engineering | Download, convert to UTC, validate (Great Expectations), store as Parquet, version (DVC) | `ingest`, `normalize`, `validate` |
| Event log | Every record carries the moment it became known, so no score can use the future | `events` |
| Features | One engine computes 70 features, for training and for the live stream | `features`, `rotation` |
| Training | Baselines, LightGBM, calibration, delay range; runs and versions in MLflow | `training` |
| Deployment | Kafka, a stream processor, a BentoML service, PostgreSQL; a challenger model scores in shadow | `stream`, `serving` |
| Monitoring | Evidently, Prometheus, Grafana; quality is measured once the real delays arrive | `monitoring`, `infra` |
| Continual learning | Airflow retrains; a new model must beat the old one on a held-out month | `training`, `airflow` |
| Dashboard | Network map, ranked flights with reasons, aircraft rotation, what-if, health, ML lifecycle | `dashboard` |

There is no free source of live US flight data, so "live" means a **replay**: past days are played
through Kafka on an accelerated clock, and every service behind Kafka runs as it would in production.

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and `make` (on Windows, use WSL). On Ubuntu also run
`sudo apt install libgomp1`.

**Check the code.** No Docker, data or credentials needed:

```bash
git clone https://github.com/mpluwu/AeroCascade.git
cd AeroCascade
make setup
make ci        # lint, types, more than 1,500 tests and a small end-to-end run
```

**Run the system.** Needs Docker with Compose v2 and about 6 GB of free memory:

```bash
make demo-skeleton   # one month of public data, a small model, all services, a 6-hour replay
```

The first run downloads the data, which takes about 15 minutes. Then open:

| Page | Address |
|---|---|
| Dashboard | <http://localhost:8501> |
| MLflow: experiments and model versions | <http://localhost:5000> |
| Grafana, after `make up-observe` | <http://localhost:3001> |
| Airflow, after `make up-airflow` | <http://localhost:8080> |

`make env` writes random passwords to `.env`, which stays on your machine. `make replay-stop` ends a
replay, `make down` stops everything and keeps the data, and `make` lists all commands.

**Reproduce the results.** Downloads about 3 GB; 16 GB of memory is recommended:

```bash
make up-core
make dataset         # runs the whole DVC pipeline: download, clean, event log, features, splits
make evaluate        # baselines
make train           # the model, about an hour
make initial-gate    # makes it the live model if it beats the baselines
make ablations       # the model without each feature group
```

## Data

| Source | What we use | Amount |
|---|---|---|
| [BTS On-Time Performance](https://www.transtats.bts.gov/), US Department of Transportation | Schedules, real times, tail numbers, cancellations | 2,847,238 United flights, January 2023 to August 2026 |
| [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), Iowa State University | Airport weather reports (METAR) | 5.3 million reports, 140 airports |

Both are public. The data are not stored in this repository: the commands above download them. They
contain no information about passengers or crew. The label, a departure at least 15 minutes late, is
known as soon as the flight leaves, so nobody has to label anything by hand. Between 10.6% (November
2023) and 32.6% (July 2023) of a month's flights were late.

## Limits

- One airline, and no information about crew, maintenance, gates or air traffic control.
- The records show which aircraft flew, not which one was planned, so the rotation features may look
  better than in real use ([ADR-010](docs/adr/010-realized-tail-assignments.md)). The model depends on
  this link: when 5% of January's flights exchange their aircraft, PR-AUC falls from 0.599 to 0.549.
- Evening flights on the last day of each month are missing from the training and test sets because
  of a time-zone error found late (0.6% of flights). Scoring them changes the test PR-AUC by 0.0001.
- The feature-drift alert has never fired: on all 92 days we checked (July to September 2026), at most
  44% of the features drifted and the threshold is 50%. It is not proven yet.
- Cascade has never scored a real live flight, and it has no user login. It gives advice only, and a
  person makes every decision.

## Team

| Member | Responsible for | Folders |
|---|---|---|
| Sara Dadashova ([@mpluwu](https://github.com/mpluwu)) | Data ingestion, cleaning, validation, versioning | `ingest`, `normalize`, `validate`, `reference` |
| Aitsham Arshad ([@aitsham03](https://github.com/aitsham03)) | Event log, feature engine, stream processing | `events`, `features`, `rotation`, `stream` |
| Ali Gökçe ([@itu-itis23-gokcea23](https://github.com/itu-itis23-gokcea23)) | Serving, dashboard, monitoring, containers, CI, Airflow | `serving`, `dashboard`, `monitoring`, `infra`, `airflow` |
| Osmancan Sarı ([@osmancan-sari](https://github.com/osmancan-sari)) | System design, model training and evaluation, retraining, integration | `training` |

## More documentation

- [Operations reference](docs/operations.md): every service, command and setting
- [Runbook](docs/runbook.md): what to do when an alert fires or something breaks
- [Model card](docs/model_card.md): intended use, training data and all results. It names commit
  `59e531c` of our development copy, which is `1c7e73f` in this repository.
- [Design decisions](docs/adr/): what we chose, what we rejected and what it costs
- [Specification](docs/spec/README.md): the original plan, chapter by chapter
