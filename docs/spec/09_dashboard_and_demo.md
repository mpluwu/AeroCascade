# 09 — OCC dashboard and demo

## 1. Dashboard (Streamlit, `cascade.dashboard.app`, port 8501)
Reads Postgres (read-only user), Feast online stores and BentoML. Feast is read through BentoML's
`/airport_state` (T4.7), so the dashboard image carries no Feast client. Refreshes every
`dashboard.refresh_seconds` (use the Streamlit auto-rerun mechanism of the installed version,
e.g. fragments with a run interval). A header shows the active sim run, the sim clock, speed,
champion/challenger versions and open alerts (this run's, and service alerts without a run). The
look is in `src/cascade/dashboard/.streamlit/config.toml`; colours come from the report palette.

| Page | Content | P |
|---|---|---|
| Network | Five numbers for the whole network; map (pydeck) of airports over state borders that ship with the package, so it needs no internet: size = scheduled departures in the next 2 h, colour = flight category; next to it the hubs with weather, traffic, `o_overdue_deps_now`, mean departure delay last 60 min and flights on the alert list | P0 |
| At-risk flights | Flights departing in the next 4 h ranked by `risk = α·p_del15 + β·min(q90/120, 1)` (α, β from config, adjustable in a menu above the table — W2 decoupled objectives). Columns: flight, route, sched dep (local), tail, horizon, `p_del15` bar, q50/q90, risk trend of the last scores, top 3 factors from `/explain`, trigger of the last update. The alert list is the top `alert_budget_share` of the network's departures in the window, with factors; the rest follows in a second table, and a filter never changes which flights are on the list. Filters: origin, hub only, minimum probability | P0 |
| Rotation chain | Select a tail (or a row of the at-risk table): the chain in one sentence, a timeline of the legs with scheduled vs actual or projected blocks (q50, tail to q90), score history per leg on the same clock, slack per turn and propagated delay estimate. Shows the cascade re-scoring visually | P0 |
| Model & data health | Predicted against actual share of late departures per hour, latest window metrics (PR-AUC, Brier, ECE, base rate vs mean prediction), drift share, stale-METAR share, alerts; links to Grafana, MLflow, Airflow | P0 |
| ML lifecycle | One card per stage (data, features, training and evaluation, deployment, monitoring, continual learning), the champion against its best baseline on the test months, every model version with its gate decision, and the alert list's value at hubs and at other airports. Test results and decisions come from the MLflow registry | P0 |
| Live | Live hub weather from `cascade_live`, active FAA NAS programs, what-if scoring form (live mode); clear banner: "live weather only, no live flight data" | P1 |
| What-if (sim) | Same form against the sim airport state at the current sim time | P0 |

UX rules (W12): show uncertainty (q50–q90) next to every probability; explain with plain-language
factor names (keep a mapping from feature name to label, e.g. `prop_delay_est_min` → "Late inbound
aircraft (propagated)"), triggers and monitoring numbers; never present a probability as certainty
(the screen stops at 1% and 99%); mark shadow scores as such.

## 2. Demo-day selection — `make demo-days`
Ranks days in the replay window by hub weather impact: IFR/LIFR hours at hubs (METAR) and
weather-attributed delay minutes (BTS cause columns, analysis-only). Outputs the top 5 days with a
one-line description each to `reports/assets/demo_days.md`, and every day to `demo_days.csv`. Summer mornings at SFO (low stratus)
and summer thunderstorms at EWR, ORD, IAH and DEN are the expected candidates.

## 3. Demo script (≈10 min; adapt to the jury's time slot)
1. **Problem and architecture (1 min):** the question from chapter 00, the component diagram.
2. **Start a replay (1 min):** `make demo` (05:00 local at the day's worst hub, 300x); show the
   sim clock in the dashboard header and events flowing on Grafana's stream board.
3. **Network and at-risk list (2 min):** fog builds at SFO; SFO departures climb the ranking; open
   the factors of the top flight.
4. **Propagation (2 min):** open the aircraft's rotation chain; an inbound gate-out arrives late
   and the downstream legs (e.g. SFO→ORD→EWR) are re-scored within seconds (`event:inbound_out`).
5. **Operations (2 min):** Grafana service-health and model-quality boards (latency p99, consumer
   lag, window PR-AUC with delayed labels, drift share); MLflow champion vs challenger; the
   Airflow run of the latest monthly retrain and its gate decision.
6. **Live layer (1 min, P1):** today's real hub weather and FAA programs; a what-if score.
7. **Design decisions and lessons (1 min):** parity, point-in-time correctness, why feature drift
   does not trigger retraining, limitations.

## 4. Backup plan
- `make demo` checks every service, the event log and the loaded champion, prints what to show in
  which order, then replays the demo day; it starts nothing if a check fails. Rehearse it twice.
- Record a 4–5 minute screen video of the full demo and keep screenshots of every step in
  `reports/assets/demo_backup/`.
- A finished run stays in the Postgres volume, so the dashboard shows the last rehearsal even if
  nothing streams on the day. Take a `pg_dump` only to move that run to another machine.
- Pre-demo checklist: Docker Desktop memory, `make check-core`, champion loaded
  (`/model_info`), replay day selected, Grafana logged in, browser tabs open, network not required
  except for the live panel.
