# 10 — Ethics, risks and limitations

These are engineering requirements and source notes for the paper's Ethical Considerations
section.

## 1. Ethical, privacy, fairness and security considerations
| Topic | Consideration | What the system does |
|---|---|---|
| Privacy | No passenger, crew or personal data. Tail numbers are public aircraft registrations. | Personal data never enters payloads, logs or features. |
| Intended use | Decision support for OCC staff; a human stays in the loop. | Model card lists out-of-scope uses (safety of flight, automated cancellations, passenger promises). Dashboard shows uncertainty and factors. |
| Automation bias | Staff may over-trust a single number. | q50–q90 interval, plain-language factors, "shadow" labels, calibrated probabilities with documented ECE. |
| Fairness across airports | Small airports have less data; weaker predictions could steer OCC attention toward hubs and away from smaller stations (and their passengers). | Hub vs non-hub slice metrics in evaluation and monitoring; gap reported in the model card; promotion gate blocks slice regressions. |
| Transparency | Decisions must be explainable to stations. | Per-prediction contributions; feature catalog and data card; ADRs. |
| Data licensing | Public sources with different terms. | Attribution for IEM in README, data card and paper; BTS/AWC/FAA are US government data; manifests record provenance. |
| Respect for public infrastructure | Free APIs can be overloaded by careless clients. | Rate limits, caching, User-Agent, sleeps (chapter 02 §2). |
| Security | Exposed services, injected inputs, poisoned data. | Localhost ports, API key for admin endpoints, input validation and size limits, safe XML parsing, validation suites before data reaches training. |
| Environmental cost | Small: CPU-only training of tree models; a few GB of data. | Report training time and hardware in MLflow. |

## 2. Limitations and threats to validity
1. **Realized tail assignments (ADR-010).** BTS gives the aircraft that actually flew. Airlines
   swap aircraft in response to delays, so realized rotations contain some information that a
   planner would not have at T−120 min. In production, the planned assignment would come from the
   airline's operations system and update as swaps happen. Effect: propagation features may look
   slightly better than they would in real time. Optional analysis: perturb 5% of tail links
   randomly and report the sensitivity.
2. **Event availability approximations.** Gate-out times are taken as known exactly when they
   happen; METAR availability uses a fixed 10-minute latency; cancellation and diversion times
   are unknown and set conservatively (scheduled departure / scheduled arrival).
3. **Excluded outcomes.** Cancelled and diverted flights are excluded from labels, so the most
   severe disruption days are partly under-represented in evaluation.
4. **Scope.** One reporting carrier (UA) and in-scope-only congestion (P0). Other carriers'
   operations at shared airports are invisible unless the P1 all-carrier congestion is built.
5. **Replay is not live.** The simulation reproduces information timing, not the operational
   feedback of a real OCC (decisions taken because of predictions would change outcomes).
6. **Label lag of the real data source.** BTS publishes about 7 weeks after month end, so "new
   month" retraining in this project reflects data publication, not operational latency.
7. **No historical ATC programs.** FAA NAS status cannot be used for training within the project
   timeline (ADR-009).
8. **Known anomalies** (outages, shutdown, runway closures) change behaviour; evaluation is
   reported with and without anomaly periods.

## 3. Risk register
| # | Risk | Likelihood | Impact | Mitigation | Owner role |
|---|---|---|---|---|---|
| R1 | Scope too large for 7 weeks | high | high | walking skeleton first; strict P0/P1/P2; weekly scope check against the task list | all |
| R2 | Integration failures late in the term | medium | high | end-to-end skeleton by 19 Nov; `make smoke` in CI; integration tests nightly | OPS |
| R3 | Laptop resources (RAM) | medium | medium | compose profiles; training outside containers; float32 + sampling | OPS |
| R4 | External API changes or outages | medium | medium | caching, manifests, raw archives, fixtures; ingestion done early | DATA |
| R5 | Leakage inflating results | medium | high | chapter 04 §10 guards; reviewers check every new feature | MODEL |
| R6 | Library API changes (Evidently, Feast, Airflow 3, MLflow 3) | high | medium | verify against installed versions; adapters isolate library calls; project notes log | all |
| R7 | Demo-day failure | medium | high | rehearsals, `make demo`, recorded backup, DB snapshot | OPS |
| R8 | A team member cannot explain a module at Demo Day | medium | high | CODEOWNERS per module; each owner reviews and walks through their module before each milestone | all |
| R9 | BTS new month late | low | low | drills A–C do not depend on it; D runs when data appears | DATA |
| R10 | Drift drill C shows no decay | medium | low | report honestly; use drill B and a synthetic perturbation | MODEL |

## 4. Module ownership
CODEOWNERS assigns a responsible person to every module. Each member must be able to explain and
defend the modules they own at Demo Day.
