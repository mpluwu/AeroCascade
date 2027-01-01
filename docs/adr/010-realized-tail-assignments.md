# ADR-010: Realized tail assignments define rotations

Status: accepted

## Context
Rotations carry the propagation signal: a late inbound aircraft delays its next departure (00 §1),
and chains link the legs of one tail (04 §5). The public data only says which aircraft actually
flew. A planned assignment would come from the airline's operations system (10 §2, item 1), and
golden rule 9 keeps proprietary data out. Airlines swap aircraft in response to delays, so realized
rotations hold some information a planner would not have at T−120 min, and this input cannot be made
fully point-in-time with public data.

## Decision
Realized tail assignments define rotations (known limitation, chapter 10).

## Alternatives
- Planned assignments from the airline's operations system: what production would use, updated as
  swaps happen (10 §2, item 1), but not public, so golden rule 9 rules them out.
- No rotation features: removes the risk, but also most of the model. Without them the test PR-AUC
  falls from 0.613 to 0.476.

## Consequences
What the spec already states:
- Propagation features may look slightly better than they would in real time (10 §2, item 1).
- A missing tail number means no chain (04 §5). 88% of cancelled UA rows in 2026-07 have no tail, so
  cancellation chain breaks rarely fire.

From the implementation:
- `uv run cascade evaluate tail-swaps` measures how much the champion depends on the exact assignment:
  it exchanges the tail numbers of 5% of a test month's flights, replays the month and compares PR-AUC.
  The result goes to `reports/assets/eval/tail_swaps.json`. Measured on 2026-01 with champion v4:
  3,120 of 62,395 flights exchanged, PR-AUC 0.599 to 0.549 (-0.050, 95% interval -0.054 to -0.045).
- The test shows sensitivity to wrong links. It cannot show how much the airline's real swaps help the
  model, because the planned assignment is not public.
