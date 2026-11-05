# ADR-010: Realized tail assignments define rotations

Status: proposed

## Context
Rotations carry the propagation signal: a late inbound aircraft delays its next departure (00 §1),
and chains link the legs of one tail (04 §5). The public data only says which aircraft actually
flew. A planned assignment would come from the airline's operations system (10 §2, item 1), and
golden rule 9 keeps proprietary data out. Airlines swap aircraft in response to delays, so realized
rotations hold some information a planner would not have at T−120 min, and this input cannot be made
fully point-in-time with public data.

## Decision
Planned, to be confirmed when implemented: Realized tail assignments define rotations (known
limitation, chapter 10).

## Alternatives
- Planned assignments from the airline's operations system: what production would use, updated as
  swaps happen (10 §2, item 1), but not public, so golden rule 9 rules them out.
- Others: to be filled in when implemented.

## Consequences
What the spec already states:
- Propagation features may look slightly better than they would in real time (10 §2, item 1).
- An optional analysis can perturb 5% of tail links at random and report the sensitivity (10 §2,
  item 1).
- A missing tail number means no chain (04 §5). 88% of cancelled UA rows in 2026-07 have no tail, so
  cancellation chain breaks rarely fire (project notes "Data: cancelled flights").

The rest: to be filled in when implemented.
