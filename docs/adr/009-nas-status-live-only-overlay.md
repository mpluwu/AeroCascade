# ADR-009: FAA NAS status is a live-only overlay

Status: proposed

## Context
FAA NAS status reports traffic management initiatives such as Ground Delay Programs and Ground
Stops, which makes it a natural candidate for a model feature. It cannot be one within this project.
There is no usable history, because the FAA advisories database keeps only about the last two weeks.
And the months Cascade could record itself (Nov-Dec 2026) get their BTS labels only after the
project ends (02 §8). So no period holds both NAS data and labels in time for training.

## Decision
Planned, to be confirmed when implemented: FAA NAS status is a live-only overlay: labels for the
recorded period are published after the project ends.

## Alternatives
- NAS as a training feature: not possible within the project timeline, for the reasons above (02 §8,
  10 §2, item 7).
- Others: to be filled in when implemented.

## Consequences
What the spec already states:
- The dashboard's live panel shows active NAS programs as context, and they do not change model
  scores (06 §8).
- The raw feed is still archived, as a recorded dataset for future work (02 §8, 06 §8, 07 §7).
- The model knows nothing about historical ATC programs, a listed limitation (10 §2, item 7).
- It is P1 work (00 §5).

The rest: to be filled in when implemented.
