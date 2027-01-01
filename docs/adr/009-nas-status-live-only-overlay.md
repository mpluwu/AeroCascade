# ADR-009: FAA NAS status is a live-only overlay

Status: accepted

## Context
FAA NAS status reports traffic management initiatives such as Ground Delay Programs and Ground
Stops, which makes it a natural candidate for a model feature. It cannot be one within this project.
There is no usable history, because the FAA advisories database keeps only about the last two weeks.
And the months Cascade could record itself (Nov-Dec 2026) get their BTS labels only after the
project ends (02 §8). So no period holds both NAS data and labels in time for training.

## Decision
FAA NAS status is a live-only overlay: labels for the recorded period are published after the project
ends. It never enters the model. The overlay itself was left out of this version.

## Alternatives
- NAS as a training feature: not possible within the project timeline, for the reasons above (02 §8,
  10 §2, item 7).
- Use the delay causes BTS publishes instead: they are known only weeks later, so they would leak the
  future into the features.

## Consequences
What the spec states for a version that has the overlay:
- A live panel would show active NAS programs as context, without changing model scores (06 §8).
- The raw feed would be archived for future work (02 §8, 06 §8, 07 §7).
- The model knows nothing about historical ATC programs, a listed limitation (10 §2, item 7).
- It is P1 work (00 §5).

What was built:
- Neither the panel nor the archive exists. The topics `live.nas.v1` and `live.metar.v1` and the `live`
  section of the config are reserved for them.
- A ground stop reaches the model only indirectly, through the delays and waiting flights it causes at
  the airport.
