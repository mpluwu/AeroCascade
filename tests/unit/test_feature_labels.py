"""Every feature has a plain-language label (09 §1 UX rules)."""

from cascade.features.labels import FEATURE_LABELS, label
from cascade.features.schema import FEATURE_NAMES


def test_every_feature_has_a_label_in_schema_order() -> None:
    assert tuple(FEATURE_LABELS) == FEATURE_NAMES
    assert all(text and text != name for name, text in FEATURE_LABELS.items())


def test_labels_are_distinct() -> None:
    assert len(set(FEATURE_LABELS.values())) == len(FEATURE_LABELS)


def test_the_propagation_label_from_the_spec() -> None:
    assert label("prop_delay_est_min") == "Late inbound aircraft (propagated)"
    assert label("o_vis_sm") == "Origin visibility"
    assert label("unknown_feature") == "unknown_feature"
