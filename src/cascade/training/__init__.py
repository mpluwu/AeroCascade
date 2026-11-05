"""Modeling: dataset builder, baselines, training, tuning, calibration, evaluation, registry, card.

All evaluation here is time-based and keeps every snapshot of a flight in one split, because a
random split would let a model learn from the future of the same operating day.
"""
