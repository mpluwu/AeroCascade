"""The one feature engine: calendar, propagation, weather, congestion and stats features.

Batch backfill, the streaming processor and the what-if API all call this package. Having one
implementation is what rules out training/serving skew, and the parity test keeps that true.
"""
