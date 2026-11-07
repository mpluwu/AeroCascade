"""Airport congestion features (chapter 04 section 7).

T3.2 replaces this stub with per-airport deques and schedule indices. Until then every congestion
feature is NaN, which keeps the vector's shape fixed (``cascade.features.schema.STUB_FEATURES``).
"""

from __future__ import annotations

import math

NAN = math.nan

CONGESTION_FEATURES = (
    "o_dep_delay_mean_60m",
    "o_dep_del15_share_120m",
    "o_departures_60m",
    "o_sched_deps_next_60m",
    "o_overdue_deps_now",
    "d_arr_delay_mean_60m",
    "d_overdue_arrs_now",
    "d_sched_arrs_next_60m",
)


def congestion_features() -> dict[str, float]:
    """Return the eight congestion features; all NaN in v0."""
    return dict.fromkeys(CONGESTION_FEATURES, NAN)
