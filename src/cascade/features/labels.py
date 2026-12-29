"""Plain-language names of the features, for explanations and the dashboard (09 §1, W12).

An OCC controller reads "Late inbound aircraft (propagated)", not ``prop_delay_est_min``. Every
feature of the schema has a label (``tests/unit/test_feature_labels.py`` checks it), so a new
feature cannot reach the dashboard unexplained. Origin and destination weather share one wording
with the airport in front.
"""

from __future__ import annotations

from cascade.features.schema import FEATURE_NAMES

_WEATHER = {
    "vis_sm": "visibility",
    "ceiling_ft": "cloud ceiling",
    "wind_kt": "wind",
    "gust_kt": "gusts",
    "fltcat": "flight category (VFR to LIFR)",
    "wx_ts": "thunderstorm",
    "wx_fog": "fog or mist",
    "wx_snow": "snow",
    "wx_freezing": "freezing precipitation",
    "wx_rain": "rain",
    "temp_c": "temperature",
    "dewpt_spread_c": "temperature-dewpoint spread (fog risk)",
    "vis_min_3h": "lowest visibility, last 3 h",
    "ceiling_min_3h": "lowest ceiling, last 3 h",
    "fltcat_max_3h": "worst flight category, last 3 h",
    "metar_age_min": "age of the latest weather report",
}

_OTHER = {
    "horizon_min": "Minutes before scheduled departure",
    "sched_dep_hour_local": "Departure hour (local)",
    "sched_dep_dow_local": "Day of week",
    "sched_dep_month": "Month",
    "is_holiday_window": "Near a federal holiday",
    "sched_block_min": "Scheduled block time",
    "distance_mi": "Route distance",
    "origin": "Origin airport",
    "dest": "Destination airport",
    "carrier": "Carrier",
    "origin_is_hub": "Leaves from a hub",
    "dest_is_hub": "Flies to a hub",
    "leg_index_of_day": "Aircraft's leg number today",
    "is_first_leg": "First leg of the aircraft (no inbound)",
    "sched_turn_min": "Scheduled turn time",
    "inbound_status": "Inbound aircraft status",
    "inbound_dep_delay_min": "Inbound aircraft departure delay",
    "inbound_arr_delay_min": "Inbound aircraft arrival delay",
    "inbound_dep_overdue_min": "Inbound aircraft overdue to depart",
    "inbound_arr_overdue_min": "Inbound aircraft overdue to arrive",
    "inbound_arr_delay_est_min": "Projected inbound arrival delay",
    "slack_min": "Turn slack after minimum turn time",
    "prop_delay_est_min": "Late inbound aircraft (propagated)",
    "upstream_max_delay_min": "Worst delay earlier in the rotation",
    "upstream_unresolved_legs": "Earlier legs still flying or not yet out",
    "o_dep_delay_mean_60m": "Origin departure delays, last hour",
    "o_dep_del15_share_120m": "Origin share of late departures, last 2 h",
    "o_departures_60m": "Origin departures, last hour",
    "o_sched_deps_next_60m": "Origin departures scheduled, next hour",
    "o_overdue_deps_now": "Origin departures overdue now",
    "d_arr_delay_mean_60m": "Destination arrival delays, last hour",
    "d_overdue_arrs_now": "Destination arrivals overdue now",
    "d_sched_arrs_next_60m": "Destination arrivals scheduled, next hour",
    "route_del15_rate_12m": "Route's late-departure rate, last 12 months",
    "route_dep_delay_p75_12m": "Route's typical bad-day delay (75th percentile)",
    "origin_hour_del15_rate_12m": "Late-departure rate at this airport and hour",
    "route_padding_min": "Schedule padding on the route",
    "origin_min_turn_min": "Minimum turn time at the origin",
}


def _labels() -> dict[str, str]:
    labels = dict(_OTHER)
    for field, text in _WEATHER.items():
        labels[f"o_{field}"] = f"Origin {text}"
        labels[f"d_{field}"] = f"Destination {text}"
    return {name: labels[name] for name in FEATURE_NAMES}


FEATURE_LABELS: dict[str, str] = _labels()


def label(name: str) -> str:
    """Return a feature's plain-language label; an unknown name is returned as it is."""
    return FEATURE_LABELS.get(name, name)
