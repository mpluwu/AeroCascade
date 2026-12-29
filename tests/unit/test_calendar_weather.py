"""Holiday window and 3-hour weather features (T3.3, chapter 04 sections 4 A and 6)."""

import math
from datetime import UTC, date, datetime, timedelta

import pytest

from cascade.features.calendar import holiday_window_dates, is_holiday_window
from cascade.features.weather import MetarObs, StationWeather, weather_features

T = datetime(2026, 7, 15, 12, tzinfo=UTC)


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 7, 1), 1.0),  # Independence Day is a Saturday; observed Friday July 3
        (date(2026, 7, 6), 1.0),
        (date(2026, 7, 7), 0.0),
        (date(2026, 7, 15), 0.0),
        (date(2025, 12, 30), 1.0),  # two days before New Year's Day 2026, across the year
        (date(2026, 11, 26), 1.0),  # Thanksgiving
    ],
)
def test_holiday_window(day: date, expected: float) -> None:
    assert is_holiday_window(day, 2) == expected


def test_window_width_comes_from_the_argument() -> None:
    assert is_holiday_window(date(2026, 7, 7), 4) == 1.0
    assert date(2026, 7, 4) in holiday_window_dates(2026, 0)


def obs(minutes_before: int, vis: float, ceiling: float, fltcat: float) -> MetarObs:
    observed = T - timedelta(minutes=minutes_before)
    return MetarObs(
        available_at=observed + timedelta(minutes=10),
        obs_time=observed,
        vis_sm=vis,
        ceiling_ft=ceiling,
        wind_kt=5.0,
        gust_kt=math.nan,
        fltcat=fltcat,
        wx_ts=0,
        wx_fog=0,
        wx_snow=0,
        wx_freezing=0,
        wx_rain=0,
        temp_c=15.0,
        dewpoint_c=10.0,
    )


def station(*reports: MetarObs) -> StationWeather:
    weather = StationWeather()
    for report in reports:
        weather.add(report)
    return weather


def test_three_hour_window_takes_the_worst_report_still_inside_it() -> None:
    weather = station(
        obs(200, 0.25, 100, 3),  # available 190 min before T: outside (T - 3 h, T]
        obs(170, 0.75, 400, 3),  # available 160 min before T: inside
        obs(100, 5.0, 2000, 1),
        obs(15, 10.0, 12000, 0),
    )
    features, stamp = weather_features("o", weather, T, timedelta(minutes=120), timedelta(hours=3))
    assert features["o_vis_sm"] == 10.0
    assert features["o_vis_min_3h"] == 0.75
    assert features["o_ceiling_min_3h"] == 400
    assert features["o_fltcat_max_3h"] == 3
    assert stamp == T - timedelta(minutes=5)


def test_missing_values_are_skipped_and_all_missing_is_nan() -> None:
    weather = station(obs(60, math.nan, 800, math.nan), obs(15, math.nan, math.nan, math.nan))
    features, _ = weather_features("d", weather, T, timedelta(minutes=120))
    assert math.isnan(features["d_vis_min_3h"])
    assert features["d_ceiling_min_3h"] == 800
    assert math.isnan(features["d_fltcat_max_3h"])


def test_a_stale_latest_report_blanks_the_window_too() -> None:
    weather = station(obs(150, 0.5, 200, 3))
    features, _ = weather_features("o", weather, T, timedelta(minutes=120))
    assert features["o_metar_age_min"] == 150
    assert math.isnan(features["o_vis_min_3h"])
