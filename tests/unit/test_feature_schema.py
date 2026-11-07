"""Feature schema fs_v1: shape, names, forbidden columns and the hash a model is tied to."""

from cascade.features.schema import (
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    FEATURES,
    STUB_FEATURES,
    is_forbidden,
    schema_hash,
)


def test_seventy_features_in_the_catalog_order() -> None:
    # 15 schedule + 10 rotation + 32 weather + 8 congestion + 5 stats (chapter 04 section 4).
    assert len(FEATURES) == 70
    groups = [spec.group for spec in FEATURES]
    assert groups.count("schedule") == 15
    assert groups.count("rotation") == 10
    assert groups.count("weather") == 32
    assert groups.count("congestion") == 8
    assert groups.count("stats") == 5
    assert FEATURE_NAMES[0] == "horizon_min"
    assert len(set(FEATURE_NAMES)) == 70


def test_categoricals_are_the_three_codes() -> None:
    assert CATEGORICAL_FEATURES == ("origin", "dest", "carrier")


def test_version_is_fs_v1() -> None:
    assert FEATURE_SCHEMA_VERSION == "fs_v1"


def test_no_feature_is_a_forbidden_column() -> None:
    assert not [name for name in FEATURE_NAMES if is_forbidden(name)]


def test_forbidden_columns_include_leakage_labels_and_metadata() -> None:
    for column in (
        "DepDelay",
        "ArrDelayMinutes",
        "DivAirportLandings",
        "y_del15",
        "act_out_utc",
        "cause_weather_min",
        "max_source_time",
        "flight_id",
    ):
        assert is_forbidden(column), column


def test_stubs_are_real_features() -> None:
    assert set(FEATURE_NAMES) >= STUB_FEATURES
    assert "prop_delay_est_min" not in STUB_FEATURES
    assert "o_vis_min_3h" in STUB_FEATURES
    assert "o_metar_age_min" not in STUB_FEATURES


def test_hash_is_stable_and_covers_category_lists() -> None:
    assert schema_hash() == schema_hash()
    assert schema_hash({"origin": ["SFO"]}) != schema_hash({"origin": ["ORD"]})
    assert schema_hash({"origin": ["SFO"], "dest": ["ORD"]}) == schema_hash(
        {"dest": ["ORD"], "origin": ["SFO"]}
    )
