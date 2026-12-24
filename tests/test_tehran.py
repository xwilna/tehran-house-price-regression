import numpy as np
import pandas as pd
import pytest

from src.data import REQUIRED_COLUMNS, generate_synthetic, load_csv
from src.train import add_features, regression_metrics


def test_generator_shape_and_columns():
    df = generate_synthetic(n=500, seed=1)
    assert len(df) == 500
    for col in REQUIRED_COLUMNS + ["tier"]:
        assert col in df.columns


def test_generator_is_deterministic():
    a = generate_synthetic(n=100, seed=7)
    b = generate_synthetic(n=100, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_generator_ranges_are_plausible():
    df = generate_synthetic(n=2000, seed=3)
    assert df["area_m2"].between(35, 450).all()
    assert df["rooms"].between(1, 6).all()
    assert (df["price_million_toman"] > 0).all()
    # North tier must be pricier per m2 than south tier on average.
    ppm2 = df.groupby("tier")["price_per_m2_million_toman"].mean()
    assert ppm2["north"] > ppm2["south"] * 2


def test_load_csv_validates_schema(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"district": ["Vanak"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_csv(bad)


def test_load_csv_derives_tier(tmp_path):
    good = tmp_path / "good.csv"
    generate_synthetic(n=20, seed=0)[REQUIRED_COLUMNS].to_csv(good, index=False)
    df = load_csv(good)
    assert "tier" in df.columns and df["tier"].notna().all()


def test_regression_metrics_perfect_prediction():
    y = np.array([1000.0, 2000.0, 3000.0])
    m = regression_metrics(y, y)
    assert m["mape_pct"] == 0.0 and m["r2"] == 1.0


def test_add_features_area_per_room():
    df = add_features(pd.DataFrame({"area_m2": [90.0], "rooms": [3]}))
    assert df["area_per_room"].iloc[0] == 30.0
