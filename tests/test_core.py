"""Tests for the pure-numpy core. Run with `pytest` or `python tests/test_core.py`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf.precip_features import (gini, wet_days, dry_days, extreme_days, rx1day,  # noqa: E402
                                   wet_day_percentile, monthly_features)
from twscf.grid import (TARGET_LAT, TARGET_LON, to_pm180, reorder_to_target,  # noqa: E402
                        coarsen_area_weighted, regrid_to_target, cell_area_km2)
from twscf.grace import to_monthly, anomaly  # noqa: E402


# ---------- precipitation features ----------
def test_gini_limits():
    n = 365
    assert abs(gini(np.full(n, 3.0))) < 1e-12                      # perfectly even → 0
    one = np.zeros(n); one[100] = 50.0
    assert abs(gini(one) - (n - 1) / n) < 1e-12                     # single day → (n-1)/n
    assert np.isnan(gini(np.zeros(n)))                              # no rain → undefined


def test_gini_matches_reference_formula():
    rng = np.random.default_rng(0)
    x = rng.gamma(0.4, 8.0, size=365)
    # textbook mean-absolute-difference definition (algebraically identical to the Lorenz form)
    ref = np.abs(x[:, None] - x[None, :]).sum() / (2 * x.size ** 2 * x.mean())
    xs = np.sort(x); n = x.size
    lorenz = (n + 1 - 2 * np.cumsum(xs).sum() / xs.sum()) / n
    assert abs(gini(x) - lorenz) < 1e-12
    assert abs(gini(x) - ref) < 1e-12                               # the two definitions agree


def test_gini_vectorised_and_nan_handling():
    rng = np.random.default_rng(1)
    x = rng.gamma(0.5, 5.0, size=(365, 3, 4))
    g = gini(x)
    assert g.shape == (3, 4)
    assert abs(g[1, 2] - gini(x[:, 1, 2])) < 1e-12
    y = x.copy(); y[:10, 0, 0] = np.nan                             # 10 missing days still valid
    assert abs(gini(y)[0, 0] - gini(x[10:, 0, 0])) < 1e-12
    y[:100, 0, 1] = np.nan                                          # >10% missing → NaN
    assert np.isnan(gini(y)[0, 1])


def test_more_concentrated_gives_higher_gini():
    even = np.ones(30) * 2.0
    lumpy = np.zeros(30); lumpy[[3, 17]] = 30.0
    assert gini(lumpy) > gini(even)


def test_day_counts_and_extremes():
    d = np.array([0.0, 0.05, 0.5, 1.0, 5.0, 40.0, np.nan])
    assert wet_days(d) == 3
    assert dry_days(d) == 2
    assert extreme_days(d, np.array(30.0)) == 1
    assert rx1day(d) == 40.0
    clim = np.concatenate([np.ones(98) * 2.0, [50.0, 60.0]])
    assert 2.0 < wet_day_percentile(clim, 99.0) <= 60.0


def test_monthly_features_shapes():
    rng = np.random.default_rng(2)
    daily = rng.gamma(0.5, 4.0, size=(59, 2, 3))
    labels = np.array([0] * 31 + [1] * 28)
    f = monthly_features(daily, labels, np.full((2, 3), 20.0))
    assert f["total"].shape == (2, 2, 3)
    assert np.allclose(f["total"][0], daily[:31].sum(axis=0))
    assert np.allclose(f["gini"][1], gini(daily[31:]))


def test_band_features_alignment():
    from twscf.precip_features import band_features
    days = pd.date_range("2001-01-01", "2003-12-31", freq="D")
    months = pd.period_range("2002-04", "2004-02", freq="M")       # extends past the data
    rng = np.random.default_rng(4)
    daily = rng.gamma(0.5, 4.0, size=(days.size, 2, 3))
    f = band_features(daily, days, months, (2001, 2003))
    assert f["total"].shape == (months.size, 2, 3)
    i = months.get_loc(pd.Period("2002-07", "M"))
    sel = (days.year == 2002) & (days.month == 7)
    assert np.allclose(f["total"][i], daily[sel].sum(axis=0))
    assert np.allclose(f["gini"][i], gini(daily[sel]))
    win = (days > pd.Timestamp("2002-07-31") - pd.Timedelta(days=365)) & (days <= pd.Timestamp("2002-07-31"))
    assert np.allclose(f["gini_12m"][i], gini(daily[win]))
    assert np.isnan(f["total"][-1]).all()                           # Feb 2004 has no data


# ---------- grid ----------
def test_target_grid():
    assert TARGET_LAT.size == 360 and TARGET_LON.size == 720
    assert TARGET_LAT[0] == -89.75 and TARGET_LON[-1] == 179.75
    assert abs(cell_area_km2().sum() * 720 - 4 * np.pi * 6371.0 ** 2) / (4 * np.pi * 6371.0 ** 2) < 1e-9


def test_reorder_from_0_360_and_descending_lat():
    lat = np.arange(89.75, -90, -0.5)                               # CPC style: north → south
    lon = np.arange(0.25, 360, 0.5)
    field = np.add.outer(lat, np.zeros_like(lon)) + to_pm180(lon)[None, :] / 1000.0
    out, la, lo = reorder_to_target(field, lat, lon)
    assert np.allclose(la, TARGET_LAT) and np.allclose(lo, TARGET_LON)
    assert np.isclose(out[0, 0], -89.75 + (-179.75) / 1000.0)


def test_coarsen_preserves_constant_and_ignores_nan():
    lat = np.arange(-89.875, 90, 0.25)
    data = np.full((2, lat.size, 1440), 7.0)
    data[:, 0, 0] = np.nan
    out = coarsen_area_weighted(data, lat, 2)
    assert out.shape == (2, 360, 720) and np.allclose(out, 7.0)


def test_regrid_quarter_degree_mass_conserving():
    lat = np.arange(-89.875, 90, 0.25)
    lon = np.arange(0.125, 360, 0.25)
    rng = np.random.default_rng(3)
    data = rng.normal(size=(1, lat.size, lon.size))
    out = regrid_to_target(data, lat, lon)
    w_fine = np.cos(np.deg2rad(lat))[:, None]
    w_coarse = np.cos(np.deg2rad(TARGET_LAT))[:, None]
    mean_fine = (data[0] * w_fine).sum() / (w_fine.sum() * lon.size)
    mean_coarse = (out[0] * w_coarse).sum() / (w_coarse.sum() * TARGET_LON.size)
    assert abs(mean_fine - mean_coarse) < 1e-6


# ---------- GRACE ----------
def test_to_monthly_duplicates_and_gaps():
    times = pd.to_datetime(["2004-01-16", "2004-02-15", "2004-02-28", "2004-04-16"])
    data = np.array([1.0, 2.0, 4.0, 8.0])[:, None, None] * np.ones((4, 2, 2))
    out, months = to_monthly(data, times, "2004-01", "2004-05")
    assert months.size == 5
    assert np.allclose(out[1], 3.0)                                 # duplicate month averaged
    assert np.isnan(out[2]).all() and np.isnan(out[4]).all()        # gaps stay NaN


def test_anomaly_baseline():
    months = pd.period_range("2003-01", "2010-12", freq="M")
    data = np.arange(months.size, dtype=float)[:, None] * np.ones((months.size, 3))
    a = anomaly(data, months, "2004-01", "2009-12")
    sel = (months >= pd.Period("2004-01", "M")) & (months <= pd.Period("2009-12", "M"))
    assert np.allclose(a[sel].mean(axis=0), 0.0)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
