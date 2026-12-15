"""Daily-precipitation structure features (pure numpy, so they are easy to test).

The Gini coefficient follows the discrete formulation in Lesk & Mankin (2026, Nature 653:425-432):

    G = (1/n) * (n + 1 - 2 * sum_k(cumsum(P_sorted)_k) / sum(P))

with P sorted ascending over the n days of the window. G = 0 when every day has the same
precipitation and G = (n - 1)/n when all precipitation falls on a single day.

All functions take arrays shaped (time, ...) and reduce along axis 0, so they work on a single
grid cell (1-D) or a whole block of cells (time, lat, lon) at once.
"""
from __future__ import annotations

import numpy as np

DRY_DAY_MM = 0.1   # dry day threshold used by Lesk & Mankin (2026)
WET_DAY_MM = 1.0   # ETCCDI wet-day threshold


def gini(daily: np.ndarray, min_valid_fraction: float = 0.9) -> np.ndarray:
    """Gini coefficient of daily precipitation along axis 0.

    Days with NaN are dropped per cell; if fewer than ``min_valid_fraction`` of days are valid,
    or total precipitation is zero, the result is NaN.
    """
    x = np.asarray(daily, dtype="float64")
    n_total = x.shape[0]
    valid = np.isfinite(x)
    n = valid.sum(axis=0)
    # Missing days become +inf so they sort to the end; only the first n sorted entries of each
    # cell (its valid days, ascending) enter the formula.
    xs = np.sort(np.where(valid, np.clip(x, 0.0, None), np.inf), axis=0)
    idx = np.arange(n_total).reshape((n_total,) + (1,) * (x.ndim - 1))
    in_window = idx < n
    xs = np.where(in_window, xs, 0.0)
    total = xs.sum(axis=0)
    cs = np.cumsum(xs, axis=0)
    sum_cs = np.where(in_window, cs, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (n + 1 - 2.0 * sum_cs / total) / n
    bad = (n < min_valid_fraction * n_total) | ~(total > 0)
    return np.where(bad, np.nan, g)


def wet_days(daily: np.ndarray, threshold_mm: float = WET_DAY_MM) -> np.ndarray:
    """Number of days with precipitation >= threshold (NaN-safe; NaN if all days missing)."""
    x = np.asarray(daily, dtype="float64")
    count = np.where(np.isfinite(x), x >= threshold_mm, False).sum(axis=0).astype("float64")
    return np.where(np.isfinite(x).any(axis=0), count, np.nan)


def dry_days(daily: np.ndarray, threshold_mm: float = DRY_DAY_MM) -> np.ndarray:
    """Number of days with precipitation < threshold (NaN-safe)."""
    x = np.asarray(daily, dtype="float64")
    count = np.where(np.isfinite(x), x < threshold_mm, False).sum(axis=0).astype("float64")
    return np.where(np.isfinite(x).any(axis=0), count, np.nan)


def wet_day_percentile(daily_climatology: np.ndarray, q: float = 99.0,
                       threshold_mm: float = WET_DAY_MM) -> np.ndarray:
    """Per-cell percentile of wet-day precipitation over a climatology period (axis 0)."""
    x = np.asarray(daily_climatology, dtype="float64")
    wet = np.where(x >= threshold_mm, x, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanpercentile(wet, q, axis=0)


def extreme_days(daily: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Number of days exceeding a per-cell threshold (e.g. the wet-day 99th percentile)."""
    x = np.asarray(daily, dtype="float64")
    thr = np.asarray(threshold, dtype="float64")
    count = np.where(np.isfinite(x) & np.isfinite(thr), x > thr, False).sum(axis=0).astype("float64")
    return np.where(np.isfinite(x).any(axis=0) & np.isfinite(thr), count, np.nan)


def rx1day(daily: np.ndarray) -> np.ndarray:
    """Maximum daily precipitation in the window."""
    x = np.asarray(daily, dtype="float64")
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmax(x, axis=0)


def band_features(daily: np.ndarray, days, months, clim_years: tuple[int, int]) -> dict:
    """All monthly features for one block of cells with its full daily record.

    Parameters
    ----------
    daily : (n_days, ...) daily precipitation (mm/day) for a block of cells.
    days : pandas.DatetimeIndex of length n_days.
    months : pandas.PeriodIndex (freq 'M') — the output months.
    clim_years : (first, last) years for the wet-day 99th-percentile climatology.

    Returns a dict of arrays shaped (len(months), ...) with keys
    total, gini, gini_12m, wet_days, dry_days, extreme_days, rx1day.
    Months with no daily data stay NaN. Months with zero rain have NaN Gini (undefined).
    """
    import pandas as pd

    days = pd.DatetimeIndex(days)
    clim = (days.year >= clim_years[0]) & (days.year <= clim_years[1])
    p99 = wet_day_percentile(daily[clim])

    day_month = days.to_period("M")
    pos = {p: i for i, p in enumerate(months)}
    labels = np.array([pos.get(p, -1) for p in day_month])
    keep = labels >= 0
    out = {k: np.full((len(months),) + daily.shape[1:], np.nan)
           for k in ("total", "gini", "gini_12m", "wet_days", "dry_days", "extreme_days", "rx1day")}
    if keep.any():
        feats = monthly_features(daily[keep], labels[keep], p99)
        present = np.unique(labels[keep])
        for k, v in feats.items():
            out[k][present] = v

    for m_idx, p in enumerate(months):
        end = p.to_timestamp(how="end").normalize()
        win = (days > end - pd.Timedelta(days=365)) & (days <= end)
        if win.sum() >= 330:
            out["gini_12m"][m_idx] = gini(daily[win])
    return out


def monthly_features(daily: np.ndarray, month_index: np.ndarray, p99: np.ndarray) -> dict:
    """Compute per-month features from one block of daily data.

    Parameters
    ----------
    daily : (days, ...) daily precipitation in mm/day.
    month_index : (days,) integer label of the month each day belongs to (e.g. 0..11).
    p99 : (...) per-cell wet-day 99th percentile threshold.

    Returns a dict of arrays shaped (n_months, ...) with keys
    total, gini, wet_days, dry_days, extreme_days, rx1day.
    """
    months = np.unique(month_index)
    out = {k: [] for k in ("total", "gini", "wet_days", "dry_days", "extreme_days", "rx1day")}
    for m in months:
        d = daily[month_index == m]
        valid = np.isfinite(d)
        tot = np.where(valid, d, 0.0).sum(axis=0)
        out["total"].append(np.where(valid.mean(axis=0) >= 0.9, tot, np.nan))
        out["gini"].append(gini(d))
        out["wet_days"].append(wet_days(d))
        out["dry_days"].append(dry_days(d))
        out["extreme_days"].append(extreme_days(d, p99))
        out["rx1day"].append(rx1day(d))
    return {k: np.stack(v) for k, v in out.items()}
