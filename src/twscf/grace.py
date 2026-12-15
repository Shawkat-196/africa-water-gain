"""GRACE/GRACE-FO helpers: monthly time keys, duplicate-month handling and baseline anomalies.

GRACE solutions are time-stamped at (irregular) mid-points of each solution window; a few months
have two solutions and some months are missing (including the GRACE/GRACE-FO gap, Jul 2017 – May 2018).
We assign each solution to a calendar month, average duplicates, and leave missing months as NaN.
No gap filling is done here: experiments are evaluated only on observed months.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def month_keys(times) -> pd.PeriodIndex:
    """Calendar month (Period 'M') of each time stamp."""
    return pd.DatetimeIndex(pd.to_datetime(times)).to_period("M")


def to_monthly(data: np.ndarray, times, start: str, end: str) -> tuple[np.ndarray, pd.PeriodIndex]:
    """Put a (time, ...) array on a complete monthly axis from start to end (inclusive).

    Solutions falling in the same month are averaged; months without a solution are NaN.
    """
    keys = month_keys(times)
    full = pd.period_range(start, end, freq="M")
    out = np.full((full.size,) + data.shape[1:], np.nan, dtype="float64")
    pos = {p: i for i, p in enumerate(full)}
    sums = np.zeros_like(out)
    counts = np.zeros((full.size,) + data.shape[1:], dtype="float64")
    for k, field in zip(keys, data):
        i = pos.get(k)
        if i is None:
            continue
        valid = np.isfinite(field)
        sums[i] += np.where(valid, field, 0.0)
        counts[i] += valid
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(counts > 0, sums / counts, np.nan)
    return out, full


def anomaly(data: np.ndarray, months: pd.PeriodIndex, base_start: str = "2004-01",
            base_end: str = "2009-12") -> np.ndarray:
    """Subtract each cell's mean over the baseline months (NaN-aware)."""
    sel = (months >= pd.Period(base_start, "M")) & (months <= pd.Period(base_end, "M"))
    if not sel.any():
        raise ValueError("baseline period has no months in the series")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base = np.nanmean(data[sel], axis=0)
    return data - base
