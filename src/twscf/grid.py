"""Common 0.5-degree global grid and pure-numpy regridding helpers.

Target grid: cell centres lat -89.75..89.75 (ascending), lon -179.75..179.75 (ascending).
All products are brought onto this grid before any modelling.
"""
from __future__ import annotations

import numpy as np

RES = 0.5
TARGET_LAT = np.arange(-90 + RES / 2, 90, RES)          # 360 values
TARGET_LON = np.arange(-180 + RES / 2, 180, RES)        # 720 values


def to_pm180(lon: np.ndarray) -> np.ndarray:
    """Convert longitudes from 0..360 to -180..180."""
    lon = np.asarray(lon, dtype="float64")
    return ((lon + 180.0) % 360.0) - 180.0


def reorder_to_target(data: np.ndarray, lat: np.ndarray, lon: np.ndarray):
    """Sort a (..., lat, lon) array so lat and lon ascend and lon is in -180..180.

    Returns (data, lat, lon) with the same resolution as the input.
    """
    lat = np.asarray(lat, dtype="float64")
    lon = to_pm180(lon)
    lat_order = np.argsort(lat)
    lon_order = np.argsort(lon)
    data = np.take(np.take(data, lat_order, axis=-2), lon_order, axis=-1)
    return data, lat[lat_order], lon[lon_order]


def coarsen_area_weighted(data: np.ndarray, lat: np.ndarray, factor: int) -> np.ndarray:
    """Block-average a (..., lat, lon) field by an integer factor, weighting by cos(latitude).

    NaN cells are ignored; a coarse cell is NaN only when all its fine cells are NaN.
    """
    if factor == 1:
        return data
    *lead, ny, nx = data.shape
    if ny % factor or nx % factor:
        raise ValueError(f"grid {ny}x{nx} is not divisible by factor {factor}")
    w = np.cos(np.deg2rad(np.asarray(lat, dtype="float64")))[:, None] * np.ones(nx)[None, :]
    valid = np.isfinite(data)
    num = np.where(valid, data, 0.0) * w
    den = np.where(valid, 1.0, 0.0) * w
    shape = (*lead, ny // factor, factor, nx // factor, factor)
    num = num.reshape(shape).sum(axis=(-3, -1))
    den = den.reshape(shape).sum(axis=(-3, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(den > 0, out, np.nan)


def regrid_to_target(data: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Bring a regular global field at 0.5° or a finer integer fraction (0.25°, 0.1°) to the target grid."""
    data, lat, lon = reorder_to_target(data, lat, lon)
    res = float(np.round(np.median(np.diff(lat)), 6))
    factor = int(round(RES / res))
    if not np.isclose(factor * res, RES):
        raise ValueError(f"resolution {res} is not an integer fraction of {RES}")
    out = coarsen_area_weighted(data, lat, factor)
    if out.shape[-2:] != (TARGET_LAT.size, TARGET_LON.size):
        raise ValueError(f"unexpected output shape {out.shape[-2:]}; input grid must be global")
    return out


def cell_area_km2(lat: np.ndarray = TARGET_LAT, res: float = RES) -> np.ndarray:
    """Area of each grid cell (lat only; constant along lon) in km²."""
    r = 6371.0
    lat = np.asarray(lat, dtype="float64")
    s = np.sin(np.deg2rad(lat + res / 2)) - np.sin(np.deg2rad(lat - res / 2))
    return r * r * np.deg2rad(res) * s
