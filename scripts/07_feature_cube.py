"""Step 7 - Monthly climate features and the GRACE JPL target for every grid cell in the study domain.

Methods, "Data" and "Climate expectation". For April 2002 to July 2026 (292 months) this writes:
  rw_tas_snow.npy        CPC monthly mean temperature and snowfall (daily snow fraction clip((1 - Td) / 2, 0, 1))
  rw_feature_cube.npy    (months, grid cells, 22 features), kept on disk and read with memory mapping
  rw_target_grace_jpl.npy  GRACE JPL storage anomaly (mm) on the same grid cells
  rw_meta.npz            feature names and months

Needs: scripts 03 (grace_jpl_0p5.nc), 05 (precip_features_cpc_0p5.nc) and 06 (e1_cube_meta.npz),
and the CPC precipitation and temperature files from scripts 03 and 04.

Usage
-----
    python scripts/07_feature_cube.py
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import netCDF4
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf.paths import RAW, PROC                    # noqa: E402
from twscf.grid import reorder_to_target             # noqa: E402

meta = np.load(PROC / "e1_cube_meta.npz")
idx, NAMES, lat_c = meta["idx"], [str(n) for n in meta["names"]], meta["lat"]
ncell = idx.size
months_rw = pd.period_range("2002-04", "2026-07", freq="M"); TR = len(months_rw)
mon_rw = np.array([m.month for m in months_rw])
pos_rw = {p: i for i, p in enumerate(months_rw)}


def read_cpc(folder, var, year, block=31, retries=6):
    """One CPC year for our grid cells, read in month-sized pieces (days, grid cells)."""
    path = folder / f"{var}.{year}.nc"
    with netCDF4.Dataset(path) as nc:
        n = len(nc.dimensions["time"])
        lat = nc.variables["lat"][:].astype("float64"); lon = nc.variables["lon"][:].astype("float64")
    out = np.empty((n, ncell), dtype="float32")
    for s in range(0, n, block):
        e = min(n, s + block)
        for attempt in range(retries):
            try:
                with netCDF4.Dataset(path) as nc:
                    a = np.ma.filled(np.ma.asarray(nc.variables[var][s:e]).astype("float32"), np.nan)
                break
            except RuntimeError:
                if attempt == retries - 1:
                    raise
                gc.collect(); time.sleep(10 * (attempt + 1))
        a, _, _ = reorder_to_target(a, lat, lon)
        out[s:e] = a.reshape(a.shape[0], -1)[:, idx]
    return out


# ---- 1) monthly temperature and snowfall from daily CPC ----
TAS = np.full((TR, ncell), np.nan, dtype="float32"); SNOW = np.full((TR, ncell), np.nan, dtype="float32")
for year in tqdm(range(2002, 2027), desc="CPC temperature and snowfall"):
    P = read_cpc(RAW / "cpc", "precip", year)
    Tx = read_cpc(RAW / "cpc_temp", "tmax", year)
    Tn = read_cpc(RAW / "cpc_temp", "tmin", year)
    Td = 0.5 * (Tx + Tn); del Tx, Tn
    days = pd.date_range(f"{year}-01-01", periods=Td.shape[0], freq="D")
    snow_frac = np.clip((1.0 - Td) / 2.0, 0.0, 1.0)            # all snow <= -1 C, all rain >= +1 C
    for m in sorted(set(days.to_period("M"))):
        if m not in pos_rw:
            continue
        sel = days.to_period("M") == m; i = pos_rw[m]
        vt = np.isfinite(Td[sel]); vs = vt & np.isfinite(P[sel])
        with np.errstate(all="ignore"):                       # months need data on at least 80 % of days
            TAS[i] = np.where(vt.mean(axis=0) >= 0.8, np.nanmean(Td[sel], axis=0), np.nan)
            SNOW[i] = np.where(vs.mean(axis=0) >= 0.8, np.nansum(np.where(vs, P[sel] * snow_frac[sel], 0.0), axis=0), np.nan)
    del P, Td, snow_frac; gc.collect()
np.save(PROC / "rw_tas_snow.npy", np.stack([TAS, SNOW]))

# ---- 2) feature cube ----
pf_path = PROC / "precip_features_cpc_0p5.nc"


def load_pf(name):
    with netCDF4.Dataset(pf_path) as nc:
        a = np.ma.filled(np.ma.asarray(nc.variables[name][:]).astype("float32"), np.nan)
    assert a.shape[0] == TR, f"{name}: {a.shape[0]} months, expected {TR}"
    out = a.reshape(TR, -1)[:, idx].copy(); del a; gc.collect()
    return out


def month_anom_rw(x):
    with np.errstate(all="ignore"):
        clim = np.stack([np.nanmean(x[mon_rw == k], axis=0) for k in range(1, 13)])
    return x - clim[mon_rw - 1], clim


def run_window(x, w, how="sum"):
    v = np.isfinite(x); cs = np.cumsum(np.where(v, x, 0.0), 0, dtype="float64"); cn = np.cumsum(v, 0)
    s, n = cs.copy(), cn.astype("float64")
    s[w:] = cs[w:] - cs[:-w]; n[w:] = cn[w:] - cn[:-w]
    out = s if how == "sum" else s / np.maximum(n, 1)
    out[:w - 1] = np.nan; out[n < 0.8 * w] = np.nan
    return out.astype("float32")


NAMES_RW = [n for n in NAMES[:23] if n != "rsds"]
rw_cube_path = PROC / "rw_feature_cube.npy"
cube = np.lib.format.open_memmap(rw_cube_path, mode="w+", dtype="float32", shape=(TR, ncell, len(NAMES_RW)))
col = {n: j for j, n in enumerate(NAMES_RW)}
P = load_pf("total"); cube[:, :, col["total"]] = P
for n in ["gini", "gini_12m", "wet_days", "dry_days", "extreme_days", "rx1day"]:
    cube[:, :, col[n]] = load_pf(n)
cube[:, :, col["snowfall"]] = SNOW; cube[:, :, col["tas"]] = TAS
Pa, Pclim = month_anom_rw(P)
for w in (3, 6, 12, 24, 36):
    cube[:, :, col[f"Pa_{w}"]] = run_window(Pa, w)
Ta, Tclim = month_anom_rw(TAS)
cube[:, :, col["Ta_3"]] = run_window(Ta, 3, "mean"); cube[:, :, col["Ta_12"]] = run_window(Ta, 12, "mean")
cube[:, :, col["snow_6"]] = run_window(SNOW, 6)
cube[:, :, col["P_clim"]] = np.nansum(Pclim, axis=0)[None]; cube[:, :, col["T_clim"]] = np.nanmean(Tclim, axis=0)[None]
cube[:, :, col["lat"]] = lat_c[None]
cube[:, :, col["msin"]] = np.sin(2 * np.pi * mon_rw / 12)[:, None]; cube[:, :, col["mcos"]] = np.cos(2 * np.pi * mon_rw / 12)[:, None]
cube.flush(); del cube, P, Pa, Ta; gc.collect()

# ---- 3) GRACE JPL target on the same grid cells ----
with netCDF4.Dataset(PROC / "grace_jpl_0p5.nc") as nc:
    g = np.ma.filled(np.ma.asarray(nc.variables["tws"][:]).astype("float32"), np.nan)
    t0 = pd.Timestamp("2002-01-01") + pd.Timedelta(days=int(nc.variables["time"][0]))
assert g.shape[0] >= TR and t0.to_period("M") == months_rw[0], f"GRACE starts {t0}, {g.shape[0]} months"
Y_jpl = g[:TR].reshape(TR, -1)[:, idx].copy(); del g; gc.collect()
np.save(PROC / "rw_target_grace_jpl.npy", Y_jpl)
np.savez(PROC / "rw_meta.npz", names=np.array(NAMES_RW), months=np.array([str(m) for m in months_rw]))
print(f"feature cube ({TR}, {ncell}, {len(NAMES_RW)}) | GRACE JPL observed months: {int(np.isfinite(Y_jpl).any(axis=1).sum())} of {TR}")
