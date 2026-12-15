"""Rainfall-intensity test, step 1: CHIRPS v2.0 daily rainfall averaged to the 0.5-degree African grid cells. Download the yearly files chirps-v2.0.YYYY.days_p25.nc (2002-2026) from https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_daily/netcdf/p25/ into raw/chirps_daily_p25/ first.

Writes: processed/i2_chirps_daily/
Run after: none
"""
# ===== CHIRPS daily rain on our 0.5-degree African grid cells (checks your files, resumable) =====
import os, glob, time, numpy as np, pandas as pd, xarray as xr
if "lat_c" not in globals():
    from common import *  # shared state: grid, masks, GRACE JPL target, climate features
ROOT = str(DATA_ROOT)
DIN  = os.path.join(ROOT, "raw", "chirps_daily_p25")
DOUT = os.path.join(str(PROC), "i2_chirps_daily"); os.makedirs(DOUT, exist_ok=True)

# 1) usable African grid cells, same rule as in the paper
_la, _lo = np.asarray(lat_c, float), ((np.asarray(lon_c, float) + 180) % 360) - 180
usable = np.asarray(de3_c).astype(bool) | np.asarray(tr3_c).astype(bool)
afr = (_lo >= -30) & (_lo < 60) & (_la < 35) & ~((_lo >= 35) & (_lo < 63) & (_la >= 12) & (_la < 35))
idx = np.where(usable & afr)[0]; np.save(os.path.join(DOUT, "cells.npy"), idx)
cla, clo = _la[idx], _lo[idx]
print(f"Usable African grid cells: {len(idx)}")

# 2) the files you downloaded
files = {}
for f in sorted(glob.glob(os.path.join(DIN, "*.nc"))):
    y = [int(s) for s in os.path.basename(f).split(".") if s.isdigit() and len(s) == 4]
    if y: files[y[0]] = f
print("Yearly files found:", sorted(files) if files else "none, check the folder")
gap = [y for y in range(min(files), max(files) + 1) if y not in files]
print("Missing years:", gap if gap else "none", "\n")

# 3) map each 0.5-degree grid cell to the 2 x 2 CHIRPS 0.25-degree cells inside it
with xr.open_dataset(files[min(files)]) as ds:
    LAT = [c for c in ds.coords if c.lower().startswith("lat")][0]
    LON = [c for c in ds.coords if c.lower().startswith("lon")][0]
    VAR = [v for v in ds.data_vars if ds[v].ndim == 3][0]
    la25, lo25 = ds[LAT].values.astype(float), ds[LON].values.astype(float)
lo25 = ((lo25 + 180) % 360) - 180
sel_la = np.where((la25 > -51) & (la25 < 36))[0]; sel_lo = np.where((lo25 > -31) & (lo25 < 61))[0]
sla, slo = la25[sel_la], lo25[sel_lo]
def nearest(grid, x):
    j = np.abs(grid[None, :] - x[:, None]).argmin(1); return j, np.abs(grid[j] - x)
JA, JO = [], []; miss = np.zeros(len(idx))
for dla in (-0.125, 0.125):
    j, d = nearest(sla, cla + dla); JA.append(j); miss = np.maximum(miss, d)
for dlo in (-0.125, 0.125):
    j, d = nearest(slo, clo + dlo); JO.append(j); miss = np.maximum(miss, d)
inside = miss < 0.02                                   # grid cells that CHIRPS covers (it stops at 50 degrees S)
print(f"Grid cells covered by CHIRPS: {inside.sum()} of {len(idx)}")
if (~inside).any():
    print("Not covered (left empty):", ", ".join(f"{a:.2f} N {b:.2f} E" for a, b in zip(cla[~inside], clo[~inside])))
if (~inside & (np.abs(cla) < 49.5)).any():
    raise SystemExit("Some grid cells inside the CHIRPS area do not match its grid. Check the CHIRPS files.")

# 4) one file per year: daily rain (mm/day) for every usable African grid cell
print("\nYear   first day    last day    days   Africa mean rain (mm/yr)")
for y in sorted(files):
    out = os.path.join(DOUT, f"rain_{y}.npy"); outd = os.path.join(DOUT, f"dates_{y}.npy")
    if not (os.path.exists(out) and os.path.exists(outd)) or y == max(files):   # the latest year is always refreshed
        with xr.open_dataset(files[y]) as ds:
            da = ds[VAR].isel({LAT: sel_la, LON: sel_lo})
            P = np.asarray(da.transpose("time", LAT, LON).values, dtype=np.float32)
            dates = pd.to_datetime(ds["time"].values).values.astype("datetime64[D]")
        P[(P < 0) | (P > 2000)] = np.nan
        R = np.nanmean(np.stack([P[:, JA[a], JO[b]] for a in (0, 1) for b in (0, 1)]), axis=0).astype(np.float32)
        R[:, ~inside] = np.nan
        del P
        np.save(out, R); np.save(outd, dates)
    R = np.load(out, mmap_mode="r"); dates = np.load(outd)
    aw = area_c[idx]; ok = np.isfinite(np.asarray(R[0]))
    ann = np.nansum(np.nanmean(R, 0) * aw * ok) / np.sum(aw * ok) * 365.25
    print(f"{y}   {str(dates[0])}   {str(dates[-1])}   {len(dates):4d}   {ann:8.0f}", flush=True)

# 5) quality check: monthly sums of the daily data against the monthly CHIRPS already used in the paper
cm = np.load(os.path.join(str(PROC), "q7_chirps_cells_months.npy")).astype(str)
CM = np.load(os.path.join(str(PROC), "q7_chirps_cells.npy"), mmap_mode="r")
aw = area_c[idx].astype("float64"); a_, b_ = [], []
for y in sorted(files):
    if y > 2013: continue
    R = np.load(os.path.join(DOUT, f"rain_{y}.npy")); d = np.load(os.path.join(DOUT, f"dates_{y}.npy"))
    mon = pd.DatetimeIndex(d).strftime("%Y-%m").values
    for m in np.unique(mon):
        k = np.where(cm == m)[0]
        if len(k) == 0: continue
        dsum = np.nansum(R[mon == m], 0); msum = np.asarray(CM[k[0], idx], dtype="float64")
        ok = np.isfinite(msum) & np.isfinite(R[mon == m]).all(0)
        a_.append(np.sum(dsum[ok] * aw[ok]) / aw[ok].sum()); b_.append(np.sum(msum[ok] * aw[ok]) / aw[ok].sum())
a_, b_ = np.array(a_), np.array(b_)
if len(a_):
    print(f"\nCheck, 2002-2013 ({len(a_)} months): Africa monthly rain from daily files vs monthly CHIRPS, "
          f"r = {np.corrcoef(a_, b_)[0, 1]:.3f}, ratio of means = {a_.mean() / b_.mean():.3f}")
print("Saved daily rain per year in", DOUT)
