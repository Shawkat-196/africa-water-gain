"""CPC monthly mean temperature from January 1979 on the grid cells of the study, used as LSTM input.

Reads the daily tmax/tmin files of scripts/04_download_cpc_temperature.py (1979-2026; missing years are
downloaded here). January 1979 to March 2002 is added in front of the series used by the gradient-boosting
models (q2_cpc_total_tas.npz, from 12_gbm_cpc_gpcp.py); the overlap April-December 2002 is checked.
Writes: s3_cpc_tas_1979_2026.npz
Run after: 12_gbm_cpc_gpcp.py
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
# ===== CPC monthly temperature 1979-2002 on our grid cells (download if needed, resumable) =====
import os, gc, time, requests, numpy as np, pandas as pd, netCDF4, warnings
from tqdm.auto import tqdm
from twscf.grid import reorder_to_target
warnings.filterwarnings("ignore", category=RuntimeWarning)
RAWT = RAW / "cpc_temp"; RAWT.mkdir(parents=True, exist_ok=True)
YDIR = PROC / "s3_tas_years"; YDIR.mkdir(parents=True, exist_ok=True)
URL = "https://downloads.psl.noaa.gov/Datasets/cpc_global_temp/{v}.{y}.nc"
HDR = {"User-Agent": "Mozilla/5.0 (research download; contact: your institution)"}

def readable(path, ndays_min=365):
    try:
        with netCDF4.Dataset(path) as nc:
            return len(nc.dimensions["time"]) >= ndays_min
    except Exception:
        return False

def fetch(v, y):
    f = RAWT / f"{v}.{y}.nc"
    if f.exists() and readable(f): return f
    tmp = f.with_name(f.name + ".part")
    for attempt in range(5):
        try:
            with requests.get(URL.format(v=v, y=y), headers=HDR, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20): fh.write(chunk)
            if readable(tmp):
                tmp.replace(f); return f
        except Exception as e:
            print(f"   {v} {y}: attempt {attempt + 1} failed ({e.__class__.__name__}); retrying")
        time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"could not download {v}.{y}.nc - download it by hand into {RAWT}")

def read_year(v, y, block=31):
    f = RAWT / f"{v}.{y}.nc"
    with netCDF4.Dataset(f) as nc:
        n = len(nc.dimensions["time"]); lat = nc.variables["lat"][:].astype("float64"); lon = nc.variables["lon"][:].astype("float64")
        out = np.empty((n, ncell), dtype="float32")
        for s in range(0, n, block):
            a = np.ma.filled(np.ma.asarray(nc.variables[v][s:s + block]).astype("float32"), np.nan)
            a, _, _ = reorder_to_target(a, lat, lon)
            out[s:s + a.shape[0]] = a.reshape(a.shape[0], -1)[:, idx]
    return out

for y in tqdm(range(1979, 2003), desc="CPC temperature, monthly means 1979-2002"):
    fy = YDIR / f"tas_{y}.npy"
    if fy.exists(): continue
    fetch("tmax", y); fetch("tmin", y)
    Tx, Tn = read_year("tmax", y), read_year("tmin", y)
    n = min(len(Tx), len(Tn)); Td = 0.5 * (Tx[:n] + Tn[:n]); del Tx, Tn
    days = pd.date_range(f"{y}-01-01", periods=n, freq="D"); mon = days.month.values
    M = np.full((12, ncell), np.nan, np.float32)
    for m in range(1, 13):
        sel = mon == m; vt = np.isfinite(Td[sel])
        M[m - 1] = np.where(vt.mean(0) >= 0.8, np.nanmean(Td[sel], 0), np.nan)
    np.save(fy, M); del Td; gc.collect()

# combine: 1979-01 to 2002-03 from these files, 2002-04 onward from the series used before (q2_cpc_total_tas.npz)
T_old = np.load(PROC / "q2_cpc_total_tas.npz")["T"].astype(np.float32)          # months_rw x cells
new_months = pd.period_range("1979-01", "2002-12", freq="M")
T_new = np.concatenate([np.load(YDIR / f"tas_{y}.npy") for y in range(1979, 2003)])
ov_new = T_new[new_months >= pd.Period("2002-04", "M")]; ov_old = T_old[:9]
d = np.abs(ov_new - ov_old); print(f"Overlap check, Apr-Dec 2002: largest difference {np.nanmax(d):.3f} degC, "
                                   f"median {np.nanmedian(d):.4f} degC (should be ~0)")
long_months = pd.period_range("1979-01", months_rw[-1], freq="M")
T_long = np.full((len(long_months), ncell), np.nan, np.float32)
T_long[:len(new_months) - 9] = T_new[:len(new_months) - 9]                      # to 2002-03
T_long[len(new_months) - 9:] = T_old                                            # 2002-04 onward, unchanged
np.savez(PROC / "s3_cpc_tas_1979_2026.npz", T=T_long, months=np.array(long_months.astype(str), dtype="U7"))
print(f"Saved s3_cpc_tas_1979_2026.npz: {long_months[0]} to {long_months[-1]}, "
      f"{np.isfinite(T_long).any(1).sum()} of {len(long_months)} months with data")
