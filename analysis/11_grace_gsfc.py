"""GRACE/GRACE-FO GSFC RL06 v2.0 half-degree mascons on the grid cells of the study (third GRACE solution).

Input: raw/gsfc/ - the GSFC half-degree mascon file (name contains 'HALFDEGREE'),
       https://earth.gsfc.nasa.gov/geo/data/grace-mascons
Writes: rw_target_grace_gsfc.npy
Run after: 10_grace_csr.py
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
# ===== third GRACE solution - GSFC mascons ========================================
import os, glob, numpy as np, pandas as pd, xarray as xr
t = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
GSFC_FILE = (glob.glob(os.path.join(str(RAW), "gsfc", "*HALFDEGREE*.nc")) +
             glob.glob(os.path.join(str(RAW), "gsfc", "*halfdegree*.nc")) or [""])[0]
print("GSFC file:", GSFC_FILE)
ds = xr.open_dataset(GSFC_FILE, decode_times=False)
var, latn, lonn, tname = "lwe_thickness", "lat", "lon", "time"
units = str(ds[var].attrs.get("units", "cm")).lower()
scale = 10.0 if "cm" in units else (1000.0 if units.strip() in ("m", "meters", "metre", "meter") else 1.0)

tv = np.asarray(ds[tname].values, dtype="float64")
goodt = np.isfinite(tv) & (np.abs(tv) < 1e6)                       # drop the fill values at the end
tu = str(ds[tname].attrs.get("units", "days since 2002-01-01"))
t0 = pd.Timestamp(tu.split("since")[1].strip()[:10].replace("-00", "-01"))
ft = t0 + pd.to_timedelta(tv[goodt], unit="D")
print(f"time units '{tu}' | valid months {goodt.sum()} of {len(tv)} | {ft[0]:%Y-%m} to {ft[-1]:%Y-%m}")

flat, flon = np.asarray(ds[latn].values, float), np.asarray(ds[lonn].values, float) % 360
iy = np.abs(flat[:, None] - lat_c[None, :]).argmin(0)
ix = np.abs(flon[:, None] - (lon_c[None, :] % 360)).argmin(0)
G = np.asarray(ds[var].transpose(tname, latn, lonn).values, dtype=np.float32)[goodt] * scale
ds.close()
G[np.abs(G) > 1e5] = np.nan                                         # any fill values inside the field
Gc = G[:, iy, ix]; del G
fmon = pd.Index(ft.strftime("%Y-%m"))
YG = np.full((len(t), ncell), np.nan, np.float32)
for k, mo in enumerate(t.strftime("%Y-%m")):
    sel = np.where(fmon == mo)[0]
    if len(sel): YG[k] = np.nanmean(Gc[sel], 0)
np.save(os.path.join(str(PROC), "rw_target_grace_gsfc.npy"), YG)
okm = np.isfinite(YG).any(1)
print(f"GSFC months matched: {okm.sum()} of {len(t)}; last month {t[okm][-1]:%Y-%m}")
