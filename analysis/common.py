"""Shared state for the analysis scripts (the notebook loaded the same objects with rw_resume.py).

Every script in analysis/ starts with `from common import *`. This loads the 0.5-degree grid,
the usable and near-natural masks, the climate feature cube and the GRACE JPL target, all from
the files written by scripts/06_masks.py and scripts/07_feature_cube.py.
"""
import sys, gc, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import netCDF4
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")                     # scripts save figures to files; no window is opened
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf.paths import cfg, DATA_ROOT, RAW, PROC, INV, FIG          # noqa: E402
from twscf.grid import TARGET_LAT, TARGET_LON, cell_area_km2       # noqa: E402

try:
    display                                   # defined inside Jupyter
except NameError:
    def display(obj):
        print(obj)


def retry(fn, tries=8, wait=3):
    """Repeat a read when an external drive briefly locks a file."""
    for k in range(tries):
        try:
            return fn()
        except (PermissionError, OSError) as e:
            print(f"   file locked ({e.__class__.__name__}), retry {k + 1}/{tries}"); time.sleep(wait)
    raise RuntimeError("file stayed locked")


def load_npz_safe(path):
    def _f():
        with np.load(path) as z:
            return {k: z[k].copy() for k in z.files}
    return retry(_f)


# ---- grid, land classes and grid-cell index ----
mk = load_npz_safe(PROC / "e1_masks.npz")
land, geo_ok, natural, managed = mk["land"], mk["geo_ok"], mk["natural"], mk["managed"]
meta = load_npz_safe(PROC / "e1_cube_meta.npz")
idx, lat_c, lon_c = meta["idx"], meta["lat"], meta["lon"]; ncell = idx.size
nat_c, man_c = natural.ravel()[idx], managed.ravel()[idx]
area_c = cell_area_km2()[np.round((lat_c + 89.75) / 0.5).astype(int)]
lat2d = TARGET_LAT[:, None] * np.ones((1, 720)); lon2d = np.ones((360, 1)) * TARGET_LON[None, :]

# ---- climate features (kept on disk) and GRACE JPL target ----
XR = np.load(PROC / "rw_feature_cube.npy", mmap_mode="r"); TRm, _, FR = XR.shape
YR = retry(lambda: np.load(PROC / "rw_target_grace_jpl.npy")).astype("float32")
NAMES_RW = [str(n) for n in load_npz_safe(PROC / "rw_meta.npz")["names"]]
months_rw = pd.period_range("2002-04", periods=TRm, freq="M")

# ---- final masks: training (near-natural) and usable ("detect") grid cells ----
m3 = load_npz_safe(PROC / "rw_masks_v3.npz")
tr3_c, de3_c = m3["train"].ravel()[idx], m3["detect"].ravel()[idx]


# ---- usable land and the Africa definition used throughout (lon -30..60, lat < 35, without the Middle East box) ----
usable_c = de3_c.astype(bool) | tr3_c.astype(bool)
_lo180 = ((lon_c + 180) % 360) - 180
africa_c = (_lo180 >= -30) & (_lo180 < 60) & (lat_c < 35) & ~((_lo180 >= 35) & (_lo180 < 63) & (lat_c >= 12) & (lat_c < 35))
AFRICA_IDX = np.where(usable_c & africa_c)[0]          # 10,007 usable African grid cells


def trend2d(y, min_frac=0.8):
    t = (np.arange(y.shape[0]) / 12.0)[:, None]; v = np.isfinite(y); y0 = np.where(v, y, 0.0).astype("float64")
    n = v.sum(0); st, stt = (t * v).sum(0), (t * t * v).sum(0); sy, sty = y0.sum(0), (t * y0).sum(0)
    with np.errstate(all="ignore"):
        s = (n * sty - st * sy) / (n * stt - st ** 2)
    return np.where(n >= min_frac * y.shape[0], s, np.nan)


def nse_cells(y, yhat):
    v = np.isfinite(y) & np.isfinite(yhat)
    with np.errstate(all="ignore"):
        ym = np.where(v, y, 0).sum(0) / v.sum(0)
        return 1 - np.where(v, (y - yhat) ** 2, 0).sum(0) / np.where(v, (y - ym) ** 2, 0).sum(0)


make_gbm = lambda: HistGradientBoostingRegressor(loss="squared_error", max_iter=300, learning_rate=0.08,
                                                 max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0, random_state=42)


def dilate(mask, deg):
    k = int(round(deg / 0.5)); yy, xx = np.ogrid[-k:k + 1, -k:k + 1]
    return binary_dilation(mask, structure=(yy ** 2 + xx ** 2) <= k * k)


pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"loaded | grid cells {ncell} | months {TRm} | features {FR} | near-natural {tr3_c.sum()} | usable {de3_c.sum()}")
