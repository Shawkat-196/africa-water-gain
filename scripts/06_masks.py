"""Step 6 - Land domain, land classes and exclusion zones on the 0.5-degree grid.

Methods, "Exclusion zones and land classes". Writes to the processed folder:
  e1_masks.npz       land, study domain (geo_ok), near-natural and managed classes, irrigated and cropland fractions
  e1_cube_meta.npz   index, latitude and longitude of every grid cell in the study domain
  rw_masks.npz       training and usable masks after the irrigation and glacier buffers
  rw_masks_v3.npz    final masks after the lake, high-loss glacier and GIA exclusion zones

Inputs (raw folder):
  isimip_landuse/landuse-totals_histsoc_annual_1901_2021.nc   ISIMIP3a land use (LUH2 v2h based)
  glaciers/rgi70_gridded_0p1.nc                                RGI 7.0 gridded glacier area
  lakes/<ISIMIP3a pctlake file>                                downloaded by this script from the ISIMIP API

Usage
-----
    python scripts/06_masks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import netCDF4
import requests
from scipy.ndimage import binary_dilation, label

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf.paths import cfg, RAW, PROC                                       # noqa: E402
from twscf.grid import TARGET_LAT, TARGET_LON, reorder_to_target, cell_area_km2  # noqa: E402

lat2d = TARGET_LAT[:, None] * np.ones((1, 720))
lon2d = np.ones((360, 1)) * TARGET_LON[None, :]


def dilate(mask, deg):
    k = int(round(deg / 0.5)); yy, xx = np.ogrid[-k:k + 1, -k:k + 1]
    return binary_dilation(mask, structure=(yy ** 2 + xx ** 2) <= k * k)


# ---------- 1) land, irrigated and cropland fractions (ISIMIP3a land use) ----------
lu_path = RAW / "isimip_landuse" / "landuse-totals_histsoc_annual_1901_2021.nc"
tidx = np.arange(2002 - 1901, 2019 - 1901 + 1)                 # 2002-2019
with netCDF4.Dataset(lu_path) as nc:
    la, lo = nc.variables["lat"][:].astype("float64"), nc.variables["lon"][:].astype("float64")
    a2010 = np.ma.filled(np.ma.asarray(nc.variables["cropland_total"][2010 - 1901]).astype("float64"), np.nan)

    def lu(var):
        a = np.ma.filled(np.ma.asarray(nc.variables[var][tidx]).astype("float32"), np.nan)
        return reorder_to_target(a, la, lo)[0]
    irr_max = np.nanmax(lu("cropland_irrigated"), axis=0)     # largest annual value in 2002-2019
    crop_max = np.nanmax(lu("cropland_total"), axis=0)
land = np.isfinite(reorder_to_target(a2010, la, lo)[0])        # cells with data in the land-use file

# ---------- 2) study domain and land classes ----------
greenland = (lat2d > 59) & (lon2d > -75) & (lon2d < -10)
geo_ok = land & (lat2d > -56) & (lat2d < 72) & ~greenland      # 56 S to 72 N, without Greenland
natural = geo_ok & (irr_max < 0.01) & (crop_max < 0.10)        # irrigated < 1 % and cropland < 10 % of the cell
managed = geo_ok & ~natural
np.savez_compressed(PROC / "e1_masks.npz", land=land, geo_ok=geo_ok, natural=natural,
                    managed=managed, irr_max=irr_max, crop_max=crop_max)

# grid-cell index of the study domain (the order used by every array in the analysis)
NAMES = ["total", "gini", "gini_12m", "wet_days", "dry_days", "extreme_days", "rx1day", "snowfall", "tas", "rsds",
         "Pa_3", "Pa_6", "Pa_12", "Pa_24", "Pa_36", "Ta_3", "Ta_12", "snow_6", "P_clim", "T_clim", "lat", "msin", "mcos"]
idx = np.where(geo_ok.ravel())[0]
lat_c = lat2d.ravel()[idx].astype("float32"); lon_c = lon2d.ravel()[idx].astype("float32")
np.savez(PROC / "e1_cube_meta.npz", idx=idx, names=np.array(NAMES), lat=lat_c, lon=lon_c)
print(f"land cells {land.sum()} | study domain {geo_ok.sum()} | near-natural before buffers {natural.sum()} | managed {managed.sum()}")

# ---------- 3) irrigation hotspots and glaciers, 1.5-degree buffers ----------
hot = geo_ok & (irr_max >= 0.05)                               # irrigated >= 5 % of the cell
with netCDF4.Dataset(RAW / "glaciers" / "rgi70_gridded_0p1.nc") as nc:
    g_km2 = np.ma.filled(np.ma.asarray(nc.variables["Glacier_area_km2"][:]).astype("float64"), 0.0)
    gl_lat = nc.variables["lat"][:].astype("float64"); gl_lon = nc.variables["lon"][:].astype("float64")
g_km2 = np.where(np.isfinite(g_km2) & (g_km2 > 0), g_km2, 0.0)
lon_pm = ((gl_lon + 180.0) % 360.0) - 180.0                    # each fine cell goes to the 0.5-degree cell holding its centre
iy = np.clip(np.floor((gl_lat + 90.0) / 0.5).astype(int), 0, 359)
ix = np.clip(np.floor((lon_pm + 180.0) / 0.5).astype(int), 0, 719)
flat = (iy[:, None] * 720 + ix[None, :]).ravel()
gl_area = np.bincount(flat, weights=g_km2.ravel(), minlength=360 * 720).reshape(360, 720)
gl = np.clip(gl_area / (cell_area_km2()[:, None] * np.ones((1, 720))), 0, 1)

BUF = 1.5
glacier = gl >= 0.01                                           # at least 1 % glacier cover
gl_buf, hot_buf = dilate(glacier, BUF), dilate(hot, BUF)
train_rw = natural & ~hot_buf & ~gl_buf                        # near-natural: > 1.5 degrees from both
detect_rw = geo_ok & ~gl_buf                                   # usable land: > 1.5 degrees from glaciers
np.savez_compressed(PROC / "rw_masks.npz", train=train_rw, detect=detect_rw, glacier_frac=gl.astype("float32"),
                    glacier_buffer=gl_buf, hotspot_buffer=hot_buf, buffer_deg=BUF)
print(f"after buffers: near-natural {train_rw.sum()} | usable {detect_rw.sum()}")

# ---------- 4) large natural lakes (ISIMIP3a lake-area fraction) ----------
lake_dir = RAW / "lakes"; lake_dir.mkdir(exist_ok=True)
res = []
for params in ({"simulation_round": "ISIMIP3a", "variable": "pctlake"}, {"query": "pctlake ISIMIP3a"}):
    try:
        res = requests.get(cfg["isimip"]["api"], params={**params, "page_size": 50}, timeout=60).json().get("results", [])
    except Exception as e:
        print("ISIMIP API error:", e)
    if res: break
local = sorted(lake_dir.glob("*.nc"))
if res:
    pick = sorted(res, key=lambda f: ("static" not in f["name"], "ISIMIP3a" not in f.get("path", ""), f.get("size", 0)))[0]
    lake_file = lake_dir / pick["name"]
    if not lake_file.exists():
        with requests.get(pick["file_url"], stream=True, timeout=120) as rr, open(lake_file, "wb") as fh:
            for chunk in rr.iter_content(1 << 20): fh.write(chunk)
elif local:
    lake_file = local[0]
else:
    raise SystemExit("No lake-fraction file: download the ISIMIP3a 'pctlake' file into raw/lakes/")
print("lake fraction file:", lake_file.name)
with netCDF4.Dataset(lake_file) as nc:
    vname = next(n for n, v in nc.variables.items() if len(v.dimensions) >= 2)
    lf = np.ma.filled(np.ma.asarray(nc.variables[vname][:]).astype("float64"), 0.0)
    flip = nc.variables["lat"][0] > nc.variables["lat"][-1]
lf = lf.mean(axis=0) if lf.ndim == 3 else lf
lf = lf[::-1] if flip else lf
lf = np.nan_to_num(lf); lf = lf / 100.0 if lf.max() > 1.5 else lf
assert lf.shape == (360, 720)

area_g = cell_area_km2()[:, None] * np.ones((1, 720))
lab_o, _ = label(~land)                                        # non-land regions; the largest one is the ocean
ocean_id = np.bincount(lab_o.ravel())[1:].argmax() + 1
inland_sea = (~land) & (lab_o > 0) & (lab_o != ocean_id)
caspian_box = (lat2d >= 35) & (lat2d <= 48) & (lon2d >= 45) & (lon2d <= 62)
inland_ok = inland_sea & caspian_box                           # only the Caspian/Aral basin, no marine seas
wet = (lf >= 0.3) | inland_ok
lab, nlab = label(wet, structure=np.ones((3, 3)))
w_area = area_g * np.where(inland_ok, 1.0, lf)
comp_area = np.bincount(lab.ravel(), weights=w_area.ravel(), minlength=nlab + 1)
big5_ids = np.where(comp_area >= 5000)[0]; big5_ids = big5_ids[big5_ids > 0]
big5 = np.isin(lab, big5_ids)
print(f"lakes >= 5,000 km2: {big5_ids.size}")
for i in big5_ids[np.argsort(-comp_area[big5_ids])]:
    s = lab == i; print(f"   {comp_area[i]:>9,.0f} km2 at {lat2d[s].mean():6.1f}N {lon2d[s].mean():7.1f}E")
lake_buf5 = dilate(big5, 1.5)

# ---------- 5) high-loss glacier regions (3-degree buffer) and the Laurentide GIA zone ----------
HI_LOSS = {"Alaska / W Canada": (48, 72, -170, -115), "Arctic Canada": (60, 84, -100, -60),
           "Southern Andes": (-56, -35, -76, -66), "Iceland": (63, 67, -25, -13), "Svalbard / Russian Arctic": (74, 84, 10, 110)}
gl_hi = np.zeros_like(glacier)
for (la0, la1, lo0, lo1) in HI_LOSS.values():
    gl_hi |= glacier & (lat2d >= la0) & (lat2d <= la1) & (lon2d >= lo0) & (lon2d <= lo1)
gl_buf3 = gl_buf | dilate(gl_hi, 3.0)
gia = (lat2d >= 52) & (lat2d <= 75) & (lon2d >= -105) & (lon2d <= -60)
excl = lake_buf5 | gl_buf3 | gia
train3, detect3 = train_rw & ~excl, detect_rw & ~excl
np.savez_compressed(PROC / "rw_masks_v3.npz", train=train3, detect=detect3, lake_buffer=lake_buf5,
                    glacier_buffer=gl_buf3, gia_zone=gia, hotspot_buffer=hot_buf)
tr3_c, de3_c = train3.ravel()[idx], detect3.ravel()[idx]
usable_km2 = cell_area_km2()[np.round((lat_c + 89.75) / 0.5).astype(int)][de3_c | tr3_c].sum()
print(f"FINAL near-natural (training) grid cells {tr3_c.sum()} | usable grid cells {(de3_c | tr3_c).sum()} "
      f"({usable_km2 / 1e6:.1f} million km2)")
