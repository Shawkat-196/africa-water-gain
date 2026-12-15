"""GRACE CSR RL06.3 mascons on the 0.5-degree grid (Methods, Data).

Writes: rw_target_grace_csr.npy
Run after: scripts 01-07
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features

# ===== CSR RL06.3 mascons -> monthly 0.5° anomalies on our land cells =====
from tqdm.auto import tqdm
from twscf.grid import regrid_to_target
from twscf.grace import to_monthly, anomaly

csr_path = cfg["paths"]["raw"] / "grace" / "CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc"
assert csr_path.exists(), f"file not found: {csr_path}"

# --- 1. read metadata (variable, dates, grid, units) ---
def _meta():
    with netCDF4.Dataset(csr_path) as nc:
        vname = "lwe_thickness" if "lwe_thickness" in nc.variables else next(n for n, v in nc.variables.items() if len(v.dimensions) == 3)
        t = nc.variables["time"]
        tattrs = {a: t.getncattr(a) for a in t.ncattrs()}
        ref = next((str(v) for v in tattrs.values() if "since" in str(v).lower()), "days since 2002-01-01")
        ref = ref[ref.lower().find("days since"):] if "days since" in ref.lower() else "days since 2002-01-01"
        tv = np.asarray(t[:], dtype="float64")
        base = pd.Timestamp(ref.lower().split("since")[1].strip()[:10])
        times = base + pd.to_timedelta(tv, unit="D")
        v = nc.variables[vname]
        units = v.getncattr("units") if "units" in v.ncattrs() else (v.getncattr("Units") if "Units" in v.ncattrs() else "cm")
        return (vname, pd.DatetimeIndex(times.normalize()), nc.variables["lat"][:].astype("float64"),
                nc.variables["lon"][:].astype("float64"), units, v.shape, tattrs, ref)

vname, ctimes, clat_, clon_, cunits, cshape, tattrs, tref = retry(_meta)
print(f"time attributes in file: {tattrs}")
print(f"time reference used: '{tref}'")
print(f"file: {csr_path.name} | variable {vname} {cshape} | units {cunits} | {ctimes[0].date()} to {ctimes[-1].date()}")
print(f"grid: lat {clat_.min():.3f}..{clat_.max():.3f} ({clat_.size}) | lon {clon_.min():.3f}..{clon_.max():.3f} ({clon_.size})")
to_mm = 10.0 if "cm" in str(cunits).lower() else 1.0

# --- 2. read one solution at a time, regrid 0.25° -> 0.5°, keep our land cells ---
cube = np.full((ctimes.size, ncell), np.nan, "float32")
def _slice(k):
    with netCDF4.Dataset(csr_path) as nc:
        return np.ma.filled(np.ma.asarray(nc.variables[vname][k]).astype("float32"), np.nan)
for k in tqdm(range(ctimes.size), desc="CSR solutions"):
    a = retry(lambda: _slice(k)) * to_mm
    cube[k] = regrid_to_target(a[None].astype("float64"), clat_, clon_)[0].ravel()[idx]

# --- 3. calendar months 2002-04..2026-07, anomalies relative to 2004-2009 (same as JPL) ---
mon_csr, mon_idx = to_monthly(cube, ctimes, "2002-04", "2026-07")
csr = anomaly(mon_csr, mon_idx, "2004-01", "2009-12").astype("float32")
del cube; gc.collect()
assert csr.shape == YR.shape, (csr.shape, YR.shape)
np.save(PROC / "rw_target_grace_csr.npy", csr)
print(f"\nsaved rw_target_grace_csr.npy | months with data: {int(np.isfinite(csr).any(1).sum())} of {TRm} "
      f"(JPL: {int(np.isfinite(YR).any(1).sum())})")

# --- 4. JPL vs CSR comparison ---
both = np.isfinite(YR) & np.isfinite(csr)
with np.errstate(all="ignore"):
    x0 = np.where(both, YR - np.nanmean(np.where(both, YR, np.nan), 0), 0)
    y0_ = np.where(both, csr - np.nanmean(np.where(both, csr, np.nan), 0), 0)
    rc = (x0 * y0_).sum(0) / np.sqrt((x0 ** 2).sum(0) * (y0_ ** 2).sum(0))
del x0, y0_; gc.collect()
tj, tc_ = trend2d(YR), trend2d(csr)
okt = np.isfinite(tj) & np.isfinite(tc_) & de3_c
nw = de3_c & (lat_c >= 26) & (lat_c <= 32) & (lon_c >= 72) & (lon_c <= 78)
print(f"monthly correlation JPL vs CSR (median over land): {np.nanmedian(rc):.2f}")
print(f"trend correlation over detection cells: {np.corrcoef(tj[okt], tc_[okt])[0, 1]:.2f} | "
      f"median |difference| {np.median(np.abs(tj[okt] - tc_[okt])):.2f} mm/yr")
print(f"NW India mean trend: JPL {np.nanmean(tj[nw]):.1f} | CSR {np.nanmean(tc_[nw]):.1f} mm/yr")
