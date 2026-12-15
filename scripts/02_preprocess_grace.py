"""Step 2 - Put each GRACE mascon product on the common 0.5° monthly grid.

For every product in config.yaml (jpl, csr):
  * read lwe_thickness (cm) → mm
  * regrid to 0.5° (JPL is native 0.5°; CSR 0.25° is area-weighted block-averaged)
  * assign solutions to calendar months, average duplicates, keep missing months as NaN
  * re-reference anomalies to the 2004–2009 baseline so products are comparable

Output: processed/ (inside your data folder) grace_<product>_0p5.nc with variable `tws` (mm), dims (time, lat, lon).

Usage
-----
    python scripts/02_preprocess_grace.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf import config as cfgmod  # noqa: E402
from twscf.grid import TARGET_LAT, TARGET_LON, regrid_to_target  # noqa: E402
from twscf.grace import to_monthly, anomaly  # noqa: E402

UNIT_TO_MM = {"cm": 10.0, "mm": 1.0, "m": 1000.0}


def coord_name(ds: xr.Dataset, options: tuple[str, ...]) -> str:
    for o in options:
        if o in ds.coords or o in ds.dims:
            return o
    raise KeyError(f"none of {options} in {list(ds.coords)}")


def process(path: Path, variable: str, units: str, cfg: dict) -> xr.Dataset:
    ds = xr.open_dataset(path, decode_times=True)
    lat_n = coord_name(ds, ("lat", "latitude"))
    lon_n = coord_name(ds, ("lon", "longitude"))
    da = ds[variable].transpose("time", lat_n, lon_n)
    lat, lon = ds[lat_n].values, ds[lon_n].values
    # Regrid 24 solutions at a time so a 0.25° product stays well under 16 GB of RAM.
    chunks = []
    for i in range(0, da.sizes["time"], 24):
        block = da.isel(time=slice(i, i + 24)).values.astype("float64") * UNIT_TO_MM[units]
        chunks.append(regrid_to_target(block, lat, lon).astype("float32"))
    fields = np.concatenate(chunks, axis=0)
    monthly, months = to_monthly(fields, ds["time"].values, cfg["period"]["start"], cfg["period"]["end"])
    b0, b1 = cfg["period"]["grace_baseline"]
    monthly = anomaly(monthly, months, b0, b1)
    out = xr.Dataset(
        {"tws": (("time", "lat", "lon"), monthly.astype("float32"))},
        coords={"time": months.to_timestamp(how="start"), "lat": TARGET_LAT, "lon": TARGET_LON},
        attrs={"source_file": path.name, "units_note": f"converted from {units} to mm",
               "baseline": f"{b0} to {b1}", "grid": "0.5 deg, area-weighted from native"},
    )
    out["tws"].attrs = {"units": "mm", "long_name": "terrestrial water storage anomaly"}
    n_obs = int(np.isfinite(monthly).any(axis=(1, 2)).sum())
    print(f"  {path.name}: {n_obs} observed months of {months.size}")
    return out


def main() -> None:
    cfg = cfgmod.load()
    raw = cfg["paths"]["raw"] / "grace"
    for name, spec in cfg["grace"]["products"].items():
        files = sorted(raw.glob(spec["pattern"]))
        if not files:
            print(f"{name}: no file matching {spec['pattern']} – skipped")
            continue
        out = process(files[-1], spec["variable"], spec["units"], cfg)
        dest = cfg["paths"]["processed"] / f"grace_{name}_0p5.nc"
        out.to_netcdf(dest, encoding={"tws": {"zlib": True, "complevel": 4}})
        print(f"{name}: wrote {dest}")


if __name__ == "__main__":
    main()
