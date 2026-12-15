"""Step 5 - Monthly precipitation features on the 0.5° grid, from CPC daily data.

Features per month and grid cell:
    total          monthly precipitation (mm)
    gini           Gini concentration of the month's daily precipitation
    gini_12m       Gini concentration over the trailing 365 days ending on the month's last day
    wet_days       days >= 1 mm
    dry_days       days < 0.1 mm
    extreme_days   days above the cell's wet-day 99th percentile (climatology in config.yaml)
    rx1day         wettest day (mm)

The globe is processed in bands of latitude rows (config: precipitation.lat_chunk_rows) with the
full daily record loaded for each band, so memory stays around 1–2 GB.

Output: processed/ (inside your data folder) precip_features_cpc_0p5.nc

Usage
-----
    python scripts/05_build_precip_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf import config as cfgmod  # noqa: E402
from twscf.grid import TARGET_LAT, TARGET_LON, reorder_to_target  # noqa: E402
from twscf.precip_features import band_features  # noqa: E402

FEATURES = ("total", "gini", "gini_12m", "wet_days", "dry_days", "extreme_days", "rx1day")


def main() -> None:
    cfg = cfgmod.load()
    pc = cfg["precipitation"]
    files = sorted((cfg["paths"]["raw"] / "cpc").glob("precip.*.nc"))
    if not files:
        raise SystemExit("no CPC files; run 04_download_cpc_precip.py first")
    ds = xr.open_mfdataset(files, combine="by_coords", chunks={"time": -1, "lat": pc["lat_chunk_rows"]})
    var = ds[pc["cpc"]["variable"]]
    days = pd.DatetimeIndex(ds["time"].values)
    months = pd.period_range(cfg["period"]["start"], cfg["period"]["end"], freq="M")
    c0, c1 = pc["p99_climatology"]

    # CPC latitude runs north→south; process native rows in bands, then reorder each band.
    n_lat = ds.sizes["lat"]
    rows = pc["lat_chunk_rows"]
    result = {k: np.full((months.size, TARGET_LAT.size, TARGET_LON.size), np.nan, dtype="float32")
              for k in FEATURES}

    for i in range(0, n_lat, rows):
        band = var.isel(lat=slice(i, i + rows))
        daily = band.values.astype("float64")                      # (days, rows, lon)
        daily, lat_b, lon_b = reorder_to_target(daily, band["lat"].values, ds["lon"].values)
        lat_idx = np.searchsorted(TARGET_LAT, lat_b)
        if not np.allclose(TARGET_LAT[lat_idx], lat_b) or not np.allclose(lon_b, TARGET_LON):
            raise ValueError("CPC grid does not match the 0.5° target grid")
        feats = band_features(daily, days, months, (c0, c1))
        for k in FEATURES:
            result[k][:, lat_idx, :] = feats[k]
        print(f"rows {i}–{min(i + rows, n_lat) - 1} of {n_lat} done")

    out = xr.Dataset({k: (("time", "lat", "lon"), v) for k, v in result.items()},
                     coords={"time": months.to_timestamp(how="start"), "lat": TARGET_LAT, "lon": TARGET_LON},
                     attrs={"source": "CPC Global Unified Gauge-Based daily precipitation",
                            "gini_formula": "Lesk & Mankin (2026), discrete form",
                            "p99_climatology": f"{c0}-{c1}"})
    dest = cfg["paths"]["processed"] / "precip_features_cpc_0p5.nc"
    out.to_netcdf(dest, encoding={k: {"zlib": True, "complevel": 4} for k in FEATURES})
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
