"""Step 3 - Download CPC Global Unified Gauge-Based daily precipitation (0.5°), one file per year.

Source: NOAA PSL, https://psl.noaa.gov/data/gridded/data.cpc.globalprecip.html (no login).
ERA5 precipitation is deliberately not used (artificial drop around 2000–2002; Robertson et al. 2026).

Usage
-----
    python scripts/03_download_cpc_precip.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf import config as cfgmod  # noqa: E402


def main() -> None:
    cfg = cfgmod.load()
    pc = cfg["precipitation"]["cpc"]
    dest = cfg["paths"]["raw"] / "cpc"
    dest.mkdir(parents=True, exist_ok=True)
    for year in range(pc["first_year"], pc["last_year"] + 1):
        out = dest / f"precip.{year}.nc"
        if out.exists() and out.stat().st_size > 0:
            print(f"{year}: exists")
            continue
        url = pc["url_template"].format(year=year)
        tmp = out.with_suffix(".nc.part")
        with requests.get(url, stream=True, timeout=120) as r:
            if r.status_code == 404:
                print(f"{year}: not available yet ({url})")
                continue
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
        tmp.replace(out)
        print(f"{year}: {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
