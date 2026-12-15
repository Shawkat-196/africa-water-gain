"""Step 1 - Download GRACE/GRACE-FO mascons.

JPL RL06.3 v04 is downloaded with `earthaccess` (free NASA Earthdata account; the first run asks
for your username and password and can store them in ~/.netrc).

CSR RL06.3 has no stable direct URL; save it from https://www2.csr.utexas.edu/grace/RL06_mascons.html
(file CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc) into raw/grace/ (inside your data folder). This script
checks that it is there.

GSFC RL06 v2.0 half-degree mascons (third solution) are saved from https://earth.gsfc.nasa.gov/geo/data/grace-mascons
into raw/gsfc/ (the file name contains 'HALFDEGREE'); analysis/11_grace_gsfc.py reads them. This script checks that
the file is there.

Usage
-----
    python scripts/01_download_grace.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf import config as cfgmod  # noqa: E402


def download_jpl(cfg: dict, dest: Path) -> None:
    import earthaccess

    earthaccess.login(strategy="interactive", persist=True)
    for short_name in cfg["grace"]["jpl_short_names"]:
        results = earthaccess.search_data(short_name=short_name)
        if results:
            print(f"JPL: {len(results)} granule(s) for {short_name}")
            earthaccess.download(results, local_path=str(dest))
            return
        print(f"JPL: nothing found for {short_name}, trying next name")
    raise SystemExit("JPL mascons not found; check the short names in config.yaml against PO.DAAC.")


def main() -> None:
    cfg = cfgmod.load()
    dest = cfg["paths"]["raw"] / "grace"
    dest.mkdir(parents=True, exist_ok=True)
    download_jpl(cfg, dest)

    for name, spec in cfg["grace"]["products"].items():
        found = sorted(dest.glob(spec["pattern"]))
        status = ", ".join(p.name for p in found) if found else "MISSING – see README"
        print(f"{name.upper():5s}: {status}")
    gsfc = sorted((cfg["paths"]["raw"] / "gsfc").glob("*[Hh][Aa][Ll][Ff][Dd][Ee][Gg][Rr][Ee][Ee]*.nc"))
    print(f"GSFC : {', '.join(p.name for p in gsfc) if gsfc else 'MISSING – see README'}")


if __name__ == "__main__":
    main()
