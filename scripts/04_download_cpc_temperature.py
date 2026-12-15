"""Step 4 - Download CPC Global Unified daily maximum and minimum temperature (0.5 degrees), 1979-2026.

Source: NOAA PSL, https://psl.noaa.gov/data/gridded/data.cpc.globaltemp.html (no login).
Each file is fetched in four byte ranges in parallel and resumes after interruptions.

Usage
-----
    python scripts/04_download_cpc_temperature.py
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import requests
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf.paths import RAW  # noqa: E402

temp_dir = RAW / "cpc_temp"; temp_dir.mkdir(parents=True, exist_ok=True)
URL_T = "https://downloads.psl.noaa.gov/Datasets/cpc_global_temp/{var}.{year}.nc"
YEARS, VARS = list(range(1979, 2027)), ("tmax", "tmin")   # 2001-2026 for the features, 1979-2000 for the LSTM
SEG, PAR = 4, 4
HDR = {"User-Agent": "africa-water-gain/1.0 (academic use)"}


def head_size(url):
    r = requests.head(url, headers=HDR, timeout=60, allow_redirects=True); r.raise_for_status()
    return int(r.headers["Content-Length"])


def get_range(url, part, start, end, bar):
    need = end - start + 1
    for attempt in range(40):
        done = part.stat().st_size if part.exists() else 0
        if done >= need:
            return
        try:
            with requests.get(url, headers=dict(HDR, Range=f"bytes={start + done}-{end}"), stream=True, timeout=(30, 180)) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"range not honoured (HTTP {r.status_code})")
                with open(part, "ab") as fh:
                    for chunk in r.iter_content(1 << 16):
                        fh.write(chunk); bar.update(len(chunk))
        except requests.RequestException:
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"{part.name}: gave up")


def fetch(var, year, size, bar):
    url, out = URL_T.format(var=var, year=year), temp_dir / f"{var}.{year}.nc"
    parts = [out.with_name(f"{out.name}.seg{i}") for i in range(SEG)]
    bounds = [(i * size // SEG, (i + 1) * size // SEG - 1) for i in range(SEG)]
    with ThreadPoolExecutor(SEG) as ex:
        list(ex.map(lambda a: get_range(url, a[0], a[1][0], a[1][1], bar), zip(parts, bounds)))
    tmp = out.with_name(out.name + ".joining")
    with open(tmp, "wb") as fh:
        for p in parts:
            fh.write(p.read_bytes())
    with netCDF4.Dataset(tmp) as nc:
        days = len(nc.dimensions["time"]); nc.variables[var][-1]
    full = 366 if year % 4 == 0 else 365
    if year < 2026 and days != full:
        raise RuntimeError(f"{var} {year}: {days} days")
    tmp.replace(out)
    for p in parts:
        p.unlink()
    return var, year, days


if __name__ == "__main__":
    todo = [(v, y) for v in VARS for y in YEARS if not (temp_dir / f"{v}.{y}.nc").exists()]
    print(f"{len(todo)} files to download")
    sizes = {(v, y): head_size(URL_T.format(var=v, year=y)) for v, y in todo}
    already = sum(p.stat().st_size for v, y in todo for p in temp_dir.glob(f"{v}.{y}.nc.seg*"))
    bar = tqdm(total=sum(sizes.values()), initial=already, unit="B", unit_scale=True, desc="CPC temperature")
    with ThreadPoolExecutor(PAR) as ex:
        for fut in [ex.submit(fetch, v, y, sizes[(v, y)], bar) for v, y in todo]:
            v, y, d = fut.result(); tqdm.write(f"saved  {v} {y}  ({d} days)")
    bar.close()
