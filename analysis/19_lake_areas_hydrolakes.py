"""Surface areas of the African lakes and reservoirs from HydroLAKES (Methods, Lake and reservoir volumes). Prints the areas used as fixed values in 20_lake_volumes_fig4.py.

Writes: printed table
Run after: none
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twscf.paths import DATA_ROOT, RAW, PROC, INV, FIG  # noqa: E402

# ===== read African lake areas straight from the HydroLAKES .dbf file (read-only) =====
import os, glob, struct, re, gc, pandas as pd
gc.collect()
HL = str(RAW / "hydrolakes")
dbf = sorted(glob.glob(os.path.join(HL, "**", "*.dbf"), recursive=True))
if not dbf:
    raise SystemExit(f"No .dbf file found under {HL} (it sits next to the .shp file)")
print("Reading", dbf[0])

rows = []
with open(dbf[0], "rb") as f:
    head = f.read(32)
    nrec, hlen, rlen = struct.unpack("<IHH", head[4:12])
    fields = []
    while True:
        d = f.read(32)
        if not d or d[0] == 0x0D: break
        fields.append((d[:11].split(b"\x00")[0].decode("ascii", "replace"), d[11:12].decode(), d[16]))
    names = [n for n, _, _ in fields]
    print("columns:", names); print("records:", nrec)
    off, pos = {}, 1                                    # byte 0 of each record is the deletion flag
    for n, _, ln in fields:
        off[n] = (pos, pos + ln); pos += ln
    want = [c for c in ["Hylak_id", "Lake_name", "Country", "Continent", "Lake_type", "Grand_id", "Lake_area", "Pour_long", "Pour_lat"] if c in off]
    c0, c1 = off["Continent"]
    f.seek(hlen)
    CH = 20000
    for start in range(0, nrec, CH):
        buf = f.read(rlen * min(CH, nrec - start))
        for i in range(0, len(buf), rlen):
            rec = buf[i:i + rlen]
            if len(rec) < rlen or rec[0:1] == b"*": continue
            if b"Africa" not in rec[c0:c1]: continue
            rows.append({c: rec[off[c][0]:off[c][1]].decode("utf-8", "replace").strip() for c in want})

af = pd.DataFrame(rows)
for c in ("Lake_area", "Pour_long", "Pour_lat"):
    if c in af: af[c] = pd.to_numeric(af[c], errors="coerce")
print("African water bodies:", len(af))
keep = [c for c in want if c != "Continent"]
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
KEYS = {"Nasser": "nasser|aswan|nubia", "Volta": "volta", "Kariba": "kariba", "Cahora Bassa": "cahora|cabora",
        "Kainji": "kainji", "Chad": "chad|tchad", "Bangweulu": "bangweulu"}
for nm, pat in KEYS.items():
    hit = af[af["Lake_name"].str.contains(pat, case=False, na=False, regex=True)].sort_values("Lake_area", ascending=False)
    print(f"\n--- {nm} ---"); print(hit[keep].head(5).to_string(index=False) if len(hit) else "no name match")
print("\n--- 30 largest African water bodies in HydroLAKES (to find any that did not match by name) ---")
print(af.sort_values("Lake_area", ascending=False)[keep].head(30).to_string(index=False))
