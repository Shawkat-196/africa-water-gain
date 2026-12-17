"""Lake and reservoir volume change from DAHITI altimetry compared with GRACE (Fig. 4, Supplementary Table 11).

Writes: Fig4_lakes_vs_grace.*, Fig4_lake_volume_change.csv
Run after: 12_gbm_cpc_gpcp.py
"""
# ===== lake/reservoir volumes vs GRACE, and Figure 4 (no training) =====
import os, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, warnings
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
warnings.filterwarnings("ignore", category=RuntimeWarning)
if "YR" not in globals():
    from common import *  # shared state: grid, masks, GRACE JPL target, climate features
RAW = os.path.join(os.path.dirname(str(PROC)), "raw")
D_LEV, D_VOL, D_AREA = (os.path.join(RAW, s) for s in ("lake_levels", "lake_volumes", "lake_areas"))
FIG = str(FIG); os.makedirs(FIG, exist_ok=True)

# surface areas (km2) from HydroLAKES v1.0 (Messager et al. 2016); Chad = historical shoreline, so an upper bound
FIXED_AREA = {"Nasser": 5385.34, "Volta": 6045.16, "Kariba": 5276.89, "Cahora Bassa": 2048.68, "Kainji": 1034.85,
              "Chad": 18751.52, "Bangweulu": 1763.53}
RESERVOIR = {"Kariba", "Cahora Bassa", "Volta", "Kainji", "Nasser", "GERD"}
AFR = {"West Africa & Sahel": (4.0, 20.0, -18.0, 26.0), "East African lakes": (-12.0, 4.0, 28.0, 38.0),
       "Congo basin": (-8.0, 4.0, 12.0, 28.0), "Ethiopia & Horn": (4.0, 15.0, 35.0, 52.0),
       "Sudd & White Nile": (4.0, 12.0, 26.0, 35.0), "Southern Africa": (-35.0, -12.0, 10.0, 41.0),
       "Sahara": (20.0, 35.0, -18.0, 35.0)}
def subregion(la, lo):
    for nm, (a0, a1, o0, o1) in AFR.items():
        if a0 <= la < a1 and o0 <= lo < o1: return nm
    return "other"

# ---------- time axis and GRACE ----------
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0
early, late = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0
Y = np.asarray(YR, dtype=np.float32)
_la, _lo = np.asarray(lat_c), ((np.asarray(lon_c) + 180) % 360) - 180
afr = (_lo >= -30) & (_lo < 60) & (_la < 35) & ~((_lo >= 35) & (_lo < 63) & (_la >= 12) & (_la < 35))
usable = np.asarray(de3_c).astype(bool) | np.asarray(tr3_c).astype(bool)
SUBC = np.array([subregion(a, o) for a, o in zip(_la, _lo)], dtype=object)
def grace_series(mask):
    aw = np.asarray(area_c)[mask].astype("float64"); X = Y[:, mask].astype("float64"); ok = np.isfinite(X)
    s = np.nansum(X * aw, 1) / np.maximum((ok * aw).sum(1), 1e-12) * aw.sum() * 1e-6
    s[ok.sum(1) == 0] = np.nan; return s
def change(s): return np.nanmean(s[late]) - np.nanmean(s[early])

# ---------- readers ----------
def read_dahiti(path):
    meta, d, v = {}, [], []
    for line in open(path, "r", encoding="utf-8", errors="replace"):
        if line.startswith("#"):
            if ":" in line:
                k, val = line[1:].split(":", 1); meta[k.strip()] = val.strip()
            continue
        p = line.split()
        if len(p) < 2: continue
        try:
            val = float(p[2]) if ":" in p[1] else float(p[1])
            d.append(pd.Timestamp(p[0] + (" " + p[1] if ":" in p[1] else ""))); v.append(val)
        except Exception:
            pass
    return meta, pd.Series(v, index=pd.DatetimeIndex(d)).sort_index()
def monthly(s):
    m = s.resample("MS").mean().reindex(t)
    return m.interpolate(limit=6, limit_area="inside").values

# ---------- volumes (km3, anomaly relative to 2002-2013) ----------
rows, VOL = [], {}
for f in sorted(os.listdir(D_LEV)):
    name = os.path.splitext(f)[0]
    meta, lev = read_dahiti(os.path.join(D_LEV, f))
    la, lo = float(meta.get("Latitude", "nan")), float(meta.get("Longitude", "nan"))
    fv, fa = os.path.join(D_VOL, f), os.path.join(D_AREA, f)
    area_used = np.nan
    if os.path.exists(fv):                                             # DAHITI volume variation
        _, vs = read_dahiti(fv); v = monthly(vs); v = v - np.nanmean(v[early]); method = "DAHITI volume variation"
    elif os.path.exists(fa):                                           # level + area -> hypsometric integration
        _, ar = read_dahiti(fa)
        lv = lev[(lev.index >= ar.index[0]) & (lev.index <= ar.index[-1])]
        A_at = np.interp(lv.index.asi8, ar.index.asi8, ar.values)
        c = np.polyfit(lv.values, A_at, 2)
        hg = np.linspace(lev.min(), lev.max(), 400)
        Ag = np.maximum.accumulate(np.clip(np.polyval(c, hg), 0, None))
        Vg = np.concatenate([[0], np.cumsum(0.5 * (Ag[1:] + Ag[:-1]) * np.diff(hg))]) / 1000.0
        hm = monthly(lev); v = np.interp(hm, hg, Vg); v[~np.isfinite(hm)] = np.nan
        v[t < lev.index[0].to_period("M").to_timestamp()] = 0.0        # no reservoir before the record starts
        method = "level x DAHITI area (hypsometry)"
        print(f"{name}: level record {lev.index[0].date()} to {lev.index[-1].date()}, {lev.min():.1f} to {lev.max():.1f} m; "
              f"area {ar.min():.0f} to {ar.max():.0f} km2; computed maximum volume {np.nanmax(v):.1f} km3 "
              f"(about 74 km3 expected after filling of GERD)")
    elif name in FIXED_AREA:                                           # level x fixed HydroLAKES area
        hm = monthly(lev); v = (hm - np.nanmean(hm[early])) * FIXED_AREA[name] / 1000.0
        method = "level x HydroLAKES area"; area_used = FIXED_AREA[name]
    else:
        print("skipped:", f); continue
    VOL[name] = v
    rows.append(dict(lake=name, dahiti_id=meta.get("DAHITI-ID", ""), type="reservoir" if name in RESERVOIR else "natural",
                     subregion=subregion(la, lo), method=method, area_km2=area_used, months_late=int(np.isfinite(v[late]).sum()),
                     volume_change_km3=np.nanmean(v[late]) - np.nanmean(v[early])))
tab = pd.DataFrame(rows).sort_values("volume_change_km3", ascending=False)
pd.set_option("display.width", 240)
print("\nLake and reservoir volume change, mean 2022-26 minus mean 2002-13 (km3)")
print(tab.round(1).to_string(index=False))

# ---------- comparison with GRACE ----------
ORDER = ["ALL AFRICA", "West Africa & Sahel", "East African lakes", "Congo basin", "Ethiopia & Horn",
         "Sudd & White Nile", "Southern Africa", "Sahara"]
comp = []
for nm in ORDER:
    sel = tab if nm == "ALL AFRICA" else tab[tab.subregion == nm]
    cm = afr if nm == "ALL AFRICA" else (afr & (SUBC == nm))
    g_all, g_use = change(grace_series(cm)), change(grace_series(cm & usable))
    nat, res = sel[sel.type == "natural"].volume_change_km3.sum(), sel[sel.type == "reservoir"].volume_change_km3.sum()
    comp.append(dict(region=nm, n=len(sel), natural_km3=nat, reservoirs_km3=res, lakes_km3=nat + res,
                     grace_all_land_km3=g_all, grace_usable_km3=g_use,
                     lakes_pct_of_grace_all=100 * (nat + res) / g_all if abs(g_all) > 1 else np.nan))
cmp_ = pd.DataFrame(comp)
print("\nLake volume change vs GRACE JPL observed storage change (km3)")
print(cmp_.round(1).to_string(index=False))

# ---------- time series ----------
allv = np.vstack([VOL[k] for k in VOL]); tot = np.where(np.isfinite(allv).all(0), allv.sum(0), np.nan)
moy = t.month.values
def deseason(y):                              # remove the 2002-2013 seasonal cycle, as in Figure 1
    y = np.asarray(y, dtype="float64").copy()
    for mth in range(1, 13):
        s = moy == mth; y[s] -= np.nanmean(y[s & early & np.isfinite(y)])
    return y
ga, gu = grace_series(afr), grace_series(afr & usable)
# gap between the missions, found from the data exactly as in Figure 1: first to last month without GRACE in 2017-2018
_nogr = ~np.isfinite(ga) | (np.abs(ga) == 0)
_gap = np.where(_nogr & (tyr > 2017) & (tyr < 2019))[0]
gap_span = (tyr[_gap[0]] - 1 / 24, tyr[_gap[-1]] + 1 / 24)
def smooth(s):                                 # 12-month mean, GRACE and GRACE-FO separately (as in Figure 1)
    z = np.full(len(s), np.nan)
    for seg in (tyr < gap_span[0], tyr > gap_span[1]):
        z[seg] = pd.Series(np.asarray(s)[seg]).rolling(12, center=True, min_periods=6).mean().values
    return z
ga, gu = ga - np.nanmean(ga[early]), gu - np.nanmean(gu[early])
sa, st = smooth(deseason(ga)), pd.Series(deseason(tot)).rolling(12, center=True, min_periods=6).mean().values
def at(s, y0, y1): return np.nanmean(s[(tyr >= y0) & (tyr < y1)])
print(f"\nGRACE all African land: 2021 mean {at(ga,2021,2022):.0f}, 2025 mean {at(ga,2025,2026):.0f} km3  "
      f"| lakes: 2021 mean {at(tot,2021,2022):.0f}, 2025 mean {at(tot,2025,2026):.0f} km3")
print(f"Months with all {len(VOL)} water bodies available: {int(np.isfinite(tot).sum())} of {len(tot)}")

# ---------- Figure 4 ----------
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
C_G, C_GU, C_NAT, C_RES = "#222222", "#9A9A9A", "#0072B2", "#E69F00"
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.62})
a.axvspan(gap_span[0], gap_span[1], color="#EFEFEF", lw=0)
a.plot(tyr, sa, color=C_G, lw=1.5); a.plot(tyr, smooth(deseason(gu)), color=C_GU, lw=1.1); a.plot(tyr, st, color=C_NAT, lw=1.5)
a.axhline(0, color="#BBBBBB", lw=0.6); a.set_xlim(2002, 2027); a.set_xlabel("Year")
a.set_ylabel("Storage relative to 2002\u20132013 (km\u00b3)")   # no mathtext: keeps the en dash
a.legend([Line2D([], [], color=C_G, lw=1.5), Line2D([], [], color=C_GU, lw=1.1), Line2D([], [], color=C_NAT, lw=1.5)],
         ["GRACE, all African land", "GRACE, usable African land", f"{len(VOL)} lakes and reservoirs"],
         loc="upper left", fontsize=6.5, handlelength=1.6)
a.set_title("a   African storage and lake volume", loc="left", fontweight="bold")
y = np.arange(len(cmp_)); h = 0.36
b.barh(y - h / 2, cmp_.grace_all_land_km3, height=h, color=C_GU)
b.barh(y + h / 2, cmp_.natural_km3, height=h, color=C_NAT)
left = np.where(np.sign(cmp_.reservoirs_km3) == np.sign(cmp_.natural_km3), cmp_.natural_km3, 0.0)
b.barh(y + h / 2, cmp_.reservoirs_km3, left=left, height=h, color=C_RES)
b.axvline(0, color="#555555", lw=0.6); b.set_yticks(y)
b.set_yticklabels(["All Africa"] + ORDER[1:]); b.invert_yaxis(); b.set_xlabel("Change, 2022\u20132026 minus 2002\u20132013 (km\u00b3)")
b.legend([Patch(color=C_GU), Patch(color=C_NAT), Patch(color=C_RES)], ["GRACE, all land", "Natural lakes", "Reservoirs"],
         loc="lower right", fontsize=6.5, handlelength=1.2)
b.set_title("b   Change by sub-region", loc="left", fontweight="bold")
for ax in (a, b):
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"Fig4_lakes_vs_grace.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
plt.show()
tab.to_csv(os.path.join(FIG, "Fig4_lake_volume_change.csv"), index=False)
cmp_.to_csv(os.path.join(FIG, "Fig4_lakes_vs_grace.csv"), index=False)
print("Saved Fig4_lakes_vs_grace.pdf/.png and two CSVs in", FIG)
