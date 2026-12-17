"""Supplementary Figure 1: rainfall change in Africa, 2022-2026 relative to 2002-2013, in CPC, GPCP and CHIRPS.

Writes: SuppFig1_rain_change_three_datasets.pdf/.png
Run after: 12_gbm_cpc_gpcp.py, 13_gbm_chirps.py (no training)
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
import os, numpy as np, pandas as pd, xarray as xr, matplotlib as mpl, matplotlib.pyplot as plt, warnings
from matplotlib.colors import BoundaryNorm, ListedColormap
warnings.filterwarnings("ignore", category=RuntimeWarning)
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
early, late = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0
FIG = str(FIG); os.makedirs(FIG, exist_ok=True)

# ---------- 1) African grid cells (same continent rule as Figures 1-3) ----------
idx = AFRICA_IDX.copy(); aw = area_c[idx].astype("float64")
ALA, ALO = lat_c[idx], ((lon_c[idx] + 180) % 360) - 180

# ---------- 2) rain change per cell in three datasets ----------
def pct_change(P):
    P = np.asarray(P, dtype="float64"); e = np.nanmean(P[early], 0); l = np.nanmean(P[late], 0)
    out = 100 * (l / e - 1); out[~(e > 0.1 * np.nanmedian(e))] = np.nan          # hyper-arid cells not shown
    tot = 100 * (np.nansum(l * aw) / np.nansum(e * aw) - 1)
    return out, tot
RAINP = {"CPC": np.load(os.path.join(str(PROC), "q2_cpc_total_tas.npz"))["P"][:, idx]}
ds = xr.open_dataset(os.path.join(str(RAW), "gpcp", "precip.mon.mean.nc"), decode_times=False)
tv = np.asarray(ds["time"].values, dtype="float64"); good = np.isfinite(tv) & (np.abs(tv) < 1e7)
gtime = pd.Timestamp("1800-01-01") + pd.to_timedelta(tv[good], unit="D")
G = np.asarray(ds["precip"].values, dtype=np.float32)[good]; G[(G < 0) | (G > 1e4)] = np.nan
gi = np.abs(ds["lat"].values[None, :] - ALA[:, None]).argmin(1); gj = np.abs(ds["lon"].values[None, :] - (lon_c[idx, None] % 360)).argmin(1)
ds.close()
pos = pd.Index(gtime.strftime("%Y-%m")).get_indexer(t.strftime("%Y-%m"))
PG = np.full((len(t), len(idx)), np.nan, np.float32); PG[pos >= 0] = G[pos[pos >= 0]][:, gi, gj]; del G
RAINP["GPCP"] = PG
cmon = np.load(os.path.join(str(PROC), "q7_chirps_cells_months.npy")); pc = pd.Index(cmon).get_indexer(t.strftime("%Y-%m"))
PC = np.full((len(t), len(idx)), np.nan, np.float32)
PC[pc >= 0] = np.asarray(np.load(os.path.join(str(PROC), "q7_chirps_cells.npy"), mmap_mode="r")[:, idx])[pc[pc >= 0]]
RAINP["CHIRPS"] = PC
RCH, RAIN = {}, {}
for k, P in RAINP.items(): RCH[k], RAIN[k] = pct_change(P)

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})

# ---------- 3) figure ----------
LEVR = [-30, -20, -10, -5, 5, 10, 20, 30]
base = plt.get_cmap("BrBG", 256); nb = len(LEVR) + 1
cols = [base(x) for x in np.linspace(0.08, 0.92, nb)]; cols[nb // 2] = (0.97, 0.97, 0.97, 1.0)   # near-zero change: almost white
cmr = ListedColormap(cols[1:-1]); cmr.set_under(cols[0]); cmr.set_over(cols[-1]); nmr = BoundaryNorm(LEVR, cmr.N)
LONE = np.linspace(-180, 180, 721); LATE = np.linspace(-90, 90, 361)
def to_grid(vals, la, lo):
    Gd = np.full((360, 720), np.nan)
    iy = np.clip(((la + 90) / 0.5).astype(int), 0, 359); ix = np.clip(((lo + 180) / 0.5).astype(int), 0, 719)
    Gd[iy, ix] = vals; return Gd
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
for a_, nm in zip(axs, ["CPC", "GPCP", "CHIRPS"]):
    a_.pcolormesh(LONE, LATE, to_grid(np.ones(len(ALA)), ALA, ALO), cmap=ListedColormap(["#A9A9A9"]), shading="flat", rasterized=True)
    mesh = a_.pcolormesh(LONE, LATE, to_grid(RCH[nm], ALA, ALO), cmap=cmr, norm=nmr, shading="flat", rasterized=True)
    a_.set_xlim(-20, 55); a_.set_ylim(-36, 38); a_.set_aspect("equal")
    a_.set_xticks([0, 30]); a_.set_xticklabels(["0\u00b0", "30\u00b0E"]); a_.set_yticks([-30, 0, 30])
    a_.set_yticklabels(["30\u00b0S", "0\u00b0", "30\u00b0N"] if nm == "CPC" else [])
    for s in a_.spines.values(): s.set_linewidth(0.5); s.set_color("#888888")
    a_.set_title(f"{nm}  (Africa {RAIN[nm]:+.1f}%)".replace("-", "\u2212"), loc="left", fontweight="bold")
cax = fig.add_axes([0.25, 0.13, 0.5, 0.03])
cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="both", ticks=LEVR)
cb.set_label("Rainfall change, 2022\u20132026 relative to 2002\u20132013 (%); dark grey, hyper-arid", fontsize=7)
cb.outline.set_linewidth(0.4); cax.tick_params(labelsize=7, length=2)
fig.subplots_adjust(bottom=0.26, top=0.9, wspace=0.08)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"SuppFig1_rain_change_three_datasets.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
plt.show()

print("Africa rain change 2022-26 vs 2002-13 (%):", {k: round(v, 1) for k, v in RAIN.items()})
print("Saved SuppFig1_rain_change_three_datasets.pdf/.png in", FIG)
