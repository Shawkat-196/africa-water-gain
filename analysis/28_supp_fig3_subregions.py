"""Supplementary Figure 3: storage change beyond climate in seven African sub-regions (GRACE JPL, CSR and GSFC).

Writes: SuppFig3_africa_subregions.pdf/.png, SuppFig3_africa_subregions.csv
Run after: 11_grace_gsfc.py, 12_gbm_cpc_gpcp.py, 13_gbm_chirps.py (no training)
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
import os, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, warnings
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore", category=RuntimeWarning)
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
early, late = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0
FIG = str(FIG); os.makedirs(FIG, exist_ok=True)


mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "savefig.facecolor": "white"})
STY = {"GPCP_JPL":    dict(marker="o", mfc="#0072B2", mec="#0B3D63", label="GPCP model, JPL"),
       "GPCP_CSR":    dict(marker="o", mfc="white", mec="#0072B2", label="GPCP model, CSR"),
       "GPCP_GSFC":   dict(marker="o", mfc="#0072B2", markerfacecoloralt="white", fillstyle="left", mec="#0B3D63", label="GPCP model, GSFC"),
       "CHIRPS_JPL":  dict(marker="s", mfc="#E69F00", mec="#7A5200", label="CHIRPS model, JPL"),
       "CHIRPS_CSR":  dict(marker="s", mfc="white", mec="#B87D00", label="CHIRPS model, CSR"),
       "CHIRPS_GSFC": dict(marker="s", mfc="#E69F00", markerfacecoloralt="white", fillstyle="left", mec="#7A5200", label="CHIRPS model, GSFC")}
KEYS = list(STY)
kw = lambda k: {x: y for x, y in STY[k].items() if x != "label"}

# ===== Supplementary Fig. 3 (African sub-regions) with GRACE GSFC (no training) =====
usable = np.asarray(de3_c).astype(bool) | np.asarray(tr3_c).astype(bool)
la, lo = np.asarray(lat_c), ((np.asarray(lon_c) + 180) % 360) - 180
afr = (lo >= -30) & (lo < 60) & (la < 35) & ~((lo >= 35) & (lo < 63) & (la >= 12) & (la < 35))
AFR = {"East African lakes": (-12.0, 4.0, 28.0, 38.0), "Sudd & White Nile": (4.0, 12.0, 26.0, 35.0),
       "Ethiopia & Horn": (4.0, 15.0, 35.0, 52.0), "Congo basin": (-8.0, 4.0, 12.0, 28.0),
       "West Africa & Sahel": (4.0, 20.0, -18.0, 26.0), "Southern Africa": (-35.0, -12.0, 10.0, 41.0),
       "Sahara": (20.0, 35.0, -18.0, 35.0)}
SUB = np.full(len(la), "", dtype=object)
for nm, (a0, a1, o0, o1) in AFR.items():
    SUB[(SUB == "") & afr & (la >= a0) & (la < a1) & (lo >= o0) & (lo < o1)] = nm
need = np.where(usable & (SUB != ""))[0]
def cols_need(fn):
    return np.asarray(np.load(os.path.join(str(PROC), fn), mmap_mode="r")[:, need], dtype=np.float32)
Yj, Yc, Yg = np.asarray(np.asarray(YR)[:, need], dtype=np.float32), cols_need("rw_target_grace_csr.npy"), cols_need("rw_target_grace_gsfc.npy")
P5, P7 = cols_need("q5_pred_LWO_GPCPlong.npy"), cols_need("q7_pred_LWO_CHIRPS.npy")
def resid_cells(obs, P):
    R = obs - P
    for mth in range(1, 13):
        s = moy == mth; R[s] -= np.nanmean(R[s], axis=0, keepdims=True)
    return R
RES = {"GPCP_JPL": resid_cells(Yj, P5), "GPCP_CSR": resid_cells(Yc, P5), "GPCP_GSFC": resid_cells(Yg, P5),
       "CHIRPS_JPL": resid_cells(Yj, P7), "CHIRPS_CSR": resid_cells(Yc, P7), "CHIRPS_GSFC": resid_cells(Yg, P7)}
area_n = np.asarray(area_c)[need].astype("float64"); SUBn = SUB[need]
def region_stats(name):
    m = SUBn == name; a_ = area_n[m]; out = {"region": name, "cells": int(m.sum()), "area_Mkm2": a_.sum() / 1e6}
    for k, R in RES.items():
        X = R[:, m].astype("float64"); ok = np.isfinite(X)
        if ok.sum() == 0 or (ok.any(0).sum() < 0.8 * m.sum()): out[k] = np.nan; continue
        s = np.nansum(X * a_, 1) / np.maximum((ok * a_).sum(1), 1e-12) * a_.sum() * 1e-6
        s[ok.sum(1) == 0] = np.nan
        out[k] = np.nanmean(s[late]) - np.nanmean(s[early])
        if k == "GPCP_JPL":
            z = pd.Series(s).rolling(12, center=True, min_periods=6).mean().values
            out["two_sigma"] = 2 * np.nanstd(z[early])
    return out
sub_rows = [region_stats(r) for r in AFR]

OFFS = dict(zip(KEYS, [-0.30, -0.18, -0.06, 0.06, 0.18, 0.30]))
fs, ax2 = plt.subplots(figsize=(4.8, 4.2))
rows = sorted(sub_rows, key=lambda r: np.nanmean([r[k] for k in KEYS]))
for i, r in enumerate(rows):
    if np.isfinite(r.get("two_sigma", np.nan)):
        ax2.add_patch(mpl.patches.Rectangle((-r["two_sigma"], i - 0.42), 2 * r["two_sigma"], 0.84, color="#E6E6E6", lw=0, zorder=0))
    for k in KEYS:
        if np.isfinite(r[k]):
            ax2.plot(r[k], i + OFFS[k], ls="none", ms=4.0, mew=0.9, zorder=3, **kw(k))
ax2.set_yticks(range(len(rows))); ax2.set_yticklabels([r["region"] for r in rows]); ax2.set_ylim(-0.6, len(rows) - 0.4)
ax2.axvline(0, color="#9A9A9A", lw=0.6, zorder=1); ax2.grid(axis="x", color="#EDEDED", lw=0.5, zorder=0)
for s in ("top", "right"): ax2.spines[s].set_visible(False)
ax2.set_xlabel("Storage change beyond climate (km$^3$)")
ax2.set_title("African sub-regions (all usable land)", loc="left", fontweight="bold")
order = ["GPCP_JPL", "GPCP_CSR", "GPCP_GSFC", None, "CHIRPS_JPL", "CHIRPS_CSR", "CHIRPS_GSFC"]
h = [mpl.patches.Patch(color="#E6E6E6") if k is None else Line2D([], [], ls="none", ms=4.2, mew=0.9, **kw(k)) for k in order]
l = ["\u00b12\u03c3 normal model error" if k is None else STY[k]["label"] for k in order]
ax2.legend(h, l, loc="upper center", bbox_to_anchor=(0.42, -0.16), ncol=2, fontsize=6.5, handletextpad=0.3, columnspacing=0.9)
for ext in ("pdf", "png"):
    fs.savefig(os.path.join(FIG, f"SuppFig3_africa_subregions.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
plt.show()
cols = ["region", "cells", "area_Mkm2"] + KEYS + ["two_sigma"]
print("Supplementary Fig. 3: sub-regions, storage change beyond climate (km3)")
print(pd.DataFrame(sub_rows)[cols].round(1).to_string(index=False))
pd.DataFrame(sub_rows)[cols].to_csv(os.path.join(FIG, "SuppFig3_africa_subregions.csv"), index=False)
print("Saved SuppFig3_africa_subregions.pdf/.png and SuppFig3_africa_subregions.csv in", FIG)
