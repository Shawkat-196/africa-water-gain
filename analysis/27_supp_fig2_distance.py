"""Supplementary Figure 2: storage change beyond climate in Africa by distance to the nearest major lake,
reservoir or wetland (GRACE JPL, CSR and GSFC).

Writes: SuppFig2_distance_to_water.pdf/.png, SuppFig2_numbers.csv
Run after: 11_grace_gsfc.py, 12_gbm_cpc_gpcp.py, 13_gbm_chirps.py (no training)
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
# ===== Supplementary Fig. 2 (gain by distance to lakes and wetlands) with GRACE GSFC (no training) =====
import os, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, warnings
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore", category=RuntimeWarning)
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
early, late = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0
FIG = str(FIG); os.makedirs(FIG, exist_ok=True)

idx = AFRICA_IDX.copy(); aw = np.asarray(area_c)[idx].astype("float64")
ALA, ALO = np.asarray(lat_c)[idx], ((np.asarray(lon_c)[idx] + 180) % 360) - 180
def load_cols(fn):
    return np.asarray(np.load(os.path.join(str(PROC), fn), mmap_mode="r")[:, idx], dtype=np.float32)
YA, YCA, YGA = np.asarray(np.asarray(YR)[:, idx], dtype=np.float32), load_cols("rw_target_grace_csr.npy"), load_cols("rw_target_grace_gsfc.npy")
P5A, P7A = load_cols("q5_pred_LWO_GPCPlong.npy"), load_cols("q7_pred_LWO_CHIRPS.npy")
def excess_cells(obs, P):
    R = obs - P
    for mth in range(1, 13):
        s = moy == mth; R[s] -= np.nanmean(R[s], axis=0, keepdims=True)
    return np.nanmean(R[late], 0) - np.nanmean(R[early], 0)
EX = {"GPCP_JPL": excess_cells(YA, P5A), "GPCP_CSR": excess_cells(YCA, P5A), "GPCP_GSFC": excess_cells(YGA, P5A),
      "CHIRPS_JPL": excess_cells(YA, P7A), "CHIRPS_CSR": excess_cells(YCA, P7A), "CHIRPS_GSFC": excess_cells(YGA, P7A)}

WATER = {"Victoria": (-1.0, 33.0), "Tanganyika": (-6.0, 29.5), "Malawi": (-12.0, 34.5), "Turkana": (3.5, 36.0),
         "Albert": (1.7, 30.9), "Kyoga": (1.5, 33.0), "Mweru": (-9.0, 28.7), "Bangweulu": (-11.1, 29.8),
         "Chad": (13.0, 14.5), "Volta": (7.5, -0.5), "Kainji": (10.4, 4.6), "Kariba": (-17.0, 28.0),
         "Cahora Bassa": (-15.6, 32.0), "Nasser": (22.5, 32.0), "Tana": (12.0, 37.3), "GERD": (11.2, 35.1),
         "Sudd": (7.5, 30.5), "Inner Niger Delta": (15.0, -4.0)}
def xyz(la, lo):
    la, lo = np.radians(la), np.radians(lo)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
wl = np.array(list(WATER.values()))
dkm = cKDTree(xyz(wl[:, 0], wl[:, 1])).query(xyz(ALA, ALO))[0] * 6371.0
DIST = []
for lab, lo_, hi_ in (("<300 km", 0, 300), ("300\u2013600 km", 300, 600), ("600\u20131000 km", 600, 1000), (">1000 km", 1000, 1e9)):
    m = (dkm >= lo_) & (dkm < hi_); a_ = aw[m]
    row = dict(bin=lab, area_Mkm2=a_.sum() / 1e6)
    for k, v in EX.items(): row[k] = float(np.nansum(v[m] * a_) / a_.sum())
    DIST.append(row)

# ---------- shared marker style: shape = rainfall model, fill = GRACE solution ----------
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

fig, ax = plt.subplots(figsize=(5.2, 3.6))
OFFD = dict(zip(KEYS, [-0.28, -0.17, -0.06, 0.06, 0.17, 0.28]))
for i, row in enumerate(DIST):
    for k in KEYS:
        ax.plot(i + OFFD[k], row[k], ls="none", ms=5, mew=0.9, **kw(k))
ax.set_xticks(range(len(DIST)))
ax.set_xticklabels([f"{r['bin']}\n({r['area_Mkm2']:.1f} \u00d7 10\u2076 km\u00b2)" for r in DIST])   # same unit style as the tables
ax.axhline(0, color="#9A9A9A", lw=0.6); ax.grid(axis="y", color="#EDEDED", lw=0.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_xlabel("Distance to the nearest major lake, reservoir or wetland")
ax.set_ylabel("Storage change beyond climate (mm)")
# no panel title: the legend of Supplementary Fig. 2 describes the panel
ax.legend([Line2D([], [], ls="none", ms=5, mew=0.9, **kw(k)) for k in KEYS], [STY[k]["label"] for k in KEYS],
          loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=6.5, handletextpad=0.3, columnspacing=1.5)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"SuppFig2_distance_to_water.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
plt.show()
tabS2 = pd.DataFrame(DIST); pd.set_option("display.width", 220)
print("Supplementary Fig. 2: storage change beyond climate by distance to water (mm, area-weighted)")
print(tabS2.round(1).to_string(index=False))
tabS2.to_csv(os.path.join(FIG, "SuppFig2_numbers.csv"), index=False)
