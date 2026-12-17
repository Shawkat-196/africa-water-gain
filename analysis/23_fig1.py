"""Figure 1: land water storage, the climate expectation and storage change beyond climate in four land classes.

Writes: Fig1_global_land_water.pdf/.png
Run after: 11_grace_gsfc.py, 12_gbm_cpc_gpcp.py, 13_gbm_chirps.py (no training)
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
# ===== four land classes (no training) ====================================================
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
FIG = str(FIG); os.makedirs(FIG, exist_ok=True)
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
early, late = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0
trm = np.asarray(tr3_c).astype(bool); usable = np.asarray(de3_c).astype(bool) | trm
_la, _lo = np.asarray(lat_c), ((np.asarray(lon_c) + 180) % 360) - 180
afr = (_lo >= -30) & (_lo < 60) & (_la < 35) & ~((_lo >= 35) & (_lo < 63) & (_la >= 12) & (_la < 35))
def ld(fn): return np.load(os.path.join(str(PROC), fn), mmap_mode="r")
OBS  = {"JPL": np.asarray(YR, dtype=np.float32), "CSR": ld("rw_target_grace_csr.npy"), "GSFC": ld("rw_target_grace_gsfc.npy")}
PRED = {"GPCP": ld("q5_pred_LWO_GPCPlong.npy"), "CHIRPS": ld("q7_pred_LWO_CHIRPS.npy")}
COVC = np.isfinite(np.asarray(PRED["CHIRPS"][-24:])).any(0)
CLASSES = {"usable land": usable, "near-natural": trm, "managed": usable & ~trm,
           "near-natural Africa": trm & afr, "managed Africa": usable & ~trm & afr,
           "near-natural elsewhere": trm & ~afr, "managed elsewhere": usable & ~trm & ~afr}

def gsum_km3(A, m):                                  # same as Figure 1: area-weighted mean x area
    w = area_c[m].astype("float64"); X = np.asarray(A[:, m], dtype="float64"); ok = np.isfinite(X)
    s = np.nansum(X * w, 1) / np.maximum((ok * w).sum(1), 1e-12) * w.sum() * 1e-6
    s[ok.sum(1) == 0] = np.nan
    return s
def deseason(y):
    y = y.copy()
    for mth in range(1, 13):
        s = moy == mth; y[s] -= np.nanmean(y[s & early & np.isfinite(y)])
    return y
raw_all = gsum_km3(OBS["JPL"], usable); nogr = ~np.isfinite(raw_all) | (np.abs(raw_all) == 0)
gap = np.where(nogr & (tyr > 2017) & (tyr < 2019))[0]
gap_span = (tyr[gap[0]] - 1 / 24, tyr[gap[-1]] + 1 / 24)
def sm(y):                                           # 12-month mean, GRACE and GRACE-FO separately
    z = np.full(len(y), np.nan)
    for s in (tyr < gap_span[0], tyr > gap_span[1]):
        z[s] = pd.Series(y[s]).rolling(12, center=True, min_periods=6).mean().values
    return z
def lag1(e):
    a, b = e[:-1], e[1:]; ok = np.isfinite(a) & np.isfinite(b)
    return float(np.clip(np.corrcoef(a[ok], b[ok])[0, 1], 0, 0.99)) if ok.sum() > 10 else 0.0
def red_noise_p(y, fit_end=2017.5, nsim=10000, seed=0):
    z = y[tyr < fit_end]; z = z - np.nanmean(z); rho, sd = lag1(z), np.nanstd(z)
    rng = np.random.default_rng(seed); n = len(tyr)
    S = np.empty((nsim, n)); S[:, 0] = rng.normal(0, sd, nsim); e = rng.normal(0, sd * np.sqrt(1 - rho ** 2), (nsim, n))
    for k in range(1, n): S[:, k] = rho * S[:, k - 1] + e[:, k]
    S[:, ~np.isfinite(y)] = np.nan
    st = np.nanmean(S[:, late], 1) - np.nanmean(S[:, early], 1); obs = np.nanmean(y[late]) - np.nanmean(y[early])
    return (1 + np.sum(np.abs(st) >= abs(obs))) / (nsim + 1)


# ===== Figure 1 redrawn - GSFC in panel a, four land classes in panels b and c (no training) =====
import matplotlib as mpl, matplotlib.pyplot as plt
PL5 = PRED["GPCP"]
G4 = {"nat_afr": trm & afr, "man_afr": usable & ~trm & afr, "nat_rest": trm & ~afr, "man_rest": usable & ~trm & ~afr}
LAB = {"nat_afr": "Near-natural Africa", "man_afr": "Managed Africa", "nat_rest": "Near-natural elsewhere", "man_rest": "Managed elsewhere"}
COL = {"nat_afr": "#009E73", "man_afr": "#009E73", "nat_rest": "#CC79A7", "man_rest": "#D55E00"}
LS  = {"nat_afr": "-", "man_afr": (0, (4, 1.6)), "nat_rest": "-", "man_rest": (0, (4, 1.6))}
def ser(A, m):
    s = deseason(gsum_km3(A, m)); s[nogr] = np.nan; return s
S = dict(obs_usable=sm(ser(OBS["JPL"], usable)), csr_usable=sm(ser(OBS["CSR"], usable)),
         gsfc_usable=sm(ser(OBS["GSFC"], usable)), clim_usable=sm(ser(PL5, usable)))
OBS4 = {k: sm(ser(OBS["JPL"], m)) for k, m in G4.items()}
BEY4 = {k: sm(ser(OBS["JPL"], m) - ser(PL5, m)) for k, m in G4.items()}
SIG4 = {k: 2 * np.nanstd(BEY4[k][early]) for k in G4}

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white"})
def last_val(y):
    i = np.where(np.isfinite(y))[0]; return y[i[-1]] if len(i) else np.nan
def end_labels(ax, items, x, frac=0.075):
    lo, hi = ax.get_ylim(); g = frac * (hi - lo)
    items = sorted([it for it in items if np.isfinite(it[0])], key=lambda r: r[0]); ys = [it[0] for it in items]
    for _ in range(80):
        moved = False
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < g:
                d_ = (g - (ys[i] - ys[i - 1])) / 2; ys[i - 1] -= d_; ys[i] += d_; moved = True
        if not moved: break
    for (y0, txt, col), y in zip(items, ys):
        ax.annotate(txt, xy=(x, y0), xytext=(x + 0.35, y), fontsize=7.3, color="#222222", va="center", ha="left",
                    annotation_clip=False, arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=0, shrinkB=1))

fig, ax = plt.subplots(3, 1, figsize=(7.2, 8.6), sharex=True, gridspec_kw=dict(hspace=0.30))
xend = tyr[np.where(np.isfinite(S["obs_usable"]))[0][-1]]
for a in ax:
    a.axvspan(*gap_span, color="#EDEDED", lw=0, zorder=0)
    a.axhline(0, color="#9A9A9A", lw=0.6, zorder=1); a.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    a.set_ylabel("Storage anomaly (km$^3$)"); a.set_xlim(2002, 2030.3); a.set_xticks(range(2004, 2027, 2))

a = ax[0]
a.plot(tyr, S["clim_usable"], color="#0072B2", ls=(0, (4, 2)), lw=1.4, zorder=3)
a.plot(tyr, S["gsfc_usable"], color="#5A5A5A", ls=(0, (1, 1.2)), lw=1.2, zorder=3)
a.plot(tyr, S["csr_usable"], color="#8C8C8C", lw=1.0, zorder=3)
a.plot(tyr, S["obs_usable"], color="#000000", lw=1.6, zorder=4)
end_labels(a, [(last_val(S["obs_usable"]), "Observed (GRACE JPL)", "#000000"),
               (last_val(S["csr_usable"]), "Observed (GRACE CSR)", "#8C8C8C"),
               (last_val(S["gsfc_usable"]), "Observed (GRACE GSFC)", "#5A5A5A"),
               (last_val(S["clim_usable"]), "Expected from climate", "#0072B2")], xend)
a.set_title("a   All usable land", loc="left", fontweight="bold")
a.text(np.mean(gap_span), a.get_ylim()[1], "GRACE/\nGRACE-FO\ngap", ha="center", va="top", fontsize=6.3, color="#777777")

a = ax[1]
for k in G4:
    a.plot(tyr, OBS4[k], color=COL[k], ls=LS[k], lw=1.5, zorder=4)
end_labels(a, [(last_val(OBS4[k]), LAB[k], COL[k]) for k in G4], xend)
a.set_title("b   Observed storage by land type and region (GRACE JPL)", loc="left", fontweight="bold")

a = ax[2]
for k in G4:
    a.plot(tyr, BEY4[k], color=COL[k], ls=LS[k], lw=1.5, zorder=4)
for j, k in enumerate(G4):                     # +-2 sigma normal model error of each class, drawn at the right edge
    x0 = 2026.85 + 0.22 * j
    a.plot([x0, x0], [-SIG4[k], SIG4[k]], color=COL[k], lw=2.2, alpha=0.55, solid_capstyle="butt", zorder=2,
           ls="-" if LS[k] == "-" else (0, (2, 1)))
end_labels(a, [(last_val(BEY4[k]), LAB[k], COL[k]) for k in G4], xend + 0.9, frac=0.10)   # wider gap: the two African lines end close together
a.set_title("c   Storage change beyond climate (observed minus out-of-sample expectation)", loc="left", fontweight="bold")
a.set_xlabel("Year")
fig.align_ylabels(ax)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"Fig1_global_land_water.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
plt.show()
print("Figure 1 numbers (km3, mean 2022-26 of the 12-month series' underlying monthly values, GPCP model):")
for k in G4:
    o = deseason(gsum_km3(OBS["JPL"], G4[k])); o[nogr] = np.nan
    b_ = o - ser(PL5, G4[k])
    print(f"   {LAB[k]:24s} observed {np.nanmean(o[late]):7.0f} | beyond climate {np.nanmean(b_[late]):7.0f} +- {SIG4[k]:5.0f}")
o_u = {g: ser(O, usable) for g, O in OBS.items()}
print("   usable land observed: " + ", ".join(f"{g} {np.nanmean(v[late]):.0f}" for g, v in o_u.items())
      + f" | expected {np.nanmean(ser(PL5, usable)[late]):.0f}")
print("Saved Fig1_global_land_water.pdf/.png in", FIG)
