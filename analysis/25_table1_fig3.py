"""Table 1 and Figure 3: the African gain under eight model configurations and three GRACE solutions, and when it appeared.

Eight configurations (gradient boosting and LSTM; forward and leave-one-window-out designs; CPC, GPCP and CHIRPS
rainfall) with GRACE JPL, CSR and GSFC; panel b shows the leave-one-window-out window residuals; panel c the
rainfall change in three datasets.
Writes: Table1_africa_robustness.csv, Fig3_windows.csv, Fig3_robustness.pdf/.png
Run after: 11_grace_gsfc.py, 12_gbm_cpc_gpcp.py, 13_gbm_chirps.py, 15_lstm_leave_one_window_out.py, 16_lstm_forward.py
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
import os, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, warnings
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
warnings.filterwarnings("ignore", category=RuntimeWarning)
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
trm = np.asarray(tr3_c).astype(bool); usable = np.asarray(de3_c).astype(bool) | trm
FIG = str(FIG); os.makedirs(FIG, exist_ok=True)
early, late = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0
WINDOWS = [(2002.0, 2006.0), (2006.0, 2010.0), (2010.0, 2014.0), (2014.0, 2018.0), (2018.0, 2022.0), (2022.0, 2026.8)]
WLAB = ["2002\u201305", "2006\u201309", "2010\u201313", "2014\u201317", "2018\u201321", "2022\u201326"]
wid = np.full(len(tyr), -1)
for k, (a0, b0) in enumerate(WINDOWS): wid[(tyr >= a0) & (tyr < b0)] = k

# ---------- 1) Africa, all usable land (same rule and cells as before) ----------
_la, _lo = np.asarray(lat_c), ((np.asarray(lon_c) + 180) % 360) - 180
afr = (_lo >= -30) & (_lo < 60) & (_la < 35) & ~((_lo >= 35) & (_lo < 63) & (_la >= 12) & (_la < 35))
idx = np.where(usable & afr)[0]; aw = np.asarray(area_c)[idx].astype("float64")
assert np.array_equal(idx, AFRICA_IDX), "Africa cells differ from the definition in common.py"   # the LSTM files use these cells
OBS = {"JPL":  np.asarray(np.asarray(YR)[:, idx], dtype=np.float32),
       "CSR":  np.asarray(np.load(os.path.join(str(PROC), "rw_target_grace_csr.npy"), mmap_mode="r")[:, idx], dtype=np.float32),
       "GSFC": np.asarray(np.load(os.path.join(str(PROC), "rw_target_grace_gsfc.npy"), mmap_mode="r")[:, idx], dtype=np.float32)}
print(f"Africa: {len(idx)} usable cells, {aw.sum() / 1e6:.1f} million km2")

def series_km3(obsA, PA):                         # residual per cell, seasonal cycle removed, summed over Africa
    R = obsA - PA
    for mth in range(1, 13):
        s = moy == mth; R[s] -= np.nanmean(R[s], axis=0, keepdims=True)
    X = R.astype("float64"); ok = np.isfinite(X)
    s = np.nansum(X * aw, 1) / np.maximum((ok * aw).sum(1), 1e-12) * aw.sum() * 1e-6
    s[ok.sum(1) == 0] = np.nan
    return s

# ---------- 2) every configuration (order and labels as in Table 1 / Figure 3) ----------
RUNS = [("Gradient boosting, CPC, with daily rain statistics", "CPC",    "GB",   "forward", "q1_pred_train_pre2014.npy",       False, None),
        ("Gradient boosting, CPC",                             "CPC",    "GB",   "forward", "q3_pred_CPC16.npy",               False, None),
        ("Gradient boosting, GPCP",                            "GPCP",   "GB",   "forward", "q3_pred_GPCP16.npy",              False, None),
        ("LSTM, GPCP, 10-year sequence",                       "GPCP",   "LSTM", "forward", "f1t_pred_forward_LSTM_africa.npy", True,  None),
        ("Gradient boosting, GPCP, 3-year memory",             "GPCP",   "GB",   "lwo",     "q4_pred_LWO_GPCP.npy",            False, "Q4"),
        ("Gradient boosting, GPCP, 10-year memory",            "GPCP",   "GB",   "lwo",     "q5_pred_LWO_GPCPlong.npy",        False, "Q5"),
        ("Gradient boosting, CHIRPS, 10-year memory",          "CHIRPS", "GB",   "lwo",     "q7_pred_LWO_CHIRPS.npy",          False, "Q7"),
        ("LSTM, GPCP, 10-year sequence",                       "GPCP",   "LSTM", "lwo",     "l3t_pred_LWO_LSTM_africa.npy",     True,  None)]
TESTS, WIN = [], {}
for label, rain, family, design, fn, afr_only, key in RUNS:
    PA = np.load(os.path.join(str(PROC), fn)) if afr_only else np.load(os.path.join(str(PROC), fn), mmap_mode="r")[:, idx]
    PA = np.asarray(PA, dtype=np.float32)
    rec = dict(label=label, rain=rain, family=family, design=design, two_sigma=np.nan)
    for g, O in OBS.items():
        s = series_km3(O, PA)
        rec[g] = np.nanmean(s[late]) - np.nanmean(s[early])
        if g == "JPL":
            if design == "lwo":
                z = pd.Series(s).rolling(12, center=True, min_periods=6).mean().values
                rec["two_sigma"] = 2 * np.nanstd(z[early])
            if key:
                WIN[key] = np.array([np.nanmean(s[wid == k]) - np.nanmean(s[early]) for k in range(len(WINDOWS))])
    rec["JPL_per_error"] = rec["JPL"] / rec["two_sigma"] if np.isfinite(rec["two_sigma"]) else np.nan
    TESTS.append(rec)
tab = pd.DataFrame(TESTS)
pd.set_option("display.width", 250)
print("Table 1: storage change beyond climate in Africa, 2022-26 minus 2002-13 (km3)")
print(tab[["label", "design", "JPL", "CSR", "GSFC", "two_sigma", "JPL_per_error"]].round(1).to_string(index=False))
allv = tab[["JPL", "CSR", "GSFC"]].values
print(f"\nRange of all {np.isfinite(allv).sum()} estimates: {np.nanmin(allv):.0f} to {np.nanmax(allv):.0f} km3")
print(f"GSFC column: {tab.GSFC.min():.0f} to {tab.GSFC.max():.0f} km3")
tab.to_csv(os.path.join(FIG, "Table1_africa_robustness.csv"), index=False)
# Observed African storage change and the expected change of each configuration (Results: "Observed African storage rose by
# 1,606 km3 (JPL), whereas seven of the eight expectations declined ..."). Same per-cell seasonal-cycle removal as Table 1.
zero = np.zeros_like(OBS["JPL"])
obs_chg = {g: (lambda s: np.nanmean(s[late]) - np.nanmean(s[early]))(series_km3(O, zero)) for g, O in OBS.items()}
print("\nObserved African storage change, 2022-26 minus 2002-13 (km3): " + ", ".join(f"{g} {v:.0f}" for g, v in obs_chg.items()))
print("Expected change of each configuration (km3, JPL observed minus beyond-climate):")
for r in TESTS:
    print(f"   {r['label']:52s} {r['design']:8s} {obs_chg['JPL'] - r['JPL']:7.0f}")

win = pd.DataFrame({"window": WLAB, **WIN}); win.to_csv(os.path.join(FIG, "Fig3_windows.csv"), index=False)
print("\nWindow residuals relative to 2002-13, GRACE JPL (km3), Fig. 3b:")
print(win.round(0).to_string(index=False))
band_q5 = float(tab.loc[tab.label.str.endswith("GPCP, 10-year memory"), "two_sigma"].iloc[0])
RAIN = {"CPC": 7.1, "GPCP": -4.7, "CHIRPS": 0.3}      # Africa rain change (%), computed in 26_supp_fig1_rain_change.py

# ---------- 3) figure ----------
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "axes.unicode_minus": True})
COL = {"CPC": ("#CC79A7", "#6E2F57"), "GPCP": ("#0072B2", "#0B3D63"), "CHIRPS": ("#E69F00", "#7A5200")}
fig = plt.figure(figsize=(7.2, 7.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 0.9], width_ratios=[1.0, 0.55], hspace=0.70, wspace=0.45)

# (a) every configuration: JPL filled (top), CSR open (middle), GSFC half-filled (bottom), the legend order
a = fig.add_subplot(gs[0, :])
n = len(TESTS); n_fwd = sum(r["design"] == "forward" for r in TESTS)
for i, r in enumerate(TESTS):
    y = n - 1 - i
    if np.isfinite(r["two_sigma"]):
        a.add_patch(mpl.patches.Rectangle((-r["two_sigma"], y - 0.40), 2 * r["two_sigma"], 0.80, color="#E6E6E6", lw=0, zorder=0))
    fc, ec = COL[r["rain"]]; mk = "s" if r["family"] == "LSTM" else "o"
    a.plot(r["JPL"], y + 0.22, ls="none", marker=mk, ms=4.8, mfc=fc, mec=ec, mew=0.9, zorder=3)
    a.plot(r["GSFC"], y - 0.22, ls="none", marker=mk, ms=4.8, mfc=fc, markerfacecoloralt="white", fillstyle="left",
           mec=ec, mew=0.9, zorder=3)
    a.plot(r["CSR"], y, ls="none", marker=mk, ms=4.8, mfc="white", mec=fc, mew=1.1, zorder=3)
a.axhline(n - n_fwd - 0.5, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)))
a.text(1.01, n - n_fwd / 2 - 0.5, "Trained on\n2002\u20132013,\npredicting\nforward", transform=a.get_yaxis_transform(),
       ha="left", va="center", fontsize=6.6, color="#555555")
a.text(1.01, (n - n_fwd) / 2 - 0.5, "Leave-one-\nwindow-out\n(each period\npredicted by\na model that\nnever saw it)",
       transform=a.get_yaxis_transform(), ha="left", va="center", fontsize=6.6, color="#555555")
a.set_yticks(range(n)); a.set_yticklabels([r["label"] for r in TESTS][::-1]); a.set_ylim(-0.6, n - 0.4)
a.axvline(0, color="#9A9A9A", lw=0.6, zorder=1); a.grid(axis="x", color="#EDEDED", lw=0.5, zorder=0)
a.set_xlim(-700, max(2400, np.nanmax(allv) + 150))
a.set_xlabel("Storage change beyond climate in Africa, 2022\u20132026 minus 2002\u20132013 (km\u00b3)")   # no mathtext, so the en dashes stay en dashes
a.set_title("a   The African gain under eight model configurations and three GRACE solutions", loc="left", fontweight="bold")

def mk_(m, fill, half=False):
    if half:
        return Line2D([], [], ls="none", marker=m, ms=5.5, mfc="black", markerfacecoloralt="white", fillstyle="left", mec="black", mew=1.0)
    return Line2D([], [], ls="none", marker=m, ms=5.5, mfc=fill, mec="black", mew=1.0)
groups = [("Rainfall data", [Patch(facecolor=COL[k][0], edgecolor=COL[k][1], lw=0.8) for k in ("CPC", "GPCP", "CHIRPS")],
           ["CPC", "GPCP", "CHIRPS"]),
          ("GRACE solution", [(mk_("o", "black"), mk_("s", "black")), (mk_("o", "white"), mk_("s", "white")),
                              (mk_("o", None, True), mk_("s", None, True))], ["JPL", "CSR", "GSFC"]),   # same order as Fig. 2c
          ("Uncertainty", [Patch(color="#E6E6E6")], ["\u00b12\u03c3 normal model error"])]
for (title, h, l), x0 in zip(groups, [0.06, 0.38, 0.68]):
    lg = a.legend(h, l, title=title, loc="upper left", bbox_to_anchor=(x0, -0.2), fontsize=6.5, title_fontsize=6.8,
                  handletextpad=0.5, labelspacing=0.35, handlelength=2.2 if title == "GRACE solution" else 1.2,
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})
    lg.get_title().set_fontweight("bold"); lg._legend_box.align = "left"; a.add_artist(lg)

# (b) timing of the residual (GRACE JPL), unchanged
b = fig.add_subplot(gs[1, 0])
x = np.arange(len(WLAB)); w = 0.26
b.axhspan(-band_q5, band_q5, color="#E6E6E6", lw=0, zorder=0)
for j, (key, rain, filled, lab) in enumerate([("Q4", "GPCP", False, "GPCP, 3-year memory"),
                                              ("Q5", "GPCP", True, "GPCP, 10-year memory"),
                                              ("Q7", "CHIRPS", True, "CHIRPS, 10-year memory")]):
    fc, ec = COL[rain]
    b.bar(x + (j - 1) * w, win[key].values, width=w - 0.03, color=fc if filled else "white",
          edgecolor=ec if filled else fc, lw=0.9, label=lab, zorder=3)
b.axhline(0, color="#9A9A9A", lw=0.6, zorder=2)
b.set_xticks(x); b.set_xticklabels(WLAB); b.grid(axis="y", color="#EDEDED", lw=0.5, zorder=0)
b.set_ylabel("Beyond climate (km\u00b3)"); b.set_xlabel("Test window (GRACE JPL)")
b.set_title("b   When the gain appeared", loc="left", fontweight="bold")
b.legend(loc="upper left", fontsize=6.5, handlelength=1.2)

# (c) rainfall change, unchanged
c = fig.add_subplot(gs[1, 1])
names = ["CPC", "GPCP", "CHIRPS"]; vals = [RAIN[k] for k in names]
c.barh(range(3), vals, height=0.55, color=[COL[k][0] for k in names], edgecolor=[COL[k][1] for k in names], lw=0.8, zorder=3)
for i, v in enumerate(vals):
    c.text(v + (0.6 if v >= 0 else -0.6), i, f"{v:+.1f}%".replace("-", "\u2212"), va="center",
           ha="left" if v >= 0 else "right", fontsize=7, color="#222222")
c.axvline(0, color="#9A9A9A", lw=0.6); c.set_yticks(range(3)); c.set_yticklabels(names); c.invert_yaxis()
c.set_xlim(-12, 12); c.grid(axis="x", color="#EDEDED", lw=0.5, zorder=0)
c.set_xlabel("Africa rain, 2022\u20132026 vs 2002\u20132013 (%)")
c.set_title("c   Rainfall change", loc="left", fontweight="bold")

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"Fig3_robustness.{ext}"), dpi=600 if ext == "png" else None,
                bbox_inches="tight", facecolor="white")
plt.show()
print("Saved Fig3_robustness.pdf/.png, Table1_africa_robustness.csv, Fig3_windows.csv in", FIG)
