"""Figure 2: maps of storage change beyond climate and the world regions (region definitions of Supplementary Table 2).

Panel c shows GRACE JPL (filled), CSR (open) and GSFC (half-filled) for the GPCP- and CHIRPS-driven models.
Writes: Fig2_maps_beyond_climate.pdf/.png, Fig2_world_regions.csv
Run after: 11_grace_gsfc.py, 12_gbm_cpc_gpcp.py, 13_gbm_chirps.py (no training)
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
# ===== Figure 2 with GRACE GSFC added to panel c (no training) =====
import os, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.patheffects as pe, warnings
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
warnings.filterwarnings("ignore", category=RuntimeWarning)
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
Y    = np.asarray(YR, dtype=np.float32)
Ycsr = np.load(os.path.join(str(PROC), "rw_target_grace_csr.npy"), mmap_mode="r")
PL5  = np.load(os.path.join(str(PROC), "q5_pred_LWO_GPCPlong.npy"), mmap_mode="r")
trm = np.asarray(tr3_c).astype(bool); usable = np.asarray(de3_c).astype(bool) | trm
PL7 = np.load(os.path.join(str(PROC), "q7_pred_LWO_CHIRPS.npy"), mmap_mode="r")
cov = np.isfinite(np.asarray(PL7[-12:])).any(axis=0)
FIG = str(FIG); os.makedirs(FIG, exist_ok=True)
early, late = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0

# ---------- 1) residual helpers ----------
def resid_cells(obs, P):                      # per-cell residual, seasonal cycle removed
    R = np.asarray(obs, dtype=np.float32) - np.asarray(P, dtype=np.float32)
    for mth in range(1, 13):
        s = moy == mth; R[s] -= np.nanmean(R[s], axis=0, keepdims=True)
    return R
Ygs = np.load(os.path.join(str(PROC), "rw_target_grace_gsfc.npy"), mmap_mode="r")      # saved by 11_grace_gsfc.py
RES = {"GPCP_JPL": resid_cells(Y, PL5), "GPCP_CSR": resid_cells(Ycsr, PL5), "GPCP_GSFC": resid_cells(Ygs, PL5),
       "CHIRPS_JPL": resid_cells(Y, PL7), "CHIRPS_CSR": resid_cells(Ycsr, PL7), "CHIRPS_GSFC": resid_cells(Ygs, PL7)}
E = {k: np.nanmean(R[late], 0) - np.nanmean(R[early], 0) for k, R in RES.items()}
def region_stats(m):                          # km3 excess for each estimate + 2-sigma normal error (GPCP_JPL)
    a = area_c[m].astype("float64"); out = {}
    for k, R in RES.items():
        X = R[:, m].astype("float64"); ok = np.isfinite(X)
        if ok.sum() == 0 or (ok.any(0).sum() < 0.8 * m.sum()): out[k] = np.nan; continue
        s = np.nansum(X * a, 1) / np.maximum((ok * a).sum(1), 1e-12) * a.sum() * 1e-6
        s[ok.sum(1) == 0] = np.nan
        out[k] = np.nanmean(s[late]) - np.nanmean(s[early])
        if k == "GPCP_JPL":
            z = pd.Series(s).rolling(12, center=True, min_periods=6).mean().values
            out["two_sigma"] = 2 * np.nanstd(z[early])
    return out

# ---------- 3) world regions and African sub-regions ----------
la, lo = lat_c, ((lon_c + 180) % 360) - 180
REG = np.select(
    [la >= 55, (lo < -30) & (la >= 12), (lo < -30) & (la < 12),
     (lo >= 35) & (lo < 63) & (la >= 12) & (la < 35), (lo >= -30) & (lo < 60) & (la >= 35),
     (lo >= -30) & (lo < 60) & (la < 35), (lo >= 110) & (la < -10), lo >= 60],
    ["Boreal (>55\u00b0N)", "North & Central America", "South America", "Middle East", "Europe & western Russia",
     "Africa", "Australia & Oceania", "South, East & Southeast Asia"], default="")
AFR = {"East African lakes": (-12.0, 4.0, 28.0, 38.0), "Sudd & White Nile": (4.0, 12.0, 26.0, 35.0),
       "Ethiopia & Horn": (4.0, 15.0, 35.0, 52.0), "Congo basin": (-8.0, 4.0, 12.0, 28.0),
       "West Africa & Sahel": (4.0, 20.0, -18.0, 26.0), "Southern Africa": (-35.0, -12.0, 10.0, 41.0),
       "Sahara": (20.0, 35.0, -18.0, 35.0)}
SUB = np.full(ncell, "", dtype=object)
for nm, (a0, a1, o0, o1) in AFR.items():
    SUB[(SUB == "") & (la >= a0) & (la < a1) & (lo >= o0) & (lo < o1)] = nm
KEYS = ["GPCP_JPL", "GPCP_CSR", "GPCP_GSFC", "CHIRPS_JPL", "CHIRPS_CSR", "CHIRPS_GSFC"]
reg_rows = [dict(region=r, **region_stats(usable & (REG == r))) for r in pd.unique(REG[usable]) if r]

# ---------- 4) style + helpers ----------
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
LONE = np.linspace(-180, 180, 721); LATE = np.linspace(-90, 90, 361)
LEV = [-150, -100, -60, -30, -10, 10, 30, 60, 100, 150]
def to_grid(v):
    Gd = np.full((360, 720), np.nan)
    iy = np.clip(((la + 90) / 0.5).astype(int), 0, 359); ix = np.clip(((lo + 180) / 0.5).astype(int), 0, 719)
    Gd[iy, ix] = v; return Gd
def cmap_norm():
    base = plt.get_cmap("BrBG", 256); n = len(LEV) + 1
    cols = [base(x) for x in np.linspace(0.06, 0.94, n)]; cols[n // 2] = (0.93, 0.93, 0.93, 1.0)
    cm = ListedColormap(cols[1:-1]); cm.set_under(cols[0]); cm.set_over(cols[-1])
    return cm, BoundaryNorm(LEV, cm.N)
def draw_map(ax, val, show, extent):
    cm, nm = cmap_norm()
    ax.pcolormesh(LONE, LATE, to_grid(np.ones(ncell)), cmap=ListedColormap(["#C8C8C8"]), shading="flat", rasterized=True)
    mesh = ax.pcolormesh(LONE, LATE, to_grid(np.where(show, val, np.nan)), cmap=cm, norm=nm, shading="flat", rasterized=True)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3]); ax.set_aspect("equal")
    for s in ax.spines.values(): s.set_linewidth(0.5); s.set_color("#888888")
    return mesh
deg = lambda v, pos, neg: f"{abs(v)}\u00b0{pos if v > 0 else (neg if v < 0 else '')}"
STY = {"GPCP_JPL": dict(marker="o", mfc="#0072B2", mec="#0B3D63", label="GPCP model, JPL"),
       "GPCP_CSR": dict(marker="o", mfc="white", mec="#0072B2", label="GPCP model, CSR"),
       "CHIRPS_JPL": dict(marker="s", mfc="#E69F00", mec="#7A5200", label="CHIRPS model, JPL"),
       "CHIRPS_CSR": dict(marker="s", mfc="white", mec="#B87D00", label="CHIRPS model, CSR")}
# GSFC = half-filled marker (left half coloured), so fill still tells the GRACE solution
STY["GPCP_GSFC"] = dict(marker="o", mfc="#0072B2", mfcalt="white", fillstyle="left", mec="#0B3D63", label="GPCP model, GSFC")
STY["CHIRPS_GSFC"] = dict(marker="s", mfc="#E69F00", mfcalt="white", fillstyle="left", mec="#7A5200", label="CHIRPS model, GSFC")
def mk_kw(k):                                   # matplotlib keyword names for one style entry
    d = {x: y for x, y in STY[k].items() if x != "label"}
    if "mfcalt" in d: d["markerfacecoloralt"] = d.pop("mfcalt")
    return d
OFF = dict(zip(KEYS, [-0.30, -0.18, -0.06, 0.06, 0.18, 0.30]))
def dot_panel(ax, rows, title, legend=True):
    rows = sorted(rows, key=lambda r: np.nanmean([r[k] for k in KEYS]))
    for i, r in enumerate(rows):
        if np.isfinite(r.get("two_sigma", np.nan)):
            ax.add_patch(mpl.patches.Rectangle((-r["two_sigma"], i - 0.42), 2 * r["two_sigma"], 0.84,
                                               color="#E6E6E6", lw=0, zorder=0))
        for k in KEYS:
            if np.isfinite(r[k]):
                ax.plot(r[k], i + OFF[k], ls="none", ms=4.0, mew=0.9, zorder=3, **mk_kw(k))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r["region"] for r in rows]); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.axvline(0, color="#9A9A9A", lw=0.6, zorder=1); ax.grid(axis="x", color="#EDEDED", lw=0.5, zorder=0)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xlabel("Storage change beyond climate (km$^3$)"); ax.set_title(title, loc="left", fontweight="bold")
    if legend:
        order = ["GPCP_JPL", "GPCP_CSR", "GPCP_GSFC", None, "CHIRPS_JPL", "CHIRPS_CSR", "CHIRPS_GSFC"]
        h = [mpl.patches.Patch(color="#E6E6E6") if k is None else Line2D([], [], ls="none", ms=4.2, mew=0.9, **mk_kw(k)) for k in order]
        l = ["\u00b12\u03c3 normal model error" if k is None else STY[k]["label"] for k in order]
        ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.42, -0.16), ncol=2, fontsize=6.5, handletextpad=0.3, columnspacing=0.9)

# ---------- 5) Figure 2 ----------
fig = plt.figure(figsize=(7.2, 7.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.0, 0.82], hspace=0.62, wspace=0.70)
a = fig.add_subplot(gs[0, :])
mesh = draw_map(a, E["GPCP_JPL"], usable, (-180, 180, -58, 84))
a.set_xticks(range(-150, 181, 50)); a.set_xticklabels([deg(x, "E", "W") for x in range(-150, 181, 50)])
a.set_yticks([-40, -20, 0, 20, 40, 60, 80]); a.set_yticklabels([deg(y, "N", "S") for y in [-40, -20, 0, 20, 40, 60, 80]])
a.add_patch(mpl.patches.Rectangle((-20, -36), 75, 74, fill=False, lw=0.8, ec="#333333", ls=(0, (3, 2))))
a.set_title("a   Storage change beyond climate, 2022\u20132026 minus 2002\u20132013 (GPCP-driven model, GRACE JPL)", loc="left", fontweight="bold")
ca = a.inset_axes([0.2, -0.20, 0.6, 0.035])
cb = fig.colorbar(mesh, cax=ca, orientation="horizontal", extend="both", ticks=LEV)
cb.set_label("Storage change beyond climate (mm)", fontsize=6.8)   # colours and grey cells are explained in the legend
cb.outline.set_linewidth(0.4); ca.tick_params(labelsize=7, length=2)

b = fig.add_subplot(gs[1, 0])
draw_map(b, E["CHIRPS_JPL"], usable & cov, (-20, 55, -36, 38))
b.set_xticks([-15, 0, 15, 30, 45]); b.set_xticklabels([deg(x, "E", "W") for x in [-15, 0, 15, 30, 45]])
b.set_yticks([-30, -15, 0, 15, 30]); b.set_yticklabels([deg(y, "N", "S") for y in [-30, -15, 0, 15, 30]])
WATER = {"L. Chad": (13.0, 14.5, 7, 6, "left"), "Inner Niger Delta": (15.0, -4.0, -4, 9, "left"),
         "Sudd": (7.5, 30.5, 7, 6, "left"), "L. Volta": (7.5, -0.5, 6, -9, "left"),
         "L. Victoria": (-1.0, 33.0, 8, 0, "left"), "L. Tanganyika": (-6.0, 29.5, -8, -6, "right"),
         "L. Malawi": (-12.0, 34.5, 8, -3, "left")}
for nm, (lat0, lon0, dx, dy, ha) in WATER.items():
    b.plot(lon0, lat0, marker="o", ms=4.6, mfc="white", mec="#1A1A1A", mew=1.0, zorder=6)
    b.annotate(nm, (lon0, lat0), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color="#1A1A1A", ha=ha,
               va="center", zorder=7, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
b.set_title("b   Africa (CHIRPS-driven model, GRACE JPL)", loc="left", fontweight="bold")

c = fig.add_subplot(gs[1, 1])
dot_panel(c, reg_rows, "c   World regions (all usable land)")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"Fig2_maps_beyond_climate.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
plt.show()

cols = ["region"] + KEYS + ["two_sigma"]
tabR = pd.DataFrame(reg_rows)[cols]; tabR["signal_to_noise"] = tabR["GPCP_JPL"].abs() / tabR["two_sigma"]
print("World regions: storage change beyond climate, 2022-26 minus 2002-13 (km3); two_sigma = normal model error")
print(tabR.sort_values("GPCP_JPL", ascending=False).round(1).to_string(index=False))
tabR.to_csv(os.path.join(FIG, "Fig2_world_regions.csv"), index=False)
print("Saved Fig2_maps_beyond_climate.pdf/.png and Fig2_world_regions.csv in", FIG)
