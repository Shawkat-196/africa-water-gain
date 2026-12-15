"""Gradient-boosting expectations driven by CPC and GPCP rainfall: forward design with 22 and 16 features, leave-one-window-out with 3- and 10-year memory, African sub-regions and the rainfall change in three datasets (Table 1; the expectations behind Figs 1-3). The eight parts ran in one session and share variables.

Writes: q1_pred_train_pre2014.npy, q2_cpc_total_tas.npz, q3_pred_CPC16.npy, q3_pred_GPCP16.npy, q4_pred_LWO_GPCP.npy, q5_pred_LWO_GPCPlong.npy, q7_chirps_cells.npy
Run after: 10_grace_csr.py
"""
# -------------------- part 1 of 8 --------------------
# ===== did a climate-only model trained BEFORE 2014 foresee the post-2015 global land-water drop? =====
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt, warnings
from tqdm.auto import tqdm
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore", category=RuntimeWarning)

t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0
moy = t.month.values
Y   = np.asarray(YR, dtype=np.float32)
TRAIN_END = 2014.0
OUT = os.path.join(str(PROC), "q1_pred_train_pre2014.npy")
trm = np.asarray(tr3_c).astype(bool); dem = np.asarray(de3_c).astype(bool)

# ---------- 1) train on near-natural cells, months before 2014 only (skipped if already saved) ----------
if os.path.exists(OUT):
    PQ = np.load(OUT); print("Loaded saved prediction:", os.path.basename(OUT))
else:
    mi = np.where(tyr < TRAIN_END)[0]; Ymi = Y[mi]
    trc = np.where(trm)[0]; rng = np.random.default_rng(0); Xs, ys = [], []
    for k in tqdm(range(0, len(trc), 3000), desc="collect training rows"):
        cc = trc[k:k + 3000]
        Xc = np.asarray(XR[:, cc, :], dtype=np.float32)[mi]
        yc = Ymi[:, cc]
        Xc = Xc.reshape(-1, Xc.shape[-1]); yc = yc.reshape(-1)
        idx = np.where(np.isfinite(yc))[0]
        if len(idx):
            take = rng.choice(idx, size=int(0.45 * len(idx)), replace=False)
            Xs.append(Xc[take]); ys.append(yc[take])
        del Xc, yc
    Xtr, ytr = np.concatenate(Xs), np.concatenate(ys); del Xs, ys
    print(f"Training rows: {len(ytr):,} (near-natural cells, {t[mi[0]]:%Y-%m} to {t[mi[-1]]:%Y-%m})")
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=0)
    model.fit(Xtr, ytr); del Xtr, ytr
    PQ = np.full(Y.shape, np.nan, np.float32)
    for k in tqdm(range(0, ncell, 1500), desc="predict all cells, all months"):
        Xc = np.asarray(XR[:, k:k + 1500, :], dtype=np.float32)
        PQ[:, k:k + 1500] = model.predict(Xc.reshape(-1, Xc.shape[-1])).reshape(Xc.shape[0], -1)
        del Xc
    np.save(OUT, PQ); print("Saved", os.path.basename(OUT))

# ---------- 2) global land-water curves ----------
PR3 = np.asarray(np.load(os.path.join(str(PROC), "rw_pred_gbm_jpl_v3.npy"), mmap_mode="r"), dtype=np.float32)
Ycsr = np.asarray(np.load(os.path.join(str(PROC), "rw_target_grace_csr.npy"), mmap_mode="r"), dtype=np.float32)
GROUPS = {"all usable land": dem | trm, "near-natural land": trm, "managed/other land": (dem | trm) & ~trm}

def gseries(A, m):
    w = area_c[m].astype("float64"); X = A[:, m].astype("float64"); ok = np.isfinite(X)
    return np.nansum(X * w, 1) / np.maximum((ok * w).sum(1), 1e-12)
def deseason(y):
    y = y.copy(); base = tyr < TRAIN_END
    for mth in range(1, 13):
        s = (moy == mth); y[s] -= np.nanmean(y[s & base & np.isfinite(y)])
    return y

pre, post = (tyr >= 2003.0) & (tyr < TRAIN_END), (tyr >= 2015.5)
rows, curves = [], {}
for g, m in GROUPS.items():
    obs = gseries(Y, m); valid = np.isfinite(obs) & (np.abs(obs) > 0)
    obs[~valid] = np.nan
    pq  = gseries(PQ, m);  pq[~valid] = np.nan
    pr3 = gseries(PR3, m); pr3[~valid] = np.nan
    csr = gseries(Ycsr, m); csr[~valid] = np.nan
    o, q, r, c = deseason(obs), deseason(pq), deseason(pr3), deseason(csr)
    curves[g] = (o, q, r, c)
    A_km2 = float(area_c[m].sum())
    d_obs, d_q = np.nanmean(o[post]) - np.nanmean(o[pre]), np.nanmean(q[post]) - np.nanmean(q[pre])
    d_csr = np.nanmean(c[post]) - np.nanmean(c[pre])
    rows.append({"group": g, "area_Mkm2": A_km2 / 1e6,
                 "obs_drop_mm": d_obs, "obs_drop_km3": d_obs * A_km2 * 1e-6,
                 "CSR_drop_mm": d_csr,
                 "pre2014model_drop_mm": d_q,
                 "explained_%": 100 * d_q / d_obs if d_obs != 0 else np.nan,
                 "unexplained_mm": d_obs - d_q, "unexplained_km3": (d_obs - d_q) * A_km2 * 1e-6})
res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("\nChange in mean land water: 2015.5-2026.5 minus 2003-2013 (seasonal cycle removed)")
print("pre2014model = climate-only model that never saw any month after 2013")
print(res.round(2).to_string(index=False))

yrs = np.arange(2003, 2027); yv = t.year.values
o, q, r, c = curves["all usable land"]
ann = pd.DataFrame({"year": yrs,
    "observed_JPL": [np.nanmean(o[yv == y]) for y in yrs], "observed_CSR": [np.nanmean(c[yv == y]) for y in yrs],
    "pre2014_model": [np.nanmean(q[yv == y]) for y in yrs], "allyears_model_v3": [np.nanmean(r[yv == y]) for y in yrs]})
ann["obs_minus_pre2014model"] = ann.observed_JPL - ann.pre2014_model
print("\nAll usable land, annual means (mm):"); print(ann.round(2).to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(18, 4.8), sharey=False)
sm = lambda y: pd.Series(y).rolling(12, center=True, min_periods=8).mean().values
for a, (g, (o, q, r, c)) in zip(ax, curves.items()):
    a.plot(tyr, sm(o), "k", lw=2, label="observed GRACE (JPL)")
    a.plot(tyr, sm(c), color="grey", lw=1, ls="--", label="observed GRACE (CSR)")
    a.plot(tyr, sm(q), color="tab:orange", lw=2, label="climate-only model trained < 2014")
    a.axvspan(TRAIN_END, tyr[-1], color="tab:orange", alpha=0.06)
    a.axvline(TRAIN_END, color="tab:orange", ls=":"); a.axhline(0, color="grey", lw=0.5)
    a.set_title(g); a.set_ylabel("mm (12-month mean)")
ax[0].legend(fontsize=8, loc="lower left")
plt.tight_layout(); fig.savefig(os.path.join(str(INV), "q1_global_regime_test.png"), dpi=150); plt.show()
res.to_csv(os.path.join(str(INV), "q1_global_regime_test.csv"), index=False)
ann.to_csv(os.path.join(str(INV), "q1_global_annual.csv"), index=False)
print("Saved: q1_global_regime_test.csv/.png, q1_global_annual.csv")


# -------------------- part 2 of 8 --------------------
# ===== where is the post-2015 mismatch, and how much of the predicted drying is temperature? =====
# Early exploratory check. The temperature and rainfall contributions reported in the paper (Supplementary
# Table 14) come from 22_land_classes_drivers_wet_episodes.py. This part also writes q2_cpc_total_tas.npz,
# the CPC rainfall and temperature on the grid cells, which later scripts use.
import os, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt, warnings
from tqdm.auto import tqdm
warnings.filterwarnings("ignore", category=RuntimeWarning)
assert "PQ" in globals(), "Run Cell Q1 first"

MFILE = os.path.join(str(PROC), "q1_model_pre2014.joblib")
if "model" in globals():
    joblib.dump(model, MFILE)
elif os.path.exists(MFILE):
    model = joblib.load(MFILE)
else:
    raise RuntimeError("Model not in memory. Delete q1_pred_train_pre2014.npy and re-run Cell Q1, then this cell.")

NAMES = list(NAMES_RW)
T_FEATS = [NAMES.index(n) for n in ("tas", "Ta_3", "Ta_12")]
P_FEATS = [NAMES.index(n) for n in ("total", "gini", "gini_12m", "wet_days", "dry_days", "extreme_days",
                                    "rx1day", "Pa_3", "Pa_6", "Pa_12", "Pa_24", "Pa_36")]
iP, iT = NAMES.index("total"), NAMES.index("tas")
pre_m = tyr < TRAIN_END

# ---------- 1) what-if predictions (saved; loaded if they already exist) ----------
F_NT, F_NP = os.path.join(str(PROC), "q2_pred_noWarming.npy"), os.path.join(str(PROC), "q2_pred_noRainChange.npy")
F_PT = os.path.join(str(PROC), "q2_cpc_total_tas.npz")
if all(os.path.exists(f) for f in (F_NT, F_NP, F_PT)):
    P_noT, P_noP = np.load(F_NT), np.load(F_NP)
    z = np.load(F_PT); PT, TT = z["P"], z["T"]
    print("Loaded saved what-if predictions")
else:
    P_noT = np.full(Y.shape, np.nan, np.float32); P_noP = np.full(Y.shape, np.nan, np.float32)
    PT = np.full(Y.shape, np.nan, np.float32);    TT = np.full(Y.shape, np.nan, np.float32)
    def freeze(Xc, feats):
        X2 = Xc.copy()
        for mth in range(1, 13):
            sel = np.where(moy == mth)[0]; selp = np.where((moy == mth) & pre_m)[0]
            clim = np.nanmean(Xc[selp][:, :, feats], axis=0)            # cells x feats
            for j, f in enumerate(feats):
                X2[sel, :, f] = clim[:, j][None, :]
        return X2
    for k in tqdm(range(0, ncell, 1500), desc="what-if predictions"):
        Xc = np.array(XR[:, k:k + 1500, :], dtype=np.float32)
        nt, nc = Xc.shape[0], Xc.shape[1]
        PT[:, k:k + nc], TT[:, k:k + nc] = Xc[:, :, iP], Xc[:, :, iT]
        P_noT[:, k:k + nc] = model.predict(freeze(Xc, T_FEATS).reshape(-1, Xc.shape[-1])).reshape(nt, nc)
        P_noP[:, k:k + nc] = model.predict(freeze(Xc, P_FEATS).reshape(-1, Xc.shape[-1])).reshape(nt, nc)
        del Xc
    np.save(F_NT, P_noT); np.save(F_NP, P_noP); np.savez(F_PT, P=PT, T=TT)
    print("Saved what-if predictions")

# ---------- 2) per-cell change (post 2015.5-2026.5 minus 2003-2013), seasonal cycle removed ----------
obs_ok = np.isfinite(Y)
def cell_change(A, mask_obs=True):
    X = A.astype(np.float32).copy()
    if mask_obs: X[~obs_ok] = np.nan
    for mth in range(1, 13):
        sel = moy == mth
        X[sel] -= np.nanmean(X[sel & pre_m], axis=0)
    return np.nanmean(X[post], 0) - np.nanmean(X[pre], 0)
dO, dQ = cell_change(Y), cell_change(PQ)
dNT, dNP = cell_change(P_noT), cell_change(P_noP)
U = dO - dQ                                                    # not explained by climate (mm)
Pm_pre, Pm_post = np.nanmean(PT[pre], 0), np.nanmean(PT[post], 0)
dP_pct = 100 * (Pm_post - Pm_pre) / np.where(Pm_pre > 0, Pm_pre, np.nan)
dT = np.nanmean(TT[post], 0) - np.nanmean(TT[pre], 0)

# ---------- 3) regional breakdown ----------
la, lo = lat_c, lon_c
REG = np.select(
    [la >= 55, (lo < -30) & (la >= 12), (lo < -30) & (la < 12),
     (lo >= 35) & (lo < 63) & (la >= 12) & (la < 35), (lo >= -30) & (lo < 60) & (la >= 35),
     (lo >= -30) & (lo < 60) & (la < 35), (lo >= 110) & (la < -10), lo >= 60],
    ["Boreal >55N", "N & C America", "S America", "Middle East", "Europe", "Africa", "Australia/Oceania", "Asia"],
    default="Other")
usable = dem | trm
rows = []
for gname, gm in (("near-natural", trm), ("managed/other", usable & ~trm)):
    for r in list(pd.unique(REG[usable])) + ["GLOBAL"]:
        m = gm & ((REG == r) if r != "GLOBAL" else True)
        if m.sum() < 30: continue
        a = area_c[m].astype("float64"); km3 = lambda d: np.nansum(d[m] * a) * 1e-6
        wm = lambda d: np.nansum(d[m] * a) / np.nansum(a * np.isfinite(d[m]))
        rows.append(dict(group=gname, region=r, cells=int(m.sum()),
                         obs_km3=km3(dO), model_km3=km3(dQ), unexplained_km3=km3(U),
                         noWarming_model_km3=km3(dNT), noRainChange_model_km3=km3(dNP),
                         warming_part_km3=km3(dQ) - km3(dNT),
                         CPC_rain_change_pct=wm(dP_pct), CPC_temp_change_C=wm(dT)))
tab = pd.DataFrame(rows).sort_values(["group", "unexplained_km3"])
pd.set_option("display.width", 260)
print("Change 2015.5-2026.5 vs 2003-2013 (km3; + = wetter).  model = climate-only, trained < 2014")
print("warming_part = predicted change caused by temperature inputs (model minus no-warming model)")
print(tab.round(1).to_string(index=False))
tab.to_csv(os.path.join(str(INV), "q2_regional_breakdown.csv"), index=False)

# ---------- 4) maps ----------
fig, ax = plt.subplots(1, 3, figsize=(20, 5.2))
for a_, (ttl, m) in zip(ax[:2], (("near-natural land", trm), ("managed/other land", usable & ~trm))):
    sc = a_.scatter(lo[m], la[m], c=U[m], s=1.2, cmap="RdBu", vmin=-60, vmax=60)
    a_.set_title(f"Not explained by climate, {ttl} (mm)"); a_.set_xlim(-180, 180); a_.set_ylim(-60, 85)
    plt.colorbar(sc, ax=a_, shrink=0.8)
sc = ax[2].scatter(lo[usable], la[usable], c=dP_pct[usable], s=1.2, cmap="BrBG", vmin=-30, vmax=30)
ax[2].set_title("CPC rain change, post vs pre (%)"); ax[2].set_xlim(-180, 180); ax[2].set_ylim(-60, 85)
plt.colorbar(sc, ax=ax[2], shrink=0.8)
plt.tight_layout(); fig.savefig(os.path.join(str(INV), "q2_unexplained_maps.png"), dpi=300); plt.show()
np.savez(os.path.join(str(PROC), "q2_cell_changes.npz"), dO=dO, dQ=dQ, dNT=dNT, dNP=dNP, U=U, dP_pct=dP_pct, dT=dT)
print("Saved: q2_regional_breakdown.csv, q2_unexplained_maps.png, q2_cell_changes.npz")


# -------------------- part 3 of 8 --------------------
# ===== does the "wetter than climate" signal survive a second rainfall dataset (GPCP)? =====
import os, numpy as np, pandas as pd, xarray as xr, matplotlib.pyplot as plt, warnings
from tqdm.auto import tqdm
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore", category=RuntimeWarning)
assert "REG" in globals() and "PT" in globals(), "Run Cells Q1 and Q2 first (same session)"

# ---------- 1) GPCP on our 0.5-degree cells (nearest 2.5-degree box) ----------
GP_FILE = os.path.join(os.path.dirname(str(PROC)), "raw", "gpcp", "precip.mon.mean.nc")
ds = xr.open_dataset(GP_FILE, decode_times=False)          # time decoded manually below
tv = np.asarray(ds["time"].values, dtype="float64")
good = np.isfinite(tv) & (np.abs(tv) < 1e7)                # drop fill values (9.97e36)
gtime = pd.Timestamp("1800-01-01") + pd.to_timedelta(tv[good], unit="D")
G = np.asarray(ds["precip"].values, dtype=np.float32)[good]
G[(G < 0) | (G > 1e4)] = np.nan
glat, glon = ds["lat"].values, ds["lon"].values
ds.close()
print("GPCP months:", gtime[0].strftime("%Y-%m"), "to", gtime[-1].strftime("%Y-%m"),
      "| grid", G.shape, "| dropped fill time steps:", int((~good).sum()))
pos = pd.Index(gtime.strftime("%Y-%m")).get_indexer(t.strftime("%Y-%m"))
ii = np.abs(glat[None, :] - lat_c[:, None]).argmin(1)
jj = np.abs(glon[None, :] - (lon_c[:, None] % 360)).argmin(1)
PG = np.full(Y.shape, np.nan, np.float32); okm = pos >= 0
PG[okm] = G[pos[okm]][:, ii, jj]; del G
print("Our months missing in GPCP:", int((~okm).sum()))

# ---------- 2) identical feature recipe for both rain sources ----------
NAMES = list(NAMES_RW)
COMMON = [NAMES.index(n) for n in ("tas", "Ta_3", "Ta_12", "snowfall", "snow_6", "T_clim", "lat", "msin", "mcos")]
WIN = (3, 6, 12, 24, 36)
def rain_feats(Pc):                                   # months x cells -> months x cells x 7
    clim = np.stack([np.nanmean(Pc[(moy == m) & pre_m], 0) for m in range(1, 13)])
    anom = Pc - clim[moy - 1]
    out = [Pc] + [pd.DataFrame(anom).rolling(k, min_periods=1).mean().values.astype(np.float32) for k in WIN]
    out.append(np.broadcast_to(np.nanmean(clim, 0), Pc.shape).astype(np.float32))
    return np.stack(out, -1)
SRC = {"CPC": PT, "GPCP": PG}
F_OUT = {nm: os.path.join(str(PROC), f"q3_pred_{nm}16.npy") for nm in SRC}

if all(os.path.exists(f) for f in F_OUT.values()):
    preds = {nm: np.load(f) for nm, f in F_OUT.items()}; print("Loaded saved Q3 predictions")
else:
    mi = np.where(pre_m)[0]; Ymi = Y[mi]; rng = np.random.default_rng(0)
    Xs, ys = {nm: [] for nm in SRC}, []
    for k0 in tqdm(range(0, ncell, 3000), desc="build training rows"):
        k1 = min(k0 + 3000, ncell); tsel = np.where(trm[k0:k1])[0]
        if not len(tsel): continue
        C = np.array(XR[:, k0:k1, :], dtype=np.float32)[:, :, COMMON][mi][:, tsel]
        yc = Ymi[:, k0:k1][:, tsel].reshape(-1)
        idx = np.where(np.isfinite(yc))[0]
        take = rng.choice(idx, int(0.45 * len(idx)), replace=False)
        ys.append(yc[take])
        for nm, Pall in SRC.items():
            R = rain_feats(Pall[:, k0:k1])[mi][:, tsel]
            Xs[nm].append(np.concatenate([R, C], -1).reshape(-1, 7 + len(COMMON))[take])
        del C
    yall = np.concatenate(ys); print(f"Training rows: {len(yall):,} (same rows for both models)")
    models = {}
    for nm in tqdm(SRC, desc="train models"):
        models[nm] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                        min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(np.concatenate(Xs[nm]), yall)
    del Xs, ys, yall
    preds = {nm: np.full(Y.shape, np.nan, np.float32) for nm in SRC}
    for k0 in tqdm(range(0, ncell, 1500), desc="predict all cells"):
        k1 = min(k0 + 1500, ncell)
        C = np.array(XR[:, k0:k1, :], dtype=np.float32)[:, :, COMMON]
        for nm, Pall in SRC.items():
            X = np.concatenate([rain_feats(Pall[:, k0:k1]), C], -1)
            preds[nm][:, k0:k1] = models[nm].predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[0], -1)
        del C
    for nm, f in F_OUT.items(): np.save(f, preds[nm])
    print("Saved Q3 predictions")

# ---------- 3) same regional table as Q2, for both rain sources ----------
dC, dG = cell_change(preds["CPC"]), cell_change(preds["GPCP"])
rows = []
for gname, gm in (("near-natural", trm), ("managed/other", usable & ~trm)):
    for r in list(pd.unique(REG[usable])) + ["GLOBAL"]:
        m = gm & ((REG == r) if r != "GLOBAL" else True)
        if m.sum() < 30: continue
        a = area_c[m].astype("float64"); km3 = lambda d: np.nansum(d[m] * a) * 1e-6
        rch = lambda P: 100 * (np.nansum(np.nanmean(P[post][:, m], 0) * a) / np.nansum(np.nanmean(P[pre][:, m], 0) * a) - 1)
        rows.append(dict(group=gname, region=r, obs_km3=km3(dO),
                         CPCmodel_km3=km3(dC), CPC_unexpl_km3=km3(dO - dC),
                         GPCPmodel_km3=km3(dG), GPCP_unexpl_km3=km3(dO - dG),
                         rain_change_CPC_pct=rch(PT), rain_change_GPCP_pct=rch(PG)))
tab3 = pd.DataFrame(rows).sort_values(["group", "GPCP_unexpl_km3"])
pd.set_option("display.width", 260)
print("\nChange 2015.5-2026.5 vs 2003-2013 (km3).  Two identical models, trained < 2014, differing ONLY in rain source")
print(tab3.round(1).to_string(index=False))
tab3.to_csv(os.path.join(str(INV), "q3_cpc_vs_gpcp.csv"), index=False)

# ---------- 4) global curves ----------
def gcurve(A, m):
    s = gseries(A, m); s[~np.isfinite(gseries(Y, m))] = np.nan; return deseason(s)
sm = lambda y: pd.Series(y).rolling(12, center=True, min_periods=8).mean().values
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
for a_, (g, m) in zip(ax, GROUPS.items()):
    a_.plot(tyr, sm(gcurve(Y, m)), "k", lw=2, label="observed GRACE (JPL)")
    a_.plot(tyr, sm(gcurve(preds["CPC"], m)), color="tab:orange", lw=1.8, label="model with CPC rain")
    a_.plot(tyr, sm(gcurve(preds["GPCP"], m)), color="tab:blue", lw=1.8, label="model with GPCP rain")
    a_.axvline(TRAIN_END, color="grey", ls=":"); a_.axhline(0, color="grey", lw=0.5)
    a_.set_title(g); a_.set_ylabel("mm (12-month mean)")
ax[0].legend(fontsize=8, loc="lower left")
plt.tight_layout(); fig.savefig(os.path.join(str(INV), "q3_cpc_vs_gpcp.png"), dpi=300); plt.show()
print("Saved: q3_cpc_vs_gpcp.csv/.png")


# -------------------- part 4 of 8 --------------------
# ===== recent shift, slow trend, or model error?  leave-one-window-out test (GPCP rain) =====
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt, warnings
from tqdm.auto import tqdm
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore", category=RuntimeWarning)
assert "PG" in globals() and "rain_feats" in globals(), "Run Cells Q1, Q2, Q3 first (same session)"

WINDOWS = [(2002.0, 2006.0), (2006.0, 2010.0), (2010.0, 2014.0), (2014.0, 2018.0), (2018.0, 2022.0), (2022.0, 2026.8)]
WLAB = [f"{int(a)}-{int(np.ceil(b)) - 1}" for a, b in WINDOWS]
wid = np.full(len(tyr), -1)
for k, (a, b) in enumerate(WINDOWS): wid[(tyr >= a) & (tyr < b)] = k
F_LWO = os.path.join(str(PROC), "q4_pred_LWO_GPCP.npy")

if os.path.exists(F_LWO):
    PL = np.load(F_LWO); print("Loaded saved leave-window-out predictions")
else:
    rng = np.random.default_rng(1); Xs, ys, ws = [], [], []
    for k0 in tqdm(range(0, ncell, 3000), desc="build training rows (all years)"):
        k1 = min(k0 + 3000, ncell); tsel = np.where(trm[k0:k1])[0]
        if not len(tsel): continue
        C = np.array(XR[:, k0:k1, :], dtype=np.float32)[:, :, COMMON][:, tsel]
        X = np.concatenate([rain_feats(PG[:, k0:k1])[:, tsel], C], -1)
        yf = Y[:, k0:k1][:, tsel].reshape(-1)
        wf = np.broadcast_to(wid[:, None], (len(tyr), len(tsel))).reshape(-1)
        idx = np.where(np.isfinite(yf))[0]; take = rng.choice(idx, int(0.35 * len(idx)), replace=False)
        Xs.append(X.reshape(-1, X.shape[-1])[take]); ys.append(yf[take]); ws.append(wf[take])
        del C, X
    Xall, yall, wall = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws); del Xs, ys, ws
    print(f"Training rows: {len(yall):,}")
    models = []
    for k in tqdm(range(len(WINDOWS)), desc="train 6 leave-window-out models"):
        sel = wall != k
        models.append(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                      min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(Xall[sel], yall[sel]))
    del Xall, yall, wall
    PL = np.full(Y.shape, np.nan, np.float32)
    for k0 in tqdm(range(0, ncell, 1500), desc="predict each window with the model that never saw it"):
        k1 = min(k0 + 1500, ncell)
        C = np.array(XR[:, k0:k1, :], dtype=np.float32)[:, :, COMMON]
        X = np.concatenate([rain_feats(PG[:, k0:k1]), C], -1)
        for k in range(len(WINDOWS)):
            mm = np.where(wid == k)[0]
            if len(mm):
                PL[mm, k0:k1] = models[k].predict(X[mm].reshape(-1, X.shape[-1])).reshape(len(mm), -1)
        del C, X
    np.save(F_LWO, PL); print("Saved", os.path.basename(F_LWO))

# ---------- residual = observed minus out-of-sample prediction ----------
RES = Y - PL
SETS = {"near-natural GLOBAL": trm, "managed GLOBAL": usable & ~trm}
for r in ["Africa", "S America", "Australia/Oceania", "Asia", "N & C America", "Middle East", "Boreal >55N", "Europe"]:
    SETS[f"nat {r}"] = trm & (REG == r)
series, rows = {}, []
for nm, m in SETS.items():
    s = deseason(gseries(RES, m)); series[nm] = s
    A = float(area_c[m].sum())
    row = {"set": nm}
    for k, lab in enumerate(WLAB):
        row[lab] = np.nanmean(s[wid == k]) * A * 1e-6          # km3
    ok = np.isfinite(s)
    row["trend_km3_per_yr"] = np.polyfit(tyr[ok], s[ok], 1)[0] * A * 1e-6
    rows.append(row)
tab4 = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("\nMean residual (observed minus out-of-sample prediction) in each 4-year window, km3  (+ = wetter than climate explains)")
print(tab4.round(0).to_string(index=False))
tab4.to_csv(os.path.join(str(INV), "q4_leave_window_out.csv"), index=False)

sm = lambda y: pd.Series(y).rolling(12, center=True, min_periods=8).mean().values
fig, ax = plt.subplots(1, 2, figsize=(18, 5))
for nm, c in (("near-natural GLOBAL", "tab:green"), ("managed GLOBAL", "tab:red")):
    ax[0].plot(tyr, sm(series[nm]), color=c, lw=2, label=nm)
for k, (a, b) in enumerate(WINDOWS):
    ax[0].axvspan(a, b, color="grey", alpha=0.06 if k % 2 else 0.0)
ax[0].axhline(0, color="k", lw=0.5); ax[0].set_ylabel("mm (12-month mean)")
ax[0].set_title("Observed minus out-of-sample prediction (shaded = alternate test windows)"); ax[0].legend()
for nm in [n for n in SETS if n.startswith("nat ")]:
    A = float(area_c[SETS[nm]].sum())
    ax[1].plot(tyr, sm(series[nm]) * A * 1e-6, lw=1.6, label=nm.replace("nat ", ""))
ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylabel("km3 (12-month mean)")
ax[1].set_title("Near-natural land by region"); ax[1].legend(fontsize=8, ncol=2)
plt.tight_layout(); fig.savefig(os.path.join(str(INV), "q4_leave_window_out.png"), dpi=150); plt.show()
print("Saved: q4_leave_window_out.csv/.png")


# -------------------- part 5 of 8 --------------------
# ===== does long rain memory (5- and 10-year) close the gap?  leave-one-window-out, GPCP 1979-2026 =====
import os, numpy as np, pandas as pd, xarray as xr, matplotlib.pyplot as plt, warnings
from tqdm.auto import tqdm
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore", category=RuntimeWarning)
assert "PL" in globals() and "WINDOWS" in globals(), "Run Cells Q1-Q4 first (same session)"

# ---------- 1) full GPCP record on our cells ----------
ds = xr.open_dataset(GP_FILE, decode_times=False)
tv = np.asarray(ds["time"].values, dtype="float64"); good = np.isfinite(tv) & (np.abs(tv) < 1e7)
gtime = pd.Timestamp("1800-01-01") + pd.to_timedelta(tv[good], unit="D")
G = np.asarray(ds["precip"].values, dtype=np.float32)[good]; G[(G < 0) | (G > 1e4)] = np.nan
ds.close()
GF = G[:, ii, jj]; del G                                   # all GPCP months x our cells
gmoy = gtime.month.values
base = (gtime.year >= 1981) & (gtime.year <= 2010)
tpos = pd.Index(gtime.strftime("%Y-%m")).get_indexer(t.strftime("%Y-%m"))
print("GPCP full record:", gtime[0].strftime("%Y-%m"), "to", gtime[-1].strftime("%Y-%m"), "| cells", GF.shape[1])
WINL = (3, 6, 12, 24, 36, 60, 120)

def rain_feats_long(Pf):                                   # full months x cells -> our months x cells x 9
    clim = np.stack([np.nanmean(Pf[(gmoy == m) & base], 0) for m in range(1, 13)])
    anom = Pf - clim[gmoy - 1]
    feats = [Pf] + [pd.DataFrame(anom).rolling(k, min_periods=k).mean().values.astype(np.float32) for k in WINL]
    feats.append(np.broadcast_to(np.nanmean(clim, 0), Pf.shape).astype(np.float32))
    Fa = np.stack(feats, -1)
    out = np.full((len(tyr), Pf.shape[1], Fa.shape[-1]), np.nan, np.float32)
    ok = tpos >= 0; out[ok] = Fa[tpos[ok]]
    return out

# ---------- 2) same leave-one-window-out test as Q4, with long memory ----------
F_LWO5 = os.path.join(str(PROC), "q5_pred_LWO_GPCPlong.npy")
if os.path.exists(F_LWO5):
    PL5 = np.load(F_LWO5); print("Loaded saved Q5 predictions")
else:
    rng = np.random.default_rng(1); Xs, ys, ws = [], [], []
    for k0 in tqdm(range(0, ncell, 3000), desc="build training rows (long memory)"):
        k1 = min(k0 + 3000, ncell); tsel = np.where(trm[k0:k1])[0]
        if not len(tsel): continue
        C = np.array(XR[:, k0:k1, :], dtype=np.float32)[:, :, COMMON][:, tsel]
        X = np.concatenate([rain_feats_long(GF[:, k0:k1])[:, tsel], C], -1)
        yf = Y[:, k0:k1][:, tsel].reshape(-1)
        wf = np.broadcast_to(wid[:, None], (len(tyr), len(tsel))).reshape(-1)
        idx = np.where(np.isfinite(yf))[0]; take = rng.choice(idx, int(0.35 * len(idx)), replace=False)
        Xs.append(X.reshape(-1, X.shape[-1])[take]); ys.append(yf[take]); ws.append(wf[take])
        del C, X
    Xall, yall, wall = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws); del Xs, ys, ws
    print(f"Training rows: {len(yall):,} | features: {Xall.shape[1]}")
    models5 = []
    for k in tqdm(range(len(WINDOWS)), desc="train 6 leave-window-out models"):
        sel = wall != k
        models5.append(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                       min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(Xall[sel], yall[sel]))
    del Xall, yall, wall
    PL5 = np.full(Y.shape, np.nan, np.float32)
    for k0 in tqdm(range(0, ncell, 1500), desc="predict each window with the model that never saw it"):
        k1 = min(k0 + 1500, ncell)
        C = np.array(XR[:, k0:k1, :], dtype=np.float32)[:, :, COMMON]
        X = np.concatenate([rain_feats_long(GF[:, k0:k1]), C], -1)
        for k in range(len(WINDOWS)):
            mm = np.where(wid == k)[0]
            if len(mm):
                PL5[mm, k0:k1] = models5[k].predict(X[mm].reshape(-1, X.shape[-1])).reshape(len(mm), -1)
        del C, X
    np.save(F_LWO5, PL5); print("Saved", os.path.basename(F_LWO5))

# ---------- 3) compare Q4 (36-month memory) with Q5 (10-year memory) ----------
RES5 = Y - PL5
rows, series5 = [], {}
for nm, m in SETS.items():
    A = float(area_c[m].sum())
    s4, s5 = series[nm], deseason(gseries(RES5, m)); series5[nm] = s5
    row = {"set": nm}
    for k, lab in enumerate(WLAB):
        row[f"Q5 {lab}"] = np.nanmean(s5[wid == k]) * A * 1e-6
    ok = np.isfinite(s5)
    row["Q5 trend/yr"] = np.polyfit(tyr[ok], s5[ok], 1)[0] * A * 1e-6
    row["Q4 2022-26"] = np.nanmean(s4[wid == len(WINDOWS) - 1]) * A * 1e-6
    ok4 = np.isfinite(s4); row["Q4 trend/yr"] = np.polyfit(tyr[ok4], s4[ok4], 1)[0] * A * 1e-6
    rows.append(row)
tab5 = pd.DataFrame(rows)
pd.set_option("display.width", 260)
print("\nResidual (observed minus out-of-sample prediction), km3.  Q5 = with 5- and 10-year rain memory")
print(tab5.round(0).to_string(index=False))
tab5.to_csv(os.path.join(str(INV), "q5_long_memory_LWO.csv"), index=False)

sm = lambda y: pd.Series(y).rolling(12, center=True, min_periods=8).mean().values
fig, ax = plt.subplots(1, 2, figsize=(18, 5))
for nm, c in (("near-natural GLOBAL", "tab:green"), ("managed GLOBAL", "tab:red")):
    ax[0].plot(tyr, sm(series[nm]), color=c, lw=1.2, ls="--", label=f"{nm} (Q4, 3-yr memory)")
    ax[0].plot(tyr, sm(series5[nm]), color=c, lw=2.2, label=f"{nm} (Q5, 10-yr memory)")
ax[0].axhline(0, color="k", lw=0.5); ax[0].set_ylabel("mm (12-month mean)"); ax[0].legend(fontsize=8)
ax[0].set_title("Observed minus out-of-sample prediction")
for nm in [n for n in SETS if n.startswith("nat ")]:
    A = float(area_c[SETS[nm]].sum())
    ax[1].plot(tyr, sm(series5[nm]) * A * 1e-6, lw=1.6, label=nm.replace("nat ", ""))
ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylabel("km3 (12-month mean)")
ax[1].set_title("Near-natural land by region (Q5, 10-year memory)"); ax[1].legend(fontsize=8, ncol=2)
plt.tight_layout(); fig.savefig(os.path.join(str(INV), "q5_long_memory_LWO.png"), dpi=150); plt.show()
print("Saved: q5_long_memory_LWO.csv/.png")


# -------------------- part 6 of 8 --------------------
# ===== where in Africa is the excess, and is it near the big lakes? =====
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.patches as mpatches, warnings
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore", category=RuntimeWarning)
assert "PL5" in globals(), "Run Cells Q1-Q5 first (same session)"

early, late = (tyr >= 2002.0) & (tyr < 2014.0), wid == len(WINDOWS) - 1
def excess_mm(obs):                               # per-cell: late minus early of (obs - prediction), seasonal cycle removed
    R = (np.asarray(obs, dtype=np.float32) - PL5)
    for mth in range(1, 13):
        s = moy == mth; R[s] -= np.nanmean(R[s], axis=0, keepdims=True)
    return np.nanmean(R[late], 0) - np.nanmean(R[early], 0)
E_jpl, E_csr = excess_mm(Y), excess_mm(Ycsr)
dObs = np.nanmean(Y[late], 0) - np.nanmean(Y[early], 0)
rain_pct = lambda P, m, a: 100 * (np.nansum(np.nanmean(P[late][:, m], 0) * a) / np.nansum(np.nanmean(P[early][:, m], 0) * a) - 1)

# ---------- 1) African sub-regions (lat_min, lat_max, lon_min, lon_max) ----------
AFR = {
    "East African lakes":    (-12.0,  4.0,  28.0, 38.0),
    "Sudd & White Nile":     (  4.0, 12.0,  26.0, 35.0),
    "Ethiopia & Horn":       (  4.0, 15.0,  35.0, 52.0),
    "Congo basin":           ( -8.0,  4.0,  12.0, 28.0),
    "West Africa & Sahel":   (  4.0, 20.0, -18.0, 26.0),
    "Southern Africa":       (-35.0,-12.0,  10.0, 41.0),
    "Sahara":                ( 20.0, 35.0, -18.0, 35.0),
}
SUB = np.full(ncell, "", dtype=object)
for nm, (a0, a1, o0, o1) in AFR.items():
    sel = (SUB == "") & (lat_c >= a0) & (lat_c < a1) & (lon_c >= o0) & (lon_c < o1)
    SUB[sel] = nm
rows = []
for nm in list(AFR) + ["ALL AFRICA (boxes)"]:
    for gname, gm in (("near-natural", trm), ("all usable", usable)):
        m = gm & ((SUB == nm) if nm in AFR else (SUB != ""))
        if m.sum() < 20: continue
        a = area_c[m].astype("float64")
        rows.append(dict(subregion=nm, group=gname, cells=int(m.sum()),
                         obs_change_km3=np.nansum(dObs[m] * a) * 1e-6,
                         excess_JPL_km3=np.nansum(E_jpl[m] * a) * 1e-6,
                         excess_CSR_km3=np.nansum(E_csr[m] * a) * 1e-6,
                         excess_JPL_mm=np.nansum(E_jpl[m] * a) / a.sum(),
                         rain_CPC_pct=rain_pct(PT, m, a), rain_GPCP_pct=rain_pct(PG, m, a)))
tab6 = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("Excess = (observed - climate model with 10-yr memory), 2022-26 minus 2002-13.  + = wetter than climate explains")
print(tab6.round(1).to_string(index=False))

# ---------- 2) lake-leakage test: excess vs distance to nearest excluded big lake ----------
mk = load_npz_safe(os.path.join(str(PROC), "rw_masks_v3.npz"))
print("\nMask keys:", list(mk.keys()))
lk = next(k for k in mk if "lake" in k.lower())
lake_cells = np.where(np.asarray(mk[lk]).astype(bool))[0]
print(f"Using '{lk}' as the excluded-lake zone: {len(lake_cells)} cells")
def xyz(la, lo):
    la, lo = np.radians(la), np.radians(lo)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
d_km = cKDTree(xyz(lat_c[lake_cells], lon_c[lake_cells])).query(xyz(lat_c, lon_c))[0] * 6371.0
bins, labs = [0, 300, 600, 1000, 1e9], ["<300 km", "300-600 km", "600-1000 km", ">1000 km"]
rows = []
for scope, sm_ in (("Africa near-natural", trm & (SUB != "")), ("World near-natural", trm)):
    for lab, lo_, hi_ in zip(labs, bins[:-1], bins[1:]):
        m = sm_ & (d_km >= lo_) & (d_km < hi_)
        a = area_c[m].astype("float64")
        rows.append(dict(scope=scope, distance_to_big_lake=lab, cells=int(m.sum()),
                         excess_km3=np.nansum(E_jpl[m] * a) * 1e-6,
                         excess_mm=np.nansum(E_jpl[m] * a) / max(a.sum(), 1)))
tabL = pd.DataFrame(rows)
print("\nExcess by distance to nearest excluded big lake (JPL)")
print(tabL.round(1).to_string(index=False))
tab6.to_csv(os.path.join(str(INV), "q6_africa_subregions.csv"), index=False)
tabL.to_csv(os.path.join(str(INV), "q6_lake_distance.csv"), index=False)

# ---------- 3) map of Africa ----------
fig, ax = plt.subplots(1, 2, figsize=(16, 7))
mA = usable & (lat_c > -36) & (lat_c < 38) & (lon_c > -20) & (lon_c < 55)
for a_, (vals, ttl) in zip(ax, ((E_jpl, "Excess vs climate model (JPL), mm"), (dObs, "Observed GRACE change, mm"))):
    sc = a_.scatter(lon_c[mA], lat_c[mA], c=vals[mA], s=6, marker="s", cmap="RdBu", vmin=-80, vmax=80)
    a_.scatter(lon_c[lake_cells], lat_c[lake_cells], s=4, c="k", marker="s", alpha=0.25)
    for nm, (a0, a1, o0, o1) in AFR.items():
        a_.add_patch(mpatches.Rectangle((o0, a0), o1 - o0, a1 - a0, fill=False, lw=1, ec="purple"))
        a_.text(o0 + 0.5, a1 - 2, nm, fontsize=7, color="purple")
    a_.set_xlim(-20, 55); a_.set_ylim(-36, 38); a_.set_title(ttl + "  (grey = excluded big lakes)")
    plt.colorbar(sc, ax=a_, shrink=0.8)
plt.tight_layout(); fig.savefig(os.path.join(str(INV), "q6_africa_map.png"), dpi=150); plt.show()
print("Saved: q6_africa_subregions.csv, q6_lake_distance.csv, q6_africa_map.png")


# -------------------- part 7 of 8 --------------------
# ===== corrected lake/wetland-distance test + split of the West Africa & Sahel band =====
import numpy as np, pandas as pd, os
from scipy.spatial import cKDTree

WATER = {  # name: (lat, lon)  main African lakes, reservoirs and wetlands
    "Victoria": (-1.0, 33.0), "Tanganyika": (-6.0, 29.5), "Malawi": (-12.0, 34.5), "Turkana": (3.5, 36.0),
    "Albert": (1.7, 30.9), "Kyoga": (1.5, 33.0), "Mweru": (-9.0, 28.7), "Bangweulu": (-11.1, 29.8),
    "Chad": (13.0, 14.5), "Volta": (7.5, -0.5), "Kainji": (10.4, 4.6), "Kariba": (-17.0, 28.0),
    "Cahora Bassa": (-15.6, 32.0), "Nasser": (22.5, 32.0), "Tana": (12.0, 37.3), "GERD": (11.2, 35.1),
    "Sudd": (7.5, 30.5), "Inner Niger Delta": (15.0, -4.0),
}
def xyz(la, lo):
    la, lo = np.radians(la), np.radians(lo)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
wl = np.array(list(WATER.values()))
d_w = cKDTree(xyz(wl[:, 0], wl[:, 1])).query(xyz(lat_c, lon_c))[0] * 6371.0
inAfr = (SUB != "") & usable
bins, labs = [0, 300, 600, 1000, 1e9], ["<300 km", "300-600 km", "600-1000 km", ">1000 km"]
rows = []
for lab, lo_, hi_ in zip(labs, bins[:-1], bins[1:]):
    m = inAfr & (d_w >= lo_) & (d_w < hi_); a = area_c[m].astype("float64")
    rows.append(dict(distance_to_lake_or_wetland=lab, cells=int(m.sum()), area_Mkm2=a.sum() / 1e6,
                     excess_JPL_km3=np.nansum(E_jpl[m] * a) * 1e-6, excess_CSR_km3=np.nansum(E_csr[m] * a) * 1e-6,
                     excess_mm=np.nansum(E_jpl[m] * a) / max(a.sum(), 1)))
tabW = pd.DataFrame(rows)
print("Africa (all usable land): excess vs distance to the nearest major lake / reservoir / wetland")
print(tabW.round(1).to_string(index=False))

BOX = {  # (lat_min, lat_max, lon_min, lon_max)
    "Sahel proper 12-18N":        (12.0, 18.0, -18.0, 26.0),
    "Guinea coast 4-12N":         ( 4.0, 12.0, -18.0, 26.0),
    "  Lake Chad basin":          (10.0, 16.0,  12.0, 18.0),
    "  Inner Niger Delta":        (13.0, 17.0,  -6.0, -2.0),
    "  Sahel W (Senegal-Mali)":   (12.0, 18.0, -18.0, -2.0),
    "  Sahel C (Niger-N Nigeria)":(12.0, 18.0,  -2.0, 12.0),
}
rows = []
for nm, (a0, a1, o0, o1) in BOX.items():
    m = usable & (lat_c >= a0) & (lat_c < a1) & (lon_c >= o0) & (lon_c < o1)
    a = area_c[m].astype("float64")
    rows.append(dict(box=nm, cells=int(m.sum()), obs_change_km3=np.nansum(dObs[m] * a) * 1e-6,
                     excess_JPL_km3=np.nansum(E_jpl[m] * a) * 1e-6, excess_CSR_km3=np.nansum(E_csr[m] * a) * 1e-6,
                     excess_mm=np.nansum(E_jpl[m] * a) / max(a.sum(), 1),
                     near_natural_share=float(trm[m].mean()),
                     rain_CPC_pct=rain_pct(PT, m, a), rain_GPCP_pct=rain_pct(PG, m, a)))
tabS = pd.DataFrame(rows)
print("\nWest Africa & Sahel split (all usable land)")
print(tabS.round(2).to_string(index=False))
tabW.to_csv(os.path.join(str(INV), "q6b_water_distance.csv"), index=False)
tabS.to_csv(os.path.join(str(INV), "q6b_sahel_split.csv"), index=False)
print("Saved: q6b_water_distance.csv, q6b_sahel_split.csv")


# -------------------- part 8 of 8 --------------------
# ===== CHIRPS monthly rain -> our 0.5-degree cells (resumable, retries bad reads) =====
import os, time, numpy as np, pandas as pd, xarray as xr, netCDF4, warnings
from tqdm.auto import tqdm
warnings.filterwarnings("ignore", category=RuntimeWarning)
assert "rain_pct" in globals() and "SUB" in globals(), "Run Cells Q1-Q6 first (same session)"

CH_FILE = os.path.join(os.path.dirname(str(PROC)), "raw", "chirps", "chirps-v2.0.monthly.nc")
print(f"File size: {os.path.getsize(CH_FILE)/1e9:.2f} GB")
ds = xr.open_dataset(CH_FILE, decode_times=False)                 # metadata only
vname = "precip" if "precip" in ds.data_vars else list(ds.data_vars)[0]
latn = "latitude" if "latitude" in ds.coords else "lat"
lonn = "longitude" if "longitude" in ds.coords else "lon"
units = ds["time"].attrs.get("units", "")
ref = pd.Timestamp(units.split("since")[1].strip().split(" ")[0])
step = "D" if units.split("since")[0].strip().lower().startswith("day") else "h"
ctime = ref + pd.to_timedelta(np.asarray(ds["time"].values, dtype="float64"), unit=step)
cmon = ctime.strftime("%Y-%m")
lat = ds[latn].values; lon = ds[lonn].values
ds.close()
print("CHIRPS months:", cmon[0], "to", cmon[-1], f"({len(cmon)})")

flip = lat[0] > lat[-1]
if flip: lat = lat[::-1]
f = int(round(0.5 / abs(lat[1] - lat[0])))
nlat, nlon = len(lat), len(lon)
clat = lat[: nlat // f * f].reshape(-1, f).mean(1); clon = lon[: nlon // f * f].reshape(-1, f).mean(1)
lonc_n = ((lon_c + 180) % 360) - 180 if clon.min() < 0 else lon_c % 360
row = np.rint((lat_c - clat[0]) / 0.5).astype(int); col = np.rint((lonc_n - clon[0]) / 0.5).astype(int)
ok = (row >= 0) & (row < len(clat)) & (col >= 0) & (col < len(clon))
ok[ok] &= (np.abs(clat[row[ok]] - lat_c[ok]) < 0.01) & (np.abs(clon[col[ok]] - lonc_n[ok]) < 0.01)
print(f"Block size {f}x{f} -> 0.5 deg | our cells covered by CHIRPS: {ok.sum()} of {ncell}")

OUTC = os.path.join(str(PROC), "q7_chirps_cells.npy"); DONE = OUTC.replace(".npy", "_done.txt")
BAD  = OUTC.replace(".npy", "_skipped_months.txt")
nT = len(cmon)
if os.path.exists(OUTC):
    CH = np.load(OUTC, mmap_mode="r+")
else:
    CH = np.lib.format.open_memmap(OUTC, mode="w+", dtype=np.float32, shape=(nT, ncell)); CH[:] = np.nan
start = int(open(DONE).read()) if os.path.exists(DONE) else 0
skipped = open(BAD).read().split() if os.path.exists(BAD) else []
print(f"Resuming at month {start} of {nT}")

def open_var():
    nc = netCDF4.Dataset(CH_FILE); v = nc.variables[vname]; v.set_auto_mask(True)
    return nc, v
def read_month(i, tries=5):
    global nc, v
    for k in range(tries):
        try:
            return np.ma.filled(v[i, :, :].astype(np.float32), np.nan)
        except (RuntimeError, OSError):
            try: nc.close()
            except Exception: pass
            time.sleep(3); nc, v = open_var()
    return None

if start < nT:
    nc, v = open_var()
    for i in tqdm(range(start, nT), initial=start, total=nT, desc="CHIRPS months"):
        a = read_month(i)
        if a is None:
            skipped.append(cmon[i]); open(BAD, "w").write(" ".join(skipped))
            CH[i] = np.nan
        else:
            if flip: a = a[::-1]
            a = a[: nlat // f * f, : nlon // f * f]
            a[(a < 0) | (a > 1e4)] = np.nan
            c = np.nanmean(a.reshape(nlat // f, f, nlon // f, f), axis=(1, 3))
            vv = np.full(ncell, np.nan, np.float32); vv[ok] = c[row[ok], col[ok]]
            CH[i] = vv
        if i % 12 == 11 or i == nT - 1:
            CH.flush(); open(DONE, "w").write(str(i + 1))
    nc.close()
else:
    print("All CHIRPS months already converted - loaded from file")
np.save(OUTC.replace(".npy", "_months.npy"), np.asarray(cmon, dtype="U7"))
print("Skipped (unreadable) months:", skipped if skipped else "none")

# ---------- CHIRPS on our months + 3-dataset rain comparison for Africa ----------
pos_c = pd.Index(cmon).get_indexer(t.strftime("%Y-%m"))
PC = np.full(Y.shape, np.nan, np.float32); okc = pos_c >= 0
PC[okc] = np.asarray(CH)[pos_c[okc]]
print("Our months missing in CHIRPS:", int((~okc).sum()))
rows = []
for nm in list(AFR) + ["ALL AFRICA (boxes)"]:
    m = usable & ((SUB == nm) if nm in AFR else (SUB != ""))
    a = area_c[m].astype("float64")
    rows.append(dict(subregion=nm, excess_JPL_km3=np.nansum(E_jpl[m] * a) * 1e-6,
                     rain_CPC_pct=rain_pct(PT, m, a), rain_GPCP_pct=rain_pct(PG, m, a), rain_CHIRPS_pct=rain_pct(PC, m, a)))
tab7 = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print("\nRain change 2022-26 vs 2002-13 (%), three datasets, all usable land")
print(tab7.round(1).to_string(index=False))
tab7.to_csv(os.path.join(str(INV), "q7a_rain_three_datasets.csv"), index=False)
print("Saved: q7_chirps_cells.npy (+ _months.npy) and q7a_rain_three_datasets.csv")
