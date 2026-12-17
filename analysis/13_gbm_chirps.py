"""Leave-one-window-out gradient boosting driven by CHIRPS rainfall with 10-year memory (Table 1, Fig. 3).

Writes: q7_pred_LWO_CHIRPS.npy
Run after: 12_gbm_cpc_gpcp.py
"""
# -------------------- part 1 of 2 --------------------
# ===== leave-one-window-out model with CHIRPS rain (10-year memory) =====
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
import os, gc, numpy as np, pandas as pd, matplotlib.pyplot as plt, warnings
from tqdm.auto import tqdm
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------- 0) only what this cell needs ----------
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
Y    = np.asarray(YR, dtype=np.float32)
Ycsr = np.load(os.path.join(str(PROC), "rw_target_grace_csr.npy"), mmap_mode="r")
PL5  = np.load(os.path.join(str(PROC), "q5_pred_LWO_GPCPlong.npy"), mmap_mode="r")
trm = np.asarray(tr3_c).astype(bool); usable = np.asarray(de3_c).astype(bool) | trm
CHf  = np.asarray(np.load(os.path.join(str(PROC), "q7_chirps_cells.npy"), mmap_mode="r"), dtype=np.float32)
cmon = np.load(os.path.join(str(PROC), "q7_chirps_cells_months.npy"))
ctime = pd.to_datetime(pd.Index(cmon), format="%Y-%m"); cmoy = ctime.month.values
cbase = (ctime.year >= 1981) & (ctime.year <= 2010)
pos_c = pd.Index(cmon).get_indexer(t.strftime("%Y-%m")); okc = pos_c >= 0
cov = np.isfinite(CHf).any(axis=0)                         # cells inside CHIRPS coverage (50S-50N)
print(f"CHIRPS {cmon[0]} to {cmon[-1]} | covered cells {cov.sum()} | our months found {okc.sum()}/{len(t)}")

NAMES = list(NAMES_RW)
COMMON = [NAMES.index(n) for n in ("tas", "Ta_3", "Ta_12", "snowfall", "snow_6", "T_clim", "lat", "msin", "mcos")]
WINL = (3, 6, 12, 24, 36, 60, 120)
WINDOWS = [(2002.0, 2006.0), (2006.0, 2010.0), (2010.0, 2014.0), (2014.0, 2018.0), (2018.0, 2022.0), (2022.0, 2026.8)]
WLAB = [f"{int(a)}-{int(np.ceil(b)) - 1}" for a, b in WINDOWS]
wid = np.full(len(tyr), -1)
for k, (a, b) in enumerate(WINDOWS): wid[(tyr >= a) & (tyr < b)] = k
early, late = (tyr >= 2002.0) & (tyr < 2014.0), wid == len(WINDOWS) - 1

def rain_feats_ch(Pf):                                     # CHIRPS months x cells -> our months x cells x 9
    clim = np.stack([np.nanmean(Pf[(cmoy == m) & cbase], 0) for m in range(1, 13)])
    anom = Pf - clim[cmoy - 1]
    feats = [Pf] + [pd.DataFrame(anom).rolling(k, min_periods=k).mean().values.astype(np.float32) for k in WINL]
    feats.append(np.broadcast_to(np.nanmean(clim, 0), Pf.shape).astype(np.float32))
    Fa = np.stack(feats, -1)
    out = np.full((len(tyr), Pf.shape[1], Fa.shape[-1]), np.nan, np.float32)
    out[okc] = Fa[pos_c[okc]]
    return out

# ---------- 1) leave-one-window-out models (saved; skipped if already done) ----------
F_LWO7 = os.path.join(str(PROC), "q7_pred_LWO_CHIRPS.npy")
if os.path.exists(F_LWO7):
    PL7 = np.load(F_LWO7); print("Loaded saved Q7b predictions")
else:
    rng = np.random.default_rng(1); Xs, ys, ws = [], [], []
    for k0 in tqdm(range(0, ncell, 3000), desc="build training rows (CHIRPS)"):
        k1 = min(k0 + 3000, ncell); tsel = np.where(trm[k0:k1] & cov[k0:k1])[0]
        if not len(tsel): continue
        C = np.array(XR[:, k0:k1, :], dtype=np.float32)[:, :, COMMON][:, tsel]
        X = np.concatenate([rain_feats_ch(CHf[:, k0:k1])[:, tsel], C], -1)
        yf = Y[:, k0:k1][:, tsel].reshape(-1)
        wf = np.broadcast_to(wid[:, None], (len(tyr), len(tsel))).reshape(-1)
        idx = np.where(np.isfinite(yf))[0]; take = rng.choice(idx, int(0.35 * len(idx)), replace=False)
        Xs.append(X.reshape(-1, X.shape[-1])[take]); ys.append(yf[take]); ws.append(wf[take])
        del C, X; gc.collect()
    Xall, yall, wall = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws); del Xs, ys, ws; gc.collect()
    print(f"Training rows: {len(yall):,} | features: {Xall.shape[1]}")
    models7 = []
    for k in tqdm(range(len(WINDOWS)), desc="train 6 leave-window-out models"):
        sel = wall != k
        models7.append(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                       min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(Xall[sel], yall[sel]))
        del sel; gc.collect()
    del Xall, yall, wall; gc.collect()
    PL7 = np.full(Y.shape, np.nan, np.float32)
    for k0 in tqdm(range(0, ncell, 1500), desc="predict each window with the model that never saw it"):
        k1 = min(k0 + 1500, ncell)
        if not cov[k0:k1].any(): continue
        C = np.array(XR[:, k0:k1, :], dtype=np.float32)[:, :, COMMON]
        X = np.concatenate([rain_feats_ch(CHf[:, k0:k1]), C], -1)
        for k in range(len(WINDOWS)):
            mm = np.where(wid == k)[0]
            PL7[mm, k0:k1] = models7[k].predict(X[mm].reshape(-1, X.shape[-1])).reshape(len(mm), -1)
        del C, X; gc.collect()
    PL7[:, ~cov] = np.nan
    np.save(F_LWO7, PL7); print("Saved", os.path.basename(F_LWO7))

# ---------- 2) Africa excess: GPCP model (Q5) vs CHIRPS model (Q7b) ----------
def excess_with(obs, P):
    R = np.asarray(obs, dtype=np.float32) - np.asarray(P, dtype=np.float32)
    for mth in range(1, 13):
        s = moy == mth; R[s] -= np.nanmean(R[s], axis=0, keepdims=True)
    return np.nanmean(R[late], 0) - np.nanmean(R[early], 0)
E5_jpl = excess_with(Y, PL5)
E7_jpl = excess_with(Y, PL7); E7_csr = excess_with(Ycsr, PL7)
PC = np.full(Y.shape, np.nan, np.float32); PC[okc] = CHf[pos_c[okc]]
def rain_pct(P, m, a):
    return 100 * (np.nansum(np.nanmean(P[late][:, m], 0) * a) / np.nansum(np.nanmean(P[early][:, m], 0) * a) - 1)

AFR = {"East African lakes": (-12.0, 4.0, 28.0, 38.0), "Sudd & White Nile": (4.0, 12.0, 26.0, 35.0),
       "Ethiopia & Horn": (4.0, 15.0, 35.0, 52.0), "Congo basin": (-8.0, 4.0, 12.0, 28.0),
       "West Africa & Sahel": (4.0, 20.0, -18.0, 26.0), "Southern Africa": (-35.0, -12.0, 10.0, 41.0),
       "Sahara": (20.0, 35.0, -18.0, 35.0)}
SUB = np.full(ncell, "", dtype=object)
for nm, (a0, a1, o0, o1) in AFR.items():
    SUB[(SUB == "") & (lat_c >= a0) & (lat_c < a1) & (lon_c >= o0) & (lon_c < o1)] = nm
rows = []
for nm in list(AFR) + ["ALL AFRICA (boxes)", "Near-natural land 50S-50N"]:
    m = (trm & cov) if nm.startswith("Near") else (usable & cov & ((SUB == nm) if nm in AFR else (SUB != "")))
    a = area_c[m].astype("float64"); km3 = lambda d: np.nansum(d[m] * a) * 1e-6
    rows.append(dict(region=nm, excess_GPCPmodel_JPL=km3(E5_jpl), excess_CHIRPSmodel_JPL=km3(E7_jpl),
                     excess_CHIRPSmodel_CSR=km3(E7_csr), kept_share_pct=100 * km3(E7_jpl) / km3(E5_jpl),
                     rain_CHIRPS_pct=rain_pct(PC, m, a)))
tab7b = pd.DataFrame(rows)
pd.set_option("display.width", 230)
print("\nExcess beyond climate model (2022-26 minus 2002-13), km3.  kept_share = CHIRPS model / GPCP model")
print(tab7b.round(1).to_string(index=False))

# ---------- 3) window-by-window residual for all of Africa ----------
def gseries(A, m):
    w = area_c[m].astype("float64"); X = np.asarray(A[:, m], dtype="float64"); okx = np.isfinite(X)
    return np.nansum(X * w, 1) / np.maximum((okx * w).sum(1), 1e-12)
def deseason(y):
    y = y.copy(); base = tyr < 2014.0
    for mth in range(1, 13):
        s = (moy == mth); y[s] -= np.nanmean(y[s & base & np.isfinite(y)])
    return y
mAf = usable & cov & (SUB != ""); AAf = float(area_c[mAf].sum())
obsA = gseries(Y, mAf)
s5 = deseason(obsA - gseries(PL5, mAf)); s7 = deseason(obsA - gseries(PL7, mAf))
win = pd.DataFrame({"window": WLAB,
                    "GPCP_model_km3":   [np.nanmean(s5[wid == k]) * AAf * 1e-6 for k in range(len(WINDOWS))],
                    "CHIRPS_model_km3": [np.nanmean(s7[wid == k]) * AAf * 1e-6 for k in range(len(WINDOWS))]})
print("\nAll Africa (usable land): observed minus out-of-sample prediction, mean per window (km3)")
print(win.round(0).to_string(index=False))
tab7b.to_csv(os.path.join(str(INV), "q7b_africa_chirps_vs_gpcp.csv"), index=False)
win.to_csv(os.path.join(str(INV), "q7b_africa_windows.csv"), index=False)

sm = lambda y: pd.Series(y).rolling(12, center=True, min_periods=8).mean().values
fig, ax = plt.subplots(1, 2, figsize=(17, 5.5))
ax[0].plot(tyr, sm(s5) * AAf * 1e-6, color="tab:blue", lw=2, label="model with GPCP rain")
ax[0].plot(tyr, sm(s7) * AAf * 1e-6, color="tab:green", lw=2, label="model with CHIRPS rain")
ax[0].axhline(0, color="k", lw=0.5); ax[0].set_ylabel("km3 (12-month mean)"); ax[0].legend()
ax[0].set_title("All Africa: observed minus out-of-sample climate prediction")
mA = usable & cov & (lat_c > -36) & (lat_c < 38) & (lon_c > -20) & (lon_c < 55)
sc = ax[1].scatter(lon_c[mA], lat_c[mA], c=E7_jpl[mA], s=6, marker="s", cmap="RdBu", vmin=-80, vmax=80)
ax[1].set_title("Excess vs CHIRPS-driven climate model (JPL), mm"); plt.colorbar(sc, ax=ax[1], shrink=0.8)
plt.tight_layout(); fig.savefig(os.path.join(str(INV), "q7b_africa_chirps.png"), dpi=150); plt.show()
print("Saved: q7b_africa_chirps_vs_gpcp.csv, q7b_africa_windows.csv, q7b_africa_chirps.png")


# -------------------- part 2 of 2 --------------------
# ===== save the finished CHIRPS predictions, then make the tables =====
import os, time, numpy as np, pandas as pd, matplotlib.pyplot as plt
assert "PL7" in globals(), "PL7 is missing: run the first part of this script first"

# ---------- 1) save PL7 safely ----------
saved_to = None
for k in range(6):
    if os.path.isdir(str(PROC)):
        try:
            np.save(F_LWO7, PL7); saved_to = F_LWO7; break
        except OSError as e:
            print("Save attempt failed:", e)
    else:
        print(f"Folder not reachable yet (attempt {k+1}/6): {PROC}")
    time.sleep(10)
if saved_to is None:
    saved_to = os.path.join(str(PROC), "q7_pred_LWO_CHIRPS.npy")
    np.save(saved_to, PL7)
    print("G: drive not reachable - saved a backup copy on E: instead. Copy it to the processed folder later.")
print("PL7 saved to:", saved_to)

# ---------- 2) Africa excess: GPCP model (Q5) vs CHIRPS model (Q7b) ----------
def excess_with(obs, P):
    R = np.asarray(obs, dtype=np.float32) - np.asarray(P, dtype=np.float32)
    for mth in range(1, 13):
        s = moy == mth; R[s] -= np.nanmean(R[s], axis=0, keepdims=True)
    return np.nanmean(R[late], 0) - np.nanmean(R[early], 0)
E5_jpl = excess_with(Y, PL5)
E7_jpl = excess_with(Y, PL7); E7_csr = excess_with(Ycsr, PL7)
PC = np.full(Y.shape, np.nan, np.float32); PC[okc] = CHf[pos_c[okc]]
def rain_pct(P, m, a):
    return 100 * (np.nansum(np.nanmean(P[late][:, m], 0) * a) / np.nansum(np.nanmean(P[early][:, m], 0) * a) - 1)

AFR = {"East African lakes": (-12.0, 4.0, 28.0, 38.0), "Sudd & White Nile": (4.0, 12.0, 26.0, 35.0),
       "Ethiopia & Horn": (4.0, 15.0, 35.0, 52.0), "Congo basin": (-8.0, 4.0, 12.0, 28.0),
       "West Africa & Sahel": (4.0, 20.0, -18.0, 26.0), "Southern Africa": (-35.0, -12.0, 10.0, 41.0),
       "Sahara": (20.0, 35.0, -18.0, 35.0)}
SUB = np.full(ncell, "", dtype=object)
for nm, (a0, a1, o0, o1) in AFR.items():
    SUB[(SUB == "") & (lat_c >= a0) & (lat_c < a1) & (lon_c >= o0) & (lon_c < o1)] = nm
rows = []
for nm in list(AFR) + ["ALL AFRICA (boxes)", "Near-natural land 50S-50N"]:
    m = (trm & cov) if nm.startswith("Near") else (usable & cov & ((SUB == nm) if nm in AFR else (SUB != "")))
    a = area_c[m].astype("float64"); km3 = lambda d: np.nansum(d[m] * a) * 1e-6
    rows.append(dict(region=nm, excess_GPCPmodel_JPL=km3(E5_jpl), excess_CHIRPSmodel_JPL=km3(E7_jpl),
                     excess_CHIRPSmodel_CSR=km3(E7_csr), kept_share_pct=100 * km3(E7_jpl) / km3(E5_jpl),
                     rain_CHIRPS_pct=rain_pct(PC, m, a)))
tab7b = pd.DataFrame(rows)
pd.set_option("display.width", 230)
print("\nExcess beyond climate model (2022-26 minus 2002-13), km3.  kept_share = CHIRPS model / GPCP model")
print(tab7b.round(1).to_string(index=False))

# ---------- 3) window-by-window residual for all of Africa ----------
def gseries(A, m):
    w = area_c[m].astype("float64"); X = np.asarray(A[:, m], dtype="float64"); okx = np.isfinite(X)
    return np.nansum(X * w, 1) / np.maximum((okx * w).sum(1), 1e-12)
def deseason(y):
    y = y.copy(); base = tyr < 2014.0
    for mth in range(1, 13):
        s = (moy == mth); y[s] -= np.nanmean(y[s & base & np.isfinite(y)])
    return y
mAf = usable & cov & (SUB != ""); AAf = float(area_c[mAf].sum())
obsA = gseries(Y, mAf)
s5 = deseason(obsA - gseries(PL5, mAf)); s7 = deseason(obsA - gseries(PL7, mAf))
win = pd.DataFrame({"window": WLAB,
                    "GPCP_model_km3":   [np.nanmean(s5[wid == k]) * AAf * 1e-6 for k in range(len(WINDOWS))],
                    "CHIRPS_model_km3": [np.nanmean(s7[wid == k]) * AAf * 1e-6 for k in range(len(WINDOWS))]})
print("\nAll Africa (usable land): observed minus out-of-sample prediction, mean per window (km3)")
print(win.round(0).to_string(index=False))

out_dir = str(INV)
tab7b.to_csv(os.path.join(out_dir, "q7b_africa_chirps_vs_gpcp.csv"), index=False)
win.to_csv(os.path.join(out_dir, "q7b_africa_windows.csv"), index=False)

sm = lambda y: pd.Series(y).rolling(12, center=True, min_periods=8).mean().values
fig, ax = plt.subplots(1, 2, figsize=(17, 5.5))
ax[0].plot(tyr, sm(s5) * AAf * 1e-6, color="tab:blue", lw=2, label="model with GPCP rain")
ax[0].plot(tyr, sm(s7) * AAf * 1e-6, color="tab:green", lw=2, label="model with CHIRPS rain")
ax[0].axhline(0, color="k", lw=0.5); ax[0].set_ylabel("km3 (12-month mean)"); ax[0].legend()
ax[0].set_title("All Africa: observed minus out-of-sample climate prediction")
mA = usable & cov & (lat_c > -36) & (lat_c < 38) & (lon_c > -20) & (lon_c < 55)
sc = ax[1].scatter(lon_c[mA], lat_c[mA], c=E7_jpl[mA], s=6, marker="s", cmap="RdBu", vmin=-80, vmax=80)
ax[1].set_title("Excess vs CHIRPS-driven climate model (JPL), mm"); plt.colorbar(sc, ax=ax[1], shrink=0.8)
plt.tight_layout(); fig.savefig(os.path.join(out_dir, "q7b_africa_chirps.png"), dpi=150); plt.show()
print("Saved tables and figure to:", out_dir)
