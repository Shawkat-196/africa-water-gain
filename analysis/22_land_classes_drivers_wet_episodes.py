"""Land classes, temperature and rainfall contributions, and documented wet episodes (Supplementary Tables 1, 9 and 10).

  - observed, expected and beyond-climate change for near-natural and managed land in and outside Africa (Supp. Table 1);
  - contribution of temperature and rainfall to the expected change: the GPCP-driven leave-one-window-out models
    (10-year memory) are refitted with the same rows and seeds and predict with temperature or rainfall inputs set
    to each grid cell's 2002-2013 calendar-month mean (Supp. Table 10);
  - storage rise after documented wet episodes, observed and expected (Supp. Table 9).
Writes: TableS_land_classes.csv, s2_q5_models/, s2_pred_Q5_*.npy, TableS_temperature_rainfall.csv, TableS_wet_episodes.csv
Run after: 11_grace_gsfc.py, 12_gbm_cpc_gpcp.py, 13_gbm_chirps.py, 15_lstm_leave_one_window_out.py
(the refit takes a few hours on a desktop CPU; finished windows are skipped on a rerun)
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

rows = []
for cname, m0 in CLASSES.items():
    for pm, P in PRED.items():
        m = m0 & COVC if pm == "CHIRPS" else m0
        if area_c[m].sum() < 0.8 * area_c[m0].sum(): continue
        pser = deseason(gsum_km3(P, m)); pser[nogr] = np.nan
        for g, O in OBS.items():
            oser = deseason(gsum_km3(O, m)); oser[nogr] = np.nan
            bey = oser - pser
            row = dict(land_class=cname, rain=pm, grace=g, area_Mkm2=area_c[m].sum() / 1e6,
                       observed=np.nanmean(oser[late]), expected=np.nanmean(pser[late]), beyond=np.nanmean(bey[late]),
                       two_sigma=2 * np.nanstd(sm(bey)[early]) if g == "JPL" else np.nan,
                       rednoise_p=red_noise_p(bey))
            rows.append(row)
tab21 = pd.DataFrame(rows); pd.set_option("display.width", 250)
print("Change 2022-26 relative to 2002-13 (km3), seasonal cycle removed (same method as Figure 1)")
print(tab21.round(3).to_string(index=False))
tab21.to_csv(os.path.join(FIG, "TableS_land_classes.csv"), index=False)

# ===== temperature vs rainfall share of the expected change (retrains Q5, resumable) =========
import joblib, xarray as xr
from tqdm.auto import tqdm
from sklearn.ensemble import HistGradientBoostingRegressor
Y = np.asarray(YR, dtype=np.float32)
NAMES = list(NAMES_RW)
COMMON = [NAMES.index(n) for n in ("tas", "Ta_3", "Ta_12", "snowfall", "snow_6", "T_clim", "lat", "msin", "mcos")]
WINL = (3, 6, 12, 24, 36, 60, 120)
WINDOWS = [(2002.0, 2006.0), (2006.0, 2010.0), (2010.0, 2014.0), (2014.0, 2018.0), (2018.0, 2022.0), (2022.0, 2026.8)]
wid = np.full(len(tyr), -1)
for k, (a0, b0) in enumerate(WINDOWS): wid[(tyr >= a0) & (tyr < b0)] = k
N_RAIN = 1 + len(WINL) + 1                               # total, 7 anomaly means, long-term mean = 9 rain features
T_POS = [N_RAIN + COMMON.index(NAMES.index(n)) for n in ("tas", "Ta_3", "Ta_12")]   # temperature columns in X
P_POS = list(range(N_RAIN))                                                             # rainfall columns in X

# GPCP full record on our cells, exactly as Cells Q3 and Q5
GP_FILE = os.path.join(str(RAW), "gpcp", "precip.mon.mean.nc")
ds = xr.open_dataset(GP_FILE, decode_times=False)
tv = np.asarray(ds["time"].values, dtype="float64"); good = np.isfinite(tv) & (np.abs(tv) < 1e7)
gtime = pd.Timestamp("1800-01-01") + pd.to_timedelta(tv[good], unit="D")
G = np.asarray(ds["precip"].values, dtype=np.float32)[good]; G[(G < 0) | (G > 1e4)] = np.nan
glat, glon = ds["lat"].values, ds["lon"].values; ds.close()
ii = np.abs(glat[None, :] - lat_c[:, None]).argmin(1); jj = np.abs(glon[None, :] - (lon_c[:, None] % 360)).argmin(1)
GF = G[:, ii, jj]; del G
gmoy = gtime.month.values; gbase = (gtime.year >= 1981) & (gtime.year <= 2010)
tpos = pd.Index(gtime.strftime("%Y-%m")).get_indexer(t.strftime("%Y-%m"))
def rain_feats_long(Pf):
    clim = np.stack([np.nanmean(Pf[(gmoy == m) & gbase], 0) for m in range(1, 13)])
    anom = Pf - clim[gmoy - 1]
    feats = [Pf] + [pd.DataFrame(anom).rolling(k, min_periods=k).mean().values.astype(np.float32) for k in WINL]
    feats.append(np.broadcast_to(np.nanmean(clim, 0), Pf.shape).astype(np.float32))
    Fa = np.stack(feats, -1)
    out = np.full((len(tyr), Pf.shape[1], Fa.shape[-1]), np.nan, np.float32)
    ok = tpos >= 0; out[ok] = Fa[tpos[ok]]
    return out
def X_for(k0, k1):
    C = np.array(XR[:, k0:k1, :], dtype=np.float32)[:, :, COMMON]
    return np.concatenate([rain_feats_long(GF[:, k0:k1]), C], -1)

# ---- 1) the six leave-one-window-out models (identical rows and seeds to the Q5 models of 12_gbm_cpc_gpcp.py) ----
MDIR = os.path.join(str(PROC), "s2_q5_models"); os.makedirs(MDIR, exist_ok=True)
mfiles = [os.path.join(MDIR, f"q5_window{k}.joblib") for k in range(len(WINDOWS))]
if all(os.path.exists(f) for f in mfiles):
    models = [joblib.load(f) for f in mfiles]; print("Loaded the six saved models")
else:
    rng = np.random.default_rng(1); Xs, ys, ws = [], [], []
    for k0 in tqdm(range(0, ncell, 3000), desc="build training rows (as Q5)"):
        k1 = min(k0 + 3000, ncell); tsel = np.where(trm[k0:k1])[0]
        if not len(tsel): continue
        X = X_for(k0, k1)[:, tsel]
        yf = Y[:, k0:k1][:, tsel].reshape(-1)
        wf = np.broadcast_to(wid[:, None], (len(tyr), len(tsel))).reshape(-1)
        idx = np.where(np.isfinite(yf))[0]; take = rng.choice(idx, int(0.35 * len(idx)), replace=False)
        Xs.append(X.reshape(-1, X.shape[-1])[take]); ys.append(yf[take]); ws.append(wf[take]); del X
    Xall, yall, wall = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws); del Xs, ys, ws
    print(f"Training rows: {len(yall):,} | features: {Xall.shape[1]} (Q5 had 2,626,620 and 18)")
    models = []
    for k in tqdm(range(len(WINDOWS)), desc="train 6 models"):
        if os.path.exists(mfiles[k]):
            models.append(joblib.load(mfiles[k])); continue
        sel = wall != k
        mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                            min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(Xall[sel], yall[sel])
        joblib.dump(mdl, mfiles[k]); models.append(mdl)
    del Xall, yall, wall

# ---- 2) predictions: actual inputs, temperature frozen, rainfall frozen ----
def freeze(X, cols):                                  # each cell's 2002-2013 calendar-month mean, in every month
    X = X.copy()
    for mth in range(1, 13):
        sel = moy == mth
        clim = np.nanmean(X[sel & early][:, :, cols], axis=0)
        for j, c in enumerate(cols):
            X[sel, :, c] = clim[:, j][None, :]
    return X
OUTF = {s: os.path.join(str(PROC), f"s2_pred_Q5_{s}.npy") for s in ("actual", "noWarming", "noRainChange")}
if all(os.path.exists(f) for f in OUTF.values()):
    P_S = {s: np.load(f, mmap_mode="r") for s, f in OUTF.items()}; print("Loaded saved scenario predictions")
else:
    P_S = {s: np.full(Y.shape, np.nan, np.float32) for s in OUTF}
    for k0 in tqdm(range(0, ncell, 1500), desc="predict three scenarios"):
        k1 = min(k0 + 1500, ncell)
        X = X_for(k0, k1)
        for s, Xs_ in (("actual", X), ("noWarming", freeze(X, T_POS)), ("noRainChange", freeze(X, P_POS))):
            for k in range(len(WINDOWS)):
                mm = np.where(wid == k)[0]
                P_S[s][mm, k0:k1] = models[k].predict(Xs_[mm].reshape(-1, X.shape[-1])).reshape(len(mm), -1)
        del X
    for s, f in OUTF.items(): np.save(f, P_S[s])
PL5 = PRED["GPCP"]
diff = np.nanmax(np.abs(np.asarray(P_S["actual"][:, ::50]) - np.asarray(PL5[:, ::50])))
print(f"Reproduction check: largest difference to the saved Q5 predictions = {diff:.4f} mm (should be ~0)")

# ---- 3) table ----
SUBS = {"East African lakes": (-12, 4, 28, 38), "Sudd & White Nile": (4, 12, 26, 35), "Ethiopia & Horn": (4, 15, 35, 52),
        "Congo basin": (-8, 4, 12, 28), "West Africa & Sahel": (4, 20, -18, 26), "Southern Africa": (-35, -12, 10, 41),
        "Sahara": (20, 35, -18, 35)}
SUB = np.full(ncell, "", dtype=object)
for nm, (a0, a1, o0, o1) in SUBS.items():
    SUB[(SUB == "") & afr & (_la >= a0) & (_la < a1) & (_lo >= o0) & (_lo < o1)] = nm
GROUPS = {"usable land": usable, "near-natural": trm, "managed": usable & ~trm,
          "Africa": usable & afr, "near-natural Africa": trm & afr, "managed Africa": usable & ~trm & afr}
GROUPS.update({nm: usable & (SUB == nm) for nm in SUBS})
def exp_change(P, m):
    s = deseason(gsum_km3(P, m)); s[nogr] = np.nan
    return np.nanmean(s[late]) - np.nanmean(s[early])
rows = []
for gname, m in GROUPS.items():
    a, nT, nP = (exp_change(P_S[s], m) for s in ("actual", "noWarming", "noRainChange"))
    rows.append(dict(group=gname, expected_change=a, from_temperature=a - nT, from_rainfall=a - nP,
                     remainder=a - (a - nT) - (a - nP), expected_if_no_warming=nT, expected_if_no_rain_change=nP))
tab22 = pd.DataFrame(rows)
print("\nExpected change 2022-26 vs 2002-13 (km3), GPCP model with 10-year memory (Q5)")
print("from_temperature = expected minus expected with temperature fixed at its 2002-13 monthly climate")
print("from_rainfall    = expected minus expected with rainfall fixed at its 2002-13 monthly climate")
print("remainder        = part not assigned to either (interaction, snow, sampling)")
print(tab22.round(1).to_string(index=False))
tab22.to_csv(os.path.join(FIG, "TableS_temperature_rainfall.csv"), index=False)

# ===== skill test - known rainfall-driven storage swings (no training) =====================
# For three documented wet episodes, compare the observed storage rise with the rise in the out-of-sample
# expectation, and check that the rainfall datasets show the wet episode.
L3 = np.load(os.path.join(str(PROC), "l3t_pred_LWO_LSTM_africa.npy"))
L3_idx = AFRICA_IDX; assert L3.shape[1] == len(L3_idx), "LSTM file does not match the African grid cells"
L3full = np.full(OBS["JPL"].shape, np.nan, np.float32); L3full[:, L3_idx] = L3
EXP = {"GB GPCP": PRED["GPCP"], "GB CHIRPS": PRED["CHIRPS"], "LSTM GPCP": L3full}
# rainfall anomalies relative to 1981-2010 calendar months; GPCP is in mm/day and is converted to mm/month (x 30.4)
GA = np.full(OBS["JPL"].shape, np.nan, np.float32)
gan = GF - np.stack([np.nanmean(GF[(gmoy == m) & gbase], 0) for m in range(1, 13)])[gmoy - 1]
GA[tpos >= 0] = 30.4 * gan[tpos[tpos >= 0]]
CH = np.asarray(np.load(os.path.join(str(PROC), "q7_chirps_cells.npy"), mmap_mode="r"), dtype=np.float32)
cmon = pd.to_datetime(pd.Index(np.load(os.path.join(str(PROC), "q7_chirps_cells_months.npy"))), format="%Y-%m")
cbase = (cmon.year >= 1981) & (cmon.year <= 2010)
chn = CH - np.stack([np.nanmean(CH[(cmon.month.values == m) & cbase], 0) for m in range(1, 13)])[cmon.month.values - 1]
CA = np.full(OBS["JPL"].shape, np.nan, np.float32); pc = pd.Index(cmon.strftime("%Y-%m")).get_indexer(t.strftime("%Y-%m"))
CA[pc >= 0] = chn[pc[pc >= 0]]
REGAUS = usable & (_lo >= 110) & (_la < -10) & (_la < 55)
EVENTS = [("East African lakes, 2019-20 rains", usable & (SUB == "East African lakes"), (2018.4, 2019.75), (2020.0, 2022.0)),
          ("West Africa & Sahel, 2020 rains",  usable & (SUB == "West Africa & Sahel"), (2018.4, 2020.4), (2020.7, 2021.7)),
          ("Australia, 2010-12 La Nina",        REGAUS,                                  (2009.0, 2010.0), (2011.0, 2012.5))]
def wmean(A, m, win):
    s = deseason(gsum_km3(A, m)) if A.ndim == 2 else None
    sel = (tyr >= win[0]) & (tyr < win[1])
    return np.nanmean(s[sel])
def rain_mean(A, m, win):
    w = area_c[m].astype("float64"); X = np.asarray(A[:, m], dtype="float64"); ok = np.isfinite(X)
    s = np.nansum(X * w, 1) / np.maximum((ok * w).sum(1), 1e-12); s[ok.sum(1) == 0] = np.nan
    sel = (tyr >= win[0]) & (tyr < win[1]); return np.nanmean(s[sel])
rows = []
for name, m, w0, w1 in EVENTS:
    r = dict(event=name, before=f"{w0[0]:.1f}-{w0[1]:.1f}", after=f"{w1[0]:.1f}-{w1[1]:.1f}")
    for g, O in OBS.items():
        r[f"obs_rise_{g}"] = wmean(O, m, w1) - wmean(O, m, w0)
    for e, P in EXP.items():
        if np.isfinite(np.asarray(P[:, m])).any(0).mean() < 0.8: continue
        r[f"exp_rise_{e}"] = wmean(P, m, w1) - wmean(P, m, w0)
        r[f"captured_{e}_%"] = 100 * r[f"exp_rise_{e}"] / r["obs_rise_JPL"]
    r["rain_anom_GPCP_before_after"] = f"{rain_mean(GA, m, w0):+.1f} / {rain_mean(GA, m, w1):+.1f}"
    r["rain_anom_CHIRPS_before_after"] = f"{rain_mean(CA, m, w0):+.1f} / {rain_mean(CA, m, w1):+.1f}"
    rows.append(r)
tab23 = pd.DataFrame(rows).T
print("\nSkill test: storage rise (km3) between the 'before' and 'after' windows, observed vs expected")
print("captured_% = expected rise / observed rise (GRACE JPL); rain anomalies in mm/month vs 1981-2010")
print(tab23.to_string())
tab23.to_csv(os.path.join(FIG, "TableS_wet_episodes.csv"))
