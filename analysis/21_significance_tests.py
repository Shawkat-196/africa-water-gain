"""Significance of storage change beyond climate (Supplementary Tables 3, 4 and 6).

Uses the leave-one-window-out gradient-boosting expectations with 10-year memory (GPCP and CHIRPS) and GRACE
JPL, CSR and GSFC:
  - trend of the residual within GRACE-FO alone and the jump across the 2017-2018 mission gap (Supp. Table 6);
  - red-noise (AR(1)) significance for world regions and African sub-regions, 10,000 simulations (Supp. Table 3);
  - 10-degree (and 15- and 20-degree) box test against boxes outside Africa, Benjamini-Hochberg FDR 0.10 (Supp. Table 4).
Writes: TableS_mission_transition.csv, TableS_red_noise_regions.csv, TableS_red_noise_subregions.csv, TableS_spatial_boxes.csv
Run after: 11_grace_gsfc.py, 12_gbm_cpc_gpcp.py, 13_gbm_chirps.py (no training; about 10 minutes)
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
FIG = str(FIG); os.makedirs(FIG, exist_ok=True)

t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0
moy = t.month.values
early = tyr < 2014.0                    # 2002-2013 reference
late  = tyr >= 2022.0                   # 2022-2026 test window
grace_fo = tyr >= 2018.4                # GRACE-FO starts June 2018

def _load(name):
    return np.asarray(np.load(os.path.join(str(PROC), name), mmap_mode="r"), dtype=np.float32)

OBS  = {"JPL": np.asarray(YR, dtype=np.float32), "CSR": _load("rw_target_grace_csr.npy"), "GSFC": _load("rw_target_grace_gsfc.npy")}
PRED = {"GPCP": _load("q5_pred_LWO_GPCPlong.npy"), "CHIRPS": _load("q7_pred_LWO_CHIRPS.npy")}

trm = np.asarray(tr3_c).astype(bool); usable = np.asarray(de3_c).astype(bool) | trm
_la, _lo = lat_c, ((lon_c + 180) % 360) - 180

# world regions exactly as Supplementary Table 2 (first rule met wins)
REG = np.full(ncell, "", dtype=object)
for nm, r in [("Boreal", _la >= 55),
              ("North & Central America", (_lo < -30) & (_la >= 12)),
              ("South America", (_lo < -30) & (_la < 12)),
              ("Middle East", (_lo >= 35) & (_lo < 63) & (_la >= 12) & (_la < 35)),
              ("Europe & W. Russia", (_lo >= -30) & (_lo < 60) & (_la >= 35)),
              ("Africa", (_lo >= -30) & (_lo < 60) & (_la < 35)),
              ("Australia & Oceania", (_lo >= 110) & (_la < -10)),
              ("South, East & SE Asia", _lo >= 60)]:
    REG[(REG == "") & usable & r] = nm
REGIONS = ["Africa", "Australia & Oceania", "South America", "South, East & SE Asia", "Boreal",
           "North & Central America", "Middle East", "Europe & W. Russia"]

def area_series(A, m):
    """km3 series over mask m (area-weighted mean x area); NaN in months without data."""
    w = area_c[m].astype("float64"); X = np.asarray(A[:, m], dtype="float64"); ok = np.isfinite(X)
    s = np.nansum(X * w, 1) / np.maximum((ok * w).sum(1), 1e-12) * w.sum() * 1e-6
    s[ok.sum(1) == 0] = np.nan
    return s

def deseason(y):
    """remove calendar-month means of 2002-2013"""
    y = y.copy(); base = early & np.isfinite(y)
    for mth in range(1, 13):
        s = moy == mth; y[s] -= np.nanmean(y[s & base])
    return y

def stat(y):
    """storage change beyond climate: mean 2022-26 minus mean 2002-13"""
    return np.nanmean(y[late]) - np.nanmean(y[early])

COV = {pm: np.isfinite(P).any(axis=0) for pm, P in PRED.items()}   # cells each prediction covers

def region_mask(m, pred_name):
    """mask limited to cells the prediction covers; None if coverage < 80% (as in the paper for CHIRPS)"""
    mm = m & COV[pred_name]
    return mm if area_c[mm].sum() >= 0.8 * area_c[m].sum() else None

def series_for(obs, pred, m):
    o = area_series(obs, m); p = area_series(pred, m); p[~np.isfinite(o)] = np.nan
    return deseason(o - p), deseason(o), deseason(p)

# check: reproduces Table 1 (GPCP, 10-year memory: JPL 2,016 / CSR 1,926 / GSFC 2,189; CHIRPS: 1,659 / 1,569 / 1,831)
mA = REG == "Africa"
print(f"Africa usable cells {mA.sum()} ({area_c[mA].sum() / 1e6:.1f} million km2) - paper: 10,007 (29.3)")
for pm in PRED:
    m = region_mask(mA, pm)
    for om in OBS:
        r, _, _ = series_for(OBS[om], PRED[pm], m)
        print(f"   check {pm:6s} {om}: beyond climate {stat(r):7.0f} km3")

# ===== GRACE-FO-only trend and the jump across the mission gap (no training) ===============
def lag1(e):
    a, b = e[:-1], e[1:]; ok = np.isfinite(a) & np.isfinite(b)
    return float(np.clip(np.corrcoef(a[ok], b[ok])[0, 1], 0.0, 0.99)) if ok.sum() > 10 else 0.0

def trend_ar1(y, sel):
    """OLS trend (km3/yr) over months 'sel', standard error inflated for lag-1 autocorrelation"""
    x, v = tyr[sel], y[sel]; ok = np.isfinite(v); x, v = x[ok], v[ok]
    if len(v) < 24: return np.nan, np.nan
    xc = x - x.mean(); b = np.sum(xc * (v - v.mean())) / np.sum(xc ** 2)
    e = v - v.mean() - b * xc; rho = lag1(e)
    neff = max(len(v) * (1 - rho) / (1 + rho), 3.0)
    se = np.sqrt(np.sum(e ** 2) / (neff - 2) / np.sum(xc ** 2))
    return b, se

# jump across the gap: mean of the last 12 GRACE months (Jul 2016-Jun 2017) vs first 12 GRACE-FO months
# (Jun 2018-May 2019). Null: the same difference for every pair of 12-month windows with the same spacing
# (start-to-start 23 months) inside the GRACE era 2002-2017.
A_win = (tyr >= 2016.5) & (tyr < 2017.5); B_win = (tyr >= 2018.4) & (tyr < 2019.4)
def gap_jump(y):
    jump = np.nanmean(y[B_win]) - np.nanmean(y[A_win])
    null = []
    for s in np.arange(2002.3, 2017.5 - 35 / 12, 1 / 12):
        a = (tyr >= s) & (tyr < s + 1); b = (tyr >= s + 23 / 12) & (tyr < s + 35 / 12)
        if np.isfinite(y[a]).sum() >= 8 and np.isfinite(y[b]).sum() >= 8:
            null.append(np.nanmean(y[b]) - np.nanmean(y[a]))
    null = np.asarray(null)
    pct = 100 * np.mean(np.abs(null) < abs(jump)) if len(null) else np.nan
    return jump, pct, len(null)

rows = []
for reg in REGIONS:
    m0 = REG == reg
    for pm in PRED:
        m = region_mask(m0, pm)
        if m is None: continue
        for om in OBS:
            r, o, p = series_for(OBS[om], PRED[pm], m)
            b, se = trend_ar1(r, grace_fo); bo, _ = trend_ar1(o, grace_fo); bp, _ = trend_ar1(p, grace_fo)
            j, pct, nn = gap_jump(r)
            rows.append(dict(region=reg, rain=pm, grace=om, beyond_km3=stat(r),
                             FO_trend_beyond=b, FO_trend_2se=2 * se, FO_trend_observed=bo, FO_trend_expected=bp,
                             gap_jump_km3=j, gap_jump_percentile=pct, n_null_pairs=nn))
tab11 = pd.DataFrame(rows); pd.set_option("display.width", 250)
print("GRACE-FO-only trends (km3/yr, Jun 2018 onward) and jump across the 2017-18 gap (km3)")
print("FO_trend_beyond +- FO_trend_2se: trend of (observed - expected) inside GRACE-FO alone")
print("gap_jump_percentile: % of same-spaced GRACE-era window pairs with a smaller |jump| (95+ = unusual)")
print(tab11.round(1).to_string(index=False))
tab11.to_csv(os.path.join(FIG, "TableS_mission_transition.csv"), index=False)

# ===== significance from a red-noise null  ===============
# For each region: fit AR(1) (lag-1 correlation and variance) to the monthly residual of the fit period,
# simulate 10,000 series with the SAME missing months, compute the same statistic (2022-26 mean minus
# 2002-13 mean) and report how often |simulated| >= |observed|.
# Two fit periods: 2002-2013 (the paper's reference) and 2002-2017 (all GRACE months before the main rise).
def red_noise(y, fit_end, nsim=10000, seed=0):
    zref = y[tyr < fit_end]; zref = zref - np.nanmean(zref)
    rho = lag1(zref); sd = np.nanstd(zref)
    rng = np.random.default_rng(seed); n = len(tyr)
    sims = np.empty((nsim, n)); sims[:, 0] = rng.normal(0, sd, nsim)
    e = rng.normal(0, sd * np.sqrt(1 - rho ** 2), (nsim, n))
    for k in range(1, n):
        sims[:, k] = rho * sims[:, k - 1] + e[:, k]
    sims[:, ~np.isfinite(y)] = np.nan
    st = np.nanmean(sims[:, late], 1) - np.nanmean(sims[:, early], 1)
    obs = stat(y); p = (1 + np.sum(np.abs(st) >= abs(obs))) / (nsim + 1)
    return obs, rho, np.std(st), p

rows = []
for reg in REGIONS:
    m0 = REG == reg
    for pm in PRED:
        m = region_mask(m0, pm)
        if m is None: continue
        for om in OBS:
            r, _, _ = series_for(OBS[om], PRED[pm], m)
            for fe, lab in ((2014.0, "2002-13"), (2017.5, "2002-17")):
                obs, rho, sdn, p = red_noise(r, fe)
                rows.append(dict(region=reg, rain=pm, grace=om, fit=lab, beyond_km3=obs,
                                 lag1_rho=rho, null_sd_km3=sdn, z=obs / sdn, p_two_sided=p))
tab12 = pd.DataFrame(rows)
print("Red-noise significance of storage change beyond climate (2022-26 minus 2002-13)")
print("p_two_sided = 0.0001 means none of 10,000 simulations was as large (p < 0.0001)")
print(tab12.round(4).to_string(index=False))
tab12.to_csv(os.path.join(FIG, "TableS_red_noise_regions.csv"), index=False)

# ===== red-noise significance for the African sub-regions ================================
# Sub-region boxes as in Supplementary Fig. 3, limited to the Africa definition (first box met wins).
AFR = {"East African lakes": (-12, 4, 28, 38), "Sudd & White Nile": (4, 12, 26, 35),
       "Ethiopia & Horn": (4, 15, 35, 52), "Congo basin": (-8, 4, 12, 28),
       "West Africa & Sahel": (4, 20, -18, 26), "Southern Africa": (-35, -12, 10, 41),
       "Sahara": (20, 35, -18, 35)}
SUB = np.full(ncell, "", dtype=object)
for nm, (a0, a1, o0, o1) in AFR.items():
    SUB[(SUB == "") & (REG == "Africa") & (_la >= a0) & (_la < a1) & (_lo >= o0) & (_lo < o1)] = nm
rows = []
for nm in AFR:
    for pm in PRED:
        m = region_mask(SUB == nm, pm)
        if m is None: continue
        for om in OBS:
            r, o, _ = series_for(OBS[om], PRED[pm], m)
            obs, rho, sdn, p = red_noise(r, 2017.5)
            rows.append(dict(subregion=nm, rain=pm, grace=om, observed_km3=stat(o), beyond_km3=obs,
                             null_sd_km3=sdn, z=obs / sdn, p_two_sided=p))
tab12b = pd.DataFrame(rows)
print("African sub-regions: red-noise significance (AR(1) fitted to 2002-2017)")
print(tab12b.round(4).to_string(index=False))
tab12b.to_csv(os.path.join(FIG, "TableS_red_noise_subregions.csv"), index=False)

# ===== spatial test with a fairer null and three box sizes ===============================
# Null A: all boxes outside Africa (includes real human signals, so it is conservative).
# Null B: only boxes outside Africa whose usable cells are at least 70% near-natural (no pumping hotspots).
# Box sizes 10, 15 and 20 degrees; a box needs at least 25% of its 0.5-degree cells usable.
from scipy.stats import binom
def box_table2(om, pm, size):
    b_id = (np.floor(_la / size) * 1000 + np.floor(_lo / size)).astype(int); out = []
    for b in np.unique(b_id[usable]):
        m = usable & (b_id == b) & COV[pm]
        if m.sum() < 0.25 * (size / 0.5) ** 2: continue
        r, _, _ = series_for(OBS[om], PRED[pm], m); a = area_c[m].sum()
        out.append(dict(africa=bool((REG[m] == "Africa").mean() > 0.5), natural=float(trm[m].mean()),
                        beyond_mm=stat(r) / a * 1e6, beyond_km3=stat(r)))
    return pd.DataFrame(out)

rows = []
for size in (10, 15, 20):
    for om in ("JPL", "CSR", "GSFC"):
        for pm in PRED:
            B = box_table2(om, pm, size); A = B[B.africa]
            for null_name, nm_ in (("A all outside", ~B.africa), ("B near-natural outside", (~B.africa) & (B.natural >= 0.7))):
                null = np.abs(B.loc[nm_, "beyond_mm"].values)
                if len(null) < 10: continue
                p = np.array([(1 + np.sum(null >= abs(x))) / (len(null) + 1) for x in A.beyond_mm])
                n = len(p); o = np.argsort(p); passed = p[o] <= 0.10 * np.arange(1, n + 1) / n
                sig = np.zeros(n, bool)
                if passed.any(): sig[o[:np.max(np.where(passed)[0]) + 1]] = True
                k = int((np.abs(A.beyond_mm.values) > np.percentile(null, 95)).sum())
                rows.append(dict(box_deg=size, grace=om, rain=pm, null=null_name, n_null=len(null), n_africa=n,
                                 africa_beyond_null95=k, expected=round(0.05 * n, 1),
                                 binomial_p=round(binom.sf(k - 1, n, 0.05), 4) if k > 0 else 1.0,
                                 fdr_sig_gain=int((sig & (A.beyond_mm.values > 0)).sum()),
                                 africa_median_mm=round(A.beyond_mm.median(), 1),
                                 null_median_mm=round(B.loc[nm_, "beyond_mm"].median(), 1),
                                 null_p95_abs_mm=round(np.percentile(null, 95), 1)))
tab13b = pd.DataFrame(rows)
print("Spatial test with two nulls and three box sizes (binomial_p ignores spatial correlation: treat as indicative)")
print(tab13b.to_string(index=False))
tab13b.to_csv(os.path.join(FIG, "TableS_spatial_boxes.csv"), index=False)
