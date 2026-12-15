"""Rainfall-intensity test, step 2: Tests 1 and 2 (Supplementary Tables 13 and 14).

Writes: TableS_intensity_test1.csv, TableS_intensity_test2.csv
Run after: 13_gbm_chirps.py, 29_intensity_daily_chirps.py
"""
# ===== rainfall-intensity test, Tests 1 and 2 =====
import os, numpy as np, pandas as pd
if "lat_c" not in globals():
    from common import *  # shared state: grid, masks, GRACE JPL target, climate features
DIN = os.path.join(str(PROC), "i2_chirps_daily")
FIG = str(FIG)
idx = np.load(os.path.join(DIN, "cells.npy")); n = len(idx)
aw  = np.asarray(area_c, dtype="float64")[idx]
cla = np.asarray(lat_c, float)[idx]; clo = ((np.asarray(lon_c, float)[idx] + 180) % 360) - 180
BASE, LATE = list(range(2002, 2014)), [2022, 2023, 2024, 2025]       # complete years only
YEARS = BASE + list(range(2014, 2022)) + LATE

# ---------- 1) yearly totals, pentad totals and daily statistics per grid cell ----------
def pentad_of(dates):
    d = pd.DatetimeIndex(dates)
    return (d.month.values - 1) * 6 + np.minimum((d.day.values - 1) // 5, 5)      # CHIRPS pentads, 72 per year
TOT, PEN, DAY = {}, {}, {}
for y in YEARS:
    R = np.load(os.path.join(DIN, f"rain_{y}.npy")).astype("float64")
    p = pentad_of(np.load(os.path.join(DIN, f"dates_{y}.npy")))
    TOT[y] = np.nansum(R, 0)
    PEN[y] = np.stack([np.nansum(R[p == k], 0) for k in range(72)])               # (72, n)
    DAY[y] = R.astype(np.float32)
print("Read", len(YEARS), "complete years")

# hyper-arid grid cells, masked as in the paper (2002-13 rain below 10% of the African median)
Pclim = np.mean([TOT[y] for y in BASE], 0)
arid = Pclim < 0.1 * np.nanmedian(Pclim)
print(f"Hyper-arid grid cells masked: {arid.sum()} of {n}")

# thresholds from 2002-2013 only. For a year inside 2002-2013 the threshold comes from the other 11 years,
# so the reference years are not judged against a threshold they helped to set (avoids an in-sample bias).
def wet_quantile(X, q, wetmin):
    X = np.asarray(X, dtype=np.float32).copy(); X[~(X >= wetmin)] = np.nan
    m = np.isfinite(X).sum(0); S = np.sort(X, axis=0)                              # NaN go to the end
    pos = (np.maximum(m, 1) - 1) * q / 100.0; lo = np.floor(pos).astype(int); hi = np.ceil(pos).astype(int)
    a = np.take_along_axis(S, lo[None], 0)[0]; b = np.take_along_axis(S, hi[None], 0)[0]
    return np.where(m > 0, a + (b - a) * (pos - lo), np.nan)
THR_P = {"all": wet_quantile(np.concatenate([PEN[y] for y in BASE]), 95, 5)}       # wet pentad: at least 5 mm
THR_D = {"all": wet_quantile(np.concatenate([DAY[y] for y in BASE]), 99, 1)}       # wet day: at least 1 mm
for y in BASE:
    oth = [z for z in BASE if z != y]
    THR_P[y] = wet_quantile(np.concatenate([PEN[z] for z in oth]), 95, 5)
    THR_D[y] = wet_quantile(np.concatenate([DAY[z] for z in oth]), 99, 1)
print("Thresholds computed (leave-one-year-out inside 2002-2013)")

# yearly metrics per grid cell
def metrics(y):
    thr_p, thr_d = THR_P.get(y, THR_P["all"]), THR_D.get(y, THR_D["all"])
    tot = TOT[y]; ok = tot > 0
    h95p = np.where(ok, np.nansum(np.where(PEN[y] > thr_p, PEN[y], 0), 0) / np.where(ok, tot, 1), np.nan)
    d = DAY[y].astype("float64")
    h99d = np.where(ok, np.nansum(np.where(d > thr_d, d, 0), 0) / np.where(ok, tot, 1), np.nan)
    wet = (d >= 1).sum(0)
    sdii = np.where(wet > 0, np.nansum(np.where(d >= 1, d, 0), 0) / np.maximum(wet, 1), np.nan)
    return h95p, h99d, sdii
M = {y: metrics(y) for y in YEARS}
NAMES = ["H95p (pentads, primary)", "H99d (days)", "SDII (mm per wet day)"]
mean_of = lambda yrs, k: np.nanmean([M[y][k] for y in yrs], 0)
CHG = [mean_of(LATE, k) - mean_of(BASE, k) for k in range(3)]
dP  = np.mean([TOT[y] for y in LATE], 0) / Pclim - 1                               # relative change in total rain

# ---------- 2) Test 1: regional change against 2002-2013 variability ----------
WA  = (cla >= 4) & (cla < 20) & (clo >= -18) & (clo < 26)
REG = {"West Africa & Sahel": WA & ~arid, "Africa": ~arid}
rows = []
for rname, m in REG.items():
    w = aw[m]
    for k, nm in enumerate(NAMES):
        ser = pd.Series({y: np.nansum(M[y][k][m] * w) / np.sum(w * np.isfinite(M[y][k][m])) for y in YEARS})
        base = ser[BASE]; run4 = base.rolling(4).mean().dropna()
        two_s = 2 * run4.std(ddof=1); chg = ser[LATE].mean() - base.mean()
        rows.append(dict(region=rname, metric=nm, base_2002_13=base.mean(), late_2022_25=ser[LATE].mean(),
                         change=chg, two_sigma=two_s, ratio=chg / two_s,
                         passes=bool(chg > 0 and chg > two_s)))
T1 = pd.DataFrame(rows)
print("\nTest 1. Regional change, 2022-25 minus 2002-13 (shares as fractions, SDII in mm per wet day)")
print(T1.round(4).to_string(index=False))

# ---------- 3) Test 2: do 2-degree tiles with a larger intensity change gain more beyond climate? ----------
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
early, late = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0
PQ7 = np.asarray(np.load(os.path.join(str(PROC), "q7_pred_LWO_CHIRPS.npy"), mmap_mode="r")[:, idx], dtype="float64")
def beyond_mm(obs):
    Rz = np.asarray(obs, dtype="float64") - PQ7
    for mth in range(1, 13):
        s = moy == mth; Rz[s] -= np.nanmean(Rz[s], axis=0, keepdims=True)
    return np.nanmean(Rz[late], 0) - np.nanmean(Rz[early], 0)
BJ = beyond_mm(np.asarray(YR)[:, idx])
BC = beyond_mm(np.load(os.path.join(str(PROC), "rw_target_grace_csr.npy"), mmap_mode="r")[:, idx])
BG = beyond_mm(np.load(os.path.join(str(PROC), "rw_target_grace_gsfc.npy"), mmap_mode="r")[:, idx])
del PQ7

keep = (cla < 20) & ~arid & (cla > -36)                                                # mainland south of 20 N
tid  = pd.Series(list(zip(np.floor(cla / 2).astype(int), np.floor(clo / 2).astype(int))))
def tile_mean(v):
    df = pd.DataFrame({"t": tid[keep].values, "v": v[keep], "w": aw[keep]}).dropna()
    g = df.groupby("t"); return (g.apply(lambda d: np.sum(d.v * d.w) / d.w.sum())), g.size()
cols = {"BJ": BJ, "BC": BC, "dP": dP, "Pclim": Pclim}
cols.update({f"c{k}": CHG[k] for k in range(3)})
TT = pd.DataFrame({k: tile_mean(v)[0] for k, v in cols.items()})
TT["ncell"] = tile_mean(BJ)[1]; TT = TT[TT.ncell >= 8].dropna()
TT["BG"] = tile_mean(BG)[0].reindex(TT.index)                                      # GSFC, added after the tile selection
TT["blk"] = [(a // 5) * 1000 + (b // 5) for a, b in TT.index]                          # 10-degree blocks
TT["WA"] = [(4 <= 2 * a + 1 < 20) and (-18 <= 2 * b + 1 < 26) for a, b in TT.index]
print(f"\nTiles used in Test 2: {len(TT)} (at least 8 usable, non-hyper-arid grid cells each), in {TT.blk.nunique()} blocks of 10 degrees")

from scipy.stats import rankdata
def partial_spearman(x, y, Z):
    rx, ry = rankdata(x), rankdata(y)
    A = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]; ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return np.corrcoef(ex, ey)[0, 1]
rng = np.random.default_rng(0); blocks = TT.blk.unique(); B = 2000
groups = {b: np.where(TT.blk.values == b)[0] for b in blocks}
rows = []
for k, nm in enumerate(NAMES):
    for gname, gcol in (("JPL", "BJ"), ("CSR", "BC")):
        x, y = TT[f"c{k}"].values, TT[gcol].values; Z = [TT.dP.values, TT.Pclim.values]
        r0 = partial_spearman(x, y, Z)
        bs = []
        for _ in range(B):
            ii = np.concatenate([groups[b] for b in rng.choice(blocks, len(blocks), replace=True)])
            bs.append(partial_spearman(x[ii], y[ii], [z[ii] for z in Z]))
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        wa = TT.WA.values
        rows.append(dict(metric=nm, GRACE=gname, tiles=len(TT), partial_rho=r0, ci_low=lo, ci_high=hi,
                         plain_rho=pd.Series(x).corr(pd.Series(y), method="spearman"),
                         WA_tiles=int(wa.sum()), WA_plain_rho=pd.Series(x[wa]).corr(pd.Series(y[wa]), method="spearman"),
                         passes=bool(r0 > 0 and lo > 0)))
# GSFC as a third solution, with its own random numbers so that the JPL and CSR results above are unchanged
rng_g = np.random.default_rng(1)
for k, nm in enumerate(NAMES):
    x, y = TT[f"c{k}"].values, TT["BG"].values; Z = [TT.dP.values, TT.Pclim.values]; ok = np.isfinite(y)
    x, y, Z = x[ok], y[ok], [z[ok] for z in Z]; blk = TT.blk.values[ok]; grp = {b: np.where(blk == b)[0] for b in np.unique(blk)}
    r0 = partial_spearman(x, y, Z); bs = []
    for _ in range(B):
        ii = np.concatenate([grp[b] for b in rng_g.choice(list(grp), len(grp), replace=True)])
        bs.append(partial_spearman(x[ii], y[ii], [z[ii] for z in Z]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); wa = TT.WA.values[ok]
    rows.append(dict(metric=nm, GRACE="GSFC", tiles=int(ok.sum()), partial_rho=r0, ci_low=lo, ci_high=hi,
                     plain_rho=pd.Series(x).corr(pd.Series(y), method="spearman"),
                     WA_tiles=int(wa.sum()), WA_plain_rho=pd.Series(x[wa]).corr(pd.Series(y[wa]), method="spearman"),
                     passes=bool(r0 > 0 and lo > 0)))
T2 = pd.DataFrame(rows)
print("\nTest 2. Partial Spearman correlation across tiles (controls: change in total rain, 2002-13 mean rain)")
print(T2.round(3).to_string(index=False))

# ---------- 4) verdict under the decision rule (primary measure; JPL and CSR) ----------
t1 = T1[T1.metric == NAMES[0]].passes.all()
t2 = T2[(T2.metric == NAMES[0]) & T2.GRACE.isin(["JPL", "CSR"])].passes.all()
print("\nVerdict (primary metric only):")
print(f"  Test 1, heavy-pentad share rose beyond 2002-13 variability in West Africa & Sahel and Africa: {'PASS' if t1 else 'NOT PASSED'}")
print(f"  Test 2, larger rise where the gain beyond climate is larger, both GRACE solutions:          {'PASS' if t2 else 'NOT PASSED'}")
print("  => " + ("A rise in rainfall intensity is supported by both tests." if (t1 and t2) else
                "A rise in rainfall intensity is not supported by the decision rule (primary measure)."))

T1.to_csv(os.path.join(FIG, "TableS_intensity_test1.csv"), index=False)
T2.to_csv(os.path.join(FIG, "TableS_intensity_test2.csv"), index=False)
TT.drop(columns=["blk"]).to_csv(os.path.join(FIG, "intensity_tiles.csv"))
np.savez(os.path.join(DIN, "i3_metrics.npz"), chg_h95p=CHG[0], chg_h99d=CHG[1], chg_sdii=CHG[2],
         dP=dP, Pclim=Pclim, arid=arid, beyond_jpl=BJ, beyond_csr=BC, beyond_gsfc=BG, thr_p=THR_P["all"], thr_d=THR_D["all"])
print("Saved TableS_intensity_test1.csv, TableS_intensity_test2.csv and intensity_tiles.csv in", FIG)
