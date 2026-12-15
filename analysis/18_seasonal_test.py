"""Seasonal test: dry-season minimum and wet-season maximum (Supplementary Table 12).

Writes: TableS_seasonal_mechanism_3month.csv
Run after: 10_grace_csr.py, 12_gbm_cpc_gpcp.py
"""
# ===== seasonal mechanism test with noise-reduced extremes (3 lowest / 3 highest months), JPL and CSR =====
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
if "YR" not in globals():
    from common import *  # shared state: grid, masks, GRACE JPL target, climate features
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
yrv = t.year.values
idx = AFRICA_IDX.copy(); aw = area_c[idx].astype("float64")
YA  = np.asarray(np.asarray(YR)[:, idx], dtype=np.float32)
YCA = np.asarray(np.load(os.path.join(str(PROC), "rw_target_grace_csr.npy"), mmap_mode="r")[:, idx], dtype=np.float32)
YGA = np.asarray(np.load(os.path.join(str(PROC), "rw_target_grace_gsfc.npy"), mmap_mode="r")[:, idx], dtype=np.float32)
P5  = np.asarray(np.load(os.path.join(str(PROC), "q5_pred_LWO_GPCPlong.npy"), mmap_mode="r")[:, idx], dtype=np.float32)

years = np.arange(2003, 2026)
E_y, L_y = years <= 2013, (years >= 2022) & (years <= 2025)
def annual3(A, obs):                                # years x cells: mean of 3 lowest, all, 3 highest months
    A = np.where(np.isfinite(obs), A, np.nan)
    lo = np.full((len(years), A.shape[1]), np.nan); me = lo.copy(); hi = lo.copy()
    for i, y in enumerate(years):
        X = A[yrv == y]; ok = np.isfinite(X).sum(0) >= 10
        lo_s = np.sort(np.where(np.isfinite(X), X, np.inf), 0)[:3]
        hi_s = -np.sort(-np.where(np.isfinite(X), X, -np.inf), 0)[:3]
        lo[i, ok] = lo_s[:, ok].mean(0); hi[i, ok] = hi_s[:, ok].mean(0); me[i, ok] = np.nanmean(X[:, ok], 0)
    return lo, me, hi
def change_mm(S): return np.nanmean(S[L_y], 0) - np.nanmean(S[E_y], 0)
beyond = {}
for prod, O in (("JPL", YA), ("CSR", YCA), ("GSFC", YGA)):
    o = [change_mm(s) for s in annual3(O, O)]; p = [change_mm(s) for s in annual3(P5, O)]
    beyond[prod] = [oo - pp for oo, pp in zip(o, p)]

_la, _lo = lat_c[idx], ((lon_c[idx] + 180) % 360) - 180
AFR = {"West Africa & Sahel": (4.0, 20.0, -18.0, 26.0), "East African lakes": (-12.0, 4.0, 28.0, 38.0),
       "Congo basin": (-8.0, 4.0, 12.0, 28.0), "Ethiopia & Horn": (4.0, 15.0, 35.0, 52.0),
       "Sudd & White Nile": (4.0, 12.0, 26.0, 35.0), "Southern Africa": (-35.0, -12.0, 10.0, 41.0),
       "Sahara": (20.0, 35.0, -18.0, 35.0)}
SUBA = np.full(len(idx), "", dtype=object)
for nm, (a0, a1, o0, o1) in AFR.items():
    SUBA[(SUBA == "") & (_la >= a0) & (_la < a1) & (_lo >= o0) & (_lo < o1)] = nm
def km3(v, m): return float(np.nansum(v[m] * aw[m]) * 1e-6)
rows = []
for nm in ["ALL AFRICA"] + list(AFR):
    m = np.ones(len(idx), bool) if nm == "ALL AFRICA" else (SUBA == nm)
    r = dict(subregion=nm)
    for prod in ("JPL", "CSR", "GSFC"):
        lo_, me_, hi_ = (km3(v, m) for v in beyond[prod])
        r.update({f"{prod}_low": lo_, f"{prod}_mean": me_, f"{prod}_peak": hi_, f"{prod}_ratio": lo_ / hi_ if hi_ else np.nan})
    r["ratio_gap"] = abs(r["JPL_ratio"] - r["CSR_ratio"])                                    # the decision rule (JPL vs CSR)
    rr = [r[f"{g}_ratio"] for g in ("JPL", "CSR", "GSFC")]; r["ratio_gap_three"] = max(rr) - min(rr)   # all three solutions
    rows.append(r)
tabM = pd.DataFrame(rows); pd.set_option("display.width", 260)
print("Beyond climate, 2022-25 vs 2003-13 (km3). low = mean of 3 lowest months, peak = mean of 3 highest months")
print(tabM.round(2).to_string(index=False))
key = tabM[tabM.subregion.isin(["ALL AFRICA", "West Africa & Sahel"])]
agree = bool((key.ratio_gap <= 0.2).all())
print("GSFC is shown for comparison; largest gap among the three solutions:", key.ratio_gap_three.round(2).tolist())
print("\nDecision rule (ratio gap <= 0.2 for ALL AFRICA and West Africa & Sahel):",
      "JPL and CSR AGREE -> report the mechanism" if agree else "JPL and CSR still DISAGREE -> mechanism unresolved, discussion only")
tabM.to_csv(os.path.join(str(FIG), "TableS_seasonal_mechanism_3month.csv"), index=False)
print("Saved TableS_seasonal_mechanism_3month.csv")
