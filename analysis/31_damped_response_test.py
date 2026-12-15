"""How much of the African gain could a damped response to rainfall explain? (Supplementary Table 15)

The link between the monthly African residual (observed minus expected storage, seasonal cycle removed) and the mean
rainfall anomaly of the preceding 12 and 36 months is fitted in 2002-2013, before the gain, and applied to the
rainfall change between 2002-2013 and 2022-2026. Done for the GPCP- and CHIRPS-driven leave-one-window-out models
with 10-year memory and GRACE JPL, CSR and GSFC.
Writes: TableS_damped_response.csv
Run after: 11_grace_gsfc.py, 12_gbm_cpc_gpcp.py, 13_gbm_chirps.py (no training; under a minute)
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
import os, numpy as np, pandas as pd, xarray as xr, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 220)

idx = AFRICA_IDX.copy(); aw = area_c[idx].astype("float64")
mon = pd.Index(np.asarray(months_rw)).astype(str).str[:7]
t = pd.to_datetime(mon, format="%Y-%m"); tyr = t.year.values + (t.month.values - 0.5) / 12; moy = t.month.values
early, late = (tyr >= 2002) & (tyr < 2014), tyr >= 2022
def ld(fn): return np.asarray(np.load(os.path.join(str(PROC), fn), mmap_mode="r")[:, idx], dtype="float64")
OBS = {"JPL": np.asarray(YR[:, idx], dtype="float64"), "CSR": ld("rw_target_grace_csr.npy"), "GSFC": ld("rw_target_grace_gsfc.npy")}
PRED = {"GPCP": ld("q5_pred_LWO_GPCPlong.npy"), "CHIRPS": ld("q7_pred_LWO_CHIRPS.npy")}

def resid_km3(O, P):                     # deseasonalised African residual, km3
    R = O - P
    for m in range(1, 13):
        s = moy == m; R[s] -= np.nanmean(R[s], axis=0, keepdims=True)
    ok = np.isfinite(R); s = np.nansum(np.where(ok, R, 0) * aw, 1) / np.maximum((ok * aw).sum(1), 1e-12) * aw.sum() * 1e-6
    s[ok.sum(1) < 0.5 * len(idx)] = np.nan; return s

# ---- African rainfall anomalies (mm/month, relative to 1981-2010 calendar months) ----
def anomaly(series, months):
    s = pd.Series(series, index=pd.PeriodIndex(months, freq="M"))
    base = s[(s.index.year >= 1981) & (s.index.year <= 2010)]
    return s - base.groupby(base.index.month).mean().reindex(s.index.month).values
ds = xr.open_dataset(os.path.join(str(RAW), "gpcp", "precip.mon.mean.nc"), decode_times=False)
glat, glon = ds["lat"].values, ds["lon"].values % 360
iy = np.abs(glat[None, :] - lat_c[idx][:, None]).argmin(1); ix = np.abs(glon[None, :] - (lon_c[idx] % 360)[:, None]).argmin(1)
pr = ds["precip"].values[:, iy, ix].astype("float64")                          # mm/day
units = ds["time"].attrs.get("units", "days since 1800-01-01")
ref = pd.Timestamp(units.split("since")[1].strip().split()[0])
gmon = (ref + pd.to_timedelta(ds["time"].values, unit="D")).strftime("%Y-%m")
RAIN = {"GPCP": anomaly(np.nansum(pr * aw, 1) / aw.sum() * 30.4, gmon)}
CH = ld("q7_chirps_cells.npy"); cmon = np.load(os.path.join(str(PROC), "q7_chirps_cells_months.npy")).astype(str)
okc = np.isfinite(CH); RAIN["CHIRPS"] = anomaly(np.nansum(np.where(okc, CH, 0) * aw, 1) / np.maximum((okc * aw).sum(1), 1e-12), cmon)
def trailing(rs, k):                     # mean rain anomaly over the preceding k months, on the GRACE month axis
    return rs.rolling(k, min_periods=int(0.8 * k)).mean().reindex(pd.PeriodIndex(mon, freq="M")).values
def beyond(s): return np.nanmean(s[late]) - np.nanmean(s[early])

rows = []
for rn, P in PRED.items():
    for gn, O in OBS.items():
        r = resid_km3(O, P); gain = beyond(r)
        for wn, ks in {"12-month": [12], "36-month": [36], "12+36-month": [12, 36]}.items():
            X = np.column_stack([np.ones(len(r))] + [trailing(RAIN[rn], k) for k in ks])
            ok = early & np.isfinite(r) & np.isfinite(X).all(1)
            coef = np.linalg.lstsq(X[ok], r[ok], rcond=None)[0]
            r2 = 1 - np.sum((r[ok] - X[ok] @ coef) ** 2) / np.sum((r[ok] - r[ok].mean()) ** 2)
            contrib = sum(coef[1 + i] * (np.nanmean(X[late, 1 + i]) - np.nanmean(X[early, 1 + i])) for i in range(len(ks)))
            rows.append(dict(rain=rn, grace=gn, window=wn, gain_km3=gain, R2_2002_13=r2,
                             rain_change_mm_month=np.nanmean(X[late, 1]) - np.nanmean(X[early, 1]),
                             damped_response_km3=contrib, share_pct=100 * contrib / gain))
T = pd.DataFrame(rows)
print("Supplementary Table 15: part of the 2022-26 gain beyond climate that a damped response to rainfall could explain")
print(T.round(2).to_string(index=False))
S = T.groupby(["rain", "grace"], sort=False).agg(gain=("gain_km3", "first"), R2_min=("R2_2002_13", "min"), R2_max=("R2_2002_13", "max"),
                                                 km3_min=("damped_response_km3", "min"), km3_max=("damped_response_km3", "max"),
                                                 pct_min=("share_pct", "min"), pct_max=("share_pct", "max"))
print("\nRanges over the three rainfall windows:"); print(S.round(2).to_string())
T.to_csv(os.path.join(str(FIG), "TableS_damped_response.csv"), index=False); print("Saved TableS_damped_response.csv in", FIG)
