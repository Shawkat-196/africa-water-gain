"""Inputs, network and helpers shared by the LSTM scripts (15, 16 and 17).

GPCP v2.3 monthly rainfall (raw/gpcp/precip.mon.mean.nc) and CPC temperature from 1979
(s3_cpc_tas_1979_2026.npz, from 14_cpc_temperature_1979.py), both as anomalies relative to 1981-2010
normalised by their 1981-2010 standard deviation; 120-month input sequences; one LSTM layer (48 units)
and a two-layer output head that also sees latitude, mean rainfall and mean temperature.
"""
from common import *  # shared state: grid, masks, GRACE JPL target, climate features
import os, gc, time, numpy as np, pandas as pd, xarray as xr, warnings, torch, torch.nn as nn
from tqdm.auto import tqdm
warnings.filterwarnings("ignore", category=RuntimeWarning)
torch.set_num_threads(max(1, os.cpu_count() or 4)); torch.manual_seed(0); rng = np.random.default_rng(0)
L, NTRAIN, EPOCHS, BATCH, HID, LR_STEP = 120, 400_000, 15, 512, 48, 6          
FIG = str(FIG); os.makedirs(FIG, exist_ok=True)
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
Y   = np.asarray(YR, dtype=np.float32)
trm = np.asarray(tr3_c).astype(bool); usable = np.asarray(de3_c).astype(bool) | trm
WINDOWS = [(2002.0, 2006.0), (2006.0, 2010.0), (2010.0, 2014.0), (2014.0, 2018.0), (2018.0, 2022.0), (2022.0, 2026.8)]
WLAB = ["2002-05", "2006-09", "2010-13", "2014-17", "2018-21", "2022-26"]
wid = np.full(len(tyr), -1)
for k, (a0, b0) in enumerate(WINDOWS): wid[(tyr >= a0) & (tyr < b0)] = k
early, late, mid = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0, (tyr >= 2014.0) & (tyr < 2018.0)

# rainfall: GPCP v2.3 anomalies, normalised by the 1981-2010 spread
ds = xr.open_dataset(os.path.join(str(RAW), "gpcp", "precip.mon.mean.nc"), decode_times=False)
tv = np.asarray(ds["time"].values, dtype="float64"); good = np.isfinite(tv) & (np.abs(tv) < 1e7)
gtime = pd.Timestamp("1800-01-01") + pd.to_timedelta(tv[good], unit="D")
G = np.asarray(ds["precip"].values, dtype=np.float32)[good]; G[(G < 0) | (G > 1e4)] = np.nan
gi = np.abs(ds["lat"].values[None, :] - lat_c[:, None]).argmin(1); gj = np.abs(ds["lon"].values[None, :] - (lon_c[:, None] % 360)).argmin(1)
ds.close()
GF = G[:, gi, gj]; del G
gmoy = gtime.month.values; base = (gtime.year >= 1981) & (gtime.year <= 2010)
clim = np.stack([np.nanmean(GF[(gmoy == m) & base], 0) for m in range(1, 13)])
RA = GF - clim[gmoy - 1]; sd = np.nanstd(RA[base], 0); sd[~np.isfinite(sd) | (sd <= 0)] = 1.0
RN = np.nan_to_num(RA / sd).astype(np.float32); del GF, RA
tpos = pd.Index(gtime.strftime("%Y-%m")).get_indexer(t.strftime("%Y-%m"))

# temperature: CPC record from 1979, anomalies and spread from 1981-2010, on the GPCP month axis
zt = np.load(PROC / "s3_cpc_tas_1979_2026.npz")
TL, tl_months = zt["T"].astype(np.float32), pd.Index(zt["months"])
tl_moy = pd.to_datetime(tl_months, format="%Y-%m").month.values; tl_yr = pd.to_datetime(tl_months, format="%Y-%m").year.values
tbase = (tl_yr >= 1981) & (tl_yr <= 2010)
tclim = np.stack([np.nanmean(TL[(tl_moy == m) & tbase], 0) for m in range(1, 13)])
TA = TL - tclim[tl_moy - 1]; tsd = np.nanstd(TA[tbase], 0); tsd[~np.isfinite(tsd) | (tsd <= 0)] = 1.0
TNL_full = np.nan_to_num(TA / tsd).astype(np.float32); del TL, TA
gpos_t = tl_months.get_indexer(gtime.strftime("%Y-%m"))                         # temperature row for each GPCP month
TNL = np.zeros((len(gtime), ncell), np.float32); TNL[gpos_t >= 0] = TNL_full[gpos_t[gpos_t >= 0]]
print(f"Temperature input: {tl_months[0]} to {tl_months[-1]}; GPCP months without temperature: {(gpos_t < 0).sum()}")

NAMES = list(NAMES_RW); X0 = np.asarray(XR[0], dtype=np.float32)
pc = np.log1p(np.clip(np.nan_to_num(X0[:, NAMES.index("P_clim")]), 0, None)); tc = np.nan_to_num(X0[:, NAMES.index("T_clim")])
STAT = np.stack([lat_c / 90.0, (pc - pc.mean()) / (pc.std() + 1e-6), (tc - tc.mean()) / (tc.std() + 1e-6)], 1).astype(np.float32)
steps = np.arange(-(L - 1), 1)
def make_batch(cells, tms):
    gp = tpos[tms][:, None] + steps[None, :]
    r = RN[gp, cells[:, None]]
    tt = TNL[gp, cells[:, None]]                                                 # complete temperature sequence
    mo = gmoy[gp]
    x = np.stack([r, tt, np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)], -1).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(STAT[cells])
class Net(nn.Module):
    def __init__(self, nin=4, nst=3, h=HID):
        super().__init__()
        self.lstm = nn.LSTM(nin, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h + nst, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x, st):
        _, (hn, _) = self.lstm(x)
        return self.head(torch.cat([hn[-1], st], 1)).squeeze(1)

tr_cells = np.where(trm)[0]
okm = (tpos >= L - 1)
tt_i, cc_i = np.where(np.isfinite(Y[:, tr_cells]) & okm[:, None])
pair_c, pair_t = tr_cells[cc_i].astype(np.int32), tt_i.astype(np.int32); del tt_i, cc_i
print(f"Training pairs available: {len(pair_c):,}")


_la, _lo = lat_c, ((lon_c + 180) % 360) - 180
afr = (_lo >= -30) & (_lo < 60) & (_la < 35) & ~((_lo >= 35) & (_lo < 63) & (_la >= 12) & (_la < 35))
idxA = np.where(usable & afr)[0]; aw = area_c[idxA].astype("float64")

OBSA = {"JPL": Y[:, idxA],
        "CSR": np.asarray(np.load(os.path.join(str(PROC), "rw_target_grace_csr.npy"), mmap_mode="r")[:, idxA], dtype=np.float32),
        "GSFC": np.asarray(np.load(os.path.join(str(PROC), "rw_target_grace_gsfc.npy"), mmap_mode="r")[:, idxA], dtype=np.float32)}
YA = OBSA["JPL"]; ok_obs = np.isfinite(YA)
def series_km3(obsA, PA):
    R = obsA - PA
    for mth in range(1, 13):
        s = moy == mth; R[s] -= np.nanmean(R[s], axis=0, keepdims=True)
    X = R.astype("float64"); ok = np.isfinite(X)
    s = np.nansum(X * aw, 1) / np.maximum((ok * aw).sum(1), 1e-12) * aw.sum() * 1e-6
    s[ok.sum(1) == 0] = np.nan; return s
def total_km3(A):
    X = np.where(ok_obs, A, np.nan).astype("float64"); ok = np.isfinite(X)
    s = np.nansum(X * aw, 1) / np.maximum((ok * aw).sum(1), 1e-12) * aw.sum() * 1e-6; s[ok.sum(1) == 0] = np.nan; return s
def clim12(s): return np.array([np.nanmean(s[moy == m]) for m in range(1, 13)])
pre = (tyr >= 2002.0) & (tyr < 2018.0)
def deseason_detrend(s, m):
    z = s.copy()
    for mth in range(1, 13): z[moy == mth] -= np.nanmean(z[(moy == mth) & m])
    okk = m & np.isfinite(z); c = np.polyfit(tyr[okk], z[okk], 1); return z - np.polyval(c, tyr)
obs_tot = total_km3(YA); oc = clim12(obs_tot); oi = deseason_detrend(obs_tot, pre)
