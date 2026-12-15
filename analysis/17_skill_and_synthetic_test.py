"""Performance of the out-of-sample expectation at the grid-cell level and the synthetic recovery test
(Supplementary Tables 7 and 8).

Writes: TableS_cell_skill_africa.csv, s1t_lstm_window{0-5}.pt, s1t_pred_LWO_LSTM_africa.npy, TableS_synthetic_recovery.csv
Run after: 15_lstm_leave_one_window_out.py. Part B takes about 1 hour on a desktop CPU; trained windows are skipped on a rerun.
"""
from lstm_setup import *

# ---------- A) performance at the grid-cell level (Supplementary Table 7) ----------
t   = pd.to_datetime(pd.Index(np.asarray(months_rw)).astype(str).str[:7], format="%Y-%m")
tyr = t.year.values + (t.month.values - 0.5) / 12.0; moy = t.month.values
early, late, pre = (tyr >= 2002.0) & (tyr < 2014.0), tyr >= 2022.0, (tyr >= 2002.0) & (tyr < 2018.0)
usable = np.asarray(de3_c).astype(bool) | np.asarray(tr3_c).astype(bool)
_la, _lo = np.asarray(lat_c), ((np.asarray(lon_c) + 180) % 360) - 180
afr = (_lo >= -30) & (_lo < 60) & (_la < 35) & ~((_lo >= 35) & (_lo < 63) & (_la >= 12) & (_la < 35))
idxA = np.where(usable & afr)[0]; awA = np.asarray(area_c)[idxA].astype("float64")
def ld(fn): return np.load(os.path.join(str(PROC), fn), mmap_mode="r")
YA = np.asarray(np.asarray(YR)[:, idxA], dtype=np.float32)

# ---- (1) grid-cell skill ----
MOD = {"Gradient boosting (Q5)": np.asarray(ld("q5_pred_LWO_GPCPlong.npy")[:, idxA], dtype=np.float32),
       "LSTM": np.load(os.path.join(str(PROC), "l3t_pred_LWO_LSTM_africa.npy"))}
def deseason_m(A, m):
    B = A.copy()
    for mth in range(1, 13):
        s = (moy == mth) & m; B[(moy == mth)] -= np.nanmean(A[s], axis=0, keepdims=True)
    return B
def cell_scores(O, P, m):
    O, P = O[m].astype("float64"), P[m].astype("float64"); ok = np.isfinite(O) & np.isfinite(P)
    O, P = np.where(ok, O, np.nan), np.where(ok, P, np.nan); n = ok.sum(0)
    om, pm = np.nanmean(O, 0), np.nanmean(P, 0)
    cov = np.nanmean((O - om) * (P - pm), 0); so, sp = np.nanstd(O, 0), np.nanstd(P, 0)
    r = cov / (so * sp); nse = 1 - np.nansum((O - P) ** 2, 0) / np.nansum((O - om) ** 2, 0)
    good = n >= 60; return r[good], nse[good]
def totA(A):
    X = np.where(np.isfinite(YA), A, np.nan).astype("float64"); ok = np.isfinite(X)
    s = np.nansum(X * awA, 1) / np.maximum((ok * awA).sum(1), 1e-12) * awA.sum() * 1e-6; s[ok.sum(1) == 0] = np.nan; return s
rowsA = []
for name, P in MOD.items():
    for plab, m in (("2002-2017", pre), ("2002-2026", tyr >= 2002.0)):
        r1, n1 = cell_scores(YA, P, m); r2, n2 = cell_scores(deseason_m(YA, m), deseason_m(P, m), m)
        o, p = totA(YA)[m], totA(P)[m]; ok = np.isfinite(o) & np.isfinite(p)
        rowsA.append(dict(model=name, period=plab, cells=len(r1), median_r=np.nanmedian(r1), median_NSE=np.nanmedian(n1),
                          pct_cells_NSE_gt0=100 * np.mean(n1 > 0), median_r_deseason=np.nanmedian(r2),
                          median_NSE_deseason=np.nanmedian(n2), africa_total_r=np.corrcoef(o[ok], p[ok])[0, 1],
                          africa_total_NSE=1 - np.sum((o[ok] - p[ok]) ** 2) / np.sum((o[ok] - o[ok].mean()) ** 2)))
tabA = pd.DataFrame(rowsA); pd.set_option("display.width", 260)
print("Supplementary Table 7: skill of the out-of-sample expectation in Africa")
print(tabA.round(2).to_string(index=False))
tabA.to_csv(os.path.join(FIG, "TableS_cell_skill_africa.csv"), index=False)


# ---------- B) synthetic recovery test (Supplementary Table 8) ----------
# A gain rising linearly from 0 in 2019 to 50 mm in 2022 is added to every usable African grid cell, the six
# leave-one-window-out LSTMs are retrained on the altered targets with unchanged settings, and the recovered
# gain is compared with the planted one.
torch.manual_seed(0); rng = np.random.default_rng(0)
TAGS = "s1t"
INJ_MM, INJ_START, INJ_FULL = 50.0, 2019.0, 2022.0
ramp = (np.clip((tyr - INJ_START) / (INJ_FULL - INJ_START), 0, 1) * INJ_MM).astype(np.float32)
YS = Y.copy(); YS[:, idxA] += ramp[:, None]
inj_km3 = float(np.mean(ramp[late]) * aw.sum() * 1e-6)
print(f"Planted gain: ramp {INJ_START:.0f}-{INJ_FULL:.0f} to {INJ_MM:.0f} mm over usable Africa = {inj_km3:.0f} km3 in 2022-26")
t_start = time.time()
for k in range(len(WINDOWS)):
    fpt = os.path.join(str(PROC), f"{TAGS}_lstm_window{k}.pt")
    sel = np.where(wid[pair_t] != k)[0]; sel = rng.choice(sel, min(NTRAIN, len(sel)), replace=False)
    if os.path.exists(fpt):
        print(f"window {WLAB[k]}: model already trained - skipped"); continue
    c_k, t_k = pair_c[sel], pair_t[sel]; y_k = torch.from_numpy(YS[t_k, c_k] / 100.0)
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=2e-3); lossf = nn.SmoothL1Loss()
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_STEP, gamma=0.5)
    for ep in range(EPOCHS):
        perm = rng.permutation(len(c_k)); totl = 0.0; t0 = time.time()
        for b in tqdm(range(0, len(perm), BATCH), desc=f"synthetic window {WLAB[k]} epoch {ep+1}/{EPOCHS}", leave=False):
            j = perm[b:b + BATCH]; xb, sb = make_batch(c_k[j], t_k[j])
            opt.zero_grad(); loss = lossf(net(xb, sb), y_k[j]); loss.backward(); opt.step(); totl += loss.item() * len(j)
        sched.step()
        print(f"synthetic window {WLAB[k]} epoch {ep+1}: loss {totl/len(c_k):.4f} ({time.time()-t0:.0f} s)")
    torch.save(net.state_dict(), fpt); del net, opt; gc.collect()
print(f"Training finished ({(time.time()-t_start)/60:.0f} min this run)")
FPS = os.path.join(str(PROC), f"{TAGS}_pred_LWO_LSTM_africa.npy")
if os.path.exists(FPS):
    PS = np.load(FPS); print("Loaded saved predictions of the synthetic run")
else:
    PS = np.full((len(tyr), len(idxA)), np.nan, np.float32)
    for k in range(len(WINDOWS)):
        net = Net(); net.load_state_dict(torch.load(os.path.join(str(PROC), f"{TAGS}_lstm_window{k}.pt"))); net.eval()
        mm = np.where((wid == k) & okm)[0]
        cc, tm = np.meshgrid(np.arange(len(idxA)), mm); cc, tm = cc.ravel(), tm.ravel()
        out = np.empty(len(cc), np.float32)
        with torch.no_grad():
            for b in tqdm(range(0, len(cc), 4096), desc=f"predict synthetic, window {WLAB[k]}", leave=False):
                xb, sb = make_batch(idxA[cc[b:b + 4096]], tm[b:b + 4096]); out[b:b + 4096] = net(xb, sb).numpy() * 100.0
        PS[tm, cc] = out
    np.save(FPS, PS); print("Saved", os.path.basename(FPS))
P3T = np.load(os.path.join(str(PROC), "l3t_pred_LWO_LSTM_africa.npy")); YSA = YS[:, idxA]
def excess(s): return np.nanmean(s[late]) - np.nanmean(s[early])
s_real, s_syn = series_km3(YA, P3T), series_km3(YSA, PS)
e_real, e_syn = excess(s_real), excess(s_syn)
p_shift = total_km3(PS) - total_km3(P3T)
rec = 100 * (e_syn - e_real) / inj_km3
wins = [np.nanmean(s_syn[wid == k]) - np.nanmean(s_syn[early]) - (np.nanmean(s_real[wid == k]) - np.nanmean(s_real[early])) for k in range(len(WINDOWS))]
truth = [np.mean(ramp[wid == k]) * aw.sum() * 1e-6 for k in range(len(WINDOWS))]
print("\nSYNTHETIC RECOVERY TEST (LSTM, GRACE JPL, usable Africa)")
print(f"   planted gain, 2022-26 minus 2002-13          : {inj_km3:8.0f} km3")
print(f"   excess without planted gain (15_lstm_...)      : {e_real:8.0f} km3")
print(f"   excess with planted gain                     : {e_syn:8.0f} km3")
print(f"   recovered                                    : {e_syn - e_real:8.0f} km3  = {rec:.0f}% of the planted gain")
print(f"   expectation moved by (2022-26 / 2002-13 mean): {np.nanmean(p_shift[late]):+.0f} / {np.nanmean(p_shift[early]):+.0f} km3")
print("\n   by window (km3):")
print(pd.DataFrame({"window": WLAB, "planted": np.round(truth), "recovered": np.round(wins)}).to_string(index=False))
pd.DataFrame([dict(planted_km3=inj_km3, excess_real_km3=e_real, excess_synthetic_km3=e_syn, recovered_km3=e_syn - e_real,
                   recovered_pct=rec, expectation_shift_late_km3=np.nanmean(p_shift[late]),
                   expectation_shift_early_km3=np.nanmean(p_shift[early]))]).to_csv(os.path.join(FIG, "TableS_synthetic_recovery.csv"), index=False)
print("Saved TableS_synthetic_recovery.csv in", FIG)
