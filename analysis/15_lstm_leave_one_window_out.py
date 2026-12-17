"""Leave-one-window-out LSTM (Table 1, Supplementary Table 5).

GPCP rainfall and CPC temperature from 1979, 120-month sequences, 15 epochs on 400,000 grid-cell months per
window (learning rate 2e-3, halved every 6 epochs). Each window is predicted by the model trained without it.
Writes: l3t_lstm_window{0-5}.pt, l3t_pred_LWO_LSTM_africa.npy (+ _cells.npy), TableS_lstm_leave_one_window_out.csv
Run after: 14_cpc_temperature_1979.py. About 1 hour on a desktop CPU; trained windows are skipped on a rerun.
"""
from lstm_setup import *
TAG = "l3t"

t_start = time.time()
for k in range(len(WINDOWS)):
    fpt = os.path.join(str(PROC), f"{TAG}_lstm_window{k}.pt")
    if os.path.exists(fpt):
        print(f"window {WLAB[k]}: model already trained - skipped"); continue
    sel = np.where(wid[pair_t] != k)[0]; sel = rng.choice(sel, min(NTRAIN, len(sel)), replace=False)
    c_k, t_k = pair_c[sel], pair_t[sel]; y_k = torch.from_numpy(Y[t_k, c_k] / 100.0)
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=2e-3); lossf = nn.SmoothL1Loss()
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_STEP, gamma=0.5)
    for ep in range(EPOCHS):
        perm = rng.permutation(len(c_k)); tot = 0.0; t0 = time.time()
        for b in tqdm(range(0, len(perm), BATCH), desc=f"window {WLAB[k]} epoch {ep+1}/{EPOCHS}", leave=False):
            j = perm[b:b + BATCH]; xb, sb = make_batch(c_k[j], t_k[j])
            opt.zero_grad(); loss = lossf(net(xb, sb), y_k[j]); loss.backward(); opt.step(); tot += loss.item() * len(j)
        sched.step()
        print(f"window {WLAB[k]} epoch {ep+1}: loss {tot/len(c_k):.4f} ({time.time()-t0:.0f} s)")
    torch.save(net.state_dict(), fpt); del net, opt; gc.collect()
print(f"Training finished ({(time.time()-t_start)/60:.0f} min this run)")

FPRED = os.path.join(str(PROC), f"{TAG}_pred_LWO_LSTM_africa.npy")
if os.path.exists(FPRED):
    PL3T = np.load(FPRED); print("Loaded saved l3t predictions")
else:
    PL3T = np.full((len(tyr), len(idxA)), np.nan, np.float32)
    for k in range(len(WINDOWS)):
        net = Net(); net.load_state_dict(torch.load(os.path.join(str(PROC), f"{TAG}_lstm_window{k}.pt"))); net.eval()
        mm = np.where((wid == k) & okm)[0]
        cc, tm = np.meshgrid(np.arange(len(idxA)), mm); cc, tm = cc.ravel(), tm.ravel()
        out = np.empty(len(cc), np.float32)
        with torch.no_grad():
            for b in tqdm(range(0, len(cc), 4096), desc=f"predict Africa, window {WLAB[k]}", leave=False):
                xb, sb = make_batch(idxA[cc[b:b + 4096]], tm[b:b + 4096]); out[b:b + 4096] = net(xb, sb).numpy() * 100.0
        PL3T[tm, cc] = out
    np.save(FPRED, PL3T); print("Saved", os.path.basename(FPRED))

np.save(os.path.join(str(PROC), f"{TAG}_pred_LWO_LSTM_africa_cells.npy"), idxA)

# ---- Table 1 row, Supplementary Table 5 ----
MOD = {"LSTM, leave-one-window-out": PL3T}
rows, wins = [], {}
for name, P in MOD.items():
    r = dict(model=name)
    for g, O in OBSA.items():
        s = series_km3(O, P); r[g] = np.nanmean(s[late]) - np.nanmean(s[early])
        if g == "JPL":
            z = pd.Series(s).rolling(12, center=True, min_periods=6).mean().values; r["two_sigma"] = 2 * np.nanstd(z[early])
            wins[name] = [np.nanmean(s[wid == k]) - np.nanmean(s[early]) for k in range(len(WINDOWS))]
    pt = total_km3(P); pcy = clim12(pt); pi = deseason_detrend(pt, pre); okp = pre & np.isfinite(oi) & np.isfinite(pi)
    r_cell = []
    for j in range(len(idxA)):
        o, p = YA[:, j], P[:, j]; m = np.isfinite(o) & np.isfinite(p)
        if m.sum() >= 60: r_cell.append(np.corrcoef(o[m], p[m])[0, 1])
    r.update(expected_change=np.nanmean(pt[late]) - np.nanmean(pt[early]), seasonal_r=np.corrcoef(oc, pcy)[0, 1],
             seasonal_amplitude_ratio=(pcy.max() - pcy.min()) / (oc.max() - oc.min()),
             median_cell_r=np.nanmedian(r_cell), interannual_r_2002_17=np.corrcoef(oi[okp], pi[okp])[0, 1])
    r["JPL_per_error"] = r["JPL"] / r["two_sigma"]; rows.append(r)
tab32 = pd.DataFrame(rows); pd.set_option("display.width", 260)
print("\nAfrica, leave-one-window-out LSTM: storage change beyond climate 2022-26 minus 2002-13 (km3) and skill")
print(tab32.round(2).to_string(index=False))
print("\nWindow residuals relative to 2002-13, GRACE JPL (km3)")
print(pd.DataFrame({"window": WLAB, **{k: np.round(v) for k, v in wins.items()}}).to_string(index=False))
tab32.to_csv(os.path.join(FIG, "TableS_lstm_leave_one_window_out.csv"), index=False)
