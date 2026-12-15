"""Forward-design LSTM trained on 2002-2013 only and applied to all later months (Table 1, Fig. 3).

Same inputs and network as the leave-one-window-out LSTM (lstm_setup.py).
Writes: f1t_lstm_forward.pt, f1t_pred_forward_LSTM_africa.npy, TableS_lstm_forward.csv
Run after: 14_cpc_temperature_1979.py. About 10-15 minutes on a desktop CPU.
"""
from lstm_setup import *
torch.manual_seed(0); rng = np.random.default_rng(0)
TAGF = "f1t"
tt_i, cc_i = np.where(np.isfinite(Y[:, tr_cells]) & (okm & early)[:, None])
pair_cf, pair_tf = tr_cells[cc_i].astype(np.int32), tt_i.astype(np.int32); del tt_i, cc_i
print(f"Training pairs (2002-2013 only): {len(pair_cf):,}")
fpt = os.path.join(str(PROC), f"{TAGF}_lstm_forward.pt")
if os.path.exists(fpt):
    print("forward model already trained - skipped")
else:
    sel = rng.choice(len(pair_cf), min(NTRAIN, len(pair_cf)), replace=False)
    c_k, t_k = pair_cf[sel], pair_tf[sel]; y_k = torch.from_numpy(Y[t_k, c_k] / 100.0)
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=2e-3); lossf = nn.SmoothL1Loss()
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=LR_STEP, gamma=0.5); t_start = time.time()
    for ep in range(EPOCHS):
        perm = rng.permutation(len(c_k)); totl = 0.0; t0 = time.time()
        for b in tqdm(range(0, len(perm), BATCH), desc=f"forward epoch {ep+1}/{EPOCHS}", leave=False):
            j = perm[b:b + BATCH]; xb, sb = make_batch(c_k[j], t_k[j])
            opt.zero_grad(); loss = lossf(net(xb, sb), y_k[j]); loss.backward(); opt.step(); totl += loss.item() * len(j)
        sched.step()
        print(f"epoch {ep+1}: loss {totl/len(c_k):.4f} ({time.time()-t0:.0f} s)")
    torch.save(net.state_dict(), fpt); del net, opt; gc.collect()
    print(f"Training finished ({(time.time()-t_start)/60:.0f} min)")
FPREDF = os.path.join(str(PROC), f"{TAGF}_pred_forward_LSTM_africa.npy")
if os.path.exists(FPREDF):
    PF1T = np.load(FPREDF); print("Loaded saved f1t predictions")
else:
    net = Net(); net.load_state_dict(torch.load(fpt)); net.eval()
    mm = np.where(okm & (wid >= 0))[0]
    PF1T = np.full((len(tyr), len(idxA)), np.nan, np.float32)
    cc, tm = np.meshgrid(np.arange(len(idxA)), mm); cc, tm = cc.ravel(), tm.ravel()
    out = np.empty(len(cc), np.float32)
    with torch.no_grad():
        for b in tqdm(range(0, len(cc), 4096), desc="predict Africa, all months", leave=False):
            xb, sb = make_batch(idxA[cc[b:b + 4096]], tm[b:b + 4096]); out[b:b + 4096] = net(xb, sb).numpy() * 100.0
    PF1T[tm, cc] = out; np.save(FPREDF, PF1T); print("Saved", os.path.basename(FPREDF))

MODF = {"LSTM, forward": PF1T}
rows, wins = [], {}
for name, P in MODF.items():
    r = dict(model=name)
    for g, O in OBSA.items():
        s = series_km3(O, P); r[g] = np.nanmean(s[late]) - np.nanmean(s[early])
        if g == "JPL":
            z = pd.Series(s).rolling(12, center=True, min_periods=6).mean().values
            r["resid_2014_17"] = np.nanmean(s[mid]) - np.nanmean(s[early]); r["two_sigma_2014_17"] = 2 * np.nanstd(z[mid])
            wins[name] = [np.nanmean(s[wid == k]) - np.nanmean(s[early]) for k in range(len(WINDOWS))]
    pt = total_km3(P); r["expected_change"] = np.nanmean(pt[late]) - np.nanmean(pt[early]); rows.append(r)
tab33 = pd.DataFrame(rows)
print("\nAfrica, forward LSTM (trained on 2002-13): storage change beyond climate 2022-26 minus 2002-13 (km3)")
print(tab33.round(2).to_string(index=False))
print("\nWindow residuals relative to 2002-13, GRACE JPL (km3)")
print(pd.DataFrame({"window": WLAB, **{k: np.round(v) for k, v in wins.items()}}).to_string(index=False))
tab33.to_csv(os.path.join(FIG, "TableS_lstm_forward.csv"), index=False)
print("Saved TableS_lstm_forward.csv in", FIG)
