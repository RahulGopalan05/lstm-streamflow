"""Regional LSTMs. Usage: python train.py <run-name> ...   e.g. F_Q_phys_s0, P_noQ_lstm_s3, F_Q_lstm_y6_s1
 rainfall  F = nothing from the target day is used | P = target-day weather known to EVERY model (perfect forecast)
 discharge Q = observed flow up to t-1 is an input | noQ = it is not
 model     lstm = data only | phys = + GR4J states and forecast as inputs | resid = phys inputs, predicts GR4J's error
 yN        only the last N training years (GR4J recalibrated on the same years);  hN / dN = hidden size / dropout %"""
import sys, time, json, numpy as np, pandas as pd, torch, torch.nn as nn, hydro as h
L, WARM_TR, WARM_EV, BATCH, MAX_EP, PATIENCE = 365, 120, 180, 64, 40, 8
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
Z = {k: v for k, v in np.load(h.OUT / 'prepared.npz').items()}
DOY = h.DATES.dayofyear.values

def parse(name):
    p = name.split('_'); c = dict(rain=p[0], q=p[1] == 'Q', model=p[2], years=24, hidden=256, drop=.2, seed=0)
    for x in p[3:]: c[dict(y='years', h='hidden', d='drop', s='seed')[x[0]]] = int(x[1:]) / (100 if x[0] == 'd' else 1)
    for k in ('years', 'hidden', 'seed'): c[k] = int(c[k])
    assert c['rain'] in 'FP' and p[1] in ('Q', 'noQ') and c['model'] in ('lstm', 'phys', 'resid'); return c

def lag(x): return np.concatenate([x[:, :1], x[:, :-1]], 1)          # value of the previous day

def static(tr):
    a = h.attrs().loc[Z['ids']]; P, E = Z['met'][:, tr, 0], Z['pet'][:, tr]
    s = pd.DataFrame({k: a[k] for k in ('elev_mean', 'slope_mean', 'dpsbar', 'trees_frac', 'crops_frac', 'lai_max', 'soil_depth',
        'sand_frac_top', 'clay_frac_top', 'soil_awc_top', 'geol_porosity', 'geol_permeability')})
    s['log_area'] = np.log(a.ghi_area); s['log_storage'] = np.log1p(a.total_storage.fillna(0) / a.ghi_area)
    s['p_mean'] = P.mean(1); s['pet_mean'] = E.mean(1); s['aridity'] = E.mean(1) / P.mean(1)
    s['wet_day_frac'] = (P > 1).mean(1); s['p_cv'] = P.std(1) / P.mean(1)      # climate indices: training years only
    s = s.fillna(s.median()); return ((s - s.mean()) / s.std()).values

def build(c):
    tr = h.period((2005 - c['years'], 2004)); Q, ny = Z['Q'], c['years']; G, T = Q.shape
    sd = np.array([np.nanstd(q[tr]) for q in Q])[:, None]; now = c['rain'] == 'P'
    X = [np.sqrt(Z['met'][:, :, :1]), Z['met'], Z['pet'][:, :, None]]
    if c['model'] != 'lstm':
        q0 = Z[f'Qsim{ny}'] / sd; X += [np.stack([q0, np.log(q0 + .01), Z[f'Ssim{ny}'] / Z[f'par{ny}'][:, :1], Z[f'Rsim{ny}'] / Z[f'par{ny}'][:, 2:3]], -1)]
    X = np.concatenate(X, -1); X = X if now else lag(X)
    fc = Z[f'Qsim{ny}'] if now else Z[f'Qfc{ny}']
    if c['model'] != 'lstm': X = np.concatenate([X, (fc / sd)[..., None]], -1)
    m, s = X[:, tr].mean((0, 1)), X[:, tr].std((0, 1)); X = (X - m) / s
    if c['q']:
        ql = lag(Q); ql[:, 0] = np.nan; ok = ~np.isnan(ql); v = np.where(ok, ql, 0) / sd
        X = np.concatenate([X, np.stack([v, np.where(ok, np.log(v + .01), 0) / 2, ok], -1)], -1)
    t = np.broadcast_to(np.stack([np.sin(2 * np.pi * DOY / 365.25), np.cos(2 * np.pi * DOY / 365.25)], -1), (G, T, 2))
    X = np.concatenate([X, t, np.broadcast_to(static(tr)[:, None], (G, T, 19))], -1).astype('f4'); assert np.isfinite(X).all()
    base = fc if c['model'] == 'resid' else np.zeros_like(Q)
    return X, ((Q - base) / sd).astype('f4'), base, sd, tr

class Net(nn.Module):
    def __init__(s, n, hid, drop):
        super().__init__(); s.inp = nn.Linear(n, 64); s.lstm = nn.LSTM(64, hid, batch_first=True); s.drop = nn.Dropout(drop); s.out = nn.Linear(hid, 1)
        with torch.no_grad(): s.lstm.bias_hh_l0[hid:2 * hid] = 3.          # start with long memory
    def forward(s, x): return s.out(s.drop(s.lstm(torch.tanh(s.inp(x)))[0]))[..., 0]

def windows(X, g, s): return X[g[:, None], s[:, None] + torch.arange(L, device=X.device)]

@torch.no_grad()
def predict(net, X, t0, t1):
    """Predict days t0..t1-1 from overlapping windows; the first WARM_EV days of each window are discarded."""
    net.eval(); G = X.shape[0]; out = torch.full((G, t1 - t0), float('nan'), device=X.device); st = []
    s = t0 - WARM_EV
    while s + WARM_EV < t1: st.append(min(s, t1 - L)); s += L - WARM_EV
    for s in st:
        y = net(X[:, s:s + L]); a = max(s + WARM_EV, t0); out[:, a - t0:s + L - t0] = y[:, a - s:]
    assert torch.isfinite(out).all(); return out

def run(name):
    f = h.OUT / f'runs/{name}.npz'
    if f.exists(): return
    f.parent.mkdir(parents=True, exist_ok=True); c = parse(name); t = time.time(); X, y, base, sd, tr = build(c)
    torch.manual_seed(c['seed']); rng = np.random.default_rng(c['seed']); X, y = torch.tensor(X, device=dev), torch.tensor(y, device=dev)
    net = Net(X.shape[-1], c['hidden'], c['drop']).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
    i = np.where(tr)[0]; lo, hi = i[0] - WARM_TR, i[-1] + 1 - L; G = len(y); v0, v1 = np.where(h.period(h.VAL))[0][[0, -1]]; v1 += 1
    n = 55                                                    # same number of updates per epoch whatever the record length
    ok = ~torch.isnan(y); y0 = torch.nan_to_num(y); best, wait, hist = 9e9, 0, []
    for ep in range(MAX_EP):
        net.train()
        for gr in opt.param_groups: gr['lr'] = 1e-3 if ep < 15 else 3e-4 if ep < 28 else 1e-4
        for _ in range(n):
            g = torch.tensor(rng.integers(0, G, BATCH), device=dev); s = torch.tensor(rng.integers(lo, hi + 1, BATCH), device=dev)
            m = windows(ok, g, s)[:, WARM_TR:]; e = (net(windows(X, g, s))[:, WARM_TR:] - windows(y0, g, s)[:, WARM_TR:]) ** 2
            loss = (e * m).sum() / m.sum(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        m = ok[:, v0:v1]; val = (((predict(net, X, v0, v1) - y0[:, v0:v1]) ** 2 * m).sum(1) / m.sum(1)).mean().item(); hist.append([loss.item(), val])
        if val < best: best, wait, state = val, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE: break
    net.load_state_dict(state); t0 = v0; p = predict(net, X, t0, y.shape[1]).cpu().numpy()
    p = np.maximum(p * sd + base[:, t0:], 0).astype('f4')
    np.savez_compressed(f, pred=p, hist=np.array(hist), val=best, sec=time.time() - t); print(f'{name} val {best:.4f} epochs {len(hist)} {time.time()-t:.0f}s', flush=True)

if __name__ == '__main__':
    for a in sys.argv[1:]: run(a)
