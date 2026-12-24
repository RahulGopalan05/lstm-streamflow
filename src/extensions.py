"""Additional experiments. Usage: python extensions.py prepare | python extensions.py <run-name> ...
 lead2_Q_phys_s0     forecast 2 (or 3) days ahead, no information from the days in between
 loose_noQ_resid_s1  retrain on the larger gauge set from looser quality rules
 ung_f3_phys_s2      river basins of fold 3 are never seen in training; no observed flow anywhere in the inputs"""
import ctypes, subprocess, tempfile, os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, hydro as h
LOOSE = dict(min_cov_train=.6, min_cov_val=.6, min_cov_test=.5, max_area_err=.25, max_annual_rr=2., min_median_rr=.02, max_zero_frac=.7, max_daily_mm=1000.)
STRICT = dict(min_cov_train=.8, min_cov_val=.8, min_cov_test=.6, max_area_err=.10, max_annual_rr=1., min_median_rr=.10, max_zero_frac=.3, max_daily_mm=300.)
NFOLD, NDONOR = 5, 5
def rekeep(qc, r):
    return ((qc.cov_train >= r['min_cov_train']) & (qc.cov_val >= r['min_cov_val']) & (qc.cov_test >= r['min_cov_test']) & (qc.area_err <= r['max_area_err']) &
            (qc.max_annual_rr <= r['max_annual_rr']) & (qc.median_rr >= r['min_median_rr']) & (qc.zero_frac <= r['max_zero_frac']) & (qc.max_daily <= r['max_daily_mm']))
def folds(basin):
    """Whole river basins per fold, balanced by gauge count (largest basin first into the emptiest fold)."""
    n = np.zeros(NFOLD); f = {}
    for b, k in pd.Series(basin).value_counts(sort=True).items(): j = int(n.argmin()); f[b] = j; n[j] += k
    return np.array([f[b] for b in basin])
def lead_forecast(P, E, Ec, par, lead):
    so = f'{tempfile.gettempdir()}/gr4jext_{os.getuid()}_{os.getpid()}.so'
    if not hasattr(lead_forecast, 'L'):
        subprocess.run(['gcc', '-O2', '-shared', '-fPIC', str(h.ROOT / 'src/gr4j_ext.c'), '-o', so, '-lm'], check=True); lead_forecast.L = ctypes.CDLL(so); os.remove(so)
        d = h._dp; lead_forecast.L.gr4j_lead.argtypes = [d, d, d, ctypes.c_int, d, ctypes.c_int, d]; lead_forecast.L.gr4j_lead.restype = None
    o = np.empty(len(P)); lead_forecast.L.gr4j_lead(h._c(P), h._c(E), h._c(Ec), len(P), h._c(par), lead, o); return o
def donors(static, basin, fold, k):
    """For every gauge: the 5 most similar gauges outside fold k AND outside its own river basin."""
    D = ((static[:, None] - static[None]) ** 2).sum(-1); D[:, fold == k] = np.inf; D[basin[:, None] == basin[None]] = np.inf
    return np.argsort(D, 1)[:, :NDONOR]

def prepare():
    ids, Q, met, pet, clim = h.load_raw(); z = np.load(h.OUT / 'prepared.npz'); ix = np.isin(ids, z['ids']); P = met[:, :, 0]
    M, E, C, par = P[ix], pet[ix], clim[ix], z['par24']; out = {f'Qfc_l{l}': np.stack([lead_forecast(M[i], E[i], C[i], par[i, :4], l) for i in range(len(M))]) for l in (1, 2, 3)}
    assert np.allclose(out['Qfc_l1'], z['Qfc24'])                                  # must equal the main experiment at lead 1
    import train as T; tr = h.period(h.TRAIN); st = T.static(tr); B = np.array(h.attrs().loc[z['ids']].river_basin.tolist()); F = folds(B); out['fold'] = F
    for k in range(NFOLD):
        J = donors(st, B, F, k); assert not (F[J] == k).any() and not (B[J] == B[:, None]).any()
        S = [[h.gr4j(M[i], E[i], C[i], par[j, :4]) for j in J[i]] for i in range(len(M))]
        for v in ('Q', 'Q0', 'S', 'R'): out[f'{v}_f{k}'] = np.stack([np.mean([s[v] / (par[j, 0] if v == 'S' else par[j, 2] if v == 'R' else 1) for s, j in zip(S[i], J[i])], 0) for i in range(len(M))]).astype('f4')
    np.savez(h.OUT / 'ext.npz', **out); print('folds', pd.Series(F).value_counts().sort_index().tolist(), {k: sorted(set(B[F == k])) for k in range(NFOLD)})
    qc = pd.read_csv(h.OUT / 'tables/qc_all_gauges.csv', index_col=0); assert (rekeep(qc, h.QC) == qc.keep).all()
    k = rekeep(qc, LOOSE).values; print('loose', k.sum(), '| strict', rekeep(qc, STRICT).sum()); c = h.calibrate(P[k], pet[k], Q[k], h.TRAIN); s = [h.gr4j(p, e, cl, a[:4]) for p, e, cl, a in zip(P[k], pet[k], clim[k], c)]
    np.savez(h.OUT / 'prepared_loose.npz', ids=ids[k], Q=Q[k], met=met[k], pet=pet[k], par24=c, Qfc24=np.stack([x['Q0'] for x in s]), **{f'{v}sim24': np.stack([x[v] for x in s]) for v in 'QSR'})

def build(name):
    """Returns inputs, scaled target, base forecast, scale, training gauges, per-gauge loss weight."""
    import train as T; kind, p, model, seed = name.split('_'); tr = h.period(h.TRAIN); lead = int(kind[4:]) if kind.startswith('lead') else 1
    if kind == 'loose': T.Z = {k: v for k, v in np.load(h.OUT / 'prepared_loose.npz').items()}
    Z = T.Z; Q = Z['Q']; G, N = Q.shape; useq = p == 'Q'; sd = np.array([np.nanstd(q[tr]) for q in Q])[:, None]; tg = np.ones(G, bool)
    ext = np.load(h.OUT / 'ext.npz') if kind != 'loose' else None; par = Z['par24']
    sim, S, R, fc = Z['Qsim24'], Z['Ssim24'] / par[:, :1], Z['Rsim24'] / par[:, 2:3], Z['Qfc24']
    if lead > 1: fc = np.nan_to_num(ext[f'Qfc_l{lead}'])
    scale, w = sd, np.ones(G)
    if kind == 'ung':
        k = p[1:]; sim, S, R, fc = (ext[f'{v}_f{k}'].astype(float) for v in ('Q', 'S', 'R', 'Q0')); tg = ext['fold'] != int(k)
        scale = Z['met'][:, tr, 0].mean(1)[:, None]; w = (scale / (sd + .1 * np.median(sd[tg])))[:, 0] ** 2; w = np.where(tg, w, 0) / w[tg].mean()   # flow variance used for training gauges only
    def lag(x):
        for _ in range(lead): x = T.lag(x)
        return x
    X = [np.sqrt(Z['met'][:, :, :1]), Z['met'], Z['pet'][:, :, None]]
    if model != 'lstm': q0 = sim / scale; X.append(np.stack([q0, np.log(q0 + .01), S, R], -1))
    X = lag(np.concatenate(X, -1))
    if model != 'lstm': X = np.concatenate([X, (fc / scale)[..., None]], -1)
    m, s = X[tg][:, tr].mean((0, 1)), X[tg][:, tr].std((0, 1)); X = (X - m) / s
    if useq:
        ql = lag(Q); ql[:, :lead] = np.nan; ok = ~np.isnan(ql); v = np.where(ok, ql, 0) / scale; X = np.concatenate([X, np.stack([v, np.where(ok, np.log(v + .01), 0) / 2, ok], -1)], -1)
    t = np.broadcast_to(np.stack([np.sin(2 * np.pi * T.DOY / 365.25), np.cos(2 * np.pi * T.DOY / 365.25)], -1), (G, N, 2))
    X = np.concatenate([X, t, np.broadcast_to(T.static(tr)[:, None], (G, N, 19))], -1).astype('f4'); assert np.isfinite(X).all()
    base = fc if model == 'resid' else np.zeros_like(Q); return X, ((Q - base) / scale).astype('f4'), base, scale, tg, w

def run(name):
    import train as T; f = h.OUT / f'runs_ext/{name}.npz'
    if f.exists(): return
    f.parent.mkdir(exist_ok=True); t = time.time(); X, y, base, scale, tg, w = build(name); seed = int(name.split('_s')[-1]); d = T.dev
    torch.manual_seed(seed); rng = np.random.default_rng(seed); X, y, w = (torch.tensor(np.asarray(x, 'f4'), device=d) for x in (X, y, w)); gi = np.where(tg)[0]
    net = T.Net(X.shape[-1], 256, .2).to(d); opt = torch.optim.Adam(net.parameters(), 1e-3); i = np.where(h.period(h.TRAIN))[0]; lo, hi = i[0] - T.WARM_TR, i[-1] + 1 - T.L
    v0, v1 = np.where(h.period(h.VAL))[0][[0, -1]]; v1 += 1; ok = ~torch.isnan(y); y0 = torch.nan_to_num(y); best, wait, hist = 9e9, 0, []
    for ep in range(T.MAX_EP):
        net.train()
        for gr in opt.param_groups: gr['lr'] = 1e-3 if ep < 15 else 3e-4 if ep < 28 else 1e-4
        for _ in range(55):
            g = torch.tensor(gi[rng.integers(0, len(gi), T.BATCH)], device=d); s = torch.tensor(rng.integers(lo, hi + 1, T.BATCH), device=d); m = T.windows(ok, g, s)[:, T.WARM_TR:]
            e = w[g][:, None] * (net(T.windows(X, g, s))[:, T.WARM_TR:] - T.windows(y0, g, s)[:, T.WARM_TR:]) ** 2; loss = (e * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        m = ok[:, v0:v1]; val = (w * ((T.predict(net, X, v0, v1) - y0[:, v0:v1]) ** 2 * m).sum(1) / m.sum(1))[gi].mean().item(); hist.append([loss.item(), val])
        if val < best: best, wait, state = val, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= T.PATIENCE: break
    net.load_state_dict(state); q = np.maximum(T.predict(net, X, v0, y.shape[1]).cpu().numpy() * scale + base[:, v0:], 0).astype('f4')
    np.savez_compressed(f, pred=q, hist=np.array(hist), val=best); print(f'{name} val {best:.4f} epochs {len(hist)} {time.time()-t:.0f}s', flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'prepare': prepare()
    else: [run(a) for a in sys.argv[1:]]
