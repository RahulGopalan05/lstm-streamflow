"""GR4J as a teacher: the LSTM first practises on GR4J's simulated flow, then trains on observed flow.
Usage: python teacher.py <run-name> ...      setting F only (nothing from the target day is used)
 teach_Q_y2_s0     practise on GR4J calibrated to the same short record, then the usual training
 shuf_noQ_y24_s1   control: GR4J parameters come from a different, randomly drawn gauge
 long_Q_y6_s0      control: the same extra training steps, but on observed flow
 uteach_f3_s2      river basins of fold 3 never seen; GR4J parameters borrowed from other river basins
 fbase_Q_y2_s0 / fteach_Q_y2_s0   no early stopping: forecasts saved after 3, 10 and 20 epochs"""
import sys, time, numpy as np, torch, torch.nn as nn, hydro as h, train as T
PRACTICE, FIXED, dev = 15, (3, 10, 20), T.dev

def shuffled_sim(ny, seed, sd, tr):
    """GR4J tuned to another gauge, run on this gauge's weather, rescaled to this gauge's flow variability (training years)."""
    G = len(sd); r = np.random.default_rng(1000 + seed); p = r.permutation(G)
    while (p == np.arange(G)).any(): p = r.permutation(G)
    P, E = T.Z['met'][:, :, 0], T.Z['pet']; s = np.stack([h.gr4j(P[i], E[i], E[i], T.Z[f'par{ny}'][p[i], :4])['Q'] for i in range(G)])
    return s * sd / np.maximum(s[:, tr].std(1)[:, None], .05 * sd)

def lesson(X, sim, scale, useq):
    """Practice inputs and targets. Observed flow is replaced by simulated flow, so none is seen in this stage."""
    X = X.copy()
    if useq: v = T.lag(sim) / scale; X[:, :, 8], X[:, :, 9], X[:, :, 10] = v, np.log(v + .01) / 2, 1
    return X, (sim / scale).astype('f4')

def build(name):
    kind, *mid, s = name.split('_'); seed = int(s[1:])
    if kind == 'uteach':
        import extensions as x
        k = mid[0][1:]; X, y, _, scale, tg, w = x.build(f'ung_f{k}_lstm_s{seed}'); sim = np.load(h.OUT / 'ext.npz')[f'Q_f{k}'].astype(float); useq, tr = False, h.period(h.TRAIN)
    else:
        useq, ny = mid[0] == 'Q', int(mid[1][1:]); X, y, _, scale, tr = T.build(T.parse(f'F_{mid[0]}_lstm_y{ny}_s{seed}')); tg, w = np.ones(len(y), bool), np.ones(len(y))
        sim = shuffled_sim(ny, seed, scale, tr) if kind == 'shuf' else T.Z[f'Qsim{ny}']
    return kind, seed, X, y, scale, tg, w, tr, sim, useq

def run(name):
    f = h.OUT / f'runs_teacher/{name}.npz'
    if f.exists(): return
    f.parent.mkdir(exist_ok=True); t = time.time(); kind, seed, X, y, scale, tg, w, tr, sim, useq = build(name)
    torch.manual_seed(seed); rng = np.random.default_rng(seed); ten = lambda a: torch.tensor(np.asarray(a, 'f4'), device=dev)
    net = T.Net(X.shape[-1], 256, .2).to(dev); v0, v1 = np.where(h.period(h.VAL))[0][[0, -1]]; v1 += 1
    def fit(X, Y, days, gauges, w, epochs, lr, each):
        opt = torch.optim.Adam(net.parameters(), 1e-3); i = np.where(days)[0]; lo, hi = i[0] - T.WARM_TR, i[-1] + 1 - T.L; ok = ~torch.isnan(Y); y0 = torch.nan_to_num(Y)
        for ep in range(epochs):
            net.train()
            for g_ in opt.param_groups: g_['lr'] = lr(ep)
            for _ in range(55):
                g = torch.tensor(gauges[rng.integers(0, len(gauges), T.BATCH)], device=dev); s = torch.tensor(rng.integers(lo, hi + 1, T.BATCH), device=dev); m = T.windows(ok, g, s)[:, T.WARM_TR:]
                e = w[g][:, None] * (net(T.windows(X, g, s))[:, T.WARM_TR:] - T.windows(y0, g, s)[:, T.WARM_TR:]) ** 2; loss = (e * m).sum() / m.sum()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
            if each(ep): break
    Xt, yt, wt = ten(X), ten(y), ten(w); every = np.arange(len(y)); no = lambda ep: False
    if kind == 'long': fit(Xt, yt, tr, every, wt, PRACTICE, lambda e: 1e-3, no)
    elif kind != 'fbase':
        Xp, yp = lesson(X, sim, scale, useq); wp = np.ones(len(y))
        if kind == 'uteach': wp = 1 / (yp[:, tr].std(1) + .1 * np.median(yp[:, tr].std(1))) ** 2; wp /= wp.mean()
        fit(ten(Xp), ten(yp), h.period(h.TRAIN), every, ten(wp), PRACTICE, lambda e: 1e-3, no)     # the weather record is long even when the flow record is short
    pred = lambda: np.maximum(T.predict(net, Xt, v0, y.shape[1]).cpu().numpy() * scale, 0).astype('f4')
    ok = ~torch.isnan(yt)[:, v0:v1]; yv = torch.nan_to_num(yt)[:, v0:v1]; gi = np.where(tg)[0]; st = dict(best=9e9, wait=0, hist=[]); out = {}
    def each(ep):
        if kind[0] == 'f':
            if ep + 1 in FIXED: out[f'pred{ep + 1}'] = pred()
            return ep + 1 == FIXED[-1]
        val = (wt * ((T.predict(net, Xt, v0, v1) - yv) ** 2 * ok).sum(1) / ok.sum(1))[gi].mean().item(); st['hist'].append(val)
        if val < st['best']: st.update(best=val, wait=0, net={k: v.clone() for k, v in net.state_dict().items()})
        else: st['wait'] += 1
        return st['wait'] >= T.PATIENCE
    fit(Xt, yt, tr, gi, wt, T.MAX_EP, lambda e: 1e-3 if e < 15 else 3e-4 if e < 28 else 1e-4, each)
    if kind[0] != 'f': net.load_state_dict(st['net']); out = dict(pred=pred(), val=st['best'], hist=np.array(st['hist']))
    np.savez_compressed(f, **out); print(f'{name} val {st["best"]:.4f} {time.time() - t:.0f}s', flush=True)
if __name__ == '__main__': [run(a) for a in sys.argv[1:]]
