"""Development on India, 2005-2009 only: a recipe for short records that never looks beyond the short record.
 name: <teacher>_<Q|noQ>_y<N>_l<learning rate x 1e4>_s<seed>, teacher in none, own, gr4j, hbv. Forecasts saved after several fixed epochs."""
import sys, time, numpy as np, torch, torch.nn as nn, hydro as h, train as T, teachers as K, teacher as TT
EPS, dev = (1, 2, 3, 5, 8, 12, 20), T.dev
def run(name):
    f = h.OUT / f'runs_dev/{name}.npz'
    if f.exists(): return
    f.parent.mkdir(exist_ok=True); t = time.time(); k, q, y, l, s = name.split('_'); ny, lr, seed, useq = int(y[1:]), int(l[1:]) * 1e-4, int(s[1:]), q == 'Q'
    X, Y, _, sd, tr = T.build(T.parse(f'F_{q}_lstm_y{ny}_s{seed}')); full = h.period(h.TRAIN); P, E = T.Z['met'][:, :, 0], T.Z['pet']; rng = np.random.default_rng(seed); torch.manual_seed(seed)
    net = T.Net(X.shape[-1], 256, .2).to(dev); ten = lambda a: torch.tensor(np.asarray(a, 'f4'), device=dev); v0, v1 = np.where(h.period(h.VAL))[0][[0, -1]]; v1 += 1; G = len(Y); out = {}
    def fit(X, Y, days, n, lr, each):
        opt = torch.optim.Adam(net.parameters(), lr); i = np.where(days)[0]; lo, hi = i[0] - T.WARM_TR, i[-1] + 1 - T.L; ok = ~torch.isnan(Y); y0 = torch.nan_to_num(Y)
        for ep in range(n):
            net.train()
            for _ in range(55):
                g = torch.tensor(rng.integers(0, G, T.BATCH), device=dev); w = torch.tensor(rng.integers(lo, hi + 1, T.BATCH), device=dev); m = T.windows(ok, g, w)[:, T.WARM_TR:]
                e = (net(T.windows(X, g, w))[:, T.WARM_TR:] - T.windows(y0, g, w)[:, T.WARM_TR:]) ** 2; loss = (e * m).sum() / m.sum(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
            each(ep + 1)
    Xt = ten(X); pred = lambda: np.maximum(T.predict(net, Xt, v0, v1).cpu().numpy() * sd, 0).astype('f4')
    if k != 'none':
        if k == 'own': sim, sc = T.Z[f'Qsim{ny}'], sd
        else: sim = (K.gr4j_random if k == 'gr4j' else K.hbv_random)(P, E, np.random.default_rng(5000 + seed)); sc = np.maximum(sim[:, full].std(1), .05)[:, None]
        Xp, Yp = TT.lesson(X, sim, sc, useq); fit(ten(Xp), ten(Yp), full, 15, 1e-3, lambda e: None); out['p0'] = pred()
    def each(e):
        if e in EPS: out[f'p{e}'] = pred()
    fit(Xt, ten(Y), tr, EPS[-1], lr, each); np.savez_compressed(f, **out); print(name, f'{time.time() - t:.0f}s', flush=True)
if __name__ == '__main__': [run(a) for a in sys.argv[1:]]
