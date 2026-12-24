"""One pipeline for both countries. India: development, scored on 2005-2009 only. Brazil: one-time test on 2010-2020.
 usage: python two_country.py <country>_g<group>_<teacher>_<Q|noQ>_s<seed> ...
 teacher: none | gr4j, hbv (random literature parameters) | lin (one random linear reservoir, the crude control) | own2, own6 (GR4J calibrated on the 2- or 6-year record)
 The practice stage uses weather only, so one practised network serves every record length. Training after it uses only the last N years before 2005."""
import json, sys, time, copy, numpy as np, pandas as pd, torch, torch.nn as nn, hydro as h, train as T, teachers as K
YEARS, PRACTICE, STEPS, dev = (1, 2, 6, 12, 24), 15, 55, T.dev
GRID = (1, 2, 3, 5, 8, 12, 17, 23, 30); FULL = h.period(h.TRAIN); PLAN = h.ROOT / 'docs/brazil_plan.json'
def recent(n): return h.period((2005 - n, 2004))
def data(country):
    if country == 'india':
        z = np.load(h.OUT / 'prepared.npz'); a = h.attrs().loc[z['ids']]; met, Q, pet = z['met'][:, :, :3], z['Q'], z['pet']
        s = pd.DataFrame(dict(elev=a.elev_mean, slope=a.slope_mean, forest=a.trees_frac, crop=a.crops_frac, clay=a.clay_frac_top, sand=a.sand_frac_top, por=a.geol_porosity, perm=a.geol_permeability, area=np.log(a.ghi_area), store=np.log1p(a.total_storage.fillna(0) / a.ghi_area)))
    else:
        import brazil_prepare as B
        z = np.load(h.OUT / 'brazil_raw.npz'); a = B.attributes().loc[z['ids']]; met, Q, pet = z['met'].astype(float), z['Q'].astype(float), z['pet'].astype(float)
        s = pd.DataFrame(dict(elev=a.elev_mean, slope=a.slope_mean, forest=a.forest_perc, crop=a.crop_perc + a.crop_mosaic_perc, clay=a.clay_perc, sand=a.sand_perc, por=a.geol_porosity, perm=a.geol_permeability, area=np.log(a.area), store=np.log1p(a.reservoirs_vol.fillna(0) / a.area)))
    ok = np.all([(~np.isnan(Q[:, recent(n)])).mean(1) >= .6 for n in (1, 2, 6)], 0)                  # enough flow in every short record; availability only
    d = dict(ids=z['ids'][ok], Q=Q[ok], P=met[ok, :, 0], met=met[ok], pet=pet[ok], s=s[ok]); G = len(d['ids'])
    d['basin'] = np.array(h.attrs().loc[d['ids']].river_basin.tolist()) if country == 'india' else d['ids'] // 1000000
    ng = 1 if country == 'india' else round(G / 98); d['group'] = np.random.default_rng(2026).permutation(np.arange(G) % ng); return d
def pick(d, g): i = np.where(d['group'] == g)[0] if g >= 0 else np.arange(len(d['ids'])); return {k: v[i] if k != 's' else v.iloc[i] for k, v in d.items()}
def linear(P, rng):
    k = np.exp(rng.uniform(np.log(1), np.log(60), len(P))); o = np.empty_like(P); s = np.zeros(len(P))
    for t in range(P.shape[1]): s = s + P[:, t]; o[:, t] = s / k; s = s - o[:, t]
    return o
def simulate(d, teacher, seed, country):
    r = np.random.default_rng(7000 + seed)
    if teacher.startswith('own'): z = np.load(h.OUT / f'own_{country}.npz'); i = [list(z['ids']).index(g) for g in d['ids']]; return z[teacher][i].astype(float)
    return linear(d['P'], r) if teacher == 'lin' else (K.gr4j_random if teacher == 'gr4j' else K.hbv_random)(d['P'], d['pet'], r)
def inputs(d, flow, scale):
    """flow: series whose value on day t-1 is the recent-flow input, or None."""
    X = T.lag(np.concatenate([np.sqrt(np.clip(d['P'], 0, None))[..., None], d['met'], d['pet'][..., None]], -1)); X = (X - X[:, FULL].mean((0, 1))) / X[:, FULL].std((0, 1)); G, N = d['P'].shape
    if flow is not None: v = T.lag(flow); v[:, 0] = np.nan; ok = ~np.isnan(v); v = np.where(ok, v, 0) / scale; X = np.concatenate([X, np.stack([v, np.where(ok, np.log(v + .01), 0) / 2, ok], -1)], -1)
    P, E = d['P'][:, FULL], d['pet'][:, FULL]; s = d['s'].assign(p=P.mean(1), e=E.mean(1), ar=E.mean(1) / P.mean(1), wet=(P > 1).mean(1), cv=P.std(1) / P.mean(1)); s = s.fillna(s.median()); s = ((s - s.mean()) / (s.std() + 1e-9)).values
    t = np.stack([np.sin(2 * np.pi * T.DOY / 365.25), np.cos(2 * np.pi * T.DOY / 365.25)], -1); X = np.concatenate([X, np.broadcast_to(t, (G, N, 2)), np.broadcast_to(s[:, None], (G, N, s.shape[1]))], -1).astype('f4'); assert np.isfinite(X).all(); return X
def fit(net, X, Y, days, n, lr, rng, each=lambda e: None):
    opt = torch.optim.Adam(net.parameters(), lr); i = np.where(days)[0]; lo, hi = i[0] - T.WARM_TR, i[-1] + 1 - T.L; ok = ~torch.isnan(Y); y0 = torch.nan_to_num(Y); G = len(Y)
    for ep in range(n):
        net.train()
        for _ in range(STEPS):
            g = torch.tensor(rng.integers(0, G, T.BATCH), device=dev); w = torch.tensor(rng.integers(lo, max(hi, lo) + 1, T.BATCH), device=dev); m = T.windows(ok, g, w)[:, T.WARM_TR:]; e = (net(T.windows(X, g, w))[:, T.WARM_TR:] - T.windows(y0, g, w)[:, T.WARM_TR:]) ** 2
            loss = (e * m).sum() / m.sum().clamp(min=1); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        each(ep + 1)
def targets(d, n):
    """Scaled flow with every value outside the last n training years hidden, and the scale from those years."""
    r = recent(n); y = np.where(r[None], d['Q'], np.nan); sc = np.nanstd(y, 1)[:, None]; sc = np.maximum(sc, 1e-3 + .05 * np.nanmean(y, 1)[:, None]); return (y / sc).astype('f4'), sc
def shown(d, n):
    """Recent-flow input: observed flow from the start of the short record onwards. Earlier flow counts as missing."""
    q = d['Q'].copy(); q[:, h.YEAR < 2005 - n] = np.nan; return q
def run(name):
    f = h.OUT / f'runs_two/{name}.npz'
    if f.exists(): return
    f.parent.mkdir(exist_ok=True); t = time.time(); country, g, teacher, q, s = name.split('_'); seed, g, useq = int(s[1:]), int(g[1:]) if g != 'gall' else -1, q == 'Q'; d = pick(data(country), g); ten = lambda a: torch.tensor(a, device=dev)
    a, b = np.where(h.period(h.VAL if country == 'india' else h.TEST))[0][[0, -1]]; torch.manual_seed(seed); rng = np.random.default_rng(seed); plan = None if country == 'india' else json.loads(PLAN.read_text()); out = dict(ids=d['ids'])
    lens = YEARS if not teacher.startswith('own') else (int(teacher[3:]),); state = None
    for n in lens:
        Y, sc = targets(d, n); X = inputs(d, shown(d, n) if useq else None, sc)
        if state is None:
            net = T.Net(X.shape[-1], 256, .2).to(dev)
            if teacher != 'none':
                sim = simulate(d, teacher, seed, country); ss = np.maximum(sim[:, FULL].std(1), .05)[:, None]; fit(net, ten(inputs(d, sim if useq else None, ss)), ten((sim / ss).astype('f4')), FULL, PRACTICE, 1e-3, rng)
            state = copy.deepcopy(net.state_dict())
        net.load_state_dict(state); Xt = ten(X); grid = GRID if plan is None else sorted({max(1, round(plan['epochs']['none' if teacher == 'none' else 'teacher'][q][str(n)] * m)) for m in ((.5, 1, 2) if n in (2, 6) else (1,))})
        def each(ep):
            if ep in grid: out[f'y{n}_e{ep}'] = np.maximum(T.predict(net, Xt, a, b + 1).cpu().numpy() * sc, 0).astype('f2')
        if teacher != 'none': each(0); out[f'y{n}_e0'] = np.maximum(T.predict(net, Xt, a, b + 1).cpu().numpy() * sc, 0).astype('f2')
        fit(net, Xt, ten(Y), recent(n), grid[-1], 1e-3 if teacher == 'none' else 3e-4, rng, each)
    np.savez_compressed(f, **out); print(name, f'{time.time() - t:.0f}s', flush=True)
if __name__ == '__main__': [run(x) for x in sys.argv[1:]]
