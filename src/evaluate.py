"""Baselines, metrics and statistics. Every model is scored on the same days: Q(t) and Q(t-1) both observed."""
import numpy as np, pandas as pd, hydro as h
from scipy import stats
Z = {k: v for k, v in np.load(h.OUT / 'prepared.npz').items()}
IDS, Q = Z['ids'], Z['Q']; G = len(IDS); A = h.attrs().loc[IDS]; BASIN = np.array(A.river_basin.tolist())
T0 = np.where(h.YEAR >= h.VAL[0])[0][0]; YR = h.YEAR[T0:]; QP = np.concatenate([Q[:, :1] * np.nan, Q[:, :-1]], 1)
OBS = Q[:, T0:]; COMMON = ~np.isnan(OBS) & ~np.isnan(QP[:, T0:])
def mask(per=h.TEST): return COMMON & (YR >= per[0]) & (YR <= per[1])

def lstm(cfg, seeds=range(10)):
    """Array [seed, gauge, day] of predictions from the training runs."""
    f = [h.OUT / f'runs/{cfg}_s{s}.npz' for s in seeds]; return np.stack([np.load(x)['pred'] for x in f if x.exists()])

def baselines(years=24, rain='F'):
    tr = h.period((2005 - years, 2004)); sim = Z[f'Qsim{years}']; fc = sim if rain == 'P' else Z[f'Qfc{years}']
    err = Q - sim; e1 = np.concatenate([err[:, :1], err[:, :-1]], 1)            # yesterday's GR4J error
    ar, arx = np.empty_like(Q), np.empty_like(Q); P = Z['met'][:, :, 0]; phi = []
    for i in range(G):
        k = tr & ~np.isnan(Q[i]) & ~np.isnan(e1[i]); f = (e1[i][k] * (Q[i] - fc[i])[k]).sum() / (e1[i][k] ** 2).sum(); phi.append(f)
        ar[i] = np.maximum(fc[i] + f * e1[i], 0)
        s = lambda x, n: np.r_[np.full(n, np.nan), x[:-n]] if n else x
        X = np.stack([np.ones(len(P[i]))] + [s(Q[i], n) for n in (1, 2, 3)] + [s(P[i], n) for n in ((0, 1, 2, 3) if rain == 'P' else (1, 2, 3))], 1)
        ok = np.isfinite(X).all(1); k = tr & ok & ~np.isnan(Q[i]); b = np.linalg.lstsq(X[k], Q[i][k], rcond=None)[0]
        arx[i] = np.where(ok, np.maximum(np.nan_to_num(X) @ b, 0), QP[i])          # falls back to persistence
    return {'Persistence': QP[:, T0:], 'Linear regression': arx[:, T0:], 'GR4J': fc[:, T0:], 'GR4J + error correction': ar[:, T0:]}

THR = np.array([np.nanpercentile(q[h.period(h.TRAIN)], 98) for q in Q])           # flood threshold from training years
def scores(p, m):
    r = []
    for i in range(G):
        o, s, l = OBS[i][m[i]], p[i][m[i]], QP[i, T0:][m[i]]; H, F = o > THR[i], s > THR[i]
        tp, fp, fn = (H & F).sum(), (~H & F).sum(), (H & ~F).sum()
        r.append(dict(NSE=h.nse(o, s), KGE=h.kge(o, s), PBIAS=h.pbias(o, s), PI=1 - ((o - s) ** 2).sum() / ((o - l) ** 2).sum(),
            CSI=tp / (tp + fp + fn) if H.sum() >= 5 else np.nan, POD=tp / (tp + fn) if H.sum() >= 5 else np.nan,
            FAR=fp / (tp + fp) if H.sum() >= 5 and tp + fp else np.nan, peak_bias=100 * (s[H].sum() / o[H].sum() - 1) if H.sum() >= 5 else np.nan))
    return pd.DataFrame(r, index=IDS)
def nse_all(p, m): return np.array([h.nse(OBS[i][m[i]], p[i][m[i]]) for i in range(G)])

def basin_ci(d, n=5000, seed=0, basin=None):
    """95% CI of the median, resampling whole river basins because neighbouring gauges are not independent."""
    B = BASIN if basin is None else basin; rng = np.random.default_rng(seed); u = np.unique(B); grp = [d[B == b] for b in u]
    return np.percentile([np.median(np.concatenate([grp[j] for j in rng.integers(0, len(u), len(u))])) for _ in range(n)], [2.5, 97.5])
def basin_signflip(d, n=20000, seed=0, basin=None):
    """Two-sided test that the median is zero; signs are flipped for whole river basins."""
    rng = np.random.default_rng(seed); u, k = np.unique(BASIN if basin is None else basin, return_inverse=True); s = rng.choice([-1, 1], (n, len(u)))[:, k]
    return (1 + (np.abs(np.median(s * d, 1)) >= abs(np.median(d)) - 1e-12).sum()) / (n + 1)
def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))), 1); return a
def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)[::-1]; a = np.empty(n); a[o] = np.minimum(np.minimum.accumulate(p[o] * n / np.arange(n, 0, -1)), 1); return a
def compare(pairs, nse):
    """pairs: (label, better?, reference); nse: dict of per-gauge arrays."""
    r = []
    for lab, a, b in pairs:
        d = nse[a] - nse[b]; lo, hi = basin_ci(d)
        r.append({'comparison': lab, 'median change in NSE': np.median(d), 'CI low': lo, 'CI high': hi, 'gauges improved (%)': 100 * (d > 0).mean(),
                  'p (Wilcoxon)': stats.wilcoxon(d).pvalue, 'p (basin sign-flip)': basin_signflip(d)})
    t = pd.DataFrame(r).set_index('comparison')
    for c in ('p (Wilcoxon)', 'p (basin sign-flip)'): t[c + ', Holm'] = holm(t[c])
    return t
