"""Tables and figure for the two-country experiment. Reads saved forecasts; the primary Brazil scores come from two_score.py.
table14: added AFTER the Brazil scores were seen (simple baselines, flood scores). table15: India development years."""
import json, glob, numpy as np, pandas as pd, matplotlib.pyplot as plt, hydro as h, two_country as C, two_score as S, evaluate as e, figures as f
EP = json.loads(C.PLAN.read_text())['epochs']; key = lambda t, q, n: f"y{n}_e{EP['none' if t == 'none' else 'teacher'][q][str(n)]}"
def india_dev():
    d = C.data('india'); o, m = S.truth(d, h.VAL); r = []
    for q in S.FL:
        for n in C.YEARS:
            v = {t: S.nse(o, m, S.ens(sorted(glob.glob(str(S.R / f'india_g0_{t}_{q}_s9?.npz'))), key(t, q, n))[0]) for t in ('none', 'gr4j', 'hbv')}
            for t in ('gr4j', 'hbv'): r.append(dict(years=n, information=S.FL[q], teacher=t, **S.row('', v[t], v['none'], d['basin'])))
    t = pd.DataFrame(r).drop(columns=['comparison', 'p']); t.to_csv(h.OUT / 'tables/table15_india_development.csv', index=False); return t
def added_later():
    d = C.data('brazil'); o, m = S.truth(d, h.TEST); a, b = np.where(h.period(h.TEST))[0][[0, -1]]; G = len(o); pos = {g: i for i, g in enumerate(d['ids'])}
    own = np.load(h.OUT / 'own_brazil.npz'); thr = np.nanquantile(np.where(C.FULL, d['Q'], np.nan), .98, axis=1); tr = C.FULL
    doy = h.DATES.dayofyear.values; cl = np.stack([np.nanmean(np.where((doy == k) & tr, d['pet'], np.nan), 1) for k in range(1, 366)], 1); ec = cl[:, np.minimum(doy, 365) - 1]
    P, E = np.ascontiguousarray(d['P']), np.ascontiguousarray(d['pet']); out = {('Persistence', 'recent flow'): d['Q'][:, a - 1:b]}
    for n in (2, 6):
        g = [h.gr4j(P[i], E[i], np.ascontiguousarray(ec[i]), own[f'par{n}'][i, :4]) for i in range(G)]; fc = np.stack([x['Q0'] for x in g]); sim = np.stack([x['Q'] for x in g]); e1 = np.roll(d['Q'] - sim, 1, 1); e1[:, 0] = np.nan; r = C.recent(n); x = np.where(r, e1, np.nan); y = np.where(r, d['Q'] - fc, np.nan); k = np.isnan(x) | np.isnan(y)
        phi = np.where(k, 0, x * y).sum(1) / np.where(k, 0, x ** 2).sum(1); out[f'GR4J, calibrated on {n} years', 'no recent flow'] = fc[:, a:b + 1]; out[f'GR4J + error correction, {n} years', 'recent flow'] = np.maximum(fc + phi[:, None] * e1, 0)[:, a:b + 1]
        for q, ql in S.FL.items():
            for t, l in (('none', 'LSTM'), ('gr4j', 'LSTM, random GR4J teacher'), ('hbv', 'LSTM, random HBV teacher')):
                z = np.full(o.shape, np.nan)
                for g_ in range(7): p, ids = S.ens([S.R / f'brazil_g{g_}_{t}_{q}_s{s}.npz' for s in range(5)], key(t, q, n)); z[[pos[i] for i in ids]] = p
                out[f'{l}, {n} years', ql] = z
    r, N = [], {}
    for k, p in out.items():
        N[k] = S.nse(o, m, p); kg, cs = [], []
        for i in range(G): u, v = o[i][m[i]], p[i][m[i]]; H, F = u > thr[i], v > thr[i]; kg.append(h.kge(u, v)); cs.append((H & F).sum() / max((H | F).sum(), 1) if H.sum() >= 5 else np.nan)
        r.append({'model': k[0], 'information': k[1], 'NSE': np.median(N[k]), 'KGE': np.nanmedian(kg), 'CSI, high flows': np.nanmedian(cs)})
    t = pd.DataFrame(r).sort_values(['information', 'model']); t.to_csv(h.OUT / 'tables/table14_brazil_added_later.csv', index=False)
    c = [S.row(f'{l} vs {b_[0]}', N[(l, q)], N[b_], d['basin']) for q, bs in (('recent flow', [('Persistence', 'recent flow'), ('GR4J + error correction, 2 years', 'recent flow')]), ('no recent flow', [('GR4J, calibrated on 2 years', 'no recent flow')])) for l in ('LSTM, 2 years', 'LSTM, random GR4J teacher, 2 years', 'LSTM, random HBV teacher, 2 years') for b_ in bs]
    c = pd.DataFrame(c); c.to_csv(h.OUT / 'tables/table14b_brazil_against_baselines.csv', index=False); return t, c
def figure():
    I = pd.read_csv(h.OUT / 'tables/table15_india_development.csv'); z = np.load(h.OUT / 'brazil_nse.npz'); B = C.data('brazil')['basin']; fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.5), sharey=True); X = np.arange(5)
    for a, q, t in ((ax[0], 'noQ', '(a) Without recent observed flow'), (ax[1], 'Q', '(b) With recent observed flow')):
        a.axhline(0, c='#999999', lw=1)
        for k, col, o, l in (('gr4j', f.BLUE, -.14, 'Random GR4J, Brazil test'), ('hbv', f.ORANGE, 0, 'Random HBV-type, Brazil test'), ('lin', f.AQUA, .14, 'Linear reservoir, Brazil test')):
            D = [z[f'{k}_{q}_y{n}_x1'] - z[f'none_{q}_y{n}_x1'] for n in C.YEARS]; ci = np.array([e.basin_ci(v, basin=B) for v in D]); a.vlines(X + o, ci[:, 0], ci[:, 1], color=col, lw=2); a.plot(X + o, [np.median(v) for v in D], 'o', c=col, ms=6.5, mec='white', label=l)
        v = I[(I.information == S.FL[q])].groupby('years')['median change'].mean(); a.plot(X, v[list(C.YEARS)], '--', c='#777777', lw=1.4, label='India, development years (mean of GR4J and HBV-type)')
        a.set_xticks(X, C.YEARS); a.set_xlabel('Years of flow data for training'); a.set_title(t); a.grid(axis='x', visible=False)
    ax[0].set_ylabel('Median change in NSE vs LSTM'); fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=2, fontsize=8, bbox_to_anchor=(.5, 1.13)); fig.tight_layout(); f.save(fig, 'fig10_two_countries')
if __name__ == '__main__': print(india_dev().round(3).to_string()); t, c = added_later(); print(t.round(3).to_string()); print(c.round(4).to_string()); figure()
