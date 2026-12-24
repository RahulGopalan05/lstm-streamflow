"""python two_score.py choose  -> training lengths from India 2005-2009, written to docs/brazil_plan.json
   python two_score.py brazil  -> the one-time Brazil scoring, exactly as in docs/brazil_test_plan.md"""
import sys, json, glob, numpy as np, pandas as pd, hydro as h, two_country as C, evaluate as e
R = h.OUT / 'runs_two'; FL = {'noQ': 'no recent flow', 'Q': 'recent flow'}
def truth(d, per):
    a, b = np.where(h.period(per))[0][[0, -1]]; o = d['Q'][:, a:b + 1]; y = d['Q'][:, a - 1:b]; return o, ~np.isnan(o) & ~np.isnan(y)
def nse(o, m, p): return np.array([h.nse(o[i][m[i]], p[i][m[i]]) for i in range(len(o))])
def ens(files, key): D = [np.load(f) for f in files]; return np.mean([x[key].astype(float) for x in D], 0), D[0]['ids']
def choose():
    d = C.data('india'); o, m = truth(d, h.VAL); ep = {'none': {}, 'teacher': {}}; tab = {}
    for q in FL:
        for g, ts in (('none', ['none']), ('teacher', ['gr4j', 'hbv'])):
            ep[g][q] = {}
            for n in C.YEARS:
                s = {k: np.mean([np.median(nse(o, m, ens(sorted(glob.glob(str(R / f'india_g0_{t}_{q}_s9?.npz'))), f'y{n}_e{k}')[0])) for t in ts]) for k in C.GRID}; tab[g, q, n] = s; ep[g][q][str(n)] = int(max(s, key=s.get))
    print(pd.DataFrame(tab).T.round(3).to_string()); print(json.dumps(ep)); C.PLAN.write_text(json.dumps(dict(epochs=ep, learning_rate={'none': 1e-3, 'teacher': 3e-4}, practice_epochs=C.PRACTICE), indent=1))
    b = lambda t, q, n: nse(o, m, ens(sorted(glob.glob(str(R / f'india_g0_{t}_{q}_s9?.npz'))), f"y{n}_e{ep['none' if t == 'none' else 'teacher'][q][str(n)]}")[0])
    for q in FL:
        for n in C.YEARS:
            for t in ('gr4j', 'hbv'): x = b(t, q, n) - b('none', q, n); print(f'India dev {n:2d}y {q:4s} {t:5s} {np.median(x):+.4f} improved {100 * (x > 0).mean():.0f}% CI {e.basin_ci(x, basin=d["basin"]).round(3)}')
def country_nse(t, q, key, seeds, d, o, m, groups):
    """Every gauge is scored with the models of its own group."""
    r = np.full(len(d['ids']), np.nan); pos = {g: i for i, g in enumerate(d['ids'])}
    for g in groups:
        p, ids = ens([R / f'brazil_g{g}_{t}_{q}_s{s}.npz' for s in seeds], key); i = np.array([pos[x] for x in ids]); r[i] = nse(o[i], m[i], p)
    assert np.isfinite(r).all(); return r
def row(lab, a, b, B):
    x = a - b; lo, hi = e.basin_ci(x, basin=B); return {'comparison': lab, 'reference NSE': np.median(b), 'NSE': np.median(a), 'median change': np.median(x), 'CI low': lo, 'CI high': hi, 'gauges improved (%)': 100 * (x > 0).mean(), 'p': e.basin_signflip(x, basin=B)}
def brazil(seeds=(0, 1, 2, 3, 4)):
    d = C.data('brazil'); o, m = truth(d, h.TEST); B = d['basin']; ep = json.loads(C.PLAN.read_text())['epochs']; G7 = range(d['group'].max() + 1); N = {}; key = lambda t, q, n, k=1: f"y{n}_e{max(1, round(ep['none' if t == 'none' else 'teacher'][q][str(n)] * k)) if k else 0}"
    get = lambda t, q, n, k=1: N.setdefault((t, q, n, k), country_nse(t, q, key(t, q, n, k), seeds, d, o, m, G7)); nm = {'gr4j': 'random GR4J', 'hbv': 'random HBV', 'lin': 'linear reservoir', 'own2': 'calibrated GR4J', 'own6': 'calibrated GR4J'}
    P = pd.DataFrame([row(f'{n} years, {FL[q]}: {nm[t]}', get(t, q, n), get('none', q, n), B) for n in (2, 6) for q in FL for t in ('gr4j', 'hbv')]); P['p, Holm'] = e.holm(P.p); S = []
    for q in FL:
        for n in C.YEARS:
            for t in ('gr4j', 'hbv', 'lin'):
                if n not in (2, 6) or t == 'lin': S.append(row(f'{n} years, {FL[q]}: {nm[t]} vs none', get(t, q, n), get('none', q, n), B))
            if n in (2, 6):
                S.append(row(f'{n} years, {FL[q]}: calibrated GR4J vs none', get(f'own{n}', q, n), get('none', q, n), B))
                for t in ('gr4j', 'hbv'): S.append(row(f'{n} years, {FL[q]}: calibrated GR4J vs {nm[t]}', get(f'own{n}', q, n), get(t, q, n), B)); S.append(row(f'{n} years, {FL[q]}: {nm[t]} vs linear reservoir', get(t, q, n), get('lin', q, n), B))
                for k in (.5, 2):
                    for t in ('gr4j', 'hbv'): S.append(row(f'{n} years, {FL[q]}: {nm[t]} vs none, {k}x training length', get(t, q, n, k), get('none', q, n, k), B))
                for t in ('gr4j', 'hbv'): S.append(row(f'{n} years, {FL[q]}: {nm[t]} vs none, best length for none', get(t, q, n), np.max([get('none', q, n, k) for k in (.5, 1, 2)], 0), B))
    return P, pd.DataFrame(S), N
if __name__ == '__main__':
    if sys.argv[1] == 'choose': choose()
    else:
        pd.set_option('display.width', 250); P, S, N = brazil(); P.to_csv(h.OUT / 'tables/table12_brazil_primary.csv', index=False); S.to_csv(h.OUT / 'tables/table13_brazil_secondary.csv', index=False); print(P.round(4).to_string()); print(S.round(4).to_string())
        np.savez_compressed(h.OUT / 'brazil_nse.npz', **{f'{t}_{q}_y{n}_x{k}': v for (t, q, n, k), v in N.items()})
