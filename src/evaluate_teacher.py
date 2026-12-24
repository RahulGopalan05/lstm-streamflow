"""Scores the GR4J-as-teacher experiment exactly as fixed in docs/teacher_test_plan.md."""
import numpy as np, pandas as pd, hydro as h, evaluate as e, evaluate_ext as ee
D = h.OUT / 'runs_teacher'; YRS, FLOW = (2, 6, 24), {'noQ': 'no recent flow', 'Q': 'recent flow'}
def tr(fmt, key='pred', seeds=range(5)): return np.mean([np.load(D / f'{fmt}_s{s}.npz')[key] for s in seeds], 0)
def main(q, m, y): return e.lstm(f'F_{q}_{m}' + ('' if y == 24 else f'_y{y}'), range(5)).mean(0)
def unseen(): return np.stack([tr(f'uteach_f{k}') for k in range(5)])[ee.EXT['fold'], np.arange(e.G)]
def row(label, a, b):
    d = a - b; lo, hi = e.basin_ci(d)
    return {'comparison': label, 'reference NSE': np.median(b), 'teacher NSE': np.median(a), 'median change': np.median(d), 'CI low': lo, 'CI high': hi, 'gauges improved (%)': 100 * (d > 0).mean(), 'p': e.basin_signflip(d)}
def tables(per=h.TEST):
    M = e.mask(per); n = lambda p: e.nse_all(p, M); prim, sec, V = [], [], {}
    for y in YRS:
        for q, ql in FLOW.items():
            v = {'teach': n(tr(f'teach_{q}_y{y}')), 'shuf': n(tr(f'shuf_{q}_y{y}')), 'long': n(tr(f'long_{q}_y{y}')), **{m: n(main(q, m, y)) for m in ('lstm', 'phys', 'resid')}}; V[y, q] = v
            prim.append(row(f'{y} years, {ql}', v['teach'], v['lstm']))
            for k, l in (('phys', 'GR4J inputs'), ('resid', 'GR4J error model'), ('shuf', 'teacher from another river'), ('long', 'longer training')): sec.append(row(f'{y} years, {ql}: vs {l}', v['teach'], v[k]))
            sec.append(row(f'{y} years, {ql}: teacher from another river vs LSTM', v['shuf'], v['lstm']))
    u, ub = n(unseen()), n(ee.ungauged('lstm')); V['unseen'] = dict(teach=u, lstm=ub, phys=n(ee.ungauged('phys')), resid=n(ee.ungauged('resid')), gr4j=n(ee.ungauged_gr4j())); prim.append(row('unseen river basins', u, ub))
    for k, l in (('phys', 'GR4J inputs'), ('resid', 'GR4J error model'), ('gr4j', 'GR4J, borrowed parameters')): sec.append(row(f'unseen river basins: vs {l}', u, V['unseen'][k]))
    for q, ql in FLOW.items():
        for ep in (3, 10, 20): sec.append(row(f'2 years, {ql}: fixed {ep} epochs, vs LSTM', n(tr(f'fteach_{q}_y2', f'pred{ep}')), n(tr(f'fbase_{q}_y2', f'pred{ep}'))))
    P, S = (pd.DataFrame(x).set_index('comparison') for x in (prim, sec)); P['p, Holm'] = e.holm(P['p']); return P, S, V
if __name__ == '__main__':
    pd.set_option('display.width', 250); P, S, V = tables(); T_ = h.OUT / 'tables'
    P.to_csv(T_ / 'table10_teacher_primary.csv'); S.to_csv(T_ / 'table11_teacher_secondary.csv'); print(P.round(4).to_string()); print(S.round(4).to_string())
