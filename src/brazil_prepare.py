"""CAMELS-BR v1.2 -> outputs_v3/brazil.npz on the same 1980-2020 calendar as the Indian data. Same quality rules. No model is scored here."""
import io, zipfile, numpy as np, pandas as pd, hydro as h
from concurrent.futures import ProcessPoolExecutor
B = h.ROOT / 'data/camels_br'
def read(a):
    k, cols, ids = a; z = zipfile.ZipFile(next(B.glob(f'{k}_*.zip'))); names = {n.split('/')[-1][:8]: n for n in z.namelist() if n.endswith('.txt')}; out = np.full((len(ids), len(h.DATES), len(cols)), np.nan, 'f4')
    for i, g in enumerate(ids):
        d = pd.read_csv(io.BytesIO(z.read(names[str(g)])), sep=' '); d.index = pd.to_datetime(d[['year', 'month', 'day']])
        if set(cols) <= set(d.columns): out[i] = d[cols].reindex(h.DATES).values
    return out
def attributes():
    z = zipfile.ZipFile(next(B.glob('01_*.zip'))); return pd.concat([pd.read_csv(io.BytesIO(z.read(n)), sep=r'\s+', index_col='gauge_id') for n in z.namelist() if n.endswith('.txt')], axis=1)
def quality(ids, Q, P, area_err):
    rows = []
    for i, g in enumerate(ids):
        q, p = Q[i], P[i]; ok = ~np.isnan(q) & ~np.isnan(p); a = pd.DataFrame(dict(y=h.YEAR[ok], q=q[ok], p=p[ok])).groupby('y').agg(q=('q', 'sum'), p=('p', 'sum'), n=('q', 'size')); rr = (a.q / a.p)[a.n >= 300]
        rows.append(dict(gauge_id=g, cov_train=ok[h.period(h.TRAIN)].mean(), cov_val=ok[h.period(h.VAL)].mean(), cov_test=ok[h.period(h.TEST)].mean(), area_err=area_err[i], max_annual_rr=rr.max(), median_rr=rr.median(), zero_frac=(q[ok] == 0).mean() if ok.any() else 1, max_daily=q[ok].max() if ok.any() else np.nan))
    t = pd.DataFrame(rows).set_index('gauge_id'); C = h.QC; r = pd.DataFrame({'coverage': (t.cov_train < C['min_cov_train']) | (t.cov_val < C['min_cov_val']) | (t.cov_test < C['min_cov_test']), 'area mismatch': ~(t.area_err <= C['max_area_err']),
        'runoff exceeds rainfall': ~(t.max_annual_rr <= C['max_annual_rr']), 'negligible runoff': ~(t.median_rr >= C['min_median_rr']), 'mostly dry': t.zero_frac > C['max_zero_frac'], 'impossible daily flow': ~(t.max_daily <= C['max_daily_mm'])}); t['keep'] = ~r.any(axis=1); return t, r
if __name__ == '__main__':
    A = attributes(); A = A[A.area.notna()]; ids = A.index.values; print(len(ids), 'catchments;', list(A.columns))
    jobs = [('03', ['streamflow_mm']), ('05', ['p_brdwgd']), ('07', ['pet_gleam']), ('09', ['tmax_brdwgd', 'tmin_brdwgd'])]; ch = np.array_split(ids, 6)
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(read, [(k, c, x) for k, c in jobs for x in ch]))
    Q, P, E, T = (np.concatenate(R[6 * j:6 * j + 6]) for j in range(4)); Q, P, E = Q[..., 0], P[..., 0], E[..., 0]
    err = np.abs(A.area_ana / A.area_gsim - 1).values if 'area_ana' in A else np.zeros(len(ids)); met = np.concatenate([P[..., None], T], -1); full = ~np.isnan(met[:, :, 0]).all(1)
    t, r = quality(ids, Q, P, err); miss = np.isnan(met).mean((1, 2)); print(r.sum().to_string()); print('kept', t.keep.sum(), '| missing weather share among kept', np.quantile(miss[t.keep], [0, .5, 1]), '| PET missing', np.isnan(E[t.keep]).mean())
    t.to_csv(h.OUT / 'tables/brazil_qc.csv'); k = t.keep.values & (miss < .01); np.savez_compressed(h.OUT / 'brazil_raw.npz', ids=ids[k], Q=Q[k], met=met[k], pet=E[k]); a = A.loc[ids[k]]
    print('final', k.sum(), '| 2-digit basins', len(set(x // 1000000 for x in ids[k])), '| first digit', pd.Series(ids[k] // 10000000).value_counts().sort_index().to_dict(), '| P mean', np.nanquantile(np.nanmean(P[k], 1) * 365.25, [0, .5, 1]).round(), '| runoff ratio', t.median_rr[k].quantile([0, .5, 1]).round(2).tolist())
