"""Data loading, quality control, GR4J and metrics for the CAMELS-IND physics-ML study."""
import ctypes, hashlib, os, subprocess, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import differential_evolution

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/camels_ind/camels_data'
OUT = ROOT / 'outputs_v3'
DATES = pd.date_range('1980-01-01', '2020-12-31')
YEAR = DATES.year.values
TRAIN, VAL, TEST = (1981, 2004), (2005, 2009), (2010, 2020)   # 1980 is GR4J warm-up
MET = ['prcp(mm/day)', 'tmax(C)', 'tmin(C)', 'srad_sw(w/m2)', 'rel_hum(%)', 'wind(m/s)']
QC = dict(min_cov_train=.6, min_cov_val=.6, min_cov_test=.5, max_area_err=.15,
          max_annual_rr=1.2, min_median_rr=.05, max_zero_frac=.5, max_daily_mm=500.)

def period(lo_hi): return (YEAR >= lo_hi[0]) & (YEAR <= lo_hi[1])

def attrs():
    d = [pd.read_csv(DATA / f'attributes_csv/camels_ind_{k}.csv', index_col='gauge_id')
         for k in ('name', 'topo', 'land', 'soil', 'geol', 'anth')]
    return pd.concat(d, axis=1)

def load_raw():
    """Returns gauge ids, Q (mm/day), met [gauge, day, var], PET (mm/day)."""
    sf = pd.read_csv(DATA / 'streamflow_timeseries/streamflow_observed.csv')
    assert (pd.to_datetime(sf[['year', 'month', 'day']]).values == DATES.values).all()
    ids = [int(c) for c in sf.columns[3:]]; area = attrs().ghi_area
    Q = np.stack([sf[str(g)].values * 86.4 / area[g] for g in ids])
    met, pet = [], []
    doy = DATES.dayofyear.values
    for g in ids:
        f = pd.read_csv(DATA / f'catchment_mean_forcings/{g:05d}.csv')
        assert (pd.to_datetime(f[['year', 'month', 'day']]).values == DATES.values).all()
        met.append(f[MET].values); pet.append(f['pet(mm/day)'].values)
    pet = np.stack(pet); tr = period(TRAIN)
    clim = np.stack([pd.Series(p[tr]).groupby(doy[tr]).mean().reindex(range(1, 367)).interpolate().values[doy - 1] for p in pet])
    pet = np.where(np.isnan(pet), clim, pet)      # the product starts in 1981; 1980 = training climatology
    return np.array(ids), Q, np.stack(met), pet, clim

def quality_control(ids, Q, P):
    """Rules use only observations and rainfall, never model performance."""
    a = attrs(); rows = []
    for i, g in enumerate(ids):
        q, p = Q[i], P[i]; ok = ~np.isnan(q)
        ann = pd.DataFrame(dict(y=YEAR[ok], q=q[ok], p=p[ok])).groupby('y').agg(q=('q', 'sum'), p=('p', 'sum'), n=('q', 'size'))
        rr = (ann.q / ann.p)[ann.n >= 300]
        rows.append(dict(gauge_id=g, cov_train=ok[period(TRAIN)].mean(), cov_val=ok[period(VAL)].mean(),
            cov_test=ok[period(TEST)].mean(), area_err=abs(a.cwc_area[g] / a.ghi_area[g] - 1),
            max_annual_rr=rr.max(), median_rr=rr.median(), zero_frac=(q[ok] == 0).mean(), max_daily=np.nanmax(q)))
    t = pd.DataFrame(rows).set_index('gauge_id'); r = pd.DataFrame(index=t.index)
    r['coverage'] = (t.cov_train < QC['min_cov_train']) | (t.cov_val < QC['min_cov_val']) | (t.cov_test < QC['min_cov_test'])
    r['area mismatch'] = t.area_err > QC['max_area_err']
    r['runoff exceeds rainfall'] = ~(t.max_annual_rr <= QC['max_annual_rr'])
    r['negligible runoff'] = ~(t.median_rr >= QC['min_median_rr'])
    r['mostly dry'] = t.zero_frac > QC['max_zero_frac']
    r['impossible daily flow'] = t.max_daily > QC['max_daily_mm']
    t['reasons'] = [', '.join(r.columns[x]) for x in r.values]; t['keep'] = ~r.any(axis=1)
    return t, r

# ---------------------------------------------------------------- GR4J
BOUNDS = [(10, 3000), (-10, 10), (5, 1000), (.5, 10)]
_dp = np.ctypeslib.ndpointer(float, flags='C')
def _lib():
    src = ROOT / 'src/gr4j.c'; tag = hashlib.md5(src.read_bytes()).hexdigest()[:10]
    so = Path(tempfile.gettempdir()) / f'gr4j_{os.getuid()}_{tag}.so'
    if not so.exists():
        tmp = f'{so}.{os.getpid()}'; subprocess.run(['gcc', '-O2', '-shared', '-fPIC', str(src), '-o', tmp, '-lm'], check=True); os.replace(tmp, so)
    L = ctypes.CDLL(str(so)); L.score.restype = ctypes.c_double
    L.score.argtypes = [_dp, _dp, ctypes.c_int, ctypes.c_int, _dp, _dp, ctypes.c_double, _dp]
    L.gr4j.argtypes = [_dp, _dp, _dp, ctypes.c_int] + [_dp] * 8; L.gr4j.restype = None
    return L
_c = lambda x: np.ascontiguousarray(x, float)

def gr4j(P, E, Eclim, params):
    n = len(P); o = {k: np.empty(n) for k in ('Q', 'S', 'R', 'Q0', 'aet', 'exch')}; left = np.empty(1)
    _lib().gr4j(_c(P), _c(E), _c(Eclim), n, _c(params), *o.values(), left); o['uh_left'] = left[0]
    return o

def _cal(a):
    P, E, q, i0, i1 = a; L = _lib(); buf = np.empty(len(P)); P, E, q = _c(P), _c(E), _c(q); eps = .01 * np.nanmean(q[i0:i1])
    r = differential_evolution(lambda p: -L.score(P, E, i1, i0, _c(p), q, eps, buf), BOUNDS, seed=42, maxiter=150, popsize=15, tol=1e-6)
    return np.r_[r.x, -r.fun]

def calibrate(P, E, Q, years, workers=10):
    k = np.where(period(years))[0]; i0, i1 = k[0], k[-1] + 1
    with ProcessPoolExecutor(workers) as ex:
        return np.array(list(ex.map(_cal, [(P[i], E[i], Q[i], i0, i1) for i in range(len(P))])))

def gr4j_python(P, E, params, x0=(.6, .7)):
    """Slow reference implementation, used only to test the C code."""
    x1, x2, x3, x4 = params; S, R = x0[0] * x1, x0[1] * x3
    s1 = lambda t: 0 if t <= 0 else min(t / x4, 1) ** 2.5
    s2 = lambda t: 0 if t <= 0 else (.5 * (t / x4) ** 2.5 if t <= x4 else (1 - .5 * (2 - t / x4) ** 2.5 if t < 2 * x4 else 1))
    u1 = np.diff([s1(j) for j in range(int(np.ceil(x4)) + 1)]); u2 = np.diff([s2(j) for j in range(int(np.ceil(2 * x4)) + 1)])
    pend1, pend2 = np.zeros(len(P) + 50), np.zeros(len(P) + 50); Q = []
    for t, (p, e) in enumerate(zip(P, E)):
        pn, en = max(p - e, 0), max(e - p, 0); r = S / x1
        ps = x1 * (1 - r * r) * np.tanh(pn / x1) / (1 + r * np.tanh(pn / x1)); es = S * (2 - r) * np.tanh(en / x1) / (1 + (1 - r) * np.tanh(en / x1))
        S += ps - es; perc = S * (1 - (1 + (4 / 9 * S / x1) ** 4) ** -.25); S -= perc; pr = perc + pn - ps
        pend1[t:t + len(u1)] += .9 * pr * u1; pend2[t:t + len(u2)] += .1 * pr * u2
        F = x2 * (R / x3) ** 3.5; R = max(0, R + pend1[t] + F); qr = R * (1 - (1 + (R / x3) ** 4) ** -.25); R -= qr
        Q.append(qr + max(0, pend2[t] + F))
    return np.array(Q)

# ---------------------------------------------------------------- metrics (o, s: 1-D, no NaN)
def nse(o, s): return 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum()
def kge(o, s):
    r = np.corrcoef(o, s)[0, 1] if s.std() > 0 else 0.
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)
def pbias(o, s): return 100 * (s - o).sum() / o.sum()
