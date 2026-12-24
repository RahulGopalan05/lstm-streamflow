"""Scoring for the additional experiments."""
import numpy as np, pandas as pd, hydro as h, evaluate as e, extensions as x
EXT = np.load(h.OUT / 'ext.npz')
def runs(fmt, seeds=range(5)):
    return np.mean([np.load(h.OUT / f'runs_ext/{fmt}_s{s}.npz')['pred'] for s in seeds], 0)
def ungauged(model): 
    """Each gauge is predicted only by the models that never saw its river basin."""
    p = np.stack([runs(f'ung_f{k}_{model}') for k in range(x.NFOLD)]); return p[EXT['fold'], np.arange(e.G)]
def ungauged_gr4j(): return np.stack([EXT[f'Q0_f{k}'][i, e.T0:] for i, k in enumerate(EXT['fold'])])
def lead(l):
    """Common days for lead l: Q(t), Q(t-1) and Q(t-l) observed. Baselines use nothing after day t-l."""
    tr = h.period(h.TRAIN); sh = lambda a: np.concatenate([np.full((e.G, l), np.nan), a[:, :-l]], 1); QL = sh(e.Q); err = sh(e.Q - e.Z['Qsim24']); fc = EXT[f'Qfc_l{l}']; ar = fc.copy()
    for i in range(e.G):
        k = tr & np.isfinite(e.Q[i] * err[i] * fc[i]); ar[i] = np.maximum(fc[i] + (err[i][k] * (e.Q[i] - fc[i])[k]).sum() / (err[i][k] ** 2).sum() * err[i], 0)
    return {'Persistence': QL[:, e.T0:], 'GR4J': fc[:, e.T0:], 'GR4J + error correction': ar[:, e.T0:]}, ~np.isnan(QL[:, e.T0:])
class Loose:
    """Same scores on the larger gauge set."""
    def __init__(s):
        z = np.load(h.OUT / 'prepared_loose.npz'); s.ids = z['ids']; Q = z['Q']; QP = np.concatenate([Q[:, :1] * np.nan, Q[:, :-1]], 1); s.o = Q[:, e.T0:]
        s.common = ~np.isnan(s.o) & ~np.isnan(QP[:, e.T0:]); s.basin = np.array(h.attrs().loc[s.ids].river_basin.tolist())
    def nse(s, p, per): m = s.common & (e.YR >= per[0]) & (e.YR <= per[1]); return np.array([h.nse(s.o[i][m[i]], p[i][m[i]]) for i in range(len(s.ids))])
def published_lstm():
    """Streamflow predictions distributed with CAMELS-IND (Mangukiya et al.), mm/day."""
    d = pd.read_csv(h.DATA / 'streamflow_timeseries/lstm_pred_streamflow.csv'); a = h.attrs().ghi_area; return np.stack([d[str(g)].values[e.T0:] * 86.4 / a[g] for g in e.IDS])
