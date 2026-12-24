"""Development scores on India, 2005-2009 only. Median NSE of the seed-average forecast after each fixed number of epochs."""
import glob, re, numpy as np, pandas as pd, evaluate as e, hydro as h
n = np.load(sorted(glob.glob(str(h.OUT / 'runs_dev/none*')))[0])['p1'].shape[1]; m = e.mask(h.VAL)[:, :n]; EP = [0, 1, 2, 3, 5, 8, 12, 20]
def nse(p): return np.array([h.nse(e.OBS[i, :n][m[i]], p[i][m[i]]) for i in range(e.G)])
def load(cfg):
    f = sorted(glob.glob(str(h.OUT / f'runs_dev/{cfg}_s9?.npz')))
    if len(f) < 3: return None
    D = [np.load(x) for x in f]; return {k: nse(np.mean([d[f'p{k}'] for d in D], 0)) for k in EP if f'p{k}' in D[0].files}
if __name__ == '__main__':
    cf = sorted({re.sub(r'_s\d+\.npz$', '', x.split('/')[-1]) for x in glob.glob(str(h.OUT / 'runs_dev/*.npz'))}, key=lambda c: (c.split('_')[2], c.split('_')[1], c.split('_')[3], c)); r = {}
    for c in cf:
        v = load(c)
        if v: r[c] = {k: np.median(x) for k, x in v.items()}
    print(pd.DataFrame(r).T.reindex(columns=EP).round(3).to_string())
