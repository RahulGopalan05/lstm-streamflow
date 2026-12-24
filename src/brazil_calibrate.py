"""GR4J calibrated on the 2- and 6-year Brazilian records (training years only)."""
import numpy as np, hydro as h, two_country as C, time
if __name__ == '__main__':
    d = C.data('brazil'); out = dict(ids=d['ids']); t = time.time(); P, E = np.ascontiguousarray(d['P']), np.ascontiguousarray(d['pet'])
    for n in (2, 6):
        c = h.calibrate(P, E, d['Q'], (2005 - n, 2004), workers=8); out[f'own{n}'] = np.stack([h.gr4j(P[i], E[i], E[i], c[i, :4])['Q'] for i in range(len(P))]).astype('f4'); out[f'par{n}'] = c
        print(n, 'years: median training objective', np.median(c[:, 4]).round(3), 'finite', np.isfinite(out[f'own{n}']).all(), f'{time.time() - t:.0f}s', flush=True)
    np.savez_compressed(h.OUT / 'own_brazil.npz', **out)
