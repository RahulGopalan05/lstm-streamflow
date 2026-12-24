"""Leakage tests: corrupt every observation from day t on; the inputs used up to day t must not change."""
import numpy as np, hydro as h, train as T
def check(name, t=12000):
    c = T.parse(name); a = T.build(c)[0][:, :t + 1].copy(); keep = {k: v.copy() for k, v in T.Z.items()}
    k = t + 1 if c['rain'] == 'P' else t                       # P setting may use day-t weather, never day-t flow
    T.Z['Q'][:, t:] = 77; T.Z['met'][:, k:] = 55; T.Z['pet'][:, k:] = 9
    clim = h.load_raw()[4][np.isin(h.load_raw()[0], T.Z['ids'])]
    for i in range(3):
        o = h.gr4j(T.Z['met'][i, :, 0], T.Z['pet'][i], clim[i], T.Z['par24'][i, :4])
        for v, n in (('Q', 'Qsim24'), ('S', 'Ssim24'), ('R', 'Rsim24'), ('Q0', 'Qfc24')): T.Z[n][i] = o[v]
    b = T.build(c)[0][:, :t + 1]; full = T.build(c)[0]; T.Z.update(keep)
    assert np.allclose(a[:3], b[:3], atol=1e-5), name
    assert not np.allclose(full[:3, t + 1:t + 9], T.build(c)[0][:3, t + 1:t + 9]); print('PASS no leakage', name)
if __name__ == '__main__':
    for n in ('F_Q_lstm', 'F_Q_phys', 'F_Q_resid', 'P_Q_lstm', 'P_Q_phys'): check(n)
