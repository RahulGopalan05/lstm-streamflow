"""Uncalibrated teachers: GR4J and an HBV-type model with parameters drawn at random from ordinary literature ranges. No flow data are used."""
import numpy as np, hydro as h
GR4J_R = dict(x1=(100, 1200), x2=(-5, 3), x3=(20, 300), x4=(1.1, 2.9))            # x1, x3 drawn on a log scale
HBV_R = dict(FC=(50, 500), LP=(.3, 1), BETA=(1, 6), PERC=(.1, 3), UZL=(5, 100), K0=(.1, .5), K1=(.01, .2), K2=(.001, .1), MB=(1, 5))
def gr4j_random(P, E, rng):
    G = len(P); u = {k: rng.uniform(0, 1, G) for k in GR4J_R}; par = np.stack([np.exp(np.log(a) + u[k] * np.log(b / a)) if k in ('x1', 'x3') else a + u[k] * (b - a) for k, (a, b) in GR4J_R.items()], 1)
    return np.stack([h.gr4j(P[i], E[i], E[i], par[i])['Q'] for i in range(G)])
def hbv(P, E, p, states=False):
    """HBV without snow: soil box, upper and lower response boxes, triangular routing. P, E: [gauge, day]; p: dict of arrays."""
    G, T = P.shape; sm, uz, lz = .5 * p['FC'], np.zeros(G), np.full(G, 10.); q, aet = np.empty((G, T)), np.empty((G, T)); s0 = sm + uz + lz
    for t in range(T):
        r = P[:, t] * np.minimum(sm / p['FC'], 1) ** p['BETA']; sm = sm + P[:, t] - r; over = np.maximum(sm - p['FC'], 0); sm -= over; r += over
        a = np.minimum(E[:, t] * np.minimum(sm / (p['LP'] * p['FC']), 1), sm); sm = sm - a; uz = uz + r; c = np.minimum(p['PERC'], uz); uz = uz - c; lz = lz + c
        q0 = p['K0'] * np.maximum(uz - p['UZL'], 0); uz = uz - q0; q1 = p['K1'] * uz; uz = uz - q1; q2 = p['K2'] * lz; lz = lz - q2; q[:, t] = q0 + q1 + q2; aet[:, t] = a
    out = np.zeros_like(q); cum = lambda x: np.where(x < .5, 2 * x ** 2, 1 - 2 * (1 - x) ** 2)
    for j in range(5): w = cum(np.clip((j + 1) / p['MB'], 0, 1)) - cum(np.clip(j / p['MB'], 0, 1)); out[:, j:] += w[:, None] * q[:, :T - j]
    return (out, q, aet, s0, sm + uz + lz) if states else out
def hbv_random(P, E, rng): return hbv(P, E, {k: rng.uniform(a, b, len(P)) for k, (a, b) in HBV_R.items()})
if __name__ == '__main__':
    z = np.load(h.OUT / 'prepared.npz'); P, E = z['met'][:, :, 0], z['pet']; rng = np.random.default_rng(0); p = {k: rng.uniform(a, b, len(P)) for k, (a, b) in HBV_R.items()}
    o, q, a, s0, s1 = hbv(P, E, p, True); assert np.abs(P.sum(1) - q.sum(1) - a.sum(1) - (s1 - s0)).max() < 1e-6 and np.allclose(o[:, :-10].sum(1), q[:, :-10].sum(1), rtol=.01) and (o >= 0).all(); print('PASS HBV water balance')
    P2 = P.copy(); P2[:, 9000:] = 50; assert np.array_equal(hbv(P2, E, p)[:, :9000], o[:, :9000]); print('PASS HBV uses no future rain')
