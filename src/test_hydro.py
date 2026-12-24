import numpy as np, hydro as h
rng = np.random.default_rng(0); P = rng.gamma(.3, 20, 1500); E = 4 + 2 * np.sin(np.arange(1500) / 58)
def test_c_equals_python():
    for p in [(300, 0, 90, 1.7), (80, -4, 300, 1.1), (900, 3, 20, 4.6), (100, 2, 100, .5)]:
        assert np.allclose(h.gr4j(P, E, E, p)['Q'], h.gr4j_python(P, E, p), atol=1e-8)
def test_water_balance_closes():
    for p in [(300, 0, 90, 1.7), (80, -4, 300, 3.1), (900, 3, 20, 7.6)]:
        o = h.gr4j(P, E, E, p); ds = o['S'][-1] - .6 * p[0] + o['R'][-1] - .7 * p[2] + o['uh_left']
        assert abs(P.sum() + o['exch'].sum() - o['aet'].sum() - o['Q'].sum() - ds) < 1e-6
def test_zero_rain_forecast_uses_no_future_rain():
    p = (300, 1, 90, 2.3); a = h.gr4j(P, E, E, p); P2 = P.copy(); P2[700:] = 99; b = h.gr4j(P2, E, E, p)
    assert a['Q0'][700] == b['Q0'][700] and a['Q'][700] != b['Q'][700]
    P3 = P.copy(); P3[700] = 0; assert np.isclose(h.gr4j(P3, E, E, p)['Q'][700], a['Q0'][700])
def test_metrics():
    o = rng.gamma(1, 1, 500); assert h.nse(o, o) == 1 and abs(h.nse(o, np.full(500, o.mean()))) < 1e-12 and abs(h.kge(o, o) - 1) < 1e-9
