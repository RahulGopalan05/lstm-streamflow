import numpy as np, hydro as h, two_country as C
d = C.data('india'); k = 13000
def test_no_future():
    a = C.inputs(d, C.shown(d, 2), 1.)[:, :k + 1]; e = {x: (v.copy() if hasattr(v, 'copy') else v) for x, v in d.items()}
    e['Q'][:, k:] = 77; e['P'][:, k:] = 55; e['met'][:, k:] = 55; e['pet'][:, k:] = 9; b = C.inputs(e, C.shown(e, 2), 1.); assert np.allclose(a, b[:, :k + 1], atol=1e-5) and not np.allclose(b[:, k + 1], C.inputs(d, C.shown(d, 2), 1.)[:, k + 1])
def test_short_record_hides_everything_else():
    e = {x: (v.copy() if hasattr(v, 'copy') else v) for x, v in d.items()}; e['Q'][:, h.YEAR < 2003] = 99
    (y1, s1), (y2, s2) = C.targets(d, 2), C.targets(e, 2); assert np.array_equal(y1, y2, equal_nan=True) and np.array_equal(s1, s2) and np.array_equal(C.shown(d, 2), C.shown(e, 2), equal_nan=True)
    e['Q'][:, h.YEAR > 2004] = 55; y3, s3 = C.targets(e, 2); assert np.array_equal(y1, y3, equal_nan=True) and np.array_equal(s1, s3)
def test_random_teachers_ignore_flow():
    e = dict(d); e['Q'] = d['Q'] * np.nan
    for t in ('gr4j', 'hbv', 'lin'): a = C.simulate(d, t, 1, 'india'); assert np.array_equal(a, C.simulate(e, t, 1, 'india')) and np.isfinite(a).all() and (a >= 0).all()
if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('PASS', n)
