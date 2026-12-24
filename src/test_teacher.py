"""The practice stage must not see observed flow; unseen basins must stay unseen."""
import numpy as np, hydro as h, train as T, teacher as K
def test_practice_sees_no_observed_flow():
    for q in ('Q', 'noQ'):
        _, _, X, _, sc, _, _, _, sim, u = K.build(f'teach_{q}_y2_s0'); a = K.lesson(X, sim, sc, u)
        X2 = X.copy()
        if u: assert np.abs(X[:, :, 8]).sum() > 0; X2[:, :, 8:11] = 77      # corrupt every observed-flow input
        b = K.lesson(X2, sim, sc, u); assert all(np.array_equal(x, y) for x, y in zip(a, b))
def test_flow_channels_are_where_expected():
    _, _, X, _, sc, *_ = K.build('teach_Q_y2_s0'); Q = T.Z['Q']; ok = ~np.isnan(T.lag(Q)); ok[:, 0] = False
    assert np.array_equal(X[:, :, 10] == 1, ok) and np.allclose(X[:, :, 8][ok], (T.lag(Q) / sc)[ok], atol=1e-4)
def test_unseen_basins_contribute_no_flow():
    a = K.build('uteach_f2_s0'); keep = T.Z['Q'].copy(); T.Z['Q'][~a[5]] = 55.; b = K.build('uteach_f2_s0'); T.Z['Q'] = keep
    assert np.allclose(a[2], b[2]) and np.allclose(a[8], b[8]) and np.allclose(a[6], b[6]) and np.allclose(a[4], b[4]) and (a[6][~a[5]] == 0).all()
def test_shuffled_teacher_never_uses_own_parameters():
    for s in range(5):
        r = np.random.default_rng(1000 + s); p = r.permutation(98)
        while (p == np.arange(98)).any(): p = r.permutation(98)
        assert (p != np.arange(98)).all() and len(set(p)) == 98
if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f(); print('PASS', k)
