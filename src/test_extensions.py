"""Leakage and consistency tests for the additional experiments."""
import extensions as x, train as T, numpy as np
def test_lead1_matches_main_experiment():
    for m in ('lstm', 'phys', 'resid'):
        a, b = T.build(T.parse('F_Q_' + m)), x.build(f'lead1_Q_{m}_s0'); assert np.allclose(a[0], b[0], atol=1e-5) and np.allclose(a[1], b[1], atol=1e-5, equal_nan=True)
def test_heldout_flow_is_never_used():
    for m in ('lstm', 'phys', 'resid'):
        A = x.build(f'ung_f2_{m}_s0'); ho = ~A[4]; assert ho.any(); keep = T.Z['Q'].copy(); T.Z['Q'][ho] *= 7; B = x.build(f'ung_f2_{m}_s0'); T.Z['Q'] = keep
        assert all(np.allclose(A[k], B[k]) for k in (0, 2, 3, 5)) and (A[5][ho] == 0).all()
def test_longer_leads_use_nothing_after_issue_time(t=12000):
    ext = np.load(x.h.OUT / 'ext.npz')
    for l in (2, 3):
        a = x.build(f'lead{l}_Q_lstm_s0')[0][:, :t + 1]; q, m = T.Z['Q'].copy(), T.Z['met'].copy(); T.Z['Q'][:, t - l + 1:] = 5; T.Z['met'][:, t - l + 1:] = 5
        b = x.build(f'lead{l}_Q_lstm_s0')[0][:, :t + 1]; T.Z['Q'], T.Z['met'] = q, m; assert np.allclose(a, b, atol=1e-5)
        P = m[0, :, 0].copy(); P[t - l + 1:] = 88; o = x.lead_forecast(P, T.Z['pet'][0], T.Z['pet'][0], T.Z['par24'][0, :4], l); o2 = x.lead_forecast(m[0, :, 0], T.Z['pet'][0], T.Z['pet'][0], T.Z['par24'][0, :4], l)
        assert o[t] == o2[t] and o[t + 5] != o2[t + 5]
if __name__ == '__main__':
    for n in dir():
        if n.startswith('test_'): globals()[n](); print('PASS', n)
