import sys; sys.path.insert(0,'src')
import numpy as np,evaluate as e,hydro as h,glob
C='net/';m=e.mask(h.VAL);nd=e.YR<=2009;n=np.load(C+'net.npz')['n']>0
def S(k):
    p=np.mean([np.load(f)['pred'] for f in sorted(glob.glob(C+f'runs/{k}_s*.npz'))],0);return np.array([h.nse(e.OBS[i][:nd.sum()][m[i][:nd.sum()]],p[i][m[i][:nd.sum()]]) for i in range(e.G)])
def cmp(a,b,sel=None,l=''):
    x,y=S(a),S(b);s=np.ones(len(x),bool) if sel is None else sel;d=(x-y)[s];ci=e.basin_ci(d,basin=e.BASIN[s])
    print(f'{l:38s} n={s.sum()} base {np.median(y[s]):.3f} new {np.median(x[s]):.3f} median change {np.median(d):+.4f} CI {ci.round(4)} improved {(d>0).mean():.0%} p {e.basin_signflip(d,basin=e.BASIN[s]):.3f}')
for q in('Q','noQ'):
    cmp(f'up_F_{q}_lstm',f'base_F_{q}_lstm',n,f'UPSTREAM {q}, networked'); cmp(f'up_F_{q}_lstm',f'base_F_{q}_lstm',~n,f'UPSTREAM {q}, headwater')
    cmp(f'pre_F_{q}_lstm_y2',f'base_F_{q}_lstm_y2',None,f'GR4J TEACHER {q}, 2 years')
cmp('pre_F_noQ_lstm','base_F_noQ_lstm',None,'GR4J TEACHER noQ, 24 years')
