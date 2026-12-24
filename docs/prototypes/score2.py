import sys; sys.path.insert(0,'src')
import numpy as np,evaluate as e,hydro as h,glob
C='net/';m=e.mask(h.VAL);nd=e.YR<=2009;n=np.load(C+'net.npz')['n']>0
def S(k):
    p=np.mean([np.load(f)['pred'] for f in sorted(glob.glob(C+f'runs/{k}_s*.npz'))],0);return np.array([h.nse(e.OBS[i][:nd.sum()][m[i][:nd.sum()]],p[i][m[i][:nd.sum()]]) for i in range(e.G)])
def cmp(a,b,sel=None,l=''):
    x,y=S(a),S(b);s=np.ones(len(x),bool) if sel is None else sel;d=(x-y)[s];ci=e.basin_ci(d,basin=e.BASIN[s])
    print(f'{l:38s} n={s.sum()} base {np.median(y[s]):.3f} new {np.median(x[s]):.3f} median change {np.median(d):+.4f} CI {ci.round(4)} improved {(d>0).mean():.0%} p {e.basin_signflip(d,basin=e.BASIN[s]):.3f}')
M={'phys':'inputs','resid':'error model'}
def main(k,seeds=3):
    p=np.mean([np.load(h.OUT/f'runs/{k}_s{j}.npz')['pred'] for j in range(seeds)],0);return p
_S=S
def S(k):
    if not k.startswith('main:'): return _S(k)
    p=main(k[5:]);return np.array([h.nse(e.OBS[i][m[i]],p[i][m[i]]) for i in range(e.G)])
for y,sx in((2,'_y2'),(6,'_y6'),(24,'')):
    for q in('noQ','Q'):
        t='pre' if q=='noQ' and y!=6 else 'teach';A=f'{t}_F_{q}_lstm{sx}';b=f'base_F_{q}_lstm{sx}' if y!=6 else f'main:F_{q}_lstm_y6';l=f'{y}y {q}: '
        cmp(A,b,None,l+'TEACHER vs LSTM')
        for k in('phys','resid'):cmp(A,f'main:F_{q}_{k}{sx}',None,l+f'teacher vs GR4J {M[k]}')
        if y!=6:
            for k in('long','shuf'):
                if glob.glob(C+f'runs/{k}_F_{q}_lstm{sx}_s*'):cmp(A,f'{k}_F_{q}_lstm{sx}',None,l+f'teacher vs {k}');cmp(f'{k}_F_{q}_lstm{sx}',b,None,l+f'{k} vs LSTM')
