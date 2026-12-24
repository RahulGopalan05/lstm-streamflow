import sys; sys.path.insert(0,'src')
import numpy as np,pandas as pd,hydro as h,figures as F,os
from matplotlib.path import Path as MP
C='net/'
def make():
    ids,Q,met,pet,clim=h.load_raw();t,r=h.quality_control(ids,Q,met[:,:,0]);a=h.attrs();area=a.ghi_area
    tr=h.period(h.TRAIN)
    # an upstream gauge may have gaps or be dry; it may not have impossible or mis-scaled flows
    good=~(r['area mismatch']|r['runoff exceeds rainfall']|r['impossible daily flow']).values&((~np.isnan(Q[:,tr])).mean(1)>.3)
    P=F.catchment_polygons();ix={g:i for i,g in enumerate(ids)};kept=np.load(h.OUT/'prepared.npz')['ids']
    paths={g:[MP(p) for p in P[g]] for g in ids}
    def inside(u,g):  # gauge u lies inside catchment g, and most of u's catchment does too
        if u==g or area[u]>=.95*area[g] or a.river_basin[u]!=a.river_basin[g]: return False
        v=np.concatenate(P[u]);v=v[::max(1,len(v)//200)]
        c=np.zeros(len(v),bool)
        for p in paths[g]: c|=p.contains_points(v,radius=0)
        return c.mean()>.5
    up={g:[u for u in ids if good[ix[u]] and inside(u,g)] for g in ids}
    direct={g:[u for u in up[g] if not any(u in up[w] for w in up[g])] for g in kept}
    return ids,Q,met,up,direct,area,ix,kept
if __name__=='__main__':
    ids,Q,met,up,direct,area,ix,kept=make()
    n=np.array([len(direct[g]) for g in kept]);frac=np.array([sum(area[u] for u in direct[g])/area[g] for g in kept])
    print('kept',len(kept),'with upstream',(n>0).sum(),'n direct',np.bincount(n),'area frac quantiles',np.quantile(frac[n>0],[0,.25,.5,.75,1]).round(2))
    T=Q.shape[1];U=np.zeros((len(kept),T,3));Pinc=np.zeros((len(kept),T))
    for k,g in enumerate(kept):
        num=np.zeros(T);w=np.zeros(T);vol=met[ix[g],:,0]*area[g]
        for u in direct[g]:
            q=Q[ix[u]];o=~np.isnan(q);num+=np.where(o,q,0)*area[u];w+=o*area[u];vol=vol-met[ix[u],:,0]*area[u]
        U[k,:,0]=np.divide(num,w,out=np.zeros(T),where=w>0);U[k,:,1]=w/area[g];rest=area[g]-sum(area[u] for u in direct[g])
        Pinc[k]=np.clip(vol/rest,0,None) if rest>.1*area[g] else met[ix[g],:,0]
    np.savez(C+'net.npz',U=U,Pinc=Pinc,n=n,frac=frac)
    tr,va=h.period(h.TRAIN),h.period(h.VAL);L=lambda x,j:np.r_[np.full(j,np.nan),x[:-j]];rows=[]
    for k in np.where(n>0)[0]:
        q=Q[ix[kept[k]]];p=met[ix[kept[k]],:,0];u=np.where(U[k,:,1]>0,U[k,:,0],np.nan)
        b=[np.ones(T)]+[L(q,j) for j in(1,2,3)]+[L(p,j) for j in(1,2,3)];x=[L(u,1),L(u,2),L(u,3)]
        ok=np.isfinite(np.stack(b+x+[q])).all(0);s=[]
        for f in(b,b+x):
            X=np.stack(f,1);c=np.linalg.lstsq(X[ok&tr],q[ok&tr],rcond=None)[0];s.append(h.nse(q[ok&va],np.maximum(X[ok&va]@c,0)) if (ok&va).sum()>200 else np.nan)
        rows.append(s)
    r=np.array(rows);d=r[:,1]-r[:,0];m=np.isfinite(d);print('LINEAR, validation: gauges',m.sum(),'median NSE',np.median(r[m],0).round(3),'median gain',np.median(d[m]).round(4),'improved',(d[m]>0).mean().round(2),'gain quantiles',np.quantile(d[m],[.1,.25,.75,.9]).round(3))
