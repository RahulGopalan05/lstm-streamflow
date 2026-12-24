"""QC + GR4J calibration -> outputs_v3/prepared.npz (+ reduced-record variants)."""
import numpy as np, hydro as h, time
t=time.time(); ids,Q,met,pet,clim=h.load_raw(); P=met[:,:,0]
qc,r=h.quality_control(ids,Q,P); (h.OUT/'tables').mkdir(parents=True,exist_ok=True); qc.to_csv(h.OUT/'tables/qc_all_gauges.csv')
k=qc.keep.values; print(r.sum().to_string(),'\nkept',k.sum(),'of',len(k),'| Pathagudem:',qc.reasons[3071],'| load s',round(time.time()-t))
ids,Q,met,pet,clim=ids[k],Q[k],met[k],pet[k],clim[k]; print('NaN met',np.isnan(met).sum())
out=dict(ids=ids,Q=Q,met=met,pet=pet)
for ny in (24,6,2):
    c=h.calibrate(met[:,:,0],pet,Q,(2005-ny,2004)); s=[h.gr4j(met[i,:,0],pet[i],clim[i],c[i,:4]) for i in range(len(ids))]
    out[f'par{ny}']=c
    for v in ('Q','S','R','Q0'): out[f'{v}sim{ny}' if v!='Q0' else f'Qfc{ny}']=np.stack([x[v] for x in s])
    m=h.period(h.TEST); n=[h.nse(Q[i][m&~np.isnan(Q[i])],s[i]['Q'][m&~np.isnan(Q[i])]) for i in range(len(ids))]
    print(ny,'yr: cal score median %.3f | test NSE quartiles'%np.median(c[:,4]),np.percentile(n,[0,25,50,75,100]).round(3),'t',round(time.time()-t),flush=True)
np.savez_compressed(h.OUT/'prepared.npz',**out)
