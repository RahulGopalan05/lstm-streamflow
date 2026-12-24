# Prototypes scored on validation years 2005-2009 ONLY. usage: proto.py <variant>:<run-name> ; variant in base, up, pre
import sys,time; sys.path.insert(0,'src')
import numpy as np,torch,torch.nn as nn,train as T,hydro as h,os
C='net/';dev=T.dev;L=T.L;N=np.load(C+'net.npz')
def go(a):
    var,name=a.split(':');f=C+f'runs/{var}_{name}.npz'
    if os.path.exists(f): return
    os.makedirs(C+'runs',exist_ok=True);t=time.time();c=T.parse(name);X,y,base,sd,tr=T.build(c);full=h.period(h.TRAIN)
    if var=='up':
        U=N['U'];s=np.array([u[tr&(u[:,1]>0),0].std() if (tr&(u[:,1]>0)).sum()>50 else 1. for u in U])[:,None];s=np.where(s>0,s,1)
        v=T.lag(U[:,:,0])/s;fr=T.lag(U[:,:,1]);pi=np.sqrt(T.lag(N['Pinc']));pi=(pi-pi[:,tr].mean())/pi[:,tr].std();o=fr>0
        X=np.concatenate([X,np.stack([np.where(o,v,0),np.where(o,np.log(v+.01),0)/2,fr*2,pi],-1).astype('f4')],-1)
    torch.manual_seed(c['seed']);rng=np.random.default_rng(c['seed']);X=torch.tensor(X,device=dev);y=torch.tensor(y,device=dev);G=len(y)
    net=T.Net(X.shape[-1],c['hidden'],c['drop']).to(dev);v0,v1=np.where(h.period(h.VAL))[0][[0,-1]];v1+=1
    def fit(Y,per,eps,sched,stop):
        opt=torch.optim.Adam(net.parameters(),1e-3);i=np.where(per)[0];lo,hi=i[0]-T.WARM_TR,i[-1]+1-L;ok=~torch.isnan(Y);y0=torch.nan_to_num(Y);best,wait,state=9e9,0,None
        oo=~torch.isnan(y);yy=torch.nan_to_num(y)
        for ep in range(eps):
            net.train()
            for g_ in opt.param_groups:g_['lr']=sched(ep)
            for _ in range(55):
                g=torch.tensor(rng.integers(0,G,T.BATCH),device=dev);s=torch.tensor(rng.integers(lo,hi+1,T.BATCH),device=dev)
                m=T.windows(ok,g,s)[:,T.WARM_TR:];e=(net(T.windows(X,g,s))[:,T.WARM_TR:]-T.windows(y0,g,s)[:,T.WARM_TR:])**2
                loss=(e*m).sum()/m.sum();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            if not stop: continue
            m=oo[:,v0:v1];val=(((T.predict(net,X,v0,v1)-yy[:,v0:v1])**2*m).sum(1)/m.sum(1)).mean().item()
            if val<best:best,wait,state=val,0,{k:v.clone() for k,v in net.state_dict().items()}
            else:
                wait+=1
                if wait>=T.PATIENCE:break
        if stop:net.load_state_dict(state)
        return best
    sch=lambda e:1e-3 if e<15 else 3e-4 if e<28 else 1e-4
    if var in('teach','shuf','long'):
        ny=c['years'];sim=T.Z[f'Qsim{ny}'];per=full
        if var=='shuf':   # GR4J tuned to a different river, on this river's own weather
            r=np.random.default_rng(1000+c['seed']);p_=r.permutation(G)
            while (p_==np.arange(G)).any(): p_=r.permutation(G)
            Pm,E=T.Z['met'][:,:,0],T.Z['pet'];sim=np.stack([h.gr4j(Pm[i],E[i],E[i],T.Z[f'par{ny}'][p_[i],:4])['Q'] for i in range(G)])
            sim=sim*sd/np.maximum(sim[:,tr].std(1)[:,None],.05*sd)
        if var=='long': tgt=y;per=tr      # same extra training steps, observed flow only
        else: tgt=torch.tensor((sim/sd).astype('f4'),device=dev)
        keep=X
        if c['q'] and var!='long':        # practice stage must not see observed flow: the simulated flow stands in for it
            X=X.clone();v=torch.tensor((T.lag(sim)/sd).astype('f4'),device=dev);X[:,:,8]=v;X[:,:,9]=torch.log(v+.01)/2;X[:,:,10]=1
        fit(tgt,per,15,lambda e:1e-3,False);X=keep
    b=fit(y,tr,T.MAX_EP,sch,True);p=T.predict(net,X,v0,v1).cpu().numpy();np.savez_compressed(f,pred=np.maximum(p*sd,0).astype('f4'));print(a,round(b,4),round(time.time()-t),'s',flush=True)
for a in sys.argv[1:]:go(a)
