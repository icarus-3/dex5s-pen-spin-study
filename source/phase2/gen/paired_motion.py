"""Does a held-out feature predict motion *differences* between counterfactual rollouts?

Models see one condition at a time. Contrasts are computed *after* out-of-motion
prediction. Training is strictly ID, and uses exactly the folds of temporal.py.
"""
from pathlib import Path
import argparse
import numpy as np
from collect import csv, npz
import temporal as tm
from design import ROOT,CLIPS

MODELS=['static','true_velocity','obs_action','hidden_action','diff_obs','diff_hidden',
        'oracle_velocity','both_current','obs_and_lags','both_lags']
PAIRS=[('hidden_action','obs_action'),('diff_hidden','diff_obs'),('diff_obs','obs_action'),
       ('diff_hidden','hidden_action'),('both_current','obs_action'),('obs_and_lags','diff_obs'),
       ('both_lags','diff_obs'),('oracle_velocity','obs_action'),('true_velocity','diff_obs')]
def predict(s,j,model,a,b,train,c,y):
    if model in tm.MODELS:
        return tm.diagnostics(s,j,model,(a,b),train,c,y)
    x=s['history']
    if model=='both_current':
        m=x[a,b,0,:]
    else:
        d=335 if model=='both_lags' else 207
        lags=len(tm.LAGS)-1
        use_current=int(model=='obs_and_lags')
        m=np.empty((len(a),(lags+use_current)*d),'f')
        current=x[a,b,0,:d]
        if use_current: m[:,lags*d:]=current
        for i in range(lags):
            np.subtract(current,x[a,b,i+1,:d],out=m[:,d*i:d*(i+1)])
    return tm.held_prediction(m,y,train,c)

def run(root,out):
    store=tm.load(root)
    n=store['n']
    w=store['w']; t=store['t']
    groups=np.array([0,0,0,0,1,2,3,4,5,6])
    assert tm.JOBS[1]=='base' and len(tm.JOBS)==len(groups)
    boot=tm.boot_matrix(n).astype('d')
    data=[];deltas=[];byclip=[]
    for j,h in enumerate(tm.H):
        live=store['remain']>=h
        a,b=np.where(live)
        tr=a<4
        c=np.asarray(CLIPS)[w[b]//n]
        y=store['label'][a,j,b]
        u,k=np.where(live&live[1][None,:]&(np.arange(len(groups))!=1)[:,None])
        common=live.all(0)[k]
        assert len(np.unique(k[common]))*9==common.sum()
        metric=tm.Z
        L=np.empty((len(k),len(MODELS),2),'f')
        for i,model in enumerate(MODELS):
            pred=predict(store,j,model,a,b,tr,c,y)
            assert np.isfinite(pred).all()
            error=np.full((*live.shape,6),np.nan,'d')
            error[a,b]=pred-y
            L[:,i]=np.square((error[u,k]-error[1,k]).reshape(-1,2,3)).sum(-1)
            if model=='static':
                # Every arm has exactly the same reference. The reference-only pair estimator is zero.
                for base in ['reference_step','reference_future']:
                    tmp=np.zeros_like(error)
                    tmp[a,b]=predict(store,j,base,a,b,tr,c,y)
                    assert np.array_equal(tmp[u,k],tmp[1,k])
        assert np.isfinite(L).all()
        np.savez_compressed(out/f'paired_motion_{h*20:03d}ms.npz',loss=L,models=MODELS,metrics=metric,
                  condition=u.astype('i1'),keys=tm.JOBS,tick=t[k].astype('i2'),world=w[k].astype('i2'),common=common)
        for part,mask in [('common',common),('pair',np.ones_like(common,bool))]:
            for d,name in enumerate(tm.LABELS):
                ix=mask&(groups[u]==d)
                world=w[k[ix]]
                s=np.zeros((boot.shape[1],len(MODELS),len(metric)),'d')
                np.add.at(s,world,L[ix])
                count=np.bincount(world,minlength=boot.shape[1])
                assert count.min()>0
                avg=s.sum(0)/count.sum()
                draw=((boot@s.reshape(len(count),-1))/(boot@count[:,None])).reshape(len(boot),*avg.shape)
                header=dict(ms=h*20,scope=part,domain=name,n=int(ix.sum()),
                         coverage=ix.sum()/(len(t)*(3 if d==0 else 1)))
                for m,label in enumerate(metric):
                    for r,f in enumerate(MODELS):
                        lo,hi=np.quantile(1-draw[:,r,m]/draw[:,0,m],[.025,.975])
                        data.append(dict(**header,feature=f,metric=label,rmse=np.sqrt(avg[r,m]),
                            skill=1-avg[r,m]/avg[0,m],lo=lo,hi=hi))
                        for z,clip in enumerate(CLIPS):
                            sl=slice(z*n,(z+1)*n)
                            byclip.append(dict(ms=h*20,scope=part,domain=name,feature=f,metric=label,
                               clip=clip,n=int(count[sl].sum()),rmse=np.sqrt(s[sl,r,m].sum()/count[sl].sum()),
                               skill=1-s[sl,r,m].sum()/s[sl,0,m].sum()))
                    for f,g in PAIRS:
                        r=MODELS.index(f);p=MODELS.index(g)
                        lo,hi=np.quantile(draw[:,r,m]-draw[:,p,m],[.025,.975])
                        deltas.append(dict(**header,feature=f,vs=g,metric=label,
                               diff_mse=avg[r,m]-avg[p,m],lo=lo,hi=hi))
        print('Paired change',h,'steps',len(k),'joint',int(common.sum()),flush=True)
    for suffix,rows in [('scores',data),('effects',deltas),('clips',byclip)]:
        csv(out/('paired_motion_'+suffix+'.csv'),rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=ROOT/'tables')
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    run(a.data,a.out)

