"""Matched-count phase coverage controls for the one-step diagnostic."""
from pathlib import Path
import numpy as np
import pandas as pd
from temporal import load,SPARSE,MASS,held_prediction,boot_matrix
from collect import csv
from design import CLIPS,ROOT

def analysis(s,out):
    n=s['n']
    assert len(s['keys'])==4
    a,b=np.where(s['remain']>=1)
    w=s['w'][b];clip=np.asarray(CLIPS)[w//n]
    y=s['label'][a,0,b,:3]
    fixed=np.isin(s['t'][b],SPARSE)
    N=len(CLIPS)*n
    equal=[]
    g=a*N+w
    for rep in range(8):
        rng=np.random.default_rng([13328,rep])
        use=np.zeros(len(a),bool)
        for u in np.unique(g):
            k=min(((g==u)&fixed).sum(),((g==u)&~fixed).sum())
            if k: use[rng.choice(np.flatnonzero((g==u)&~fixed),size=k,replace=False)]=True
        equal.append(use)
    # Match exact train counts even when a trajectory dies very early.
    sparse=fixed.copy()
    for u in np.unique(g):
        drop=np.flatnonzero((g==u)&fixed)[((g==u)&equal[0]).sum():]
        sparse[drop]=False
    for mask in equal:
        assert np.array_equal(np.bincount(g[mask],minlength=4*N),np.bincount(g[sparse],minlength=4*N))
    boot=boot_matrix(n)
    rows=[];effects=[];reps=[];clips=[];paired={}
    for tag,sl in [('obs_action',slice(0,207)),('hidden_action',slice(163,335))]:
        X=s['history'][a,b,0,sl]
        schemes={'static':None,'fixed':[sparse],'spread':equal,'dense':[~fixed]}
        estimates={}
        for pattern,masks in schemes.items():
            if masks is None:
                losses=np.square(y.astype('d')).sum(-1)[None]
                nf=0
            else:
                pp=[]
                for mask in masks:
                    p=held_prediction(X,y,mask,clip)
                    pp.append(np.square(p-y).sum(-1))
                losses=np.array(pp)
                nf=masks[0].sum()
            estimates[pattern]=(losses.mean(axis=0),nf)
            for test,ix in [('grid',~fixed),('five',fixed)]:
                for rep,v in enumerate(losses):
                    reps.append(dict(test=test,feature=tag,sampling=pattern,rep=rep,
                                     eligible_train=nf,n=ix.sum(),rmse=np.sqrt(v[ix].mean())))
        for test,ix in [('grid',~fixed),('five',fixed)]:
            ww=w[ix]
            sz=np.bincount(ww,minlength=N)
            denom=boot@sz
            for pattern,(err,nf) in estimates.items():
                es=err[ix]
                total=np.bincount(ww,weights=es,minlength=N)
                low,high=np.sqrt(np.quantile((boot@total)/denom,[.025,.975]))
                head=dict(test=test,feature=tag,sampling=pattern,eligible_train=nf,n=ix.sum())
                rows.append(dict(**head,rmse=np.sqrt(es.mean()),lo=low,hi=high))
                if tag=='obs_action': paired[(test,pattern)]=es.copy()
                else:
                    d=es-paired[(test,pattern)]
                    total=np.bincount(ww,weights=d,minlength=N)
                    low,high=np.quantile((boot@total)/denom,[.025,.975])
                    effects.append(dict(**head,vs='obs_action',delta_mse=d.mean(),lo=low,hi=high))
                for c in CLIPS:
                    ic=ix&(clip==c)
                    if ic.any():
                        clips.append(dict(test=test,feature=tag,sampling=pattern,clip=c,n=ic.sum(),
                           fit=nf if not nf else int((schemes[pattern][0]&(clip!=c)).sum()),
                           rmse=np.sqrt(err[ic].mean())))
                for ref in ('static','fixed','spread'):
                    if ref==pattern:continue
                    d=es-estimates[ref][0][ix]
                    total=np.bincount(ww,weights=d,minlength=N)
                    low,high=np.quantile((boot@total)/denom,[.025,.975])
                    effects.append(dict(**head,vs=ref,delta_mse=d.mean(),lo=low,hi=high))
    for file,z in [('scores',rows),('effects',effects),('draws',reps),('clips',clips)]:
        csv(out/('sampling_'+file+'.csv'),z)
    return pd.DataFrame(rows)

def run(root,out):
    return analysis(load(root,MASS[:4],extra=True),out)
if __name__=='__main__':
    print(run(ROOT,ROOT/'tables'))

