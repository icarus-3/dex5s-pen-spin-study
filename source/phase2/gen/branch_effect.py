"""Estimate response to a random pulse after exactly replayed common commands."""
import numpy as np
import pandas as pd
from collect import csv,sha,read,npz
from design import ROOT,CLIPS
from stats import contrast,signal_ci,strata,IDS

def conditioned(root,out,df):
    rows=[];effects=[];checks=[];byclip=[]
    paths=['echo18541_base','branch18541_base','branch18541_pulse12']
    base,sham,force=paths
    sched=npz(root/'runs'/force/'pulse.npz')
    event=sched['onset_tick']
    for k,v in npz(root/'runs/echo18541_pulse12/pulse.npz').items():
        assert np.array_equal(v,sched[k])
    for j in paths[1:]:
        prefix=read(root/'runs'/j/'prefix.json')
        assert prefix['code']==sha(ROOT/'gen/prefix.py') and prefix['gate']=='i > onset'
        assert prefix['source']==base and prefix['seed']==18541
        for g in 'SLYX':
            z=npz(root/'runs'/j/(g+'_deviation.npz'))
            assert np.array_equal(z['onset'],event)
            pre=np.arange(len(z['raw']))[:,None]<=event
            assert np.all(z['override'][~pre]==0) and np.all(z['raw'][pre]==0) and np.all(z['filtered'][pre]==0)
            if g=='S':assert np.all(z['raw']==0) and np.all(z['filtered']==0)
            checks.append(dict(job=j,arm=g,raw_prefix_max=z['raw'][pre].max(),filtered_prefix_max=z['filtered'][pre].max(),
                post_override_max=z['override'][~pre].max(),post_max=z['filtered'][~pre].max()))
    x=df[df.job.isin(paths)]
    ok=x.pivot(index=IDS,columns=['job','arm'],values='success').astype(int).sort_index()
    before=x.pivot(index=IDS,columns=['job','arm'],values='last_tick').loc[ok.index]
    assert len(ok)==640 and np.array_equal(ok.index.get_level_values('clip'),np.repeat(CLIPS,64))
    eligible=(ok[base,'C']==1)&(before.values>=event[:,None]).all(1)
    raw=pd.DataFrame(dict(onset=event,source=ok[base,'C'],eligible=eligible),index=ok.index)
    for j,name in [(sham,'zero'),(force,'pulse')]:
        for g in 'LYXS':raw[name+'_'+g]=ok[j,g]
    csv(out/'prefix_outcomes.csv',raw.reset_index())
    for kind,keep in [('risk',eligible),('all',np.ones(len(ok),bool))]:
        u=ok[force].loc[keep]
        v=ok[sham].loc[keep]
        for g in 'LSXY':
            for level,h in [(12,u),(0,v)]:
                rows.append(dict(population=kind,level=level,arm=g,n=len(h),count=int(h[g].sum()),rate=h[g].mean()))
            if g=='L': continue
            delta=(u.L-u[g])-(v.L-v[g])
            l,r=signal_ci(delta,strata(delta.index),reps=50000,quantiles=(.025/3,1-.025/3))
            effects.append(dict(population=kind,contrast='L-'+g,**contrast(u.L,u[g]),
                sham=(v.L-v[g]).mean(),net=delta.mean(),family_lo=l,family_hi=r))
            for c,y in delta.groupby(level='clip'):
                byclip.append(dict(population=kind,contrast='L-'+g,clip=c,n=len(y),net=y.mean()))
    for name,z in [('rates',rows),('effects',effects),('audit',checks),('clips',byclip)]:
        csv(out/('prefix_'+name+'.csv'),z)

