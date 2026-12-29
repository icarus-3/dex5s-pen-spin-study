"""How much does an average or a mechanism summary depend on any single clip?"""
import numpy as np
import pandas as pd
from collect import csv
from stats import IDS,CLIPS,signal_ci,strata,contrast
def by_clip(x,label,rows):
    for c in [0,*CLIPS]:
        xx=x if c==0 else x[x.index.get_level_values('clip')!=c]
        rows.append(dict(contrast=label,excluded=int(c),n=len(xx),mean=xx.mean()))
def mass(df,out):
    z=df[df.job.str.startswith(('s10131_','s10139_'))].copy()
    z['mass']=z.dose.where(z.factor!='base',35)
    v=z.pivot(index=IDS,columns=['mass','arm'],values='success').sort_index().astype(int)
    d=z.pivot(index=IDS,columns=['mass','arm'],values='dropped').sort_index().astype(int)
    assert len(v)==1280
    rows=[];est=[];raw=[]
    for x in sorted(z.mass.unique()):
        c,b=v[x,'C'],v[x,'B']
        for g,u in [('C',c),('B',b),('C-B',c-b),('dropped_C',d[x,'C'])]:
            by_clip(u,f'{x:g}g_{g}',rows)
            distribution=u.groupby(level='clip').mean()
            lo=(u.sum()-u.groupby(level='clip').sum())/(len(u)-128)
            raw.append(dict(mass=x,metric=g,n=len(u),estimate=u.mean(),clip_min=distribution.min(),
                  clip_max=distribution.max(),low_clip=distribution.idxmin(),high_clip=distribution.idxmax(),
                  leave_one_min=lo.min(),leave_one_max=lo.max(),minimum_without=lo.idxmin(),
                  maximum_without=lo.idxmax(),clip_positive=(distribution>0).sum(),
                  clip_negative=(distribution<0).sum(),clip_zero=(distribution==0).sum()))
    for key,x in [('B20-B35',v[20,'B']-v[35,'B']),('C5-C150',v[5,'C']-v[150,'C']),
                  ('drop5-drop150',d[5,'C']-d[150,'C']),
                  ('gap150-gap35',(v[150,'C']-v[150,'B'])-(v[35,'C']-v[35,'B']))]:
        by_clip(x,key,rows)
        for c in [0,*CLIPS]:
            sub=x if c==0 else x[x.index.get_level_values('clip')==c]
            lo,hi=signal_ci(sub,strata(sub.index))
            est.append(dict(contrast=key,clip=c,n=len(sub),estimate=sub.mean(),lo=lo,hi=hi))
    csv(out/'mass_by_omission.csv',rows)
    csv(out/'mass_robust.csv',raw)
    csv(out/'mass_deltas_by_clip.csv',est)
    subset=pd.read_csv(out/'failure_paired.csv')
    gaps=[]
    for x,t in subset.groupby('mass'):
        for c in [0,*CLIPS]:
            u=t[t['clip']!=c]
            gaps.append(dict(mass=x,excluded=c,n=len(u),gap=u.gap.mean(),gap_35=u.gap_35.mean(),
              mean_contacts=u.contacts.mean(),omega=u.omega.mean(),ever_sat=u.ever_sat.mean()))
    csv(out/'failure_by_omission.csv',gaps)

