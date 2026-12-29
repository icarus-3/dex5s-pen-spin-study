"""Independent mass confirmations, mechanism, diagnostic and sensitivity summaries."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from stats import (CLIPS,IDS,FACTOR_ORDER,NOMINAL,wilson,strata,contrast,get_xy,signal_ci,
                   main_curves,summarize)
from collect import csv,npz,read
from followup import MASSES,CONFIRM
from readout import key


def endpoint(df,k,level):
    if level==NOMINAL.get(k,0): return df.loc[df.factor=='base']
    return df.loc[(df.factor==k)&(df.dose==level)]


def formal(confirm,out):
    t=confirm.copy()
    t['g']=t.dose.where(t.factor!='base',35)
    y=t.pivot(index=IDS,columns=['g','arm'],values='success').sort_index().astype(int)
    assert not y.isna().any().any()
    checks=[]
    for m,bound,way in ((150,.8,1),(350,.5,-1)):
        x=y[m,'C']
        low,high=wilson(x.sum(),len(x),.05/4)
        checks.append(dict(test=f'C_{m}g',estimate=x.mean(),lo=low,hi=high,level=.9875,
            method='Wilson',threshold=bound,passes=(low>bound if way==1 else high<bound),n=len(y)))
    d=(y[150,'C']-y[150,'B'])-(y[35,'C']-y[35,'B'])
    v=t[t.arm=='C'].pivot(index=IDS,columns='g',values='dropped').sort_index().astype(int)
    for name,dx in [('gap150_gap35',d),('drop5_drop150',v[5]-v[150])]:
        lo,hi=signal_ci(dx,strata(dx.index),reps=50000,quantiles=(.00625,.99375))
        checks.append(dict(test=name,estimate=dx.mean(),lo=lo,hi=hi,level=.9875,
            method='paired bootstrap',threshold=0,passes=lo>0,n=len(dx)))
    csv(out/'mass_family.csv',checks)
    direct=[]
    for l,r in [(20,35),(5,150),(75,150),(150,225),(225,350),(35,150),(35,350)]:
        for a in 'CB':
            direct.append(dict(left_g=l,right_g=r,arm=a,**contrast(y[l,a],y[r,a])))
    csv(out/'mass_secondary.csv',direct)
    return checks


def boundaries(curves,out):
    """Pointwise crossings, reported on observed doses only. Detect all nonmonotonic passages."""
    summary=[]
    for (study,k,arm),z in curves.groupby(['study','factor','arm']):
        for side,sign in [('low',-1),('high',1)]:
            p=NOMINAL.get(k,0.)
            loc=z[(z.x-p)*sign>=-1e-8].sort_values('x',ascending=sign==1)
            if len(loc)<2: continue
            for target in (.8,.5):
                rows=list(loc.itertuples(index=False))
                cuts=[]
                for i,(x0,x1) in enumerate(zip(rows,rows[1:])):
                    if (x0.rate>=target)!=(x1.rate>=target):
                        cuts.append(dict(order=i,from_value=x0.x,to_value=x1.x,from_rate=x0.rate,
                            to_rate=x1.rate,direction='down' if x1.rate<target else 'up',
                            separated=(x0.wilson_lo>target and x1.wilson_hi<target) or
                                      (x1.wilson_lo>target and x0.wilson_hi<target)))
                header=dict(study=study,factor=k,arm=arm,side=side,threshold=target,furthest=rows[-1].x,
                            far_rate=rows[-1].rate,crossings=len(cuts))
                if cuts:
                    for cut in cuts: summary.append(dict(**header,**cut))
                else:
                    summary.append(dict(**header,direction='all_above' if rows[-1].rate>=target else 'all_below'))
    csv(out/'thresholds.csv',summary)
    return pd.DataFrame(summary)


def mechanism(df,out):
    """Yoked same-world trial with the correct counterfactual unperturbed baseline."""
    sub=df[df.job.str.startswith(('s10131_','y10131_','z10131_'))&(df.background=='nominal')&df.arm.isin(['A','B','C','S','X','Y','Z'])]
    labels=['B','C','S','X','Y','Z']
    x0=get_xy(endpoint(sub,'mass',35),labels)
    assert set(x0.columns)==set(labels)
    records=[]; effects=[]; byclip=[]
    for x in (35,150,225,75,5):
        u=get_xy(endpoint(sub,'mass',x),labels)
        assert u.index.equals(x0.index) and set(u.columns)==set(labels)
        for group,valid in [('all',np.ones(len(x0),dtype=bool)),('clean_success',x0.C==1)]:
            y=u.loc[valid]; c=x0.loc[valid]
            for g in labels:
                records.append(dict(mass=x,population=group,arm=g,success=int(y[g].sum()),n=len(y),rate=y[g].mean()))
                for clip,z in y[g].groupby(level='clip'):
                    byclip.append(dict(mass=x,population=group,arm=g,clip=clip,n=len(z),rate=z.mean()))
            for g in ('S','X','Y','Z','B'):
                change=(y.C-y[g])-(c.C-c[g])
                # Successful sources can have unequal counts. Preserve each stratum size.
                lo,hi=signal_ci(change,strata(change.index))
                effects.append(dict(mass=x,population=group,contrast='C-'+g,
                    **contrast(y.C,y[g]),net=change.mean(),net_lo=lo,net_hi=hi))
    for k,rows in [('yoked_rates',records),('yoked_effects',effects),('yoked_clips',byclip)]:
        csv(out/(k+'.csv'),rows)


def reference(df,out):
    pick=df[df.job.isin(('s10021_base','F10021_base','D10021_base'))].copy()
    eligible=pick[pick.arm.str.startswith(('D','F'))]
    names=['C',*eligible.arm.unique()]
    matrix=get_xy(pick,names)
    rows=[];clips=[]
    for name,z in pick[pick.arm.isin(names)].groupby('arm'):
        shift=name[1:]
        shift_ms=np.nan if shift=='hold' else int(shift or 0)*20
        hdr=dict(arm=name,path=name[0],ms=shift_ms,hold=(shift=='hold'))
        rows.append(dict(**hdr,**summarize(z),**{'vs_C_'+k:v for k,v in contrast(matrix[name],matrix.C).items()}))
        for c,r in z.groupby('clip'):
            clips.append(dict(**hdr,clip=c,n=len(r),rate=r.success.mean(),survival=r.survival.mean()))
    csv(out/'reference.csv',rows)
    csv(out/'reference_clips.csv',clips)


def pulse(df,out,prefix='pilot'):
    x=df[(df.factor=='pulse')|(df.factor=='base')]
    probe=x[x.factor=='pulse']
    if not len(probe): return
    ids=['seed','clip','row','arm']
    times=probe.groupby(ids).onset.first()
    assert (probe.groupby(ids).onset.nunique()==1).all()
    ends=x.pivot(index=ids,columns='dose',values='end_frame').sort_index()
    starts=times.reindex(ends.index)
    yes=(ends.min(axis=1)>=starts)
    ab=15
    # B/A often end before onset. Define each controller's risk set separately.
    # Also use the intersection of B and C risk sets for an interpretable paired comparison.
    ok=yes.unstack('arm')
    overlap=ok.B&ok.C
    results=[];contrasts=[];timings=[]
    for level,z in x.groupby('dose'):
        for name in ('C','B','A'):
            u=z[z.arm==name].set_index(IDS).sort_index()
            at=starts.xs(name,level='arm').reindex(u.index)
            for cohort,mask in [('all',pd.Series(True,index=u.index)),('before',ok[name]),('BC',overlap)]:
                if cohort=='BC' and name=='A': continue
                target=u.loc[mask]
                if not len(target): continue
                delta=target.end_frame-at.reindex(target.index)
                results.append(dict(arm=name,level=level,cohort=cohort,n=len(target),
                    n_success=int(target.success.sum()),rate=target.success.mean(),
                    prior_failed=int((delta<0).sum()),
                    failure_first300ms=((delta>=0)&(delta<ab)&(~target.success)).mean(),
                    failure_first1s=((delta>=0)&(delta<50)&(~target.success)).mean()))
        y=get_xy(z,('B','C'))
        clean=get_xy(x[x.dose==0],('B','C'))
        for k,m in [('all',np.ones(len(y),bool)),('BC',overlap)]:
            r=y.loc[m]; b=clean.loc[m]
            if not len(r): continue
            adj=(r.C-r.B)-(b.C-b.B)
            ll,hh=signal_ci(adj,strata(adj.index))
            contrasts.append(dict(level=level,cohort=k,**contrast(r.C,r.B),net=adj.mean(),net_lo=ll,net_hi=hh))
        if level:
            for (quarter,arm),sub in z.groupby(['quarter','arm']):
                timings.append(dict(level=level,arm=arm,quarter=int(quarter),n=len(sub),
                                    rate=sub.success.mean(),at_risk=(sub.end_frame>=sub.onset).mean()))
    for k,r in [('pulse',results),('pulse_contrasts',contrasts),('pulse_phase',timings)]:
        csv(out/(prefix+'_'+k+'.csv'),r)

def refined(df,out):
    q=df[df.job.str.startswith('fine16281')].copy()
    q['mass']=q.dose.where(q.factor!='base',35.)
    rows=[];clips=[];summary=[]
    alpha=.05/q.mass.nunique()
    for x,z in q.groupby('mass'):
        assert len(z)==1600 and set(z.arm)=={'C'}
        r=summarize(z);l,h=wilson(r['success'],r['n'],alpha)
        rows.append(dict(mass=x,**r,family_lo=l,family_hi=h,alpha=alpha))
        for c,s in z.groupby('clip'):
            clips.append(dict(mass=x,clip=c,n=len(s),success=s.success.sum(),rate=s.success.mean()))
    t=pd.DataFrame(rows)
    for side,g in [('high',t[t.mass>=35].sort_values('mass')),
                   ('low',t[t.mass<=35].sort_values('mass',ascending=False))]:
        if len(g)<2:continue
        for cut in (.8,.5):
            for name,lo,hi in [('point','rate','rate'),('pointwise95','wilson_lo','wilson_hi'),
                               ('simultaneous95','family_lo','family_hi')]:
                i=g[g[lo]>=cut]
                j=g[g[hi]<cut]
                summary.append(dict(side=side,threshold=cut,method=name,
                      last_above=i.mass.iloc[-1] if len(i) else np.nan,
                      first_below=j.mass.iloc[0] if len(j) else np.nan))
    for k,v in [('fine',rows),('fine_clips',clips),('fine_limits',summary)]:
        csv(out/(k+'.csv'),v)

