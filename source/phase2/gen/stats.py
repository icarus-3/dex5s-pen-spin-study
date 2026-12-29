"""Stratified estimands on fixed training clips. Inference units are complete paired worlds."""
from pathlib import Path
import math,hashlib
from statistics import NormalDist
import numpy as np
import pandas as pd
from design import CLIPS,NOMINAL,LIMITS
from collect import csv
SPEC_SEED=20261229
REPS=10000
IDS=['seed','clip','row']
FACTOR_ORDER=['mass','diameter','length','com','mu','slide','delay','pulse']


def wilson(x,n,alpha=.05):
    p=x/n
    z=NormalDist().inv_cdf(1-alpha/2)
    v=1+z*z/n
    m=(p+z*z/(2*n))/v
    d=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/v
    return max(0.,m-d),min(1.,m+d)


def signal_ci(values,strata,reps=REPS,seed=SPEC_SEED,quantiles=(.025,.975)):
    """Bootstrap paired differences of binary results, or small integer interactions.

    Multinomial cell resampling is distributionally identical to resampling the
    individual rows for the mean of a discrete outcome. Never treat frames as trials.
    """
    values=np.asarray(values).astype(float)
    assert np.all(np.isfinite(values)) and len(values)==len(strata)
    key=pd.factorize(np.asarray(strata),sort=True)[0]
    rng=np.random.default_rng(seed)
    sim=np.zeros(reps)
    for k in np.unique(key):
        x=values[key==k]
        z,count=np.unique(x,return_counts=True)
        if len(z)==1:
            sim+=z[0]*len(x)
        elif len(z)<12:
            sim+=rng.multinomial(len(x),count/len(x),size=reps)@z
        else:
            for j in range(0,reps,256):
                sim[j:j+256]+=x[rng.integers(len(x),size=(min(256,reps-j),len(x)))].sum(axis=1)
    return np.quantile(sim/len(values),quantiles)


def discordant_evidence(win,lose):
    """Two-sided conditional binomial test. Keep p < 1e-323 readable in every CSV."""
    from decimal import Decimal, localcontext
    n=int(win+lose)
    if n==0 or win==lose:return '1',0.
    t=int(min(win,lose))
    c=math.comb(n,t)
    total=c
    for i in range(t,0,-1):
        c=c*i//(n-i+1)
        total+=c
    den=1 << n
    num=min(2*total,den)
    with localcontext() as ctx:
        ctx.prec=20
        p=Decimal(num)/Decimal(den)
        return format(p,'.14g'),float(-p.log10()) if num<den else 0.


def p_discordant(win,lose):
    return float(discordant_evidence(win,lose)[0])


def strata(index):
    return np.asarray(index.get_level_values('seed'))*100+np.asarray(index.get_level_values('clip'))


def contrast(a,b,reps=REPS):
    assert a.index.is_unique and b.index.is_unique and a.index.equals(b.index)
    assert not a.isna().any() and not b.isna().any()
    dx=a.astype(float)-b.astype(float)
    n=len(dx)
    win=int((dx>0).sum()); lose=int((dx<0).sum())
    ci=signal_ci(dx.to_numpy(),strata(dx.index),reps=reps)
    p,neglog=discordant_evidence(win,lose)
    return dict(n=n,left_rate=float(a.mean()),right_rate=float(b.mean()),diff=float(dx.mean()),
                lo=float(ci[0]),hi=float(ci[1]),better=win,worse=lose,equal=n-win-lose,
                exact_p=p,neg_log10_p=neglog,degenerate=bool(ci[0]==ci[1]))


def label(k,x):
    if k=='thumb':
        return 'inside_measured_span' if -11.72<=x<=4.59 else 'beyond_measured_span'
    a,b=LIMITS[k]
    if k=='pulse' and x==0: return 'sham'
    if k=='delay' and x!=1: return 'fixed_delay_shift'
    if k=='slide' and 20<abs(x)<=35: return 'extended_start'
    if not a<=x<=b: return 'OOD_low' if x<a else 'OOD_high'
    if k in ('mu','metal') and abs((x-a)*63/(b-a)-round((x-a)*63/(b-a)))>1e-6:
        return 'inside_bounds'
    return 'ID'


def summarize(z):
    n=len(z)
    count=int(z.success.sum())
    lower,upper=wilson(count,n)
    bad=z.loc[~z.success]
    names=['pen_pos_limit','pen_tilt_limit','dropped','unstable']
    overlaps=bad[names].sum(axis=1)>1
    isolated=[int((bad[k]&~overlaps).sum()) for k in names]
    assert count+sum(isolated)+overlaps.sum()+int((bad[names].sum(axis=1)==0).sum())==n
    denominator=len(bad)
    return dict(n=n,success=count,rate=count/n,wilson_lo=lower,wilson_hi=upper,
        survival=z.survival.mean(),hold_fail=int(z.hold_failure.sum()),failed=denominator,
        motion_fail=int((~bad.hold_failure).sum()),half_reached=int((z.survival>=.5).sum()),
        position=int(z.pen_pos_limit.sum()),tilt=int(z.pen_tilt_limit.sum()),
        drop=int(z.dropped.sum()),unstable=int(z.unstable.sum()),overflow=int(z.overflow.sum()),
        pos_only=isolated[0],tilt_only=isolated[1],drop_only=isolated[2],unstable_only=isolated[3],
        ground_certified=int(z.ground_certified.sum()),drop_with_gap=int((z.dropped&(z.flying_pre>0)).sum()),
        simultaneous=int(overlaps.sum()),timeout_only=int((bad[names].sum(axis=1)==0).sum()),
        pos_cm=z.avg_pos_cm.mean(),tilt_deg=z.avg_tilt_deg.mean(),
        residual_rms_deg=np.rad2deg(z.rms_resid_rad.mean()),
        deviation_deg=np.rad2deg(z.overall_deviation.mean()),
        contact_links=z.overall_contacts.mean(),saturation=z.overall_sat.mean(),
        error_obs_mm=z.overall_lag.mean(),raw_bound=z.overall_raw_bound.mean(),
        pre_fail_sat=bad.pre_sat.mean(),pre_fail_speed=bad.pre_v.mean(),
        pre_fail_links=bad.pre_contacts.mean(),
        fail_never_air=int((bad.flying_pre==0).sum()),
        fail_any_air=int((bad.flying_pre>0).sum()),
        fail_all_air=int((bad.flying_pre>=10).sum()),
        median_fail_phase=bad.survival.median() if denominator else np.nan)


def get_xy(z,arms=None):
    u=z if arms is None else z[z.arm.isin(arms)]
    tmp=u.pivot(index=IDS,columns='arm',values='success').sort_index()
    assert not tmp.isna().any().any()
    assert tmp.groupby(level=['seed','clip']).size().nunique()==1
    return tmp.astype(int)


def main_curves(df,out,study='pilot',factors=FACTOR_ORDER,reps=REPS):
    """One copy of the base per graph, never repeated in the denominators."""
    summary=[]; contrasts=[]; byclip=[]; byseed=[]; differences=[]; failure_time=[]; matched=[]
    base=df[df.factor=='base']
    assert set(base.arm)>={'A','B','C'}
    zero=get_xy(base,('A','B','C'))
    for k in factors:
        q=df[df.factor==k]
        if not len(q): continue
        for value in sorted(set(q.dose)|{NOMINAL.get(k,0.)}):
            z=base if value==NOMINAL.get(k,0.) else q[q.dose==value]
            header=dict(study=study,factor=k,x=value,domain=label(k,value),baseline=value==NOMINAL.get(k,0.))
            tmp=get_xy(z,('A','B','C'))
            assert tmp.index.equals(zero.index)
            for arm,s in z.groupby('arm'):
                rec=summarize(s)
                if arm in ('A','B','C'):
                    lo,hi=signal_ci(tmp[arm],strata(tmp.index),reps)
                    rec.update(boot_lo=lo,boot_hi=hi)
                key=dict(**header,arm=arm)
                summary.append(dict(**key,**rec))
                for clip,cc in s.groupby('clip'):
                    byclip.append(dict(**key,clip=clip,**summarize(cc)))
                for seed,ss in s.groupby('seed'):
                    byseed.append(dict(**key,seed=seed,n=len(ss),success=int(ss.success.sum()),
                                       rate=ss.success.mean(),survival=ss.survival.mean()))
                if arm in ('A','B','C'):
                    for cut in [0,.1,.25,.5,.75,.9,1.]:
                        keep=~s.hold_failure if cut==0 else s.survival>=cut
                        failure_time.append(dict(**key,cut=cut,n=len(s),reach=int(keep.sum()),p=keep.mean()))
            for a,b in (('C','B'),('B','A'),('C','A')):
                contrasts.append(dict(**header,contrast=a+'-'+b,**contrast(tmp[a],tmp[b],reps)))
            for c,sub in tmp.groupby(level='clip'):
                for a,b in [('C','B'),('B','A')]:
                    matched.append(dict(**header,clip=c,contrast=a+'-'+b,**contrast(sub[a],sub[b],reps)))
            if value!=NOMINAL.get(k,0.):
                for g in ('A','B','C'):
                    differences.append(dict(**header,contrast=g+'(x)-'+g+'(base)',
                                         **contrast(tmp[g],zero[g],reps)))
                d=((tmp.C-tmp.B)-(zero.C-zero.B))
                lo,hi=signal_ci(d,strata(d.index),reps)
                differences.append(dict(**header,contrast='delta(C-B)',n=len(d),diff=d.mean(),lo=lo,hi=hi))
    for f,z in [('curves',summary),('pairs',contrasts),('clips',byclip),('seeds',byseed),
                ('vs_base',differences),('reach',failure_time),('clip_pairs',matched)]:
        csv(out/(study+'_'+f+'.csv'),z)
    return pd.DataFrame(summary),pd.DataFrame(contrasts)

