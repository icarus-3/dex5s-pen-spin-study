"""Independent check of the heavy 80% boundary, including repeat variation at fixed mass."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from collect import csv
from stats import IDS,contrast,summarize,wilson

LEVELS=[35,170,175,180,185,190,195,200]
PRIMARY=LEVELS[1:]
CUT=.8
ALPHA=.05/len(LEVELS)

def kl(q,p):
    if p==q:return 0.
    if p<=0 or p>=1:return float("inf")
    if q==0:return -math.log1p(-p)
    if q==1:return -math.log(p)
    return q*math.log(q/p)+(1-q)*math.log((1-q)/(1-p))

def conservative(k,n,alpha=ALPHA):
    """Simultaneous mean interval using a Bernoulli MGF bound for independent, unequal p_i."""
    assert n>0 and 0<=k<=n and 0<alpha<1
    q=k/n
    target=math.log(2/alpha)/n
    def invert(outside):
        if outside==q:return q
        inside=q
        for _ in range(62):
            mid=.5*(outside+inside)
            if kl(q,mid)>target: outside=mid
            else:inside=mid
        return outside
    return invert(0.),invert(1.)

def crossing(z):
    out=[]
    for kind,l,h in [('observed','rate','rate'),('wilson','sim_lo','sim_hi'),('exponential','bound_lo','bound_hi')]:
        prev=None;count=0
        for r in z[z.mass.isin(PRIMARY)].sort_values('mass').to_dict('records'):
            status='at_least' if r[l]>=CUT else 'below' if r[h]<CUT else 'uncertain'
            if status=='uncertain': continue
            if prev is not None and status!=prev[1]:
                count+=1
                out.append(dict(method=kind,index=count,threshold=CUT,lower_mass=prev[0],upper_mass=r['mass'],
                                 first=prev[1],second=status))
            prev=(r['mass'],status)
        if count==0:
            out.append(dict(method=kind,index=0,threshold=CUT,lower_mass=np.nan,upper_mass=np.nan,
                            first=prev[1] if prev else 'uncertain',second='unresolved'))
    return out

def analyze(df,out):
    w=df[df.seed==19621].copy()
    assert w.job.nunique()==9 and set(w.arm)=={'C'} and len(w)==9*2560
    assert (w.n_per_clip==256).all() and set(w.background)=={'nominal'}
    w['mass']=w.dose.where(w.factor!='base',35.).astype(int)
    w['repeat']=w.job.str.startswith('repeat')
    a=w[~w.repeat]
    assert sorted(a.mass.unique().tolist())==LEVELS and set(w[w.repeat].mass)=={185}
    rates=[];by_clip=[]
    for (mass,again),z in w.groupby(['mass','repeat']):
        assert len(z)==2560
        s=summarize(z)
        lo,hi=wilson(s['success'],len(z),alpha=ALPHA)
        l,h=conservative(s['success'],len(z))
        rates.append(dict(mass=mass,repeat=again,**s,sim_lo=lo if not again else np.nan,
                     sim_hi=hi if not again else np.nan,bound_lo=l if not again else np.nan,
                     bound_hi=h if not again else np.nan))
        for c,b in z.groupby('clip'):
            assert len(b)==256
            by_clip.append(dict(mass=mass,repeat=again,clip=c,n=len(b),success=b.success.sum(),
                        rate=b.success.mean(),hold=b.hold_failure.sum(),drop=b.dropped.sum(),
                        position=b.pen_pos_limit.sum(),tilt=b.pen_tilt_limit.sum()))
    z=pd.DataFrame(rates)
    wide=a.pivot(index=IDS,columns='mass',values='success').sort_index().astype(np.int8)
    assert wide.shape==(2560,8) and not wide.isna().any().any()
    other=w[w.repeat].set_index(IDS).sort_index()
    assert wide.index.equals(other.index)
    change=[]
    def add(ls,rs,x,y,kind):
        diff=contrast(x,y)
        change.append(dict(first_mass=rs,second_mass=ls,kind=kind,
                   switched=diff['better']+diff['worse'],
                   switched_rate=(diff['better']+diff['worse'])/len(x),**diff))
    for m,m1 in zip(PRIMARY,PRIMARY[1:]):
        add(m1,m,wide[m1],wide[m],'adjacent')
    add(200,170,wide[200],wide[170],'span')
    add(185,185,other.success.astype(int),wide[185],'identical')
    itself=wide[PRIMARY].to_numpy()
    ds=np.diff(itself,axis=1)
    reverse=(ds>0).sum(axis=1)
    flat=(ds==0).all(axis=1)
    outrow=wide.rename(columns=lambda c:'m'+str(c)).copy()
    outrow['reverse']=reverse
    outrow['changes']=(ds!=0).sum(axis=1)
    outrow['flat']=flat
    outrow['second_185']=other.success.astype(int)
    outrow['repeat_flip']=outrow.m185!=outrow.second_185
    outrow['sequence']=['s'+''.join(map(str,r)) for r in itself]
    totals=[]
    for clip in [0]+sorted(w['clip'].unique().tolist()):
        a=outrow.xs(clip,level='clip') if clip else outrow
        totals.append(dict(clip=clip,n=len(a),an_increase=(a.reverse>0).sum(),changed=(a.changes>0).sum(),
            repeat_flip=a.repeat_flip.sum(),all_pass=(a.flat&(a.m170==1)).sum(),
            all_fail=(a.flat&(a.m170==0)).sum(),lower_at_200=((a.m170==1)&(a.m200==0)).sum(),
            higher_at_200=((a.m170==0)&(a.m200==1)).sum()))
    for name,rows in [('edge_rates',rates),('edge_limits',crossing(z[~z.repeat])),('edge_clips',by_clip),
                      ('edge_pairs',change),('edge_worlds',outrow.reset_index()),('edge_reversals',totals)]:
        csv(out/(name+'.csv'),rows)


def verify_repeat(root,out):
    """Separate repeat-to-repeat changes in simulator state from changes in the first command."""
    from collect import read,npz
    import hashlib
    from design import CLIPS
    orig,again=[root/'runs'/(p+'19621_mass185') for p in ('edge','repeat')]
    assert read(orig/'meta.json')==read(again/'meta.json')
    a,b=[read(path/'C_audit.json') for path in (orig,again)]
    assert a['timing']==b['timing'] and a['audit']==b['audit']
    records=[]
    for file in ('worlds','reference','camera','C_initial'):
        x,y=[npz(p/(file+'.npz')) for p in (orig,again)]
        assert set(x)==set(y)
        for k in sorted(x):
            assert x[k].dtype==y[k].dtype and x[k].shape==y[k].shape
            left,right=[hashlib.sha256(z[k].tobytes(order='C')).hexdigest() for z in (x,y)]
            assert left==right
            records.append(dict(file=file+'.npz',field=k,dtype=x[k].dtype.str,
                    shape='x'.join(str(v) for v in x[k].shape),sha256=left,repeat_sha256=right))
    csv(out/'edge_repeat_inputs.csv',records)
    a,b=[npz(p/'C_trace.npz') for p in (orig,again)]
    assert np.array_equal(a['world'],b['world']) and np.array_equal(a['world'],np.arange(10)*256)
    for field in ['before','obs','action','eff','target','h3']:
        assert np.array_equal(a[field][0],b[field][0])
    last=np.minimum(a['last'],b['last'])
    rows=[]
    for j,c in enumerate(CLIPS):
        def err(field):
            return np.abs(a[field][:last[j]+1,j].astype(float)-b[field][:last[j]+1,j])
        def first(field,cut=0.):
            ix=np.flatnonzero((err(field)>cut).any(axis=-1))
            return ix[0] if len(ix) else -1
        hand=err('after')[0]
        rows.append(dict(clip=c,row=0,common_steps=last[j]+1,world=a['world'][j],
            first_before=first('before'),first_after=first('after'),first_obs=first('obs'),
            first_raw=first('action'),first_target=first('target'),first_contact=first('contact'),
            raw_over_01=first('action',.01),target_over_01rad=first('target',.01),
            step0_joint_angle_max_rad=hand[:22].max(),step0_joint_speed_max_rad_s=hand[22:44].max(),
            step0_raw_delta=err('action')[0].max(),step0_target_delta=err('target')[0].max()))
    csv(out/'edge_repeat_trace.csv',rows)

