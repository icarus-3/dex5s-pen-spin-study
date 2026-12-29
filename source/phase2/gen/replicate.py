"""Seven counterfactual checks in the independent 10139 block. See independent.md."""
import numpy as np
import pandas as pd
from splits import code
from collect import csv
from stats import signal_ci,IDS,strata
from design import CLIPS

def run(df,out):
    part=df[(df.seed==10139)&(df.arm=='C')]
    def group(label):
        x=part[part.job==label].sort_values(IDS).set_index(IDS)
        assert len(x)==640 and np.array_equal(x.index.get_level_values('clip'),np.repeat(CLIPS,64))
        return x
    def mass(m):return group('s10139_'+('base' if m==35 else 'mass'+str(m)))
    def mod(m,w,i):return group(code(m,w,i,230)+'10139_'+('base' if m==35 else 'mass'+str(m)))
    def rate(x):return x.success.astype(int)
    settings=[];checks=[];clipchecks=[]
    def compare(label,v,hurdle=0):
        assert np.isfinite(v).all()
        low,high=signal_ci(v,strata(v.index),reps=50000,quantiles=(.025/7,1-.025/7))
        checks.append(dict(test=label,n=len(v),delta=v.mean(),criterion=hurdle,
                           family_lo=low,family_hi=high,pass_check=low>hurdle))
        for c,u in v.groupby(level='clip'):
            clipchecks.append(dict(test=label,clip=c,n=len(u),delta=u.mean()))
    def add(key,z):
        settings.append(dict(cell=key,job=z.job.iloc[0],n=len(z),success=z.success.sum(),rate=z.success.mean(),
                     first=(z.last_tick==0).sum(),first100=(z.last_tick<5).sum(),hold=z.hold_failure.sum(),
                     position=z.pen_pos_limit.sum(),angle=z.pen_tilt_limit.sum(),dropped=z.dropped.sum()))
    for m in (225,350):
        k=mass(m);low=mod(m,35,m);inertia=mod(m,m,35)
        for g,v in [('uniform',k),('load',low),('inertia',inertia)]:add(g+str(m),v)
        compare('load_vs_original_'+str(m),rate(low)-rate(k),.2)
        compare('load_vs_inertia_'+str(m),rate(low)-rate(inertia))
    add('both350',mod(350,35,35));add('weight350',mod(35,350,35));add('uniform35',mass(35))
    for q in (45,52):
        k=group('ind10139_slidem'+str(q));y=group('ind10139_slide'+str(q))
        for a,b in [('-',k),('+',y)]:add('slide'+a+str(q),b)
        compare('minus_vs_plus_'+str(q),rate(k)-rate(y),.1)
    low,high=group('ind10139_mu0p05'),group('ind10139_mu2')
    add('mu_low',low);add('mu_high',high)
    outcome=lambda x:x.pen_pos_limit.astype(int)-x.pen_tilt_limit.astype(int)
    compare('mu_low_high_pos_minus_angle',outcome(low)-outcome(high))
    assert len(checks)==7 and len(settings)==15
    for name,rows in [('tests',checks),('curves',settings),('clips',clipchecks)]:
        csv(out/('independent_'+name+'.csv'),rows)
    for k,z in factorial(df).items():csv(out/(k+'.csv'),z)


def factorial(df):
    """Two-by-two C experiment at fixed 350 g total mass. Keep descriptive pooling separate."""
    a=df[(df.arm=='C')&df.seed.isin([10131,10139])]
    parts=[]
    for seed in (10131,10139):
        component={}
        for w,i in [(350,350),(35,350),(350,35),(35,35)]:
            j=('s' if w==i==350 else code(350,w,i,230))+str(seed)+'_mass350'
            b=a[a.job==j].set_index(IDS).sort_index()
            assert len(b)==640 and b.index.is_unique and b.success.notna().all()
            component[f'load{w}_inertia{i}']=b.success.astype(int)
        parts.append(pd.DataFrame(component))
    z=pd.concat(parts,axis=0).sort_index()
    assert z.index.is_unique and not z.isna().any().any()
    summary=[]; effects=[]
    for name,r in [('10131',parts[0]),('10139',parts[1]),('pooled',z)]:
        for col in z:
            summary.append(dict(batch=name,cell=col,n=len(r),success=r[col].sum(),rate=r[col].mean()))
        base=r.load350_inertia350;load=r.load35_inertia350
        inertia=r.load350_inertia35;both=r.load35_inertia35
        for k,v in [('reduce_I_at_load350',inertia-base),('reduce_I_at_load35',both-load),
                   ('reduce_load_at_I350',load-base),('reduce_load_at_I35',both-inertia),
                   ('interaction',both-load-inertia+base)]:
            low,high=signal_ci(v.to_numpy(),strata(v.index))
            effects.append(dict(batch=name,contrast=k,n=len(r),estimate=v.mean(),lo=low,hi=high))
    return {'factorial_rates':pd.DataFrame(summary),'factorial_effects':pd.DataFrame(effects),
            'factorial_worlds':z.reset_index()}

