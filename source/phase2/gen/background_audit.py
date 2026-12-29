"""Paired background contrasts and an audit of the realized training-range nuisance variables."""
import numpy as np
import pandas as pd
from collect import csv,npz,read
from stats import IDS,signal_ci,strata,wilson

# Supplementary inference after seeing primary results. All levels retained; no new rollouts.
def reconstruct(df):
    family=20
    rows=[]
    for prefix,seed,levels in [('bg',10131,[35,75,150,225,350]),('torsion',10139,[35,20,75,150,225,350])]:
        sample=df.loc[(df.seed==seed)&(df.arm=='C')].set_index(['job',*IDS]).sort_index()
        for m in levels:
            suffix=str(seed)+'_'+('mass'+str(m) if m!=35 else 'base')
            original='s'+suffix
            change='bg10131_mass'+str(m) if prefix=='bg' else 'torsion'+suffix
            a,b=[sample.loc[key].success.astype(int) for key in (change,original)]
            assert a.index.equals(b.index) and a.index.is_unique and len(a)==640
            gap=a-b
            if m==35:base=gap
            tests=[('background',gap)]
            if m!=35:tests.append(('relative_to_35',gap-base))
            for metric,d in tests:
                assert d.notna().all() and len(d)==640
                lo,hi=signal_ci(d,strata(d.index),reps=50000,quantiles=(.025/family,1-.025/family))
                l,h=wilson(a.sum(),len(a))
                rows.append(dict(profile=prefix,seed=seed,mass=m,modified_job=change,base_job=original,
                    metric=metric,n=len(a),original=b.sum(),modified=a.sum(),modified_lo=l,modified_hi=h,
                    value=d.mean(),family=family,family_lo=lo,family_hi=hi))
    assert len(rows)==family
    return pd.DataFrame(rows)

def per_clip(df,contrasts):
    """Descriptive, post hoc, preserving the row pairing within each of the ten clips."""
    q=df.loc[df.arm.eq('C')].set_index(['job',*IDS]).sort_index()
    rows=[]
    for t in contrasts[contrasts.metric.eq('background')].itertuples():
        a,b=[q.loc[k] for k in (t.modified_job,t.base_job)]
        assert a.index.equals(b.index) and not b.low_torsion.any()
        for c,ad in a.groupby(level='clip'):
            bd=b.loc[ad.index]
            assert len(ad)==64
            low=ad.low_torsion.astype(bool)
            assert not low.any() or t.profile=='torsion'
            rec=dict(profile=t.profile,seed=t.seed,mass=t.mass,clip=c,n=len(ad),
               original=bd.success.sum(),modified=ad.success.sum(),low_n=low.sum(),
               original_low_rows=bd.success[low].sum(),modified_low_rows=ad.success[low].sum(),
               better=(ad.success&~bd.success).sum(),worse=(bd.success&~ad.success).sum())
            for name,vals in [('original',bd),('modified',ad)]:
                for field in ('hold_failure','dropped','pen_pos_limit','pen_tilt_limit'):
                    rec[name+'_'+field]=vals[field].sum()
            rows.append(rec)
    table=pd.DataFrame(rows)
    assert len(table)==110
    assert (table.modified-table.original==table.better-table.worse).all()
    assert (table.groupby(['profile','mass']).low_n.sum().loc['torsion']==608).all()
    return table

def run(root,out,df):
    z=reconstruct(df)
    v=[]
    expected={}
    for t in z[z.metric=='background'].itertuples():
        path=root/'runs'/t.modified_job
        w=npz(path/'worlds.npz')
        std=npz(root/'runs'/t.base_job/'worlds.npz')
        m=read(path/'meta.json')
        silicon=np.asarray(['silicone' in s for s in m['hand_geometry']])
        assert silicon.shape==(44,) and silicon.sum()==21
        assert np.array_equal(np.where(silicon,w['mu'][:,0,None],w['mu'][:,1,None]),w['slide_actual'])
        for j,k in enumerate(['slide_actual','torsion','rolling']):
            assert np.array_equal(w['solver_hand_friction'][:,:,j],w[k])
        keys=['diameter_mm','length_mm','com_mm','mu','torsion','rolling','solver_hand_friction','slide_actual']
        if t.profile=='torsion':keys.append('torsion_low')
        if t.mass==35:expected[t.profile]={k:w[k] for k in keys}
        for k in keys:assert np.array_equal(w[k],expected[t.profile][k]),(t.modified_job,k)
        def measure(field,x,l,h,grid=False):
            assert np.isfinite(x).all() and x.min()>=l-1e-5 and x.max()<=h+1e-5
            if grid:
                coordinate=(x.astype(float)-l)*63/(h-l)
                assert abs(coordinate-np.rint(coordinate)).max()<.0001
            v.append(dict(profile=t.profile,job=t.modified_job,mass=t.mass,field=field,
                  min_allowed=l,max_allowed=h,minimum=x.min(),maximum=x.max(),worlds=len(x),
                  elements=x.size,unique=len(np.unique(x)),grid_64=grid,unchanged_across_mass=True))
        if t.profile=='bg':
            measure('length_mm',w['length_mm'],195,255)
            measure('diameter_mm',w['diameter_mm'],14.5,18.5)
            for j,(label,cut) in enumerate(zip('xyz',[35,.4,.4])):
                measure('com_'+label+'_mm',w['com_mm'][:,j],-cut,cut)
            measure('silicone',w['mu'][:,0],.3,.7,True)
            measure('metal',w['mu'][:,1],.1,.3,True)
            assert np.array_equal(w['torsion'],std['torsion'])
        else:
            low=w['torsion_low'].astype(bool)
            assert len(low)==640 and low.sum()==608
            assert np.array_equal(w['torsion'][~low],std['torsion'][~low])
            measure('low_torsion_m',w['torsion'][low],.0001,.0006)
            measure('standard_torsion_m',w['torsion'][~low],.0025,.01)
    csv(out/'background_domain.csv',v)
    csv(out/'background_family.csv',z)
    csv(out/'background_clips.csv',per_clip(df,z))

