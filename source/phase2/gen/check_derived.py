"""Independent checks from portable event rows. No trained detector or simulator is needed."""
import numpy as np
import pandas as pd
from pathlib import Path
import json
from stats import signal_ci,strata,IDS,wilson
from design import CLIPS

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9,equal_nan=True)

def get(frame,**kwargs):
    q=frame
    for k,v in kwargs.items():
        q=q[q[k]==v]
    assert len(q)==1,(kwargs,len(q))
    return q.iloc[0]

def validate_outcomes(q):
    failure=q[['pen_pos_limit','pen_tilt_limit','dropped','unstable']].any(axis=1)
    assert np.array_equal(q.success,q.clip_completed&~failure)
    assert np.array_equal(q.hold_failure,q.end_frame<0)
    assert np.array_equal(q.last_tick-49,q.end_frame)
    assert np.array_equal(q.n_live,q.last_tick+1)
    assert np.array_equal(q.clip_completed,q.end_frame==q.length_frames-1)
    assert (q.n_live>0).all() and not (q.overflow|q.unstable).any()
    assert q.row.between(0,q.n_per_clip-1).all()
    assert np.array_equal(q['clip'].map({c:i for i,c in enumerate(CLIPS)})*q.n_per_clip+q.row,q.world)
    assert not q.duplicated(['job','arm','world']).any()

def check_precision(q,read):
    p=read('precision_worlds')
    idx=['job','arm','seed','clip','row']
    events=q[q.job.isin(p.job.unique())].sort_values(idx)
    p=p.sort_values(idx)
    assert len(p)==19200
    pd.testing.assert_frame_equal(p[idx+['success']].reset_index(drop=True),events[idx+['success']].reset_index(drop=True),check_dtype=False)
    grid=read('precision_grid')
    dur=read('precision_duration')
    r=read('precision_duration_worlds')
    assert not r.duplicated(idx).any()
    pd.testing.assert_frame_equal(r[idx+['success']].sort_values(idx).reset_index(drop=True),
           events[events.arm!='A'][idx+['success']].reset_index(drop=True),check_dtype=False)
    assert (r.peak_run_lower<=r.peak_run_upper).all()
    for (m,g),z in p.groupby(['mass','arm']):
        assert len(z)==1280
        u=grid[(grid.mass==m)&(grid.arm==g)]
        assert len(u)==100
        for x in u.itertuples():
            good=z.success
            certain=good&((x.pos_mm==55)|(10*z.max_cm<x.pos_mm))&((x.tilt_deg==65)|(z.max_deg<x.tilt_deg))
            maybe=good&((x.pos_mm==55)|(10*z.max_cm<=x.pos_mm))&((x.tilt_deg==65)|(z.max_deg<=x.tilt_deg))
            assert (int(certain.sum()),int(maybe.sum()),int(good.sum()))==(x.minimum,x.maximum,x.official)
        if g=='A':continue
        z1=r[(r.mass==m)&(r.arm==g)]
        for d in dur[(dur.mass==m)&(dur.arm==g)].itertuples():
            a=(z1.success&(z1.peak_run_upper<d.steps)).sum()
            b=(z1.success&(z1.peak_run_lower<d.steps)).sum()
            assert d.lower==a and d.upper==b
            if d.steps==1:
                y=get(u,pos_mm=25,tilt_deg=30)
                assert (y.minimum,y.maximum)==(a,b)
    print('Geometric sensitivity verified:',len(grid),'cells,',len(dur),'persistence checks.')

def check_mass(q,read):
    a=q[q.stage.isin(['confirm','replication'])].copy()
    a['mass']=a.dose.where(a.factor=='mass',35)
    y=a.pivot(index=IDS,columns=['arm','mass'],values='success').astype(int).sort_index()
    v=a[a.arm=='C'].pivot(index=IDS,columns='mass',values='dropped').astype(int).sort_index()
    assert y.shape==(1280,54) and y.index.equals(v.index)
    pairs=read('mass_family')
    for cond in (150,350):
        item=get(pairs,test=f'C_{cond}g')
        close(item.estimate,y['C',cond].mean())
        close([item.lo,item.hi],wilson(y['C',cond].sum(),len(y),.05/4))
    extra=(y['C',150]-y['C',35])-(y['B',150]-y['B',35])
    for label,series in [('gap150_gap35',extra),('drop5_drop150',v[5]-v[150])]:
        item=get(pairs,test=label)
        close(item.estimate,series.mean())
        close([item.lo,item.hi],signal_ci(series,strata(y.index),50000,quantiles=(.025/4,1-.025/4)))
    for stage,key in [('refine','fine'),('upper_edge','edge_rates')]:
        a=q[q.stage==stage]
        if a.empty or not read(key,optional=True):continue
        z=read(key)
        for name,block in a.groupby('job'):
            mass=block.dose.iloc[0] if block.factor.iloc[0]=='mass' else 35
            f={'mass':mass}
            if stage=='upper_edge':f['repeat']=name.startswith('repeat')
            r=get(z,**f)
            assert len(block)==r.n and block.success.sum()==r.success
            if name.startswith('repeat'):continue
            if stage=='upper_edge':
                close([r.sim_lo,r.sim_hi],wilson(r.success,r.n,.05/8))
                for bound in (r.bound_lo,r.bound_hi):
                    u=r.success/r.n
                    if 0<u<1:
                        value=r.n*(u*np.log(u/bound)+(1-u)*np.log((1-u)/(1-bound)))
                        np.testing.assert_allclose(value,np.log(320.),rtol=1e-6)
            else:
                close([r.family_lo,r.family_hi],wilson(r.success,r.n,.05/21))
    if read('grip_direction',optional=True):
        import grip_timing
        for name,x in grip_timing.compute(q).items():
            pd.testing.assert_frame_equal(x,read(name),check_exact=False,check_dtype=False,rtol=1e-8,atol=1e-9)
    if read('factorial_rates',optional=True):
        from replicate import factorial
        for name,x in factorial(q).items():
            pd.testing.assert_frame_equal(x,read(name),check_exact=False,check_dtype=False,rtol=1e-8,atol=1e-9)
    print('Verified mass criteria, the measured boundary cohorts and available physical contrasts.')

def check_switch(q,read):
    x=read('prefix_outcomes').set_index(IDS).sort_index()
    a=q[q.stage.isin(['prefix','onset','impulse'])]
    aa=a.pivot(index=IDS,columns=['job','arm'],values='success').astype(int).sort_index()
    tt=a.pivot(index=IDS,columns=['job','arm'],values='last_tick').sort_index()
    assert len(x)==640 and x.index.equals(aa.index)
    raw_start=aa['echo18541_base','C']
    remain=tt.loc[:,tt.columns.get_level_values('job').str.startswith('branch')].min(axis=1)
    alive=(raw_start==1)&(remain>=x.onset)
    assert np.array_equal(alive,x.eligible)
    def arm(name,force):
        stem='branch' if name in ('L','Y','X','S') else 'onset'
        job=stem+'18541_'+('pulse12' if force else 'base')
        return aa[job,name].astype(int)
    def net(left,right):
        actual=arm(left,True)-arm(right,True)
        sham=arm(left,False)-arm(right,False)
        return actual-sham
    def check_line(row,mask,left,right,family):
        d=net(left,right).loc[mask]
        actual=(arm(left,True)-arm(right,True)).loc[mask]
        assert len(d)==row.n and (actual==1).sum()==row.better and (actual==-1).sum()==row.worse
        close(d.mean(),row.net)
        if family>0:
            close([row.family_lo,row.family_hi],signal_ci(d,strata(d.index),50000,quantiles=(.025/family,1-.025/family)))
    for name in ['prefix','onset']:
        if not read(name+'_effects',optional=True):continue
        for row in read(name+'_effects').itertuples():
            mask=alive if row.population=='risk' else np.ones(len(x),bool)
            left,right=row.contrast.split('-')
            check_line(row,mask,left,right,3 if name=='prefix' else row.family)
    if read('rescue_metrics',optional=True):
        met=read('rescue_metrics')
        vals=read('rescue_overlap')
        for who,sel in [('saved',alive&arm('L',True).eq(1)&arm('S',True).eq(0)),
                        ('both_fail',alive&arm('L',True).eq(0)&arm('S',True).eq(0))]:
            for r in met[met.group==who].itertuples():
                assert r.n<=sel.sum()
                close(r.skill,get(vals,strata='raw',group=who,feature=r.feature).skill)
        for _,field in met.groupby('feature'):
            z=field[field.group.isin(['replay_ok','saved','both_fail'])]
            close(z.sq_share.sum(),1.)
            close((z.skill*z.sq_share).sum(),get(field,group='risk').skill)
    print('Verified paired feedback interventions in',alive.sum(),'original at-risk worlds.')

def run(folder,events):
    def read(key,optional=False):
        p=folder/(key+'.csv')
        return p.exists() if optional else pd.read_csv(p,dtype={'exact_p':str})
    q=pd.read_csv(events,usecols=['job','arm','clip','seed','row','world','n_per_clip','dose','factor','success',
        'hold_failure','low_torsion','length_frames','last_tick','end_frame','n_live','clip_completed','time_out',
        'pen_pos_limit','pen_tilt_limit','dropped','unstable','overflow'])
    q['stage']=q.job.map(read('jobs').set_index('job').stage)
    assert not q.stage.isna().any()
    validate_outcomes(q)
    check_precision(q,read)
    check_mass(q,read)
    check_switch(q,read)
    import check_interventions
    check_interventions.run(q,read)
    if read('reset_inputs',optional=True):
        import reset_audit
        reset_audit.verify(q,read)
        reset_audit.check_portable(folder/'strict_records.npz',read('reset_inputs'),q)

if __name__=='__main__':
    import sys
    if not __debug__:raise RuntimeError('Do not disable assertions with -O.')
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'tables'
    run(folder,folder/'outcomes.csv')

