"""Reconstruct secondary contrasts separately from the primary event rows and supplemental flags."""
from pathlib import Path
import numpy as np
import pandas as pd
from stats import IDS,strata,signal_ci

def check_effect(v,row,k,key='estimate'):
    assert v.notna().all() and v.index.is_unique and row.n==len(v)
    np.testing.assert_allclose(v.mean(),getattr(row,key),atol=1e-9)
    ci=signal_ci(v.to_numpy(),strata(v.index),50000,quantiles=(.025/k,1-.025/k))
    np.testing.assert_allclose(ci,[row.family_lo,row.family_hi],atol=1e-9)
    if hasattr(row,'pass_check'):assert row.pass_check==(ci[0]>row.criterion)

def run(q,read):
    lookup=q.set_index(['job','arm',*IDS]).sort_index()
    def sel(job,arm='C'):
        a=lookup.loc[(job,arm)]
        assert a.index.is_unique and a.index.is_monotonic_increasing
        return a
    def hit(job,arm='C'):return sel(job,arm).success.astype(int)
    results=[]
    if read('background_family',optional=True):
        import background_audit
        pd.testing.assert_frame_equal(background_audit.reconstruct(q),read('background_family'),
                                      check_exact=False,check_dtype=False,rtol=1e-8,atol=1e-9)
        pd.testing.assert_frame_equal(background_audit.per_clip(q,read('background_family')),
                                      read('background_clips'),check_dtype=False)
        results.append('background')
    if read('delay_pair',optional=True):
        t=read('delay_pair')
        for item in t.itertuples():
            assert item.fixed_ms==20*item.ticks
            name=('s'+str(item.seed)+'_base' if item.ticks==1 else
                  ('s10021_delay' if item.seed==10021 else 'v10139_delay')+str(int(item.ticks)))
            left,right=item.contrast.split('-')
            x=hit(name,left)-hit(name,right)
            assert (x>0).sum()==item.better and (x<0).sum()==item.worse
            if item.ticks!=1:check_effect(x,item,item.nonbaseline,'diff')
        results.append('delay')
    if read('independent_tests',optional=True):
        z={}
        for item in read('independent_curves').itertuples():
            a=sel(item.job)
            assert len(a)==item.n==640 and a.success.sum()==item.success
            assert (a.last_tick<5).sum()==item.first100 and a.hold_failure.sum()==item.hold
            assert a.pen_pos_limit.sum()==item.position and a.pen_tilt_limit.sum()==item.angle
            assert a.dropped.sum()==item.dropped
            z[item.cell]=a
        for item in read('independent_tests').itertuples():
            key=item.test
            m=key.split('_')[-1]
            if key.startswith('load_'):
                y=z['load'+m].success.astype(int)
                x=z[('inertia' if 'inertia' in key else 'uniform')+m].success.astype(int)
            elif key.startswith('minus_'):
                y,x=[z['slide'+s+m].success.astype(int) for s in ('-','+')]
            else:
                assert key=='mu_low_high_pos_minus_angle'
                y,x=[f.pen_pos_limit.astype(int)-f.pen_tilt_limit.astype(int) for f in (z['mu_low'],z['mu_high'])]
            check_effect(y-x,item,7,'delta')
        results.append('physical controls')
    if read('channels_effects',optional=True):
        r=read('channels_rates')
        for (seed,pop),block in read('channels_effects').groupby(['seed','population']):
            assert len(block)==4
            ref='s10131_base' if seed==10131 else 'echo18541_base'
            mask=hit(ref).eq(1) if pop=='clean_success' else hit(ref).notna()
            d={}
            for row in r[r.seed.eq(seed)&r.population.eq(pop)].itertuples():
                suffix='base' if row.mass==35 else 'mass'+str(int(row.mass))
                job=('y10131_' if seed==10131 else 'channel18541_')+suffix
                if row.arm=='C' and row.mass==35:job=ref
                elif row.arm=='C' and seed==10131:job='s10131_'+suffix
                s=hit(job,row.arm).loc[mask]
                assert row.n==len(s) and row.success==s.sum()
                d[row.mass,row.arm]=s
            pen={m:d[m,'C']-d[m,'Y'] for m in (5,35,150)}
            hand={m:d[m,'C']-d[m,'X'] for m in (5,35,150)}
            extra={m:(pen[m]-pen[35])-(hand[m]-hand[35]) for m in (5,150)}
            signals={'extra_pen_5':extra[5],'extra_pen_150':extra[150],
                'interaction':extra[5]-extra[150],
                'feedback_150':(d[150,'C']-d[35,'C'])-(d[150,'S']-d[35,'S'])}
            for row in block.itertuples():check_effect(signals[row.test],row,4)
        results.append('channel swap')
    if read('shadow_worlds',optional=True):
        r=read('shadow_scoring')
        for name,block in read('shadow_worlds').groupby('job'):
            u=block.set_index(IDS).sort_index()
            ref=sel(name)
            assert u.index.equals(ref.index)
            assert np.array_equal(u.official,ref.success)
            assert np.array_equal(u.official_last,ref.last_tick)
            assert np.array_equal(u.no_touch,u.height_only.astype(bool)&~u.ever_touch)
            assert np.array_equal(u.ever_detected,u.min_detected_mm.notna())
            assert np.array_equal(u.ever_touch,u.min_detected_mm.le(0))
            assert np.array_equal(u.ever_force,u.max_efc.gt(1e-6))
            length=u.length_mm.iloc[0]
            for row in r[r.length_mm.eq(length)].itertuples():
                keep=u[row.rule].eq(1)
                adds=keep&~ref.success
                assert keep.sum()==row.success and len(u)==row.n==640
                assert adds.sum()==row.recovered and ((~keep)&ref.success).sum()==row.lost
                assert (adds&~u.ever_touch).sum()==row.recovered_no_touch
                for gap in [1,2]:
                    count=(adds&u.min_detected_mm.gt(gap)&~u.ever_force).sum()
                    assert count==getattr(row,'recovered_gt%d_no_response'%gap)
        results.append('floor criteria')
    if results:print('Checked paired secondary comparisons:',', '.join(results),flush=True)

