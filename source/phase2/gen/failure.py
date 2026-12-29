"""Aligned pressure tests. Counts are unconditional. Event-locked signals are descriptive."""
import numpy as np
import pandas as pd
from pathlib import Path
from readout import key
from collect import npz,csv,read
from stats import CLIPS,IDS,strata,signal_ci,contrast
from design import NOMINAL

SERIES=(5,35,150,225,350)
SERIES_KEYS=('pos','tilt','sat','contacts','omega','v')
FLAGS=['pen_pos_limit','pen_tilt_limit','dropped','unstable']

def full_mass(root,out,seeds=(10131,10139)):
    """Compare each C failure to simultaneous observations from a successful C at 35 g."""
    align=[];traces=[];points=[];summary=[];all_results=[]
    for seed in seeds:
        ref=root/'runs'/key(seed,35)
        r=npz(ref/'C_series.npz')
        b=npz(ref/'C_trials.npz')
        for m in SERIES:
            path=root/'runs'/key(seed,m)
            a=npz(path/'C_trials.npz')
            s=npz(path/'C_series.npz')
            n=len(a['success'])
            alive=np.arange(len(s['pos']))[:,None]<=a['last_tick']
            for k in SERIES_KEYS:
                assert np.array_equal(np.isfinite(s[k]),alive),k
                assert np.allclose(s[k][a['last_tick'],np.arange(n)],a['end_'+k],rtol=.0006,atol=.0001)
            clip=np.repeat(CLIPS,n//10)
            bits=np.stack([a[k] for k in FLAGS],axis=1)
            names=np.array(['position','tilt','drop','unstable'])
            reason=np.where(a['success'],'success',np.where(bits.sum(1)>1,'joint_flags',
                         np.where(bits.sum(1)==0,'timeout',names[bits.argmax(1)])))
            all_results.append(pd.DataFrame(dict(seed=seed,clip=clip,row=np.arange(n)%(n//10),mass=m,
                success=a['success'],success_35=b['success'],end_frame=a['end_frame'],hold=a['hold_failure'],
                phase=a['survival'],failure_label=reason,n_air=a['flying_pre'],last=a['last_tick'],
                **{k:a[k] for k in FLAGS})))
            if m==35: continue
            good=(~a['success'])&b['success']&(a['last_tick']>=10)
            ids=np.flatnonzero(good)
            stop=a['last_tick'][good]
            # Only pre-failure actions at t-10 .. t-1. Do not condition on a future action of the case.
            times=stop[:,None]+np.arange(-10,0)
            group=dict(seed=seed,clip=clip[ids],row=ids%(n//10),mass=m,reason=reason[ids],
                       end_frame=a['end_frame'][ids],phase=a['survival'][ids])
            for k in SERIES_KEYS:
                v=s[k][times,ids[:,None]].astype('f')
                w=r[k][times,ids[:,None]].astype('f')
                assert np.isfinite(v).all() and np.isfinite(w).all()
                group[k]=v.mean(1)
                assert np.allclose(group[k],a['pre_'+k][ids],rtol=.00065,atol=1e-4)
                group[k+'_35']=w.mean(1)
                if k=='contacts':
                    group['gap']=(v==0).any(1)
                    group['gap_35']=(w==0).any(1)
                if k=='sat':
                    group['ever_sat']=(v>0).any(1)
                    group['ever_sat_35']=(w>0).any(1)
            if not len(ids): continue
            align.append(pd.DataFrame(group))
            for lag in range(-25,1):
                sel=stop>=-lag
                ix=(stop[sel]+lag,ids[sel])
                for which,arrays in [('failure',s),('paired35',r)]:
                    u={k:arrays[k][ix].astype('f') for k in SERIES_KEYS}
                    data={k:float(v.sum(dtype='d')) for k,v in u.items()}
                    traces.append(dict(seed=seed,mass=m,series=which,ms=20*lag,n=int(sel.sum()),
                                       **data,gap=int((u['contacts']==0).sum()),ever_sat=int((u['sat']>0).sum())))
    obs=pd.concat(align,ignore_index=True)
    for (m,),z in obs.groupby(['mass']):
        for label,h in [('all',z),*list(z.groupby('reason'))]:
            if not len(h): continue
            row=h.set_index(IDS).sort_index()
            for k in [*SERIES_KEYS,'gap','ever_sat']:
                x=row[k].astype(float);y=row[k+'_35'].astype(float)
                # Inference conditional on the observed failure set is descriptive only.
                lo,hi=signal_ci(x-y,strata(x.index),reps=5000)
                summary.append(dict(mass=m,label=label,metric=k,n=len(h),case=x.mean(),same_frame=y.mean(),
                                    diff=(x-y).mean(),lo=lo,hi=hi))
    dt=pd.DataFrame(traces).drop(columns='seed').groupby(['mass','series','ms']).sum().reset_index()
    for k in [*SERIES_KEYS,'gap','ever_sat']: dt[k]/=dt.n
    allf=pd.concat(all_results,ignore_index=True)
    for m,u in allf.groupby('mass'):
        for label,rows in [('all',u),*[(f'{c:03d}',sub) for c,sub in u.groupby('clip')]]:
            z=rows[~rows.success]
            points.append(dict(mass=m,clip=label,n=len(rows),failed=len(z),lost_after_success=int(z.success_35.sum()),
                hold=int(z.hold.sum()),f_before2s=int(((z.end_frame>=0)&(z.end_frame<100)).sum()),
                median_phase=z.phase.median(),q25_phase=z.phase.quantile(.25),q75_phase=z.phase.quantile(.75),
                median_frame=z.end_frame.median(),q25_frame=z.end_frame.quantile(.25),q75_frame=z.end_frame.quantile(.75),
                no_gap=int((z.n_air==0).sum()),eligible=int((z['last']>=10).sum()),
                **{k:int(z[k].sum()) for k in FLAGS},multiple=int((z[FLAGS].sum(axis=1)>1).sum())))
    for name,v in [('events',points),('paired',obs),('paired_summary',summary),('aligned',dt)]:
        csv(out/('failure_'+name+'.csv'),v)
    return pd.DataFrame(points),pd.DataFrame(summary)


def geometry(root,df,out):
    """Match hand mesh scale to the first frame penetration audit without discarding worlds."""
    table=pd.read_csv(root/'geometry'/'geometry.csv')
    alt=read(root/'geometry'/'start.json')
    q=pd.DataFrame(alt['gaps'])
    core=df[(df.seed==10021)&df.job.str.startswith('s10021')&df.arm.isin(['A','B','C'])&
            df.factor.isin(table.factor.unique())]
    start=table[['factor','x','clip','pad_id','penetration_mm','base_mm','excess_mm']]
    z=core.merge(start,how='left',left_on=['factor','dose','clip','pad_id'],
                 right_on=['factor','x','clip','pad_id'],validate='many_to_one')
    assert z.penetration_mm.notna().all()
    rows=[]
    for (f,x,a),g in z.groupby(['factor','dose','arm']):
        rows.append(dict(factor=f,x=x,arm=a,n=len(g),rate=g.success.mean(),hold_fail=g.hold_failure.mean(),
                         penetrates=(g.penetration_mm>0).mean(),mean_depth_mm=g.penetration_mm.mean(),
                         min_depth_mm=g.penetration_mm.min(),max_depth_mm=g.penetration_mm.max(),
                         excess_over_2mm=(g.excess_mm>2).mean(),speed_peak=g.hold_speedmax.median(),
                         q95_speed_peak=g.hold_speedmax.quantile(.95)))
    csv(out/'start_geometry.csv',rows)
    csv(out/'start_projection.csv',alt['fit'])
    csv(out/'start_projection_gaps.csv',q)
    assert q.loc[q.kind=='alternate','penetration_mm'].max()<0
    # This geometry join is on the 10021 pilot only. study_sensitivity checks both seeds.
    check=df[df.job.str.startswith('clear10021_')].copy()
    if len(check):
        compare=[]
        for diameter in (16,21,24):
            def extract(s):
                sub=s[s.factor=='base'] if diameter==16 else s[(s.factor=='diameter')&(s.dose==diameter)]
                return sub.pivot(index=IDS,columns='arm',values='success').sort_index().astype(int)
            v=extract(check)
            u=extract(core)
            if not len(v): continue
            assert v.index.equals(u.index)
            for arm in 'CBA':
                compare.append(dict(diameter=diameter,arm=arm,**contrast(v[arm],u[arm])))
        csv(out/'start_comparison.csv',compare)

