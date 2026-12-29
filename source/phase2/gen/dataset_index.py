"""Build the data catalogue from arrays, never from the requested plan alone."""
from pathlib import Path
import numpy as np
import pandas as pd
from collect import read,csv,write
from design import CLIPS

def run(root,out):
    tasks=pd.read_csv(out/'jobs.csv')
    rows=[];files=[]
    for entry in tasks.sort_values('job').itertuples():
        j=entry.job
        d=root/'runs'/j
        m=read(d/'meta.json')
        total=m['per_clip']*10
        for g in m['groups']:
            def exists(name):return (d/name).is_file()
            with np.load(d/(g+'_trials.npz'),allow_pickle=False) as f:
                last=f['last_tick']
                count=last+1
                ok=f['success']
                assert len(ok)==total
                assert np.array_equal(count,f['n_live'])
            ids=[];ticks=0;h3=h12=0;trans=0
            if exists(g+'_trace.npz'):
                with np.load(d/(g+'_trace.npz'),allow_pickle=False) as z:
                    ids=z['world']
                    assert np.array_equal(ids,np.arange(total).reshape(10,-1)[:,:m['traces']].ravel())
                    assert np.array_equal(z['last'],last[ids])
                    ticks=int(count[ids].sum())
                    trans=int(np.maximum(count[ids]-1,0).sum())
                    h3=ticks if 'h3' in z.files else 0
                    if 'h1' in z.files:
                        h12=int(((count[ids]+4)//5).sum())
                        assert np.array_equal(np.arange(0,m['ticks'],5),z['hidden_ticks'])
                    for k,w in enumerate(ids):
                        clip=CLIPS[w//m['per_clip']]
                        r=w%m['per_clip']
                        files.append(dict(job=j,arm=g,stage=entry.stage,seed=m['seed'],clip=clip,row=r,world=w,
                           trace_column=k,ticks=count[w],last_frame=last[w]-49,success=int(ok[w]),
                           h3_ticks=count[w] if h3 else 0,h12_ticks=(count[w]+4)//5 if h12 else 0,
                           path=f'runs/{j}/{g}_trace.npz'))
            seen=0
            if g=='C' and exists('probe.npz'):
                with np.load(d/'probe.npz',allow_pickle=False) as v:
                    assert np.array_equal(v['valid'],v['tick'][:,None]<=last)
                    seen=int(v['valid'].sum())
            rows.append(dict(job=j,stage=entry.stage,arm=g,seed=m['seed'],per_clip=m['per_clip'],
                   domain_axis=m['factor'],value=m['level'],background=m['background'],
                   worlds=total,success=ok.sum(),all_ticks=count.sum(),trajectories=len(ids),trace_ticks=ticks,
                   pairs_one_tick_lag=trans,h3_full_ticks=h3,h12_full_ticks=h12,h3_snapshot_ticks=seen,
                   has_series=exists(g+'_series.npz'),has_input_windows=g=='C' and exists('history.npz'),
                   has_full_commands=g=='C' and exists('factual.npz'),has_pulse=exists('pulse.npz'),
                   has_ground_distance=exists(g+'_constraints.npz') or exists('shadow.npz'),
                   has_ground_flag=exists(g+'_ground.npz') or exists('shadow.npz'),
                   root='runs/'+j+'/'))
    z=pd.DataFrame(rows)
    a=pd.DataFrame(files)
    assert len(a)==z.trajectories.sum() and a.ticks.sum()==z.trace_ticks.sum()
    assert z.worlds.sum()==tasks.n.sum()
    csv(out/'data_index.csv',z)
    csv(out/'trajectory_index.csv',a)
    fields=['worlds','all_ticks','trajectories','trace_ticks','pairs_one_tick_lag',
            'h3_full_ticks','h12_full_ticks','h3_snapshot_ticks']
    v={key:{k:int(d[k].sum()) for k in fields} for key,d in [('all',z),('online_C',z[z.arm=='C']),
       ('dense',z[z.stage.isin(['impulse','temporal'])]),('mass',z[z.stage.isin(['confirm','replication'])])]}
    write(out/'recorded.json',v)
    return v
