"""Portable, synchronized time windows for feature diagnostics. No fitting or policy updates.
Only Python and NumPy are required to read examples. Window selection uses no outcome.
"""
from pathlib import Path
import argparse,json
import numpy as np
from read_dataset import ROOT,read,shaft,actor

JOBS=('mass20','base','mass55','mass75','mass5','mass150','diameter21','com50','delay3','pulse12')
CLIPS=(1,2,4,5,6,7,8,9,10,11)
HORIZONS=(1,5,10)
OFFSETS=(-1,0,1,2,3,5,10,15,20,30)
INPUTS=('obs','action','eff','h3')

def build(root,folder):
    # row 0 is fixed even in clips where it fails early.
    import pandas as pd
    from collect import csv
    paths=[root/'runs'/('kin18119_'+s) for s in JOBS]
    selected=np.arange(10)*16
    with np.load(paths[-1]/'pulse.npz',allow_pickle=False) as p:
        onset=p['onset_tick'][selected]
        direction=p['direction'][selected]
    columns={}
    t=onset[:,None]+np.asarray(OFFSETS)
    history=t[:,:,None]+np.arange(-10,1)
    endpoint=t[:,:,None]+np.asarray(HORIZONS)-1
    cells=selected[:,None,None]
    assert history.min()>=0
    track=[]
    batch=[]
    for j,p in enumerate(paths):
        m=read(p/'meta.json')
        assert m['seed']==18119 and m['per_clip']==16 and m['groups']==['C']
        assert [int(v[-3:]) for v in m['clips']]==list(CLIPS)
        with np.load(p/'C_trials.npz',allow_pickle=False) as data:
            last=data['last_tick'][selected]
            success=data['success'][selected]
        eligible=t<=last[:,None]
        live=endpoint<=last[:,None,None]
        with np.load(p/'C_trace.npz',allow_pickle=False) as src:
            assert np.array_equal(src['world'],np.arange(160))
            assert np.array_equal(src['last'][selected],last)
            def fetch(k,times,ok,tag=None):
                v=src[k]
                assert times.max()<len(v) and times.ndim==3
                x=v[times,cells]
                if x.dtype.kind=='f':
                    x[~ok]=np.nan
                    assert np.isfinite(x[ok]).all()
                else:x[~ok]=0
                columns.setdefault(tag or k,[]).append(x)
            for k in INPUTS+('target','age','dropped'):
                fetch(k,history,eligible)
            fetch('before',t[:,:,None],eligible,'state_before')
            fetch('after',endpoint,live,'state_after')
            fetch('contact',endpoint,live,'future_contact')
            fetch('contact',t[:,:,None]-1,eligible,'prior_contact')
        with np.load(p/'worlds.npz',allow_pickle=False) as weights:
            for k in weights.files:columns.setdefault('physical_'+k,[]).append(weights[k][selected])
        for k,v in [('last',last),('success',success),('visible',eligible),('available',live),
                    ('delay',m['point']['delay']),('peak',m['point']['pulse'])]:
            columns.setdefault(k,[]).append(v)
        for c in range(len(CLIPS)):
            for h,horizon in enumerate(HORIZONS):
                track.append(dict(job=p.name,seed=m['seed'],clip=CLIPS[c],row=0,world=selected[c],offsets=len(OFFSETS),
                     last=last[c],success=success[c],horizon=horizon,ms=horizon*20,n=int(live[c,:,h].sum())))
    bundle={k:np.stack(v,axis=0) for k,v in columns.items()}
    bundle.update(job=np.array(JOBS),clip=np.array(CLIPS),offset=np.array(OFFSETS),horizon=np.array(HORIZONS),
                   tick=t,world=selected,pulse_tick=onset,unit_direction=direction,seed=18119,
                   joint_names=m['joint_names'],contact_links=m['contact_links'])
    np.savez_compressed(folder/'paired_examples.npz',**bundle)
    csv(folder/'example_support.csv',track)
    plans=[]
    catalog=pd.read_csv(folder/'trajectory_index.csv')
    dense=catalog[catalog.stage.isin(['temporal','impulse'])&(catalog.arm=='C')].copy()
    assert len(dense)==4160 and not dense.duplicated(['job','seed','clip','row']).any()
    dense['source']=dense.job.isin({f'kin18119_{s}' for s in JOBS[:4]}|{'echo18541_base','echo18541_pulse1p5'})
    counts=dense.groupby(['job','stage','seed','clip','source'],as_index=False).agg(registered=('row','size'),
        ticks=('ticks','sum'),complete=('success','sum'))
    for i,v in enumerate(CLIPS):
        cal=CLIPS[(i+1)%len(CLIPS)]
        fold=counts.copy()
        fold['held_out']=v
        fold['calibration']=cal
        fold['role']=np.select([fold['clip']==v,(fold['clip']==cal)&fold.source,fold.source],
                              ['evaluation','calibration','fit'],default='unused')
        sets=[set(fold.loc[fold.role==k,'clip']) for k in ('fit','calibration','evaluation')]
        assert [len(s) for s in sets]==[8,1,1] and len(set.union(*sets))==10
        assert fold.loc[fold.role.isin(['fit','calibration']),'source'].all()
        plans.append(fold)
    csv(folder/'future_folds.csv',pd.concat(plans,ignore_index=True))
    return test(root,folder)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def aligned(data,left='base',right='mass150',horizon=1,clips=None):
    """Return two separately usable inputs, separately computed targets and audit metadata."""
    names=list(data['job']); jobs=[names.index(tag) for tag in (left,right)]
    h=list(data['horizon']).index(horizon)
    live=data['available'][jobs,:, :,h].all(0)
    if clips is not None:live&=np.isin(data['clip'],clips)[:,None]
    i,k=np.where(live)
    def take(j):
        visible={field:data[field][j,i,k] for field in INPUTS}
        cur=data['state_before'][j,i,k,0]
        end=data['state_after'][j,i,k,h]
        target=dict(center_change_mm=(end[:,44:47]-cur[:,44:47])*1000.,
                axis_change=shaft(end[:,47:51])-shaft(cur[:,47:51]),
                before=cur,after=end,prior_contact=data['prior_contact'][j,i,k,0],
                future_contact=data['future_contact'][j,i,k,h])
        info=dict(job=names[j],last=data['last'][j,i],success=data['success'][j,i],
              actual_target=data['target'][j,i,k],camera_age=data['age'][j,i,k],dropout=data['dropped'][j,i,k],
              delay=data['delay'][j],peak=data['peak'][j],
              physics={f[9:]:v[j,i] for f,v in data.items() if f.startswith('physical_')})
        return visible,target,info
    x,y,ix=take(jobs[0]);z,w,iz=take(jobs[1])
    meta=dict(seed=int(data['seed']),world=data['world'][i],row=np.zeros(len(i),dtype=int),
              clip=data['clip'][i],tick=data['tick'][i,k],horizon=horizon,offset=data['offset'][k],
              unit_direction=data['unit_direction'][i],left=ix,right=iz)
    for f in INPUTS:assert np.isfinite(x[f]).all() and np.isfinite(z[f]).all()
    return (x,z),(y,w),meta

def test(root,folder):
    d=load(folder/'paired_examples.npz')
    assert d['available'].shape==(10,10,len(OFFSETS),3)
    assert np.array_equal(d['available'],(d['tick'][None,:,:,None]+d['horizon']-1)<=d['last'][:,:,None,None])
    assert np.array_equal(d['clip'],np.asarray(CLIPS))
    assert np.array_equal(d['visible'],d['available'][:,:,:,0])
    assert (d['tick']==d['pulse_tick'][:,None]+d['offset']).all()
    for g in INPUTS:
        x=d[g]
        assert np.all(np.isfinite(x[d['visible']])) and np.all(np.isnan(x[~d['visible']]))
    xx=d['obs'][d['visible']]
    raw=d['action'][d['visible']]
    assert np.array_equal(xx[:,1:,-22:],raw[:,:-1,:])
    fresh=actor(root/'actor.npz',xx[:,-1])
    r=float(abs(fresh['action']-raw[:,-1]).max())
    assert r<3e-5
    assert np.max(abs((fresh['h3']-d['h3'][d['visible']][:,-1])/(1+abs(fresh['h3']))))<.001
    count=[]
    for h in HORIZONS:
        a,b,m=aligned(d,'base','mass150',h)
        assert np.allclose(m['left']['physics']['mass_g'],35) and np.allclose(m['right']['physics']['mass_g'],150)
        assert np.array_equal(a[0]['obs'][:,:,:91],a[1]['obs'][:,:,:91])
        assert np.isfinite(b[0]['center_change_mm']).all() and np.isfinite(b[1]['axis_change']).all()
        assert (m['tick']+h-1<=m['left']['last']).all()
        assert (m['tick']+h-1<=m['right']['last']).all()
        count.append(len(m['tick']))
    print('Paired sample:',int(d['visible'].sum()),'valid anchors; 35/150 g aligned counts',count,'actor max error',r,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--tables',type=Path)
    ap.add_argument('--build',action='store_true')
    a=ap.parse_args()
    if not __debug__:raise RuntimeError('Use normal Python without -O.')
    target=a.tables or a.root/'tables'
    if a.build:build(a.root,target)
    else:test(a.root,target)

