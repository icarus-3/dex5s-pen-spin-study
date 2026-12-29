"""Direction versus speed. Independently matched to the same point on the same stroke."""
from pathlib import Path
import numpy as np
import pandas as pd
from collect import csv,npz
from design import CLIPS,LENS
from stats import IDS,strata,contrast,signal_ci,wilson
from signed_math import code,phase,SPEEDS
import turn_math

def run(root,out,df):
    u={};middle=np.repeat(np.asarray(LENS)//2+49,64)
    inputs={};metrics={}
    rows=[];clips=[];effects=[];surv=[];kin=[]
    for v in SPEEDS:
        job=code(v)+'19061_base'
        d=root/'runs'/job
        z=df[df.job==job].set_index(IDS).sort_index()
        assert len(z)==640 and np.array_equal(z.index.get_level_values('clip'),np.repeat(CLIPS,64))
        assert (z.arm=='C').all()
        u[v]=z
        ref=npz(d/'reference.npz')
        if abs(v)==1:
            old=npz(root/'runs'/(turn_math.code(v)+'19051_base')/'reference.npz')
            for k,x in old.items():assert np.array_equal(x,ref[k]),(v,k,np.max(abs(x-ref[k])))
        inputs[v]=ref
        m=npz(d/'C_series.npz')
        assert np.array_equal(np.isfinite(m['pos']),np.arange(len(m['pos']))[:,None]<=z.last_tick.values)
        metrics[v]=m
        for j,l in enumerate(LENS):
            ix=phase(l,v);k=l//2
            if v==0:assert (ix[k:]==k).all()
            else:assert abs(ix[k+int(50/abs(v))]-k)==50
            for f in ('pen_pose','command'):
                assert np.array_equal(ref[f][:k+50,j],inputs[1][f][:k+50,j])
        lower,upper=wilson(z.success.sum(),len(z))
        rows.append(dict(speed=v,n=len(z),success=z.success.sum(),rate=z.success.mean(),wilson_lo=lower,
              wilson_hi=upper,middle=(z.last_tick>middle).sum(),angle=z.pen_tilt_limit.sum(),position=z.pen_pos_limit.sum(),
              dropped=z.dropped.sum(),after_50=(z.last_tick>middle+int(50/abs(v))).mean() if v else None))
        for c,x in z.groupby(level='clip'):
            clips.append(dict(speed=v,clip=c,n=len(x),rate=x.success.mean(),success=int(x.success.sum())))
    common=np.logical_and.reduce([(x.last_tick>middle).to_numpy() for x in u.values()])
    live=np.arange(len(common))
    for v,z in u.items():
        for i in range(0,226,5):
            last=middle+i
            valid=(last<=z.last_tick.to_numpy())&common
            surv.append(dict(speed=v,ms=i*20,n=common.sum(),surviving=((last<z.last_tick.to_numpy())&common).sum(),
                          rate=((last<z.last_tick.to_numpy())&common).sum()/common.sum()))
            record=dict(speed=v,ms=i*20,n=valid.sum(),common=common.sum())
            for f,k in metrics[v].items():
                obs=k[last[valid],live[valid]].astype(float)
                if len(obs): record[f]=np.median(obs)
            kin.append(record)
    for kind,mask in [('all',np.ones(len(common),bool)),('common',common)]:
        for v in (1,.5,.25):
            for metric in ('success','equal_path'):
                def score(a):
                    z=u[a]
                    w=z.success if metric=='success' else z.last_tick>middle+int(50/v)
                    return w[mask].astype(int)
                x,y=score(v),score(-v)
                lo,hi=signal_ci(x-y,strata(x.index),reps=50000,quantiles=(.025/6,1-.025/6))
                effects.append(dict(positive_speed=v,metric=metric,population=kind,
                      equal_path_seconds=1/v,**contrast(x,y),family_lo=lo,family_hi=hi))
    for name,result in [('curves',rows),('clips',clips),('effects',effects),('survival',surv),('timeseries',kin)]:
        csv(out/('pace_'+name+'.csv'),result)
