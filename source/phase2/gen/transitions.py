"""Order-change challenge on a shared first half. Check the reference and surviving worlds."""
from pathlib import Path
import numpy as np
import pandas as pd
from collect import csv,npz,read
from design import ROOT,CLIPS,LENS
from turn_math import HALF_SPAN,code,phase,replay
from stats import IDS,strata,contrast,signal_ci

def novelty(root,out,real=True):
    paths=npz(root/'runs/s10021_base/reference.npz')['command']
    lib=[paths[49:49+l,j,:22].astype('d') for j,l in enumerate(LENS)]
    def windows(m):
        return np.lib.stride_tricks.sliding_window_view(m,(11,22)).reshape(-1,242).copy()
    train=np.concatenate([windows(m) for m in lib])
    coord=np.concatenate([np.arange(len(r)-10) for r in lib])
    source=np.concatenate([np.repeat(c,len(r)-10) for r,c in zip(lib,CLIPS)])
    w0=(train**2).sum(1)
    rows=[]
    for sign in (1,-1):
        if real: new=npz(root/'runs'/(code(sign)+'19051_base')/'reference.npz')['command']
        for j,(k,l) in enumerate(zip(CLIPS,LENS)):
            g=phase(l,sign)
            idx=np.arange(l//2+HALF_SPAN,l-HALF_SPAN-10)
            s=g[idx+5].astype(int)
            assert np.array_equal(g[idx+5],s)
            if real: q=new[49:l+49,j,:22].astype('d')
            else: q=replay(paths[:l+49,j,:22],sign)[49:].astype('d')
            assert np.array_equal(q[idx+5],lib[j][s])
            x=windows(q)[idx]
            dist=((x*x).sum(1,keepdims=True)+w0[None,:]-2*(x@train.T))
            best=dist.argmin(1)
            e=np.sqrt(np.square(x-train[best]).mean(1))
            if sign==1:assert e.max()==0.
            for a,b,c,err in zip(idx+5,s,best,e):
                rows.append(dict(direction=sign,clip=k,frame=a,source_frame=b,nearest_clip=source[c],
                         nearest_frame=coord[c]+5,central_error_rad=0.,error_rad=err,error_deg=np.degrees(err)))
    z=pd.DataFrame(rows)
    csv(out/'turn_novelty.csv',z)
    return z

def run(root,out,df):
    paths={s:root/'runs'/(code(s)+'19051_base') for s in (1,-1)}
    ref={s:npz(p/'reference.npz') for s,p in paths.items()}
    for j,l in enumerate(LENS):
        keep=49+l//2+1
        for field in ('command','pen_pose'):
            assert np.array_equal(ref[1][field][:keep,j],ref[-1][field][:keep,j])
            assert not np.array_equal(ref[1][field][keep:l+49,j],ref[-1][field][keep:l+49,j])
    for s,p in paths.items():
        for k,z in npz(p/'worlds.npz').items():
            assert np.array_equal(z,npz(paths[1]/'worlds.npz')[k])
    novelty(root,out)
    times=np.repeat(np.array(LENS)//2+49,64)
    u={};records=[];byclip=[];effects=[];surv=[]
    for s,p in paths.items():
        z=df[df.job==p.name]
        for g in 'ABTC':
            q=z[z.arm==g].sort_values(IDS).set_index(IDS)
            assert len(q)==640 and np.array_equal(q.index.get_level_values('clip'),np.repeat(CLIPS,64))
            u[s,g]=q
    for g in 'ABTC':
        a=u[1,g];b=u[-1,g]
        ix=(a.last_tick>times)&(b.last_tick>times)
        for sign,z in [(1,a),(-1,b)]:
            records.append(dict(direction=sign,arm=g,n=len(z),success=int(z.success.sum()),rate=z.success.mean(),
              past_middle=(z.last_tick>times).sum(),at_risk=ix.sum(),among_risk=z.loc[ix].success.mean(),
              hold_fail=z.hold_failure.sum(),position=z.pen_pos_limit.sum(),tilt=z.pen_tilt_limit.sum(),drop=z.dropped.sum()))
            for clip,p in z.groupby(level='clip'):
                byclip.append(dict(direction=sign,arm=g,clip=clip,n=len(p),success=p.success.sum(),rate=p.success.mean()))
            for t in (1,5,10,25,50,100,150,200,-1):
                active=z.success if t==-1 else z.last_tick>(times+t)
                surv.append(dict(direction=sign,arm=g,n=int(ix.sum()),elapsed_ms=t*20 if t>0 else -1,
                              remaining=int(active[ix].sum()),rate=active[ix].mean()))
    targets=[('reverse_minus_continue',(-1,'C'),(1,'C')),('C_minus_T_reverse',(-1,'C'),(-1,'T')),
             ('T_minus_forward',(-1,'T'),(1,'T')),('C_minus_T_forward',(1,'C'),(1,'T'))]
    for name,k,v in targets:
        a,b=[u[i].success.astype(int) for i in (k,v)]
        lo,hi=signal_ci(a-b,strata(a.index),reps=50000,quantiles=(.0125,.9875))
        effects.append(dict(comparison=name,**contrast(a,b),family_lo=lo,family_hi=hi))
    for name,z in [('curves',records),('effects',effects),('clips',byclip),('survival',surv)]:
        csv(out/('turn_'+name+'.csv'),z)

