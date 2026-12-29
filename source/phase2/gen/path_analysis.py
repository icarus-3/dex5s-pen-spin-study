"""Which part of a failed return is explained by travel and which by the source pose?"""
from pathlib import Path
import numpy as np
import pandas as pd
from collect import csv,npz,read
from design import CLIPS,LENS
from stats import IDS,contrast,strata,signal_ci
import signed_math
from path_phase import code,phase,SETTINGS,SEED

def name(seed,r,s):
    return (signed_math.code(s) if seed==19061 else code((r,s)))+str(seed)+'_base'

def axis(q):
    v=q.astype('d')
    x,y,z,w=np.moveaxis(v/np.linalg.norm(v,axis=-1,keepdims=True),-1,0)
    return np.stack((1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)),-1)

def degrees(a,b):
    return np.degrees(np.arccos(np.clip((a*b).sum(-1),-1.,1.)))

def pose_test(folder,ref,z,r,s):
    pose=npz(folder/'path_pose.npz')['after']
    n=64
    last=z.last_tick.to_numpy()
    live=np.arange(len(pose))[:,None]<=last
    assert pose.shape==(*live.shape,7)
    assert np.array_equal(np.isfinite(pose).all(-1),live)
    ex=npz(folder/'C_trace.npz')
    assert np.array_equal(ex['after'][:,:,44:51],pose[:,ex['world']],equal_nan=True)
    actual=axis(pose[:,:,3:])
    target=axis(ref['pen_pose'][:,:,3:]).repeat(n,1)
    err=degrees(actual,target)
    dst=1000*np.linalg.norm(pose[:,:,:3]-ref['pen_pose'][:,:,:3].repeat(n,1),axis=-1)
    rows=np.arange(len(z))
    # Stored half precision series are used only as a cross-check here.
    series=npz(folder/'C_series.npz')
    assert np.nanmax(np.abs(dst-series['pos'].astype('d')*10))<.12
    assert np.nanmax(np.abs(err-series['tilt'].astype('d')))<.15
    assert np.max(abs(dst[last,rows]-10*z.end_pos))<.011
    assert np.max(abs(err[last,rows]-z.end_tilt))<.12
    k=np.repeat(np.array(LENS)//2,n)+49+r
    t=np.arange(len(pose))[:,None]
    part=live&(t>=k)
    keep=z.success.to_numpy().astype(bool)
    anchored=degrees(actual[k,rows][None,:,:],target)
    frozen_center=1000*np.linalg.norm(pose[k,rows,:3][None,:,:]-ref['pen_pose'][:,:,:3].repeat(n,1),axis=-1)
    target_excursion=degrees(target[k,rows][None,:,:],target)
    observed_excursion=degrees(actual[k,rows][None,:,:],actual)
    def broad(a,mask=part):
        return np.max(np.where(mask,a,-1.),axis=0)
    def rms(a):
        num=np.where(part,a*a,0.).sum(0)
        return np.sqrt(num/np.maximum(1,part.sum(0)))
    info=pd.DataFrame(dict(offset=r,speed=s,world=rows,clip=z.index.get_level_values('clip'),
                            success=keep,post_ticks=part.sum(0),
                            strict_all=keep&(broad(err,live)<32.5)&(broad(dst,live)<=27.5),
                            strict_after=keep&(broad(err)<32.5)&(broad(dst)<=27.5),
                            frozen_pass=keep&(broad(anchored)<65.)&(broad(frozen_center)<=55.),
                            peak_target_deg=broad(target_excursion),peak_motion_deg=broad(observed_excursion),
                            peak_err_deg=broad(err),peak_err_mm=broad(dst),frozen_deg=broad(anchored),
                            frozen_mm=broad(frozen_center),rms_mm=rms(dst),rms_deg=rms(err),
                            frozen_rms_mm=rms(frozen_center),frozen_rms_deg=rms(anchored)))
    fi=['peak_target_deg','peak_motion_deg','peak_err_deg','peak_err_mm','frozen_deg',
            'frozen_mm','rms_mm','rms_deg','frozen_rms_mm','frozen_rms_deg']
    info.loc[info.post_ticks==0,fi]=np.nan
    a=info.loc[keep]
    selected=dict(offset=r,speed=s,total=len(z),complete=int(keep.sum()),
          strict_all=int(a.strict_all.sum()),strict_after=int(a.strict_after.sum()),
          frozen_pass=int(a.frozen_pass.sum()),frozen_reject=int((~a.frozen_pass).sum()),
          target_gt65=int((a.peak_target_deg>=65).sum()),actual_gt65=int((a.peak_motion_deg>=65).sum()),
          better_rotation=int((a.rms_deg<a.frozen_rms_deg).sum()),
          better_position=int((a.rms_mm<a.frozen_rms_mm).sum()))
    for col in fi:selected['median_'+col]=float(a[col].median()) if len(a) else None
    return info,selected

def paired_intervals(x):
    key=strata(x.index)
    v=x.to_numpy()
    if len(np.unique(v))<=10:
        a,b=signal_ci(v,key,reps=50000,quantiles=(.025/3,1-.025/3))
    else:
        rng=np.random.default_rng(19271)
        w=np.zeros(50000)
        for c in np.unique(key):
            g=v[key==c]
            for j in range(0,len(w),500):
                w[j:j+500]+=g[rng.integers(0,len(g),(500,len(g)))].sum(1)
        a,b=np.quantile(w/len(v),[.025/3,1-.025/3])
    return dict(effect=x.mean(),family_lo=a,family_hi=b,n=len(x))

def scalar_grids(z,v):
    last=z.last_tick.to_numpy();win=z.success.to_numpy()
    k=np.repeat(np.array(LENS)//2,64)+49
    remaining=np.repeat(np.array(LENS)+48,64)-k
    target=k+remaining/(4*abs(v))
    assert np.all(target-k>=25)
    return {which:pd.Series((win|(last>f(target))).astype(int),index=z.index)
          for which,f in [('ceil',np.ceil),('floor',np.floor)]}

def grid_report(out,sets):
    info=[];details=[];dens=[];effects=[]
    for seed,arms in sets.items():
        sample={}
        for v in (-1.,-.5,-.25):
            z=arms[0,v]
            x=scalar_grids(z,v);sample[v]=x
            info.append(dict(seed=seed,speed=v,n=len(z),wins=int(z.success.sum()),
               upper=int(x['ceil'].sum()),lower=int(x['floor'].sum())))
            for c in CLIPS:
                details.append(dict(seed=seed,speed=v,clip=c,n=64,
                          reached=int(x['ceil'].xs(c,level='clip').sum()),
                          complete=z.success.xs(c,level='clip').sum()))
            last=z.last_tick.to_numpy();win=z.success.to_numpy()
            distances=[];length=[]
            for i,l in enumerate(LENS):
                k=l//2
                dst=k-phase(l,(0,v))[k:]
                assert np.all(np.diff(dst)>0) and dst[0]==0
                distances.append(dst[np.maximum(last[i*64:(i+1)*64]-49-k-1,0)])
                length.extend([l-1-k]*64)
            distances=np.concatenate(distances)
            for pct in np.arange(1,round(-100*v)+1):
                alive=win|(distances>=np.asarray(length)*(pct/100.)-1e-9)
                dens.append(dict(seed=seed,speed=v,percent=pct,rate=alive.mean(),
                          reached=alive.sum(),n=len(z)))
                if pct==25:assert alive.sum()==x['ceil'].sum()
        for rounding in ('ceil','floor'):
            x,y=sample[-.25][rounding],sample[-1][rounding]
            effects.append(dict(seed=seed,rounding=rounding,**contrast(x,y),
                  **{k:q for k,q in paired_intervals(x-y).items() if k.startswith('family')}))
    for k,what in [('common',info),('clips',details),('effects',effects),('travel',dens)]:
        csv(out/('path_'+k+'.csv'),what)

def score_relocation(out,arms):
    side=np.repeat(np.array(LENS)//2,64)+49
    distance={};population=[];series=[];summary=[];byclip=[]
    for r in (0,24,48):
        z=arms[r,-1.]
        time=z.last_tick.to_numpy()-side-r
        # No actual end of a clip can precede the cap.
        assert np.min(np.repeat(np.asarray(LENS)+48,64)-side-r)>=170
        steps=np.maximum(0,time)
        d=steps/25.
        raw=np.where(d>1,steps,25.*(2.-d)*d*d)
        distance[r]=pd.Series(np.minimum(raw,170),index=z.index)
        population.append(time>0)
        for v in (1.,-1.):
            a=arms[r,v]
            series.append(dict(offset=r,speed=v,n=len(a),success=a.success.sum(),
                        past=(a.last_tick>side+r).sum(),position=a.pen_pos_limit.sum(),tilt=a.pen_tilt_limit.sum(),
                        drop=a.dropped.sum(),through170=(a.last_tick>side+r+170).sum()))
    for scope,mask in [('common',np.logical_and.reduce(population)),('all',np.ones(len(side),bool))]:
        baseline=distance[0][mask]
        for r in (24,48):
            now=distance[r][mask]
            fixed_travel=(now-baseline).abs()
            fixed_path=(now-np.minimum(170,baseline+r)).abs()
            gain=fixed_travel-fixed_path
            summary.append(dict(scope=scope,offset=r,mae_travel=fixed_travel.mean(),mae_phase=fixed_path.mean(),
                    new_censored=(now>=170).sum(),base_censored=(baseline>=170).sum(),
                    shift=(now-baseline).mean(),**paired_intervals(gain)))
            for c in CLIPS:
                ix=baseline.index.get_level_values('clip')==c
                byclip.append(dict(scope=scope,clip=c,offset=r,n=ix.sum(),
                      original_distance=baseline[ix].median(),new_distance=now[ix].median(),
                      censored=(now[ix]>=170).sum(),mean_shift=(now[ix]-baseline[ix]).mean(),
                      effect=gain[ix].mean()))
    pd.DataFrame(distance).assign(common=np.logical_and.reduce(population)).reset_index().to_csv(out/'shift_worlds.csv',index=False)
    for key,rows in [('curves',series),('effects',summary),('clips',byclip)]:
        csv(out/('shift_'+key+'.csv'),rows)

def run(root,out,df):
    sets={};summaries=[];rows=[]
    for seed in (19061,SEED):
        items={};sources={}
        for r,v in (SETTINGS if seed==SEED else [(0,v) for v in (-1.,-.5,-.25)]):
            job=name(seed,r,v)
            t=root/'runs'/job
            z=df.loc[df.job==job].set_index(IDS).sort_index()
            assert len(z)==640 and (z.arm=='C').all()
            assert np.array_equal(z.index.get_level_values('clip'),np.repeat(CLIPS,64))
            items[r,v]=z
            if seed==SEED:
                ref=npz(t/'reference.npz')
                if not r:
                    earlier=npz(root/'runs'/name(19061,r,v)/'reference.npz')
                    for f in ref:assert np.array_equal(ref[f],earlier[f])
                if r in sources:
                    for j,l in enumerate(LENS):
                        till=49+l//2+r+1
                        for f in ref:assert np.array_equal(sources[r][f][:till,j],ref[f][:till,j])
                sources[r]=ref
                single,q=pose_test(t,ref,z,r,v)
                rows.append(single);summaries.append(q)
        sets[seed]=items
    grid_report(out,sets)
    score_relocation(out,sets[SEED])
    csv(out/'tracking_scores.csv',summaries)
    csv(out/'tracking_worlds.csv',pd.concat(rows,ignore_index=True))

