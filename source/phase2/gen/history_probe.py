"""Additional descriptive checks of temporal information in the frozen representation."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from readout import (MASSES,ID_COUNT,DYN,read_all,key,section,forward,ridge,network_features,
                     out_of_group,Actor,RHO,CLIPS,mass_summary)
from collect import npz,csv,read
from stats import SPEC_SEED,signal_ci
from design import ROOT
from floor_geometry import MOUNT

def make_time(data,model,t):
    s=section(data,[t])
    n=len(s['world'])
    a=model(s['obs'])
    s['target']=np.broadcast_to(np.array(MASSES)[None,:,None],(n,len(MASSES),1))
    w=s['world']
    orig=np.stack([v['obs'][0,w] for v in data],1)
    zero=model(orig)
    qo=s['obs'][...,91:113]-orig[...,91:113]
    ref=s['obs'][...,:22]-orig[...,:22]
    relative=qo-ref
    # Subtract the known command displacement. This differs from a true spring
    # deflection due to measurement error, bias, filtering and actuator dynamics.
    proxy=relative-s['eff']
    z=a['input']-zero['input']
    before=z[...,91:]
    p=dict(obs=a['input'],h3=a['h3'],joint_new=relative,
           response=proxy,delta72=before,deltaH=a['h3']-zero['h3'],
           pen_new=z[...,135:141],action=s['raw'])
    s['design']=p
    return s


def mass_time(root,out,data,model,source=10131,test=10139):
    scores=[];deltas=[];detail=[];distances=[]
    for t in (0,1,5,10,20,28,36,40,44,48,68,98,148,248,398):
        sets={q:make_time(data[q],model,t) for q in data}
        tr,te=sets[source],sets[test]
        for k in tr['design']:
            # Holding-stage readouts and later time points use separate diagnostics.
            pred=out_of_group(tr,te,k,True)[:,:,0]
            error=pred[:,:4]-np.asarray(MASSES[:4])
            r2=1-np.square(error).mean()/np.var(MASSES[:4])
            dx=pred[:,3]-pred[:,0]
            order=np.where(dx>1e-5,1.,np.where(dx< -1e-5,0.,.5))
            lo,hi=signal_ci(order,te['clip'],reps=4000)
            h=dict(source=source,test=test,tick=t,feature=k,worlds=len(pred),R2=r2,
                   mae=np.abs(error).mean(),order=order.mean(),order_lo=lo,order_hi=hi,
                   avg5=pred[:,4].mean(),avg150=pred[:,5].mean())
            scores.append(h)
            if t==48:
                for c in CLIPS:
                    take=te['clip']==c
                    err=error[take]
                    detail.append(dict(clip=c,tick=t,feature=k,worlds=int(take.sum()),
                        R2=1-np.square(err).mean()/np.var(MASSES[:4]),
                        order=order[take].mean(),avg5=pred[take,4].mean(),avg150=pred[take,5].mean()))
            x=te['design'][k]
            # Normalized separability, with each feature set judged against its own
            # same-mass variance. Retain raw distances for zero-denominator cases.
            dist=np.mean((x[:,3]-x[:,0])**2)
            groups=te['clip']
            var=np.mean([np.mean(np.var(x[groups==c][:,[0,3]],axis=0)) for c in CLIPS if (groups==c).any()])
            distances.append(dict(tick=t,feature=k,rms_diff=np.sqrt(dist),rms_within=np.sqrt(var),
                ratio=np.sqrt(dist/var) if var>1e-16 else np.nan))
            if k=='obs':
                err_ref=error.copy();order_ref=order.copy()
            else:
                for name,signal in [('mae',np.abs(error).mean(1)-np.abs(err_ref).mean(1)),
                                    ('order',order-order_ref)]:
                    low,high=signal_ci(signal,te['clip'],reps=4000)
                    deltas.append(dict(tick=t,feature=k,metric=name,vs='obs',
                                      estimate=signal.mean(),lo=low,hi=high))
    for k,x in [('mass_time',scores),('mass_time_clips',detail),('mass_time_vs',deltas),
                ('mass_distances',distances)]:
        csv(out/(k+'.csv'),x)
    return pd.DataFrame(scores)


def history_set(root,src,data):
    s=forward(data)
    history=[]
    for j,m in enumerate(MASSES):
        z=npz(root/'runs'/key(src,m)/'history.npz')
        assert tuple(z['tick'])==DYN
        assert np.array_equal(z['window'],np.asarray(DYN)[:,None]+np.arange(-10,1))
        assert np.array_equal(z['valid'],z['tick'][:,None]<=data[j]['last'])
        assert np.isfinite(z['input72'][z['valid']]).all()
        if np.any(~z['valid']): assert np.isnan(z['input72'][~z['valid']]).all()
        h=z['input72'][s['mask']]
        assert np.array_equal(h[:,-1],s['obs'][:,j,91:])
        assert np.array_equal(z['age'][s['mask']][:,-1],s['age'][:,j])
        history.append(h)
    h=np.stack(history,axis=1)
    return enrich(s,h)


def enrich(s,h):
    obs=s['design']['obs_action']
    shp=obs.shape[:-1]
    pen=h[...,44:50]
    hist=h[...,:-1,:].reshape(*shp,-1)
    assert hist.shape[-1]==720
    v=np.arctanh(np.clip(pen[...,:3]*4.,-.999999,.999999))*.25
    # No measurement ages, drop masks, simulator states or labels are used in these histories.
    difference=np.concatenate([(v[...,-1,:]-v[...,-k-1,:])/(k*.02) for k in (1,2,4,8,10)],axis=-1)
    increments=np.diff(pen,axis=-2).reshape(*shp,-1)
    delta=h[...,-1:,:]-h[...,:-1,:]
    def combine(*x): return np.concatenate(x,axis=-1)
    s['design'].update(history=combine(obs,hist),history_diff=combine(obs,delta.reshape(*shp,-1)),
                       pen_deltas=combine(obs,increments),pen_speed=combine(obs,difference),
                       prior_motor=combine(obs,delta[...,:44].reshape(*shp,-1)),
                       oracle_linear=combine(obs,s['before'][...,51:54]))
    return s


def weight_ci(err,clip,world,reps=10000):
    """Cluster all states, time points and masses of one world together. Fixed diagnostic fit."""
    ix,rev=np.unique(world,return_inverse=True)
    num=np.bincount(rev,weights=err)
    den=np.bincount(rev)
    labels=np.empty(len(ix),int);labels[rev]=clip
    rng=np.random.default_rng(SPEC_SEED)
    a=np.zeros(reps);b=a.copy()
    for c in np.unique(labels):
        group=np.flatnonzero(labels==c)
        block=rng.choice(group,size=(reps,len(group)))
        a+=num[block].sum(1);b+=den[block].sum(1)
    return np.quantile(a/b,[.025,.975])


def deltas(df):
    ix=['clip','world','tick','mass']
    w=df.pivot(index=ix,columns='feature',values='squared_error').reset_index()
    out=[]
    for fld,mask in [('ID',w.mass.between(20,75)),('5g',w.mass==5),('150g',w.mass==150)]:
        q=w[mask]
        for k in [x for x in w.columns if x not in ix]:
            for ref in ('obs_action','static'):
                if k==ref: continue
                err=q[k]-q[ref]
                lo,hi=weight_ci(err.to_numpy(),q['clip'].to_numpy(),q.world.to_numpy(),reps=5000)
                out.append(dict(feature=k,reference=ref,subset=fld,n=len(q),worlds=q.world.nunique(),
                          mse_diff=err.mean(),lo=lo,hi=hi))
    return out


def linear_transport(s):
    # Rotate world linear velocity to the palm and project through one control tick.
    x,y,z,w=np.array(MOUNT[3:])/np.linalg.norm(MOUNT[3:])
    rot=np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+y*w)],
                  [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-x*w)],
                  [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    assert np.allclose(rot.T@rot,np.eye(3),atol=1e-6)
    return (s['before'][...,51:54]@rot)*20


def time_prediction(s,out):
    # Clips have nonoverlapping sets of worlds. Held-out clips always have unseen physical worlds.
    labels=s['clip']
    assert all(len(np.unique(labels[s['world']==w]))==1 for w in np.unique(s['world']))
    rows=[];details=[];preds=[]
    y=s['target']
    for k in ['static','inertial_oracle',*s['design']]:
        if k=='static': p=np.zeros_like(y)
        elif k=='inertial_oracle': p=linear_transport(s)
        else: p=out_of_group(s,s,k,True)
        err=((p-y)**2).sum(-1)
        keys=dict(split='held_clip_same_seed',feature=k)
        for subset,mask in [('ID',slice(0,4)),('5g',4),('150g',5)]:
            loss=err[:,mask]
            rows.append(dict(**keys,subset=subset,rmse=np.sqrt(loss.mean()),mean_norm=np.sqrt(loss).mean(),
                        transitions=loss.size,worlds=np.unique(s['world']).size,coverage=s['mask'].mean()))
            for c in CLIPS:
                part=loss[labels==c]
                if part.size:
                    details.append(dict(**keys,subset=subset,clip=c,rmse=np.sqrt(part.mean()),n=part.size))
        preds.append(pd.DataFrame(dict(**keys,clip=np.repeat(s['clip'],6),world=np.repeat(s['world'],6),
                      tick=np.repeat(s['tick'],6),mass=np.tile(MASSES,len(y)),squared_error=err.ravel())))
    df=pd.concat(preds,ignore_index=True)
    pairs=deltas(df)
    for name,q in [('history_scores',rows),('history_clips',details),('history_errors',df),('history_deltas',pairs)]:
        csv(out/(name+'.csv'),q)
    return pd.DataFrame(rows)


def analyze(root,out):
    model=Actor(root/'actor.npz')
    data={s:read_all(root,s) for s in [10131,10139]}
    mass_time(root,out,data,model)
    f=history_set(root,10131,data[10131])
    x=time_prediction(f,out)
    df=pd.read_csv(out/'forward_errors.csv')
    csv(out/'forward_deltas.csv',deltas(df[(df.source==10131)&(df.split=='held_clip')]))
    return x


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=ROOT)
    ap.add_argument('--out',type=Path,default=ROOT/'tables')
    a=ap.parse_args()
    analyze(a.data,a.out)

