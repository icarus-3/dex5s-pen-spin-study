"""Linear *diagnostics* for a frozen actor. No dependency on training runtime, CUDA or PyTorch."""
import argparse,os
from pathlib import Path
import numpy as np
import pandas as pd
from design import ROOT,CLIPS
from features import Actor,snapshots
from collect import csv,write,read
from stats import signal_ci

MASSES=(20,35,55,75,5,150)
ID_COUNT=4
HISTORY=(36,40,44,48)
DYN=(68,98,148,248,398)
RHO=.01
SEED=123976


def key(seed,m):
    return f's{seed}_'+('base' if m==35 else f'mass{m:g}'.replace('.','p'))


def read_all(root,seed,masses=MASSES):
    data=[]
    for m in masses:
        path=root/'runs'/key(seed,m)
        info=read(path/'meta.json')
        assert info['seed']==seed and info['point']['mass']==m and info['probe']
        assert info['background']=='nominal'
        z=snapshots(path)
        if data:
            assert np.array_equal(data[0]['tick'],z['tick'])
            assert data[0]['valid'].shape==z['valid'].shape
            assert abs(data[0]['obs'][0]-z['obs'][0]).max()<2e-5
            assert abs(data[0]['raw'][0]-z['raw'][0]).max()<3e-5
        data.append(z)
    return data


def section(data,ticks):
    ids=[int(np.flatnonzero(data[0]['tick']==t)[0]) for t in ticks]
    n=data[0]['obs'].shape[1]
    mask=np.stack([z['valid'][ids] for z in data]).all(0)
    ti,wi=np.where(mask)
    t=np.asarray(ticks)[ti]
    c=np.repeat(CLIPS,n//10)[wi]
    arrays={k:np.stack([z[k][ids][mask] for z in data],axis=1) for k in
            ('obs','raw','eff','before','after','contact','age','h3')}
    return dict(**arrays,world=wi,tick=t,clip=c,mask=mask)


def network_features(x,model,history=False,extra=True):
    obs=x['obs'];a=model(obs)
    # Use reconstructed FP32 hidden states. The recorded FP16 features are separately audited.
    assert abs(a['action']-x['raw']).max()<3e-5
    assert np.max(abs(a['h3']-x['h3'])/(abs(a['h3'])+1))<7e-4
    u=a['input']
    z=dict(obs=u,h3=a['h3'],action=x['raw'])
    if extra:
        z.update(ref=u[...,:91],joint=u[...,91:135],vision=u[...,135:141],prev=u[...,141:],
                 h1=a['h1'],h2=a['h2'],truth=x['before'])
    if history:
        # All worlds alive at tick 48 necessarily have previous snapshots too.
        assert 48 in x['tick']
    return z


def with_history(data,bundle,model):
    n=bundle['world']
    out=[]
    for t in HISTORY:
        j=int(np.flatnonzero(data[0]['tick']==t)[0])
        a=np.stack([z['obs'][j,n] for z in data],axis=1)
        assert np.isfinite(a).all()
        out.append(((a-model.mu)/model.std)[...,91:])
    return np.concatenate([((bundle['obs']-model.mu)/model.std)[...,:91]]+out,axis=-1)


def get_design(data,model,t,add=True):
    sec=section(data,[t])
    z=network_features(sec,model,extra=add)
    if t==48: z['history']=with_history(data,sec,model)
    reps=len(sec['world'])
    y=np.broadcast_to(np.asarray(MASSES,dtype=float)[None,:,None],(reps,len(MASSES),1))
    sec.update(design=z,target=y)
    return sec


def forward(data):
    sec=section(data,DYN)
    y=1000*(sec['after'][...,44:47]-sec['before'][...,44:47])
    u=np.concatenate([sec['raw'],sec['eff']],axis=-1)
    x=sec['obs']
    mass=np.broadcast_to(np.asarray(MASSES,dtype='f')[None,:,None],(len(x),len(MASSES),1))
    vel=sec['before'][...,51:57] # true root linear and angular velocity in world coordinates
    h=sec['h3'].astype('f')
    obs=np.concatenate([x,u],axis=-1)
    z=dict(obs_action=obs,hidden_action=np.concatenate([h,u],axis=-1),
           both=np.concatenate([obs,h],axis=-1),oracle_mass=np.concatenate([obs,mass],axis=-1),
           oracle_velocity=np.concatenate([obs,vel],axis=-1))
    sec.update(design=z,target=y)
    return sec


def ridge(x,y,test,rho):
    x=x.astype('d'); y=y.astype('d'); test=test.astype('d')
    mu=x.mean(axis=0); sd=x.std(axis=0).clip(min=.01)
    x=(x-mu)/sd; test=(test-mu)/sd
    y0=y.mean(axis=0); y=y-y0
    gram=x.T@x
    gram.flat[::gram.shape[0]+1]+=rho*len(x)
    coef=np.linalg.solve(gram,x.T@y)
    return test@coef+y0


def out_of_group(train,test,k,holdout=True,rho=RHO,permuted=False):
    """One predictor per test clip, using only the other seed and (optionally) the other nine clips."""
    x=train['design'][k][:,:ID_COUNT]
    y=train['target'][:,:ID_COUNT]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    if permuted:
        rng=np.random.default_rng(SEED)
        y=np.take_along_axis(y,np.argsort(rng.random(y.shape),axis=1),axis=1)
    xt=test['design'][k]
    assert xt.shape[-1]==x.shape[-1]
    predictions=np.full(test['target'].shape,np.nan)
    for c in (CLIPS if holdout else (None,)):
        use=(train['clip']!=c) if c else np.ones(len(x),bool)
        apply=(test['clip']==c) if c else np.ones(len(xt),bool)
        if not apply.any(): continue
        p=ridge(x[use].reshape(-1,x.shape[-1]),y[use].reshape(-1,y.shape[-1]),
                xt[apply].reshape(-1,xt.shape[-1]),rho)
        predictions[apply]=p.reshape(-1,len(MASSES),y.shape[-1])
    assert np.isfinite(predictions).all()
    return predictions


def mass_summary(pred,bundle):
    """Readout quality on absolute mass, magnitude within the same world, and ordering."""
    error=pred[:,:4]-np.asarray(MASSES[:4],dtype='d')
    sst=np.var(MASSES[:4])
    delta=pred[:,3]-pred[:,0]
    a=1-(error**2).mean(axis=1)/sst
    lo,hi=signal_ci(a,bundle['clip'])
    y=np.asarray(MASSES[:4],dtype='d'); y-=y.mean()
    slope=((pred[:,:4]-pred[:,:4].mean(axis=1,keepdims=True))*y[None]).mean()/sst
    return dict(n_world=len(pred),n_id=error.size,R2=a.mean(),lo=lo,hi=hi,
                mae=np.abs(error).mean(),rmse=np.sqrt((error**2).mean()),
                within_slope=slope,order=np.where(delta>1e-5,1.,np.where(delta< -1e-5,0.,.5)).mean(),
                avg_5=pred[:,4].mean(),avg_150=pred[:,5].mean(),
                mae_5=np.abs(pred[:,4]-5).mean(),mae_150=np.abs(pred[:,5]-150).mean(),
                **{f'avg_{m}':pred[:,j].mean() for j,m in enumerate(MASSES[:4])})


def assess_mass(train,test,train_seed,test_seed,holdout,rho=RHO,neg=False):
    scores=[];rows=[];effects=[]
    predictions={}
    for k in train['design']:
        if rho!=RHO and k not in ('obs','h3','history','action'): continue
        if neg and k not in ('obs','h3','history'): continue
        p=out_of_group(train,test,k,holdout,rho,neg)[:,:,0]
        keys=dict(source=train_seed,test=test_seed,tick=int(test['tick'][0]),
                  split='held_clip' if holdout else 'seen_clip',rho=rho,permuted=neg)
        scores.append(dict(**keys,feature=k,**mass_summary(p,test)))
        predictions[k]=p
        if rho==RHO and not neg:
            rows.append(pd.DataFrame(dict(**keys,feature=k,clip=np.repeat(test['clip'],len(MASSES)),
                        world=np.repeat(test['world'],len(MASSES)),mass=np.tile(MASSES,len(p)),pred=p.ravel())))
    if rho==RHO and not neg and int(test['tick'][0])==48:
        y=np.asarray(MASSES,dtype='d')
        for k,l in (('history','obs'),('h3','obs'),('h1','obs'),('action','h3'),('joint','vision')):
            if not {k,l}<=predictions.keys(): continue
            e1=predictions[k]-y; e2=predictions[l]-y
            for sub,dx in [('R2_ID',(e2[:,:4]**2-e1[:,:4]**2).mean(1)/np.var(y[:4])),
                           ('MAE_ID',np.abs(e1[:,:4]).mean(1)-np.abs(e2[:,:4]).mean(1)),
                           ('MAE_150',np.abs(e1[:,5])-np.abs(e2[:,5]))]:
                lo,hi=signal_ci(dx,test['clip'])
                effects.append(dict(**keys,contrast=k+'-'+l,metric=sub,estimate=dx.mean(),lo=lo,hi=hi))
    return scores,rows,effects


def learn_forward(train,test,train_seed,test_seed,holdout=True):
    scores=[];preds=[]
    y=test['target']
    for k in ['static',*train['design']]:
        p=np.zeros_like(y) if k=='static' else out_of_group(train,test,k,holdout)
        err=((p-y)**2).sum(axis=-1)
        keys=dict(source=train_seed,test=test_seed,split='held_clip' if holdout else 'seen_clip',feature=k)
        for subset,mask in [('ID',slice(0,4)),('5g',4),('150g',5)]:
            s=err[:,mask]
            scores.append(dict(**keys,subset=subset,rmse=float(np.sqrt(s.mean())),
                mean_norm=float(np.sqrt(s).mean()),n_transition=s.size,n_world=np.unique(test['world']).size,
                coverage=test['mask'].mean()))
        preds.append(pd.DataFrame(dict(**keys,clip=np.repeat(test['clip'],len(MASSES)),
                     world=np.repeat(test['world'],len(MASSES)),tick=np.repeat(test['tick'],len(MASSES)),
                     mass=np.tile(MASSES,len(y)),squared_error=err.ravel())))
    return scores,preds

def report(root,out,seed0=10131,seed1=10139):
    model=Actor(root/'actor.npz')
    data={q:read_all(root,q) for q in [seed0,seed1]}
    scores=[];rows=[];effects=[];preds=[];fscores=[];coverage=[]
    for seed,dataset in data.items():
        for j,t in enumerate(dataset[0]['tick']):
            mask=np.stack([v['valid'][j] for v in dataset])
            coverage.append(dict(seed=seed,tick=t,total=mask.shape[1],eligible=int(mask.all(0).sum()),
                                **{f'n_{m}g':int(v.sum()) for m,v in zip(MASSES,mask)}))
    for t in (0,48):
        sets={q:get_design(data[q],model,t,add=t!=0) for q in data}
        for a,b in ((seed0,seed1),(seed1,seed0)):
            for hold in ([True,False] if t else [True]):
                settings=[(RHO,False)]
                if hold and t==48 and a==seed0: settings+=[(.001,False),(.1,False),(RHO,True)]
                for alpha,neg in settings:
                    measures,frames,deltas=assess_mass(sets[a],sets[b],a,b,hold,alpha,neg)
                    scores.extend(measures);rows.extend(frames);effects.extend(deltas)
    f={q:forward(data[q]) for q in data}
    for a,b in ((seed0,seed1),(seed1,seed0)):
        for hold in (True,False):
            measures,frames=learn_forward(f[a],f[b],a,b,hold)
            fscores.extend(measures);preds.extend(frames)
    csv(out/'mass_readout.csv',scores)
    csv(out/'mass_readout_contrasts.csv',effects)
    csv(out/'mass_predictions.csv',pd.concat(rows,ignore_index=True))
    csv(out/'forward_scores.csv',fscores)
    csv(out/'forward_errors.csv',pd.concat(preds,ignore_index=True))
    csv(out/'readout_coverage.csv',coverage)
    print('Readout checks',len(scores),len(fscores))
    return pd.DataFrame(scores),pd.DataFrame(fscores)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'tables')
    a=p.parse_args()
    report(a.data,a.out)
