"""Out-of-clip readout of frozen trajectories, pooled moments fitted on ID clips only.

Moment subtraction avoids repeatedly scanning all training examples for the ten fixed
folds. No simulator or learning library required. Nothing is passed back to control.
"""
from pathlib import Path
import argparse,gc
import numpy as np
import pandas as pd
from collect import npz,read,csv,quat_axis
from design import ROOT,CLIPS,LENS
from stats import SPEC_SEED
from readout import RHO,ridge
from floor_geometry import MOUNT

MASS=('mass20','base','mass55','mass75','mass5','mass150')
TEST=('diameter21','com50','delay3','pulse12')
JOBS=MASS+TEST
LAGS=(0,1,2,5,10)
H=(1,5,10)
LABELS=['ID','5g','150g','21mm','com50','60ms','pulse12']
MODELS=['static','reference_step','reference_future','true_velocity','obs_action',
        'hidden_action','diff_obs','diff_hidden','oracle_velocity']
Z=['mm','axis_chord']

def world_rotation():
    x,y,z,w=np.array(MOUNT[3:])/np.linalg.norm(MOUNT[3:])
    R=np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+y*w)],
                [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    assert np.linalg.norm(R@R.T-np.eye(3))<1e-6
    return R

def transport(axis,vel,h):
    dt=.02*h
    v=vel[:,:3]@world_rotation()
    w=vel[:,3:]@world_rotation()
    norm=np.linalg.norm(w,axis=-1,keepdims=True)
    k=w/np.maximum(1e-10,norm)
    d=np.sin(dt*norm)*np.cross(k,axis)+(1-np.cos(dt*norm))*np.cross(k,np.cross(k,axis))
    return np.column_stack((dt*1e3*v,d))

def field(pose):
    return np.concatenate((pose[...,:3]*1e3,quat_axis(pose[...,3:])),axis=-1)

SPARSE=np.array([68,98,148,248,398])
def anchors(n,extra=False):
    times=49+np.arange(10,max(LENS),10)
    if extra: times=np.union1d(times,SPARSE)
    j,k=np.where(times[:,None]<(np.repeat(LENS,n)+49))
    return times[j],k

def extract(r,store,a,n,idx):
    """Read a single history at every fixed anchor. The held-out future is separate."""
    with np.load(r/'C_trace.npz',allow_pickle=False) as z:
        t,w=idx
        reps=read(r/'meta.json')['per_clip']
        assert np.array_equal(z['world'],np.arange(10*reps).reshape(10,reps)[:,:n].ravel())
        last=z['last'][w]
        ok=t<=last
        store['remain'][a]=last-t+1
        for var,start,stop in [('obs',0,163),('action',163,185),('eff',185,207),('h3',207,335)]:
            x=z[var]
            for u,l in enumerate(LAGS):
                store['history'][a,:,u,start:stop]=x[t-l,w]
            assert np.isfinite(store['history'][a,ok,:,start:stop]).all()
            if var=='obs':
                previous=z['action']
                assert np.array_equal(previous[t[ok]-1,w[ok]],x[t[ok],w[ok],141:])
        before=z['before'][t,w]
        store['vel'][a]=before[:,51:]
        store['axis'][a]=quat_axis(before[:,47:51])
        begin=field(before[:,44:51])
        after=z['after']
        for j,h in enumerate(H):
            live=t+h-1<=last
            pen=after[np.minimum(t+h-1,len(after)-1),w,44:51]
            store['label'][a,j]=field(pen)-begin
            assert np.array_equal(np.isfinite(store['label'][a,j]).all(-1),live)
    ref=npz(r/'reference.npz')['pen_pose']
    if a==0:
        store['path']=field(ref)
        store['ref']=ref
    else:
        assert np.array_equal(store['ref'],ref)

def load(root,keys=JOBS,n=16,directories=None,extra=False,indices=None):
    idx=anchors(n,extra) if indices is None else indices
    t,w=idx
    shape=(len(keys),len(t))
    store=dict(history=np.empty((*shape,len(LAGS),335),'f'),remain=np.empty(shape,'i4'),
               label=np.empty((len(keys),len(H),len(t),6),'f'),axis=np.empty((*shape,3),'f'),
               vel=np.empty((*shape,6),'f'),n=n,t=t,w=w,keys=keys)
    for a,key in enumerate(keys):
        r=root/'runs'/('kin18119_'+key) if directories is None else directories[a]
        assert read(r/'meta.json')['traces']==n
        extract(r,store,a,n,idx)
    return store

def held_prediction(X,Y,train,groups,check=False):
    """Exact standardized ridge regression. Center on training data only in each fold."""
    d=X.shape[-1]; target=Y.shape[1]
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    ids=np.unique(groups)
    moments=np.empty((len(ids),d+target+1,d+target+1),'d')
    for j,c in enumerate(ids):
        ix=train&(groups==c)
        m=np.column_stack((X[ix].astype('d'),Y[ix],np.ones(ix.sum())))
        moments[j]=m.T@m
    total=moments.sum(axis=0)
    out=np.empty_like(Y,dtype='d')
    for j,c in enumerate(ids):
        apply=groups==c
        G=total-moments[j]
        n=G[-1,-1]; assert n>0
        mu=G[-1,:-1]/n
        centered=G[:-1,:-1]-n*np.outer(mu,mu)
        cov=centered[:d,:d].copy()
        sd2=np.maximum(np.diag(cov)/n,.01**2)
        cov.flat[::d+1]+=n*RHO*sd2
        coef=np.linalg.solve(cov,centered[:d,d:])
        out[apply]=(X[apply]-mu[:d])@coef+mu[d:]
        if check:
            fit=train&~apply
            direct=ridge(X[fit],Y[fit],X[apply],RHO)
            assert np.allclose(out[apply],direct,rtol=1e-5,atol=1e-7),np.abs(direct-out[apply]).max()
    return out

def diagnostics(store,j,model,subset,train,clips,target):
    a,b=subset
    h=H[j]
    vel=store['vel'][a,b]
    if model=='static':return np.zeros_like(target)
    if model=='true_velocity':return transport(store['axis'][a,b],vel,h)
    if model.startswith('reference'):
        t=store['t'][b]
        index=store['w'][b]//store['n']
        path=store['path']
        prev=path[t-1,index]
        if model=='reference_step':return h*(path[t,index]-prev)
        return path[t+h-1,index]-prev
    xx=store['history']
    if model.startswith('diff'):
        low,high=(0,207) if model=='diff_obs' else (163,335)
        d=high-low
        mat=np.empty((len(a),d*(len(LAGS)-1)),'f')
        ref=xx[a,b,0,low:high]
        for k in range(len(LAGS)-1):
            mat[:,k*d:k*d+d]=ref-xx[a,b,k+1,low:high]
    elif model=='hidden_action': mat=xx[a,b,0,163:]
    else:
        mat=xx[a,b,0,:207]
        if model=='oracle_velocity': mat=np.column_stack((mat,vel))
        else: assert model=='obs_action'
    return held_prediction(mat,target,train,clips)

def boot_matrix(n):
    rng=np.random.default_rng(SPEC_SEED)
    return np.concatenate([rng.multinomial(n,np.full(n,1/n),size=5000)
                  for _ in CLIPS],1).astype('f')

def report(store,out,subsets=LABELS):
    summary=[];detail=[];coverage=[];effects=[];folds=[]
    n=store['n'];total=len(store['t']);num=len(store['keys']);world_n=n*len(CLIPS)
    groups=np.array([0,0,0,0,*range(1,num-3)])
    assert len(groups)==num
    boot=boot_matrix(n)
    for j,h in enumerate(H):
        live=store['remain']>=h
        overlap=live.all(0)
        a,b=np.where(live)
        common=overlap[b]
        w=store['w'][b]
        clip=np.asarray(CLIPS)[w//n]
        y=store['label'][a,j,b]
        train=a<4
        base=dict(steps=h,ms=h*20)
        for c in CLIPS:
            folds.append(dict(**base,exclude=c,fit=int((train&(clip!=c)).sum()),test=int((clip==c).sum()),
                test_common=int(((clip==c)&common).sum())))
        # Loss is the squared Euclidean norm across three coordinates.
        loss=np.empty((len(y),len(MODELS),2),'f')
        for k,m in enumerate(MODELS):
            pred=diagnostics(store,j,m,(a,b),train,clip,y)
            assert pred.shape==y.shape and np.isfinite(pred).all()
            loss[:,k,:]=np.square((pred-y).reshape(-1,2,3)).sum(-1)
        fields=dict(condition=a,world=w.astype('i2'),clip=clip.astype('i1'),
                    tick=store['t'][b].astype('i2'),common=common,loss=loss,
                    models=MODELS,metrics=Z,keys=store['keys'])
        np.savez_compressed(out/('temporal_%03dms.npz'%(h*20)),**fields)
        for part,use in [('common',common),('individual',np.ones(len(w),bool))]:
            for i,label in enumerate(subsets[:groups.max()+1]):
                take=use&(groups[a]==i)
                if not take.any(): continue
                denom=int((groups==i).sum()*total)
                hdr=dict(**base,scope=part,domain=label,n=int(take.sum()),
                         slots=denom,worlds=int(np.unique(w[take]).size),coverage=take.sum()/denom)
                coverage.append(hdr)
                count=np.bincount(w[take],minlength=world_n)
                s=np.zeros((world_n,len(MODELS),2),'d')
                np.add.at(s,w[take],loss[take])
                total_loss=s.sum(0)
                mu=total_loss/count.sum()
                draw=(boot@s.reshape(world_n,-1))/(boot@count)[:,None]
                draw=draw.reshape(len(draw),len(MODELS),2)
                for k,m in enumerate(MODELS):
                    for q,metric in enumerate(Z):
                        h2=dict(**hdr,feature=m,metric=metric)
                        lo,hi=np.sqrt(np.quantile(draw[:,k,q],[.025,.975]))
                        summary.append(dict(**h2,rmse=np.sqrt(mu[k,q]),lo=lo,hi=hi))
                        for u in ('static','reference_step','obs_action','diff_obs','hidden_action'):
                            if m==u: continue
                            r=MODELS.index(u); l0,h0=np.quantile(draw[:,k,q]-draw[:,r,q],[.025,.975])
                            effects.append(dict(**h2,vs=u,diff_mse=mu[k,q]-mu[r,q],lo=l0,hi=h0))
                        for z,c in enumerate(CLIPS):
                            sl=slice(z*n,(z+1)*n); nn=count[sl].sum()
                            if not nn: continue
                            detail.append(dict(clip=c,steps=h,ms=h*20,scope=part,domain=label,feature=m,
                              metric=metric,n=int(nn),rmse=np.sqrt(s[sl,k,q].sum()/nn)))
        print('Temporal',h,len(y),'common',int(common.sum()),flush=True)
    for k,table in [('scores',summary),('clips',detail),('effects',effects),('coverage',coverage),('folds',folds)]:
        csv(out/('temporal_'+k+'.csv'),table)
    return pd.DataFrame(summary)

def test_math():
    rng=np.random.default_rng(222)
    for scale in (1.,.001):
        x=rng.normal(size=(160,15))*scale;x[:,2]=1;x[:,3]+=3.
        y=rng.normal(size=(160,6))
        pred=held_prediction(x,y,np.arange(len(y))%2==1,np.arange(len(y))//16,check=True)
        assert np.isfinite(pred).all()
    w=np.array([[0.,0.,np.pi*25]])
    vel=np.array([[.05,0.,0.]])
    y=transport(np.array([[1.,0.,0.]]),np.column_stack((vel,w))@np.kron(np.eye(2),world_rotation().T),1)
    assert np.allclose(y,[[1.,0.,0.,-1.,1.,0.]],atol=1e-6),y

def run(root,out):
    test_math()
    s=load(root)
    return report(s,out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'tables')
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test: test_math()
    else:
        a.out.mkdir(exist_ok=True,parents=True)
        run(a.data,a.out)

