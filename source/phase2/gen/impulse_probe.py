"""Offline decoding of random impulse direction and the resulting movement.

Evaluation is on 12x pulses in one held-out motion. At each prespecified offset,
each trajectory is featurized separately and causally. A second sensor is not
provided at inference. Training uses the other nine motions only.
"""
from pathlib import Path
import argparse
import itertools
import numpy as np
from design import ROOT,CLIPS
from collect import csv,npz,read
import temporal as tm
from features import Actor

OFFSETS=np.array([-1,0,1,2,3,5,10,15,20,30])
SCENES=['base','pulse1p5','pulse6','pulse12']
STRENGTH=['base','base2','1.5','6','12']
FIELDS=['obs','hidden','action','diff_obs','diff_hidden','diff_hand','diff_q','diff_dq',
        'diff_pen','diff_prev','diff_action','velocity']
PAIRS=[('diff_hidden','diff_obs'),('diff_dq','diff_hand'),('diff_obs','obs'),('diff_hidden','hidden'),
       ('diff_hand','diff_pen'),('velocity','diff_dq')]

def make_features(X,V):
    now=X[:,:,0]; change=X[:,:,0]-X[:,:,1]
    assert np.isfinite(X).all()
    return dict(obs=now[:,:,:163],hidden=now[:,:,207:],action=now[:,:,163:185],
        diff_obs=change[:,:,:163],diff_hidden=change[:,:,207:],diff_hand=change[:,:,91:135],
        diff_q=change[:,:,91:113],diff_dq=change[:,:,113:135],diff_pen=change[:,:,135:141],
        diff_prev=change[:,:,141:163],diff_action=change[:,:,163:185],velocity=V)

def collect(root):
    paths=[root/'runs'/('echo18541_'+name) for name in SCENES]
    p=npz(paths[3]/'pulse.npz')
    for k in (1,2):
        q=npz(paths[k]/'pulse.npz')
        for tag in ('direction','onset_tick','onset_frame','quarter','width','mass_kg'):
            assert np.array_equal(p[tag],q[tag])
    size=len(p['onset_tick']); n=size//len(CLIPS)
    assert n==64
    times=(p['onset_tick']+OFFSETS[:,None])
    ix=(np.r_[times.ravel(),(times-10).ravel()],np.tile(np.arange(size),2*len(OFFSETS)))
    store=tm.load(root,keys=SCENES,directories=paths,n=n,indices=ix)
    store['direction']=p['direction']
    store['onset']=p['onset_tick']
    return store

def solve(x,y,clips,fit_id):
    """Return predicted extra motion. Separate fits without pulses see matched counts."""
    size=len(clips)
    ids=[[0],[0,4],[0,1],[0,2],[0,3]][fit_id]
    use=ids+[0,3]
    ins=np.concatenate(x[use])
    lab=np.concatenate(y[use])
    train=np.arange(len(ins))<len(ids)*size
    z=tm.held_prediction(ins,lab,train,np.tile(clips,len(use)))
    return z[-size:]-z[-2*size:-size]

def direction(x,unit,clips,train):
    take=np.concatenate([x[train],x[3]])
    lab=np.tile(unit,(2,1))
    return tm.held_prediction(take,lab,np.arange(len(take))<len(unit),np.tile(clips,2))[-len(unit):]

def attribution(x,actor,coeff=180/np.pi*.15):
    """Exact 4-input Shapley decomposition of a *single-step* action difference.
    Reference channels are unchanged. The running filter state is held fixed."""
    ref,live=x[0,:,0,:163],x[3,:,0,:163]
    assert np.array_equal(ref[:,:91],live[:,:91])
    cols=[(91,113),(113,135),(135,141),(141,163)]
    f={}
    for mask in range(16):
        a=ref.copy()
        for j,(l,r) in enumerate(cols):
            if mask&(1<<j):a[:,l:r]=live[:,l:r]
        f[mask]=actor(a)['action'].astype('d')
    assert np.max(abs(f[0]-x[0,:,0,163:185]))<3e-5
    assert np.max(abs(f[15]-x[3,:,0,163:185]))<3e-5
    phis=[]
    for j in range(4):
        phi=np.zeros_like(f[0])
        for m in range(16):
            if not (m&(1<<j)):
                wt=1./[4,12,12,4][m.bit_count()]
                phi+=wt*(f[m|(1<<j)]-f[m])
        phis.append(phi*coeff)
    total=coeff*(f[15]-f[0])
    assert np.max(abs(total-np.sum(phis,0)))<1e-9
    return np.stack([*phis,total],axis=1)

def bootstrap(clips):
    gen=np.random.default_rng(18541)
    z=[]
    for c in CLIPS:
        n=(clips==c).sum(); assert n>0
        z.append(gen.multinomial(n,np.full(n,1/n),size=5000))
    assert np.all(np.diff(clips)>=0)
    return np.column_stack(z).astype('d')

def summarize_losses(values,live,clips,step,labels,rows,effects,details):
    # Columns [n_world, n_features, n_fit]. Baseline is always the true zero-prediction error.
    b=bootstrap(clips)
    for kind,y in values.items():
        base=y[:,0,0]
        assert np.all(base>0) or base.sum()>0
        data=y[:,1:]
        h=dict(ms=step*20,metric=kind,n=len(clips))
        total=base.sum()
        avg=1-data.sum(0)/total
        res=(1-(b@data.reshape(len(clips),-1))/(b@base[:,None])).reshape(len(b),*data.shape[1:])
        for i,f in enumerate(FIELDS):
            for a,label in enumerate(labels[kind]):
                g=dict(**h,feature=f,fit=label)
                lo,hi=np.quantile(res[:,i,a],[.025,.975])
                rows.append(dict(**g,baseline_rms=np.sqrt(total/len(clips)),rmse=np.sqrt(data[:,i,a].mean()),
                        skill=avg[i,a],lo=lo,hi=hi))
                for clip in CLIPS:
                    keep=clips==clip
                    details.append(dict(**g,clip=clip,n_clip=int(keep.sum()),
                              skill=1-data[keep,i,a].sum()/base[keep].sum()))
                compare=[(r,a) for q,r in PAIRS if q==f]
                if kind=='center' and label in ('1.5','6','12'):
                    compare+=[(f,0),(f,1)]
                if label=='12':compare.append((f,labels[kind].index('6')))
                for other,r in compare:
                    j=FIELDS.index(other)
                    lo,hi=np.quantile(res[:,i,a]-res[:,j,r],[.025,.975])
                    effects.append(dict(**g,vs=other,vs_fit=labels[kind][r],gain=avg[i,a]-avg[j,r],lo=lo,hi=hi))

def run(root,out):
    store=collect(root)
    size=store['n']*len(CLIPS)
    y=store['label'][:,0,:,:3]
    fitter=Actor(root/'actor.npz')
    labels={'direction':STRENGTH[2:],'center':STRENGTH}
    rows=[];details=[];deltas=[];props=[];support=[]
    for i,step in enumerate(OFFSETS):
        idx=i*size+np.arange(size)
        earlier=idx+len(OFFSETS)*size
        live=(store['remain'][:,idx]>=1).all(0)
        assert (store['remain'][0,earlier[live]]>=1).all()
        t=idx[live]
        ix=earlier[live]
        clips=np.repeat(CLIPS,store['n'])[live]
        for c in CLIPS:
            support.append(dict(step=step,ms=step*20,clip=c,n=int((clips==c).sum()),total=store['n']))
        def x5(a):return np.concatenate([a[:,t],a[:1,ix]],axis=0)
        X=x5(store['history'])
        feats=make_features(X,x5(store['vel']))
        lab=x5(y); unit=store['direction'][live]
        target=lab[3]-lab[0]
        loss={}
        for kind,truth in [('direction',unit),('center',target)]:
            v=np.empty((len(t),len(FIELDS)+1,len(labels[kind])),'f')
            v[:,0]=np.sum(np.square(truth),axis=1,keepdims=True)
            for k,f in enumerate(FIELDS):
                xs=feats[f]
                for j in range(len(labels[kind])):
                    pred=solve(xs,lab,clips,j) if kind=='center' else direction(xs,unit,clips,j+1)
                    v[:,k+1,j]=np.sum(np.square(pred-truth),axis=1)
            assert np.isfinite(v).all()
            loss[kind]=v
        summarize_losses(loss,live,clips,step,labels,rows,deltas,details)
        diff=attribution(X,fitter)
        rms=np.sqrt(np.mean(np.square(diff),axis=2))
        for j,name in enumerate(['q','dq','pen','previous','total']):
            props.append(dict(ms=step*20,channel=name,n=len(t),median_deg=np.median(rms[:,j]),
                       p90_deg=np.quantile(rms[:,j],.9),mean_deg=rms[:,j].mean()))
        np.savez_compressed(out/f'impulse_{int(step*20):+04d}ms.npz',direction=loss['direction'],center=loss['center'],
            features=['zero',*FIELDS],world=np.flatnonzero(live),direction_fit=labels['direction'],center_fit=labels['center'],
            attribution_deg=diff.astype('f'),channels=['q','dq','pen','previous','total'])
        print('Event sample',20*step,'ms',len(t),flush=True)
    for suffix,z in [('scores',rows),('effects',deltas),('clips',details),('channels',props),('support',support)]:
        csv(out/('impulse_'+suffix+'.csv'),z)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=ROOT/'tables')
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    run(a.data,a.out)

