"""Offline frozen network checks and loading helpers with no torch dependency."""
from pathlib import Path
import numpy as np
from collect import npz,read,digest,ACTOR_SHA


class Actor:
    def __init__(self,path):
        w=npz(path)
        keys=['norm.mean','norm.var','norm.count']+[f'net.{i}.{p}' for i in (0,2,4,6) for p in ('weight','bias')]
        assert digest(*[w[k] for k in keys])==ACTOR_SHA
        self.mu=w['norm.mean']
        self.std=np.sqrt(w['norm.var']+1e-4)
        self.layers=[(w[f'net.{i}.weight'].T,w[f'net.{i}.bias']) for i in (0,2,4,6)]

    def __call__(self,x):
        assert x.shape[-1]==163
        x=(x.astype('f')-self.mu)/self.std
        v={'input':x}
        for i,(wt,bias) in enumerate(self.layers):
            x=x@wt+bias
            if i<3:
                m=x<0
                x[m]=np.expm1(x[m])
                v['h'+str(i+1)]=x
            else: v['action']=np.tanh(x)
        return v


def stroke(directory,arm,clip,row=0):
    """Get one complete, preselected path. row indexes within the stored traces for that clip."""
    directory=Path(directory)
    m=read(directory/'meta.json')
    z=npz(directory/(arm+'_trace.npz'))
    idx=m['clips'].index('clip_%03d'%int(clip))
    world=idx*m['per_clip']+row
    j=int(np.flatnonzero(z['world']==world)[0])
    steps=int(z['last'][j])+1
    hidden=z['hidden_ticks']
    out={k:(v[:(hidden<steps).sum(),j] if k in ('h1','h2') else v[:steps,j])
         for k,v in z.items() if k not in ('world','last','hidden_ticks')}
    out['hidden_ticks']=hidden[hidden<steps]
    out['world']=world
    out['frame']=np.arange(steps)-49
    out['physical']={k:v[world] for k,v in npz(directory/'worlds.npz').items()}
    out['outcome']={k:v[world] for k,v in npz(directory/(arm+'_trials.npz')).items()}
    out['reference']=npz(directory/'reference.npz')['pen_pose'][:steps,idx]
    return out


def snapshots(path):
    """Load C's sparse all-world samples. Rebuild 163-vector without copying repeated reference rows on disk."""
    path=Path(path)
    z=npz(path/'probe.npz')
    ref=npz(path/'reference.npz')['command'][z['tick']]
    meta=read(path/'meta.json')
    z['obs']=np.concatenate([np.repeat(ref,meta['per_clip'],axis=1),z['input72']],axis=-1)
    z['obs'][~z['valid']]=np.nan
    return z


def compare(frozen,obs,action,hidden,block=2048):
    actual={}
    for name,x in hidden.items():
        assert np.all(np.isfinite(x)) and x.dtype==np.float16
        actual[name]=x
    metric={'max_raw':0.,'max_normed':0.,'n':len(obs)}
    for i in range(0,len(obs),block):
        sl=slice(i,i+block)
        p=frozen(obs[sl])
        metric['max_raw']=max(metric['max_raw'],float(np.abs(action[sl]-p['action']).max()))
        for name,x in actual.items():
            diff=np.abs(x[sl].astype('f')-p[name])
            # float16 quantization depends on magnitude, use a scale-aware bound.
            rel=float(np.max(diff/(np.abs(p[name])+1.)))
            metric['max_normed']=max(metric['max_normed'],rel)
    assert metric['max_raw']<3e-5 and metric['max_normed']<7e-4,metric
    return metric


def check_net(path,frozen):
    path=Path(path)
    items=[]
    if (path/'C_trace.npz').is_file():
        z=npz(path/'C_trace.npz')
        good=np.arange(len(z['obs']))[:,None]<=z['last']
        items.append(dict(job=path.name,part='trace',**compare(frozen,z['obs'][good],z['action'][good],
                                                               {'h3':z['h3'][good]})))
        rows=z['hidden_ticks']; keep=good[rows]
        items.append(dict(job=path.name,part='h12',**compare(frozen,z['obs'][rows][keep],
                    z['action'][rows][keep],{k:z[k][keep] for k in ('h1','h2')})))
        prev=z['obs'][1:,:,-22:][good[1:]]
        assert np.allclose(prev,z['action'][:-1][good[1:]],atol=1e-6)
    if (path/'probe.npz').is_file():
        z=snapshots(path)
        ok=z['valid']
        assert np.array_equal(ok,z['tick'][:,None]<=z['last'])
        assert np.array_equal(np.isfinite(z['obs']).all(-1),ok)
        items.append(dict(job=path.name,part='snapshots',**compare(frozen,z['obs'][ok],z['raw'][ok],
                                                                    {'h3':z['h3'][ok]})))
    return items

