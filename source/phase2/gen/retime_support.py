"""Deterministic phase coordinate, interpolation and audit. No simulator dependency."""
import numpy as np
from design import LENS,CLIPS
from pathlib import Path

LEVELS=(.15,-.15,.4,-.4,.75,-.75)
def phase(n,strength):
    """Endpoints fixed, duration fixed, smooth clock speed 1+a*sin(2*pi*u)."""
    t=np.arange(n,dtype=np.float64)
    u=np.maximum(0.,np.minimum(1.,(t-1)/(n-3)))
    x=t+strength*(n-3)/(2*np.pi)*(1-np.cos(2*np.pi*u))
    assert np.allclose(x[[0,1,-2,-1]],t[[0,1,-2,-1]])
    assert np.diff(x).min()>0 and np.max(abs(np.diff(x)-1))<=abs(strength)+1e-8
    return x

def remap(x,t,orientation=False):
    n=len(x);assert len(t)==n
    i=np.floor(t).astype(int);k=(i+1).clip(max=n-1)
    f=(t-i).reshape((-1,)+(1,)*(x.ndim-1))
    a=x[i].astype('d');b=x[k].astype('d')
    if orientation:
        assert a.ndim==2 and a.shape[-1]==4
        b*=np.where((a*b).sum(1)<0,-1.,1.)[:,None]
    out=a+(b-a)*f
    if orientation: out=out/np.linalg.norm(out,axis=1,keepdims=True)
    out[f[:,0]==0]=a[f[:,0]==0]
    return out.astype(x.dtype)

def replay(tape,strength):
    return np.concatenate([tape[:49],remap(tape[49:],phase(len(tape)-49,strength))])

def tag(x): return ('clockP' if x>0 else 'clockN')+str(int(round(100*abs(x))))+'_'

def validate(directory,tapes,actual):
    from collect import npz,read,sha
    base=npz(directory.parent/'s10021_base'/'reference.npz')
    meta=read(directory/'clock.json')
    assert meta['source']==sha(Path(__file__).with_name('retime.py'))
    assert meta['math']==sha(Path(__file__))
    a=meta['strength']
    assert a in LEVELS and directory.name.startswith(tag(a))
    assert meta['T_target_raw_error']==0 and meta['T_effective_error']<1e-6
    for (j,l),tape in zip(enumerate(LENS),tapes):
        old=base['pen_pose'][49:l+49,j]
        p=phase(l,a)
        pt=actual['pen_pose'][49:l+49,j]
        assert np.array_equal(pt[:,:3],remap(old[:,:3],p))
        assert np.array_equal(pt[:,3:],remap(old[:,3:],p,True))
        cmd=actual['command'][:l+49,j]
        assert np.array_equal(cmd[:,:22],replay(tape['ref'],a))
        assert np.array_equal(cmd[:51],base['command'][:51,j])
        assert np.array_equal(cmd[-2:],base['command'][l+47:l+49,j])
    return a

