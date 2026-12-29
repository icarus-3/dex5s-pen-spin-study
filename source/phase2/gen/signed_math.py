"""Independent speed series at a fixed directional branch."""
import numpy as np
from retime_support import remap
import turn_math
SPEEDS=(1.,-1.,-.5,.5,-.25,.25,0.)
def code(v):
    assert v in SPEEDS
    return 'pace'+('N' if v<0 else 'P')+str(round(abs(v)*100))+'_'
def phase(n,v):
    assert v in SPEEDS
    f=turn_math.phase(n,1)
    k=n//2
    f[k:]=k+v*(f[k:]-k)
    assert f.min()>=0 and f.max()<=n-1
    if abs(v)==1:
        assert np.allclose(f,turn_math.phase(n,int(v)),rtol=0,atol=1e-12)
        return turn_math.phase(n,int(v))
    return f
def replay(tape,v):
    return np.concatenate([tape[:49],remap(tape[49:],phase(len(tape)-49,v))])
def validate(directory,tapes,actual):
    from collect import read,sha,npz
    from design import ROOT,LENS
    doc=read(directory/'pace.json')
    v=doc['speed']
    for key in ('retime','retime_support','turn_math','signed_speed','signed_math'):
        assert sha(ROOT/('gen/'+key+'.py'))==doc[key]
    assert directory.name==code(v)+'19061_base'
    base=npz(directory.parent/'s10021_base/reference.npz')
    assert doc['contacts']
    for j,l in enumerate(LENS):
        ix=phase(l,v)
        old=base['pen_pose'][49:49+l,j]
        assert np.array_equal(actual['pen_pose'][49:l+49,j,:3],remap(old[:,:3],ix))
        assert np.array_equal(actual['pen_pose'][49:l+49,j,3:],remap(old[:,3:],ix,True))
        assert np.array_equal(actual['command'][:l+49,j,:22],replay(tapes[j]['ref'],v))
        assert np.array_equal(base['command'][:51,j],actual['command'][:51,j])
    return v
