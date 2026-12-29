"""Common-prefix temporal order change. Reuse the validated reference and action interpolation."""
import numpy as np
from retime_support import remap

HALF_SPAN=25
def phase(n,sign):
    assert sign in (-1,1)
    k=n//2
    u=np.arange(n,dtype='d')-k
    r=abs(u)/HALF_SPAN
    d=np.where(r>1,abs(u),HALF_SPAN*(2-r)*r*r)
    ret=k+np.where(u<=0,-d,sign*d)
    assert ret.min()>=0 and ret.max()<=n-1 and ret[k]==k
    assert np.all(np.diff(ret[:k+1])>0) and (np.diff(ret[k:])*sign>0).all()
    return ret
def replay(tape,sign):
    return np.concatenate((tape[:49],remap(tape[49:],phase(len(tape)-49,sign))))
def code(s):
    assert s in (-1,1)
    return 'turnContinue_' if s==1 else 'turnReverse_'

def validate(directory,tapes,actual):
    from collect import read,sha,npz
    from design import ROOT,LENS
    from pathlib import Path
    ctrl=read(directory/'clock.json')
    sign=ctrl['strength']
    audit=read(directory/'turn.json')
    assert ctrl['source']==sha(ROOT/'gen/retime.py') and ctrl['math']==sha(Path(__file__))
    for key in ('turn','retime_support'):
        assert audit[key]==sha(ROOT/('gen/'+key+'.py'))
    assert directory.name==code(sign)+'19051_base'
    assert ctrl['T_target_raw_error']==0 and ctrl['T_effective_error']<1e-6 and ctrl['contacts']
    base=npz(directory.parent/'s10021_base/reference.npz')
    for j,l in enumerate(LENS):
        ix=phase(l,sign)
        ref=base['pen_pose'][49:49+l,j]
        assert np.array_equal(actual['pen_pose'][49:l+49,j,:3],remap(ref[:,:3],ix))
        assert np.array_equal(actual['pen_pose'][49:l+49,j,3:],remap(ref[:,3:],ix,True))
        assert np.array_equal(actual['command'][:l+49,j,:22],replay(tapes[j]['ref'],sign))
        assert np.array_equal(base['command'][:51,j],actual['command'][:51,j])
    return sign
