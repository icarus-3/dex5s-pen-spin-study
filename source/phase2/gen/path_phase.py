"""Shift the time and therefore the pose of the restart point on a known motion."""
import numpy as np
from retime_support import remap
import signed_math

SETTINGS=((0,-1.),(0,1.),(24,1.),(24,-1.),(48,-1.),(48,1.),(0,-.5),(0,-.25))
SEED=19271

def code(setting):
    r,s=setting
    return 'bend'+str(r)+('N' if s<0 else 'P')+str(round(100*abs(s)))+'_'

def phase(n,setting):
    r,s=setting
    assert setting in SETTINGS
    k=n//2+r
    u=np.arange(n,dtype='d')-k
    z=np.abs(u)/25.
    shift=np.where(z>1,abs(u),25.*(2.-z)*z*z)
    result=k+np.where(u<=0,-shift,s*shift)
    assert result.min()>=0 and result.max()<=n-1
    assert (np.diff(result[:k+1])>0).all() and (np.diff(result[k:])*s>0).all()
    if not r:
        same=signed_math.phase(n,s)
        assert np.allclose(same,result,rtol=0,atol=1e-12)
        return same
    return result

def replay(tape,setting):
    return np.concatenate((tape[:49],remap(tape[49:],phase(len(tape)-49,setting))))

def settings():
    from matrix import cell
    for r,v in SETTINGS:
        name,opt=cell(SEED,'base',0,64,'C',tag=code((r,v)),series=True,traces=1)
        yield name,[*opt,'--offset',str(r),'--speed',str(v)]

def validate(directory,tapes,actual):
    from collect import read,sha,npz
    from design import ROOT,LENS
    doc=read(directory/'path.json')
    v=(doc['offset'],doc['speed'])
    for key in ('retime','retime_support','path_phase','path_shift','signed_math','turn_math'):
        assert sha(ROOT/('gen/'+key+'.py'))==doc[key]
    assert sha(ROOT/'gen/distance.md')==doc['plan'] and doc['contacts']
    assert directory.name==code(v)+str(SEED)+'_base'
    base=npz(directory.parent/'s10021_base/reference.npz')
    for j,l in enumerate(LENS):
        ix=phase(l,v)
        old=base['pen_pose'][49:49+l,j]
        assert np.array_equal(actual['pen_pose'][49:l+49,j,:3],remap(old[:,:3],ix))
        assert np.array_equal(actual['pen_pose'][49:l+49,j,3:],remap(old[:,3:],ix,True))
        assert np.array_equal(actual['command'][:l+49,j,:22],replay(tapes[j]['ref'],v))
        assert np.array_equal(base['command'][:51,j],actual['command'][:51,j])
    return SETTINGS.index(v)+1

