"""Save sufficient statistics for alternative offline decisions. No changes in rollout or scoring."""
from pathlib import Path
import numpy as np
import torch
import ground_detail
import protocol,run
from abc_eval import sha,as_numpy,save_npz,write_json,TERMS

score=run.stats

class Collect(ground_detail.Observer):
    def __init__(self,env,ctl,b,actor,p):
        super().__init__(env,ctl,b,actor,p)
        def capture(batch,flags,done,timeout,data,overflow):
            assert self.group=='C' and self.current==self.frames and batch is b
            result=score(batch,flags,done,timeout,data,overflow)
            t,n=b.ticks,b.n
            hit,dist,margin,force=[as_numpy(v).reshape(t,4,n) for v in self.log]
            obs=as_numpy(self.report).reshape(t,4,n)
            assert np.array_equal(hit>0,obs)
            f=as_numpy(flags)
            assert np.array_equal(f[:,:,2:].any(-1),as_numpy(done))
            assert np.array_equal(f[:,:,:2].any(-1),as_numpy(timeout))
            # First episode at all alternative stopping rules is observable because the
            # scorer is passive, the clock is identical and automatic resets are suppressed.
            horizon=np.repeat(np.asarray(b.length)+49,b.reps)
            within=np.arange(t)[:,None]<horizon
            x=np.where(within,np.packbits(f,axis=-1)[:,:,0],0)
            out=b.args.out
            save_npz(out/'shadow.npz',flags=x,horizon=horizon,overflow=as_numpy(overflow)!=0,
              below=as_numpy(self.relz)<-.07,hit=obs.any(1),dist_m=dist.min(1),efc_max=force.max(1))
            write_json(out/'shadow.json',dict(script=sha(Path(__file__)),terms=list(TERMS),
                     first='official',force_threshold=1e-6,units='metres'))
            return result
        run.stats=capture

if __name__=='__main__':
    a=run.parse()
    assert a.groups==['C'] and a.seed==17371 and a.factor in ('base','length')
    protocol.Protocol=Collect
    run.main(a)

