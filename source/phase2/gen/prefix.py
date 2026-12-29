"""Intervene only AFTER the random force starts, keeping each world's no-pulse motor history."""
from pathlib import Path
import torch
import protocol,run
import numpy as np
from abc_eval import sha,write_json,save_npz,as_numpy

class Branch(protocol.Protocol):
    def start(self,g,obs):
        assert self.cache is not None and self.b.args.traces==0 and g in 'SYXL'
        super().start('C' if g=='L' else g,obs)
        b=self.b
        if self.onset is None:
            sched=protocol.schedule(b.args.seed,b.names,b.length,b.reps,self.ctl.pen._pen.gravity,0)
            self.onset=torch.as_tensor(sched['onset_tick'],device=b.gpu)
        self.name=g
        self.prefix=[]
        self.branch_records=[]
        self.aerr=[]

    def act(self,i,obs):
        pre=super().act(i,obs)
        ref=self.cache['raw'][i]
        raw=torch.where((self.onset>=i)[:,None],ref,pre)
        self.aerr.append((raw-pre).abs().amax(dim=1))
        return raw

    def after(self,i,a,eff):
        found=super().after(i,a,eff)
        da=(self.ctl.a.raw_actions-self.cache['raw'][i]).abs().amax(dim=1)
        de=(eff-self.cache['eff'][i]).abs().amax(dim=1)
        self.prefix.append(torch.stack([da,de],dim=-1))
        return found

    def finish(self,last,age,dropped):
        info=super().finish(last,age,dropped)
        p=as_numpy(torch.stack(self.prefix))
        a=as_numpy(torch.stack(self.aerr))
        onset=as_numpy(self.onset)
        prefix=np.arange(len(p))[:,None]<=onset
        assert (p[prefix]==0).all() and (a[~prefix]==0).all()
        if self.name=='S': assert (p==0).all()
        out=self.b.args.out
        save_npz(out/(self.name+'_deviation.npz'),onset=onset,raw=p[:,:,0],filtered=p[:,:,1],override=a)
        write_json(out/'prefix.json',dict(code=sha(Path(__file__)),source=self.b.args.yoked.name,
                      gate='i > onset',seed=self.b.args.seed))
        return info

if __name__=='__main__':
    a=run.parse()
    assert a.yoked.name=='echo18541_base' and a.factor in ('base','pulse')
    assert a.seed==18541 and set(a.groups)==set('SLXY') and not a.traces and not a.probe
    protocol.Protocol=Branch
    run.main(a)

