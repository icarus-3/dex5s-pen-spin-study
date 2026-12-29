"""Time-gated closed-loop intervention. Reuse the same force schedule and no-force tapes."""
from pathlib import Path
import torch
import numpy as np
import protocol,run
from abc_eval import sha,write_json,save_npz,as_numpy

class Timed(protocol.Protocol):
    def start(self,g,obs):
        assert self.cache is not None and self.b.args.traces==0
        super().start('C',obs)
        b=self.b
        if self.onset is None:
            sched=protocol.schedule(b.args.seed,b.names,b.length,b.reps,self.ctl.pen._pen.gravity,0)
            self.onset=torch.as_tensor(sched['onset_tick'],device=b.gpu)
        self.name=g
        self.gate=self.onset+int(g[1:])
        self.matches=[]
        self.nominal=[]
        self.override=[]

    def act(self,i,obs):
        policy=super().act(i,obs)
        source=self.cache['raw'][i]
        a=torch.where((i<self.gate)[:,None],source,policy)
        self.override.append((a-policy).abs().amax(1))
        self.nominal.append((source-policy).square().mean(1).sqrt())
        return a

    def after(self,i,a,eff):
        count=super().after(i,a,eff)
        da=(self.ctl.a.raw_actions-self.cache['raw'][i]).abs().amax(1)
        de=(eff-self.cache['eff'][i]).abs().amax(1)
        self.matches.append(torch.stack([da,de],dim=-1))
        return count

    def finish(self,last,age,dropped):
        info=super().finish(last,age,dropped)
        dif=as_numpy(torch.stack(self.matches))
        over=as_numpy(torch.stack(self.override))
        change=as_numpy(torch.stack(self.nominal))
        gate=as_numpy(self.gate)
        prefix=np.arange(len(dif))[:,None]<gate
        assert (dif[prefix]==0).all() and (over[~prefix]==0).all()
        dest=self.b.args.out
        save_npz(dest/(self.name+'_deviation.npz'),onset=as_numpy(self.onset),gate=gate,
                 raw=dif[:,:,0],filtered=dif[:,:,1],override=over,candidate_rms=change)
        write_json(dest/'onset.json',dict(script=sha(Path(__file__)),seed=self.b.args.seed,
          source=self.b.args.yoked.name,policy='i >= onset + offset',offset_unit='20 ms'))
        return info

if __name__=='__main__':
    a=run.parse()
    assert a.yoked.name=='echo18541_base' and a.factor in ('base','pulse')
    assert a.seed==18541 and set(a.groups)=={'G2','G3','G5','G10','G20','G30'}
    assert not a.traces and not a.probe and not a.keepfactual
    protocol.Protocol=Timed
    run.main(a)

