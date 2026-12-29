"""Read-only logging of short observation histories on the six 10131 representation conditions."""
from collections import deque
from pathlib import Path
import numpy as np
import torch
import protocol,run
from abc_eval import save_npz,write_json,sha,as_numpy
TIMES=(68,98,148,248,398)
WINDOW=11

class WithHistory(protocol.Protocol):
    def start(self,group,obs):
        super().start(group,obs)
        self.memory=deque(maxlen=WINDOW)
        self.extra=[]

    def act(self,i,obs):
        if self.group=='C' and i<=max(TIMES):
            self.memory.append(obs[:,91:].clone())
            if i in TIMES:
                self.extra.append(torch.stack(list(self.memory),dim=1))
        return super().act(i,obs)

    def finish(self,last,age,dropped):
        if self.group=='C':
            tick=np.array(TIMES,dtype=int)
            valid=tick[:,None]<=last
            data=as_numpy(torch.stack(self.extra))
            data[~valid]=np.nan
            assert np.isfinite(data[valid]).all()
            idx=tick[:,None]+np.arange(1-WINDOW,1)
            subage=age[idx].transpose(0,2,1)
            subdrop=dropped[idx].transpose(0,2,1)
            out=self.b.args.out
            save_npz(out/'history.npz',tick=tick,window=idx,valid=valid,input72=data,
                     age=np.where(valid[:,:,None],subage,-1),dropped=subdrop&valid[:,:,None])
            write_json(out/'history.json',dict(extension=sha(Path(__file__)),length=WINDOW,ticks=TIMES))
        return super().finish(last,age,dropped)

if __name__=='__main__':
    args=run.parse()
    assert args.probe and 'C' in args.groups
    protocol.Protocol=WithHistory
    run.main(args)
