"""One extra same-world intervention. Substitute only the prior action seen by the network."""
from pathlib import Path
import torch
import protocol,run
from abc_eval import sha,write_json


class Previous(protocol.Protocol):
    def start(self,g,obs):
        assert g=='Z' and self.cache is not None and not self.b.args.keepfactual
        super().start(g,obs)
        self.trace=True
        self.existing=[]
        self.displacements=[]

    def act(self,i,obs):
        x=obs.clone()
        if i: x[:,141:]=self.cache['raw'][i-1]
        else: assert torch.max(torch.abs(x[:,141:]))==0
        self.group='C'
        try: a=super().act(i,x)
        finally: self.group='Z'
        self.record('natural_obs',obs[self.ex])
        self.displacements.append((obs[:,141:]-x[:,141:]).abs().amax())
        return a

    def finish(self,last,age,dropped):
        out=self.b.args.out
        write_json(out/'previous.json',dict(file_sha=sha(Path(__file__)),start=141,stop=163,
                   tape=self.b.args.yoked.name,max_input_delta=float(torch.stack(self.displacements).max())))
        return super().finish(last,age,dropped)

if __name__=='__main__':
    a=run.parse()
    assert a.groups==['Z'] and a.yoked.name=='s10131_base' and a.traces==1 and not a.probe
    protocol.Protocol=Previous
    run.main(a)

