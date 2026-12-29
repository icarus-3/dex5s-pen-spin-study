"""Bridge the previous 47.5-g randomized worlds to another GPU. B uses the previous fixed tapes."""
import packed_eval, design
import torch
from abc_eval import write_json,sha
from pathlib import Path


class Check:
    def __init__(self,ctl,batch):
        self.batch=batch
        self.done=False
    def start(self,env,group,obs):
        if not self.done:
            args=self.batch.args
            _,p=design.physical(env,design.settings(args.factor,args.level),args.background)
            p['scripts']={Path(f).name:sha(Path(f)) for f in (__file__,design.__file__)}
            write_json(args.out/'check.json',p)
            self.done=True
    def act(self,env,group,actor,obs,i):
        return self.batch.action(group,actor,obs,i)
    def after(self,env,group,i,eff): pass
    def finish(self,env,group,out): return None


if __name__=='__main__':
    a=packed_eval.parser().parse_args()
    assert a.seed==8123 and a.per_clip==128 and a.disturbance==0
    a.factor='mass'; a.level=47.5; a.background='bridge'
    design.epa_capacity()
    packed_eval.evaluation_config=design.configured
    packed_eval.launch(a,Check)
