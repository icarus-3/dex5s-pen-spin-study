"""Replace camera scene content *upstream* of all observation noise. No controller changes."""
from pathlib import Path
import torch,sys,argparse,math
import numpy as np
import run,protocol,design
from abc_eval import save_npz,write_json,sha,as_numpy

def launch(a,delay):
    assert a.factor=='mass' and a.level in (35,150) and a.seed==10139 and a.per_clip==64
    assert (delay==1 and a.groups==['U','V']) or (delay==30 and a.groups==['U'])
    assert a.out.name=='ghost%d_10139_mass%d'%(delay,a.level)
    original=design.settings
    design.settings=lambda k,v:dict(original(k,v),delay=float(delay))
    a.out.mkdir(exist_ok=True,parents=True)
    write_json(a.out/'lag.json',dict(delay=delay,mass_g=a.level,script=sha(Path(__file__))))
    class Proxy(protocol.Protocol):
        def __init__(self,env,ctl,b,actor,p):
            super().__init__(env,ctl,b,actor,p)
            self.origin=b.tile(self.ref_pose[0])
            self.prior=-1
            reset=b.reset
            def choose(ev):
                self.prior+=1
                self.rule=b.args.groups[self.prior]
                return reset(ev)
            b.reset=choose
            noise=ctl.camera._apply_noise
            def substitute(_):
                return noise(ctl.motion.object_pose if self.rule=='U' else self.origin)
            ctl.camera._apply_noise=substitute
            self.reports={}
        def start(self,g,obs):
            super().start(g,obs)
            assert self.rule==g
            self.live=True;self.trace=True
            self.poses=torch.empty(self.b.ticks,self.b.n,6,device=self.b.gpu)
        def act(self,i,obs):
            self.poses[i].copy_(obs[:,135:141])
            self.group='C'
            try:return super().act(i,obs)
            finally:self.group=self.rule
        def finish(self,last,age,dropped):
            save_npz(self.b.args.out/(self.group+'_proxy.npz'),camera=self.poses)
            self.reports[self.group]=dict(signal='reference' if self.rule=='U' else 'initial_reference',
                packet_source='camera._apply_noise',delay=delay)
            write_json(self.b.args.out/'proxy.json',self.reports)
            return super().finish(last,age,dropped)
    protocol.Protocol=Proxy
    run.main(a)

if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--lag',required=True,type=int)
    extra,rest=p.parse_known_args()
    sys.argv[1:]=rest
    launch(run.parse(),extra.lag)

