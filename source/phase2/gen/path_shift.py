"""One delayed turn, passive pose recording only."""
from pathlib import Path
import sys,argparse
import torch
import retime,path_phase,protocol,run
from abc_eval import sha,write_json,save_npz

if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--speed',type=float,required=True)
    p.add_argument('--offset',type=int,required=True)
    opts,tail=p.parse_known_args()
    sys.argv[1:]=tail
    a=run.parse()
    v=(opts.offset,opts.speed)
    assert v in path_phase.SETTINGS and a.seed==path_phase.SEED and a.per_clip==64
    assert a.groups==['C'] and a.series and a.traces==1
    assert a.out.name==path_phase.code(v)+str(a.seed)+'_base'
    retime.clocks=path_phase
    class PathShift(protocol.Protocol):
        def __init__(self,env,ctl,b,actor,p):
            _,series=retime.retime(env,b,v)
            super().__init__(env,ctl,b,actor,p)
            doc={s:sha(Path(__file__).with_name(s+'.py')) for s in
                 ['retime','retime_support','turn_math','signed_math','path_shift','path_phase']}
            write_json(a.out/'path.json',dict(**doc,speed=v[1],offset=v[0],summary=series,
                    plan=sha(Path(__file__).with_name('distance.md')),contacts=b.motion.reference_contact_signature))
            self.series_pose=torch.empty((b.ticks,b.n,7),dtype=torch.float32,device=b.gpu)
        def after(self,i,action,eff):
            self.series_pose[i].copy_(protocol.pen_in_hand(self.env))
            return super().after(i,action,eff)
        def finish(self,last,age,dropped):
            got=super().finish(last,age,dropped)
            b=self.b
            valid=torch.arange(b.ticks,device=b.gpu)[:,None]<=torch.as_tensor(last,device=b.gpu)
            save_npz(b.args.out/'path_pose.npz',after=self.series_pose.masked_fill(~valid[...,None],torch.nan))
            return got
    protocol.Protocol=PathShift
    run.main(a)

