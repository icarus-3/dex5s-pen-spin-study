"""Repeat A/B/C at a controlled in-range pen mass, with geometrically consistent inertia."""
from pathlib import Path
import sys

import torch

import packed_eval
from abc_eval import digest, physics, save_npz, sha, write_json
from evaluate import evaluation_config as upstream_evaluation_config


def with_mass(config,args):
    assert list(config["pen_mass_range_g"])==[20.,75.]
    assert args.grams in (25.,47.5,70.)
    patched=dict(config,pen_mass_range_g=[args.grams]*2)
    return upstream_evaluation_config(patched,args)


class MassValidation:
    def __init__(self,ctl,batch):
        self.batch=batch
        self.done=False
        self.out=batch.args.out

    def start(self,env,group,obs):
        if self.done:
            return
        ctx=physics(env)
        m=ctx["mass_g"].reshape(-1)
        r=ctx["diameter_mm"]*.0005
        length=ctx["length_mm"]*.001
        a=m*.001*r.square()/2
        b=m*.001*(3*r.square()+length.square())/12
        expect=torch.diag_embed(torch.stack((a,b,b),-1))
        actual=env.scene["object"].data.body_inertia.torch.clone().reshape(-1,3,3)
        target=self.batch.args.grams
        max_err=float((m-target).abs().max())
        inertia_err=float((actual-expect).abs().max())
        save_npz(self.out/"inertia.npz",actual=actual,expected=expect)
        record=dict(script=sha(Path(__file__)),cmd=sys.argv,target_g=target,observed_min_g=float(m.min()),
                    observed_max_g=float(m.max()),max_mass_err_g=max_err,max_inertia_err=inertia_err,
                    others_sha=digest(*[v for k,v in ctx.items() if k!="mass_g"]))
        write_json(self.out/"mass.json",record)
        print("MASS CHECK",record,flush=True)
        assert max_err<1e-4
        assert torch.allclose(actual,expect,rtol=2e-5,atol=1e-10)
        self.done=True

    def act(self,env,group,actor,obs,i):
        return self.batch.action(group,actor,obs,i)

    def after(self,env,group,i,eff):
        pass

    def finish(self,env,group,out):
        return dict(mass_g=self.batch.args.grams)


if __name__=="__main__":
    p=packed_eval.parser()
    p.add_argument("--grams",type=float,required=True,choices=[25.,47.5,70.])
    args=p.parse_args()
    assert args.disturbance==0 and set(args.groups)==set("ABC")
    packed_eval.evaluation_config=with_mass
    packed_eval.launch(args,MassValidation)

