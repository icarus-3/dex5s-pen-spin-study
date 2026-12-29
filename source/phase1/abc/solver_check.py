"""Numerical sensitivity on the seed 42 test worlds. Change only process-local EPA horizon storage.

The official code, virtual environment files and primary result files are untouched.
MuJoCo-Warp 3.15 allocates (d.naccdmax, MJ_MAX_EPAHORIZON) per narrowphase call.
"""
import inspect
import sys
from pathlib import Path

import torch
import warp as wp

import packed_eval
from abc_eval import as_numpy, save_npz, sha, write_json

OLD = 24
NEW = 64


class Probe:
    def __init__(self,ctl,batch):
        self.batch=batch
        self.flags=torch.empty((batch.ticks,batch.n),dtype=torch.int32,device=batch.gpu)

    def start(self,env,group,obs):
        self.flags.zero_()
        self.src=wp.to_torch(env._physics_bridge.solver.mjw_data.overflow)
        self.initial=self.src.clone()

    def act(self,env,group,actor,obs,i):
        return self.batch.action(group,actor,obs,i)

    def after(self,env,group,i,eff):
        self.flags[i].copy_(self.src)

    def finish(self,env,group,out):
        from mujoco_warp._src.types import OverflowType
        f=as_numpy(self.flags)
        epa=int(OverflowType.EPA_HORIZON)
        val=dict(epa_bit=epa,nonzero_worlds=int((f!=0).any(0).sum()),
                 epa_worlds=int(((f&epa)!=0).any(0).sum()))
        print("OVERFLOW",group,val,flush=True)
        save_npz(out/(group+"_overflow.npz"),initial=self.initial,flags=f)
        return val


if __name__=="__main__":
    from mujoco_warp._src import collision_convex as convex
    args=packed_eval.parser().parse_args()
    assert args.seed==42 and args.groups==list("CAB") and args.per_clip==256
    fn=inspect.unwrap(convex.convex_narrowphase)
    assert "MJ_MAX_EPAHORIZON" in fn.__code__.co_names
    assert convex.MJ_MAX_EPAHORIZON==OLD
    src=inspect.getsource(fn)
    assert "d.naccdmax, MJ_MAX_EPAHORIZON" in src
    convex.MJ_MAX_EPAHORIZON=NEW
    try:
        assert fn.__globals__["MJ_MAX_EPAHORIZON"]==NEW
        note=dict(script=sha(Path(__file__)),module_sha=sha(Path(convex.__file__)),
                  original_capacity=OLD,capacity=NEW,command=sys.argv)
        write_json(args.out/"capacity.json",note)
        print("SENSITIVITY",note,flush=True)
        packed_eval.launch(args,Probe)
    finally:
        convex.MJ_MAX_EPAHORIZON=OLD

