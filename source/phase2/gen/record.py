"""Record C once at the official nominal pen, and replay each independent source in its own world."""
from argparse import Namespace
from pathlib import Path
import argparse
import numpy as np
import torch
import warp as wp
import abc_eval as base
import packed_eval as packed
import design


class Birth(packed.ClipBatch):
    def load_sources(self):
        # Exactly the official joint command at each hold and playback tick.
        t=torch.arange(self.ticks,device=self.gpu).view(-1,1)-49
        limits=torch.as_tensor(self.length,device=self.gpu)-1
        idx=self.starts+t.clamp_min(0).minimum(limits)
        self.ref=self.motion._frames['joint_pos'][idx]


class Capture:
    def __init__(self,b):
        self.b=b
        def array(w):
            return torch.empty(b.ticks,b.n,w,device=b.gpu)
        self.raw=array(22)
        self.context=array(50)
        self.eff=array(22)
        self.target=array(22)
        self.audit=array(2)

    def start(self,env,group,obs):
        self.ctl=base.context(env)

    def act(self,env,group,actor,obs,i):
        if group=='C':
            self.context[i].copy_(obs[:,91:141])
            self.raw[i].copy_(actor(obs))
        return self.raw[i]

    def after(self,env,group,i,eff):
        if group=='C':
            self.eff[i].copy_(eff)
            self.target[i].copy_(self.ctl.a._targets)
        else:
            self.audit[i,:,0]=(self.eff[i]-eff).abs().amax(1)
            self.audit[i,:,1]=(self.target[i]-self.ctl.a._targets).abs().amax(1)

    def finish(self,env,group,out):
        if group=='S': assert float(self.audit.max())==0.
        return dict(raw_sha=base.digest(self.raw),filtered_sha=base.digest(self.eff),
                    target_sha=base.digest(self.target))

    def select(self,first,out):
        sources={}
        for name,sl,l,idx in zip(self.b.names,self.b.slices,self.b.length,range(self.b.m)):
            t=int(l)+49
            with np.load(out/name/'C'/'trials.npz') as z:
                data={'success':z['success']}
            r=Namespace(raw=self.raw[:t,sl],sensor=self.context[:t,sl],targets=self.target[:t,sl],
                        ref=self.b.ref[:t,idx],eff=self.eff[:t,sl],initial=first.initial[sl],
                        data=data,frames=np.arange(-49,l,dtype=np.int32))
            rec=base.select_tape(name,r,design.BANK_SEED,out,n_alternates=16)
            with np.load(out/name/'S'/'trials.npz') as z:
                rec['selected_self']=bool(z['success'][rec['row']])
                rec['self_success']=int(z['success'][data['success']].sum())
            sources[name]=rec
            print('DONOR',name,rec,flush=True)
        return sources


@torch.no_grad()
def record(out,per_clip):
    from isaaclab.app import launch_simulation
    assert base.sha(base.CHECKPOINT)==base.CHECKPOINT_SHA
    opts=Namespace(factor='base',level=0.,background='nominal',per_clip=per_clip,
                   seed=design.BANK_SEED,num_envs=10*per_clip,disturbance=0,
                   replicate=0,examples=1,clips=None,poses=False)
    assert not (out/'complete.json').exists()
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(opts.seed)
    wp.set_device('cuda:0')
    design.epa_capacity()
    actor,cfg=base.load_policy(base.CHECKPOINT,'cuda:0')
    actor.requires_grad_(False)
    task=design.configured(cfg,opts)
    with launch_simulation(task):
        env=task.class_type(task,device='cuda:0')
        try:
            ctl=base.context(env)
            batch=Birth(env,ctl,opts)
            state,validation=design.physical(env,design.NOMINAL,'nominal')
            base.save_npz(out/'worlds.npz',**state)
            env.reward_callbacks.append(lambda: env.reset_buf.zero_())
            cap=Capture(batch)
            first=packed.simulate(env,actor,ctl,batch,'C',out,cap)
            replay=packed.simulate(env,actor,ctl,batch,'S',out,cap)
            matched=packed.paired_assert(first,replay)
            assert matched['matched']
            assert first.info['intervention']==replay.info['intervention']
            selected=cap.select(first,out)
            base.write_json(out/'complete.json',dict(nominal=design.NOMINAL,selected=selected,
                settings=vars(opts),gpu=torch.cuda.get_device_name(),pairs=matched,errors=validation,
                scripts={Path(f).name:base.sha(Path(f)) for f in
                         (__file__,design.__file__,base.__file__,packed.__file__)},
                checkpoint=base.CHECKPOINT_SHA))
        finally: env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--per-clip',type=int,default=128)
    opts=p.parse_args()
    record(opts.out,opts.per_clip)
