"""Additional controls, forcing and diagnostics. Does not update any model parameters."""
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import torch
import warp as wp

import abc_eval as base
from abc_eval import as_numpy,digest,save_npz,write_json
from pulse_eval import schedule

SNAPSHOTS=[0,1,5,10,20,28,36,40,44,48,49,53,58,68,98,148,248,398]
HISTORY=[36,40,44,48]


def references(b):
    t=torch.arange(b.ticks,device=b.gpu).view(-1,1)-49
    limits=torch.as_tensor(b.length,device=b.gpu)-1
    idx=b.starts+t.clamp_min(0).minimum(limits)
    m=b.motion
    f=m._frames
    x=torch.cat((f['joint_pos'][idx],m._pen_pose_features[idx],f['link_pos'][idx].flatten(2)),-1)
    assert torch.equal(x[:,:,:22],b.ref) and x.shape[-1]==91
    return x,f['object_pose'][idx]


def pen_in_hand(env):
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.observations import pen_pose_in_palm
    return pen_pose_in_palm(env)


def state(env,rows):
    # World velocities of the root link, positions in the palm frame.
    hand,obj=env.scene['robot'].data,env.scene['object'].data
    return torch.cat((hand.joint_pos.torch[rows],hand.joint_vel.torch[rows],
                      pen_in_hand(env)[rows],obj.root_link_vel_w.torch[rows]),-1)


def clean_action(actor,obs):
    return actor(obs)


class Protocol:
    def __init__(self,env,ctl,b,actor,p):
        self.env,self.ctl,self.b,self.actor,self.point=env,ctl,b,actor,p
        self.ref,self.ref_pose=references(b)
        self.onset=None
        self.pulse=None
        self.solver=None
        self.latest={}
        self.group=None
        self.need_output=False
        self.cache=None
        self.orig=ctl.a.process_actions
        self.i=0
        self.shift=0
        self.force=None
        self.contact_sensor=env.scene['hand_pen_contact']
        self.overflow=wp.to_torch(env._physics_bridge.solver.mjw_data.overflow)
        self.events=[]
        self.stats={}
        # Activation hooks are strictly read-only. They do not alter the network's return value.
        for layer,k in ((1,'h1'),(3,'h2'),(5,'h3')):
            def capture(m,x,o,key=k):
                self.latest[key]=o
            assert isinstance(actor.net[layer],torch.nn.ELU)
            actor.net[layer].register_forward_hook(capture)
        assert b.reps>=b.args.traces
        self.ex=torch.arange(b.n,device=b.gpu).view(b.m,b.reps)[:,:b.args.traces].flatten()
        if p['pulse']:
            sched=schedule(b.args.seed,b.names,b.length,b.reps,ctl.pen._pen.gravity,p['pulse'])
            self.onset=torch.as_tensor(sched['onset_tick'],device=b.gpu)
            mass=ctl.pen._pen.mass().reshape(b.n,1)
            self.force=torch.as_tensor(sched.pop('acceleration'),device=b.gpu)*mass
            self.torque=torch.zeros_like(self.force[0])[:,None,:]
            self.applied=torch.empty_like(self.force)
            save_npz(b.args.out/'pulse.npz',**sched,mass_kg=mass)
            self.actual=wp.to_torch(env._physics_bridge.solver.mjw_data.xfrc_applied)
            self.body=int(env._physics_bridge.wrench_body_ids['object'][0])
            env.reward_callbacks.append(lambda:self.applied[self.i].copy_(self.actual[:,self.body,:3]))
        if b.args.yoked is not None:
            source=b.args.yoked
            import json
            meta=json.loads((source/'meta.json').read_text())
            assert meta['seed']==b.args.seed and meta['per_clip']==b.reps and meta['factor']=='base'
            assert meta['background']==b.args.background
            assert meta['checkpoint']==base.CHECKPOINT_SHA
            with np.load(source/'factual.npz') as z:
                self.cache={k:torch.as_tensor(z[k],device=b.gpu) for k in z.files}
        if b.args.keepfactual:
            assert b.args.yoked is None
            self.cache={k:torch.empty(b.ticks,b.n,w,device=b.gpu) for k,w in
                        dict(raw=22,pen=6,joint=44,eff=22).items()}
        if 'Old' in b.args.groups:
            old=[]
            for name in b.names:
                t=base.load_tape(b.args.oldbank,name,b.args.seed,b.gpu).raw
                old.append(torch.cat((t,t[-1:].expand(b.ticks-len(t),-1))))
            self.old=torch.stack(old,1)

    def start(self,g,obs):
        b=self.b
        self.group=g
        self.live=g not in ('A','B','Old','R','M','S')
        self.trace=len(self.ex)>0 and g in ('A','B','C','S','Y','X','P','J')
        self.dense=b.args.probe and g=='C'
        self.motor=g.startswith('D')
        self.reference=g.startswith('F')
        self.delta0=obs[:,:91].clone()
        self.shift=0
        if self.motor or self.reference:
            self.shift=None if g[1:]=='hold' else int(g[1:])
        self.ctl.a.process_actions=self.orig
        if self.motor:
            def process(actions):
                self.orig(actions)
                # No motor freezes in d0. Do not touch the policy command, clock or task goal.
                self.ctl.a._targets.copy_(self.base_q+self.ctl.a.processed_action
                                         -self.env.encoder_bias[:,self.ctl.a._joint_ids])
            self.ctl.a.process_actions=process
        self.tr={}
        self.snap={}
        self.events=[]
        self.stats={}
        self.snapshot_ids={t:i for i,t in enumerate(SNAPSHOTS)}
        self.step_ids=list(range(0,b.ticks,5))
        self.ih=0

    def record(self,key,x,small=False,snap=False,sub=False):
        store=self.snap if snap else self.tr
        t=len(SNAPSHOTS) if snap else (len(self.step_ids) if sub else self.b.ticks)
        i=self.snapshot_ids[self.i] if snap else (self.i//5 if sub else self.i)
        if key not in store:
            store[key]=torch.empty((t,)+x.shape,dtype=torch.float16 if small else x.dtype,device=x.device)
        store[key][i].copy_(x)

    def act(self,i,obs):
        self.i=i
        g,b,env=self.group,self.b,self.env
        self.base_q=b.tile(b.ref[i])
        if self.force is not None:
            self.ctl.pen._pen.apply(self.force[i,:,None,:],self.torque)
        x=obs
        if self.reference or self.motor:
            # For the pre-roll and frame zero the lagged command is the initial posture.
            j=0 if self.shift is None else max(0,min(b.ticks-1,i+self.shift))
            if i<49: j=i
            if self.motor: self.base_q=b.tile(b.ref[j])
            else:
                x=obs.clone()
                x[:,:91]=b.tile(self.ref[j])
        if g in ('P','J','PJ'):
            x=obs.clone()
            if 'P' in g: x[:,135:141]=b.tile(b.pen[i])
            if 'J' in g: x[:,91:135]=b.tile(b.joint[i])
        if g in ('Y','X'):
            x=obs.clone()
            if g=='Y': x[:,135:141]=self.cache['pen'][i]
            if g=='X': x[:,91:135]=self.cache['joint'][i]
        if g=='Old': a=b.tile(self.old[i])
        elif g=='S': a=self.cache['raw'][i]
        elif not self.live: a=b.action(g,self.actor,obs,i)
        else:
            assert self.reference or self.motor or g in ('P','J','PJ','Y','X','C')
            a=clean_action(self.actor,x)
        if g=='C' and b.args.keepfactual:
            self.cache['raw'][i].copy_(a)
            self.cache['pen'][i].copy_(obs[:,135:141])
            self.cache['joint'][i].copy_(obs[:,91:135])
        if self.trace:
            e=self.ex
            self.record('obs',x[e])
            if x is not obs: self.record('natural_obs',obs[e])
            self.record('action',a[e])
            self.record('before',state(env,e))
            if self.live:
                self.record('h3',self.latest['h3'][e],True)
                if i%5==0:
                    for k in ('h1','h2'): self.record(k,self.latest[k][e],True,sub=True)
        if self.dense and i in self.snapshot_ids:
            for k,z in [('input72',x[:,91:]),('raw',a),('h3',self.latest['h3']),
                        ('before',state(env,slice(None)))]:
                self.record(k,z,small=k=='h3',snap=True)
        return a

    def after(self,i,a,eff):
        b,g,env,c=self.b,self.group,self.env,self.ctl
        if g=='C' and b.args.keepfactual: self.cache['eff'][i].copy_(eff)
        zero=eff.new_zeros(())
        ae=fe=zero
        if g=='B':
            ae=(c.a.raw_actions-b.tile(b.raw[i])).abs().amax()
            fe=(eff-b.tile(b.filt[i])).abs().view(b.m,-1).amax(1).mul(b.active[i]).amax()
        if g=='S':
            ae=(c.a.raw_actions-self.cache['raw'][i]).abs().amax()
            fe=(eff-self.cache['eff'][i]).abs().amax()
        if g=='A':
            ae=c.a.raw_actions.abs().amax()
            fe=eff.abs().amax()
        target=(self.base_q+eff-env.encoder_bias[:,c.a._joint_ids])
        self.events.append(torch.stack((ae,fe,(c.a._targets-target).abs().amax(),
                                        c.a._mask_dofs.any().float(),c.pen._force.abs().amax(),
                                        c.tips._force.abs().amax())))
        if self.trace:
            e=self.ex
            self.record('eff',eff[e])
            self.record('target',c.a._targets[e])
            self.record('after',state(env,e))
            self.record('contact',(self.contact_sensor.data.found[e]>0).to(torch.uint8))
        if self.dense and i in self.snapshot_ids:
            self.record('eff',eff,snap=True)
            self.record('after',state(env,slice(None)),snap=True)
            self.record('contact',(self.contact_sensor.data.found>0).to(torch.uint8),snap=True)
        return (self.contact_sensor.data.found>0).sum(-1)

    def finish(self,last,age,dropped):
        g,b=self.group,self.b
        out=b.args.out
        ev=torch.stack(self.events).amax(0)
        assert float(ev.max())==0.,ev
        result=dict(raw_error=float(ev[0]),filtered_error=float(ev[1]),target_error=float(ev[2]),
                    freeze=int(ev[3]),pen_external=float(ev[4]),finger_external=float(ev[5]))
        if self.trace:
            e=as_numpy(self.ex)
            rows=last[e]
            ix=np.arange(b.ticks)[:,None]
            good=ix<=rows
            # Exclude all invalid suffixes, including after an early termination.
            payload=dict(world=e,last=rows,hidden_ticks=self.step_ids,
                         age=np.where(good,age[:,e],-1),dropped=dropped[:,e]&good)
            for k,v in self.tr.items():
                a=as_numpy(v)
                mask=good[::5] if k in ('h1','h2') else good
                a[~mask]=0 if k=='contact' else np.nan
                assert np.isfinite(a[mask]).all(),k
                payload[k]=a
            save_npz(out/(g+'_trace.npz'),**payload)
        if self.dense:
            ix=np.array(SNAPSHOTS)
            good=ix[:,None]<=last
            data=dict(last=last,tick=ix,valid=good,age=np.where(good,age[ix],-1),dropped=dropped[ix]&good)
            for k,v in self.snap.items():
                a=as_numpy(v)
                a[~good]=0 if k=='contact' else np.nan
                assert np.isfinite(a[good]).all(),k
                data[k]=a
            save_npz(out/'probe.npz',**data)
        if self.force is not None:
            err=(self.applied-self.force).abs()
            result.update(force_error_N=float(err.max()),force_checksum=digest(self.force),
                          peak_N=float(self.applied.norm(dim=-1).max()))
            assert result['force_error_N']<1e-4
        if g=='C' and b.args.keepfactual:
            save_npz(out/'factual.npz',**self.cache)
        self.tr.clear()
        self.snap.clear()
        return result
