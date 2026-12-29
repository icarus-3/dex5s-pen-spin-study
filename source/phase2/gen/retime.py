"""Coherent phase perturbation on already seen paths. Match all changed input and goal channels."""
from pathlib import Path
import argparse,sys
import torch
import numpy as np
from abc_eval import sha,as_numpy,write_json
import design,protocol,run,retime_support as clocks

def retime(env,b,a):
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.commands import finite_diff,PenSpinReferenceCommand
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.observations import encode_pen_pose
    m=b.motion
    initial_contact_signature=m.reference_contact_signature
    f=m._frames
    assert len(m._trajectory_starts)==10
    q0=as_numpy(f['joint_pos'])
    p0=as_numpy(f['object_pose'])
    qs=[];ps=[];tapes=[];shifts=[]
    for j,(start,l) in enumerate(zip(m._trajectory_starts.tolist(),design.LENS)):
        window=slice(start,start+l)
        grid=clocks.phase(l,a)
        q=clocks.remap(q0[window],grid)
        obj=p0[window]
        pos=clocks.remap(obj[:,:3],grid)
        quat=clocks.remap(obj[:,3:],grid,True)
        qs.append(q)
        ps.append(np.concatenate([pos,quat],axis=1))
        shifts.append(dict(clip=design.CLIPS[j],max_shift_frames=float(np.max(np.abs(grid-np.arange(l)))),
                           speed_min=float(np.diff(grid).min()),speed_max=float(np.diff(grid).max())))
        raw=as_numpy(b.raw[:l+49,j])
        x=clocks.replay(raw,a)
        tapes.append(np.pad(x,((0,b.ticks-l-49),(0,0)),mode='edge'))
    f['joint_pos']=torch.as_tensor(np.concatenate(qs),device=b.gpu)
    f['object_pose']=torch.as_tensor(np.concatenate(ps),device=b.gpu)
    f['joint_vel']=torch.cat([finite_diff(x,m.group.frame_dt) for x in f['joint_pos'].split(design.LENS)])
    PenSpinReferenceCommand._bind_mount_frame(m)
    f['link_pos']=env._physics_bridge.reference_tips(f['joint_pos'])
    # Joint angles are already retargeted. Redo the bridge's derived contacts, not the retargeting.
    if m.cfg.derive_reference_contacts:
        env._physics_bridge.reference_contacts(m)
        assert m.reference_contact_signature and m.reference_contact_signature!=initial_contact_signature
    m._pen_pose_features=encode_pen_pose(f['object_pose'],pos_bound_m=m.cfg.pos_bound_m)
    time=torch.arange(b.ticks,device=b.gpu).view(-1,1)-49
    idx=b.starts+time.clamp_min(0).minimum(torch.as_tensor(b.length,device=b.gpu)-1)
    ref=f['joint_pos'][idx]
    assert torch.equal(ref[:51],b.ref[:51])
    assert (ref-b.ref).abs().max()>.01
    b.ref=ref
    return torch.as_tensor(np.stack(tapes,1),device=b.gpu),shifts

def main(opts,a):
    class Coherent(protocol.Protocol):
        def __init__(self,env,ctl,b,actor,p):
            self.match,self.summary=retime(env,b,a)
            self.contact_signature=b.motion.reference_contact_signature
            super().__init__(env,ctl,b,actor,p)
            self.expected=torch.zeros_like(self.match[0])
            self.errors=[]
        def start(self,g,obs):
            super().start(g,obs)
            if g=='T': self.trace=True;self.live=False
        def act(self,i,obs):
            if self.group!='T': return super().act(i,obs)
            self.group='B'
            original=self.b.raw
            self.b.raw=self.match
            try:return super().act(i,obs)
            finally:
                self.b.raw=original
                self.group='T'
        def after(self,i,a,eff):
            if self.group=='T':
                self.expected=.7*self.expected+.3*torch.clamp(self.match[i]*.5,-.6,.6)
                self.errors.append(torch.stack(((self.ctl.a.raw_actions-self.b.tile(self.match[i])).abs().amax(),
                                                (eff-self.b.tile(self.expected)).abs().amax())))
            return super().after(i,a,eff)
        def finish(self,last,age,dropped):
            if self.group=='T':
                v=torch.stack(self.errors).amax(0).tolist()
                assert v[0]==0 and v[1]<1e-6
                write_json(opts.out/'clock.json',dict(source=sha(Path(__file__)),math=sha(Path(clocks.__file__)),
                     strength=a,contacts=self.contact_signature,segments=self.summary,T_target_raw_error=v[0],T_effective_error=v[1]))
            return super().finish(last,age,dropped)
    assert opts.factor=='base' and opts.groups==['C','B','T','A']
    protocol.Protocol=Coherent
    run.main(opts)

if __name__=='__main__':
    ap=argparse.ArgumentParser(add_help=False)
    ap.add_argument('--warp',type=float,choices=clocks.LEVELS,required=True)
    parse,tail=ap.parse_known_args()
    sys.argv[1:]=tail
    main(run.parse(),parse.warp)

