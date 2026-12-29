"""Give long pens clearance over the table. Keep the original task termination rules."""
import torch
import numpy as np
from pathlib import Path
import protocol,run
from abc_eval import save_npz,write_json,sha,as_numpy


def main(a):
    from unitree_dex5s_pen_spin.tasks.pen_spin import dex5s_tracking as track
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.commands import PenSpinReferenceCommand
    assert a.factor in ('base','length') and a.background=='nominal'
    base=track.FIXED_WRIST_POSE_W
    assert abs(base[2]-.0945541127)<1e-7
    lift=.25
    raised=tuple([*base[:2],base[2]+lift,*base[3:]])
    track.FIXED_WRIST_POSE_W=raised
    bind=PenSpinReferenceCommand._bind_mount_frame
    def matched_velocity(self):
        # Compute derivatives at the original origin. Differencing shifted FP32 positions
        # would introduce a small, unnecessary velocity difference at initialization.
        assert tuple(self.cfg.fixed_wrist_pose_w)==raised
        self.cfg.fixed_wrist_pose_w=base
        try: bind(self)
        finally: self.cfg.fixed_wrist_pose_w=raised
        pose=self._frames['wrist_pose_w'].clone()
        pose[:,2]=raised[2]
        self._frames['wrist_pose_w']=pose
    PenSpinReferenceCommand._bind_mount_frame=matched_velocity

    class Lifted(protocol.Protocol):
        def __init__(self,env,ctl,b,actor,p):
            super().__init__(env,ctl,b,actor,p)
            self.touch=torch.empty((b.ticks,b.n),device=b.gpu,dtype=torch.bool)
            self.height=torch.empty((b.ticks,b.n),device=b.gpu)
            h=env.scene['robot'].data.root_link_pos_w.torch[:,2]-env.scene.env_origins[:,2]
            assert (h-raised[2]).abs().max()<1e-6
            write_json(a.out/'mount.json',dict(base=base,raised=raised,lift=lift,
                       z=float(h.mean()),code=sha(Path(__file__))))
            def ground():
                self.touch[self.i].copy_(env.metrics_manager.substeps['pen_ground_contact']>0)
                self.height[self.i].copy_(env.scene['object'].data.root_link_pos_w.torch[:,2]-
                                         env.scene['robot'].data.root_link_pos_w.torch[:,2])
            env.reward_callbacks.append(ground)

        def finish(self,last,age,dropped):
            touch=as_numpy(self.touch)
            height=as_numpy(self.height)
            consecutive=np.zeros_like(touch)
            consecutive[2:]=touch[2:]&touch[1:-1]&touch[:-2]
            rows=np.arange(len(last))
            with np.load(a.out/(self.group+'_trials.npz')) as z:
                assert np.array_equal(z['dropped'],consecutive[last,rows]|(height[last,rows]<-.07))
            live=np.arange(len(height))[:,None]<=last
            save_npz(a.out/(self.group+'_ground.npz'),touch=touch&live,relative_z_m=np.where(live,height,np.nan),
                     three=consecutive[last,rows],below=height[last,rows]<-.07)
            return super().finish(last,age,dropped)
    protocol.Protocol=Lifted
    run.main(a)

if __name__=='__main__': main(run.parse())

