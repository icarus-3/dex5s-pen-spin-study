"""Check a second fixed reset pose against the same diameters, without changing any task command."""
import json
import numpy as np
import torch
import design,run
from pathlib import Path
from abc_eval import sha,write_json


def main(a):
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp import events
    assert a.factor in ('diameter','base') and a.background=='nominal'
    a.background='clearance'
    root=design.ROOT/'geometry'
    recipe=json.loads((root/'start.json').read_text())
    assert recipe['hash']==sha(root/'start.npz')
    assert max(x['penetration_mm'] for x in recipe['gaps'] if x['kind']=='alternate')<0
    with np.load(root/'start.npz') as z:
        q=torch.tensor(z['reset'],device='cuda:0')
        ref=torch.tensor(z['ref'],device='cuda:0')
    original=events.write_clip_state
    evidence=[]
    def write_grip(env,env_ids,motion,*args,**kwargs):
        original(env,env_ids,motion,*args,**kwargs)
        hand=env.scene['robot']
        ids,names=hand.find_joints(motion.joint_names,preserve_order=True)
        selection=motion.trajectory_ids[env_ids]
        assert torch.equal(ref[selection],motion.joint_pos[env_ids])
        hand.write_joint_state_to_sim_index(position=q[selection],velocity=motion.joint_vel[env_ids],
                                              joint_ids=ids,env_ids=env_ids)
        evidence.append(int(len(env_ids)))
        write_json(a.out/'clearance.json',dict(script=sha(Path(__file__)),configuration=recipe['hash'],
                                               writes=evidence))
    events.write_clip_state=write_grip
    try: run.main(a)
    finally: events.write_clip_state=original

if __name__=='__main__':
    main(run.parse())
