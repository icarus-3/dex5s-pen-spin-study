"""One additional reset coordinate. Never change the motor reference, pen pose or noise."""
from pathlib import Path
import math
import torch
import design,run
from abc_eval import sha,write_json

ANGLES=(-30.,-18.,-10.,-4.,4.,10.,18.)
JOINT='right_thumb_roll_joint'


def start(a):
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp import events
    assert a.factor=='thumb' and a.level in ANGLES and a.background=='nominal'
    original=events.write_clip_state
    evidence=[]
    def write_grip(env,env_ids,motion,*args,**kwargs):
        original(env,env_ids,motion,*args,**kwargs)
        hand=env.scene['robot']
        ids,names=hand.find_joints(motion.joint_names,preserve_order=True)
        j=list(names).index(JOINT)
        assert j==1 and ids[j]==1
        q=motion.joint_pos[env_ids].clone()
        q[:,j]+=math.radians(a.level)
        mn,mx=float(q[:,j].min()),float(q[:,j].max())
        assert -1.57<=mn<=mx<=.13
        hand.write_joint_state_to_sim_index(position=q,velocity=motion.joint_vel[env_ids],joint_ids=ids,env_ids=env_ids)
        evidence.append(dict(count=len(env_ids),minimum_rad=mn,maximum_rad=mx))
        write_json(a.out/'grip.json',dict(joint=JOINT,slot=1,deg=a.level,
            configuration=sha(Path(__file__)),writes=evidence))
    events.write_clip_state=write_grip
    try: run.main(a)
    finally: events.write_clip_state=original


if __name__=='__main__':
    design.NOMINAL['thumb']=0.
    start(run.parse())
