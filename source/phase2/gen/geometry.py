"""Audit start geometry without changing simulation or removing any trials."""
from pathlib import Path
import argparse
import csv
import json
import math
import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation
from abc_eval import CHECKPOINT,CHECKPOINT_SHA,sha,load_policy,context
from design import ROOT,CLIPS,NOMINAL,configured,epa_capacity
from experiments import PILOT
from grip import ANGLES


def inspect_starts(env):
    from unitree_dex5s_pen_spin.tasks.pen_spin.dex5s_starts import StartGeometry,pose_delta,shifted_pose
    from unitree_dex5s_pen_spin.tasks.pen_spin.dex5s_domain_randomization import MESH_SCALES
    from unitree_dex5s_pen_spin.rl.policy import ROOT as MODEL
    geom=StartGeometry(env)
    m=context(env).motion
    q=m._frames['joint_pos'][m._trajectory_starts].cpu().numpy()
    p=m._frames['object_pose'][m._trajectory_starts].cpu().numpy()
    sizes,positions=geom.dimensions(env,torch.arange(1,device=env.device))
    assert np.allclose(sizes[0,0,:2],[.008,.115])
    library=json.loads((MODEL/'data/starts.json').read_text())
    table=[]
    for j,row in enumerate(library['train']):
        ci=CLIPS.index(int(row['clip'][-3:]))
        delta=pose_delta(p[ci],np.array(row['pen_pose_xyzw']))
        table.append(dict(sample=j,clip=CLIPS[ci],**dict(zip(
            ('axial_mm','lateral_y_mm','lateral_z_mm','twist_deg','swing_y_deg','swing_z_deg'),
            list(delta[:3]*1000)+list(delta[3:]))),thumb_delta_deg=np.rad2deg(row['joint_pos'][1]-q[ci,1]),
            rms_joint_deg=np.rad2deg(np.mean((np.array(row['joint_pos'])-q[ci])**2)**.5)))
    rows=[]
    for j,clip in enumerate(CLIPS):
        for bucket,scale in enumerate(MESH_SCALES):
            baseline=None
            for factor,levels in [('base',[0.]),('diameter',list(PILOT['diameter'])+[8,9,11,13,14,20,22,26,30,34,36,40]),
                                  ('length',list(PILOT['length'])+[70,80,100,110,120,140,150,180,260,280,350,450,500,600]),
                                  ('slide',PILOT['slide']),('thumb',ANGLES)]:
                for x in levels:
                    joints=q[j].astype(float).copy()
                    pen=p[j].astype(float).copy()
                    size=sizes[0].copy()
                    if factor=='diameter': size[0,0]=x*.0005
                    if factor=='length': size[0,1]=x*.0005
                    if factor=='slide': pen=shifted_pose(pen,[x*.001,0.,0.,0.,0.,0.])
                    if factor=='thumb': joints[1]+=math.radians(x)
                    geom.set_hand((j,x if factor=='thumb' else 0),joints,bucket)
                    geom.set_pen(size,positions[0])
                    depth=geom.penetration(pen)*1000
                    if factor=='base': baseline=depth
                    rows.append(dict(clip=clip,pad_id=bucket,pad_scale=scale,factor=factor,x=x,
                                      penetration_mm=depth,base_mm=baseline,
                                      excess_mm=depth-max(0.,baseline),
                                      excess_above_2=depth>max(0.,baseline)+2))
    return table,rows


def run(out):
    from isaaclab.app import launch_simulation
    assert sha(CHECKPOINT)==CHECKPOINT_SHA
    torch.manual_seed(10021);wp.set_device('cuda:0')
    epa_capacity()
    _,cfg=load_policy(CHECKPOINT,'cuda:0')
    a=argparse.Namespace(seed=10021,num_envs=10,disturbance=0,factor='base',level=0.,background='nominal')
    task=configured(cfg,a)
    with launch_simulation(task):
        env=task.class_type(task,device='cuda:0')
        try:
            table,rows=inspect_starts(env)
            out.mkdir(parents=True,exist_ok=True)
            for k,z in [('library',table),('geometry',rows)]:
                with (out/(k+'.csv')).open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(z[0]))
                    w.writeheader();w.writerows(z)
                print(k,len(z),flush=True)
        finally: env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'geometry')
    run(p.parse_args().out)
