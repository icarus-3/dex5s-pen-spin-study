"""Static geometry control. A single alternative reset per clip, determined with no controller or rewards.

Fix position and orientation of the pen. Geometrically retract initially intersecting finger
surfaces, using a 24 mm cylinder and the 1.03x pad variant. All test diameters share these ten poses.
No modification of the motion file, any controller output or the repeated servo target.
"""
import argparse
from pathlib import Path
import numpy as np
import mujoco as mj
import torch
import warp as wp
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import design
from abc_eval import CHECKPOINT,CHECKPOINT_SHA,sha,load_policy,context,write_json,save_npz
from design import ROOT,CLIPS


def solve(g,m,q0,pose,sz,pos,j):
    model,data=g.model,g.data
    g.set_hand(j,q0,4)
    fixed=np.array(q0,dtype=float)
    index=np.asarray(g.joints)
    bid=model.geom_bodyid[g.active_hand_geoms]
    lo,hi=np.array([model.jnt_range[np.flatnonzero(model.jnt_qposadr==adr)[0]] for adr in index]).T
    assert np.all(hi>lo)
    size=sz.copy()
    size[0,0]=.012
    g.set_pen(size,pos)
    g.penetration(pose)
    pxyz=data.geom_xpos[g.pen_ids].copy(); prot=data.geom_xmat[g.pen_ids].copy()
    # Split collision shapes by finger. Adjacent bodies in a single articulated chain
    # are not physical obstructions between fingers.
    def finger(b):
        label=model.body(int(b)).name.rsplit('/',1)[-1]
        for digit in ('thumb','index','middle','ring','little'):
            if digit in label: return digit
        return 'palm'
    names=np.array([finger(b) for b in bid])
    assert len(set(names))>=5
    aa,bb=np.triu_indices(len(bid),1)
    keep=(names[aa]!=names[bb])&(names[aa]!='palm')&(names[bb]!='palm')
    aa=g.active_hand_geoms[aa[keep]];bb=g.active_hand_geoms[bb[keep]]
    def distances(a,b):
        r=g.radius[a]+g.radius[b]+.002
        d=data.geom_xpos[a]-data.geom_xpos[b]
        close=np.einsum('ij,ij->i',d,d)<r*r
        out=np.full(len(a),2.)
        for i in np.flatnonzero(close):
            out[i]=1000*mj.mj_geomDistance(model,data,int(a[i]),int(b[i]),.002,None)
        return out

    def geometry(q):
        data.qpos[index]=q
        mj.mj_kinematics(model,data)
        data.geom_xpos[g.pen_ids]=pxyz
        data.geom_xmat[g.pen_ids]=prot
        return distances(g.active_hand_geoms,g.p),distances(aa,bb)

    before,ss0=geometry(fixed)
    def objective(q):
        sep,self_distance=geometry(q)
        return np.r_[np.rad2deg(q-fixed),100.*np.minimum(0,sep-.05),
                     55.*np.minimum(0,self_distance-np.minimum(0,ss0))]
    bound=np.deg2rad(23.)
    lower=np.maximum(lo,fixed-bound); upper=np.minimum(hi,fixed+bound)
    q=np.clip(fixed,lower,upper)
    res=least_squares(objective,q,bounds=(lower,upper),max_nfev=120,ftol=1e-7,xtol=1e-7,gtol=1e-7,
                      diff_step=1e-5)
    after,ss1=geometry(res.x)
    delta=np.abs(np.rad2deg(res.x-fixed))
    return res.x,dict(clip=int(CLIPS[j]),max_before_mm=float(-before.min()),
        max_after_mm=float(-after.min()),max_delta_deg=float(delta.max()),rms_delta_deg=float(np.mean(delta**2)**.5),
        extra_cross_digit_mm=float(np.maximum(0,np.minimum(0,ss0)-ss1).max()),
        evaluations=res.nfev,status=int(res.status))


def compute(env,out):
    from unitree_dex5s_pen_spin.tasks.pen_spin.dex5s_starts import StartGeometry
    g=StartGeometry(env)
    m=context(env).motion
    q=m._frames['joint_pos'][m._trajectory_starts].cpu().numpy()
    p=m._frames['object_pose'][m._trajectory_starts].cpu().numpy()
    sizes,positions=g.dimensions(env,torch.arange(1,device=env.device))
    configs=[];notes=[]
    for j in range(10):
        row,note=solve(g,m,q[j],p[j],sizes[0],positions[0],j)
        configs.append(row)
        notes.append(note)
        print('FIT',note,flush=True)
    # Reinitialize helper to avoid reusing cached hand poses from the solve.
    g=StartGeometry(env)
    configs=np.array(configs,dtype='f')
    gaps=[]
    for j in range(10):
        for b in range(5):
            for d in (16.,21.,24.):
                size=sizes[0].copy()
                size[0,0]=d*.0005
                for name,angles in (('canonical',q),('alternate',configs)):
                    g.set_hand((j,name),angles[j],b)
                    g.set_pen(size,positions[0])
                    gaps.append(dict(clip=int(CLIPS[j]),pad=b,diameter=d,kind=name,
                                     penetration_mm=float(1000*g.penetration(p[j]))))
    save_npz(out/'start.npz',ref=q,reset=configs,pen_pose=p)
    write_json(out/'start.json',dict(method_sha=sha(Path(__file__)),diameter=24,fit=notes,
        gaps=gaps,hash=sha(out/'start.npz')))


def main(out):
    from isaaclab.app import launch_simulation
    assert sha(CHECKPOINT)==CHECKPOINT_SHA
    torch.manual_seed(10021);wp.set_device('cuda:0')
    design.epa_capacity()
    _,cfg=load_policy(CHECKPOINT,'cuda:0')
    a=argparse.Namespace(seed=10021,num_envs=10,disturbance=0,factor='base',level=0.,background='nominal')
    task=design.configured(cfg,a)
    with launch_simulation(task):
        env=task.class_type(task,device='cuda:0')
        try: compute(env,out)
        finally: env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'geometry')
    main(p.parse_args().out)
