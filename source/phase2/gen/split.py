"""Diagnostic matched load and transverse-inertia manipulations. No changes to the actor."""
from pathlib import Path
import sys,argparse
import torch
import warp as wp
import design,protocol,run
from abc_eval import sha,write_json,as_numpy
from splits import LOADS,INERTIAS,SIZES,code

def expected(m,l,i):
    # A radial distribution like that of a uniform 8 mm disk. Distribute longitudinal
    # mass symmetrically. Nonnegative variance below l^2/4 is feasible in that shell.
    ex2=(i/m)*(3*.008**2+.230**2)/12-.008**2/4
    assert 0<ex2<(l*.001/2)**2
    return ex2

def main(a,total,cross):
    params=design.settings(a.factor,a.level)
    mass=float(params['mass'])
    length=float(params['length'])
    inputs=(mass,total,cross,length)
    assert inputs in LOADS+INERTIAS+SIZES
    assert a.out.name.startswith(code(*inputs))
    assert a.background=='nominal' and a.factor in ('base','length','mass')
    assert params['diameter']==16 and params['com']==params['pulse']==0
    old=design.physical
    table=dict(outer_length_mm=length,mass_g=mass,downward_g=total,transverse_g=cross,
               longitudinal_second_moment_m2=expected(mass,length,cross),
               source=sha(Path(__file__)),arms={})
    def update(env,p,background):
        # Verify all stock physics on the uniform cylinder before a secondary manipulation.
        w,checks=old(env,p,background)
        asset=env.scene['object']
        it=w['pen_inertia'].clone()
        initial=it[0].diag().tolist()
        target=(cross*.001)*(3*.008**2+.230**2)/12
        changed=abs(initial[1]-target)>1e-9
        if changed:
            it[:,1,1]=it[:,2,2]=target
            asset.set_inertias_index(inertias=it.contiguous().view(-1,1,9))
            env._physics_bridge.apply_model_changes()
        model=env._physics_bridge.solver.mjw_model
        index=int(asset.indexing.body_ids[0])
        actual=wp.to_torch(model.body_inertia)[:,index]
        w['solver_inertia']=actual
        w['pen_inertia']=asset.data.body_inertia.torch.reshape(-1,3,3)
        err=(torch.sort(actual,-1).values-it.diagonal(dim1=-2,dim2=-1).sort(-1).values).abs().max()
        assert float(err)<1e-8
        assert float((it-w['pen_inertia']).abs().max())<1e-8
        assert float((wp.to_torch(model.body_mass)[:,index]-mass*.001).abs().max())<1e-6
        table.update(changed=changed,uniform_inertia=initial,new_inertia=actual[0].tolist(),solver_error=float(err))
        return w,dict(uniform_checks=checks,transverse_kg_m2=target,live_error=float(err))

    class Split(protocol.Protocol):
        def __init__(self,env,ctl,b,actor,p):
            super().__init__(env,ctl,b,actor,p)
            if mass!=total:
                # Match the total downward load with a world-frame force through a centered pen.
                gravity=tuple(env.sim.cfg.gravity)
                assert gravity[0]==gravity[1]==0. and gravity[2]<0
                self.force=torch.zeros(b.ticks,b.n,3,device=b.gpu)
                self.force[:,:,2]=gravity[2]*(total-mass)*.001
                self.torque=torch.zeros(b.n,1,3,device=b.gpu)
                self.applied=torch.empty_like(self.force)
                self.moments=torch.empty_like(self.force)
                self.actual=wp.to_torch(env._physics_bridge.solver.mjw_data.xfrc_applied)
                self.body=int(env._physics_bridge.wrench_body_ids['object'][0])
                def observe():
                    self.applied[self.i].copy_(self.actual[:,self.body,:3])
                    self.moments[self.i].copy_(self.actual[:,self.body,3:])
                env.reward_callbacks.append(observe)
                table.update(gravity=list(gravity),force_z_N=float(self.force[0,0,2]))
        def finish(self,last,age,dropped):
            audit=super().finish(last,age,dropped)
            if self.force is not None:
                assert self.moments.abs().max()<1e-5
                table['arms'][self.group]=dict(torque_error_Nm=float(self.moments.abs().max()),
                    force_error_N=audit['force_error_N'],actual_z_min_N=float(self.applied[:,:,2].min()),
                    actual_z_max_N=float(self.applied[:,:,2].max()))
            write_json(a.out/'split.json',table)
            return audit

    protocol.Protocol=Split
    design.physical=update
    run.main(a)

if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--load-g',type=float,required=True)
    p.add_argument('--cross-g',type=float,required=True)
    extra,rest=p.parse_known_args()
    sys.argv[1:]=rest
    main(run.parse(),extra.load_g,extra.cross_g)

