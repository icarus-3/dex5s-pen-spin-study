"""Observe the official pen/ground detector and underlying solver rows at 200 Hz."""
from pathlib import Path
import warp as wp
import torch
import numpy as np
from mujoco_warp._src.types import ContactType
from abc_eval import write_json,sha,save_npz,as_numpy
import protocol,run

@wp.kernel
def ground_probe(geoms:wp.array(dtype=wp.vec2i),worlds:wp.array(dtype=int),
                 types:wp.array(dtype=int),count:wp.array(dtype=int),kinds:wp.array(dtype=int),
                 distance:wp.array(dtype=float),margin:wp.array(dtype=float),
                 addresses:wp.array2d(dtype=int),nefc:wp.array(dtype=int),forces:wp.array2d(dtype=float),
                 workers:int,flag:int,start:int,hits:wp.array(dtype=int),
                 min_d:wp.array(dtype=float),max_margin:wp.array(dtype=float),any_force:wp.array(dtype=float)):
    for i in range(wp.tid(),wp.min(count[0],geoms.shape[0]),workers):
        if (types[i]&flag)!=0:
            pair=geoms[i]
            if pair[0]>=0 and pair[1]>=0:
                a=kinds[pair[0]]
                b=kinds[pair[1]]
                if (a==1 and b==2) or (a==2 and b==1):
                    world=worlds[i]
                    at=start+world
                    wp.atomic_add(hits,at,1)
                    wp.atomic_min(min_d,at,distance[i])
                    wp.atomic_max(max_margin,at,margin[i])
                    for j in range(addresses.shape[1]):
                        adr=addresses[i,j]
                        if adr>=0 and adr<nefc[world] and adr<forces.shape[1]:
                            wp.atomic_max(any_force,at,wp.abs(forces[world,adr]))

class Observer(protocol.Protocol):
    def __init__(self,env,ctl,b,actor,p):
        super().__init__(env,ctl,b,actor,p)
        cfg=env.metrics_manager._terms['pen_ground_contact']
        original=cfg.func
        bridge=env._physics_bridge
        data=bridge.solver.mjw_data
        contact=data.contact
        threads=min(b.n*16,contact.geom.shape[0])
        assert env.cfg.decimation==4
        self.csv={}
        mj=bridge.solver.mjw_model
        keys=bridge.pen_ground_kinds.numpy().copy()
        self.entries=[]
        for k in np.flatnonzero(keys):
            self.entries.append(dict(shape=int(k),kind=int(keys[k]),
              type=int(mj.geom_type.numpy()[k]),local=mj.geom_pos.numpy()[0,k].tolist(),
              size=mj.geom_size.numpy()[0,k].tolist(),
              gap_m=np.unique(mj.geom_gap.numpy()[:,k]).tolist(),
              margin_m=np.unique(mj.geom_margin.numpy()[:,k]).tolist()))
        print('GROUND MODEL',self.entries,flush=True)
        self.stream=wp.stream_from_torch(torch.device(env.device))
        self.frames=4*b.ticks
        self.log=(torch.empty((self.frames,b.n),device=b.gpu,dtype=torch.int32),
                  *[torch.empty((self.frames,b.n),device=b.gpu) for _ in range(3)])
        buffers=[wp.from_torch(t.view(-1)) for t in self.log]
        self.active_log=False
        self.report=torch.empty_like(self.log[0],dtype=torch.bool)
        self.relz=torch.empty(b.ticks,b.n,device=b.gpu)
        def capture(ev,**kwargs):
            found=original(ev,**kwargs)
            if not self.active_log:return found
            i=self.current
            assert i<self.frames and i//4==self.i,(i,self.i)
            wp.launch(ground_probe,dim=threads,inputs=[
                    contact.geom,contact.worldid,contact.type,data.nacon,bridge.pen_ground_kinds,
                    contact.dist,contact.includemargin,contact.efc_address,data.nefc,data.efc.force,
                    threads,int(ContactType.CONSTRAINT),i*b.n,*buffers],stream=self.stream)
            self.report[i].copy_(found>0)
            if i%4==3:
                self.relz[i//4].copy_(env.scene['object'].data.root_link_pos_w.torch[:,2]-
                                      env.scene['robot'].data.root_link_pos_w.torch[:,2])
            self.current+=1
            return found
        cfg.func=capture
    def start(self,g,obs):
        super().start(g,obs)
        self.current=0;self.active_log=True
        for x,value in zip(self.log,(0,10.,-10.,0.)): x.fill_(value)
    def finish(self,last,age,dropped):
        self.active_log=False
        assert self.current==self.frames
        hit,dist,margin,force=[as_numpy(v) for v in self.log]
        truth=as_numpy(self.report)
        assert np.array_equal(hit>0,truth)
        live=np.arange(self.frames)[:,None]//4<=last
        seen=np.where(live,truth,False).reshape(self.b.ticks,4,self.b.n).any(1)
        triple=np.zeros_like(seen);triple[2:]=seen[:-2]&seen[1:-1]&seen[2:]
        idx=(last,np.arange(self.b.n))
        below=as_numpy(self.relz)[idx]<-.07
        out=self.b.args.out
        with np.load(out/(self.group+'_trials.npz')) as z:
            assert np.array_equal(z['dropped'],triple[idx]|below)
        ix=np.where(truth&live)
        save_npz(out/(self.group+'_constraints.npz'),substep=ix[0].astype('i2'),
                 world=ix[1].astype('i2'),count=hit[ix],distance_m=dist[ix],includemargin_m=margin[ix],
                 max_efc=force[ix],three=triple[idx],below=below,terminal_z_relative=as_numpy(self.relz)[idx])
        self.csv[self.group]=dict(substeps=self.frames,pen_ground_world_substeps=len(ix[0]),
            triple=int(triple[idx].sum()),center_below=int(below.sum()),with_force=int((force[ix]>1e-6).sum()))
        write_json(out/'ground_detail.json',dict(code=sha(Path(__file__)),groups=self.csv,geoms=self.entries))
        return super().finish(last,age,dropped)


if __name__=='__main__':
    a=run.parse()
    assert a.factor=='length' and a.seed==10139 and a.level in (410,550)
    protocol.Protocol=Observer
    run.main(a)

