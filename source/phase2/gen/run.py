"""Single-factor physical generalization on paired worlds. Run in the pinned Unitree environment."""
import argparse,sys,time
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import numpy as np
import warp as wp

import abc_eval as base
import packed_eval as packed
import pulse_eval
from abc_eval import save_npz,write_json,digest,as_numpy,sha
import design,protocol

METRICS=('pos','tilt','energy','contacts','sat','speed','deviation','raw_bound','lag','omega','v','radial')


def stats(b,flags,terminal,timeout,data,overflow):
    """Score the first episode only using the previous, independently tested scorer."""
    from collections import defaultdict
    by_col=defaultdict(list)
    flags,terminal,timeout,overflow=map(as_numpy,(flags,terminal,timeout,overflow))
    data={k:as_numpy(v) for k,v in data.items()}
    for j,sl in enumerate(b.slices):
        length=int(b.length[j]); t=length+49
        x={k:v[:t,sl] for k,v in data.items()}
        d=base.score(np.arange(-49,length,dtype=np.int32),length,flags[:t,sl],terminal[:t,sl],
                     timeout[:t,sl],x['pos'],x['tilt'],x['energy'])
        for k,a in d.items():
            if k not in ('frames','pos_cm','tilt_deg'): by_col[k].append(a)
        end=d['last_tick']
        ticks=np.arange(t)[:,None]
        live=ticks<=end
        by_col['overflow'].append(((overflow[:t,sl]!=0)&live).any(0))
        by_col['terminal_bits'].append(np.packbits(flags[:t,sl],axis=-1)[:,:,0][end,np.arange(b.reps)])
        for k in ('pos','tilt','contacts','sat','speed','deviation','raw_bound','lag','omega','v','radial'):
            a=x[k]
            # Avoid survivor conditioning when reporting fractions of the first 0.2 s that are observed.
            for name,mask in (('overall',live),('early',live&(ticks<10)),('hold',live&(ticks<49)),
                              ('pre',live&(ticks>=end-10)&(ticks<end)),
                              ('motion',live&(ticks>=49))):
                denom=mask.sum(0)
                val=np.where(mask,a,0.).sum(0,dtype=np.float64)/np.maximum(denom,1)
                by_col[f'{name}_{k}'].append(np.where(denom,val,np.nan))
            by_col['end_'+k].append(a[end,np.arange(b.reps)])
        by_col['hold_posmax'].append(np.where(live&(ticks<49),x['pos'],0.).max(0))
        by_col['hold_speedmax'].append(np.where(live&(ticks<49),x['v'],0.).max(0))
        by_col['flying_pre'].append(((x['contacts']==0)&(ticks>=end-10)&(ticks<end)).sum(0))
        by_col['n_live'].append(live.sum(0))
    return {k:np.concatenate(x) for k,x in by_col.items()}


def summarize(d):
    return dict(success=int(d['success'].sum()),survival=float(d['survival'].mean()),
                position=int(d['pen_pos_limit'].sum()),tilt=int(d['pen_tilt_limit'].sum()),
                drop=int(d['dropped'].sum()),hold=int(d['hold_failure'].sum()),
                unstable=int(d['unstable'].sum()),overflow=int(d['overflow'].sum()),n=len(d['success']))


def run_arm(env,ctl,b,intervention,g):
    start=time.monotonic()
    gpu,t,n=b.gpu,b.ticks,b.n
    obs=b.reset(env)
    init,obs0=packed.audit_initial(env,ctl,b,obs)
    init_pen=protocol.pen_in_hand(env).clone()
    env_physics=base.physics(env)
    geo=digest(*env_physics.values())
    intervention.start(g,obs)
    def array(dtype=torch.float32):
        return torch.empty((t,n),device=gpu,dtype=dtype)
    flags=torch.empty(t,n,len(base.TERMS),device=gpu,dtype=torch.bool)
    done=array(torch.bool); timeout=array(torch.bool)
    frame=array(torch.int16); age=array(torch.int16); dropped=array(torch.bool)
    metrics={k:array() for k in METRICS}
    overflow=array(torch.int32)
    referr=torch.empty((t,2),device=gpu)
    pen=env.scene['object'].data
    for i in range(t):
        frame[i].copy_(ctl.motion.time_steps)
        age[i].copy_(ctl.camera._age)
        dropped[i].copy_(ctl.camera._dropped)
        referr[i,0]=(obs[:,:91]-b.tile(intervention.ref[i])).abs().amax()
        referr[i,1]=(ctl.motion.joint_pos-b.tile(b.ref[i])).abs().amax()
        true=protocol.pen_in_hand(env)
        # Deployment observation error in the nonlinear encoding actually seen by C.
        from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.observations import encode_pen_pose
        metrics['lag'][i].copy_((obs[:,135:138]-encode_pen_pose(true)[:,:3]).norm(dim=1)*1000)
        a=intervention.act(i,obs)
        next_obs,_,done[i],timeout[i],_=env.step(a)
        obs=next_obs['policy']
        for j,k in enumerate(base.TERMS): flags[i,:,j].copy_(ctl.terms.get_term(k))
        eff=ctl.a.processed_action
        contacts=intervention.after(i,a,eff)
        values=env.metrics_manager.values
        metrics['pos'][i].copy_(values['pen_pos_err_cm'])
        metrics['tilt'][i].copy_(values['pen_tilt_err_deg'])
        metrics['speed'][i].copy_(values['finger_speed_rms'])
        metrics['sat'][i].copy_(values['torque_sat_ratio'])
        metrics['contacts'][i].copy_(contacts)
        metrics['energy'][i].copy_(eff.square().mean(-1))
        metrics['deviation'][i].copy_((eff-b.tile(b.filt[i])).square().mean(-1).sqrt())
        metrics['raw_bound'][i].copy_((a.abs()>=.95).float().mean(-1))
        vel=pen.root_link_vel_w.torch
        metrics['omega'][i].copy_(vel[:,3:].norm(dim=1))
        metrics['v'][i].copy_(vel[:,:3].norm(dim=1))
        metrics['radial'][i].copy_(protocol.pen_in_hand(env)[:,:3].norm(dim=1)*1000)
        overflow[i].copy_(intervention.overflow)
        if (i+1)%300==0:
            print('TICK',g,i+1,'elapsed',round(time.monotonic()-start,1),flush=True)
    rng=digest(torch.cuda.get_rng_state())
    assert torch.equal(frame,torch.arange(-49,t-49,device=gpu)[:,None].expand(t,n))
    assert not float(referr.max()),referr.max()
    assert torch.equal(ctl.motion.trajectory_ids,b.ids)
    assert geo==digest(*base.physics(env).values())
    d=stats(b,flags,done,timeout,metrics,overflow)
    result=summarize(d)
    valid=d['last_tick']
    active=torch.arange(t,device=gpu)[:,None]<=torch.as_tensor(valid,device=gpu)
    if b.args.series:
        # Archive diagnostically useful series in half precision. First-event scores are FP32.
        a={k:as_numpy(v.masked_fill(~active,torch.nan).half()) for k,v in metrics.items()
           if k in ('pos','tilt','sat','contacts','omega','v')}
        save_npz(b.args.out/(g+'_series.npz'),**a)
    save_npz(b.args.out/(g+'_trials.npz'),**d)
    save_npz(b.args.out/(g+'_initial.npz'),state=init,obs0=obs0,pen=init_pen)
    checks=intervention.finish(valid,as_numpy(age),as_numpy(dropped))
    timing=dict(frame=digest(frame),age=digest(age),dropped=digest(dropped),rng=rng,worlds=geo)
    if g==b.args.groups[0]:
        save_npz(b.args.out/'camera.npz',age=age,dropped=dropped)
    info=dict(arm=g,summary=result,audit=checks,timing=timing,reference_error=float(referr.max()),
              peak_torch_MiB=round(torch.cuda.max_memory_allocated()/2**20,2),
              seconds=round(time.monotonic()-start,3))
    write_json(b.args.out/(g+'_audit.json'),info)
    print('RESULT',g,result,'sec',info['seconds'],flush=True)
    return NS(init=init,obs=obs0,timing=timing,info=info)


@torch.no_grad()
def main(a):
    from isaaclab.app import launch_simulation
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.curriculum import curriculum_progress
    assert base.sha(base.CHECKPOINT)==base.CHECKPOINT_SHA
    a.clips=None; a.examples=0; a.replicate=0; a.poses=False
    a.disturbance=0; a.num_envs=a.per_clip*10
    point=design.settings(a.factor,a.level)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists(): raise FileExistsError(out)
    torch.manual_seed(a.seed)
    wp.set_device("cuda:0")
    actor,c=base.load_policy(base.CHECKPOINT,"cuda:0")
    actor.requires_grad_(False)
    weights=digest(*actor.state_dict().values())
    assert not actor.training and not any(z.requires_grad for z in actor.parameters())
    design.epa_capacity(a.epa)
    cfg=design.configured(c,a)
    with launch_simulation(cfg):
        env=cfg.class_type(cfg,device='cuda:0')
        try:
            ctl=base.context(env)
            b=packed.ClipBatch(env,ctl,a)
            assert tuple(b.length)==design.LENS
            assert list(ctl.layout.values())==[91,22,22,6,22]
            env.reward_callbacks.append(lambda:env.reset_buf.zero_())
            w,check=design.physical(env,point,a.background)
            part=protocol.Protocol(env,ctl,b,actor,point)
            meta=dict(seed=a.seed,factor=a.factor,level=a.level,point=point,per_clip=a.per_clip,
                background=a.background,checkpoint=base.CHECKPOINT_SHA,weights=weights,
                groups=a.groups,layout=ctl.layout,contact_links=list(part.contact_sensor.primary_names),
                hand_geometry=list(env.scene["robot"].geom_names),
                joint_names=list(ctl.motion.joint_names),control_hz=1/env.step_dt,physics_hz=1/env.physics_dt,
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,warp=wp.__version__,numpy=np.__version__,
                scripts={Path(f).name:sha(Path(f)) for f in (__file__,design.__file__,protocol.__file__,
                         base.__file__,packed.__file__,pulse_eval.__file__)},
                plan_sha=sha(Path(__file__).with_name('trial_plan.md')),epa=a.epa,validation=check,
                traces=a.traces,probe=a.probe,series=a.series,yoked=a.yoked.name if a.yoked else None,
                keepfactual=a.keepfactual,**b.manifest())
            write_json(out/'meta.json',meta)
            save_npz(out/'worlds.npz',**w)
            save_npz(out/'reference.npz',command=part.ref,pen_pose=part.ref_pose)
            print('START',a.factor,a.level,a.seed,a.background,a.groups,'checks',check,flush=True)
            anchor=None
            reports={}
            for g in a.groups:
                r=run_arm(env,ctl,b,part,g)
                assert curriculum_progress(env,'disturbance_curriculum')==0.
                if anchor is None: anchor=r
                assert r.timing==anchor.timing
                err_init=float((r.init-anchor.init).abs().max())
                err_obs=float((r.obs-anchor.obs).abs().max())
                assert err_init<1e-6 and err_obs<1e-5, (err_init,err_obs)
                reports[g]=dict(summary=r.info['summary'],seconds=r.info['seconds'],
                                err_init=err_init,err_obs=err_obs)
                write_json(out/'progress.json',reports)
            assert weights==digest(*actor.state_dict().values())
            assert base.sha(base.CHECKPOINT)==base.CHECKPOINT_SHA
            write_json(out/'complete.json',dict(groups=a.groups,arms=reports,weights=weights,
                                               meta_sha=sha(out/'meta.json')))
            print('FINAL',out,flush=True)
        finally:
            env.close()


def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--factor',choices=['base',*design.NOMINAL],required=True)
    p.add_argument('--level',type=float,default=0.)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bank',type=Path,default=design.ROOT/'bank')
    p.add_argument('--oldbank',type=Path,default=design.ROOT/'results/bank')
    p.add_argument('--per-clip',type=int,default=32)
    p.add_argument('--groups',nargs='+',default=['C','B','A'])
    p.add_argument('--background',choices=['nominal','train_contact','random'],default='nominal')
    p.add_argument('--traces',type=int,default=1)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--series',action='store_true')
    p.add_argument('--keepfactual',action='store_true')
    p.add_argument('--yoked',type=Path)
    p.add_argument('--epa',type=int,choices=[24,64],default=64)
    a=p.parse_args()
    assert a.per_clip>0 and 0<=a.traces<=a.per_clip
    assert not a.keepfactual or (a.factor=='base' and a.groups[0]=='C')
    if {'S','X','Y'}&set(a.groups):
        assert (a.keepfactual and a.groups[0]=='C') or a.yoked
    assert len(a.groups)==len(set(a.groups))
    return a


if __name__=='__main__':
    main(parse())
