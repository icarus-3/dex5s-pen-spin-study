"""An immutable reference point with all other policy inputs randomized as specified."""
from pathlib import Path

NOMINAL = dict(mass=35., diameter=16., length=230., com=0.,
               mu=.3+.4*32/63, metal=.1+.2*32/63, slide=0., delay=1., pulse=0.)
LIMITS = dict(mass=(20.,75.),diameter=(14.5,18.5),length=(195.,255.),com=(-35.,35.),
              mu=(.3,.7),metal=(.1,.3),slide=(-35.,35.),delay=(1.,1.),pulse=(1.,2.))
CLIPS = (1,2,4,5,6,7,8,9,10,11)
LENS = (471,880,675,645,703,643,666,673,666,680)
ROOT = Path(__file__).resolve().parents[1]
BANK_SEED=271828


def settings(factor,level):
    point=NOMINAL.copy()
    if factor!='base':
        if factor not in point: raise ValueError(factor)
        point[factor]=float(level)
    assert point['mass']>0 and point['diameter']>0 and point['length']>0
    assert abs(point['com'])<point['length']/2 and point['mu']>=0 and point['metal']>=0
    assert int(point['delay'])==point['delay'] and 1<=point['delay']<=50
    return point


def epa_capacity(size=64):
    """Same collision code. Increase ONLY the per-process EPA horizon storage."""
    from mujoco_warp._src import collision_convex as convex
    import inspect
    assert convex.MJ_MAX_EPAHORIZON in (24,size)
    fn=inspect.unwrap(convex.convex_narrowphase)
    assert 'd.naccdmax, MJ_MAX_EPAHORIZON' in inspect.getsource(fn)
    convex.MJ_MAX_EPAHORIZON=size
    assert fn.__globals__['MJ_MAX_EPAHORIZON']==size
    return size


def configured(config,args):
    """Use stock startup and measurement code. Keep RNG consumption constant across doses."""
    from evaluate import evaluation_config
    from unitree_dex5s_pen_spin.assets.pen import PEN_MASS_KG,PEN_LENGTH_M,PEN_DIAMETER_M
    assert (PEN_MASS_KG,PEN_LENGTH_M,PEN_DIAMETER_M)==(.035,.230,.016)
    assert config['pen_mass_range_g']==[20.,75.] and config['pen_diameter_range_mm']==[14.5,18.5]
    assert config['dex5s_silicone_sliding_friction']==[.3,.5,.7]
    assert config['dex5s_metal_sliding_friction']==[.1,.2,.3]
    assert args.disturbance==0
    p=settings(args.factor,args.level)
    cfg=evaluation_config(config,args)
    e=cfg.events
    geometry=e['pen_dimensions'].params
    assert geometry['total_length_range_m']==(.195,.255)
    cm=e['pen_com_dr'].params['com_range']
    assert cm=={'x':(-.035,.035),'y':(-.0004,.0004),'z':(-.0004,.0004)}
    camera=cfg.observations['policy'].object_pose.params
    assert camera['delay_ticks']==(1,1) and camera['dropout_prob']==.05
    contact=e['dex5s_contact'].params
    if args.background=='train_contact':
        contact.update(low_torsion_fraction=config['dex5s_low_torsion_fraction'],
                       low_torsion_range=tuple(config['dex5s_low_torsion_range_m']))
    if args.background in ('random','bridge'):
        assert args.factor=='mass'
    else:
        geometry['diameter_range_m']=(p['diameter']/1000,)*2
        geometry['total_length_range_m']=(p['length']/1000,)*2
        cm.update(x=(p['com']/1000,)*2, y=(0.,0.), z=(0.,0.))
        # Both coefficients are fixed using identical code paths at every level.
        contact.update(silicone_sliding_friction=(p['mu'],)*3,metal_sliding_friction=(p['metal'],)*3)
    e['pen_mass_dr'].params['mass_distribution_params']=(p['mass']/(1000*PEN_MASS_KG),)*2
    # Keep official perturbation clocks and motor freezes at 0. Only the axial coordinate changes.
    reset=e['reset_pen_state'].params
    reset.update(curriculum_term=None,pen_slide_range=(p['slide']/1000,)*2,pen_twist_range=(0.,0.))
    camera['delay_ticks']=(int(p['delay']),)*2
    return cfg


def physical(env,p,background):
    import torch
    import warp as wp
    from abc_eval import physics
    from unitree_dex5s_pen_spin.backend.runtime import shape_field
    out=physics(env)
    robot,pen=env.scene["robot"],env.scene["object"]
    sh=robot.indexing.shape_ids
    solver=env._physics_bridge.solver.mjw_model
    out.update(pad=env.dex5s_pad_buckets,
               hand_inertia=robot.data.body_inertia.torch,
               torque_limit=env.actuator_force_limit,
               pen_inertia=pen.data.body_inertia.torch.reshape(-1,3,3),
               slide_actual=shape_field(env,robot,'shape_material_mu')[:,sh],
               torsion=shape_field(env,robot,'shape_material_mu_torsional')[:,sh],
               rolling=shape_field(env,robot,'shape_material_mu_rolling')[:,sh])
    if hasattr(env,'dex5s_low_torsion_worlds'):
        out['torsion_low']=env.dex5s_low_torsion_worlds
    m,r,l=out["mass_g"]*.001,out["diameter_mm"]*.0005,out["length_mm"]*.001
    axial=m*r.square()/2
    trans=m*(3*r.square()+l.square())/12
    expected=torch.diag_embed(torch.stack((axial,trans,trans),-1))
    check={}
    def diff(key,x,y,tol):
        x=x.reshape(-1)
        y=torch.as_tensor(y,dtype=x.dtype,device=x.device).reshape(-1)
        check[key]=float((x-y).abs().max())
        assert check[key] < tol,(key,check[key],tol)
    diff('mass_g',out['mass_g'],p['mass'],.0001)
    diff('inertia',out['pen_inertia'],expected,1e-8)
    if background not in ('random','bridge'):
        diff('diameter_mm',out['diameter_mm'],p['diameter'],1e-4)
        diff('length_mm',out['length_mm'],p['length'],1e-4)
        diff('com_axial_mm',out['com_mm'][:,0],p['com'],1e-4)
        diff('com_radial_mm',out['com_mm'][:,1:],0.,1e-5)
        diff('pad_mu',out['mu'][:,0],p['mu'],1e-6)
        diff('metal_mu',out['mu'][:,1],p['metal'],1e-6)
    # Inspect Newton/MJWarp's live data, in addition to the authoring state.
    bid=int(pen.indexing.body_ids[0]); gid=int(pen.indexing.geom_ids[0])
    out['solver_mass']=wp.to_torch(solver.body_mass)[:,bid]
    out['solver_size']=wp.to_torch(solver.geom_size)[:,gid]
    out['solver_com']=wp.to_torch(solver.body_ipos)[:,bid]
    out['solver_inertia']=wp.to_torch(solver.body_inertia)[:,bid]
    out['solver_hand_friction']=wp.to_torch(solver.geom_friction)[:,robot.indexing.geom_ids]
    diff('solver_m_kg',out['solver_mass'],m,1e-6)
    diff('solver_radius_m',out['solver_size'][:,0],r,1e-7)
    diff('solver_half_length_m',out['solver_size'][:,1],l*.5,1e-7)
    diff('solver_com_m',out['solver_com'],out['com_mm']*.001,1e-7)
    # Audit-only revision for the heaviest heterogeneous background.
    actual=out['solver_inertia'].sort(-1).values
    wanted=torch.stack((axial,trans,trans),-1).sort(-1).values
    assert p['mass']==350. and background=='random'
    check['solver_inertia_relative']=float(((actual-wanted).abs()/wanted).max())
    assert check['solver_inertia_relative']<8e-6
    diff('solver_inertia',actual,wanted,1.5e-8)
    for j,k in enumerate(['slide_actual','torsion','rolling']):
        diff('solver_'+k,out['solver_hand_friction'][:,:,j],out[k],1e-6)
    return out,check
