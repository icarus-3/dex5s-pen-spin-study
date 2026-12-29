"""CPU audit and trial extraction. Every trial is kept, including invalid first episodes."""
from pathlib import Path
import argparse,json,hashlib
import sys

import numpy as np
import pandas as pd
import design
from design import ROOT,CLIPS,LENS,NOMINAL

sys.path.insert(0,str(ROOT/'abc'))
from analyze import read,write,sha,digest,csv,numpy_dict as npz,validate_trials,CHECKPOINT

def check_bank(path):
    counts=[]
    manifest=read(path/'complete.json')
    assert manifest['checkpoint']==CHECKPOINT
    assert manifest['nominal']==NOMINAL
    assert manifest['settings']['seed']==design.BANK_SEED
    for k,f in manifest['scripts'].items(): verify_source(k,f)
    assert manifest['pairs']['matched']
    assert read(path/'C_audit.json')['intervention']==read(path/'S_audit.json')['intervention']
    for i,l in zip(CLIPS,LENS):
        name=f'clip_{i:03d}'
        f=path/'tapes'/(name+'.npz')
        z=npz(f)
        row=int(z['row'])
        src=manifest['selected'][name]
        a=npz(path/name/'C'/'trials.npz')
        s=npz(path/name/'S'/'trials.npz')
        t=src['all_trials']
        for sample in (a,s): validate_trials(sample,l,t)
        assert a['success'][row]
        assert row in z['donor_successes']
        assert row==src['row']
        assert np.array_equal(np.flatnonzero(a['success']),z['donor_successes'])
        assert int(a['success'].sum())==src['successes']
        assert bool(s['success'][row])==src['selected_self']
        assert int((s['success']&a['success']).sum())==src['self_success']
        assert src['raw_sha']==digest(z['raw'])==str(z['source_action_sha'])
        assert src['filtered_sha']==digest(z['filtered'])
        assert int(z['seed'])==design.BANK_SEED
        assert str(z['checkpoint_sha'])==CHECKPOINT
        assert z['donor_successes'][z['rms_to_mean'].argmin()]==row
        assert np.array_equal(z['frame'],np.arange(-49,l))
        verify_filter(z['raw'],z['filtered'])
        counts.append(dict(clip=name,n=t,ok=src['successes'],self_ok=src['self_success'],
                           donor=row,donor_self=src['selected_self'],sha=sha(f)))
    return counts

def verify_source(k,h):
    for path in (ROOT/'gen'/k,ROOT/'abc'/k,ROOT/'gen'/'revisions'/h/k):
        if path.is_file() and sha(path)==h: return
    raise ValueError(f'unexpected script checksum {k} {h}')

def verify_filter(raw,eff):
    prev=np.zeros_like(eff[0])
    delta=0.
    for a,e in zip(raw,eff):
        out=.7*prev+.3*np.clip(.5*a,-.6,.6)
        diff=np.abs(out-e)
        delta=max(delta,float(np.max(np.where(np.isfinite(diff),diff,0.))))
        prev=e
    assert delta<1e-6,delta
    return delta


def baseline_bridge(path,prior):
    # The previous sheet includes the original randomized mass sweeps.
    old=pd.read_csv(prior/'mass_trials.csv')
    old=old[np.isclose(old.target_g,47.5)].sort_values(['clip','row'])
    w=npz(path/'worlds.npz')
    info=read(path/'meta.json')
    assert info['seed']==8123 and info['per_clip']==128
    compare=old[old.group=='C']
    rows=[]
    for g in ('B','C'):
        x=old[old.group==g]
        y=np.concatenate([npz(path/c/g/'trials.npz')['success'] for c in info['clips']])
        cols={k:float(np.max(np.abs(x[k].to_numpy()-z))) for k,z in
              [('diameter_mm',w['diameter_mm']),('length_mm',w['length_mm']),('com_x_mm',w['com_mm'][:,0]),
               ('mass_g',w['mass_g']),('mu_metal',w['mu'][:,1]),('mu_silicone',w['mu'][:,0])]}
        z=x['success'].to_numpy()
        rows.append(dict(arm=g,n=len(y),previous=int(z.sum()),repeat=int(y.sum()),
                         discordant=int((z!=y).sum()),**cols))
    return rows


def trial_inputs(m,w):
    n=m['per_clip']
    u=n*10
    return dict(clip=np.repeat(CLIPS,n),row=np.tile(np.arange(n),10),world=np.arange(u),
                length_frames=np.repeat(LENS,n),seed=m['seed'],factor=m['factor'],dose=m['level'],
                background=m['background'],n_per_clip=m['per_clip'],
                mass_g=w['mass_g'],diameter_mm=w['diameter_mm'],length_mm=w['length_mm'],
                com_x_mm=w['com_mm'][:,0],mu_pad=w['mu'][:,0],mu_metal=w['mu'][:,1],
                pad_id=w['pad'],torsion_mean_m=w['torsion'].mean(1),slide_mm=m['point']['slide'],
                delay_ticks=int(m['point']['delay']),peak_mg=m['point']['pulse'])


def quat_axis(q):
    x,y,z,w=np.moveaxis(q,-1,0)
    return np.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)),axis=-1)


def validate_physics(m,w,init,ref,split=None,lag=None):
    p=m['point']
    if m['factor']=='thumb':
        assert p==dict(NOMINAL,thumb=float(m['level']))
    elif lag is not None:
        assert lag['mass_g']==m['level'] and m['level'] in (35,150) and m['factor']=='mass'
        assert p==dict(design.settings('mass',lag['mass_g']),delay=lag['delay'])
    else: assert p==design.settings(m['factor'],m['level'])
    def err(x,y):
        return float(np.max(np.abs(np.asarray(x,dtype='d')-y)))
    r,l=w['diameter_mm']*.0005,w['length_mm']*.001
    mass=w['mass_g']*.001
    ix=mass*r**2/2
    iy=mass*(3*r**2+l**2)/12
    if split is not None:
        from splits import LOADS,INERTIAS,SIZES
        values=tuple(split[key] for key in ('mass_g','downward_g','transverse_g','outer_length_mm'))
        assert values in LOADS+INERTIAS+SIZES
        mg,load,trans,long=values
        assert p['mass']==mg and p['length']==long and p['com']==0 and p['diameter']==16
        assert split['source']==sha(ROOT/'gen/split.py')
        assert np.max(abs(iy-split['uniform_inertia'][1]))<1e-8
        assert split['solver_error']<1e-8
        iy=np.full_like(ix,trans*.001*(3*.008**2+.230**2)/12)
        assert np.all((iy/mass-r**2/4>0)&(iy/mass-r**2/4<(l/2)**2))
        if load!=mg:
            assert len(split['arms'])==len(m['groups'])
            grav=split['gravity']
            f=(load-mg)*.001*grav[2]
            assert grav[2]<0 and grav[:2]==[0,0]
            for g in m['groups']:
                val=split['arms'][g]
                assert val['torque_error_Nm']<1e-5
                assert abs(val['actual_z_min_N']-f)<1e-4 and abs(val['actual_z_max_N']-f)<1e-4
    inert=np.stack([ix,iy,iy],axis=-1)
    assert err(np.eye(3)[None]*inert[...,None],w['pen_inertia'])<1e-8
    assert err(mass,w['solver_mass'])<1e-6
    assert err(r,w['solver_size'][:,0])<1e-7
    assert err(l/2,w['solver_size'][:,1])<1e-7
    assert err(w['com_mm']*.001,w['solver_com'])<1e-7
    assert err(w['mass_g'],p['mass'])<1e-4
    intended,got=np.sort(inert,axis=1),np.sort(w['solver_inertia'],axis=1)
    if m['seed']==10131 and p['mass']==350. and m['background']=='random':
        assert m['scripts']['design.py']=='6ef0a04e3158f6687a9191f8f9927f655a67b037468d25029e71580eec521a79'
        assert err(intended,got)<1.5e-8 and np.max(np.abs(intended-got)/intended)<8e-6
    else:
        assert err(intended,got)<1e-8
    assert err(w['solver_hand_friction'][:,:,0],w['slide_actual'])<1e-6
    if m['background']!='random':
        assert err(w['diameter_mm'],p['diameter'])<1e-4
        assert err(w['length_mm'],p['length'])<1e-4
        assert err(w['com_mm'],np.array([p['com'],0.,0.]))<1e-4
        assert err(w['mu'],np.array([p['mu'],p['metal']]))<1e-6
        mu=w['slide_actual']
        pads=np.minimum(abs(mu-p['mu']),abs(mu-p['metal']))
        assert pads.max()<1e-6
        if abs(p['mu']-p['metal'])>1e-5:
            silicone=np.array(['silicone' in s for s in m['hand_geometry']])
            assert silicone.sum()==21 and len(silicone)==44
            assert err(mu,np.where(silicone,p['mu'],p['metal']))<1e-6
    ref0=np.repeat(ref['pen_pose'][0],m['per_clip'],axis=0)
    ax=quat_axis(ref0[:,3:])
    wanted=ref0[:,:3]+ax*(p['slide']*.001)
    pen=init['pen']
    offset_err=err(pen[:,:3],wanted)
    assert offset_err<1e-6,(offset_err,m['factor'],m['level'])
    assert err(quat_axis(pen[:,3:]),ax)<2e-6
    return offset_err


def check_trace(path,g,n,ref,w,d,tape):
    z=npz(path/(g+'_trace.npz'))
    e=z['world'];clip=e//n
    ids=np.arange(len(z['last']))
    assert np.array_equal(d['last_tick'][e],z['last'])
    live=np.arange(len(z['obs']))[:,None]<=z['last']
    assert np.array_equal(np.isfinite(z['obs']).all(-1),live)
    for k in ('eff','target','action','before','after'):
        assert np.array_equal(np.isfinite(z[k]).all(-1),live),k
    ref_obs=ref['command'][:,clip]
    assert np.max(abs(z['obs'][live,:][:,:91]-ref_obs[live]))<1e-6
    raw=z['action'];eff=z['eff']
    e1=verify_filter(raw,eff)
    diff=z['target']-(ref_obs[:,:,:22]+eff-w['encoder_bias'][e])
    e2=float(np.abs(diff[live]).max())
    assert e2<1e-6,e2
    tt=live[1:]
    e3=float(np.abs(z['before'][1:][tt]-z['after'][:-1][tt]).max(initial=0))
    assert e3<1e-5,e3
    if g=='A': assert np.abs(raw[live]).max()==0
    if g=='B':
        for j,c in enumerate(clip):
            stop=z['last'][j]+1
            assert np.array_equal(raw[:stop,j],tape[c]['raw'][:stop])
            assert np.array_equal(eff[:stop,j],tape[c]['filtered'][:stop])
    if g=='C':
        assert z['h3'].shape[-1]==128
        assert z['h1'].shape[-1]==512 and z['h2'].shape[-1]==256
        assert np.array_equal(np.isfinite(z['h3']).all(-1),live)
    # Ground truth trajectory versus recorded errors at the first terminal step.
    pen=z['after'][z['last'],ids,44:51]
    target=ref['pen_pose'][z['last'],clip]
    pos=np.linalg.norm(pen[:,:3]-target[:,:3],axis=1)*100.
    e4=float(np.max(abs(pos-d['pos_end_cm'][e])))
    assert e4<1e-3,e4
    return e1,e2,e3,e4


def check_cell(path,donors,tapes,deep=True):
    m=read(path/'meta.json')
    a=read(path/'complete.json')
    assert sha(path/'meta.json')==a['meta_sha']
    assert m['groups']==a['groups'] and set(a['arms'])==set(m['groups'])
    assert m['checkpoint']==CHECKPOINT and m['weights']==a['weights']==ACTOR_SHA
    assert len(m['donors'])==len(donors)
    for z,d in zip(m['donors'],donors): assert z['sha']==d['sha'] and z['row']==d['donor']
    assert m['seed']!=design.BANK_SEED
    assert m['lengths']==list(LENS) and m['clips']==[d['clip'] for d in donors]
    assert m['control_hz']==50 and m['physics_hz']==200
    for k,h in m['scripts'].items(): verify_source(k,h)
    assert m['plan_sha']==sha(ROOT/'gen/trial_plan.md')
    if m['background']=='clearance':
        gmeta=read(path/'clearance.json')
        assert gmeta['script']==sha(ROOT/'gen/clearance.py')
        aux=path.parents[1]/'geometry'/'start.npz'
        assert gmeta['configuration']==sha(aux)
        q0=np.repeat(npz(aux)['reset'],m['per_clip'],axis=0)
        assert len(gmeta['writes'])>=len(m['groups'])
    if m['factor']=='thumb':
        gmeta=read(path/'grip.json')
        assert gmeta['configuration']==sha(ROOT/'gen/grip.py')
        assert gmeta['slot']==1 and gmeta['deg']==m['level']
        assert len(gmeta['writes'])>=len(m['groups'])
    n=m['per_clip']
    w=npz(path/'worlds.npz')
    assert all(len(x)==n*10 for x in w.values())
    ref=npz(path/'reference.npz')
    t=m['ticks']
    assert t==max(LENS)+49
    strength=0.
    if path.name.startswith('clock'):
        import retime_support
        strength=retime_support.validate(path,tapes,ref)
    elif path.name.startswith('bend'):
        import path_phase
        strength=path_phase.validate(path,tapes,ref)
    elif path.name.startswith('pace'):
        import signed_math
        strength=signed_math.validate(path,tapes,ref)
    elif path.name.startswith('turn'):
        import turn_math
        strength=turn_math.validate(path,tapes,ref)
    else:
        for j,item in enumerate(tapes):
            assert np.array_equal(ref['command'][:LENS[j]+49,j,:22],item['ref'])
    anchor=npz(path/(m['groups'][0]+'_initial.npz'))
    split=read(path/'split.json') if path.name.startswith('split') else None
    mount=read(path/'mount.json') if path.name.startswith('lift') else None
    if mount:
        from floor_geometry import MOUNT,LIFT
        assert mount['code']==sha(ROOT/'gen/mount.py')
        assert tuple(mount['base'])==MOUNT and mount['lift']==LIFT
        assert abs(mount['z']-MOUNT[2]-LIFT)<1e-6
    lag=read(path/'lag.json') if path.name.startswith(('lag','ghost')) else None
    if lag:
        if path.name.startswith('ghost'):
            assert path.name=='ghost%d_10139_mass%d'%(lag['delay'],lag['mass_g'])
            assert lag['script']==sha(ROOT/'gen/dummy_vision.py')
        else:
            assert path.name=='lag%d_10139_mass150'%lag['delay']
            assert lag['script']==sha(ROOT/'gen/heavy_delay.py')
    offset_err=validate_physics(m,w,anchor,ref,split,lag)
    tim=read(path/(m['groups'][0]+'_audit.json'))['timing']
    cam=npz(path/'camera.npz')
    assert digest(cam['age'])==tim['age'] and digest(cam['dropped'])==tim['dropped']
    assert cam['age'].shape==(t,n*10)
    delay=m['point']['delay']
    age=cam['age']
    expected=np.zeros(age.shape[1],dtype=np.int16)
    for i in range(t):
        expected=np.where(cam['dropped'][i],np.minimum(i,expected+1),np.minimum(expected+1,min(i,int(delay))))
        assert np.array_equal(age[i],expected),(i,delay)
    args=trial_inputs(m,w)
    args['thumb_deg']=m['point'].get('thumb',0.)
    args['apparent_load_g']=m['point']['mass'] if split is None else split['downward_g']
    args['Ixx_kgm2']=w['pen_inertia'][:,0,0]
    args['Iyy_kgm2']=w['pen_inertia'][:,1,1]
    args['Izz_kgm2']=w['pen_inertia'][:,2,2]
    args['split']=split is not None
    args['retiming']=strength if path.name.startswith('clock') else 0.
    args['direction_after_mid']=strength if path.name.startswith(('turn','pace')) else np.nan
    args['fork_offset_frames']=0. if path.name.startswith(('turn','pace')) else np.nan
    args['speed_after_fork']=args['direction_after_mid']
    if path.name.startswith('bend'):
        args['fork_offset_frames'],args['speed_after_fork']=path_phase.SETTINGS[strength-1]
    args['lift_m']=mount['lift'] if mount else 0.
    args['com_y_mm']=w['com_mm'][:,1]
    args['com_z_mm']=w['com_mm'][:,2]
    args['gpu']=m['gpu']
    if m['background']=='train_contact':
        low=w['torsion_low'].astype(bool).reshape(-1)
        assert low.sum()==round(.95*n*10)
        collision=np.any(w['torsion']>0,axis=0)
        vals=w['torsion'][low][:,collision]
        assert vals.size and vals.min()>=.0000999 and vals.max()<=.0006001
        args['low_torsion']=low
    else: args['low_torsion']=False
    if path.name.startswith('bg10131'):
        bg=read(path/'background.json')
        assert bg['source']==sha(ROOT/'gen/bg.py') and bg['rng']==m['seed']+960317 and bg['buckets']==64
        assert bg['n']==10*n
    if path.name.startswith('z10131'):
        prev=read(path/'previous.json')
        assert prev['file_sha']==sha(ROOT/'gen/previous.py') and prev['tape']=='s10131_base'
    if (path/'history.npz').exists():
        assert sha(ROOT/'gen/history_capture.py')==read(path/'history.json')['extension']
        assert m['probe'] and 'C' in m['groups']
    parts=[]
    checks=[]
    if m['point']['pulse']>0:
        schedule=npz(path/'pulse.npz')
        args.update(onset=schedule['onset_frame'],quarter=schedule['quarter'],
                    ux=schedule['direction'][:,0],uy=schedule['direction'][:,1],uz=schedule['direction'][:,2])
        assert np.max(abs(np.linalg.norm(schedule['direction'],axis=1)-1))<1e-5
        assert schedule['magnitude']==m['point']['pulse']
    for g in m['groups']:
        p=read(path/(g+'_audit.json'))
        assert p['timing']==tim and p['reference_error']==0
        assert p['arm']==g
        check=p['audit']
        assert all(check[k]==0 for k in ('raw_error','filtered_error','target_error','freeze','pen_external','finger_external'))
        init=npz(path/(g+'_initial.npz'))
        if m['background']=='clearance':
            assert np.max(abs(init['state'][:,:22]-q0))<1e-6
        if m['factor']=='thumb':
            q=init['state'][:,1]
            want=init['obs0'][:,1]+np.deg2rad(m['level'])
            assert np.max(abs(q-want))<2e-6
        err_state=float(np.max(abs(init['state']-anchor['state'])))
        err_obs=float(np.max(abs(init['obs0']-anchor['obs0'])))
        assert err_state<1e-6 and err_obs<1e-5
        assert np.all(init['obs0'][:,-22:]==0)
        d=npz(path/(g+'_trials.npz'))
        for j,l in enumerate(LENS):
            sub={k:v[j*n:(j+1)*n] for k,v in d.items()}
            validate_trials(sub,l,n)
        assert (np.packbits(np.column_stack([d[k] for k in
                    ('clip_completed','time_out','pen_pos_limit','pen_tilt_limit','dropped','unstable')]),axis=-1)
                    [:,0]==d['terminal_bits']).all()
        assert int(d['success'].sum())==p['summary']['success']==a['arms'][g]['summary']['success']
        assert np.array_equal(d['n_live'],d['last_tick']+1)
        assert np.allclose(d['avg_tilt_deg'],d['overall_tilt'],equal_nan=True)
        assert np.allclose(d['avg_pos_cm'],d['overall_pos'],equal_nan=True)
        if g=='A': assert np.all(d['rms_resid_rad']==0)
        if g=='B': assert np.all(d['overall_deviation']==0)
        if m['point']['pulse']>0 or (split and split['mass_g']!=split['downward_g']):
            assert check['force_error_N']<1e-4
            assert check['force_checksum']==read(path/(m['groups'][0]+'_audit.json'))['audit']['force_checksum']
        ex_err=(np.nan,)*4
        if deep and m['traces'] and g in ('A','B','C','S','X','Y','P','J','Z','T','U','V'):
            ex_err=check_trace(path,g,n,ref,w,d,tapes)
            if g=='T':
                import retime_support
                if path.name.startswith('turn'): import turn_math as retime_support
                mt=npz(path/'T_trace.npz')
                for j,l in enumerate(mt['last']):
                    base=tapes[mt['world'][j]//n]['raw']
                    assert np.array_equal(mt['action'][:l+1,j],retime_support.replay(base,strength)[:l+1])
        from floor_geometry import vertical,MOUNT
        zgoal=vertical(ref['pen_pose'].astype(float))[0][d['last_tick'],np.arange(n*10)//n]
        bound=(zgoal-MOUNT[2]+.07)*1000-10*d['pos_end_cm']
        d.update(height_margin_bound_mm=bound,ground_certified=d['dropped']&(bound>.05))
        if mount:
            z_ground=npz(path/(g+'_ground.npz'))
            assert np.array_equal(d['dropped'],z_ground['three']|z_ground['below'])
            assert (z_ground['three']|~d['ground_certified']).all()
            measured_margin=z_ground['relative_z_m'][d['last_tick'],np.arange(n*10)]*1000+70.
            assert (measured_margin>=bound-.05).all()
            d.update(ground_three=z_ground['three'],below_palm=z_ground['below'],
                     ground_ever=z_ground['touch'].any(0))
        checks.append(dict(job=path.name,arm=g,n=n*10,success=d['success'].sum(),
            unstable=d['unstable'].sum(),overflow=d['overflow'].sum(),state_error=err_state,
            obs_error=err_obs,slide_error_m=offset_err,trace_filter_err=ex_err[0],
            trace_target_err=ex_err[1],next_state_err=ex_err[2],pos_error_cm=ex_err[3],
            raw_error=check['raw_error'],filtered_error=check['filtered_error'],
            target_error=check['target_error'],force_error_N=check.get('force_error_N',0),
            reference_error=p['reference_error'],age_mean_ticks=cam['age'].mean(),
            dropout_fraction=cam['dropped'].mean(),seconds=p['seconds']))
        parts.append(pd.DataFrame(dict(job=path.name,arm=g,**args,**d)))
    keys=['sol','encoder_bias','kp','kd','armature','hand_mass','friction_static','friction_dynamic',
          'pad','hand_inertia','torque_limit','torsion','rolling']
    hashed={k:digest(w[k]) for k in ('mass_g','length_mm','diameter_mm','mu','com_mm')}
    descriptors=dict(job=path.name,background=m['background'],n=m['per_clip']*10,seed=m['seed'],
        factor=m['factor'],level=m['level'],point=m['point'],ref=digest(ref['command'],ref['pen_pose']),
        hand=digest(*[w[k] for k in keys]),tim=tim,grid=hashed,init=anchor,
        exposure=m['point']['delay'],age=tim['age'],epa=m['epa'],n_traces=m['traces'],lift=args['lift_m'],strength=strength)
    return pd.concat(parts,ignore_index=True),descriptors,checks


ACTOR_SHA='67c6abb4fbfa1d8e833e5cc21f46bfd81c647ecd185e445b3e52b261e03a1842'


def pairing(items):
    from collections import defaultdict
    by=defaultdict(list)
    for obj in items: by[(obj['seed'],obj['n'],obj['background'])].append(obj)
    rows=[]
    for (seed,n,kind),group in by.items():
        root=next((x for x in group if x['job']==f's{seed}_base'),next((x for x in group if x['factor']=='base'),group[0]))
        for obj in group:
            k=obj['factor']
            if obj['strength']!=root['strength']: assert obj['ref']!=root['ref']
            else: assert obj['ref']==root['ref']
            assert obj['hand']==root['hand'], ('hand',obj['job'],root['job'])
            for name in ('rng','frame','dropped'): assert obj['tim'][name]==root['tim'][name],(obj['job'],name)
            if obj['exposure']==root['exposure']: assert obj['age']==root['age']
            # Check the single-coordinate restriction on all realized background arrays.
            for name in ('mass','length','diameter','mu','com'):
                if name in (k,root['factor']): continue
                key=dict(mass='mass_g',length='length_mm',diameter='diameter_mm',mu='mu',com='com_mm')[name]
                assert obj['grid'][key]==root['grid'][key],(obj['job'],name)
            state=obj['init']['state']-root['init']['state']
            obs=obj['init']['obs0']-root['init']['obs0']
            state[:,46]-=obj['lift']-root['lift']
            if k=='thumb' or root['factor']=='thumb':
                dx=np.deg2rad(obj['point'].get('thumb',0.)-root['point'].get('thumb',0.))
                state[:,1]-=dx
                obs[:,92]-=dx
            if k=='slide' or root['factor']=='slide':
                state[:,44:47]=0
                obs[:,135:138]=0
            ds=float(abs(state).max()); do=float(abs(obs).max())
            assert ds<1e-6 and do<1e-5,(obj['job'],ds,do)
            rows.append(dict(job=obj['job'],anchor=root['job'],seed=seed,n=n,background=kind,
                factor=k,level=obj['level'],same_hand=True,same_dropout=True,
                same_age=obj['age']==root['age'],same_rng=True,same_ref=obj['ref']==root['ref'],clock_warp=obj['strength'],
                other_state_max=ds,other_obs_max=do,epa=obj['epa'],n_traces=obj['n_traces']))
    return rows


def harvest(data,out,deep=False,minimal=False,only=None):
    donors=check_bank(data/'bank')
    tapes=[npz(data/'bank'/'tapes'/(z['clip']+'.npz')) for z in donors]
    out.mkdir(exist_ok=True,parents=True)
    csv(out/'donors.csv',donors)
    parts=[]; desc=[]; checks=[]
    for x in sorted((data/'runs').glob('*/complete.json')):
        path=x.parent
        if path.name=='cross' or (only and path.name not in only): continue
        frame,info,c=check_cell(path,donors,tapes,deep)
        parts.append(frame); desc.append(info); checks.extend(c)
    pairs=pairing(desc)
    csv(out/'pairing.csv',pairs)
    csv(out/'audit.csv',checks)
    dataf=pd.concat(parts,ignore_index=True)
    if not minimal:
        csv(out/'trials.csv',dataf)
    print('OK',len(desc),'settings',len(checks),'arms',len(dataf),'trials',
          int(dataf['unstable'].sum()),'unstable',int(dataf['overflow'].sum()),'overflow')
    return dataf


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,default=ROOT/'tables')
    parser.add_argument('--deep',action='store_true')
    parser.add_argument('--only',nargs='+')
    a=parser.parse_args()
    harvest(a.data,a.out,a.deep,only=a.only)
