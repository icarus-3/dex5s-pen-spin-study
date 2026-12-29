"""Verify received delayed observations against the historical simulated pose."""
import numpy as np
from design import ROOT,CLIPS,LENS
from collect import npz,read,csv,quat_axis
import pandas as pd
from stats import contrast,IDS

def errors(path,g='C'):
    m=read(path/'meta.json')
    if not (path/(g+'_trace.npz')).exists():return None
    wanted=['obs','world','before','last','age','dropped']
    with np.load(path/(g+'_trace.npz')) as f:z={k:f[k] for k in wanted}
    cam=npz(path/'camera.npz')
    t,j=np.where(np.arange(len(z['age']))[:,None]<=z['last'])
    world=z['world'][j]
    age=z['age'][t,j]
    assert np.array_equal(age,cam['age'][t,world])
    assert np.array_equal(z['dropped'][t,j],cam['dropped'][t,world])
    prior=t-age
    assert prior.min()==0
    packet=z['obs'][t,j,135:141].astype('d')
    assert abs(packet[:,:3]).max()<.25
    center=.25*np.arctanh(packet[:,:3]*4)
    axis=packet[:,3:]
    assert np.max(np.abs(np.linalg.norm(axis,axis=1)-1))<1e-4
    def residual(tick):
        pose=z['before'][tick,j,44:51].astype('d')
        delta=(center-pose[:,:3])*1e3
        angular=np.degrees(np.arccos(np.clip((axis*quat_axis(pose[:,3:])).sum(1),-1,1)))
        return np.linalg.norm(delta,axis=1),np.max(abs(delta),axis=1),angular
    delayed,maxed,angle=residual(prior)
    current,_,now=residual(t)
    # Each translated Cartesian component receives at most 8 mm bias and 2 mm
    # jitter. Angle is bounded by the sum of two magnitudes, up to FP error.
    assert maxed.max()<10.005 and angle.max()<np.degrees(.065)+.005, (path,maxed.max(),angle.max())
    # When the camera reuses an earlier frame, its noisy packet is identical.
    repeat=(t>0)&(prior==(t-1-z['age'][t-1,j]))
    assert np.array_equal(packet[repeat],z['obs'][t[repeat]-1,j[repeat],135:141])
    active=t>=49
    if not active.any():return None
    def summary(index):
        return dict(steps=index.sum(),age_ms=age[index].mean()*20,
            lag_error_mm=delayed[index].mean(),lag_error_max_component_mm=maxed[index].max(),
            lag_orientation_deg=angle[index].mean(),lag_orientation_max_deg=angle[index].max(),
            current_error_mm=current[index].mean(),current_orientation_deg=now[index].mean(),
            current_over_30deg=(now[index]>30).mean(),recycled=repeat[index].mean())
    return dict(job=path.name,arm=g,seed=m['seed'],ms=m['point']['delay']*20,
                trajectories=len(z['world']),**summary(active))

def audit(root,out):
    rows=[];paired=[]
    for seed,prefix in [(10021,'s10021_'),(10139,'v10139_')]:
        paths=[root/'runs'/('s%d_base'%seed)]+sorted((root/'runs').glob(prefix+'delay*'))
        if not (paths[0]/'complete.json').exists():continue
        baseline={a:npz(paths[0]/(a+'_trials.npz')) for a in 'ABC'}
        for d in paths:
            if not (d/'complete.json').exists():continue
            meta=read(d/'meta.json')
            n=meta['per_clip']
            tab=pd.MultiIndex.from_arrays([np.full(n*10,seed),np.repeat(CLIPS,n),np.tile(np.arange(n),10)],names=IDS)
            for a in 'ABC':
                check=errors(d,a)
                if check:rows.append(check)
                x=npz(d/(a+'_trials.npz'))
                y=baseline[a]
                pair=contrast(pd.Series(x['success'].astype(int),index=tab),pd.Series(y['success'].astype(int),index=tab))
                paired.append(dict(job=d.name,arm=a,seed=seed,ms=20*meta['point']['delay'],
                   different_stop=(x['last_tick']!=y['last_tick']).sum(),
                   exact_trace_summary=np.array_equal(x['avg_pos_cm'],y['avg_pos_cm']),
                   mean_lag_encoded_mm=x['overall_lag'].mean(),**pair))
    if rows:
        csv(out/'delayed_packets.csv',rows);csv(out/'delay_vs_first.csv',paired)
    return pd.DataFrame(rows),pd.DataFrame(paired)


def heavy(root,out):
    from stats import strata,signal_ci
    targets=(1,2,3,5,8,12,20,30)
    table=[];packets=[];detail=[]
    data={}
    for m in (35,150):
        first=root/'runs'/('s10139_base' if m==35 else 's10139_mass150')
        phys=npz(first/'worlds.npz')
        for d in targets:
            p=first if d==1 else root/'runs'/('v10139_delay%d'%d if m==35 else 'lag%d_10139_mass150'%d)
            z=npz(p/'worlds.npz')
            assert all(np.array_equal(z[k],phys[k]) for k in phys),(p,m,d)
            cam=npz(p/'camera.npz')
            if m==150:
                other=root/'runs'/('s10139_base' if d==1 else 'v10139_delay%d'%d)
                q=npz(other/'camera.npz')
                assert all(np.array_equal(cam[k],q[k]) for k in q)
                pk=errors(p)
                if pk:packets.append(pk)
            trial=npz(p/'C_trials.npz')
            idx=pd.MultiIndex.from_arrays([np.full(640,10139),np.repeat(CLIPS,64),np.tile(np.arange(64),10)],names=IDS)
            data[(m,d)]=pd.Series(trial['success'].astype(int),index=idx)
    for t in targets:
        a,b=data[35,t],data[150,t]
        u,v=data[35,1],data[150,1]
        light=contrast(a,u);heavy=contrast(b,v)
        interaction=(b-v)-(a-u)
        lo,hi=signal_ci(interaction,strata(a.index))
        flo,fhi=signal_ci(interaction,strata(a.index),reps=50000,quantiles=(.025/7,1-.025/7))
        table.append(dict(ms=t*20,ticks=t,n=len(a),ok35=int(a.sum()),ok150=int(b.sum()),
                 rate35=a.mean(),rate150=b.mean(),interaction=interaction.mean(),lo=lo,hi=hi,
                 family_lo=flo,family_hi=fhi,
                 **{f'{k}35':light[k] for k in ['diff','lo','hi','better','worse']},
                 **{f'{k}150':heavy[k] for k in ['diff','lo','hi','better','worse']}))
        for c in CLIPS:
            ix=interaction.index.get_level_values('clip')==c
            detail.append(dict(ms=t*20,clip=c,n=ix.sum(),rate35=a[ix].mean(),rate150=b[ix].mean(),
                     interaction=interaction[ix].mean()))
    csv(out/'delay_heavy.csv',table)
    csv(out/'delay_heavy_clips.csv',detail)
    csv(out/'delay_heavy_packets.csv',packets)
    return pd.DataFrame(table)


def proxy_packets(path,g):
    meta=read(path/'meta.json')
    q=read(path/'proxy.json')[g]
    assert q['signal']==('reference' if g=='U' else 'initial_reference')
    cam=npz(path/'camera.npz')
    target=npz(path/'reference.npz')['pen_pose']
    real=npz(path/(g+'_proxy.npz'))['camera']
    z=npz(path/(g+'_trace.npz'))
    ok=np.arange(len(real))[:,None]<=z['last']
    assert np.array_equal(real[:,z['world']][ok],z['obs'][ok][:,135:141])
    t,w=np.where(np.arange(len(real))[:,None]<=npz(path/(g+'_trials.npz'))['last_tick'])
    packet=real[t,w]
    src=t-cam['age'][t,w]
    index=src if g=='U' else np.zeros_like(src)
    truth=target[index,w//meta['per_clip']].astype('d')
    center=.25*np.arctanh(packet[:,:3].astype('d')*4)
    axis=packet[:,3:].astype('d')
    delta=np.max(abs(center-truth[:,:3]))*1e3
    ang=np.degrees(np.arccos(np.clip((axis*quat_axis(truth[:,3:])).sum(-1),-1,1))).max()
    assert delta<10.005 and ang<np.degrees(.065)+.005,(path,delta,ang)
    repeated=(t>0)&(src==(t-1-cam['age'][t-1,w]))
    assert np.array_equal(packet[repeated],real[t[repeated]-1,w[repeated]])
    return dict(job=path.name,arm=g,mass_g=meta['level'],delay=q['delay'],n=len(t),
                position_component_max_mm=delta,angle_max_deg=ang,repeated=repeated.sum())

def virtual(root,out):
    from stats import signal_ci,strata
    rows=[];cal=[];groups=[];clips=[]
    def source(m,d,g):
        if g in 'UV': return root/'runs'/('ghost%d_10139_mass%d'%(d,m))
        if m==35:
            name='s10139_base' if d==1 else 'v10139_delay30'
        else: name='s10139_mass150' if d==1 else 'lag30_10139_mass150'
        return root/'runs'/name
    idx=pd.MultiIndex.from_arrays([np.full(640,10139),np.repeat(CLIPS,64),np.tile(np.arange(64),10)],names=IDS)
    for m in (35,150):
        stat={}
        for d in (1,30):
            ref=source(m,d,'C')
            ghost=source(m,d,'U')
            phys=npz(ref/'worlds.npz'); alt=npz(ghost/'worlds.npz')
            assert all(np.array_equal(phys[k],alt[k]) for k in phys)
            assert all(read(ref/'C_audit.json')['timing'][k]==read(ghost/'U_audit.json')['timing'][k]
                        for k in ('age','frame','rng','dropped','worlds'))
            labels='CU'+('V' if d==1 else '')+('B' if m==35 or d==1 else '')
            for g in labels:
                path=source(m,d,g)
                if g in 'UV':
                    cal.append(proxy_packets(path,g))
                    a=npz(path/(g+'_proxy.npz'))['camera']
                    b=npz(source(35,d,g)/(g+'_proxy.npz'))['camera']
                    assert np.array_equal(a,b),(g,m,d)
                obj=npz(path/(g+'_trials.npz'))
                v=pd.Series(obj['success'].astype(int),index=idx)
                stat[g+str(d)]=v
                rows.append(dict(mass=m,ms=d*20,arm=g,n=len(v),rate=v.mean(),success=v.sum(),
                      hold=obj['hold_failure'].sum(),tilt=obj['pen_tilt_limit'].sum(),drop=obj['dropped'].sum(),
                      position=obj['pen_pos_limit'].sum()))
                for k,part in v.groupby(level='clip'):
                    clips.append(dict(mass=m,ms=d*20,arm=g,clip=k,n=len(part),rate=part.mean(),success=part.sum()))
        details=[('C1','U1'),('C1','V1'),('U1','V1'),('C30','U30'),('C30','C1'),('U30','U1'),('C1','B1')]
        if m==35: details+=[('C30','B30'),('B30','B1')]
        for name,keep in [('all',np.ones(640,dtype=bool)),('004_005',idx.get_level_values('clip').isin([4,5])),
                          ('others',~idx.get_level_values('clip').isin([4,5]))]:
            for g,h in details:
                groups.append(dict(mass=m,contrast=g+'-'+h,subset=name,**contrast(stat[g][keep],stat[h][keep])))
            x=((stat['C30']-stat['C1'])-(stat['U30']-stat['U1']))[keep]
            lo,hi=signal_ci(x,strata(x.index))
            groups.append(dict(mass=m,contrast='delay_C-delay_U',subset=name,n=len(x),diff=x.mean(),lo=lo,hi=hi))
    for k,z in [('rates',rows),('checks',cal),('effects',groups),('clips',clips)]:
        csv(out/('proxy_'+k+'.csv'),z)
    return pd.DataFrame(rows)

