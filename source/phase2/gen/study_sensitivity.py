"""Auxiliary interventions and direct, paired checks."""
from pathlib import Path
import numpy as np
import pandas as pd
from collect import csv,read,npz,digest,sha,baseline_bridge,verify_source
from stats import IDS,strata,contrast,signal_ci,get_xy,summarize,wilson
from design import CLIPS,NOMINAL
from extra import DONORS,TORSION,RANDOM
from readout import key
from splits import LOADS,INERTIAS,SIZES,code

def setting(df,job):
    q=df[df.job==job].copy()
    assert len(q),job
    return q
def pair(df,a,b,replace=True):
    x=get_xy(setting(df,a))
    y=get_xy(setting(df,b))
    assert x.index.equals(y.index)
    if replace:
        assert not set(x.columns)&set(y.columns)
        return x.join(y)
    return x,y

def old_and_new(root,out,prior,df):
    path=root/'runs/cross'
    control=baseline_bridge(path,prior)
    csv(out/'bridge_repeat.csv',control)
    baseline=read(path/'meta.json')
    for target,h in read(path/'check.json')['scripts'].items(): verify_source(target,h)
    for row in control:
        assert max(row[k] for k in ('diameter_mm','length_mm','com_x_mm','mass_g','mu_metal','mu_silicone'))<1e-4
    label='bridge8123_mass47p5'
    if not (df.job==label).any(): return
    extra=root/'runs'/label
    info=read(extra/'meta.json')
    assert baseline['seed']==8123 and baseline['reset_seed']==info['reset_seed']
    assert info['background']=='random'
    old=npz(path/'worlds.npz'); new=npz(extra/'worlds.npz')
    for name,v in old.items(): assert np.array_equal(v,new[name]),name
    timing=read(extra/'B_audit.json')['timing']
    newzero=npz(extra/'B_initial.npz')
    actors={}
    for g in ['C','B']:
        t=read(path/(g+'_audit.json'))
        assert t['camera_age_sha']==timing['age'] and t['frame_sha']==timing['frame']
        assert t['rng_end_sha']==timing['rng']
        for k,v in npz(path/(g+'_initial.npz')).items():
            assert abs(newzero[k]-v).max()<(1e-5 if k=='obs0' else 1e-6)
        actors['Old' if g=='B' else g]=np.concatenate([npz(path/c/g/'trials.npz')['success'] for c in info['clips']])
    z=setting(df,label).sort_values('world')
    u=z.set_index(IDS).sort_index()
    assert np.array_equal(z.world,u.world)
    table=pd.DataFrame(actors,index=u.index)
    table['B']=u.success
    rows=[]
    for a,b in [('B','Old'),('C','B'),('C','Old')]:
        rows.append(dict(contrast=a+'-'+b,**contrast(table[a],table[b])))
    csv(out/'bridge_contrast.csv',rows)
    csv(out/'bridge_outcomes.csv',table.reset_index())


def validate_alternates(root):
    for c in CLIPS:
        path=root/'bank'
        alt=npz(path/'alternates'/f'clip_{c:03d}.npz')
        d=npz(path/'tapes'/f'clip_{c:03d}.npz')
        assert len(alt['rows'])==16 and len(np.unique(alt['rows']))==16
        assert np.array_equal(alt['rows'],d['alt_rows'])
        assert d['row'] not in alt['rows'] and set(alt['rows'])<=set(d['donor_successes'])
        assert np.all(np.isfinite(alt['raw'])) and abs(alt['raw']).max()<=1+1e-6

def donor_controls(root,df,out):
    validate_alternates(root)
    rows=[];pairs=[];detail=[]
    for x in DONORS:
        ref=key(10131,x)
        ext='tapes'+ref[1:]
        u=pair(df,ref,ext)
        for g,v in u.items():
            lo,hi=wilson(v.sum(),len(v))
            rows.append(dict(mass=x,arm=g,n=len(v),success=int(v.sum()),rate=v.mean(),lo=lo,hi=hi))
        for g,h in [('R','B'),('M','B'),('Old','B'),('C','M'),('C','R')]:
            pairs.append(dict(mass=x,contrast=g+'-'+h,**contrast(u[g],u[h])))
        for c in CLIPS:
            # Reconstruct independent balanced assignments from the recorded public seed.
            bank=npz(root/'bank'/'alternates'/f'clip_{c:03d}.npz')
            p=u[u.index.get_level_values('clip')==c]
            np.testing.assert_array_equal(p.index.get_level_values('row'),np.arange(len(p)))
            choice=np.random.default_rng([10131,c,831]).permutation(len(p))%16
            for j in range(16):
                mask=choice==j
                detail.append(dict(mass=x,clip=c,source=bank['rows'][j],n=mask.sum(),
                                   success=int(p['R'][mask].sum()),rate=p['R'][mask].mean()))
    for k,v in [('tape_rates',rows),('tape_pairs',pairs),('tape_donor',detail)]: csv(out/(k+'.csv'),v)


def compare_physics(root,a,b,skip):
    x=root/'runs'/a;y=root/'runs'/b
    w=npz(x/'worlds.npz');z=npz(y/'worlds.npz')
    for k in set(w)&set(z)-set(skip):
        assert np.array_equal(w[k],z[k]),(a,b,k)
    for name in ('camera.npz','reference.npz'):
        v=npz(y/name)
        for k,u in npz(x/name).items(): assert np.array_equal(u,v[k]),(a,b,k)
    pairs=[]
    ua=read(x/'meta.json')['groups'];ub=read(y/'meta.json')['groups']
    u=npz(x/(ua[0]+'_initial.npz'));v=npz(y/(ub[0]+'_initial.npz'))
    for k in ('state','obs0','pen'):
        delta=u[k]-v[k]
        if a.startswith('lift') and k=='state': delta[:,46]-=.25
        if 'init_grip' in skip:
            if k=='state':delta[:,:22]=0
            if k=='obs0':delta[:,91:113]=0
        assert np.max(abs(delta))<1e-5,(a,b,k,abs(delta).max())
    return len(set(w)&set(z)-set(skip))


def backgrounds(root,df,out):
    rows=[];stats=[];differences=[]
    for tag,seed,levels,skip in [
        ('torsion',10139,TORSION,{'torsion','solver_hand_friction','torsion_low'}),
        ('bg',10131,RANDOM,{'diameter_mm','length_mm','com_mm','mu','solver_hand_friction',
                            'solver_size','solver_com','solver_inertia','slide_actual','pen_inertia'})]:
        for x in levels:
            ref=key(seed,x)
            alt='bg10131_mass'+str(x) if tag=='bg' else tag+ref[1:]
            u,v=pair(df,alt,ref,False)
            matched=compare_physics(root,alt,ref,skip)
            if x==35: ub,vb=u,v
            for g in 'ABC':
                take=setting(df,alt)
                take=take[take.arm==g]
                stats.append(dict(profile=tag,seed=seed,mass=x,arm=g,**summarize(take)))
                rows.append(dict(profile=tag,seed=seed,mass=x,arm=g,equal_physics_keys=matched,
                                 **contrast(u[g],v[g])))
                if x!=35:
                    dx=(u[g]-v[g])-(ub[g]-vb[g])
                    lo,hi=signal_ci(dx,strata(dx.index))
                    differences.append(dict(profile=tag,mass=x,arm=g,diff=dx.mean(),lo=lo,hi=hi))
    for k,v in [('background_rates',stats),('background_pairs',rows),('background_net',differences)]:
        csv(out/(k+'.csv'),v)


def geometry_interventions(root,df,out,seeds=(10021,10139),partial=False):
    rows=[];effects=[];clips=[]
    for s in seeds:
        stem='s10021_' if s==10021 else 'v10139_'
        for prefix,k,nom,values in [('clear','diameter',16,[16,21,24]),
                                     ('lift','length',230,[230,320,410,550] if s==10021 else [230,410,550])]:
            anchor=None
            for x in values:
                suffix='base' if x==nom else k+str(x)
                ref=('s'+str(s)+'_base') if x==nom else stem+suffix
                alt=prefix+str(s)+'_'+suffix
                if partial and not {ref,alt}<=set(df.job): continue
                u,v=pair(df,alt,ref,False)
                matched=compare_physics(root,alt,ref,{'init_grip'} if prefix=='clear' else set())
                if x==nom: anchor=(u,v)
                for g in 'ABC':
                    h=dict(control=prefix,factor=k,seed=s,x=x,arm=g)
                    z=setting(df,alt);z=z[z.arm==g]
                    r=setting(df,ref);r=r[r.arm==g]
                    rows.append(dict(**h,verified_keys=matched,**contrast(u[g],v[g]),altered=int(u[g].sum()),
                              original=int(v[g].sum()),drop_alt=z.dropped.sum(),drop_orig=r.dropped.sum(),
                              hold_alt=z.hold_failure.sum(),hold_orig=r.hold_failure.sum(),
                              ground_alt=z.ground_three.sum() if prefix=='lift' else np.nan,
                              ground_any=z.ground_ever.sum() if prefix=='lift' else np.nan))
                    if anchor and x!=nom:
                        ub,vb=anchor
                        change=(u[g]-v[g])-(ub[g]-vb[g])
                        lo,hi=signal_ci(change,strata(change.index))
                        effects.append(dict(**h,diff=change.mean(),lo=lo,hi=hi))
                    for c in CLIPS:
                        mask=u.index.get_level_values('clip')==c
                        clips.append(dict(**h,clip=c,original=v[g][mask].mean(),altered=u[g][mask].mean()))
    for k,x in [('mount_start',rows),('mount_start_net',effects),('mount_start_clips',clips)]:
        csv(out/(k+'.csv'),x)
    return pd.DataFrame(rows)


def load_controls(root,df,out):
    rows=[];pairs=[];comb={};clips=[]
    for m,w,i,l in LOADS+INERTIAS+SIZES:
        seed=10021 if (m,w,i,l) in SIZES else 10131
        uniform=key(seed,m) if l==230 else f's{seed}_length{l}'
        tag=code(m,w,i,l)+uniform[1:]
        u,v=pair(df,tag,uniform,False)
        check=compare_physics(root,tag,uniform,{'pen_inertia','solver_inertia'})
        assert check>15
        comb[(seed,m,w,i,l)]=u
        if l==230:comb[(seed,m,m,m,l)]=v
        for g in 'CBA':
            h=dict(seed=seed,length=l,mass=m,load=w,inertia=i,arm=g)
            rows.append(dict(**h,tag=tag,**contrast(u[g],v[g]),count=int(u[g].sum()),base_count=int(v[g].sum())))
            for c in CLIPS:
                mask=u.index.get_level_values('clip')==c
                clips.append(dict(**h,clip=c,left_rate=u[g][mask].mean(),right_rate=v[g][mask].mean()))
    for g in 'CBA':
        hh,hl,lh,ll=[comb[(10131,350,w,i,230)][g] for w,i in [(350,350),(350,35),(35,350),(35,35)]]
        for k,x in [('reduce_I_at_load350',hl-hh),('reduce_I_at_load35',ll-lh),
                    ('reduce_load_at_I350',lh-hh),('reduce_load_at_I35',ll-hl),
                    ('interaction',(ll-lh)-(hl-hh)),('both_vs_35',ll-comb[(10131,35,35,35,230)][g])]:
            lo,hi=signal_ci(x,strata(x.index))
            pairs.append(dict(arm=g,contrast=k,n=len(x),estimate=x.mean(),lo=lo,hi=hi))
        q=comb[(10021,35,35,35,410)][g];r=comb[(10021,35,35,35,230)][g]
        assert q.index.equals(r.index) and len(q)==320 and ll.index.equals(comb[(10131,35,35,35,230)].index)
        dx=q-r; lo,hi=signal_ci(dx,strata(dx.index))
        pairs.append(dict(arm=g,contrast='410_vs_230_at_I230',n=len(dx),estimate=dx.mean(),lo=lo,hi=hi))
    for k,v in [('mass_load',rows),('mass_load_effects',pairs),('mass_load_clips',clips)]: csv(out/(k+'.csv'),v)


def delays(root,df,out,seeds=(10021,10139)):
    rows=[];audit=[];clips=[]
    for s in seeds:
        q=df[df.job.str.startswith('s10021_delay' if s==10021 else 'v10139_delay')|
             (df.job==f's{s}_base')].copy()
        for ticks,x in q.groupby('delay_ticks'):
            job=x.job.iloc[0]
            cam=npz(root/'runs'/job/'camera.npz')
            assert x.job.nunique()==1
            c=cam['age'][50:]
            audit.append(dict(seed=s,ticks=ticks,fixed_ms=ticks*20,mean_ms=c.mean()*20.,
                median_ms=np.median(c)*20,p95_ms=np.quantile(c,.95)*20,max_ms=c.max()*20.,
                additional=(c>ticks).mean(),fraction_missing=cam['dropped'][50:].mean()))
            m=get_xy(x)
            for arm in 'ABC':
                u=x[x.arm==arm]
                for clip,z in u.groupby('clip'):
                    clips.append(dict(seed=s,arm=arm,clip=clip,ticks=ticks,n=len(z),
                                      success=z.success.sum(),rate=z.success.mean(),lag_mm=z.overall_lag.mean()))
            for a,b in [('C','B'),('B','A')]:
                count=q.delay_ticks.nunique()-1
                from stats import strata as clusters
                lo,hi=signal_ci(m[a]-m[b],clusters(m.index),reps=50000,
                                quantiles=(.025/count,1-.025/count))
                rows.append(dict(seed=s,ticks=ticks,fixed_ms=ticks*20,contrast=a+'-'+b,
                            family_lo=lo,family_hi=hi,nonbaseline=count,**contrast(m[a],m[b])))
    for name,z in [('delay_age',audit),('delay_pair',rows),('delay_diagnostics',clips)]: csv(out/(name+'.csv'),z)


def time_warp(root,df,out):
    from retime_support import tag,LEVELS
    rows=[];deltas=[];clips=[]
    base=get_xy(setting(df,'s10021_base'))
    for a in sorted([*LEVELS,0.]):
        job=tag(a)+'10021_base' if a else 's10021_base'
        z=setting(df,job)
        u=get_xy(z)
        if not a: u['T']=u.B
        for g in 'ABTC':
            sub=z[z.arm==('B' if g=='T' and not a else g)]
            v=summarize(sub)
            rows.append(dict(warp=a,arm=g,**v))
            for c in CLIPS:
                take=u.index.get_level_values('clip')==c
                clips.append(dict(warp=a,arm=g,clip=c,n=int(take.sum()),rate=u[g][take].mean()))
        for g,h in [('C','T'),('C','B'),('T','B'),('T','A')]:
            deltas.append(dict(warp=a,contrast=g+'-'+h,**contrast(u[g],u[h])))
        for g in ['B','T','C']:
            deltas.append(dict(warp=a,contrast=g+'-unwarped',**contrast(u[g],base['B' if g=='T' else g])))
    for key,data in [('retime_rates',rows),('retime_pairs',deltas),('retime_clips',clips)]:csv(out/(key+'.csv'),data)

