"""Portable outcome matrix for the interactive curves. One record = 16-bit tick + 8 bits of flags."""
from pathlib import Path
from base64 import b64encode
import json
import pandas as pd
import numpy as np
from design import CLIPS

FLAGS=['success','pen_pos_limit','pen_tilt_limit','dropped','hold_failure','time_out','clip_completed','unstable']
COLS=['job','arm','seed','clip','row','factor','dose','last_tick','end_frame','n_per_clip','overflow',*FLAGS]
SIGN={'confirm':('confirm','replication'),'pilot':('mass','other','grip')}

def compact(z):
    t=z.last_tick.to_numpy(np.uint16)
    assert np.array_equal(t,z.last_tick) and np.array_equal(z.end_frame,t.astype(np.int64)-49)
    assert np.array_equal(z.hold_failure,z.end_frame<0)
    bits=np.packbits(z[FLAGS].to_numpy(np.uint8),axis=-1,bitorder='little').ravel()
    buf=np.column_stack([t%256,t//256,bits]).astype(np.uint8)
    return b64encode(buf.tobytes()).decode('ascii')

def build(folder,meta):
    files=[k for k in ('outcomes','trials') if (folder/(k+'.csv')).exists()]
    if not files:raise FileNotFoundError('outcomes.csv or trials.csv is required')
    expected=json.loads((folder/'analysis.json').read_text())
    for key in files:
        q=pd.read_csv(folder/(key+'.csv'),usecols=COLS)
        if len(q)==expected['first_episodes']:break
    assert len(q)==expected['first_episodes'] and not q[['overflow','unstable']].any().any()
    jobmeta=pd.read_csv(folder/'jobs.csv').set_index('job')
    simple=q.drop_duplicates('job').set_index('job')[['factor','dose','seed','n_per_clip']].copy()
    simple['stage']=jobmeta.stage
    grouped=q.groupby(['job','arm'],sort=False)
    records={}
    def pack(name,g):
        if name not in records:
            r=simple.loc[name]
            records[name]=dict(seed=int(r.seed),n=int(r.n_per_clip),values={})
        y=records[name]
        if g not in y['values']:
            z=grouped.get_group((name,g)).sort_values(['clip','row'])
            assert np.array_equal(z['clip'],np.repeat(CLIPS,y['n']))
            assert np.array_equal(z.row,np.tile(np.arange(y['n']),len(CLIPS)))
            y['values'][g]=compact(z)
        return name
    catalogs={};extras={}
    def trial(key,f,point,runs,seeds):
        baseline=point['base']
        x=point['x']/(20 if key=='delay' else 1)
        grp=runs[(runs.factor=='base') if baseline else
                 ((runs.factor==f)&np.isclose(runs.dose,x,rtol=0,atol=1e-8))]
        assert len(grp)==len(seeds) and sorted(grp.seed)==seeds,(key,f,x,grp)
        index={}
        for j,r in grp.iterrows():
            for g in 'ABC':pack(j,g)
            index[str(int(r.seed))]=j
        for g in 'ABC':
            success=sum(grouped.get_group((s,g)).success.sum() for s in index.values())
            assert success==point['cohorts']['all'][g]['success'],(key,x,g,success)
        return index
    for f,d in meta.items():
        for study,points in d['levels'].items():
            if study=='verification':
                pool=simple[simple.index.str.startswith('v10139_')|(simple.index=='s10139_base')]
            else: pool=simple[simple.stage.isin(SIGN[study])]
            seeds=sorted(map(int,pool.seed.unique()))
            catalogs[study+'_'+f]=[trial(f,f,p,pool,seeds) for p in points]
    for stage,tag in [('refine','fine'),('upper_edge','edge')]:
        subset=simple[simple.index.str.startswith(tag)]
        if len(subset)==0:continue
        subset=subset.assign(mass=lambda r:r.dose.where(r.factor!='base',35.)).sort_values('mass')
        alt=[]
        for j,r in subset.iterrows():
            alt.append(dict(x=float(r.mass),job=pack(j,'C'),arm='C'))
            if tag=='edge' and r.mass==185 and 'repeat19621_mass185' in simple.index:
                alt.append(dict(x=185,job=pack('repeat19621_mass185','C'),arm='C',rep=True))
        extras[tag]=alt
    if (folder/'onset_rates.csv').exists():
        for suffix,title in [('pulse12','pulse'),('base','sham')]:
            a=[]
            b='branch18541_'+suffix
            z='onset18541_'+suffix
            pack(b,'S')
            support=pd.read_csv(folder/'prefix_outcomes.csv').sort_values(['clip','row'])
            flag=''.join('1' if x else '0' for x in support.eligible)
            for i in [1,2,3,5,10,20,30]:
                arm='L' if i==1 else 'G'+str(i)
                y=pack(b if i==1 else z,arm)
                a.append(dict(x=i*20,job=y,arm=arm,other=b,eligible=flag))
            extras[title]=a
    if (folder/'background_family.csv').exists():
        prof=pd.read_csv(folder/'background_family.csv')
        for name in ['bg','torsion']:
            profiles=prof[prof.profile.eq(name)&prof.metric.eq('background')].sort_values('mass')
            extras[name]=[dict(x=float(p.mass),job=pack(p.modified_job,'C'),arm='C',other=pack(p.base_job,'C'))
                          for p in profiles.itertuples()]
    if (folder/'strict_rates.csv').exists():
        x=pd.read_csv(folder/'strict_rates.csv')
        cases=[]
        for p in x[x.arm.eq('C')].sort_values('mass').itertuples():
            assert x[x.job.eq(p.job)&x.arm.isin(list('ABCM'))].same_as_A.all()
            for a in 'ABCM':pack(p.job,a)
            cases.append(dict(x=float(p.mass),job=p.job))
        extras['strict']=cases
    if expected['full']:assert set(extras)=={'fine','edge','pulse','sham','bg','torsion','strict'}
    return dict(names=FLAGS,records=records,lookup=catalogs,extra=extras)


def tolerance(folder):
    grid=pd.read_csv(folder/'precision_grid.csv')
    duration=pd.read_csv(folder/'precision_duration.csv')
    assert (grid.n==1280).all() and len(grid)==1500
    assert (duration.n==1280).all() and len(duration)==70
    a={'grid':{},'duration':{}}
    for z in grid.itertuples():
        ix=f'{z.pos_mm}_{z.tilt_deg}_{z.mass}_{z.arm}'
        assert 0<=z.minimum<=z.maximum<=z.official<=1280
        if z.arm=='A':assert z.official==0
        a['grid'][ix]=[z.official,z.minimum,z.maximum]
    for z in duration.itertuples():
        ix=f'{z.steps}_{z.mass}_{z.arm}'
        assert 0<=z.lower<=z.upper<=z.official<=1280
        values=[z.official,z.lower,z.upper]
        if z.steps==1:assert a['grid'][f'25_30_{z.mass}_{z.arm}']==values
        a['duration'][ix]=values
        a['duration'][f'{z.steps}_{z.mass}_A']=[0,0,0]
    return a

