"""Compare saved reset arrays directly. The solver may also carry unobserved state."""
from pathlib import Path
from itertools import combinations
from functools import lru_cache
from hashlib import sha256
import math
import numpy as np
import pandas as pd
from collect import read, csv, npz
from stats import signal_ci,strata,IDS
from design import CLIPS
FIELDS=('state','obs0','pen')
TAG='strict20771_'
NEW=(TAG+'base',TAG+'mass150')
PRIMARY=('confirm','replication')

def fingerprint(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def compare(u,v):
    flags={}
    n=len(u['state'])
    mask=np.ones(n,dtype=bool)
    for k in FIELDS:
        x,y=u[k],v[k]
        assert x.dtype==y.dtype and x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        flags[k+'_max']=float(np.abs(x.astype(float)-y).max())
        flags[k+'_equal']=x.tobytes()==y.tobytes()
        mask &= np.all(np.ascontiguousarray(x).view('u1').reshape(n,-1)==
                       np.ascontiguousarray(y).view('u1').reshape(n,-1),axis=1)
    assert flags['state_max']<1.e-6 and flags['obs0_max']<1.e-5 and flags['pen_max']<1.e-6
    ds=abs(u['state']-v['state'])
    do=abs(u['obs0']-v['obs0'])
    # Check which coordinates can differ even when a run passes its float tolerance.
    assert not ds[:,:44].any() and not ds[:,51:].any()
    assert not do[:,:135].any() and not do[:,141:].any()
    flags.update(pos_max_m=float(ds[:,44:47].max()),quat_max=float(ds[:,47:51].max()),
                 rows_equal=mask.sum(),array_equal=mask.all())
    return flags

def starts(root,jobs):
    groups={}; records=[]; checks=[]
    @lru_cache(maxsize=30)
    def initial(j,g):
        a=npz(root/'runs'/j/(g+'_initial.npz'))
        assert set(a)==set(FIELDS)
        assert all(a[k].shape==(groups[j][2],d) for k,d in zip(FIELDS,(64,163,7)))
        return a
    def add(kind,j,g,k,h):
        names,seed,n=groups[j]
        other,seed2,n2=groups[k]
        assert (seed,n)==(seed2,n2)
        checks.append(dict(scope=kind,job=j,arm=g,slot=names.index(g)+1,ref_job=k,ref_arm=h,
            ref_slot=other.index(h)+1,seed=seed,n=n,**compare(initial(j,g),initial(k,h))))
    for q in jobs.sort_values('job').itertuples():
        j=q.job
        m=read(root/'runs'/j/'meta.json')
        names=m['groups'];n=m['per_clip']*10
        groups[j]=names,q.seed,n
        for i,g in enumerate(names):
            a=initial(j,g)
            records.append(dict(job=j,arm=g,slot=i+1,n=n,stage=q.stage,seed=q.seed,**{
                k+'_sha256':fingerprint(a[k]) for k in FIELDS}))
        for g,h in combinations(names,2):add('within',j,g,j,h)
    for u in jobs[jobs.stage.isin([*PRIMARY,'strict'])].itertuples():
        base=(TAG if u.stage=='strict' else 's'+str(u.seed)+'_')+'base'
        if u.job!=base and base in groups:
            for g in groups[u.job][0]:add('mass',u.job,g,base,g)
    for suffix in ['base','pulse12']:
        branch='branch18541_'+suffix
        onset='onset18541_'+suffix
        if branch in groups and onset in groups:
            for arm in groups[onset][0]:
                for ref in 'SL':add('switch',onset,arm,branch,ref)
    for p in ['branch','onset']:
        zero=p+'18541_base';force=p+'18541_pulse12'
        if zero in groups and force in groups:
            for g in groups[zero][0]:add('sham',force,g,zero,g)
    return pd.DataFrame(records),pd.DataFrame(checks)

def match(check):
    both={}
    for w in check.itertuples():
        a=(w.job,w.arm);b=(w.ref_job,w.ref_arm)
        assert (a,b) not in both
        both[a,b]=both[b,a]=w.array_equal
    return both

def upper_binomial(k,n,alpha):
    """Upper limit on the total discordance probability under an i.i.d. binomial reference."""
    if k==n:return 1.
    if k==0:return -math.expm1(math.log(alpha)/n)
    v=np.arange(k+1)
    coef=np.array([math.lgamma(n+1)-math.lgamma(j+1)-math.lgamma(n-j+1) for j in v])
    a=k/n;b=1.
    for _ in range(52):
        p=(a+b)/2
        cdf=np.exp(coef+v*math.log(p)+(n-v)*math.log1p(-p)).sum()
        if cdf>alpha:a=p
        else:b=p
    return (a+b)/2


def summarize(df,jobs,checks):
    exact=match(checks)
    index=df[df.job.isin(jobs[jobs.stage.isin([*PRIMARY,'strict'])].job)].set_index(['job',*IDS]).sort_index()
    before=[];effects=[];rates=[];detail=[]
    for q in jobs[jobs.stage.isin([*PRIMARY,'strict'])].sort_values('job').itertuples():
        j=q.job;confirm=q.stage=='strict'
        z=index.loc[j]
        a=z.reset_index().pivot(index=IDS,columns='arm',values='success').sort_index()
        assert len(a)==640 and a.notna().all().all() and a.index.is_unique
        mass=35 if j.endswith('_base') else float(j.rsplit('mass',1)[1].replace('p','.'))
        if confirm:
            assert j in NEW and set(a)==set('RABCM')
            for g in 'ABCMR':
                u=z[z.arm.eq(g)].sort_index()
                assert np.array_equal(u.success,a[g])
                h=dict(job=j,seed=q.seed,mass=mass,arm=g,n=len(u),success=u.success.sum(),
                       hold_fail=u.hold_failure.sum(),position=u.pen_pos_limit.sum(),angle=u.pen_tilt_limit.sum(),
                       drop=u.dropped.sum(),same_as_A=(True if g=='A' else exact[(j,g),(j,'A')]))
                rates.append(h)
                for clip,v in u.groupby(level='clip'):
                    detail.append(dict(job=j,mass=mass,arm=g,clip=clip,n=len(v),
                                success=v.success.sum(),hold_fail=v.hold_failure.sum()))
        pairs=('B-A','C-B','C-M','M-B') if confirm else ('B-A','C-B','C-A')
        for contrast in pairs:
            g,h=contrast.split('-')
            delta=a[g].astype(int)-a[h].astype(int)
            same=exact[(j,g),(j,h)]
            data=dict(job=j,seed=q.seed,mass=mass,contrast=contrast,n=len(a),identical_start=same,
                     left=a[g].sum(),right=a[h].sum(),better=delta.gt(0).sum(),worse=delta.lt(0).sum(),
                     diff=delta.mean(),degenerate=delta.nunique()==1)
            if confirm:
                lo,hi=signal_ci(delta,strata(delta.index),reps=50000,quantiles=(.025/8,1-.025/8))
                bound=upper_binomial(int(delta.ne(0).sum()),len(delta),.05/8)
                effects.append(dict(**data,family=8,family_lo=lo,family_hi=hi,discordance_upper=bound))
            else:
                lo,hi=signal_ci(delta,strata(delta.index))
                before.append(dict(**data,lo=lo,hi=hi))
    return dict(reset_prior=pd.DataFrame(before),strict_effects=pd.DataFrame(effects),
                strict_rates=pd.DataFrame(rates),strict_clips=pd.DataFrame(detail))

def audit_records(records,pairs):
    lookup=records.set_index(['job','arm'],verify_integrity=True)
    for r in pairs.itertuples():
        x=lookup.loc[(r.job,r.arm)]
        y=lookup.loc[(r.ref_job,r.ref_arm)]
        assert (r.slot,r.ref_slot)==(x.slot,y.slot)
        assert x.n==y.n==r.n
        assert x.seed==y.seed==r.seed
        for k in FIELDS:
            assert (x[k+'_sha256']==y[k+'_sha256'])==getattr(r,k+'_equal')
        assert r.array_equal==(r.rows_equal==r.n)==(r.state_equal and r.obs0_equal and r.pen_equal)
        if r.array_equal:assert r.state_max==r.obs0_max==r.pen_max==0

def audit_strict(root,jobs):
    if not set(NEW)<=set(jobs.job):return
    base,large=[root/'runs'/s for s in NEW]
    for name in ('worlds','reference','camera'):
        a,b=[npz(p/(name+'.npz')) for p in [base,large]]
        assert set(a)==set(b)
        allowed=('mass_g','solver_mass','pen_inertia','solver_inertia') if name=='worlds' else ()
        for k in a:
            if k in allowed:assert not np.array_equal(a[k],b[k])
            else:np.testing.assert_array_equal(a[k],b[k],err_msg=k)
    for path,order,m in [(base,'RCABM',35),(large,'RMBAC',150)]:
        meta=read(path/'meta.json')
        assert ''.join(meta['groups'])==order and meta['seed']==20771 and meta['per_clip']==64
        assert meta['background']=='nominal'
        w=npz(path/'worlds.npz')
        np.testing.assert_allclose(w['solver_mass']*1000,m,rtol=1e-5)
        for g in order:
            t=npz(path/(g+'_trials.npz'))
            assert t['success'].shape==(640,)
            with np.load(path/(g+'_series.npz'),allow_pickle=False) as record:
                live=np.arange(record['pos'].shape[0])[:,None]<=t['last_tick']
                for field in ('pos','tilt'):assert np.array_equal(live,np.isfinite(record[field]))

def run(root,out,df):
    jobs=pd.read_csv(out/'jobs.csv')
    f,p=starts(root,jobs)
    audit_records(f,p)
    audit_strict(root,jobs)
    portable(root,out)
    check_portable(out/'strict_records.npz',f,df)
    csv(out/'reset_inputs.csv',f)
    csv(out/'reset_pairs.csv',p)
    for k,z in summarize(df,jobs,p).items():
        if not z.empty:csv(out/(k+'.csv'),z)

def verify(df,read_table):
    f,p=read_table('reset_inputs'),read_table('reset_pairs')
    jobs=read_table('jobs')
    assert len(f)==jobs.arms.sum()
    assert p.scope.eq('within').sum()==int(sum(k*(k-1)//2 for k in jobs.arms))
    audit_records(f,p)
    for k,z in summarize(df,jobs,p).items():
        if not z.empty:
            pd.testing.assert_frame_equal(z,read_table(k),check_dtype=False,check_exact=False,
                                          atol=1e-9,rtol=1e-8)
    print('Verified',len(f),'reset hashes and',len(p),'initial-array comparisons.',flush=True)


def portable(root,out):
    """Export unrounded recorded inputs, success and terminal step for the independent two-mass cohort."""
    payload=dict(arms=np.asarray(list('ABCMR')),jobs=np.asarray(NEW),
        clips=np.asarray(CLIPS),masses=np.asarray([35,150]),seed=np.int64(20771),
        world_clip=np.repeat(np.asarray(CLIPS),64),row=np.tile(np.arange(64),10))
    for target in [*FIELDS,'success','last_tick','terminal_bits']:
        suffix='_initial.npz' if target in FIELDS else '_trials.npz'
        parts=[]
        for j in NEW:
            values=[]
            for g in payload['arms']:
                with np.load(root/'runs'/j/(g+suffix),allow_pickle=False) as f:
                    values.append(f[target])
            parts.append(np.stack(values))
        payload[target]=np.stack(parts)
    np.savez_compressed(out/'strict_records.npz',**payload)

def check_portable(file,table,df):
    p=npz(file)
    a=table.set_index(['job','arm'])
    assert p['jobs'].tolist()==list(NEW) and ''.join(p['arms'])=='ABCMR' and int(p['seed'])==20771
    assert p['masses'].tolist()==[35,150] and p['clips'].tolist()==list(CLIPS)
    for i,j in enumerate(NEW):
        part=df.loc[df.job.eq(j)]
        for b,g in enumerate(p['arms']):
            data=part[part.arm.eq(g)].sort_values(['clip','row'])
            assert np.array_equal(p['row'],data.row) and np.array_equal(p['world_clip'],data['clip'])
            for name in FIELDS:
                assert fingerprint(p[name][i,b])==a.loc[(j,g),name+'_sha256']
            for name in ('success','last_tick'):
                assert np.array_equal(p[name][i,b],data[name])
            bits=np.packbits(data[['clip_completed','time_out','pen_pos_limit','pen_tilt_limit','dropped',
                                    'unstable']].values.astype('u1'),axis=1)[:,0]
            assert np.array_equal(bits,p['terminal_bits'][i,b])
    print('Verified 6400 strict trial records, terminal flags and all 30 input arrays.',flush=True)

