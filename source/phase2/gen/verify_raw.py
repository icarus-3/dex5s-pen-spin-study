"""Minimal reviewer pass over the released raw files. Uses no study modules or summary tables."""
from pathlib import Path
import sys,json
import numpy as np
if not __debug__:raise RuntimeError('Use ordinary Python with assertions enabled.')
root=(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])/'runs'
def arr(j,k):
    with np.load(root/j/(k+'.npz'),allow_pickle=False) as a:return {x:a[x] for x in a}
def same(x,y,skip=()):
    assert set(x)==set(y)
    for key in x:
        if key not in skip:np.testing.assert_array_equal(x[key],y[key],err_msg=str(key))
def result(j,g):
    with np.load(root/j/(g+'_trials.npz'),allow_pickle=False) as a:
        ok=a['clip_completed']&~(a['pen_tilt_limit']|a['pen_pos_limit']|a['dropped']|a['unstable'])
        last=a['last_tick']
        np.testing.assert_array_equal(ok,a['success'])
        return ok,last
n=0;count=0;obs=0;arms=0;steps=0
for path in root.iterdir():
    if not path.is_dir() or path.name=='cross':continue
    m=json.loads((path/'meta.json').read_text())
    job=path.name; gs=m['groups']
    for g in gs:
        ok,last=result(job,g)
        assert len(ok)==10*m['per_clip']
        obs+=len(ok);arms+=1;steps+=int((last+1).sum())
    if 'A' in gs:
        assert set('ABC').issubset(gs)
        a=arr(job,'A_initial')
        for other in 'BC':
            v=arr(job,other+'_initial')
            for k in a:
                x=abs(a[k]-v[k])
                assert np.max(x)<(1e-5 if k=='obs0' else 1e-6)
                allowed={'obs0':range(135,141),'state':range(44,51),'pen':range(7)}[k]
                assert set(np.flatnonzero(x.max(axis=0)))<=set(allowed)
        ok,last=result(job,'A')
        assert not ok.any()
        n+=len(ok);count+=1
print('Assignment check',obs,arms,steps,'at common A/B/C starts',count,'settings',n,'triplets')
assert (obs,arms,n,count)==(407680,732,87680,182)
def bits(u,v):
    return set(u)==set(v) and all(u[k].dtype==v[k].dtype and u[k].shape==v[k].shape and
                                  u[k].tobytes()==v[k].tobytes() for k in u)
anchor=arr("strict20771_base","A_initial")
for j in ['strict20771_base','strict20771_mass150']:
    for g in 'ABCM':
        same_bytes=bits(anchor,arr(j,g+'_initial'))
        print(j,g,'identical recorded start',same_bytes,'completed',int(sum(result(j,g)[0])))
        assert same_bytes
assert bits(arr('branch18541_pulse12','S_initial'),arr('branch18541_pulse12','L_initial'))
assert bits(arr('v10139_delay30','B_initial'),arr('v10139_delay30','C_initial'))
cohort={}
for gram in [1,2.5,5,10,20,35,55,75,100,125,150,175,200,225,250,275,300,350]:
    bygroup=[]
    for seed in [10131,10139]:
        base=f's{seed}_base'
        job=f's{seed}_'+('base' if gram==35 else 'mass'+str(gram).replace('.','p'))
        w=arr(job,'worlds')
        np.testing.assert_allclose(w['solver_mass']*1000,gram,rtol=1e-5)
        same(arr(base,'worlds'),w,['mass_g','solver_mass','pen_inertia','solver_inertia'])
        for what in ['reference','camera','C_initial']:same(arr(base,what),arr(job,what))
        bygroup.append(np.stack([result(job,g)[0] for g in 'ABC']))
    cohort[gram]=np.concatenate(bygroup,axis=1)
    print(gram,cohort[gram].sum(1).tolist())
a,b,c=cohort[35]
assert (sum(b&c),sum(~b&c),sum(b&~c),sum(~b&~c))==(839,415,2,24)
for label,expected in [('base',(757,760)),('mass150',(69,70))]:
    low=high=0
    for seed in [10131,10139]:
        job=f's{seed}_'+label
        ok=result(job,'C')[0]
        with np.load(root/job/'C_series.npz') as q:
            a=q['pos'][:,ok];b=q['tilt'][:,ok]
            low+=np.sum(~((a>=2.5)|(b>=30.)).any(0))
            high+=np.sum(~((a>2.5)|(b>30.)).any(0))
    print(label,'25 mm/30 degree bounds',low,high)
    assert (low,high)==expected
j0='echo18541_base';j1='branch18541_base';j2='branch18541_pulse12'
on=arr(j2,'pulse')['onset_tick']; alive=result(j0,'C')[0].copy()
for j in (j1,j2):
    for g in 'SLXY':
        alive &= result(j,g)[1]>=on
        with np.load(root/j/(g+'_deviation.npz')) as z:
            for k in ['raw','filtered']:
                d=z[k]
                assert not d[np.arange(d.shape[0])[:,None]<=on].any()
s,l=[result(j2,g)[0][alive] for g in 'SL']
bias=sum(result(j1,'L')[0][alive])-sum(result(j1,'S')[0][alive])
assert (len(l),sum(l),sum(s),sum(l&~s),sum(s&~l),bias)==(611,501,455,49,3,0)
print('Recovery',sum(l),sum(s),'sham',bias,'passed')

