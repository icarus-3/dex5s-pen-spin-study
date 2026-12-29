"""Minimal NumPy-only readers for archived Dex5s trajectories. No pickle, GPU or simulator."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
STATE={'q':slice(0,22),'dq':slice(22,44),'center':slice(44,47),'xyzw':slice(47,51),
       'world_v':slice(51,54),'world_omega':slice(54,57)}
POLICY={'reference':slice(0,91),'ref_joint':slice(0,22),'ref_pen':slice(22,28),
        'ref_links':slice(28,91),'joint':slice(91,113),'joint_vel':slice(113,135),
        'visible_pen':slice(135,141),'previous':slice(141,163)}
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))
def world_index(m,clip,row):
    j=m['clips'].index('clip_%03d'%int(clip))
    if not (0<=row<m['per_clip']):raise IndexError('row is outside this clip')
    return j*m['per_clip']+row
def pick(p,index):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k][index].copy() for k in z.files}
def shaft(quat):
    x,y,z,w=np.moveaxis(quat,-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)],axis=-1)
def measured_center(obs):
    return .25*np.arctanh(np.clip(4*obs[...,135:138],-.999999,.999999))
def actor(path,obs):
    """All three ELU activations, float32 reconstruction (measurements are recorded separately)."""
    with np.load(path,allow_pickle=False) as z:
        h=hashlib.sha256()
        for k in ['norm.mean','norm.var','norm.count']+[f'net.{i}.{v}' for i in (0,2,4,6) for v in ('weight','bias')]:
            a=np.ascontiguousarray(z[k]);h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
        if h.hexdigest()!='67c6abb4fbfa1d8e833e5cc21f46bfd81c647ecd185e445b3e52b261e03a1842':
            raise ValueError('Actor weight checksum mismatch')
        x=(np.asarray(obs,dtype='f')-z['norm.mean'])/np.sqrt(z['norm.var']+1.e-4)
        out={'input':x}
        for k in range(4):
            x=x@z[f'net.{2*k}.weight'].T+z[f'net.{2*k}.bias']
            if k<3:
                m=x<0;x[m]=np.expm1(x[m]);out[f'h{k+1}']=x
            else:out['action']=np.tanh(x)
    return out

def episode(directory,clip=1,row=0,arm='C'):
    """One trajectory through the first terminal step, with all history suffixes removed."""
    d=Path(directory);meta=read(d/'meta.json')
    j=world_index(meta,clip,row)
    path=d/(arm+'_trace.npz')
    if not path.exists():raise FileNotFoundError(f'No {arm} trace in {d.name}. See tables/data_index.csv')
    with np.load(path,allow_pickle=False) as z:
        keys=np.flatnonzero(z['world']==j)
        if len(keys)!=1: raise IndexError('Only preselected trajectory rows are available here')
        col=int(keys[0]);length=int(z['last'][col])+1
        hidden=z['hidden_ticks'];short=(hidden<length).sum()
        result={k:z[k][:(short if k in ('h1','h2') else length),col].copy() for k in z.files
                if k not in ('world','last','hidden_ticks')}
        result.update(hidden_ticks=hidden[:short].copy(),frame=np.arange(length)-49,
                      world=j,clip=int(clip),row=int(row),arm=arm,job=d.name,seed=meta['seed'])
    with np.load(d/'reference.npz',allow_pickle=False) as z:
        result['ref_pose']=z['pen_pose'][:length,j//meta['per_clip']].copy()
        result['ref_command']=z['command'][:length,j//meta['per_clip']].copy()
    result.update(physical=pick(d/'worlds.npz',j),outcome=pick(d/(arm+'_trials.npz'),j),
                  joint_names=meta['joint_names'],links=meta['contact_links'])
    if result['outcome']['last_tick']+1!=length:raise ValueError('terminal tick mismatch')
    if not np.isfinite(result['obs']).all():raise ValueError('invalid valid prefix')
    return result

def samples(directory,clip=None,row=None):
    """Return only valid sparse C transitions. Select a clip or a within-clip row if needed."""
    d=Path(directory)
    m=read(d/'meta.json')
    with np.load(d/'probe.npz',allow_pickle=False) as z:
        ti,world=np.where(z['valid'])
        keep=np.ones(len(ti),bool)
        names=np.array([int(c.split('_')[1]) for c in m['clips']])
        if clip is not None:keep&=names[world//m['per_clip']]==int(clip)
        if row is not None:keep&=world%m['per_clip']==int(row)
        ti=ti[keep];world=world[keep]
        tick=z['tick'][ti]
        result={k:z[k][ti,world] for k in z.files if k not in ('last','valid','tick','input72')}
        result['at_end']=tick==z['last'][world]
        with np.load(d/'reference.npz',allow_pickle=False) as ref:
            x=ref['command'][tick,world//m['per_clip']]
            result['obs']=np.concatenate((x,z['input72'][ti,world]),axis=-1)
        result.update(frame=tick-49,tick=tick,world=world,row=world%m['per_clip'],
               clip=names[world//m['per_clip']])
    return result

def factual(directory,clip=1,row=0):
    """Build C observation/action pairs for every valid frame of a saved standard world."""
    d=Path(directory);m=read(d/'meta.json');w=world_index(m,clip,row)
    outcome=pick(d/'C_trials.npz',w);end=int(outcome['last_tick'])+1
    with np.load(d/'factual.npz',allow_pickle=False) as z:
        x={k:z[k][:end,w].copy() for k in z.files}
    with np.load(d/'reference.npz',allow_pickle=False) as ref:
        r=ref['command'][:end,w//m['per_clip']].copy()
    last=np.zeros_like(x['raw']);last[1:]=x['raw'][:-1]
    x.update(obs=np.concatenate([r,x.pop('joint'),x.pop('pen'),last],-1),frame=np.arange(end)-49,
             physical=pick(d/'worlds.npz',w),outcome=outcome,world=w)
    return x

def windows(ep,past=10,steps=5,stride=10):
    """Yield (input history, past and current actions, future true state) without future inputs."""
    assert past>=0 and steps>0 and stride>0
    for t in range(past,len(ep['obs'])-steps+1,stride):
        sl=slice(t-past,t+1)
        yield dict(tick=t,frame=t-49,obs=ep['obs'][sl],action=ep['action'][sl],eff=ep['eff'][sl],
                   before=ep['before'][t],after=ep['after'][t+steps-1],horizon=steps)

def test(data):
    data=Path(data)
    d=data/'runs/s10131_base'
    ep=episode(d)
    raw=factual(d)
    sparse=samples(d,clip=1,row=0)
    for k in ('obs','eff'):np.testing.assert_array_equal(ep[k],raw[k])
    np.testing.assert_array_equal(ep['action'],raw['raw'])
    ix=sparse['tick']
    for k in ('obs','before','after','h3','eff','contact'):
        np.testing.assert_array_equal(ep[k][ix],sparse[k])
    p=actor(data/'actor.npz',ep['obs'])
    assert np.max(abs(p['action']-ep['action']))<3e-5
    for win in windows(ep):
        assert win['obs'].shape==(11,163)
        assert np.array_equal(win['before'],ep['before'][win['tick']])
        assert np.array_equal(win['after'],ep['after'][win['tick']+4])
    for arm in ('A','B'):
        ex=episode(d,arm=arm)
        assert 'h3' not in ex
        assert len(ex['obs'])==1+ex['outcome']['last_tick']
    print('Valid prefixes, causal windows, hidden features and full standard record agree.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--job',default='s10131_mass150')
    p.add_argument('--clip',type=int,default=1)
    p.add_argument('--row',type=int,default=0)
    p.add_argument('--arm',default='C')
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:test(a.data)
    else:
        z=episode(a.data/'runs'/a.job,a.clip,a.row,a.arm)
        print(a.job,'world',z['world'],'mass',float(z['physical']['mass_g']),'g','success',bool(z['outcome']['success']))
        for k in ('obs','action','eff','target','before','after','contact','h1','h2','h3'):
            if k in z:print(k,z[k].shape,z[k].dtype)
        if 'h3' in z:
            y=actor(a.data/'actor.npz',z['obs'])
            print('Maximum recomputed raw action discrepancy',float(abs(y['action']-z['action']).max()))

