"""Independent NumPy reconstruction, controlled substitutions and hidden-state audits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from features import Actor,check_net,snapshots,compare
from collect import npz,read,csv,sha,verify_filter
from design import ROOT,CLIPS
from readout import key,MASSES
from stats import signal_ci


def audit_factual(path,actor,root=None):
    c=npz(path/'factual.npz')
    n=c['raw'].shape[1]
    z=npz(path/'C_trials.npz')
    ref=npz(path/'reference.npz')['command']
    e=npz(path/'C_trace.npz')
    selectors=e['world']
    cols=np.arange(n)
    values=[];maxeff=0.
    for t in range(0,len(ref),32):
        ticks=np.arange(t,min(t+32,len(ref)))
        j,k=np.where(ticks[:,None]<=z['last_tick'])
        time=ticks[j]
        if not len(k): continue
        inputs=[ref[time,k//(n//10)],c['joint'][time,k],c['pen'][time,k],
                np.where((time>0)[:,None],c['raw'][time-1,k],0.)]
        obs=np.concatenate(inputs,axis=1)
        a=c['raw'][time,k]
        eff=c['eff'][time,k]
        assert obs.shape[-1]==163 and np.isfinite(obs).all()
        values.append(compare(actor,obs,a,{}))
        expect=np.where((time>0)[:,None],c['eff'][time-1,k]*.7,0.)+.3*np.clip(a*.5,-.6,.6)
        maxeff=max(maxeff,float(np.max(np.abs(eff-expect))))
    assert maxeff<1e-6 and sum(v['n'] for v in values)==z['n_live'].sum()
    for j,row in enumerate(selectors):
        sl=slice(None,int(e['last'][j])+1)
        for data,natural in [('raw','action'),('eff','eff')]:
            np.testing.assert_array_equal(e[natural][sl,j],c[data][sl,row])
        for span,tag in [(slice(91,135),'joint'),(slice(135,141),'pen')]:
            np.testing.assert_array_equal(e['obs'][sl,j,span],c[tag][sl,row])
    if root:
        for m in (35,150,225,75,5):
            alt=root/'runs'/('y'+key(10131,m)[1:])
            if not (alt/'complete.json').is_file(): continue
            for g in 'SYX':
                v=npz(alt/(g+'_trace.npz'))
                good=np.arange(len(ref))[:,None]<=v['last']
                if g=='S':
                    assert np.array_equal(v['action'][good],c['raw'][:,v['world']][good])
                    assert np.array_equal(v['eff'][good],c['eff'][:,v['world']][good])
                else:
                    ix=slice(135,141) if g=='Y' else slice(91,135)
                    got=v['obs'][...,ix][good]
                    expect=c['pen' if g=='Y' else 'joint'][:,v['world']][good]
                    assert np.array_equal(got,expect)
                    keep=np.ones(163,bool);keep[ix]=False
                    assert np.array_equal(v['obs'][good][:,keep],v['natural_obs'][good][:,keep])
            extra=root/'runs'/('z'+key(10131,m)[1:])
            if (extra/'complete.json').exists():
                z=npz(extra/'Z_trace.npz')
                good=np.arange(len(ref))[:,None]<=z['last']
                assert np.array_equal(z['obs'][good][:,:141],z['natural_obs'][good][:,:141])
                assert np.all(z['obs'][0,:,141:]==0)
                assert np.array_equal(z['obs'][1:,:,141:][good[1:]],c['raw'][:-1,z['world']][good[1:]])
    return dict(job=path.name,part='factual',n=sum(v['n'] for v in values),
                max_raw=max(v['max_raw'] for v in values),max_eff=maxeff,max_normed=0.)


def audit(root,out,full=True):
    model=Actor(root/'actor.npz')
    checks=[]
    for f in sorted((root/'runs').glob('*/complete.json')):
        path=f.parent
        if path.name=='cross': continue
        checks+=check_net(path,model)
        if (path/'factual.npz').exists() and full:
            checks.append(audit_factual(path,model,root if path.name=='s10131_base' else None))
        for g in ['X','Y','P','J','Z','U','V']:
            if not (path/(g+'_trace.npz')).exists(): continue
            z=npz(path/(g+'_trace.npz'))
            keep=np.arange(len(z['obs']))[:,None]<=z['last']
            stats=compare(model,z['obs'][keep],z['action'][keep],{'h3':z['h3'][keep]})
            checks.append(dict(job=path.name,part='substitution_'+g,**stats))
    csv(out/'frozen_audit.csv',checks)
    return pd.DataFrame(checks)


def substitution(root,out,seeds=(10131,10139)):
    """One-step substitutions on deployed C states. Never applied to the simulator."""
    a=Actor(root/'actor.npz')
    rows=[]
    for seed in seeds:
        base=snapshots(root/'runs'/key(seed,35))
        for m in (5,20,75,150,225,350):
            v=snapshots(root/'runs'/key(seed,m))
            assert np.array_equal(v['tick'],base['tick'])
            ok=v['valid']&base['valid']
            i,j=np.where(ok)
            xm=v['obs'][ok];x0=base['obs'][ok]
            assert np.array_equal(xm[:,:91],x0[:,:91])
            live=a(xm)['action']; orig=a(x0)['action']
            assert np.max(np.abs(live-v['raw'][ok]))<3e-5
            # Raw policy outputs are tanh-bounded. The immediate target change is .3*.5*delta.
            for name,sp in [('joint',slice(91,135)),('pen',slice(135,141)),('previous',slice(141,163)),
                            ('joint_pen',slice(91,141)),('all',slice(91,163))]:
                if name=='all': swapped=orig
                else:
                    current=xm.copy();current[:,sp]=x0[:,sp]
                    swapped=a(current)['action']
                rms=np.rad2deg(np.sqrt(np.mean(((live-swapped)*.15)**2,axis=1)))
                whole=np.rad2deg(np.sqrt(np.mean((v['eff'][ok]-base['eff'][ok])**2,axis=1)))
                for t,tick in enumerate(v['tick']):
                    mask=i==t
                    gap=rms[mask]
                    differences=whole[mask]
                    rows.append(dict(seed=seed,mass=m,tick=tick,frame=tick-49,replace=name,
                                     n=int(mask.sum()),mean_deg=gap.mean(),median_deg=np.median(gap),
                                     p90_deg=np.quantile(gap,.9),observed_eff_diff=differences.mean()))
    csv(out/'substitution.csv',rows)
    return pd.DataFrame(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'tables')
    arg=p.parse_args()
    audit(arg.data,arg.out)
    substitution(arg.data,arg.out)

