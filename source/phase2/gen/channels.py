"""Does the order of hand and pen dependence reverse? Matched, corrected replacements."""
import numpy as np
import pandas as pd
from collect import npz,read,csv
from design import CLIPS
from stats import IDS,strata,signal_ci

def study(root,df,out,seeds=(10131,18541)):
    tests=[]; detail=[]; rates=[];audits=[]
    for seed in seeds:
        base='s10131_base' if seed==10131 else 'echo18541_base'
        cache=npz(root/'runs'/base/'factual.npz')
        q={}
        for m,name in [(35,'base'),(5,'mass5'),(150,'mass150')]:
            alt=('y10131_' if seed==10131 else 'channel18541_')+name
            control=base if m==35 else 's10131_'+name if seed==10131 else alt
            d=root/'runs'/alt
            assert read(d/'meta.json')['yoked']==base
            result=df[((df.job==alt)&df.arm.isin(list('SXY')))|((df.job==control)&(df.arm=='C'))]
            u=result.pivot(index=IDS,columns='arm',values='success').astype(int).sort_index()
            assert len(u)==640 and not u.isna().any().any()
            q[m]=u
            for g in 'SXY':
                z=npz(d/(g+'_trace.npz'))
                ok=np.arange(len(z['obs']))[:,None]<=z['last']
                w=z['world']
                if g=='S':
                    assert np.array_equal(z['action'][ok],cache['raw'][:,w][ok])
                    assert np.array_equal(z['eff'][ok],cache['eff'][:,w][ok])
                else:
                    l,r,k=(91,135,'joint') if g=='X' else (135,141,'pen')
                    assert np.array_equal(z['obs'][ok][:,l:r],cache[k][:,w][ok])
                    assert np.array_equal(z['obs'][ok][:,:l],z['natural_obs'][ok][:,:l])
                    assert np.array_equal(z['obs'][ok][:,r:],z['natural_obs'][ok][:,r:])
                audits.append(dict(seed=seed,mass=m,arm=g,ticks=int(ok.sum()),verified=True))
        for name,sel in [('clean_success',q[35].C==1),('all',np.ones(len(q[35]),bool))]:
            use={m:u.loc[sel] for m,u in q.items()}
            for m,u in use.items():
                for g in 'CSXY':
                    rates.append(dict(seed=seed,population=name,mass=m,arm=g,n=len(u),
                               success=int(u[g].sum()),rate=u[g].mean()))
            def d(x): return use[x].X-use[x].Y
            series={'extra_pen_5':d(5)-d(35),'extra_pen_150':d(150)-d(35),'interaction':d(5)-d(150),
                    'feedback_150':(use[150].C-use[150].S)-(use[35].C-use[35].S)}
            for name1,delta in series.items():
                assert not delta.isna().any()
                desc=dict(seed=seed,population=name,test=name1)
                lo,hi=signal_ci(delta,strata(delta.index),reps=50000,quantiles=(.025/4,1-.025/4))
                estimates=[];clips=[]
                for c,v in delta.groupby(level='clip'):
                    left=delta.drop(c,level='clip').mean()
                    detail.append(dict(**desc,clip=c,n=len(v),delta=v.mean(),omitting=left))
                    estimates.append(left);clips.append(v.mean())
                tests.append(dict(**desc,n=len(delta),estimate=delta.mean(),family_lo=lo,family_hi=hi,
                           omitting_lo=min(estimates),omitting_hi=max(estimates),positive=sum(x>0 for x in clips),
                           negative=sum(x<0 for x in clips)))
    for name,d in [('effects',tests),('clips',detail),('rates',rates),('audit',audits)]:
        csv(out/('channels_'+name+'.csv'),d)
