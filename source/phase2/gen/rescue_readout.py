"""Relate independent event forecasts to outcomes under matched replay after the same force."""
import numpy as np
import pandas as pd
from collect import npz,csv
from design import CLIPS
from stats import IDS
from impulse_probe import bootstrap,OFFSETS

def run(root,out):
    j=pd.read_csv(out/'prefix_outcomes.csv').set_index(IDS).sort_index()
    assert np.array_equal(j.index.get_level_values('clip'),np.repeat(CLIPS,64))
    assert (j.index.get_level_values('seed')==18541).all()
    assert np.array_equal(j.index.get_level_values('row'),np.tile(np.arange(64),10))
    echo=root/'runs'/'echo18541_pulse12'
    p=npz(echo/'pulse.npz')
    q=npz(root/'runs/branch18541_pulse12/pulse.npz')
    assert all(np.array_equal(q[k],p[k]) for k in p)
    c=npz(echo/'C_trials.npz')['success'].astype(bool)
    assert np.array_equal(j.onset,p['onset_tick'])
    clip=j.index.get_level_values('clip').to_numpy()
    weights=bootstrap(clip)
    eligible=j.eligible.to_numpy(bool)
    s=j.pulse_S.to_numpy(bool)
    l=j.pulse_L.to_numpy(bool)
    valid={'risk':eligible,'replay_ok':eligible&s,'replay_fail':eligible&~s,
           'saved':eligible&~s&l,'both_fail':eligible&~s&~l}
    assert np.array_equal(valid['saved']|valid['both_fail'],valid['replay_fail'])
    assert np.array_equal(valid['replay_ok']|valid['replay_fail'],eligible)
    scores=[];checks=[];per=[];rows=[]
    for step in OFFSETS:
        ms=int(step*20)
        a=npz(out/f'impulse_{ms:+04d}ms.npz')
        idx=a['world']
        assert np.isin(idx,np.arange(640)).all() and len(idx)==len(set(idx))
        f=list(a['features'])
        fit=list(a['center_fit']).index('6')
        names=['zero','diff_obs','diff_hidden','velocity']
        x=a['center'][:,[f.index(v) for v in names],fit].astype(float)
        assert np.isfinite(x).all()
        for name,v in valid.items():
            k=v[idx]
            n=int(k.sum());den=int(v.sum())
            assert n<=den
            check=dict(ms=ms,group=name,n=n,available=den,clips=len(np.unique(clip[idx[k]])),
                       different=int(np.sum(v&(c!=l))),same=int(np.sum(v&(c==l))),
                       online_success=int(np.sum(v&c)),switched_success=int(np.sum(v&l)))
            checks.append(check)
            if n==0:continue
            ww=idx[k]
            values=x[k]
            base=values.sum(0)
            assert base[0]>0
            draw=weights[:,ww]@values
            draw=draw[draw[:,0]>0]
            assert len(draw)>=4900
            def encode(w):
                a=1-w[:,1:]/w[:,:1]
                return np.column_stack((a,a[:,1]-a[:,0],a[:,2]-a[:,0]))
            point=encode(base.reshape(1,-1))[0]
            low,high=np.quantile(encode(draw),[.025,.975],axis=0)
            parts=np.array([values[clip[ww]==key].sum(0) for key in CLIPS])
            rest=base-parts
            leave=encode(rest[rest[:,0]>0])
            for col,feature in enumerate(names[1:]+['hidden_minus_obs','velocity_minus_obs']):
                scores.append(dict(**check,feature=feature,skill=point[col],lo=low[col],hi=high[col],
                              delete_min=leave[:,col].min(),delete_max=leave[:,col].max(),
                              baseline_rms=np.sqrt(base[0]/n)))
            for ii,key in enumerate(CLIPS):
                subset=clip[ww]==key
                per.append(dict(group=name,ms=ms,clip=key,n=subset.sum(),
                      **{f'sse_{nm}':parts[ii,col] for col,nm in enumerate(names)}))
        for i,w in enumerate(idx):
            rows.append(dict(ms=ms,world=w,clip=clip[w],row=w%64,eligible=eligible[w],
                  S=s[w],L=l[w],C=c[w],**{f'sq_{nm}':x[i,col] for col,nm in enumerate(names)}))
    for k,t in [('scores',scores),('support',checks),('clips',per),('losses',rows)]:
        csv(out/('rescue_'+k+'.csv'),t)


    compare_scale(pd.DataFrame(rows),out)

def compare_scale(rows,out):
    subsets=[];overlap=[];overall=[]
    q=rows[(rows.ms==20)&rows.eligible].copy()
    assert len(q)>0 and q.world.is_unique
    fields=['diff_obs','diff_hidden','velocity']
    for key,test in [('risk',q.eligible),('saved',~q.S&q.L),('both_fail',~q.S&~q.L),('replay_ok',q.S),('replay_fail',~q.S)]:
        t=q[test]
        for f in fields:
            x=t.sq_zero.to_numpy()
            y=t['sq_'+f].to_numpy()
            overall.append(dict(group=key,feature=f,n=len(x),total=len(q),sq_share=x.sum()/q.sq_zero.sum(),
                            abs_share=np.sqrt(x).sum()/np.sqrt(q.sq_zero).sum(),
                            base_rms=np.sqrt(x.mean()),rmse=np.sqrt(y.mean()),base_mae=np.sqrt(x).mean(),
                            mean_norm=np.sqrt(y).mean(),improved=(y<x).sum(),equal=(y==x).sum(),
                            skill=1-y.sum()/x.sum(),skill_abs=1-np.sqrt(y).sum()/np.sqrt(x).sum(),
                            median_adv_mm=np.median(np.sqrt(x)-np.sqrt(y))))
    both=q[~q.S].copy()
    both['magnitude']=np.sqrt(both.sq_zero)
    both['band']=np.floor(np.log2(both.magnitude.where(both.magnitude>0,np.nan))).fillna(-999).astype(int)
    for strat in ('raw','magnitude','magnitude_clip'):
        a=both.copy()
        if strat=='raw':a['band']=0
        if strat!='magnitude_clip':a['clip']=0
        a['wt']=0.
        count=0
        for (b,c),z in a.groupby(['band','clip']):
            n1=int(z.L.sum());n0=len(z)-n1
            common=n1*n0/len(z)
            if common>0:count+=1
            for flag,group in [(True,'saved'),(False,'both_fail')]:
                y=z[z.L==flag]
                if len(y)>0:a.loc[y.index,'wt']=common/len(y)
                subsets.append(dict(strata=strat,group=group,log2_mm=b,clip=c,rows=len(y),mass=common,
                     **{'sse_'+f:y['sq_'+f].sum() for f in ['zero',*fields]}))
        assert count>=1
        totals=[]
        for flag,group in [(True,'saved'),(False,'both_fail')]:
            y=a[a.L==flag]
            w=y.wt.to_numpy()
            total=w.sum()
            totals.append(total)
            w=w/total
            eff=1/(w@w)
            base=w@y.sq_zero.to_numpy()
            for f in fields:
                error=w@y['sq_'+f].to_numpy()
                overlap.append(dict(strata=strat,group=group,feature=f,n=len(y),included=int((w>0).sum()),
                    shared_strata=count,ess=eff,base_rms=np.sqrt(base),rmse=np.sqrt(error),skill=1-error/base))
        assert abs(totals[0]-totals[1])<1e-8
    for k,t in [('overlap',overlap),('strata',subsets),('metrics',overall)]:
        csv(out/('rescue_'+k+'.csv'),t)

