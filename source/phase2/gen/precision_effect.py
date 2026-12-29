"""How many complete episodes also satisfy stricter per-step geometric tolerances?"""
import numpy as np
import pandas as pd
from collect import npz,csv
from readout import key
from stats import CLIPS,IDS,contrast

LEVELS=(5,35,150,225,350)
FOCUS=[(55,65),(40,45),(25,30),(15,20)]
GRID=[(p,t) for p in range(55,9,-5) for t in range(65,19,-5)]

def extract(root):
    trials=[]
    for seed in (10131,10139):
        for m in LEVELS:
            j=key(seed,m);p=root/'runs'/j
            for arm in 'ABC':
                event=npz(p/(arm+'_trials.npz'))
                ok=event['success']
                assert len(ok)==640
                n=64
                with np.load(p/(arm+'_series.npz'),allow_pickle=False) as z:
                    d=z['pos'];a=z['tilt']
                assert d.dtype==a.dtype==np.float16
                live=np.arange(len(d))[:,None]<=event['last_tick']
                assert np.array_equal(np.isfinite(d),live)
                assert np.array_equal(np.isfinite(a),live)
                for k,x in [('pos',d),('tilt',a)]:
                    assert np.array_equal(x[event['last_tick'],np.arange(len(ok))],event['end_'+k].astype('f2'))
                prior=np.arange(len(d))[:,None]<event['last_tick']
                assert not (d[prior]>5.5).any() and not (a[prior]>65.).any()
                for quantity,limit,term in [(d,5.5,'pen_pos_limit'),(a,65.,'pen_tilt_limit')]:
                    y=quantity[event['last_tick'],np.arange(len(ok))]
                    assert (y[event[term]]>=limit).all() and (y[~event[term]]<=limit).all()
                dist=np.nanmax(d,axis=0).astype(float)
                angle=np.nanmax(a,axis=0).astype(float)
                assert (dist[ok]<=5.5).all() and (angle[ok]<=65).all()
                trials.append(pd.DataFrame(dict(seed=seed,mass=m,job=j,arm=arm,clip=np.repeat(CLIPS,n),
                   row=np.tile(np.arange(n),10),success=ok,max_cm=dist,max_deg=angle,
                   peak_center_tick=np.nanargmax(d,axis=0),peak_axis_tick=np.nanargmax(a,axis=0))))
    return pd.concat(trials,ignore_index=True)

def bounds(z,p,t):
    ok=z.success.to_numpy(bool)
    x=z.max_cm.to_numpy()
    a=z.max_deg.to_numpy()
    assert float(np.float16(p/10))==p/10 and float(np.float16(t))==t
    lower=ok&(True if p==55 else x<p/10)&(True if t==65 else a<t)
    upper=ok&(True if p==55 else x<=p/10)&(True if t==65 else a<=t)
    assert (lower<=upper).all() and (upper<=ok).all()
    return lower,upper

def summarize(z):
    scores=[];byclip=[];pairs=[];detail=[]
    assert len(z)==len(LEVELS)*1280*3
    for m in LEVELS:
        d={g:z[(z.mass==m)&(z.arm==g)].set_index(IDS).sort_index() for g in 'ABC'}
        idx=d['C'].index
        assert len(idx)==1280 and idx.is_unique and all(g.index.equals(idx) for g in d.values())
        for p,t in GRID:
            base=dict(mass=m,pos_mm=p,tilt_deg=t)
            low={};high={}
            for a,g in d.items():
                l,h=bounds(g,p,t)
                low[a]=l.astype(int);high[a]=h.astype(int)
                scores.append(dict(**base,arm=a,n=len(g),official=g.success.sum(),minimum=l.sum(),
                            maximum=h.sum(),rate_min=l.mean(),rate_max=h.mean(),ambiguous=(h&~l).sum()))
                if (p,t) in FOCUS:
                    for c in CLIPS:
                        mask=idx.get_level_values('clip')==c
                        byclip.append(dict(**base,arm=a,clip=c,n=mask.sum(),minimum=l[mask].sum(),
                                    maximum=h[mask].sum(),rate_min=l[mask].mean(),rate_max=h[mask].mean()))
            for a,b in [('C','B'),('B','A')]:
                item=dict(**base,contrast=a+'-'+b,n=len(idx),
                    min_difference=(low[a]-high[b]).mean(),max_difference=(high[a]-low[b]).mean())
                pairs.append(item)
                if (p,t) in FOCUS:
                    measured=contrast(pd.Series(low[a],index=idx),pd.Series(low[b],index=idx))
                    detail.append(dict(**item,**{k:v for k,v in measured.items() if k!='n'}))
    return {'grid':scores,'clips':byclip,'pairs':pairs,'contrast':detail}

def run(root,out):
    z=extract(root)
    csv(out/'precision_worlds.csv',z)
    for name,data in summarize(z).items():csv(out/('precision_'+name+'.csv'),data)


    persistence(root,out,z)

def longest(x):
    # x is in control ticks by world. Consecutive violations of either gate count as one run.
    t=np.arange(1,1+len(x),dtype=np.int16)[:,None]
    reset=np.maximum.accumulate(np.where(x,np.int16(0),t),axis=0)
    return (t-reset).max(0)

def persistence(root,out,peaks):
    source=[];series=[];summary=[];matched=[]
    for (j,arm),d in peaks.groupby(['job','arm']):
        m,seed=d.mass.iloc[0],d.seed.iloc[0]
        if arm=='A':continue
        ok=d.success.to_numpy(bool)
        n=ok.sum()
        with np.load(root/'runs'/j/(arm+'_series.npz'),allow_pickle=False) as z:
            dist=z['pos'].astype('f')
            angle=z['tilt'].astype('f')
        valid=np.isfinite(dist)
        assert (valid.sum(0)>0).all()
        pos=dist>=2.5
        tilt=angle>=30.
        tough=pos|tilt
        clear=(dist>2.5)|(angle>30.)
        ll,hh=bounds(d,25,30)
        assert np.array_equal(ok&~tough.any(0),ll)
        assert np.array_equal(ok&~clear.any(0),hh)
        fields=dict(peak_run_upper=longest(tough),peak_run_lower=longest(clear),
                    pos_run=longest(pos),tilt_run=longest(tilt),over_count=tough.sum(0),
                    clear_count=clear.sum(0),within_hold=tough[:49].sum(0),n_live=valid.sum(0),
                    first=np.where(tough.any(0),np.argmax(tough,axis=0),-1))
        # Means compare entire movement, including the last tick. Never use post-termination data.
        def mean_live(a):
            y=np.isfinite(a[49:]).sum(0)
            return np.nansum(a[49:],axis=0)/np.where(y==0,np.nan,y)
        part=d.copy()
        for k,v in fields.items():part[k]=v
        part['rate_over']=fields['over_count']/fields['n_live']
        part['rate_clear']=fields['clear_count']/fields['n_live']
        part['avg_center_mm']=mean_live(dist)*10
        part['avg_axis_deg']=mean_live(angle)
        assert (part.peak_run_upper>=part.peak_run_lower).all()
        source.append(part)
    r=pd.concat(source,ignore_index=True)
    csv(out/'precision_duration_worlds.csv',r)
    for (m,g),d in r.groupby(['mass','arm']):
        s=d[d.success]
        assert len(d)==1280
        for steps in [1,2,3,5,10,15,25]:
            series.append(dict(mass=m,arm=g,steps=steps,n=len(d),official=len(s),
                  lower=(s.peak_run_upper<steps).sum(),upper=(s.peak_run_lower<steps).sum(),
                  pos_only_lower=(s.pos_run<steps).sum(),tilt_only_lower=(s.tilt_run<steps).sum()))
        if not len(s):continue
        summary.append(dict(mass=m,arm=g,completed=len(s),any_hold=(s.within_hold>0).sum(),
            over_ticks=s.over_count.sum(),clear_ticks=s.clear_count.sum(),steps=s.n_live.sum(),
            median_run_lower=s.peak_run_lower.median(),median_run_upper=s.peak_run_upper.median(),
            p90_run_lower=s.peak_run_lower.quantile(.9),p90_run_upper=s.peak_run_upper.quantile(.9),
            median_fraction=s.rate_over.median(),median_clear_fraction=s.rate_clear.median(),
            median_peak_mm=s.max_cm.median()*10,median_peak_deg=s.max_deg.median()))
    from stats import signal_ci,strata
    current=r[r.arm=='C']
    base=current[current.mass==35].set_index(IDS).sort_index()
    for m in (5,150,225,350):
        v=current[current.mass==m].set_index(IDS).sort_index()
        assert v.index.equals(base.index)
        for steps in (1,5,10):
            ok=v.success&(v.peak_run_upper<steps)
            ref=base.success&(base.peak_run_upper<steps)
            matched.append(dict(mass=m,metric='passes_'+str(steps),**contrast(ok,ref)))
        common=v.success&base.success
        for col in ('avg_center_mm','avg_axis_deg','max_cm','max_deg','rate_clear','peak_run_lower'):
            u=v.loc[common,col];w=base.loc[common,col]
            diff=(u-w)
            lo,hi=signal_ci(diff.to_numpy(),strata(diff.index))
            matched.append(dict(mass=m,metric=col,n=len(u),change_left=u.mean(),change_right=w.mean(),
                                diff=diff.mean(),lo=lo,hi=hi))
    for k,data in [('duration',series),('runs',summary),('matched',matched)]:
        csv(out/('precision_'+k+'.csv'),data)

