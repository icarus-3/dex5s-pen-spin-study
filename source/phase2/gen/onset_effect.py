"""When does feedback start helping? Two contrasts per additional gate time; no tuning."""
import numpy as np
import pandas as pd
from collect import csv,npz,read,sha
from design import ROOT
from stats import IDS,strata,contrast,signal_ci

GATES=[2,3,5,10,20,30]

def run(root,out,df):
    old=pd.read_csv(out/'prefix_outcomes.csv').set_index(IDS).sort_index()
    known=pd.read_csv(out/'prefix_effects.csv')
    timing=npz(root/'runs'/'branch18541_pulse12'/'pulse.npz')
    onset=timing['onset_tick']
    assert len(old)==640 and old.eligible.sum()>0 and np.array_equal(old.onset,onset)
    records=[];effects=[];details=[];checks=[];membership=[]
    for condition in ('base','pulse12'):
        job='onset18541_'+condition
        name='zero' if condition=='base' else 'pulse'
        p=root/'runs'/job
        m=read(p/'onset.json')
        assert m['script']==sha(ROOT/'gen'/'onset.py') and m['seed']==18541
        assert m['source']=='echo18541_base' and m['policy']=='i >= onset + offset'
        if name=='pulse':
            f=npz(p/'pulse.npz')
            assert set(f)==set(timing)
            assert all(np.array_equal(timing[k],f[k]) for k in f)
        rows=df[df.job==job]
        assert len(rows)==len(old)*len(GATES)
        for i in GATES:
            arm='G'+str(i)
            z=rows[rows.arm==arm].set_index(IDS).sort_index()
            assert z.index.equals(old.index)
            h=npz(p/(arm+'_deviation.npz'))
            assert np.array_equal(h['onset'],onset) and np.array_equal(h['gate'],onset+i)
            valid=np.arange(h['raw'].shape[0])[:,None]<=z.last_tick.to_numpy()[None,:]
            pre=np.arange(len(h['raw']))[:,None]<h['gate']
            assert np.all(h['raw'][pre]==0) and np.all(h['filtered'][pre]==0)
            assert np.all(h['override'][~pre]==0)
            assert np.isfinite(h['candidate_rms'][valid]).all()
            assert np.isfinite(h['raw'][valid]).all()
            assert np.all(h['gate']<len(pre))
            ix=(h['gate'],np.arange(len(z)))
            passed=valid[ix]
            at=h['candidate_rms'][ix][passed]
            checks.append(dict(job=job,arm=arm,gate_ms=i*20,prefix_max=h['raw'][pre].max(),
                filtered_max=h['filtered'][pre].max(),post_override_max=h['override'][~pre].max(),
                live_at_gate=passed.sum(),rms_median=np.median(at),rms_p90=np.quantile(at,.9)))
            old[name+'_'+arm]=z.success.astype(int)
            old[name+'_last_'+arm]=z.last_tick
        raw=df[df.job==('branch18541_'+condition)]
        for arm in 'LS':
            z=raw[raw.arm==arm].set_index(IDS).sort_index()
            assert np.array_equal(z.success,old[name+'_'+arm])
            old[name+'_last_'+arm]=z.last_tick
    csv(out/'onset_worlds.csv',old.reset_index())
    csv(out/'onset_audit.csv',checks)
    aa=.05/(2*len(GATES))
    cols=[(1,'L')]+[(i,'G'+str(i)) for i in GATES]+[(0,'S')]
    for population,keep in [('risk',old.eligible),('all',np.ones(len(old),bool))]:
        d=old.loc[keep]
        for i,g in cols:
            pu=d['pulse_'+g]
            sh=d['zero_'+g]
            if i:
                before=d['pulse_last_'+g]<d.onset+i
                assert pu[before].sum()==0
                early=before.sum()
                before_sham=(d['zero_last_'+g]<d.onset+i).sum()
            else:early=before_sham=np.nan
            head=dict(population=population,arm=g,ms=i*20 if i else -1)
            records.append(dict(**head,n=len(d),pulse=pu.sum(),zero=sh.sum(),rate=pu.mean(),
                         sham=sh.mean(),failed_before=early,sham_before=before_sham))
            for test,left,right in [('gain',g,'S'),('early','L',g)]:
                x=d['pulse_'+left]-d['pulse_'+right]
                y=d['zero_'+left]-d['zero_'+right]
                diff=x-y
                base=contrast(d['pulse_'+left],d['pulse_'+right])
                assert abs(base['diff']-x.mean())<1e-9
                if i in GATES:
                    lo,hi=signal_ci(diff,strata(diff.index),reps=50000,quantiles=(aa/2,1-aa/2))
                    family=12
                elif left!=right:
                    q=known[(known.population==population)&(known.contrast=='L-S')].iloc[0]
                    assert abs(q.net-diff.mean())<1e-8
                    lo,hi=q.family_lo,q.family_hi
                    family=3
                else:
                    lo,hi,family=0.,0.,0
                effects.append(dict(**head,test=test,contrast=left+'-'+right,**base,
                    sham=y.mean(),net=diff.mean(),family=family,family_lo=lo,family_hi=hi))
                for c,vals in diff.groupby(level='clip'):
                    details.append(dict(**head,test=test,clip=c,n=len(vals),net=vals.mean()))
            u=d[(d['pulse_S']==0)&(d['pulse_L']==1)]
            v=d[(d['pulse_S']==1)&(d['pulse_L']==0)]
            membership.append(dict(**head,rescued_early=len(u),still_passed=int(u['pulse_'+g].sum()),
                 lost_early=len(v),still_failed=int((1-v['pulse_'+g]).sum())))
    for k,t in [('rates',records),('effects',effects),('clips',details),('overlap',membership)]:
        csv(out/('onset_'+k+'.csv'),t)

