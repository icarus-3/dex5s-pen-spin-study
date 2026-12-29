"""Descriptive post-hoc check of starting pen offsets. All paired C trials, no additional simulation."""
import numpy as np
import pandas as pd
from stats import IDS,contrast
from design import CLIPS
from collect import csv

def compute(df):
    groups=[];series=[];effects=[]
    # For k ticks elapsed the event at tick k-1 has occurred. The first frame with motion is 49.
    times=sorted(set([0,1,5,49,99,199]+list(range(5,301,5))))
    def live(x,k):return ((x.last_tick>=k)|x.success).astype(int)
    for seed,tag,n in [(10021,'s',32),(10139,'ind',64)]:
        for mm in (45,52):
            head=dict(seed=seed,offset_mm=mm)
            blocks=[]
            for s in ['m','']:
                job=tag+str(seed)+'_slide'+s+str(mm)
                a=df.loc[df.job.eq(job)&df.arm.eq('C')].set_index(IDS).sort_index()
                assert len(a)==10*n and a.index.is_unique and (a.length_frames>max(times)).all()
                assert (a.last_tick.eq(a.end_frame+49)).all()
                assert not a.last_tick.eq(0).any()
                blocks.append(a)
            m,p=blocks
            assert m.index.equals(p.index)
            for c in [0,*CLIPS]:
                def block(a):return a.xs(c,level='clip',drop_level=False) if c else a
                x,y=block(m),block(p)
                q=dict(**head,clip=c,n=len(x))
                stats={}
                for g,t in [('minus',x),('plus',y)]:
                    stats[g+'_success']=int(t.success.sum())
                    stats[g+'_hold_fail']=int(t.hold_failure.sum())
                    stats[g+'_first100ms_fail']=int((t.last_tick<5).sum())
                    stats[g+'_first1s_motion_fail']=int((t.last_tick<99).sum())
                    stats[g+'_first3s_motion_fail']=int((t.last_tick<199).sum())
                    stats[g+'_position']=int(t.pen_pos_limit.sum())
                    stats[g+'_angle']=int(t.pen_tilt_limit.sum())
                z=x.success.astype(int)-y.success.astype(int)
                groups.append(dict(**q,**stats,only_minus=(z>0).sum(),only_plus=(z<0).sum(),delta=z.mean()))
            for k in times:
                u,v=live(m,k),live(p,k)
                assert len(v)==len(u)==n*10
                series.append(dict(**head,elapsed_ms=k*20,motion_ms=(k-49)*20,
                    n=len(v),minus=u.sum(),plus=v.sum(),delta=(u-v).mean(),
                    only_minus=(u>v).sum(),only_plus=(u<v).sum()))
            for label,k in [('100ms',5),('hold',49),('turn_1s',99),('turn_3s',199),('whole',None)]:
                a,b=(m.success,p.success) if k is None else (live(m,k),live(p,k))
                effects.append(dict(**head,time=label,**contrast(a,b)))
    return {'grip_direction':pd.DataFrame(groups),'grip_time':pd.DataFrame(series),
            'grip_effects':pd.DataFrame(effects)}

def run(df,out):
    for name,z in compute(df).items():csv(out/(name+'.csv'),z)

